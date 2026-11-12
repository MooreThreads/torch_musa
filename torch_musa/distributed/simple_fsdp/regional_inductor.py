"""SimpleFSDP regional compilation using native PyTorch compiler primitives."""

# The boundaries are adapted from torch.fx.passes.regional_inductor.
# pylint: disable=import-outside-toplevel,invalid-name
import functools
import logging
import operator
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch.fx._compatibility import compatibility
from torch.fx.passes.regional_inductor import (
    _disable_remat_for_regional_subcompile,
    _dummy_wrapper,
    _needs_inductor_compile,
)

logger = logging.getLogger(__name__)


def _mark_symbolic_fake_input_dims(fake_inputs, submod) -> None:
    for fake_input, node in zip(
        fake_inputs, submod.graph.find_nodes(op="placeholder"), strict=False
    ):
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            continue
        dynamic_dims = [
            dimension
            for (dimension, size) in enumerate(value.shape)
            if not isinstance(size, int)
        ]
        if not dynamic_dims:
            continue
        for dimension in dynamic_dims:
            torch._dynamo.mark_dynamic(fake_input, dimension)


def _refake_concrete_dynamic_inputs(fake_inputs, submod) -> None:
    from torch._dynamo.source import LocalSource
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        RelaxedUnspecConstraint,
        StatelessSymbolicContext,
        is_symbolic,
        optimization_hint,
    )

    placeholders = submod.graph.find_nodes(op="placeholder")
    for input_index, (fake_input, placeholder) in enumerate(
        zip(fake_inputs, placeholders, strict=False)
    ):
        if not isinstance(fake_input, torch.Tensor):
            continue
        value = placeholder.meta.get("val")
        dynamic_dims = set(getattr(fake_input, "_dynamo_dynamic_indices", set()))
        if isinstance(value, torch.Tensor):
            dynamic_dims.update(getattr(value, "_dynamo_dynamic_indices", set()))
            dynamic_dims.update(
                (
                    dimension
                    for (dimension, size) in enumerate(value.shape)
                    if not isinstance(size, int)
                )
            )
        dynamic_dims = sorted(dynamic_dims)
        if not dynamic_dims:
            continue
        if all(is_symbolic(fake_input.shape[dimension]) for dimension in dynamic_dims):
            continue
        fake_mode = getattr(fake_input, "fake_mode", None)
        shape_env = getattr(fake_mode, "shape_env", None)
        if shape_env is None:
            continue
        dynamic_sizes = [DimDynamic.STATIC] * fake_input.dim()
        dynamic_strides = [DimDynamic.INFER_STRIDE] * fake_input.dim()
        constraints = [None] * fake_input.dim()
        for dimension in dynamic_dims:
            dynamic_sizes[dimension] = DimDynamic.DYNAMIC
            constraints[dimension] = RelaxedUnspecConstraint(warn_only=False)
        for dimension in range(max(0, fake_input.dim() - 1)):
            dynamic_strides[dimension] = DimDynamic.DYNAMIC
        context = StatelessSymbolicContext(
            dynamic_sizes=dynamic_sizes,
            dynamic_strides=dynamic_strides,
            constraint_sizes=constraints,
        )
        source = LocalSource(f"regional_input_{input_index}", is_input=True)
        example_tensor = torch.empty_strided(
            tuple(optimization_hint(size) for size in fake_input.shape),
            tuple(optimization_hint(stride) for stride in fake_input.stride()),
            dtype=fake_input.dtype,
            device="meta",
        )
        sizes, strides, _ = shape_env.create_symbolic_sizes_strides_storage_offset(
            example_tensor, source, symbolic_context=context
        )
        with fake_mode:
            meta_tensor = torch.empty_strided(
                sizes,
                strides,
                dtype=fake_input.dtype,
                device="meta",
                requires_grad=fake_input.requires_grad,
            )
        refaked = fake_mode.fake_tensor_converter.from_meta_and_device(
            fake_mode, meta_tensor, fake_input.fake_device
        )
        for dimension in dynamic_dims:
            torch._dynamo.mark_dynamic(refaked, dimension)
        fake_inputs[input_index] = refaked
        placeholder.meta["val"] = refaked


def _unflatten_compiled_output(compiled_fn, output_spec):
    from torch.utils import _pytree as pytree

    @functools.wraps(compiled_fn)
    def compiled_region(*args):
        return pytree.tree_unflatten(list(compiled_fn(*args)), output_spec)

    return compiled_region


def _shape_symbol_sources(graph_module):
    import sympy

    sources = {}
    for node in graph_module.graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.SymInt):
            expression = value.node.expr
            if isinstance(expression, sympy.Symbol):
                sources.setdefault(expression, (node, None, None, value))
        elif isinstance(value, torch.Tensor):
            for operation, dimensions in (
                (torch.ops.aten.sym_size.int, value.shape),
                (torch.ops.aten.sym_stride.int, value.stride()),
            ):
                for dimension, size in enumerate(dimensions):
                    if isinstance(size, torch.SymInt) and isinstance(
                        size.node.expr, sympy.Symbol
                    ):
                        sources.setdefault(
                            size.node.expr, (node, operation, dimension, size)
                        )
    return sources


def _bind_region_shape_symbols(graph_module, call, submodule, inputs, sources):
    import sympy

    required = set()
    bound = set()
    for value in inputs:
        dimensions = (
            (*value.shape, *value.stride())
            if isinstance(value, torch.Tensor)
            else (value,)
        )
        for size in dimensions:
            if isinstance(size, torch.SymInt):
                expression = size.node.expr
                required.update(expression.free_symbols)
                if isinstance(value, torch.SymInt) and isinstance(
                    expression, sympy.Symbol
                ):
                    bound.add(expression)
    missing = sorted(required - bound, key=str)
    if not missing:
        return
    for symbol in missing:
        source = sources.get(symbol)
        if source is None:
            raise RuntimeError(f"Regional input has no runtime binding for {symbol}")
        source_node, operation, dimension, value = source
        if operation is not None:
            with graph_module.graph.inserting_before(call):
                source_node = graph_module.graph.call_function(
                    operation, (source_node, dimension)
                )
                source_node.meta["val"] = value
            sources[symbol] = (source_node, None, None, value)
        last_placeholder = next(
            node for node in reversed(submodule.graph.nodes) if node.op == "placeholder"
        )
        with submodule.graph.inserting_after(last_placeholder):
            placeholder = submodule.graph.placeholder(f"shape_{symbol}")
            placeholder.meta["val"] = value
        call.args = (*call.args, source_node)
        inputs.append(value)
    submodule.recompile()


def _canonicalize_symbolic_inputs(inputs, submodule):
    from torch.fx.experimental.symbolic_shapes import optimization_hint

    placeholders = submodule.graph.find_nodes(op="placeholder")
    for index, (value, placeholder) in enumerate(
        zip(inputs, placeholders, strict=True)
    ):
        if not isinstance(value, torch.SymInt):
            continue
        expression = value.node.expr
        if expression != value.node._expr:
            canonical = value.node.shape_env.create_symintnode(
                expression, hint=optimization_hint(value)
            )
            inputs[index] = canonical
            placeholder.meta["val"] = canonical


def _compile_submod(gm: torch.fx.GraphModule, prefix: str) -> torch.fx.GraphModule:
    from torch._inductor.standalone_compile import AOTCompiledArtifact
    from torch.utils import _pytree as pytree

    shape_sources = _shape_symbol_sources(gm)
    for node in gm.graph.nodes:
        if node.op == "call_module" and node.target.startswith(prefix):
            fake_inputs = []
            for inp_node in node.all_input_nodes:
                if "val" in inp_node.meta:
                    fake_inputs.append(inp_node.meta["val"])
                else:
                    raise RuntimeError(
                        f"Partition is bad because non fake tensor value is seen {inp_node}"
                    )

            submod = getattr(gm, node.target)
            placeholders = submod.graph.find_nodes(op="placeholder")
            if any(
                isinstance(placeholder.meta.get("val"), (tuple, list))
                for placeholder in placeholders
            ):
                needed_indices = {}
                for placeholder in placeholders:
                    value = placeholder.meta["val"]
                    if not isinstance(value, (tuple, list)):
                        continue
                    if all(
                        user.op == "call_function"
                        and user.target is operator.getitem
                        and isinstance(user.args[1], int)
                        for user in placeholder.users
                    ):
                        needed_indices[placeholder] = {
                            user.args[1] % len(value) for user in placeholder.users
                        }
                    else:
                        needed_indices[placeholder] = set(range(len(value)))
                outer_inputs = []
                with gm.graph.inserting_before(node):
                    for input_node, placeholder in zip(
                        node.args, placeholders, strict=True
                    ):
                        value = placeholder.meta["val"]
                        if isinstance(value, (tuple, list)):
                            for input_index, item in enumerate(value):
                                if input_index not in needed_indices[placeholder]:
                                    continue
                                item_node = gm.graph.call_function(
                                    operator.getitem, (input_node, input_index)
                                )
                                item_node.meta["val"] = item
                                outer_inputs.append(item_node)
                        else:
                            outer_inputs.append(input_node)
                node.args = tuple(outer_inputs)
                for placeholder in placeholders:
                    value = placeholder.meta["val"]
                    if not isinstance(value, (tuple, list)):
                        continue
                    items = []
                    with submod.graph.inserting_before(placeholder):
                        for input_index, item in enumerate(value):
                            if input_index not in needed_indices[placeholder]:
                                items.append(None)
                                continue
                            item_placeholder = submod.graph.placeholder(
                                f"{placeholder.name}_{input_index}"
                            )
                            item_placeholder.meta["val"] = item
                            items.append(item_placeholder)
                    with submod.graph.inserting_after(placeholder):
                        packed = submod.graph.call_function(
                            type(value), (tuple(items),)
                        )
                        packed.meta["val"] = value
                    placeholder.replace_all_uses_with(packed)
                    submod.graph.erase_node(placeholder)
                fake_inputs = [
                    sub_node.meta["val"]
                    for sub_node in submod.graph.nodes
                    if sub_node.op == "placeholder"
                ]
                submod.graph.lint()
                submod.recompile()
            output_node = next(
                sub_node for sub_node in submod.graph.nodes if sub_node.op == "output"
            )
            output_values = output_node.args[0]
            nested_output_spec = None
            if any(
                isinstance(output.meta.get("val"), (tuple, list))
                for output in output_values
            ):
                nested_output_spec = pytree.tree_structure(
                    tuple(output.meta["val"] for output in output_values)
                )
                flattened_outputs = []
                with submod.graph.inserting_before(output_node):
                    for output in output_values:
                        value = output.meta["val"]
                        if isinstance(value, (tuple, list)):
                            for output_index, item in enumerate(value):
                                item_node = submod.graph.call_function(
                                    operator.getitem, (output, output_index)
                                )
                                item_node.meta["val"] = item
                                flattened_outputs.append(item_node)
                        else:
                            flattened_outputs.append(output)
                output_node.args = (tuple(flattened_outputs),)
                submod.recompile()
            _mark_symbolic_fake_input_dims(fake_inputs, submod)
            _refake_concrete_dynamic_inputs(fake_inputs, submod)
            _bind_region_shape_symbols(gm, node, submod, fake_inputs, shape_sources)
            _canonicalize_symbolic_inputs(fake_inputs, submod)

            # Get inductor configs from annotation
            # TODO we should change partition when there are multiple differently
            # annotated regions.
            inductor_options: dict[str, Any] = {}
            for sub_node in submod.graph.nodes:
                if sub_node.meta.get("custom"):
                    custom = sub_node.meta["custom"]
                    if isinstance(custom, dict) and "compile_with_inductor" in custom:
                        compile_value = custom["compile_with_inductor"]
                        if (
                            isinstance(compile_value, dict)
                            and "inductor_configs" in compile_value
                        ):
                            inductor_options = compile_value["inductor_configs"]
                            break

            # Log the options being used
            logger.info(
                "Compiling submodule %s with inductor options: %s",
                node.target,
                inductor_options,
            )

            # Apply config patches before compilation
            import torch._inductor.config as inductor_config

            # Validate that all config keys exist
            for key in inductor_options:
                if not hasattr(inductor_config, key):
                    raise ValueError(
                        f"Invalid inductor config key '{key}' in regional_inductor annotation. "
                        f"Available config keys can be found in torch._inductor.config"
                    )

            with (
                inductor_config.patch(inductor_options),
                _disable_remat_for_regional_subcompile(),
                torch.fx.traceback._set_regional_inductor_subgraph_name(node.target),
            ):
                compiled_fn = torch._inductor.standalone_compile(
                    submod,
                    fake_inputs,
                    dynamic_shapes="from_tracing_context",
                    aot=True,
                    donate_graph_module=True,
                )
            if not isinstance(compiled_fn, AOTCompiledArtifact):
                raise AssertionError(
                    f"Expected AOTCompiledArtifact, got {type(compiled_fn)}"
                )
            # _dummy_wrapper is to make call_function happy
            compiled_submod = _dummy_wrapper(compiled_fn)
            if nested_output_spec is not None:
                compiled_submod = _unflatten_compiled_output(
                    compiled_fn, nested_output_spec
                )
            with gm.graph.inserting_after(node):
                new_node = gm.graph.call_function(
                    compiled_submod, args=node.args, kwargs=node.kwargs
                )
                new_node.meta = node.meta
                node.replace_all_uses_with(new_node)
                gm.graph.erase_node(node)
                del gm._modules[node.target]

    return gm


class _RegionScooper:
    """
    Scoops out the inductor marked regions. It does NOT compile them.
    """

    @staticmethod
    def scoop_regions(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        """Extract ordered explicit regions with the upstream FX fuser."""
        from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
        from torch.fx.passes.operator_support import create_op_support
        from torch.fx.passes.utils.fuser_utils import fuse_by_partitions

        # Group tagged nodes by region ID.  The region ID comes from the
        # optional "inductor_region" key inside the compile_with_inductor
        # annotation. When absent, all tagged nodes share a single default region
        _DEFAULT_REGION = object()
        regions: dict[object, dict[torch.fx.Node, None]] = {}
        for node in gm.graph.nodes:
            if _needs_inductor_compile(node):
                compile_value = node.meta["custom"]["compile_with_inductor"]
                if (
                    isinstance(compile_value, dict)
                    and "inductor_region" in compile_value
                ):
                    rid = compile_value["inductor_region"]
                else:
                    rid = _DEFAULT_REGION
                regions.setdefault(rid, {})[node] = None

        if not regions:
            logger.info("No inductor marked nodes found")
            return gm

        # Run CapabilityBasedPartitioner per region to get cycle-safe partitions
        # without merging across region boundaries.
        def _is_in_region(
            region_nodes: Mapping[torch.fx.Node, None],
        ) -> Callable[[Mapping[str, torch.nn.Module], torch.fx.Node], bool]:
            def is_node_supported(
                _submodules: Mapping[str, torch.nn.Module], node: torch.fx.Node
            ) -> bool:
                return node in region_nodes

            return is_node_supported

        all_partitions: list[dict[torch.fx.Node, int | None]] = []
        if _DEFAULT_REGION not in regions:
            # Explicit region IDs already describe the caller's partition plan.
            # The fuser validates each partition before extracting it.
            all_partitions = list(regions.values())
        else:
            for region_nodes in regions.values():
                support = create_op_support(_is_in_region(region_nodes))
                partitioner = CapabilityBasedPartitioner(
                    gm, support, allows_single_node_partition=True
                )
                for partition in partitioner.propose_partitions():
                    all_partitions.append(partition.nodes)

        return fuse_by_partitions(
            gm,
            all_partitions,
            prefix="__marked_inductor_submod",
            always_return_tuple=True,
        )

    @staticmethod
    def recursively_scoop_regions(
        gm: torch.fx.GraphModule, _processed: set[int] | None = None
    ) -> torch.fx.GraphModule:
        """Extract each referenced graph's regions once."""
        if _processed is None:
            _processed = set()
        for node in gm.graph.find_nodes(op="get_attr"):
            if _needs_inductor_compile(node):
                # If the get_attr itself is marked for compile, the outer graph will
                # take care of it. If we don't do that, we end up with nested
                # regional inductor compiles that do not work well.
                continue
            submod = getattr(gm, node.target)
            # Track by id: multiple get_attr nodes may reference the same GraphModule
            if (
                isinstance(submod, torch.fx.GraphModule)
                and id(submod) not in _processed
            ):
                _processed.add(id(submod))
                _RegionScooper.recursively_scoop_regions(submod, _processed)

        return _RegionScooper.scoop_regions(gm)


class _RegionCompiler:
    """
    Compiles the scooped out regions.
    """

    @staticmethod
    def compile_region(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        from torch.fx.graph import _BoxedCodeGen

        gm = _compile_submod(gm, "__marked_inductor_submod")
        gm.graph.set_codegen(_BoxedCodeGen())
        gm.recompile()
        return gm

    @staticmethod
    def recursively_compile_regions(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        """Compile tagged regions after their referenced child graphs."""
        found_region = any(
            isinstance(getattr(gm, node.target), torch.fx.GraphModule)
            and node.target.startswith("__marked_inductor_submod")
            for node in gm.graph.find_nodes(op="call_module")
        )

        # Recurse through the subgraphs
        for node in gm.graph.find_nodes(op="get_attr"):
            submod = getattr(gm, node.target)
            if isinstance(submod, torch.fx.GraphModule):
                _RegionCompiler.recursively_compile_regions(submod)

        if found_region:
            return _RegionCompiler.compile_region(gm)
        return gm


@compatibility(is_backward_compatible=False)
def regional_inductor(
    gm: torch.fx.GraphModule, *_example_args: object
) -> torch.fx.GraphModule:
    """
    Scoops out inductor marked regions and compiles them with inductor.

    Inductor options should be provided via the annotation API::

        with fx_traceback.annotate(
            {
                "compile_with_inductor": {
                    "inductor_configs": {
                        "max_autotune": True,
                        "triton.cudagraphs": False,
                    }
                }
            }
        ):
            ...
    """

    # fuser utils create new nodes using create_proxy which retains the seq_nr
    # metadata and cause issues

    with torch.fx.traceback.preserve_node_meta(enable=False):
        gm = _RegionScooper.recursively_scoop_regions(gm)
        gm = _RegionCompiler.recursively_compile_regions(gm)
        if torch._functorch.config.force_autograd_cache:
            from torch._inductor.output_code import RegionalOutputCode

            return RegionalOutputCode(gm)  # type: ignore[return-value]
        return gm
