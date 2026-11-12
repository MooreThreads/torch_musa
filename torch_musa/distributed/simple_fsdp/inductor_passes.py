"""Compile SimpleFSDP graphs through TorchTitan's full regional pipeline.

Alias/transfer boundaries and native low-precision backward operators remain
in the outer graph. Direct whole-graph compilation and serializable regional
artifacts are not part of the supported training runtime.
"""

# FX compiler code uses ``gm`` as established terminology, and optional
# PyTorch compiler APIs are imported lazily for version compatibility.
# pylint: disable=import-outside-toplevel,invalid-name

from __future__ import annotations

import os
from contextlib import contextmanager

import torch
from .regional_inductor import regional_inductor


@contextmanager
def _disable_tensorify_python_scalars():
    previous = os.environ.get("TENSORIFY_PYTHON_SCALARS")
    os.environ["TENSORIFY_PYTHON_SCALARS"] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TENSORIFY_PYTHON_SCALARS", None)
        else:
            os.environ["TENSORIFY_PYTHON_SCALARS"] = previous


def _copy_node_custom(node: torch.fx.Node) -> dict:
    """Copy ``node.meta['custom']`` so compiler tags do not leak across aliases.

    Upstream ``_populate_node_meta`` copies the first original collective's
    ``custom`` dict onto every bucketed node by reference. Mutating that
    shared dict while tagging wait/compute nodes would also tag
    ``all_gather_into_tensor_out``.
    """
    custom = node.meta.get("custom")
    if isinstance(custom, dict):
        return dict(custom)
    return {}


def _has_mutating_aliased_output(node: torch.fx.Node) -> bool:
    """Return whether ``node`` writes an output that aliases an input."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return False
    return any(
        getattr(ret, "alias_info", None) is not None
        and bool(getattr(ret.alias_info, "is_write", False))
        for ret in schema.returns
    )


def _has_unfunctionalizable_ao_alias(node: torch.fx.Node) -> bool:
    """Keep SimpleFSDP transfer aliases outside AOT functionalization."""
    return getattr(node.target, "namespace", None) == "torch_musa_simple_fsdp_ao"


def _is_outer_collective_node(node: torch.fx.Node) -> bool:
    namespace = getattr(node.target, "namespace", None)
    target_name = str(node.target)
    return (
        (
            namespace in {"_c10d_functional", "bucketing"}
            and "wait_tensor" not in target_name
        )
        or target_name == "control_deps"
        or "_scaled_dot_product_attention_flash_musa" in target_name
    )


def _is_outer_graph_module_attr(
    module: torch.fx.GraphModule, node: torch.fx.Node
) -> bool:
    if node.op != "get_attr":
        return False
    from torch.fx.graph_module import _get_attr

    return isinstance(_get_attr(module, node.target), torch.fx.GraphModule)


def _is_dense_compile_anchor(node: torch.fx.Node) -> bool:
    target_name = str(node.target)
    return any(
        marker in target_name
        for marker in (
            "aten.mm.",
            "aten.addmm.",
            "aten.add.",
            "aten.bmm.",
            "aten.linear.",
            "aten.convolution.",
            "scaled_dot_product_attention",
        )
    )


def _is_native_gelu_backward(node: torch.fx.Node) -> bool:
    # MUSA's native and decomposed GELU derivatives differ in low precision.
    # Region boundaries must not choose different math for the same backward.
    return node.target is torch.ops.aten.gelu_backward.default


def _has_runtime_shape_arg(node: torch.fx.Node) -> bool:
    if node.op != "call_function" or node.target not in {
        torch.ops.aten.reshape.default,
        torch.ops.aten.view.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.select_backward.default,
    }:
        return False
    shape = node.args[1]
    return isinstance(shape, (list, tuple)) and any(
        isinstance(size, (torch.fx.Node, torch.SymInt)) for size in shape
    )


def _register_control_deps_runtime_impl() -> None:
    from torch._C import DispatchKey
    from torch._inductor.fx_passes.control_dependencies import control_deps

    def control_deps_dense(additional_deps, subgraph, *args, **kwargs):
        del additional_deps
        return subgraph(*args, **kwargs)

    if not control_deps.has_kernel_for_dispatch_key(
        DispatchKey.CompositeExplicitAutograd
    ):
        control_deps.py_impl(DispatchKey.CompositeExplicitAutograd)(control_deps_dense)
    if not control_deps.has_kernel_for_dispatch_key(DispatchKey.Autograd):
        control_deps.py_autograd_impl(control_deps_dense)
    for dispatch_key in (
        DispatchKey.PrivateUse1,
        DispatchKey.AutogradPrivateUse1,
    ):
        if not control_deps.has_kernel_for_dispatch_key(dispatch_key):
            control_deps.py_impl(dispatch_key)(control_deps_dense)


def _preserve_mutating_collective_order(gm: torch.fx.GraphModule) -> None:
    from torch._inductor.fx_passes.control_dependencies import preserve_node_ordering
    from torch.utils._ordered_set import OrderedSet

    _register_control_deps_runtime_impl()
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        mutating_nodes = [
            node
            for node in module.graph.nodes
            if node.op == "call_function" and _has_mutating_aliased_output(node)
        ]
        if len(mutating_nodes) < 2:
            continue
        preserve_node_ordering(
            module.graph,
            {
                node: OrderedSet([previous])
                for previous, node in zip(mutating_nodes, mutating_nodes[1:])
            },
        )


def _preserve_fsdp_collective_order(gm: torch.fx.GraphModule) -> None:
    from torch._inductor.fx_passes.control_dependencies import preserve_node_ordering
    from torch.utils._ordered_set import OrderedSet

    _register_control_deps_runtime_impl()
    collective_targets = {
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        torch.ops._c10d_functional.all_gather_into_tensor_out.default,
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        torch.ops.bucketing._symmetric_all_gather.default,
        torch.ops.bucketing._symmetric_reduce_scatter.default,
    }
    collective_nodes = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target in collective_targets
    ]
    if len(collective_nodes) < 2:
        return
    preserve_node_ordering(
        gm.graph,
        {
            node: OrderedSet([previous])
            for previous, node in zip(collective_nodes, collective_nodes[1:])
        },
    )
    print(
        "[SimpleFSDP][Diag] preserved FX order for "
        f"{len(collective_nodes)} FSDP collectives",
        flush=True,
    )


def _get_fake_mode_from_gm(gm: torch.fx.GraphModule):
    from torch._subclasses.fake_tensor import FakeTensor

    for node in gm.graph.nodes:
        if node.op == "placeholder" and "val" in node.meta:
            val = node.meta["val"]
            if isinstance(val, FakeTensor):
                return val.fake_mode
    return None


def _regional_inductor_pass(
    gm: torch.fx.GraphModule,
    example_inputs: tuple,
) -> torch.fx.GraphModule:
    """Compile tagged graph regions with ``regional_inductor``."""
    import torch._inductor.config as ic

    ic.eager_numerics.division_rounding = True

    fake_mode = _get_fake_mode_from_gm(gm)
    tracing_ctx = torch._guards.TracingContext(fake_mode)

    tagged_nodes = 0
    tagged_regions = 0
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        in_region = False
        for node in module.graph.nodes:
            marked = (
                isinstance(node.meta.get("custom"), dict)
                and "compile_with_inductor" in node.meta["custom"]
            )
            if marked:
                tagged_nodes += 1
                if not in_region:
                    tagged_regions += 1
            in_region = marked
    print(
        "[SimpleFSDP][Graph] regional_inductor "
        f"compile_with_inductor_nodes={tagged_nodes} "
        f"regions={tagged_regions}",
        flush=True,
    )
    if not tagged_nodes:
        print(
            "[SimpleFSDP][Graph] regional_inductor has no tagged dense regions; "
            "dense ops remain in the outer FX graph",
            flush=True,
        )

    with _disable_tensorify_python_scalars(), torch._guards.tracing(tracing_ctx):
        gm = regional_inductor(gm, example_inputs)

    if os.environ.get("WAN_SIMPLEFSDP_DIAGNOSTICS") == "1":
        from torch._dynamo.utils import counters

        print(
            "[SimpleFSDP][CacheDiag] "
            f"rank={os.environ.get('RANK', '0')} "
            f"aot_autograd={dict(counters['aot_autograd'])}",
            flush=True,
        )

    gm.graph.set_codegen(torch.fx.graph.CodeGen())
    gm.recompile()
    return gm


def _migrate_cpu_get_attrs_to_device(gm: torch.fx.GraphModule) -> None:
    """Move CPU constant tensor get_attrs onto the graph's accelerator device."""
    from torch.fx.graph_module import _assign_attr, _get_attr

    target_device = None
    for node in gm.graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            target_device = value.device
            break
        if isinstance(value, (tuple, list)):
            for item in value:
                if isinstance(item, torch.Tensor) and item.device.type != "cpu":
                    target_device = item.device
                    break
            if target_device is not None:
                break
    if target_device is None:
        return

    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.find_nodes(op="get_attr"):
            attr = _get_attr(module, node.target)
            if isinstance(attr, torch.Tensor) and attr.device.type == "cpu":
                _assign_attr(attr.to(device=target_device), module, node.target)


def full_inductor_compilation_pass(
    gm: torch.fx.GraphModule,
    example_inputs: tuple,
    *,
    inductor_configs=None,
) -> torch.fx.GraphModule:
    """Compile dense graph regions through the regional Inductor pipeline.

    Marks compilable non-placeholder/output nodes with the
    ``compile_with_inductor`` custom metadata key so ``regional_inductor``
    scoops them as compiled regions. This reuses TorchTitan's regional path,
    which goes through ``standalone_compile`` and gets c10d functionalization,
    process-group unboxing, decompositions, and caching. Nodes whose schema
    returns a write-aliased tensor stay in the outer FX graph, matching the
    TorchTitan regional compiler boundary. Must remain the terminal pass: the
    FX graph is no longer authoritative afterwards.
    """
    import torch._inductor.config as ic

    if any(
        node.target is torch.ops.fsdp.all_gather_copy_in.default
        for node in gm.graph.nodes
    ):
        raise NotImplementedError(
            "SimpleFSDP requires functional collectives; "
            "FSDP2 all_gather_copy_in graphs are unsupported"
        )

    all_gather_count = sum(
        "all_gather_into_tensor" in str(node.target) for node in gm.graph.nodes
    )
    print(
        "[SimpleFSDP][Graph] compiler input "
        f"nodes={sum(1 for _ in gm.graph.nodes)} "
        f"placeholders={sum(node.op == 'placeholder' for node in gm.graph.nodes)} "
        f"all_gather={all_gather_count}",
        flush=True,
    )
    full_inductor_configs = {
        "reorder_for_peak_memory": True,
        "triton.descriptive_names": False,
        **dict(inductor_configs or {}),
    }
    from .communication import prepare_symmetric_communication_buffers

    prepare_symmetric_communication_buffers(gm)
    _migrate_cpu_get_attrs_to_device(gm)
    _preserve_fsdp_collective_order(gm)
    skipped_aliasing = 0
    skipped_shape_views = 0
    skipped_outer_collectives = 0
    skipped_plumbing_regions = 0
    skipped_native_backward = 0
    inductor_region = 0
    inductor_region_count = 0
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        if (
            module is gm
            and os.environ.get("WAN_SIMPLEFSDP_DIAGNOSTICS") == "1"
            and os.environ.get("RANK", "0") == "0"
        ):
            marked_inputs = []
            placeholders = (
                node for node in module.graph.nodes if node.op == "placeholder"
            )
            for index, (placeholder, example_input) in enumerate(
                zip(placeholders, example_inputs, strict=False)
            ):
                dimensions = getattr(example_input, "_dynamo_dynamic_indices", ())
                if dimensions:
                    value = placeholder.meta.get("val")
                    marked_inputs.append(
                        (
                            index,
                            placeholder.name,
                            tuple(dimensions),
                            (
                                tuple(value.shape)
                                if isinstance(value, torch.Tensor)
                                else type(value).__name__
                            ),
                        )
                    )
            print(
                "[SimpleFSDP][DynamicBoundary] "
                f"example_inputs={len(example_inputs)} "
                f"marked={len(marked_inputs)} sample={marked_inputs[:10]}",
                flush=True,
            )
        for node in module.graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            custom = _copy_node_custom(node)
            if _is_native_gelu_backward(node):
                custom.pop("compile_with_inductor", None)
                node.meta["custom"] = custom
                skipped_native_backward += 1
                inductor_region += 1
                continue
            if (
                _has_mutating_aliased_output(node)
                or _has_unfunctionalizable_ao_alias(node)
                or _is_outer_collective_node(node)
                or _is_outer_graph_module_attr(module, node)
            ):
                custom.pop("compile_with_inductor", None)
                node.meta["custom"] = custom
                if _is_outer_collective_node(node) or _is_outer_graph_module_attr(
                    module, node
                ):
                    skipped_outer_collectives += 1
                else:
                    skipped_aliasing += 1
                inductor_region += 1
                continue
            if _has_runtime_shape_arg(node):
                custom.pop("compile_with_inductor", None)
                node.meta["custom"] = custom
                skipped_shape_views += 1
                inductor_region += 1
                continue
            compile_with_inductor = custom.get("compile_with_inductor")
            if not isinstance(compile_with_inductor, dict):
                compile_with_inductor = {"inductor_configs": {}}
            custom["compile_with_inductor"] = {
                **compile_with_inductor,
                "inductor_configs": {
                    **compile_with_inductor.get("inductor_configs", {}),
                    **full_inductor_configs,
                },
                "inductor_region": inductor_region,
            }
            node.meta["custom"] = custom
            inductor_region_count = max(inductor_region_count, inductor_region + 1)

    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        compute_regions = {
            node.meta["custom"]["compile_with_inductor"].get("inductor_region")
            for node in module.graph.nodes
            if (
                isinstance(node.meta.get("custom"), dict)
                and isinstance(node.meta["custom"].get("compile_with_inductor"), dict)
                and _is_dense_compile_anchor(node)
            )
        }
        for node in module.graph.nodes:
            custom = node.meta.get("custom")
            compile_annotation = (
                custom.get("compile_with_inductor")
                if isinstance(custom, dict)
                else None
            )
            if not isinstance(compile_annotation, dict):
                continue
            region = compile_annotation.get("inductor_region")
            if region not in compute_regions:
                custom = dict(custom)
                custom.pop("compile_with_inductor", None)
                node.meta["custom"] = custom
                skipped_plumbing_regions += 1
    if skipped_aliasing or skipped_shape_views or skipped_native_backward:
        print(
            "[SimpleFSDP][Graph] left "
            f"{skipped_aliasing} alias/transfer node(s) and "
            f"{skipped_shape_views} runtime-shape view(s) outside Inductor regions; "
            f"outer_collectives={skipped_outer_collectives} "
            f"native_backward={skipped_native_backward} "
            f"plumbing_nodes={skipped_plumbing_regions}",
            flush=True,
        )
        _preserve_mutating_collective_order(gm)

    print(
        "[SimpleFSDP][Graph] full compiler region groups="
        f"{inductor_region_count} alias_boundaries={skipped_aliasing}",
        flush=True,
    )

    print(
        "[SimpleFSDP][Graph] compiling whole graph with TorchTitan "
        "full_inductor_compilation_pass via regional_inductor",
        flush=True,
    )
    with ic.patch(reorder_for_peak_memory=True):
        result = _regional_inductor_pass(gm, example_inputs)
    return result


__all__ = ["full_inductor_compilation_pass"]
