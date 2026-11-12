"""Small, backend-neutral FX tracer for complete SimpleFSDP steps.

The tracer keeps module state explicit in the graph and uses the same
``make_fx`` path for CPU and MUSA.  It deliberately does not inspect CUDA
specific targets; collective discovery is performed from the targets emitted by
the active PyTorch backend.
"""

# pylint: disable=invalid-name,not-callable

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.utils._pytree as pytree
from torch._guards import TracingContext, tracing
from torch._subclasses import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.traceback import preserve_node_meta
from torch.nn.utils import stateless
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .dynamic_shapes import (
    _fakeify_input,
    _insert_runtime_asserts as _insert_runtime_asserts_pass,
    _wrapper_subclass_has_marked_dynamic_dims,
)

_ALLOWED_LEAF_TYPES = (torch.Tensor, int, float, bool, str, type(None))


@dataclass
class SubclassMeta:
    cls: type
    attrs: list[str]
    ctx: Any
    inner_metas: dict[str, tuple[int, "SubclassMeta | None"]]
    outer_size: torch.Size
    outer_stride: tuple[int, ...]


@dataclass
class SubclassLayout:
    num_tensors: int
    meta: SubclassMeta | None


def _unwrap_subclass(
    tensor: torch.Tensor,
    *,
    capture_metadata: bool = True,
) -> tuple[list[torch.Tensor], SubclassMeta | None]:
    if not is_traceable_wrapper_subclass(tensor):
        return [tensor], None
    attrs, ctx = tensor.__tensor_flatten__()
    flat: list[torch.Tensor] = []
    inner_metas: dict[str, tuple[int, SubclassMeta | None]] | None = (
        {} if capture_metadata else None
    )
    for attr in attrs:
        inner_tensors, inner_meta = _unwrap_subclass(
            getattr(tensor, attr), capture_metadata=capture_metadata
        )
        flat.extend(inner_tensors)
        if inner_metas is not None:
            inner_metas[attr] = (len(inner_tensors), inner_meta)
    if inner_metas is None:
        return flat, None
    return flat, SubclassMeta(
        cls=type(tensor),
        attrs=list(attrs),
        ctx=ctx,
        inner_metas=inner_metas,
        outer_size=tensor.size(),
        outer_stride=tensor.stride(),
    )


def _wrap_to_subclass(
    flat: list[torch.Tensor],
    meta: SubclassMeta,
) -> torch.Tensor:
    values: dict[str, torch.Tensor] = {}
    offset = 0
    for attr in meta.attrs:
        count, inner_meta = meta.inner_metas[attr]
        inner = flat[offset : offset + count]
        offset += count
        values[attr] = (
            inner[0] if inner_meta is None else _wrap_to_subclass(inner, inner_meta)
        )

    # DTensor.__tensor_unflatten__ rebuilds an equivalent DTensorSpec for every
    # output. Reuse the traced spec when runtime metadata is unchanged; dynamic
    # shape changes still use the protocol implementation below.
    if (
        len(flat) == 1
        and meta.cls.__name__ == "DTensor"
        and meta.cls.__module__ == "torch.distributed.tensor"
        and isinstance(meta.ctx, tuple)
        and len(meta.ctx) == 2
    ):
        spec, requires_grad = meta.ctx
        tensor_meta = getattr(spec, "tensor_meta", None)
        if (
            tensor_meta is not None
            and tensor_meta.shape == meta.outer_size
            and tensor_meta.stride == meta.outer_stride
        ):
            return meta.cls(flat[0], spec, requires_grad=requires_grad)

    return meta.cls.__tensor_unflatten__(
        values, meta.ctx, meta.outer_size, meta.outer_stride
    )


def _unwrap_subclasses(
    values: list[Any],
    *,
    capture_metadata: bool = True,
) -> tuple[list[Any], dict[int, SubclassLayout]]:
    flat: list[Any] = []
    layouts: dict[int, SubclassLayout] = {}
    for index, value in enumerate(values):
        if isinstance(value, torch.Tensor) and is_traceable_wrapper_subclass(value):
            inner, meta = _unwrap_subclass(value, capture_metadata=capture_metadata)
            if capture_metadata:
                layouts[index] = SubclassLayout(len(inner), meta)
            flat.extend(inner)
        else:
            flat.append(value)
    return flat, layouts


def _wrap_subclasses(
    flat: tuple[Any, ...] | list[Any],
    num_values: int,
    layouts: dict[int, SubclassLayout],
) -> list[Any]:
    values: list[Any] = []
    offset = 0
    for index in range(num_values):
        layout = layouts.get(index)
        if layout is None:
            values.append(flat[offset])
            offset += 1
            continue
        inner = list(flat[offset : offset + layout.num_tensors])
        offset += layout.num_tensors
        if layout.meta is None:
            values.append(inner[0])
        else:
            values.append(_wrap_to_subclass(inner, layout.meta))
    return values


def extract_module_state(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return parameters and buffers in stable module registration order."""
    return {
        **dict(module.named_parameters(remove_duplicate=False)),
        **dict(module.named_buffers(remove_duplicate=False)),
    }


def _validate_leaves(values: list[Any], api_name: str) -> None:
    for value in values:
        if isinstance(value, nn.Module):
            raise ValueError(
                f"{api_name} requires explicit tensor state, not nn.Module inputs"
            )
        if not isinstance(value, _ALLOWED_LEAF_TYPES):
            raise ValueError(
                f"{api_name} accepts tensors or primitive leaves, got "
                f"{type(value).__name__}"
            )


def _copy_forward_metadata_to_backward(gm: torch.fx.GraphModule) -> None:
    """Copy forward metadata to matching backward nodes."""
    forward_by_seq: dict[int, torch.fx.Node] = {}
    for submodule in gm.modules():
        if not isinstance(submodule, torch.fx.GraphModule):
            continue
        for node in submodule.graph.nodes:
            if (
                node.op not in ("call_function", "get_attr")
                or "seq_nr" not in node.meta
                or node.meta.get("autograd_backward")
            ):
                continue
            forward_by_seq.setdefault(node.meta["seq_nr"], node)

    for submodule in gm.modules():
        if not isinstance(submodule, torch.fx.GraphModule):
            continue
        for node in submodule.graph.nodes:
            if (
                node.op not in ("call_function", "get_attr")
                or "seq_nr" not in node.meta
                or not node.meta.get("autograd_backward")
            ):
                continue
            forward = forward_by_seq.get(node.meta.get("seq_nr"))
            if forward is None or forward is node:
                continue
            if forward.meta.get("custom"):
                node.meta.setdefault("custom", {}).update(
                    copy.deepcopy(forward.meta["custom"])
                )
            if forward.meta.get("nn_module_stack") is not None:
                node.meta["nn_module_stack"] = forward.meta["nn_module_stack"].copy()
            if forward.meta.get("stack_trace") is not None:
                node.meta["stack_trace"] = forward.meta["stack_trace"]


@dataclass
class TracedResult:
    """Graph and flattening metadata returned by :func:`minimal_fx_tracer`."""

    gm: torch.fx.GraphModule
    example_inputs: tuple[Any, ...]
    input_subclass_layouts: dict[int, SubclassLayout]
    user_inputs_spec: pytree.TreeSpec
    num_flat_outputs: int
    output_subclass_layouts: dict[int, SubclassLayout]
    output_spec: pytree.TreeSpec
    state_fqns: list[str]

    @property
    def flat_state_fqns(self) -> list[str]:
        """Map each flattened state input, including subclass fields, to its FQN."""
        return [
            fqn
            for index, fqn in enumerate(self.state_fqns)
            for _ in range(
                self.input_subclass_layouts[index].num_tensors
                if index in self.input_subclass_layouts
                else 1
            )
        ]

    @property
    def num_static_inputs(self) -> int:
        return len(self.flat_state_fqns)


def minimal_fx_tracer(
    fn: Callable[..., Any],
    module: nn.Module | None = None,
    *,
    record_stack_traces: bool = True,
    _insert_runtime_asserts: bool = False,
) -> Callable[..., TracedResult]:
    """Return a tracer for a function with optional explicit module state."""

    def trace_call(*args: Any, **kwargs: Any) -> TracedResult:
        state = extract_module_state(module) if module is not None else {}
        state_flat, state_spec = pytree.tree_flatten(state)
        user_flat, user_spec = pytree.tree_flatten((args, kwargs))
        _validate_leaves([*state_flat, *user_flat], "minimal_fx_tracer")

        combined = [*state_flat, *user_flat]
        for value in combined:
            if isinstance(
                value, torch.Tensor
            ) and _wrapper_subclass_has_marked_dynamic_dims(value):
                raise ValueError(
                    "minimal_fx_tracer only supports marked dynamic dims on plain "
                    "tensor inputs; wrapper subclasses such as DTensor are not "
                    "supported"
                )
        plain_inputs, input_layouts = _unwrap_subclasses(combined)
        fake_mode = FakeTensorMode(
            allow_non_fake_inputs=True,
            shape_env=torch.fx.experimental.symbolic_shapes.ShapeEnv(),
        )
        fake_inputs = tuple(
            (
                _fakeify_input(fake_mode, value, input_name=f"input_{index}")
                if isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor)
                else value
            )
            for index, value in enumerate(plain_inputs)
        )
        num_state_values = len(state_flat)
        output_layouts: dict[int, SubclassLayout] = {}
        output_spec: pytree.TreeSpec | None = None
        num_flat_outputs = 0

        def trace_fn(*flat_args: Any) -> list[Any]:
            nonlocal output_layouts, output_spec, num_flat_outputs
            wrapped = _wrap_subclasses(flat_args, len(combined), input_layouts)
            state_values = wrapped[:num_state_values]
            user_values = wrapped[num_state_values:]
            state_value = pytree.tree_unflatten(list(state_values), state_spec)
            user_args, user_kwargs = pytree.tree_unflatten(list(user_values), user_spec)
            if module is None:
                result = fn(*user_args, **user_kwargs)
            else:
                with stateless._reparametrize_module(
                    module, state_value
                ), torch.compiler._patch_engine_backward():
                    result = fn(*user_args, **user_kwargs)
            flat_output, output_spec = pytree.tree_flatten(result)
            num_flat_outputs = len(flat_output)
            plain_output, output_layouts = _unwrap_subclasses(flat_output)
            return plain_output

        ctx = TracingContext(fake_mode)
        with (
            fake_mode,
            tracing(ctx),
            preserve_node_meta(),
            torch._dynamo.config.patch(error_on_nested_fx_trace=False),
            torch.autograd.set_multithreading_enabled(False),
            torch.compiler._non_strict_tracing_context(),
        ):
            traced = make_fx(
                trace_fn,
                tracing_mode="fake",
                record_stack_traces=record_stack_traces,
                record_module_stack=False,
            )(*fake_inputs)
        _copy_forward_metadata_to_backward(traced)
        if _insert_runtime_asserts:
            _insert_runtime_asserts_pass(traced, fake_mode)
        if output_spec is None:
            raise RuntimeError("make_fx produced no output specification")
        traced.graph.lint()
        return TracedResult(
            gm=traced,
            example_inputs=fake_inputs,
            input_subclass_layouts=input_layouts,
            user_inputs_spec=user_spec,
            num_flat_outputs=num_flat_outputs,
            output_subclass_layouts=output_layouts,
            output_spec=output_spec,
            state_fqns=list(state),
        )

    return trace_call


def run_traced(
    traced_result: TracedResult,
    *,
    module: nn.Module | None = None,
    validate_runtime: bool = False,
) -> Callable[..., Any]:
    """Return a runner that supplies current module state to a traced graph."""

    def run_call(*args: Any, **kwargs: Any) -> Any:
        state = extract_module_state(module) if module is not None else {}
        if validate_runtime and list(state) != traced_result.state_fqns:
            raise ValueError(
                f"module state changed: traced {traced_result.state_fqns}, "
                f"runtime {list(state)}"
            )
        user_flat, user_spec = pytree.tree_flatten((args, kwargs))
        if validate_runtime and user_spec != traced_result.user_inputs_spec:
            raise ValueError("runtime input pytree does not match trace-time inputs")
        # Input layouts are only needed for tracing. Runtime consumes current
        # tensor values, so do not rebuild metadata that is immediately discarded.
        all_values, _ = _unwrap_subclasses(
            [*state.values(), *user_flat], capture_metadata=False
        )
        with torch.no_grad():
            flat_outputs = traced_result.gm(*all_values)
        wrapped = _wrap_subclasses(
            list(flat_outputs),
            traced_result.num_flat_outputs,
            traced_result.output_subclass_layouts,
        )
        return pytree.tree_unflatten(wrapped, traced_result.output_spec)

    return run_call


__all__ = [
    "SubclassLayout",
    "SubclassMeta",
    "TracedResult",
    "extract_module_state",
    "minimal_fx_tracer",
    "run_traced",
]
