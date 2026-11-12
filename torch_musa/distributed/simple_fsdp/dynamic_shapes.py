"""Dynamic-shape helpers used by the SimpleFSDP FX tracer.

The implementation follows TorchTitan graph_trainer's minimal FX tracer. User
shape annotations are converted into FakeTensor symbolic contexts before
tracing, and only the Dynamo shape annotation attributes are copied to fake
inputs.
"""

# Symbolic-shape helpers are imported only when tracing needs them.
# pylint: disable=import-outside-toplevel

from typing import Any

import torch
from torch._subclasses import FakeTensorMode
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

_DYNAMO_SHAPE_ANNOTATION_NAMES = (
    "_dynamo_unbacked_indices",
    "_dynamo_strict_unbacked_indices",
    "_dynamo_dynamic_indices",
    "_dynamo_dynamic_range",
    "_dynamo_shape_ids",
    "_dynamo_unbacked_bounds",
    "_dynamo_hint_overrides",
    "_specialize_on",
    "_has_dynamo_dim_marking",
)


def _tensor_has_marked_dynamic_dims(tensor: torch.Tensor) -> bool:
    return bool(
        getattr(tensor, "_dynamo_unbacked_indices", None)
        or getattr(tensor, "_dynamo_strict_unbacked_indices", None)
        or getattr(tensor, "_dynamo_dynamic_indices", None)
    )


def _wrapper_subclass_has_marked_dynamic_dims(tensor: torch.Tensor) -> bool:
    """Reject dynamic markings hidden inside a wrapper subclass."""
    if not is_traceable_wrapper_subclass(tensor):
        return False
    if _tensor_has_marked_dynamic_dims(tensor):
        return True

    attrs, _ = tensor.__tensor_flatten__()
    for attr in attrs:
        inner_value = getattr(tensor, attr)
        if not isinstance(inner_value, torch.Tensor):
            continue
        if _tensor_has_marked_dynamic_dims(
            inner_value
        ) or _wrapper_subclass_has_marked_dynamic_dims(inner_value):
            return True
    return False


def _symbolic_context_for_marked_dims(tensor: torch.Tensor) -> Any | None:
    """Build the StatelessSymbolicContext from Dynamo tensor annotations."""
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        RelaxedUnspecConstraint,
        StatelessSymbolicContext,
        StrictMinMaxConstraint,
    )
    from torch.utils._sympy.numbers import int_oo
    from torch.utils._sympy.value_ranges import ValueRanges

    marked_unbacked_indices = getattr(tensor, "_dynamo_unbacked_indices", set())
    marked_strict_unbacked_indices = getattr(
        tensor, "_dynamo_strict_unbacked_indices", set()
    )
    marked_dynamic_indices = getattr(tensor, "_dynamo_dynamic_indices", set())
    dynamic_ranges = {
        dim_range.dim: dim_range
        for dim_range in getattr(tensor, "_dynamo_dynamic_range", set())
    }
    if not (
        marked_unbacked_indices
        or marked_strict_unbacked_indices
        or marked_dynamic_indices
    ):
        return None

    dynamic_sizes = [DimDynamic.STATIC] * tensor.dim()
    dynamic_strides = [DimDynamic.INFER_STRIDE] * tensor.dim()
    constraint_sizes: list[Any] = [None] * tensor.dim()
    specialize_on = [
        list(getattr(tensor, "_specialize_on", {}).get(index, []))
        for index in range(tensor.dim())
    ]
    for dim in range(tensor.dim()):
        if dim in marked_unbacked_indices:
            dynamic_sizes[dim] = DimDynamic.UNBACKED
        elif dim in marked_strict_unbacked_indices:
            dynamic_sizes[dim] = DimDynamic.UNBACKED
            constraint_sizes[dim] = RelaxedUnspecConstraint(warn_only=False)
        elif dim in marked_dynamic_indices:
            dynamic_sizes[dim] = DimDynamic.DYNAMIC
            dim_range = dynamic_ranges.get(dim)
            if dim_range is None or (dim_range.min is None and dim_range.max is None):
                constraint_sizes[dim] = RelaxedUnspecConstraint(warn_only=False)
            else:
                constraint_sizes[dim] = StrictMinMaxConstraint(
                    vr=ValueRanges(
                        lower=0 if dim_range.min is None else dim_range.min,
                        upper=int_oo if dim_range.max is None else dim_range.max,
                    ),
                    warn_only=False,
                )

    if any(size != DimDynamic.STATIC for size in dynamic_sizes):
        for stride_dim in range(max(0, tensor.dim() - 1)):
            dynamic_strides[stride_dim] = DimDynamic.DYNAMIC

    return StatelessSymbolicContext(
        dynamic_sizes=dynamic_sizes,
        dynamic_strides=dynamic_strides,
        constraint_sizes=constraint_sizes,
        specialize_on=specialize_on,
        shape_ids=getattr(tensor, "_dynamo_shape_ids", None),
        unbacked_bounds=getattr(tensor, "_dynamo_unbacked_bounds", None),
    )


def _fakeify_input(
    fake_mode: FakeTensorMode, arg: torch.Tensor, *, input_name: str
) -> torch.Tensor:
    """Fakeify an input while preserving its dynamic-shape contract."""
    from torch._dynamo.source import LocalSource

    symbolic_context = _symbolic_context_for_marked_dims(arg)
    if symbolic_context is None:
        fake_arg = fake_mode.from_tensor(arg, static_shapes=True)
    else:
        fake_arg = fake_mode.from_tensor(
            arg,
            source=LocalSource(input_name, is_input=True),
            symbolic_context=symbolic_context,
        )
    for name in _DYNAMO_SHAPE_ANNOTATION_NAMES:
        if hasattr(arg, name):
            setattr(fake_arg, name, getattr(arg, name))
    return fake_arg


def _insert_runtime_asserts(
    graph_module: torch.fx.GraphModule, fake_mode: FakeTensorMode
) -> None:
    """Materialize deferred ShapeEnv constraints in the FX graph."""
    if fake_mode.shape_env is None:
        return
    from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts

    insert_deferred_runtime_asserts(
        graph_module, fake_mode.shape_env, "minimal_fx_tracer"
    )
    graph_module.recompile()


__all__ = [
    "_fakeify_input",
    "_insert_runtime_asserts",
    "_wrapper_subclass_has_marked_dynamic_dims",
]
