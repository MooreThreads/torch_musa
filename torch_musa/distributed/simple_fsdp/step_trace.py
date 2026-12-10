"""Complete forward/loss/backward tracing helpers for SimpleFSDP."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain
from typing import Any

import torch
from torch import nn
from torch.distributed.fsdp._common_utils import (
    collect_grad_tensors,
    replace_grad_tensors,
)
from torch.distributed.tensor import DTensor
from torch.fx.traceback import annotate

from .graph_passes import PARAMETER_GRADIENT_FQNS_META
from .make_fx_tracer import TracedResult, minimal_fx_tracer, run_traced

_EXECUTION_BACKEND_META = "simple_fsdp_execution_backend"


@dataclass(frozen=True)
class SimpleFSDPTraceConfig:
    """Controls complete-step tracing and optional runtime validation."""

    validate_runtime: bool = False
    record_stack_traces: bool = True
    allow_unused: bool = False


def _trainable_param_items(
    module: nn.Module,
) -> list[tuple[str, torch.Tensor]]:
    return [
        (name, param)
        for name, param in module.named_parameters(remove_duplicate=False)
        if param.requires_grad
    ]


def _aliased_gradients(
    module: nn.Module, params: list[torch.Tensor], gradients: list[torch.Tensor]
) -> set[int]:
    """Identify unsafe writes while allowing disjoint slices of the same RS bucket."""
    buckets = defaultdict(list)
    for index, param in enumerate(params):
        if isinstance(param.grad, DTensor):
            local = param.grad._local_tensor
            if local.layout == torch.strided:
                buckets[local.untyped_storage()].append((index, local))
    if not buckets:
        return set()

    unsafe = set()
    for tensor in chain(module.parameters(), module.buffers(), gradients):
        local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
        if local is not None and local.layout == torch.strided:
            unsafe.update(
                index for index, _ in buckets.pop(local.untyped_storage(), ())
            )
    for group in buckets.values():
        if len(group) < 2:
            continue
        end = 0
        for _, tensor in sorted(group, key=lambda item: item[1].data_ptr()):
            if not tensor.is_contiguous() or tensor.data_ptr() < end:
                unsafe.update(index for index, _ in group)
                break
            end = tensor.data_ptr() + tensor.nbytes
    return unsafe


def _compute_annotated_parameter_gradients(
    loss: torch.Tensor,
    param_items: list[tuple[str, torch.Tensor]],
    *,
    allow_unused: bool,
) -> tuple[torch.Tensor | None, ...]:
    gradients = torch.autograd.grad(
        loss,
        [param for _, param in param_items],
        allow_unused=True,
        materialize_grads=allow_unused,
    )
    tagged_gradients: list[torch.Tensor | None] = []
    for (parameter_fqn, _), gradient in zip(param_items, gradients, strict=True):
        if gradient is None:
            tagged_gradients.append(None)
            continue
        with annotate({PARAMETER_GRADIENT_FQNS_META: (parameter_fqn,)}):
            tagged_gradients.append(torch.ops.aten.alias.default(gradient))
    return tuple(tagged_gradients)


# pylint: disable-next=abstract-method
class _InputGradientBoundary(torch.autograd.Function):
    """Accumulate gradients at the block input before passing them upstream."""

    @staticmethod
    # pylint: disable-next=arguments-differ,unused-argument
    def forward(ctx, *inputs):
        return inputs

    @staticmethod
    def backward(ctx, *grads):
        return grads


def _layer_blocks(module: nn.Module) -> Iterator[nn.Module]:
    """Yield outer layer-list entries, not their internal projections."""
    if isinstance(module, nn.ModuleList):
        yield from module
    else:
        for child in module.children():
            yield from _layer_blocks(child)


def _block_input_gradient_boundary(_module, args, kwargs):
    if not torch.is_grad_enabled():
        return None
    inputs = collect_grad_tensors((args, kwargs))
    if not inputs:
        return None
    outputs = _InputGradientBoundary.apply(*inputs)
    return replace_grad_tensors((args, kwargs), iter(outputs))


def trace_forward_backward_step(
    step_fn: Callable[..., torch.Tensor],
    module: nn.Module,
    *args: Any,
    trace_config: SimpleFSDPTraceConfig | None = None,
    _boundary_modules: tuple[nn.Module, ...] | None = None,
    **kwargs: Any,
) -> TracedResult:
    """Trace ``step_fn`` and explicit parameter gradients as one FX graph."""
    config = trace_config or SimpleFSDPTraceConfig()
    blocks = ()
    if any(parameter.requires_grad for parameter in module.parameters()):
        selected = (
            _layer_blocks(module) if _boundary_modules is None else _boundary_modules
        )
        blocks = tuple(dict.fromkeys(selected))

    boundary_fqns = []
    if blocks:
        block_set = set(blocks)
        boundary_fqns = [
            name or "<root>"
            for name, submodule in module.named_modules()
            if submodule in block_set
        ]
    print(f"[SimpleFSDP][Graph] input_boundary_modules={boundary_fqns}", flush=True)

    def full_step(*step_args: Any, **step_kwargs: Any) -> list[Any]:
        with ExitStack() as hooks:
            for block in blocks:
                hooks.enter_context(
                    block.register_forward_pre_hook(
                        _block_input_gradient_boundary, with_kwargs=True
                    )
                )
            loss = step_fn(*step_args, **step_kwargs)
        if not isinstance(loss, torch.Tensor):
            raise TypeError(
                "trace_forward_backward_step requires step_fn to return a Tensor"
            )
        param_items = _trainable_param_items(module)
        if not param_items:
            return [loss]
        gradients = _compute_annotated_parameter_gradients(
            loss,
            param_items,
            allow_unused=config.allow_unused,
        )
        if not config.allow_unused:
            unused_names = [
                name
                for (name, _), gradient in zip(param_items, gradients, strict=True)
                if gradient is None
            ]
            if unused_names:
                preview = ", ".join(unused_names[:20])
                suffix = (
                    ""
                    if len(unused_names) <= 20
                    else f", ... (+{len(unused_names) - 20} more)"
                )
                raise RuntimeError(
                    "Some trainable parameters were not used to compute the traced "
                    f"loss: {preview}{suffix}. Set "
                    "SimpleFSDPTraceConfig(allow_unused=True) to materialize zero "
                    "gradients for unused parameters."
                )
        return [loss, *gradients]

    trace = minimal_fx_tracer(
        full_step,
        module=module,
        record_stack_traces=config.record_stack_traces,
    )
    return trace(*args, **kwargs)


def run_traced_forward_backward_step(
    traced_result: TracedResult,
    module: nn.Module,
    *args: Any,
    trace_config: SimpleFSDPTraceConfig | None = None,
    **kwargs: Any,
) -> list[torch.Tensor]:
    """Replay a traced step with current module state."""
    config = trace_config or SimpleFSDPTraceConfig()
    return run_traced(
        traced_result,
        module=module,
        validate_runtime=config.validate_runtime,
    )(*args, **kwargs)


class SimpleFSDPForwardBackwardTracer:
    """Trace a complete SimpleFSDP training step for compiler execution."""

    def __init__(
        self,
        module: nn.Module,
        step_fn: Callable[..., torch.Tensor],
        *,
        trace_config: SimpleFSDPTraceConfig | None = None,
        boundary_modules: tuple[nn.Module, ...] | None = None,
    ) -> None:
        self.module = module
        self.step_fn = step_fn
        self.trace_config = trace_config or SimpleFSDPTraceConfig()
        self._boundary_modules = boundary_modules
        self.traced_result: TracedResult | None = None

    def trace(self, *args: Any, **kwargs: Any) -> TracedResult:
        self.traced_result = trace_forward_backward_step(
            self.step_fn,
            self.module,
            *args,
            trace_config=self.trace_config,
            _boundary_modules=self._boundary_modules,
            **kwargs,
        )
        return self.traced_result

    def step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Execute a prepared joint FX graph, not a raw trace."""
        if self.traced_result is None or self.traced_result.gm.meta.get(
            _EXECUTION_BACKEND_META
        ) not in ("aot_eager", "inductor"):
            raise RuntimeError(
                "SimpleFSDP execution requires compile_simple_fsdp_step(); "
                "replaying a raw FX trace is unsupported"
            )

        outputs = run_traced_forward_backward_step(
            self.traced_result,
            self.module,
            *args,
            trace_config=self.trace_config,
            **kwargs,
        )
        loss, *gradients = outputs
        self.accumulate_parameter_gradients(gradients)
        return loss

    def accumulate_parameter_gradients(self, gradients: list[torch.Tensor]) -> None:
        """Publish synchronized gradients, reusing compatible optimizer-visible shards."""
        params = [param for _, param in _trainable_param_items(self.module)]
        if len(params) != len(gradients):
            raise RuntimeError(
                f"traced graph returned {len(gradients)} gradients for "
                f"{len(params)} trainable parameters"
            )
        unsafe = _aliased_gradients(self.module, params, gradients)
        for index, (param, gradient) in enumerate(zip(params, gradients, strict=True)):
            if gradient is None:
                continue
            previous = param.grad
            if previous is None:
                param.grad = gradient
            elif (
                index not in unsafe
                and isinstance(previous, DTensor)
                and isinstance(gradient, DTensor)
                and previous._spec == gradient._spec
                and not any(placement.is_partial() for placement in previous.placements)
                and previous._local_tensor.layout == torch.strided
                and previous._local_tensor.is_contiguous()
                and not (previous.requires_grad or gradient.requires_grad)
            ):
                previous.add_(gradient)
            else:
                param.grad = previous + gradient


__all__ = [
    "SimpleFSDPForwardBackwardTracer",
    "SimpleFSDPTraceConfig",
    "run_traced_forward_backward_step",
    "trace_forward_backward_step",
]
