"""Complete forward/loss/backward tracing helpers for SimpleFSDP."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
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


def trace_forward_backward_step(
    step_fn: Callable[..., torch.Tensor],
    module: nn.Module,
    *args: Any,
    trace_config: SimpleFSDPTraceConfig | None = None,
    **kwargs: Any,
) -> TracedResult:
    """Trace ``step_fn`` and explicit parameter gradients as one FX graph."""
    config = trace_config or SimpleFSDPTraceConfig()

    def full_step(*step_args: Any, **step_kwargs: Any) -> list[Any]:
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

    return minimal_fx_tracer(
        full_step,
        module=module,
        record_stack_traces=config.record_stack_traces,
    )(*args, **kwargs)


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
    ) -> None:
        self.module = module
        self.step_fn = step_fn
        self.trace_config = trace_config or SimpleFSDPTraceConfig()
        self.traced_result: TracedResult | None = None

    def trace(self, *args: Any, **kwargs: Any) -> TracedResult:
        self.traced_result = trace_forward_backward_step(
            self.step_fn,
            self.module,
            *args,
            trace_config=self.trace_config,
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
        params = [param for _, param in _trainable_param_items(self.module)]
        if len(params) != len(gradients):
            raise RuntimeError(
                f"traced graph returned {len(gradients)} gradients for "
                f"{len(params)} trainable parameters"
            )
        for param, gradient in zip(params, gradients, strict=True):
            if gradient is None:
                continue
            param.grad = gradient if param.grad is None else param.grad + gradient
        return loss


__all__ = [
    "SimpleFSDPForwardBackwardTracer",
    "SimpleFSDPTraceConfig",
    "run_traced_forward_backward_step",
    "trace_forward_backward_step",
]
