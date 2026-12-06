"""User-facing FX trace and compiler runtime for SimpleFSDP."""

# Lifetime diagnostics are imported only after graph rewriting to avoid a
# runtime import cycle between the pass modules.
# pylint: disable=import-outside-toplevel

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from pathlib import Path
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
from torch import nn

from .graph_passes import SimpleFSDPGraphConfig, apply_foundational_passes
from .inductor_passes import full_inductor_compilation_pass
from .step_trace import (
    _EXECUTION_BACKEND_META,
    SimpleFSDPForwardBackwardTracer,
    SimpleFSDPTraceConfig,
)


def _dump_graph_if_requested(graph_module, stage: str, dump_dir=None) -> None:
    if dump_dir is None:
        dump_dir = os.environ.get("WAN_SIMPLEFSDP_GRAPH_DUMP_DIR")
    if not dump_dir:
        return
    os.makedirs(dump_dir, exist_ok=True)
    rank = os.environ.get("RANK", "0")
    path = os.path.join(dump_dir, f"rank{rank}_{stage}.py")
    with open(path, "w", encoding="utf-8") as graph_file:
        graph_file.write(graph_module.code)
        graph_file.write("\n# FX graph\n")
        graph_file.write(str(graph_module.graph))
    print(f"[SimpleFSDP][Graph] dumped stage={stage} path={path}", flush=True)


@dataclass(frozen=True)
class CompileConfig:
    """Compiler inputs shared by model integrations.

    backend selects Inductor lowering or eager replay of the rewritten joint
    FX graph. cache_dir is process-wide, like TORCHINDUCTOR_CACHE_DIR.
    dynamic_dims maps step function argument names to tensor dimensions;
    optional None inputs are left unchanged. Shapes must remain valid for
    the captured graph.
    """

    cache_dir: Path | None = None
    dynamic_dims: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    backend: Literal["inductor", "aot_eager"] = "inductor"

    def __post_init__(self) -> None:
        if self.backend not in ("inductor", "aot_eager"):
            raise ValueError(
                f"Invalid SimpleFSDP backend {self.backend!r}; expected inductor or aot_eager"
            )


@dataclass(frozen=True)
class DebugConfig:
    """Graph output location and state/pytree validation on replay."""

    graph_dir: Path | None = None
    validate_runtime: bool = True


@dataclass(frozen=True)
class StepStatistics:
    """Execution counters and process-wide AO source queue usage."""

    compiled: bool
    compile_count: int
    execution_count: int
    last_compile_seconds: float | None
    source_limit_bytes: int
    pending_source_bytes: int
    peak_pending_source_bytes: int
    source_wait_count: int


class CompiledSimpleFSDPStep:
    """Joint forward/loss/backward with explicit gradient accumulation.

    The caller owns loss normalization, optimizer.step(), and zero_grad().
    Do not call backward() on the returned detached local loss. AO source
    storage is currently process-wide; close() drains that shared queue.
    """

    def __init__(
        self,
        tracer: SimpleFSDPForwardBackwardTracer | None,
        *,
        graph_config: SimpleFSDPGraphConfig,
        compile_fn=None,
        signature=None,
    ) -> None:
        self.tracer = tracer
        self.graph_config = graph_config
        self._compile_fn = compile_fn
        self._signature = signature
        self._compile_count = int(tracer is not None)
        self._execution_count = 0
        self._last_compile_seconds = None
        self._closed = False

    @property
    def traced_result(self):
        return self.tracer.traced_result if self.tracer is not None else None

    def forward_backward_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Compile on first use, then accumulate gradients using current state."""
        if self._closed:
            raise RuntimeError("Cannot execute a closed SimpleFSDP step")
        if self._signature is not None:
            bound = self._signature.bind(*args, **kwargs)
            bound.apply_defaults()
            args, kwargs = bound.args, bound.kwargs
        if self.tracer is None:
            self._compile(*args, **kwargs)
        loss = self.tracer.step(*args, **kwargs)
        self._execution_count += 1
        if self._execution_count == 1:
            backend = self.tracer.traced_result.gm.meta[_EXECUTION_BACKEND_META]
            print(
                f"[SimpleFSDP][Graph] execution_confirmed compiler={backend}",
                flush=True,
            )
        return loss.to_local() if hasattr(loss, "to_local") else loss

    def _compile(self, *args, **kwargs):
        started = time.monotonic()
        self.tracer = self._compile_fn(*args, **kwargs)
        self._last_compile_seconds = time.monotonic() - started
        self._compile_count += 1
        self._compile_fn = None
        print(
            "[SimpleFSDP][Graph] compiled runner installed "
            f"elapsed_s={self._last_compile_seconds:.1f}",
            flush=True,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.forward_backward_step(*args, **kwargs)

    def stats(self) -> StepStatistics:
        """Read counters without synchronizing a device or event."""
        from . import offload_runtime

        queue = offload_runtime._offload_source_queue
        return StepStatistics(
            compiled=self.tracer is not None,
            compile_count=self._compile_count,
            execution_count=self._execution_count,
            last_compile_seconds=self._last_compile_seconds,
            source_limit_bytes=queue.limit_bytes if queue is not None else 0,
            pending_source_bytes=queue.pending_bytes if queue is not None else 0,
            peak_pending_source_bytes=(
                queue.peak_pending_bytes if queue is not None else 0
            ),
            source_wait_count=queue.num_synchronizations if queue is not None else 0,
        )

    def close(self) -> None:
        """Drain pending AO source events and release this compiled graph."""
        if self._closed:
            return
        from . import offload_runtime

        queue = offload_runtime._offload_source_queue
        if self.tracer is not None and queue is not None:
            while queue.pending:
                queue.pending[0][1].synchronize()
                queue.release_completed()
        self.tracer = None
        self._compile_fn = None
        self._closed = True


def compile_simple_fsdp_step(
    module: nn.Module,
    step_fn: Callable[..., torch.Tensor],
    example_args: Sequence[Any] | None = None,
    *,
    example_kwargs: Mapping[str, Any] | None = None,
    graph_config: SimpleFSDPGraphConfig | None = None,
    trace_config: SimpleFSDPTraceConfig | None = None,
    inductor_configs: Mapping[str, Any] | None = None,
    compile_config: CompileConfig | None = None,
    debug: DebugConfig | None = None,
) -> CompiledSimpleFSDPStep:
    """Build a joint step; omit example inputs to compile on first execution.

    Explicit example_args (including ()) prepare the graph immediately.
    CompileConfig(backend="aot_eager") replays the rewritten graph with native
    operators instead of lowering it through Inductor. Both backends trace
    the joint step and run the foundational FSDP rewrites.
    No example call executes a training step or updates parameter gradients.
    """
    config = graph_config or SimpleFSDPGraphConfig()
    compile_config = compile_config or CompileConfig()
    signature = inspect.signature(step_fn)
    for name in compile_config.dynamic_dims:
        if name not in signature.parameters:
            raise ValueError(f"Unknown dynamic input argument: {name!r}")
    if debug is not None:
        if (
            trace_config is not None
            and trace_config.validate_runtime != debug.validate_runtime
        ):
            raise ValueError("debug and trace_config disagree on validate_runtime")
        if trace_config is None:
            trace_config = SimpleFSDPTraceConfig(
                validate_runtime=debug.validate_runtime
            )

    def compile_fn(*args, **kwargs):
        if compile_config.cache_dir is not None:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(compile_config.cache_dir)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        for name, dimensions in compile_config.dynamic_dims.items():
            tensor = bound.arguments[name]
            if tensor is None:
                continue
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Dynamic input {name!r} must be a Tensor or None")
            for dimension in dimensions:
                if not 0 <= dimension < tensor.ndim:
                    raise ValueError(
                        f"Invalid dynamic dimension {dimension} for {name!r}"
                    )
                torch._dynamo.mark_dynamic(tensor, dimension)
        import torch._inductor.config as ic

        graph_dir = debug.graph_dir if debug is not None else None
        if graph_dir is None:
            graph_dir = os.environ.get("WAN_SIMPLEFSDP_GRAPH_DUMP_DIR")
        compiler_configs = {
            "emulate_precision_casts": True,
            **dict(inductor_configs or {}),
        }
        if graph_dir:
            compiler_configs.setdefault("trace.enabled", True)
            compiler_configs.setdefault(
                "trace.debug_dir",
                os.path.join(
                    graph_dir, "inductor", f"rank{os.environ.get('RANK', '0')}"
                ),
            )
        # Preserve precision barriers through tracing, rewriting and compilation.
        with ic.patch(
            emulate_precision_casts=compiler_configs["emulate_precision_casts"]
        ):
            print(
                "[SimpleFSDP][Graph] emulate_precision_casts="
                f"{compiler_configs['emulate_precision_casts']}",
                flush=True,
            )
            torch._dynamo.config.capture_scalar_outputs = True
            boundary_modules = None
            if (plans := config.module_bucket_plans) is not None:
                boundary_modules = tuple(
                    module.get_submodule(plan)
                    for plan in plans
                    if isinstance(plan, str)
                )
            tracer = SimpleFSDPForwardBackwardTracer(
                module,
                step_fn,
                trace_config=trace_config,
                boundary_modules=boundary_modules,
            )
            traced = tracer.trace(*bound.args, **bound.kwargs)
            print(
                "[SimpleFSDP][Graph] preparing joint FX graph: foundational passes",
                flush=True,
            )
            _dump_graph_if_requested(traced.gm, "traced", graph_dir)
            traced.gm = apply_foundational_passes(
                traced.gm,
                traced.example_inputs,
                graph_config=config,
                state_fqns=traced.flat_state_fqns,
                strict_bucketing=True,
            )
            from .fsdp_passes import log_fsdp_bucket_lifetimes

            log_fsdp_bucket_lifetimes(traced.gm)
            _dump_graph_if_requested(traced.gm, "after_foundational_passes", graph_dir)
            if compile_config.backend == "aot_eager":
                print(
                    "[SimpleFSDP][Graph] aot_eager backend: skipping Inductor/Triton lowering",
                    flush=True,
                )
            else:
                print(
                    "[SimpleFSDP][Graph] compile: starting full_inductor_compilation_pass",
                    flush=True,
                )
                traced.gm = full_inductor_compilation_pass(
                    traced.gm,
                    traced.example_inputs,
                    inductor_configs=compiler_configs,
                )
                _dump_graph_if_requested(traced.gm, "after_inductor_pass", graph_dir)
            traced.gm.meta[_EXECUTION_BACKEND_META] = compile_config.backend
            return tracer

    step = CompiledSimpleFSDPStep(
        None,
        graph_config=config,
        compile_fn=compile_fn,
        signature=signature,
    )
    if example_args is not None or example_kwargs is not None:
        step._compile(*(example_args or ()), **dict(example_kwargs or {}))
    return step


__all__ = [
    "CompileConfig",
    "DebugConfig",
    "StepStatistics",
    "CompiledSimpleFSDPStep",
    "compile_simple_fsdp_step",
]
