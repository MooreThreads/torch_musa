"""TorchTitan-aligned public helpers for joint FSDP bucketing."""

# The scheduler import is intentionally lazy to avoid a circular dependency.
# pylint: disable=import-outside-toplevel

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.fx.traceback import annotate_fn

_MODULE_FQN = "module_fqn"
FSDP_BUCKET_META = "fsdp_bucket"


def annotate_module_fqns(model: torch.nn.Module) -> None:
    """Attach module FQNs to calls recorded by the FX tracer."""
    for fqn, submodule in model.named_modules():
        if fqn:
            submodule.forward = annotate_fn({_MODULE_FQN: fqn})(submodule.forward)


def get_default_module_bucket_plans(state_fqns: Iterable[str]) -> list[str]:
    """Build one bucket scope per numbered transformer block plus model edges."""
    plans: list[str] = []
    seen: set[str] = set()
    for state_fqn in state_fqns:
        parts = state_fqn.split(".")
        numbered_scope = None
        for index, part in enumerate(parts[:-1]):
            if index > 0 and part.isdigit():
                numbered_scope = ".".join(parts[: index + 1])
                break
        scope = numbered_scope or parts[0]
        if scope and scope not in seen:
            seen.add(scope)
            plans.append(scope)
    return plans


def apply_bucketing_passes(
    graph_module: torch.fx.GraphModule,
    example_inputs=None,
    *,
    module_bucket_plans: Iterable[list[str] | str] | None = None,
    state_fqns: list[str] | None = None,
    strict: bool = False,
) -> torch.fx.GraphModule:
    """Apply TorchTitan's joint manual bucketing and prefetch scheduler."""
    if state_fqns is None:
        raise ValueError("state_fqns are required for SimpleFSDP bucketing")
    plans = (
        get_default_module_bucket_plans(state_fqns)
        if module_bucket_plans is None
        else list(module_bucket_plans)
    )
    if not plans:
        if strict:
            raise ValueError("SimpleFSDP requires a non-empty module bucket plan")
        return graph_module

    from .fsdp_passes import (
        get_fsdp_param_module_order,
        joint_transformer_block_bucketing_reordering_pass,
    )

    return joint_transformer_block_bucketing_reordering_pass(
        graph_module,
        example_inputs,
        module_bucket_plans=list(plans),
        fsdp_param_module_order=get_fsdp_param_module_order(state_fqns),
    )


__all__ = [
    "FSDP_BUCKET_META",
    "annotate_module_fqns",
    "apply_bucketing_passes",
    "get_default_module_bucket_plans",
]
