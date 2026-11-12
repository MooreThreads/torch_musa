"""SimpleFSDP parameter and DTensor data-parallel layer.

Adapted from TorchTitan 0.2.2 torchtitan/experiments/graph_trainer/simple_fsdp.py.
"""

import logging
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from torch.distributed._tensor import (
    distribute_tensor,
    DTensor,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._redistribute import redistribute_local_tensor
from torch.distributed.tensor.placement_types import _StridedShard, Placement

_ACTIVE_PARAMETRIZATION = True
logger = logging.getLogger(__name__)


@contextmanager
def disable_active_parametrization() -> Generator[None, None, None]:
    global _ACTIVE_PARAMETRIZATION
    try:
        _ACTIVE_PARAMETRIZATION = False
        yield
    finally:
        _ACTIVE_PARAMETRIZATION = True


@dataclass(frozen=True)
class MixedPrecisionPolicy:
    param_dtype: torch.dtype | None = None
    reduce_dtype: torch.dtype | None = None


_SIMPLE_FSDP_MODES = {"replicate", "fully_shard", "hybrid_shard"}


def _validate_mesh_mode(device_mesh: DeviceMesh, mode: str) -> None:
    if mode not in _SIMPLE_FSDP_MODES:
        raise ValueError(f"Unsupported DP mode {mode!r}")
    expected_ndim = 2 if mode == "hybrid_shard" else 1
    if device_mesh.ndim != expected_ndim:
        raise ValueError(f"{mode} requires a {expected_ndim}D DeviceMesh")


@dataclass(frozen=True)
class SimpleFSDPConfig:
    """Configuration required by :func:`apply_simple_fsdp`.

    The configuration is intentionally independent of any training framework.
    The caller supplies the already-created data-parallel mesh and chooses the
    parameter placement mode.
    """

    dp_mesh: DeviceMesh
    dp_mode: Literal["replicate", "fully_shard", "hybrid_shard"] = "replicate"
    mp_policy: MixedPrecisionPolicy | None = None
    shard_dim: int = 0
    allow_frozen_params: bool = False

    def __post_init__(self) -> None:
        _validate_mesh_mode(self.dp_mesh, self.dp_mode)


def _distribute_dtensor(
    tensor: DTensor,
    device_mesh: DeviceMesh,
    dp_placements: Sequence[Placement],
) -> DTensor:
    """Distribute an already-sharded DTensor with an outer DP placement."""
    inner_spec = tensor._spec
    outer_mesh, inner_mesh = device_mesh, inner_spec.mesh
    spanned_mesh = DeviceMesh._concatenate([outer_mesh, inner_mesh])
    assert len(inner_spec.placements) == 1

    if len(dp_placements) == 1:
        assert dp_placements[0].is_replicate() or dp_placements[0].is_shard()
        if dp_placements[0].is_shard():
            # For FSDP + TP.
            shard_dim = dp_placements[0].dim
            split_factor = inner_spec.num_shards_map[shard_dim]
            tensor_placement = (
                (
                    _StridedShard(shard_dim, split_factor=split_factor)
                    if split_factor > 1
                    else dp_placements[0]
                ),
            ) + inner_spec.placements
        else:
            # For DDP + TP.
            tensor_placement = (dp_placements[0], inner_spec.placements[0])
    elif len(dp_placements) == 2:
        assert dp_placements[0].is_replicate() and dp_placements[1].is_shard()
        # For HSDP + TP.
        shard_dim = dp_placements[1].dim
        split_factor = inner_spec.num_shards_map[shard_dim]
        tensor_placement = (
            dp_placements[0],
            (
                _StridedShard(shard_dim, split_factor=split_factor)
                if split_factor > 1
                else dp_placements[1]
            ),
        ) + inner_spec.placements
    else:
        raise ValueError(
            f"Unsupported placement {dp_placements} for distributing DTensor {tensor}"
        )

    # HSDP case needs 2 placements for 2D outer_mesh
    current_placements = (Replicate(),) * len(dp_placements)
    target_placements = tuple(dp_placements)

    current_spec = DTensorSpec(
        mesh=outer_mesh,
        placements=current_placements,
        tensor_meta=inner_spec.tensor_meta,
    )
    target_spec = DTensorSpec(
        mesh=outer_mesh,
        placements=target_placements,
        tensor_meta=inner_spec.tensor_meta,
    )
    result_tensor = redistribute_local_tensor(
        tensor._local_tensor,
        current_spec=current_spec,
        target_spec=target_spec,
    )
    return DTensor(
        result_tensor.requires_grad_(tensor.requires_grad),
        DTensorSpec(
            mesh=spanned_mesh,
            placements=tensor_placement,
            tensor_meta=inner_spec.tensor_meta,
        ),
        requires_grad=tensor.requires_grad,
    )


# Cache of (original_class, param_names) -> wrapper class, so all instances
# of the same module type share one SimpleFSDP class for torch.compile reuse.
_wrap_class_cache: dict[tuple[type, frozenset[str]], type] = {}


def _register_parametrization(
    module: nn.Module, param_names: list[str], parametrization: nn.Module
) -> None:
    """Install property getters that route parameter access through parametrization."""
    # Keep the parametrization on each module instance.  The generated class is
    # shared across instances, so a property closure must not capture one
    # instance's mesh or mixed-precision policy.
    object.__setattr__(module, "_simple_fsdp_parametrization", parametrization)
    cache_key = (module.__class__, frozenset(param_names))
    if cache_key in _wrap_class_cache:
        module_cls = _wrap_class_cache[cache_key]
    else:
        param_name_to_property = {
            param_name: property(
                lambda self, pn=param_name: self._simple_fsdp_parametrization(
                    self._parameters[pn]
                )
            )
            for param_name in param_names
        }
        module_cls = type(
            f"SimpleFSDP{module.__class__.__name__}",
            (module.__class__,),
            param_name_to_property,
        )
        # Expose the dynamically created class as a real, importable symbol
        # so that pickle/GraphPickler can resolve it during serialization.
        sys.modules[module_cls.__module__].__dict__[module_cls.__name__] = module_cls
        _wrap_class_cache[cache_key] = module_cls
    module.__class__ = module_cls


class ReplicateComputation(nn.Module):
    """Build a replicated compute view from a sharded storage DTensor."""

    def __init__(
        self,
        device_mesh: DeviceMesh,
        param_sharding: tuple[Placement, ...],
        mp_policy: MixedPrecisionPolicy | None,
    ) -> None:
        super().__init__()
        self.device_mesh = device_mesh
        self.param_sharding = param_sharding
        self.compute_placements: list[Placement] = [Replicate()] * self.device_mesh.ndim
        self.grad_placements: list[Placement] = [
            Partial(reduce_op="sum")
        ] * self.device_mesh.ndim
        mp_policy = mp_policy or MixedPrecisionPolicy()
        self.param_dtype: torch.dtype | None = mp_policy.param_dtype
        self.reduce_dtype: torch.dtype | None = mp_policy.reduce_dtype

    def replicate_compute(self, x: DTensor) -> torch.Tensor:
        """Redistribute a storage DTensor to a local replicated compute tensor."""
        # data parallel runtime replicate parameters and do local compute
        # the gradients are partial tensors that needs to perform reduction
        # (i.e. DDP: allreduce, FSDP: reduce_scatter, HSDP: mix of both)
        num_tp_axes = x._spec.mesh.ndim - self.device_mesh.ndim
        if num_tp_axes not in (0, 1):
            # TODO: Support EP+TP mesh composition after distributed validation.
            raise NotImplementedError(
                "SimpleFSDP supports DP with at most one TP mesh axis; "
                "EP is not supported yet"
            )
        if num_tp_axes:
            sharded_dtensor = DTensor.from_local(
                x.to_local(), self.device_mesh, self.param_sharding
            )
        else:
            sharded_dtensor = x
        replicated_local_tensor = sharded_dtensor.redistribute(
            placements=self.compute_placements,
            forward_dtype=self.param_dtype,
            backward_dtype=self.reduce_dtype,
        ).to_local(grad_placements=self.grad_placements)
        if num_tp_axes:
            tp_axis_name = x._spec.mesh.mesh_dim_names[-1]
            return DTensor.from_local(
                replicated_local_tensor,
                x._spec.mesh[tp_axis_name],
                (x._spec.placements[-1],),
            )
        return replicated_local_tensor

    def forward(self, x: DTensor) -> torch.Tensor:
        if not _ACTIVE_PARAMETRIZATION:
            return x

        return self.replicate_compute(x)


def data_parallel(
    model: nn.Module,
    device_mesh: DeviceMesh,
    mode: str = "replicate",
    mp_policy: MixedPrecisionPolicy | None = None,
    shard_dim: int = 0,
    allow_frozen_params: bool = False,
) -> nn.Module:
    """Apply SimpleFSDP data parallel to a model's direct parameters."""
    _validate_mesh_mode(device_mesh, mode)
    # Validate before replacing parameters: the current implementation cannot
    # preserve shared identities or frozen-parameter optimizer semantics.
    # TODO: Add validated EP/MoE support before relaxing the expert guards below.
    seen_parameters: dict[int, str] = {}
    for module_name, mod in model.named_modules():
        if {"moe", "experts", "routed_experts", "inner_experts"}.intersection(
            module_name.split(".")
        ):
            raise NotImplementedError(
                f"SimpleFSDP EP/MoE modules are not supported yet: {module_name!r}"
            )
        if "SimpleFSDP" in mod.__class__.__name__:
            continue
        for name, parameter in mod.named_parameters(
            recurse=False, remove_duplicate=False
        ):
            fqn = f"{module_name}.{name}" if module_name else name
            if isinstance(parameter, DTensor):
                inner_mesh = parameter.device_mesh
                if inner_mesh.ndim != 1 or {"ep", "edp"}.intersection(
                    inner_mesh.mesh_dim_names or ()
                ):
                    raise NotImplementedError(
                        "SimpleFSDP only supports a single inner TP mesh axis; "
                        f"EP meshes are not supported yet for parameter {fqn!r}"
                    )
            if id(parameter) in seen_parameters:
                raise NotImplementedError(
                    "SimpleFSDP does not support shared parameters: "
                    f"{seen_parameters[id(parameter)]!r} and {fqn!r}"
                )
            seen_parameters[id(parameter)] = fqn
            if not parameter.requires_grad and not allow_frozen_params:
                raise NotImplementedError(
                    f"SimpleFSDP does not support frozen parameter {fqn!r}"
                )
            if parameter.numel() == 0:
                raise NotImplementedError(
                    f"SimpleFSDP does not support empty parameter {fqn!r}"
                )
            if mode != "replicate" and not (
                -parameter.ndim <= shard_dim < parameter.ndim
            ):
                raise ValueError(
                    f"shard_dim={shard_dim} is invalid for parameter {fqn!r} "
                    f"with {parameter.ndim} tensor dimensions"
                )
    param_sharding: tuple[Placement, ...]
    if mode == "replicate":
        param_sharding = (Replicate(),)
    elif mode == "fully_shard":
        param_sharding = (Shard(shard_dim),)
    else:
        # replicate inter-host, fully shard intra-host
        param_sharding = (Replicate(), Shard(shard_dim))

    modules = list(model.modules())

    for mod in modules:
        # we shouldn't apply data parallel to the modules that are already
        # sharded by data parallel
        if "SimpleFSDP" in mod.__class__.__name__:
            continue
        params_dict = dict(mod.named_parameters(recurse=False))
        if not params_dict:
            continue

        for p_name, p in params_dict.items():
            distribute_tensor_func = (
                _distribute_dtensor if isinstance(p, DTensor) else distribute_tensor
            )
            mod.register_parameter(
                p_name,
                nn.Parameter(
                    distribute_tensor_func(p, device_mesh, param_sharding),
                    requires_grad=p.requires_grad,
                ),
            )

        _register_parametrization(
            mod,
            list(params_dict.keys()),
            ReplicateComputation(
                device_mesh,
                param_sharding,
                mp_policy=mp_policy,
            ),
        )
    return model


def apply_simple_fsdp(
    model: nn.Module,
    *,
    config: SimpleFSDPConfig,
) -> nn.Module:
    """Apply SimpleFSDP to a dense model."""
    if config.mp_policy is not None and config.mp_policy.param_dtype is not None:
        object.__setattr__(
            model,
            "_simple_fsdp_compute_dtype",
            config.mp_policy.param_dtype,
        )
    model = data_parallel(
        model,
        config.dp_mesh,
        config.dp_mode,
        mp_policy=config.mp_policy,
        shard_dim=config.shard_dim,
        allow_frozen_params=config.allow_frozen_params,
    )
    logger.info(
        "Applied SimpleFSDP (dp_mesh=%s dp_mode=%s param_dtype=%s reduce_dtype=%s)",
        config.dp_mesh.mesh_dim_names,
        config.dp_mode,
        config.mp_policy.param_dtype if config.mp_policy else None,
        config.mp_policy.reduce_dtype if config.mp_policy else None,
    )
    return model
