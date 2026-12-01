"""Fast-path eligibility for zero-copy FSDP."""

# pylint: disable=C0103,C0415,R0911,R0912

from typing import Tuple

import torch
from torch.distributed.fsdp._fully_shard._fsdp_api import CPUOffloadPolicy

from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    HSDPMeshInfo,
)
from torch.distributed.tensor import Shard

__all__ = [
    "group_eligibility",
]


_SUPPORTED_PARAM_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def _fsdp_param_has_allgather_extension(local_tensor) -> bool:
    return hasattr(local_tensor, "fsdp_pre_all_gather") and hasattr(
        local_tensor, "fsdp_post_all_gather"
    )


def _param_eligibility(fsdp_param) -> Tuple[bool, str]:
    fqn = fsdp_param._param_fqn or fsdp_param.__class__.__name__
    if len(fsdp_param._orig_size) == 0:
        return False, f"{fqn}: scalar parameters are not supported"
    if fsdp_param.orig_dtype not in _SUPPORTED_PARAM_DTYPES:
        return False, (
            f"{fqn}: unsupported original parameter dtype " f"{fsdp_param.orig_dtype}"
        )
    compute_dtype = fsdp_param.param_dtype or fsdp_param.orig_dtype
    if compute_dtype not in _SUPPORTED_PARAM_DTYPES:
        return False, f"{fqn}: unsupported compute dtype {compute_dtype}"
    if fsdp_param.fsdp_placement != Shard(0):
        return False, f"{fqn}: placement is {fsdp_param.fsdp_placement}, not Shard(0)"
    if fsdp_param.offload_to_cpu:
        return False, f"{fqn}: CPU offload is enabled"
    if fsdp_param._sharded_local_tensor.is_meta:
        return False, f"{fqn}: local shard is still on meta"
    return True, ""


def group_eligibility(group) -> Tuple[bool, str]:
    """Whether ``group`` may use the bucket-backed path, and why not if it may not."""
    # Zero-copy may coexist with torch.compile when FSDP hooks and lazy init run
    # eagerly outside the compiled graph (the default skip-FSDP-hooks mode or
    # regional compile before FSDP). Traceable FSDP/compiled autograd may capture
    # bucket ownership, stream/event mutation, and parameter storage rebinding.
    # Their ordering and lifetime semantics have not been validated under graph
    # capture yet, so those initialization paths conservatively fall back.
    if torch.compiler.is_compiling():
        return False, "torch.compile is tracing"
    if group.device.type != "musa":
        return False, f"device type is {group.device.type}, not musa"
    if torch.musa.is_current_stream_capturing():
        return False, "the current stream is capturing a graph"
    if not isinstance(group.mesh_info, (FSDPMeshInfo, HSDPMeshInfo)):
        return False, (
            f"mesh info is {type(group.mesh_info).__name__}, not FSDP/HSDP mesh"
        )
    if group.mesh_info.shard_mesh_size <= 1:
        return False, "shard mesh size is 1"
    if isinstance(group.offload_policy, CPUOffloadPolicy):
        return False, "CPU offload is enabled"
    if group._use_post_forward_mesh:
        return False, "a post-forward mesh is in use"
    if not group.is_sharded:
        return False, f"group is in state {group._sharded_state}"
    if group._all_reduce_hook is not None:
        return False, "a custom all-reduce hook is installed"
    for fsdp_param in group.fsdp_params:
        ok, reason = _param_eligibility(fsdp_param)
        if not ok:
            return False, reason
    orig_dtypes = {param.orig_dtype for param in group.fsdp_params}
    if len(orig_dtypes) != 1:
        return False, f"parameters have different original dtypes: {orig_dtypes}"
    compute_dtypes = {
        param.param_dtype or param.orig_dtype for param in group.fsdp_params
    }
    if len(compute_dtypes) != 1:
        return False, f"parameters have different compute dtypes: {compute_dtypes}"
    return True, ""
