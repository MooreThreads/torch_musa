"""Patches for FSDP2 module"""

# pylint: disable=W0613,C0301,E1121,C0415,C0103,W0611

import os

from functools import wraps
import torch
from torch.distributed.fsdp._fully_shard import fully_shard

__all__ = ["_apply_fsdp2_patches"]


def _setup_fsdp2_patches():
    """Lazily apply FSDP2 patches."""
    from .custom_overlap_patch import _apply_custom_overlap_patch, FSDP2OverlapLevel

    _apply_custom_overlap_patch()

    from .zero_copy._integration import apply_zero_copy_patches

    apply_zero_copy_patches()


def monkey_patched_fully_shard(fully_shard_func):
    """Returns monkey patched fully_shard function, which will apply our patches on the first invocation"""
    has_patched = False

    from .custom_overlap_patch import _maybe_set_custom_comm

    @wraps(fully_shard_func)
    def wrapper(*args, enable_zero_copy: bool = None, **kwargs):
        nonlocal has_patched

        if enable_zero_copy is None:
            enable_zero_copy = (
                os.environ.get("TORCH_MUSA_ENABLE_ZERO_COPY_FSDP", "0") == "1"
            )

        if not has_patched:
            _setup_fsdp2_patches()
            has_patched = True

        fsdp_module = fully_shard_func(*args, **kwargs)
        modules = fsdp_module if isinstance(fsdp_module, list) else [fsdp_module]
        for module in modules:
            state = module._get_fsdp_state()
            state._enable_zero_copy = enable_zero_copy
            for group in state._fsdp_param_groups:
                group._register_state_dict_hooks()
        _maybe_set_custom_comm(fsdp_module)
        return fsdp_module

    return wrapper


def _apply_fsdp2_patches():
    torch.distributed.fsdp.fully_shard = monkey_patched_fully_shard(fully_shard)
