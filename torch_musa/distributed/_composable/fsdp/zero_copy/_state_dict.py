"""Checkpoint-boundary conversions for bucket-backed FSDP shards."""

# pylint: disable=protected-access,missing-function-docstring,too-many-arguments

from functools import partial
import math

import torch
import torch.distributed as dist
from torch.distributed import _state_dict_utils
from torch.distributed.checkpoint import state_dict as dcp_state_dict
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.fsdp._fully_shard._fully_shard import FSDPModule
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.utils._pytree import tree_map_only

from ._uneven_dtensor import _cpu_dtensor, copy_uneven_metadata

_ORIGINAL = {}


def _chunk(tensor):
    if hasattr(tensor, "_uneven_bucket_layout"):
        return (
            tuple(tensor._uneven_bucket_layout.local_size),
            tensor._uneven_global_offsets,
        )
    return compute_local_shape_and_global_offset(
        tensor.shape, tensor.device_mesh, tensor.placements
    )


def _from_local(local, target):
    result = DTensor.from_local(
        local,
        target.device_mesh,
        target.placements,
        run_check=False,
        shape=target.shape,
        stride=target.stride(),
    )
    return copy_uneven_metadata(target, result)


def _validate_collectively(error, mesh):
    for group in mesh.get_all_groups():
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, error, group=group)
        error = next((item for item in errors if item), "")
    if error:
        raise RuntimeError(f"FSDP state-dict layout: {error}")


@torch.no_grad()
def _reshard_dtensor(source, target, shard_mesh):
    """Redistribute contiguous rows within one fixed TP/EP coordinate."""
    group = shard_mesh.get_group()
    source_size, source_offset = _chunk(source)
    target_size, target_offset = _chunk(target)
    records = [None] * dist.get_world_size(group)
    dist.all_gather_object(
        records,
        (source_size, source_offset, target_size, target_offset),
        group=group,
    )
    if all(
        src_size == dst_size and src_off == dst_off
        for src_size, src_off, dst_size, dst_off in records
    ):
        # Other TP coordinates may still need redistribution and validation.
        _validate_collectively("", target.device_mesh)
        return source
    error = ""
    source_intervals, target_intervals = [], []
    for src_size, src_off, dst_size, dst_off in records:
        if (
            tuple(src_size[1:]) != tuple(target_size[1:])
            or tuple(dst_size[1:]) != tuple(target_size[1:])
            or tuple(src_off[1:]) != tuple(target_offset[1:])
            or tuple(dst_off[1:]) != tuple(target_offset[1:])
        ):
            error = "direct loading requires unchanged TP placements and mesh"
        if src_size[0]:
            source_intervals.append((src_off[0], src_off[0] + src_size[0]))
        if dst_size[0]:
            target_intervals.append((dst_off[0], dst_off[0] + dst_size[0]))
    for intervals in (source_intervals, target_intervals):
        if any(a[1] != b[0] for a, b in zip(intervals, intervals[1:])):
            error = "shards must cover consecutive rows in shard-rank order"
    if bool(source_intervals) != bool(target_intervals) or (
        source_intervals
        and target_intervals
        and (
            source_intervals[0][0] != target_intervals[0][0]
            or source_intervals[-1][1] != target_intervals[-1][1]
        )
    ):
        error = "source and target shards do not cover the same TP-local tensor"
    _validate_collectively(error, target.device_mesh)

    def overlap(size_a, offset_a, size_b, offset_b):
        return max(
            0,
            min(offset_a[0] + size_a[0], offset_b[0] + size_b[0])
            - max(offset_a[0], offset_b[0]),
        )

    row_numel = math.prod(target_size[1:])
    send_counts = [
        overlap(source_size, source_offset, size, offset) * row_numel
        for _, _, size, offset in records
    ]
    recv_counts = [
        overlap(size, offset, target_size, target_offset) * row_numel
        for size, offset, _, _ in records
    ]
    device = source.to_local().device if target.is_meta else target.to_local().device
    send = source.to_local().to(device).contiguous().view(-1)
    receive = send.new_empty(sum(recv_counts))
    dist.all_to_all_single(
        receive,
        send,
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=group,
    )
    return _from_local(receive.view(target_size), target)


def _canonical_dtensor(value):
    layout = getattr(value, "_uneven_bucket_layout", None)
    if layout is None:
        return value
    shard_mesh = value._uneven_shard_mesh
    world_size = shard_mesh.size()
    rank = shard_mesh.get_local_rank()
    rows = math.ceil(layout.orig_size[0] / world_size)
    local_size = (
        max(0, min(rows, layout.orig_size[0] - rank * rows)),
        *layout.orig_size[1:],
    )
    target = DTensor.from_local(
        torch.empty(
            local_size, dtype=value.dtype, device=value.device_mesh.device_type
        ),
        value.device_mesh,
        value.placements,
        run_check=False,
        shape=value.shape,
        stride=value.stride(),
    )
    return _reshard_dtensor(value, target, shard_mesh)


def _slice_full_tensor(value, target):
    if value.shape != target.shape:
        raise RuntimeError(
            f"checkpoint shape {value.shape} does not match {target.shape}"
        )
    sizes, offsets = _chunk(target)
    local = value[
        tuple(slice(offset, offset + size) for size, offset in zip(sizes, offsets))
    ]
    device = (
        target.device_mesh.device_type if target.is_meta else target.to_local().device
    )
    return _from_local(local.to(device).contiguous().clone(), target)


def _load_pre_hook(
    entries,
    module,
    state_dict,
    prefix,
    local_metadata,
    strict,
    missing_keys,
    unexpected_keys,
    error_msgs,
):
    """Adapt checkpoint entries to target shards before native parameter loading.

    Agree on conversion needs across ranks, validate inputs collectively, then
    slice full tensors or reshard DTensors in the internal loading dictionary.
    """
    del strict, missing_keys, unexpected_keys, error_msgs
    validation_mesh = max(
        (param.sharded_param.device_mesh for param, _ in entries),
        key=lambda mesh: mesh.ndim,
    )
    error = ""
    present = tuple(
        (
            name,
            getattr(state_dict[prefix + name], "dtype", None),
            isinstance(state_dict[prefix + name], DTensor),
        )
        for _, name in entries
        if prefix + name in state_dict
    )
    needs_conversion = any(
        hasattr(getattr(module, name), "_uneven_bucket_layout")
        or (
            prefix + name in state_dict
            and (
                not isinstance(state_dict[prefix + name], DTensor)
                or hasattr(state_dict[prefix + name], "_uneven_bucket_layout")
            )
        )
        for _, name in entries
    )
    for process_group in validation_mesh.get_all_groups():
        records = [None] * dist.get_world_size(process_group)
        dist.all_gather_object(
            records, (present, needs_conversion), group=process_group
        )
        if any(keys != present for keys, _ in records):
            error = f"{prefix}: parameter keys, types or dtypes differ across ranks"
        needs_conversion = any(needed for _, needed in records)
    if not needs_conversion:
        return
    for fsdp_param, name in entries:
        key = prefix + name
        if key not in state_dict:
            continue
        source = state_dict[key]
        target = getattr(module, name)
        if not isinstance(source, torch.Tensor) or source.shape != target.shape:
            error = (
                f"{key}: checkpoint shape does not match parameter shape {target.shape}"
            )
        elif isinstance(source, DTensor) and (
            source.device_mesh != target.device_mesh
            or source.placements != target.placements
        ):
            error = (
                f"{key}: direct loading requires unchanged TP placements and mesh; "
                "use DCP to reshard"
            )
        elif isinstance(source, DTensor) and tuple(source.to_local().shape) != tuple(
            _chunk(source)[0]
        ):
            error = (
                f"{key}: local tensor shape disagrees with checkpoint chunk metadata"
            )
        elif local_metadata.get("assign_to_params_buffers", False) and hasattr(
            target, "_uneven_bucket_layout"
        ):
            error = "assign=True cannot replace initialized zero-copy bucket parameters"
    _validate_collectively(error, validation_mesh)

    for fsdp_param, name in entries:
        key = prefix + name
        if key not in state_dict:
            continue
        source = state_dict[key]
        target = getattr(module, name)
        if not isinstance(source, DTensor):
            state_dict[key] = _slice_full_tensor(source, target)
        else:
            state_dict[key] = _reshard_dtensor(source, target, fsdp_param.shard_mesh)


def _register_state_dict_hooks(self):
    """Register native hooks, then append layout-conversion load hooks once."""
    registered = bool(self._module_to_pre_load_state_dict_hook_handle)
    _ORIGINAL["_register_state_dict_hooks"](self)
    if registered:
        return
    owners = {}
    for param in self.fsdp_params:
        info = param._module_info
        for module, name in [
            (info.module, info.param_name),
            *zip(info.shared_modules, info.shared_param_names),
        ]:
            owners.setdefault(module, []).append((param, name))
    for module, entries in owners.items():
        module.register_load_state_dict_pre_hook(partial(_load_pre_hook, entries))


def _prepare_model(model):
    if not isinstance(model, FSDPModule):
        for child in model.children():
            _prepare_model(child)
        return
    if all(not p.is_meta for p in model.parameters()):
        state = model._get_fsdp_state()
        state._lazy_init()
        for nested_state in state._state_ctx.all_states:
            for group in nested_state._fsdp_param_groups:
                group._to_sharded()


def _gather_state_dict(state_dict, **kwargs):
    """Convert uneven shards to standard DTensor shards before full-state gathering.

    Native gathering uses DTensor redistribution, which ignores DCP chunk metadata.
    """
    canonical = tree_map_only(DTensor, _canonical_dtensor, state_dict)
    return _ORIGINAL["_gather_state_dict"](canonical, **kwargs)


def _offload_state_dict_to_cpu(state_dict, **kwargs):
    """Move checkpoint tensors to CPU while preserving uneven shard metadata."""
    return _state_dict_utils._iterate_state_dict(
        state_dict,
        _state_dict_utils._identity_func,
        _cpu_dtensor,
        _state_dict_utils._identity_func,
        cpu_offload=True,
        **kwargs,
    )


def _load_model_state_dict(model, state_dict, info):
    """Prepare target shards before native checkpoint loading.

    For rank-0 broadcasts, synchronize whether all ranks should load model state.
    """
    _prepare_model(model)
    if info.broadcast_from_rank0:
        # set_state_dict() derives handle_model from each rank's local input,
        # although only rank 0 has a model state dict in the broadcast case.
        handle_model = [info.handle_model]
        dist.broadcast_object_list(handle_model, src=0)
        info.handle_model = handle_model[0]
    return _ORIGINAL["_load_model_state_dict"](model, state_dict, info)


def _get_optim_state_dict(model, optimizers, info):
    """Prepare final parameter shards before native optimizer state initialization/export."""
    _prepare_model(model)
    return _ORIGINAL["_get_optim_state_dict"](model, optimizers, info)


def _load_optim_state_dict(model, optimizers, state_dict, info):
    """Prepare final parameter shards before optimizer state initialization/loading.

    set_state_dict() loads optimizer state before model state can prepare the layout.
    """
    _prepare_model(model)
    return _ORIGINAL["_load_optim_state_dict"](model, optimizers, state_dict, info)


def _distribute_tensors(
    local_state_dict, keys, device, pg=None
):  # pylint: disable=invalid-name
    """Slice broadcast full tensors using actual uneven target chunk boundaries.

    Delegate other entries to native distribution, which assumes standard shards.
    """
    uneven = {}
    for key in keys:
        value = local_state_dict.get(key)
        if (
            isinstance(value, tuple)
            and isinstance(value[0], DTensor)
            and hasattr(value[0], "_uneven_bucket_layout")
        ):
            target, full = local_state_dict.pop(key)
            uneven[key] = _slice_full_tensor(full, target)
    _ORIGINAL["_distribute_tensors"](local_state_dict, keys, device, pg)
    local_state_dict.update(uneven)


def _distribute_state_dict(
    full_state_dict, local_state_dict, device, pg=None
):  # pylint: disable=invalid-name
    """Slice locally available full tensors to match DTensor target chunks.

    Handle standard and uneven targets; delegate other entries to native loading.
    """
    distributed = {
        key: _slice_full_tensor(value, local_state_dict[key])
        for key, value in full_state_dict.items()
        if isinstance(local_state_dict.get(key), DTensor)
        and isinstance(value, torch.Tensor)
        and value.ndim > 0
    }
    regular = {
        key: value for key, value in full_state_dict.items() if key not in distributed
    }
    _ORIGINAL["_distribute_state_dict"](regular, local_state_dict, device, pg)
    local_state_dict.update(distributed)


def apply_state_dict_patches():
    """Install checkpoint conversions once alongside the zero-copy dispatchers."""
    _ORIGINAL["_register_state_dict_hooks"] = FSDPParamGroup._register_state_dict_hooks
    FSDPParamGroup._register_state_dict_hooks = _register_state_dict_hooks
    for name, replacement in (
        ("_gather_state_dict", _gather_state_dict),
        ("_offload_state_dict_to_cpu", _offload_state_dict_to_cpu),
        ("_distribute_tensors", _distribute_tensors),
        ("_distribute_state_dict", _distribute_state_dict),
    ):
        _ORIGINAL[name] = getattr(_state_dict_utils, name)
        setattr(_state_dict_utils, name, replacement)
        if hasattr(dcp_state_dict, name):
            setattr(dcp_state_dict, name, replacement)
    for name, replacement in (
        ("_load_model_state_dict", _load_model_state_dict),
        ("_get_optim_state_dict", _get_optim_state_dict),
        ("_load_optim_state_dict", _load_optim_state_dict),
    ):
        _ORIGINAL[name] = getattr(dcp_state_dict, name)
        setattr(dcp_state_dict, name, replacement)
