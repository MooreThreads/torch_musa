"""Uneven ``Shard(0)`` DTensor support for bucket-backed FSDP2 sharding.

DTensor's default distributed-checkpoint metadata assumes even chunking, so
the offsets/sizes it derives would be wrong for uneven sharding.  This module
installs per-instance checkpoint metadata computed from the bucket layout instead.

The metadata is installed as instance attributes because that is the only hook
``torch.distributed.checkpoint`` offers: it looks up ``__create_chunk_list__``
and ``__create_write_items__`` on the object, and a plain attribute shadows the
``DTensor`` method.
"""

# pylint: disable=C0103,C0415

from typing import Any, List, Optional, Sequence, Tuple

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import Placement

from ._bucket_layout import BucketParamLayout

__all__ = [
    "uneven_chunk_offsets",
    "install_uneven_chunk_metadata",
    "make_uneven_dtensor",
    "install_uneven_optimizer_state_dict_metadata",
]


def uneven_chunk_offsets(param_layout: BucketParamLayout) -> Tuple[int, ...]:
    """Return dim-0 shard offsets within the layout's tensor, before TP offsets."""
    ndim = len(param_layout.orig_size)
    if ndim == 0:
        return ()
    return (param_layout.global_dim0_offset,) + (0,) * (ndim - 1)


def _chunk_storage_metadata(
    param_layout: BucketParamLayout,
    global_offsets: Optional[Sequence[int]] = None,
):
    """Describe the local shard using explicit global offsets or layout offsets."""
    from torch.distributed.checkpoint.metadata import ChunkStorageMetadata

    return ChunkStorageMetadata(
        offsets=torch.Size(
            global_offsets
            if global_offsets is not None
            else uneven_chunk_offsets(param_layout)
        ),
        sizes=torch.Size(param_layout.local_size),
    )


def install_uneven_chunk_metadata(
    dtensor: DTensor,
    param_layout: BucketParamLayout,
    global_size: Optional[Sequence[int]] = None,
    global_offsets: Optional[Sequence[int]] = None,
    shard_mesh: Optional[DeviceMesh] = None,
) -> DTensor:
    """Attach actual shard geometry and DCP methods to this DTensor instance.

    Explicit global size and offsets describe TP-composed layouts; otherwise use
    the bucket parameter layout. Empty shards emit no chunks or write items.
    Return the same tensor without changing its data, storage, or DTensorSpec.
    """

    def __create_chunk_list__() -> List[Any]:
        """Describe this rank's actual shard for DCP reads, or omit an empty shard."""
        if param_layout.is_empty:
            return []
        return [_chunk_storage_metadata(param_layout, global_offsets)]

    def __create_write_items__(fqn: str, obj: Any) -> List[Any]:
        """Describe this rank's payload for DCP writes, or omit an empty shard."""
        from torch.distributed.checkpoint.metadata import (
            MetadataIndex,
            TensorProperties,
        )
        from torch.distributed.checkpoint.planner import (
            TensorWriteData,
            WriteItem,
            WriteItemType,
        )

        if param_layout.is_empty:
            return []
        if not isinstance(obj, DTensor):
            raise AssertionError(f"Expected DTensor, got {type(obj)}")
        chunk = _chunk_storage_metadata(param_layout, global_offsets)
        return [
            WriteItem(
                index=MetadataIndex(fqn, chunk.offsets),
                type=WriteItemType.SHARD,
                tensor_data=TensorWriteData(
                    chunk=chunk,
                    properties=TensorProperties.create_from_tensor(obj.to_local()),
                    size=torch.Size(global_size or param_layout.orig_size),
                ),
            )
        ]

    dtensor.__create_chunk_list__ = __create_chunk_list__
    dtensor.__create_write_items__ = __create_write_items__
    dtensor._uneven_bucket_layout = param_layout
    dtensor._uneven_global_size = torch.Size(global_size or param_layout.orig_size)
    dtensor._uneven_global_offsets = tuple(
        global_offsets or uneven_chunk_offsets(param_layout)
    )
    dtensor._uneven_shard_mesh = shard_mesh
    return dtensor


def copy_uneven_metadata(source: DTensor, target: DTensor) -> DTensor:
    """Preserve actual chunk geometry when a checkpoint tensor is detached or moved."""
    layout = getattr(source, "_uneven_bucket_layout", None)
    if layout is not None:
        install_uneven_chunk_metadata(
            target,
            layout,
            source._uneven_global_size,
            source._uneven_global_offsets,
            source._uneven_shard_mesh,
        )
    return target


def _cpu_dtensor(value, *_args):
    return copy_uneven_metadata(value, value.cpu())


def _install_optimizer_value_metadata(
    value, param_layout, global_size, global_offsets, shard_mesh
) -> None:
    """Recursively annotate state DTensors whose global shape matches the parameter.

    Traverse dicts, lists, and tuples; leave other values unchanged. Matching
    DTensors are assumed to share the parameter's local shard layout.
    """
    if isinstance(value, DTensor):
        expected_size = global_size or param_layout.orig_size
        if tuple(value.shape) == tuple(expected_size):
            install_uneven_chunk_metadata(
                value, param_layout, global_size, global_offsets, shard_mesh
            )
    elif isinstance(value, dict):
        for nested_value in value.values():
            _install_optimizer_value_metadata(
                nested_value, param_layout, global_size, global_offsets, shard_mesh
            )
    elif isinstance(value, (list, tuple)):
        for nested_value in value:
            _install_optimizer_value_metadata(
                nested_value, param_layout, global_size, global_offsets, shard_mesh
            )


def install_uneven_optimizer_state_dict_metadata(optimizer, optim_state_dict):
    """Annotate existing optimizer state using the corresponding parameter layouts.

    Match live parameters to saved IDs by position within aligned parameter
    groups. For uneven parameters, annotate matching DTensors in their state.
    Return the same dictionary; state tensors may alias live optimizer state.
    """
    state = optim_state_dict.get("state", {})
    live_groups = optimizer.param_groups
    saved_groups = optim_state_dict.get("param_groups", [])
    if len(live_groups) != len(saved_groups):
        raise RuntimeError("optimizer param-group structure changed")
    for live_group, saved_group in zip(live_groups, saved_groups):
        if len(live_group["params"]) != len(saved_group["params"]):
            raise RuntimeError("optimizer parameter-group size changed")
        for param, param_id in zip(live_group["params"], saved_group["params"]):
            param_layout = getattr(param, "_uneven_bucket_layout", None)
            if param_layout is not None and param_id in state:
                _install_optimizer_value_metadata(
                    state[param_id],
                    param_layout,
                    getattr(param, "_uneven_global_size", None),
                    getattr(param, "_uneven_global_offsets", None),
                    getattr(param, "_uneven_shard_mesh", None),
                )
    return optim_state_dict


def make_uneven_dtensor(
    local_tensor: torch.Tensor,
    param_layout: BucketParamLayout,
    mesh: DeviceMesh,
    placements: Optional[Sequence[Placement]] = None,
    global_shape: Optional[Sequence[int]] = None,
    global_stride: Optional[Sequence[int]] = None,
    global_offsets: Optional[Sequence[int]] = None,
    shard_mesh: Optional[DeviceMesh] = None,
) -> DTensor:
    """Wrap an uneven (possibly empty) local shard as a global ``Shard(0)`` DTensor."""
    if tuple(local_tensor.shape) != tuple(param_layout.local_size):
        raise AssertionError(
            f"{param_layout.fqn}: local tensor shape {tuple(local_tensor.shape)} "
            f"does not match the planned {tuple(param_layout.local_size)}"
        )
    if local_tensor.device.type != mesh.device_type:
        raise ValueError(
            f"{param_layout.fqn}: local tensor device {local_tensor.device.type} "
            f"does not match mesh device {mesh.device_type}"
        )
    if tuple(local_tensor.stride()) != tuple(param_layout.local_stride):
        raise ValueError(
            f"{param_layout.fqn}: local tensor stride {tuple(local_tensor.stride())} "
            f"does not match the planned {tuple(param_layout.local_stride)}"
        )
    if placements is None:
        if mesh.ndim != 1:
            raise ValueError("placements are required for a multi-dimensional mesh")
        placements = (Shard(0),)
    elif len(placements) != mesh.ndim:
        raise ValueError("placements must match mesh dimensions")
    dtensor = DTensor.from_local(
        local_tensor,
        mesh,
        placements,
        run_check=False,
        shape=torch.Size(global_shape or param_layout.orig_size),
        stride=tuple(global_stride or param_layout.orig_stride),
    )
    return install_uneven_chunk_metadata(
        dtensor, param_layout, global_shape, global_offsets, shard_mesh
    )
