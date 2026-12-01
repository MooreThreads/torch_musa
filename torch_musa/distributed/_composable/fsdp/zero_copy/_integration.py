"""FSDP2 lifecycle integration for bucket-backed uneven sharding."""

# pylint: disable=protected-access,too-many-instance-attributes,missing-function-docstring,C0301,C0103

import contextlib
import gc
import warnings
from bisect import bisect_right
from itertools import accumulate
from contextvars import ContextVar
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.utils import swap_tensors
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    HSDPMeshInfo,
    DDPMeshInfo,
    TrainingState,
    _to_dtype_if_needed,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    FSDPParamGroup,
)
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    _get_gradient_divide_factors,
    _div_if_needed,
)
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
from torch.distributed.fsdp._fully_shard._fully_shard import FSDPModule
from torch.profiler import record_function

from ._bucket_layout import (
    ParamSpec,
    get_layout_planner,
)
from ._eligibility import (
    _fsdp_param_has_allgather_extension,
    group_eligibility,
)
from ._uneven_dtensor import (
    copy_uneven_metadata,
    install_uneven_chunk_metadata,
    install_uneven_optimizer_state_dict_metadata,
    make_uneven_dtensor,
)
from ._state_dict import apply_state_dict_patches
from ._atomicity_aware_bucket_layout_api import (
    AtomicityAwareBucketLayoutPlanner,
    PaddingFreeBucketLayout,
)

_PATCHED = False
_ORIGINAL_METHODS = {}
# Prevent zero-copy materialization while canonical FSDP2 shards are transformed.
_ZERO_COPY_MATERIALIZATION_GUARD_DEPTH = ContextVar(
    "zero_copy_materialization_guard_depth", default=0
)
MAX_PADDING_RATIO = 0.10
_MAX_INFLIGHT_ALL_REDUCE_BUFFERS = 2


@dataclass(frozen=True)
class AllGatherVParamMeta:
    wire_dtype: torch.dtype
    wire_itemsize: int
    full_byte_offset: int
    full_nbytes: int
    local_byte_offset: int
    local_nbytes: int
    needs_post_all_gather: bool


@dataclass(frozen=True)
class AllGatherVWireLayout:
    rank_byte_counts: tuple[int, ...]
    full_nbytes: int
    param_metas: tuple[AllGatherVParamMeta, ...]


def plan_all_gather_v_wire_layout(
    layout, wire_dtypes: Sequence[torch.dtype], needs_post_all_gather: Sequence[bool]
) -> AllGatherVWireLayout:
    """Pack logical parameter shards into a byte layout for all-gather-v.

    Input sequences follow ``layout.param_layouts`` order. Parameters are packed
    in logical offset order, replacing logical padding with wire-dtype alignment.
    Returns per-rank byte counts and parameter metadata sorted by ``param_index``;
    full offsets are relative to the output bucket, local offsets to this rank's
    send segment.
    """
    entries = sorted(
        zip(layout.param_layouts, wire_dtypes, needs_post_all_gather),
        key=lambda entry: entry[0].global_offset,
    )

    # Phase 1: full wire layout
    metas_by_index = {}
    byte_cursor = 0
    previous_global_end = 0
    for placement, wire_dtype, needs_post in entries:
        if placement.global_offset < previous_global_end:
            raise ValueError("bucket parameters overlap in logical layout")
        wire_itemsize = wire_dtype.itemsize
        alignment_nbytes = (-byte_cursor) % wire_itemsize
        byte_cursor += alignment_nbytes
        full_byte_offset = byte_cursor
        full_nbytes = placement.numel * wire_itemsize
        byte_cursor += full_nbytes
        metas_by_index[placement.param_index] = (
            wire_dtype,
            wire_itemsize,
            full_byte_offset,
            full_nbytes,
            alignment_nbytes,
            needs_post,
        )
        previous_global_end = placement.global_end

    # Phase 2: rank-local send layouts
    rank_numels = (
        layout.rank_numels
        if isinstance(layout, PaddingFreeBucketLayout)
        else (layout.local_numel,) * layout.world_size
    )
    rank_offsets = tuple(accumulate(rank_numels, initial=0))
    rank_byte_counts = []
    local_offsets = {}
    for rank in range(layout.world_size):
        rank_begin, rank_end = rank_offsets[rank : rank + 2]
        rank_cursor = 0
        for placement, _, _ in entries:
            (
                _,
                wire_itemsize,
                _,
                _,
                alignment_nbytes,
                _,
            ) = metas_by_index[placement.param_index]
            alignment_owner = min(
                layout.world_size - 1,
                bisect_right(rank_offsets, placement.global_offset) - 1,
            )
            if alignment_owner == rank:
                rank_cursor += alignment_nbytes

            begin = max(rank_begin, placement.global_offset)
            end = min(rank_end, placement.global_end)
            # This rank may not own any logical elements of this parameter.
            if begin >= end:
                continue
            local_nbytes = (end - begin) * wire_itemsize
            if rank == layout.rank:
                local_offsets[placement.param_index] = (
                    rank_cursor,
                    local_nbytes,
                )
            rank_cursor += local_nbytes
        rank_byte_counts.append(rank_cursor)

    if sum(rank_byte_counts) != byte_cursor:
        raise AssertionError(
            "wire layout rank byte counts do not cover the packed payload: "
            f"counts={rank_byte_counts}, full_nbytes={byte_cursor}"
        )

    # Phase 3: metadata for current rank
    param_metas = []
    for placement in sorted(
        layout.param_layouts, key=lambda placement: placement.param_index
    ):
        (
            wire_dtype,
            wire_itemsize,
            full_offset,
            full_nbytes,
            _,
            needs_post,
        ) = metas_by_index[placement.param_index]
        local_offset, local_nbytes = local_offsets.get(placement.param_index, (0, 0))
        if local_nbytes != placement.local_numel * wire_itemsize:
            raise AssertionError(
                f"local wire bytes do not match {placement.fqn} shard: "
                f"got {local_nbytes}, expected "
                f"{placement.local_numel * wire_itemsize}"
            )
        param_metas.append(
            AllGatherVParamMeta(
                wire_dtype,
                wire_itemsize,
                full_offset,
                full_nbytes,
                local_offset,
                local_nbytes,
                needs_post,
            )
        )

    return AllGatherVWireLayout(
        tuple(rank_byte_counts), byte_cursor, tuple(param_metas)
    )


def _get_zero_copy_gradient_divide_factors(
    reduce_scatter_group: dist.ProcessGroup | None,
    all_reduce_group: dist.ProcessGroup | None,
    reduce_dtype: torch.dtype,
    device_type: str = "",
    factor: float | None = None,
    force_sum_reduction_for_comms: bool = False,
) -> tuple:
    """Move force-sum normalization into the fused gradient pack."""
    if not force_sum_reduction_for_comms:
        return _get_gradient_divide_factors(
            reduce_scatter_group,
            all_reduce_group,
            reduce_dtype,
            device_type,
            factor,
            force_sum_reduction_for_comms,
        )

    if reduce_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            "zero-copy force-sum reduction only supports float32 and "
            f"bfloat16, but got {reduce_dtype}"
        )

    if factor is None:
        factor = 1
        if reduce_scatter_group is not None:
            factor *= reduce_scatter_group.size()
        if all_reduce_group is not None:
            factor *= all_reduce_group.size()
        factor = float(factor)
    return factor, None, dist.ReduceOp.SUM, dist.ReduceOp.SUM


class _FullParamState(NamedTuple):
    buffer: torch.Tensor
    completion_event: Optional[torch.Event]


class _ZeroCopyReduceScatterState(NamedTuple):
    """Own the reduce-scatter input and its cross-stream gradient sources.

    Gradient packing runs on the reduce-scatter stream optionally. The source gradients
    are normally allocated/produced on the compute stream, so their Python
    owners must survive until that stream has finished reading them.
    """

    reduce_scatter_input: torch.Tensor
    event: Optional[torch.Event]
    grad_sources: tuple[torch.Tensor, ...]


class _ZeroCopyAllReduceState(NamedTuple):
    buffer: torch.Tensor
    event: torch.Event
    allocation_stream: torch.Stream


def _release_all_reduce_states(comm_ctx, keep=0):
    states = getattr(comm_ctx, "_zero_copy_all_reduce_states", [])
    while len(states) > keep:
        state = states[0]
        # Order reuse on the allocation stream before returning the block to
        # its pool. Rank-local event polling would make symmetric reuse diverge.
        state.allocation_stream.wait_event(state.event)
        states.pop(0)
        del state


class _SharedFullBucketManager:
    """Roll physical full-bucket allocations between stable runtime tensors.

    The manager orders the completion event and releases bucket during backward
    immediately while preserving forward rolling.
    """

    def __init__(self, comm_ctx):
        self.comm_ctx = comm_ctx
        self._retired: Optional[_FullParamState] = None

    def _wait_for_completion(self, event):
        if event:
            self.comm_ctx.all_gather_stream.wait_event(event)

    def release_retired(self):
        if state := self._retired:
            self._wait_for_completion(state.completion_event)
            # The bucket is reclaimable now; resize storage to 0 so stray Tensor
            # references cannot keep the memory alive.
            state.buffer.untyped_storage().resize_(0)
        self._retired = None

    def acquire(self, runtime):
        needed = (
            runtime.wire_layout.full_nbytes
            if runtime.wire_layout is not None
            else runtime.layout.bucket_numel
        )
        # view tensor as torch.uint8 if allgather params have different dtypes
        dtype = torch.uint8 if runtime.wire_layout is not None else runtime.param_dtype
        with torch.musa.stream(self.comm_ctx.all_gather_stream):
            if runtime.full_param is None:
                buffer = runtime.group._all_gather_comm.allocate(
                    (needed,), dtype=dtype, device=runtime.device
                )
            else:
                buffer = runtime.full_param
                if buffer.dtype != dtype or buffer.numel() != needed:
                    raise RuntimeError(
                        "zero-copy full bucket metadata changed after initialization"
                    )
                if self._retired is not None and self._retired.buffer is buffer:
                    self._wait_for_completion(self._retired.completion_event)
                    self._retired = None
                storage = buffer.untyped_storage()
                expected_nbytes = buffer.numel() * buffer.element_size()
                # A retained retired bucket may still have its allocation. It
                # is valid to reacquire it without resizing in that case.
                if storage.size() == 0:
                    alloc_ctx = contextlib.nullcontext()
                    if mem_pool := getattr(
                        runtime.group._all_gather_comm, "_mem_pool", None
                    ):
                        alloc_ctx = torch.musa.use_mem_pool(mem_pool)
                    with alloc_ctx:
                        storage.resize_(expected_nbytes)
                elif storage.size() != expected_nbytes:
                    raise RuntimeError(
                        "zero-copy full bucket has an unexpected storage size: "
                        f"got {storage.size()}, expected {expected_nbytes}"
                    )
        return buffer

    def release(self, buffer, release_event, retain):
        self.release_retired()
        if retain:
            self._retired = _FullParamState(buffer, release_event)
        else:
            self._wait_for_completion(release_event)
            buffer.untyped_storage().resize_(0)


def _get_bucket_manager(comm_ctx):
    manager = getattr(comm_ctx, "bucket_manager", None)
    if manager is None:
        manager = _SharedFullBucketManager(comm_ctx)
        comm_ctx.bucket_manager = manager
    return manager


def _plan_zero_copy_layout(group: FSDPParamGroup, *, rank_loads=None):
    shard_group = group._all_gather_process_group
    specs = [
        ParamSpec(
            fsdp_param._param_fqn or f"param_{index}",
            fsdp_param._orig_size,
            fsdp_param._contiguous_orig_stride,
        )
        for index, fsdp_param in enumerate(group.fsdp_params)
    ]

    planner = get_layout_planner(specs)
    load_kwargs = (
        {"rank_loads": rank_loads}
        if isinstance(planner, AtomicityAwareBucketLayoutPlanner)
        and planner.padding_free
        else {}
    )
    layout = planner.plan(
        specs,
        shard_group,
        replica_group=(
            group._all_reduce_process_group
            if isinstance(group.mesh_info, HSDPMeshInfo)
            else None
        ),
        module_fqn=group._module_fqn or "",
        device=group.device,
        **load_kwargs,
    )

    if isinstance(layout, PaddingFreeBucketLayout):
        # Fail before migrating or rebinding any parameters.
        from ..custom_overlap_patch import (  # pylint: disable=import-outside-toplevel
            IntraNodeLowContentionCommAllGather,
            IntraNodeLowContentionCommReduceScatter,
        )

        if not isinstance(
            group._all_gather_comm, IntraNodeLowContentionCommAllGather
        ) or not isinstance(
            group._reduce_scatter_comm, IntraNodeLowContentionCommReduceScatter
        ):
            raise RuntimeError("padding-free zero-copy FSDP requires COMM_TYPE=1")
    return layout


def _dtensor_metadata(fsdp_param, placement):
    """Return global DTensor metadata for one bucket-backed local shard."""
    if not fsdp_param.is_dtensor:
        return placement.orig_size, placement.orig_stride, None

    tp_spec = fsdp_param._unsharded_dtensor_spec
    tensor_meta = tp_spec.tensor_meta
    tp_local_shape, tp_global_offsets = compute_local_shape_and_global_offset(
        tensor_meta.shape,
        tp_spec.mesh,
        tp_spec.placements,
    )
    if tuple(tp_local_shape) != tuple(placement.orig_size):
        raise ValueError(
            f"{fsdp_param._param_fqn}: TP-local shape {tuple(tp_local_shape)} "
            f"does not match FSDP-local parameter shape {tuple(placement.orig_size)}"
        )
    global_offsets = list(tp_global_offsets)
    global_offsets[fsdp_param.fsdp_placement.dim] += placement.global_dim0_offset
    return tensor_meta.shape, tensor_meta.stride, tuple(global_offsets)


def _wrap_tp_local_tensor(fsdp_param, local_tensor):
    """Restore the TP DTensor wrapper around an FSDP-unsharded local tensor."""
    if not fsdp_param.is_dtensor:
        return local_tensor
    tp_spec = fsdp_param._unsharded_dtensor_spec
    return DTensor.from_local(
        local_tensor,
        tp_spec.mesh,
        tp_spec.placements,
        run_check=False,
        shape=tp_spec.tensor_meta.shape,
        stride=tp_spec.tensor_meta.stride,
    )


def _set_unsharded_local_tensor(fsdp_param, local_tensor):
    unsharded_param = fsdp_param._unsharded_param
    if isinstance(unsharded_param, DTensor):
        unsharded_param._local_tensor.data = local_tensor
    else:
        unsharded_param.data = local_tensor


def _extension_wire_dtype(fsdp_param) -> torch.dtype:
    local_tensor = fsdp_param._sharded_local_tensor
    for name in ("_dtype", "_data", "_tensor"):
        value = getattr(local_tensor, name, None)
        if isinstance(value, torch.dtype):
            return value
        if isinstance(value, torch.Tensor):
            return value.dtype
    raise RuntimeError(
        f"{fsdp_param._param_fqn}: cannot determine the all-gather wire dtype"
    )


def _rebind_extension_tensor(fsdp_param, local_tensor):
    inner_tensor = fsdp_param._sharded_local_tensor
    if hasattr(inner_tensor, "_tensor"):
        # Recreate the TensorSubclass so the payload aliases full bucket storage.
        return type(inner_tensor)(
            local_tensor,
            inner_tensor._linear_mm_config,
            inner_tensor._dtype,
            getattr(inner_tensor, "_precomputed_scale", None),
        )
    raise RuntimeError(
        f"{fsdp_param._param_fqn}: unsupported extension storage; "
        "expected a tensor-backed extension"
    )


class ZeroCopyFSDPGroupRuntime:
    """Owns all bucket storage and state for one FSDP parameter group."""

    def __init__(self, group: FSDPParamGroup, layout):
        if not group.fsdp_params:
            raise RuntimeError("zero-copy runtime requires a non-empty FSDPParamGroup")
        self.group: FSDPParamGroup = group
        # TODO(mingyuan.wang): more experiments need to be done to verify this overlap effectiveness
        self.enable_gradient_pack_overlap = True
        self.bucket_manager = _get_bucket_manager(group.comm_ctx)
        if not hasattr(group.comm_ctx, "_zero_copy_all_reduce_states"):
            group.comm_ctx._zero_copy_all_reduce_states = []
        first_fsdp_param = group.fsdp_params[0]
        self.orig_dtype = (
            group._orig_dtype
            if group._orig_dtype is not None
            else first_fsdp_param.orig_dtype
        )
        self.layout = layout

        # note(use-compact-grad-for-padding-free-layout): Padding-free reduce-scatter uses a symmetric output buffer sized for the
        # largest rank-local shard. When shard sizes differ, keep the valid local
        # gradient in a compact rank-sized buffer: a narrow view still retains the
        # oversized backing storage, which would otherwise be held by param.grad.
        # Compact the result on every rank, including the largest-shard rank, so all
        # ranks follow the same communication-buffer lifetime.
        #
        # Compact gradients use the current stream by default. They can be allocated
        # on the reduce-scatter stream to reduce compute-stream allocator fragmentation,
        # at the cost of potentially higher communication-stream memory usage. Enable
        # this only after measuring the target workload.
        self._use_padding_free_layout = isinstance(layout, PaddingFreeBucketLayout)
        self._use_compact_grad = (
            self._use_padding_free_layout and len(set(self.layout.rank_numels)) != 1
        )
        self.allocate_compact_grad_on_rs_stream = False

        self.fsdp_params = tuple(
            group.fsdp_params[placement.param_index]
            for placement in self.layout.param_layouts
        )

        self.device = group.device
        self.param_dtype = (
            first_fsdp_param.param_dtype
            if first_fsdp_param.param_dtype is not None
            else self.orig_dtype
        )
        # ``self.wire_layout`` describes the layout used for low-precision parameter
        # all-gather (currently FP8). It differs from ``self.layout``, which assumes
        # all parameters share the same dtype.
        # TODO(mingyuan.wang): maybe we could unify these two layouts.
        self.wire_layout = None
        self._wire_meta_by_index = {}
        if any(
            _fsdp_param_has_allgather_extension(fsdp_param._sharded_local_tensor)
            for fsdp_param in self.fsdp_params
        ):
            wire_dtypes = []
            needs_post = []
            for placement in self.layout.param_layouts:
                fsdp_param = group.fsdp_params[placement.param_index]
                has_extension = _fsdp_param_has_allgather_extension(
                    fsdp_param._sharded_local_tensor
                )
                if has_extension:
                    wire_dtype = _extension_wire_dtype(fsdp_param)
                else:
                    wire_dtype = self.param_dtype
                wire_dtypes.append(wire_dtype)
                needs_post.append(has_extension)
            self.wire_layout = plan_all_gather_v_wire_layout(
                self.layout, wire_dtypes, needs_post
            )
            # Parameter traversal order can differ from global layout order, so use
            # the stable planner index rather than relying on positional matching.
            self._wire_meta_by_index = {
                placement.param_index: self.wire_layout.param_metas[index]
                for index, placement in enumerate(
                    sorted(
                        self.layout.param_layouts,
                        key=lambda placement: placement.param_index,
                    )
                )
            }
        # Stable original-dtype local master bucket for this group's shards.
        # TODO(mingyuan.wang): always use group._all_gather_comm.allocate also should be fine ?
        master_allocate_fn = (
            torch.empty
            if self._use_padding_free_layout
            else group._all_gather_comm.allocate
        )
        self.local_master_bucket = master_allocate_fn(
            (self.layout.local_numel,),
            dtype=self.orig_dtype,
            device=self.device,
        )
        # Tensor/StorageImpl identity is stable per group.
        self.full_param = None
        # Distinguish a stable Tensor that owns an active allocation from one
        # that is currently sharded or retained by the manager.
        self._full_param_active = False
        # A recorded event marks an all-gather awaiting unshard finalization.
        self._all_gather_event = None
        self._all_gather_work = None

        # Keep one view per parameter so its Tensor identity remains stable
        # while the underlying full-param storage is resized.
        self._wire_views_by_index = {}
        self._wire_outputs_initialized = False
        self._lazy_postdivide_factor = None
        self._lazy_grad_allocation_stream = None
        self._migrate_from_canonical_shards()
        self._bind_parameters()
        self._register_state_dict_post_hooks()

    def _register_state_dict_post_hooks(self):
        """Register one save hook per owning module, including shared aliases.

        Restore uneven metadata and repair transient values after native export.
        Native FSDP pre-save hooks already perform the sharded transition.
        """
        module_entries = {}
        for fsdp_param, placement in zip(self.fsdp_params, self.layout.param_layouts):
            module_info = fsdp_param._module_info
            module_params = [(module_info.module, module_info.param_name)]
            module_params.extend(
                zip(module_info.shared_modules, module_info.shared_param_names)
            )
            for module, param_name in module_params:
                module_entries.setdefault(module, []).append(
                    (fsdp_param, placement, param_name)
                )

        for module, entries in module_entries.items():
            entries = tuple(entries)

            def post_hook(_module, state_dict, prefix, _metadata, entries=entries):
                self._write_state_dict_entries(state_dict, prefix, entries)

            module.register_state_dict_post_hook(post_hook)

    @torch.no_grad()
    def _write_state_dict_entries(self, state_dict, prefix, entries):
        """Restore shard metadata and repair canonical entries from the current bucket."""
        for fsdp_param, placement, param_name in entries:
            key = prefix + param_name
            if key not in state_dict:
                continue
            global_shape, global_stride, global_offsets = _dtensor_metadata(
                fsdp_param, placement
            )
            value = state_dict[key]
            # Detached values lose instance metadata, including shared aliases
            # and exports whose prefix differs from the canonical FQN.
            if isinstance(value, DTensor):
                install_uneven_chunk_metadata(
                    value,
                    placement,
                    global_shape,
                    global_offsets,
                    fsdp_param.shard_mesh,
                )

            fqn = getattr(fsdp_param, "_param_fqn", None)
            # Only the module owning the canonical FQN may write the value. A
            # tied-parameter alias can otherwise overwrite the owner's entry.
            if fqn != key:
                continue

            # Parameter/FSDPParam TensorImpls may be rebound by transition
            # machinery, The runtime-owned master bucket is the stable source
            # of truth.
            local_data = self._local_view(self.local_master_bucket, placement)

            if isinstance(value, DTensor):
                value_local = value.to_local()
                if (
                    tuple(value_local.shape) == tuple(local_data.shape)
                    and value_local.dtype == local_data.dtype
                    and tuple(value_local.stride()) == tuple(local_data.stride())
                    and (
                        local_data.numel() == 0
                        or value_local.data_ptr() == local_data.data_ptr()
                    )
                ):
                    # Module._save_to_state_dict() already detached the
                    # canonical sharded parameter. Preserve that object and
                    # its metadata instead of constructing another DTensor.
                    continue

            sharded_value = make_uneven_dtensor(
                local_data,
                placement,
                fsdp_param._spmd_mesh,
                fsdp_param._spmd_placements,
                global_shape,
                global_stride,
                global_offsets,
                fsdp_param.shard_mesh,
            )
            state_dict[key] = sharded_value

    @torch.no_grad()
    def _make_unsharded_placeholder(self, fsdp_param):
        return nn.Parameter(
            _wrap_tp_local_tensor(
                fsdp_param,
                torch.empty(0, dtype=self.param_dtype, device=self.device),
            ),
            requires_grad=fsdp_param.sharded_param.requires_grad,
        )

    @torch.no_grad()
    def to_sharded(self):
        """Transition the complete group to its bucket-backed sharded state.

        The group state is the commit marker: parameter states and all module
        attributes are updated first, and only then is the group marked
        sharded. Consequently, repeated FSDP2 state-dict pre-hooks take the
        same constant-time short circuit as canonical FSDP2.
        """
        if self.group.is_sharded:
            return
        if not self.group.is_unsharded:
            raise AssertionError(
                f"cannot transition zero-copy group from "
                f"{self.group._sharded_state} to SHARDED"
            )
        for fsdp_param in self.fsdp_params:
            fsdp_param._setattr_on_modules(fsdp_param.sharded_param)
            fsdp_param.sharded_state = ShardedState.SHARDED
        self.group._sharded_state = ShardedState.SHARDED
        self._release_active_buckets()

    @torch.no_grad()
    def _release_active_buckets(self):
        if self._full_param_active:
            release_event = self.group.device_handle.Event()
            release_event.record(self.group.device_handle.current_stream())
            self.bucket_manager.release(
                self.full_param,
                release_event,
                retain=self.group._training_state == TrainingState.FORWARD,
            )
            self._full_param_active = False

    @torch.no_grad()
    def _migrate_from_canonical_shards(self):
        self.local_master_bucket.zero_()
        process_group = self.group._all_gather_process_group
        world_size = process_group.size()
        migration_inputs = []
        local_numels = []
        for fsdp_param in self.fsdp_params:
            canonical_local = fsdp_param._sharded_param_data
            migration_inputs.append(canonical_local.reshape(-1))
            local_numels.append(canonical_local.numel())
        migration_input = torch.empty(
            (sum(local_numels),), dtype=self.orig_dtype, device=self.device
        )
        offset = 0
        for tensor in migration_inputs:
            next_offset = offset + tensor.numel()
            migration_input.narrow(0, offset, tensor.numel()).copy_(tensor)
            offset = next_offset
        gathered = torch.empty(
            (migration_input.numel() * world_size,),
            dtype=self.orig_dtype,
            device=self.device,
        )
        dist.all_gather_into_tensor(
            gathered, migration_input, group=process_group, async_op=False
        )
        offset = 0
        total_local_numel = migration_input.numel()
        for placement, local_numel in zip(self.layout.param_layouts, local_numels):
            # Copy the zero-copy rank intersection directly from the canonical
            # rank-major all-gather result. Avoid materializing another full
            # parameter-sized temporary for every parameter.
            src_param_offset = placement.param_flat_begin
            dst_bucket_offset = placement.local_bucket_offset
            remaining = placement.local_numel
            while remaining:
                src_rank, src_rank_offset = divmod(src_param_offset, local_numel)
                copy_numel = min(remaining, local_numel - src_rank_offset)
                src_offset = src_rank * total_local_numel + offset + src_rank_offset
                self.local_master_bucket.narrow(0, dst_bucket_offset, copy_numel).copy_(
                    gathered.narrow(0, src_offset, copy_numel)
                )
                src_param_offset += copy_numel
                dst_bucket_offset += copy_numel
                remaining -= copy_numel
            offset += local_numel

    def _local_view(self, buffer, placement):
        if placement.local_numel == 0 and not self._use_padding_free_layout:
            return buffer.new_empty(placement.local_size)
        # Empty compact shards retain the backing too, keeping symmetric-pool
        # allocation lifetimes consistent with ranks that own parameter data.
        return buffer.as_strided(
            placement.local_size,
            placement.local_stride,
            placement.local_bucket_offset,
        )

    def _full_view(self, buffer, placement):
        return buffer.narrow(0, placement.global_offset, placement.numel).view(
            placement.orig_size
        )

    @torch.no_grad()
    def _bind_parameters(self, *, initialize=True):
        for fsdp_param, placement in zip(self.fsdp_params, self.layout.param_layouts):
            local_view = self._local_view(self.local_master_bucket, placement)
            sharded_local_tensor = (
                _rebind_extension_tensor(fsdp_param, local_view)
                if _fsdp_param_has_allgather_extension(fsdp_param._sharded_local_tensor)
                else local_view
            )
            global_shape, global_stride, global_offsets = _dtensor_metadata(
                fsdp_param, placement
            )
            sharded_dtensor = make_uneven_dtensor(
                sharded_local_tensor,
                placement,
                fsdp_param._spmd_mesh,
                fsdp_param._spmd_placements,
                global_shape,
                global_stride,
                global_offsets,
                fsdp_param.shard_mesh,
            )
            sharded_param = fsdp_param.sharded_param
            replacement = nn.Parameter(
                sharded_dtensor, requires_grad=sharded_param.requires_grad
            )
            if not initialize and sharded_param.grad is not None:
                sharded_grad = sharded_param.grad
                sharded_param.grad = None
                replacement.grad = sharded_grad
            # we need to preserve parameter identity for existing references, such as owned by optimizer.
            swap_tensors(sharded_param, replacement)
            copy_uneven_metadata(sharded_dtensor, sharded_param)
            fsdp_param._sharded_param_data = local_view.reshape(-1)
            fsdp_param.sharded_size = placement.local_size
            fsdp_param.contiguous_sharded_stride = placement.local_stride
            fsdp_param._sharding_spec = sharded_dtensor._spec
            if initialize:
                fsdp_param._unsharded_param = self._make_unsharded_placeholder(
                    fsdp_param
                )
            else:
                _set_unsharded_local_tensor(
                    fsdp_param,
                    torch.empty(0, dtype=self.param_dtype, device=self.device),
                )
            fsdp_param._setattr_on_modules(sharded_param)
            fsdp_param.sharded_state = ShardedState.SHARDED
        self._parameters_need_rebind = True
        self.group._sharded_state = ShardedState.SHARDED

    @torch.no_grad()
    def finish_apply(self):
        """Migrate transformed shards back into the bucket and restore DTensors."""
        local_tensors = []
        for fsdp_param, placement in zip(self.fsdp_params, self.layout.param_layouts):
            sharded_param = fsdp_param.sharded_param
            if not isinstance(sharded_param, DTensor):
                raise TypeError(
                    f"{fsdp_param._param_fqn}: module transformation replaced "
                    "the FSDP2 DTensor parameter"
                )
            local_tensor = sharded_param._local_tensor
            if tuple(local_tensor.shape) != tuple(placement.local_size):
                raise ValueError(
                    f"{fsdp_param._param_fqn}: transformed local shape "
                    f"{tuple(local_tensor.shape)} does not match zero-copy layout "
                    f"{tuple(placement.local_size)}"
                )
            if local_tensor.device != self.device:
                raise ValueError(
                    "zero-copy FSDP2 module transformations must keep parameters "
                    f"on mesh device {self.device}, but got {local_tensor.device}"
                )
            local_tensors.append(local_tensor)

        self.group._init_mp_dtypes()
        first_fsdp_param = self.fsdp_params[0]
        self.orig_dtype = (
            self.group._orig_dtype
            if self.group._orig_dtype is not None
            else first_fsdp_param.orig_dtype
        )
        self.param_dtype = first_fsdp_param.param_dtype or self.orig_dtype
        # Module dtype conversions do not transform the runtime-owned full bucket.
        if (
            self.wire_layout is None
            and self.full_param is not None
            and self.full_param.dtype != self.param_dtype
        ):
            self.bucket_manager.release_retired()
            self.full_param = None

        aliases_master = all(
            local_tensor.dtype == self.local_master_bucket.dtype
            and (
                placement.local_numel == 0
                or local_tensor.data_ptr()
                == self.local_master_bucket.data_ptr()
                + placement.local_bucket_offset
                * self.local_master_bucket.element_size()
            )
            for local_tensor, placement in zip(local_tensors, self.layout.param_layouts)
        )
        if not aliases_master:
            master_allocate_fn = (
                torch.empty
                if self._use_padding_free_layout
                else self.group._all_gather_comm.allocate
            )
            new_master = master_allocate_fn(
                (self.layout.local_numel,),
                dtype=self.orig_dtype,
                device=self.device,
            )
            new_master.zero_()
            for local_tensor, placement in zip(
                local_tensors, self.layout.param_layouts
            ):
                self._local_view(new_master, placement).copy_(local_tensor)
            self.local_master_bucket = new_master

        self._bind_parameters(initialize=False)

    def unshard(self, async_op=False):
        """Launch all-gather for the current group when it is sharded.

        Only ``async_op=False`` is supported, including calls from public
        ``FSDPModule.unshard`` and automatic unsharding. Unlike native FSDP's
        async mode, zero-copy keeps bucket allocation, copy-in, communication,
        and reuse ordered on the all-gather stream. With symmetric-memory
        backends, buckets belong to a private pool: moving their allocations
        to the compute stream would not let them reuse default-pool memory.
        We therefore keep a single stream-ordering policy instead of exposing
        an async mode that provides no such memory-reuse benefit.

        ``wait_for_unshard`` orders parameter use on the consuming stream, so
        communication-compute overlap remains supported with ``async_op=False``.

        Raises:
            RuntimeError: If ``async_op=True``, before changing runtime state
                or allocating a full bucket.
        """
        if async_op:
            raise RuntimeError("zero-copy FSDP does not support unshard(async_op=True)")
        if self._all_gather_event is not None:
            return
        if self.group.is_sharded:
            comm_stream = self.group.comm_ctx.all_gather_stream
            if self.group._training_state not in (
                TrainingState.FORWARD,
                TrainingState.PRE_BACKWARD,
            ):
                # Explicit unshard may precede root pre-forward's stream ordering.
                comm_stream.wait_stream(self.group.device_handle.current_stream())
            if not self._full_param_active:
                self.full_param = self.bucket_manager.acquire(self)
                self._full_param_active = True
            if self.wire_layout is not None:
                self._unshard_wire()
                return
            if self._parameters_need_rebind:
                for fsdp_param, placement in zip(
                    self.fsdp_params, self.layout.param_layouts
                ):
                    full_view = self._full_view(self.full_param, placement)
                    # Bind once to this group's persistent full-bucket storage.
                    _set_unsharded_local_tensor(fsdp_param, full_view)
                self._parameters_need_rebind = False
            with torch.musa.stream(comm_stream):
                if self._use_padding_free_layout:
                    # note(mingyuan.wang): we are using inplace all-gather-v in padding_free mode,
                    # since the numel of inputs is variable.
                    local_comm = self.full_param.narrow(
                        0, self.layout.local_begin, self.layout.local_numel
                    )
                    local_comm.copy_(self.local_master_bucket)
                elif self.local_master_bucket.dtype == self.param_dtype:
                    # it's safe to consume local_master_bucket here, _root_pre_forward()
                    # already orders comm_stream after current_stream.
                    local_comm = self.local_master_bucket
                else:
                    local_comm = self.full_param.narrow(
                        0,
                        self.layout.rank * self.layout.local_numel,
                        self.layout.local_numel,
                    )
                    local_comm.copy_(self.local_master_bucket)
                if self._use_padding_free_layout:
                    self._all_gather_work = self.group._all_gather_comm(
                        self.full_param,
                        local_comm,
                        self.group._all_gather_process_group,
                        async_op=async_op,
                        recv_counts=self.layout.rank_numels,
                    )
                else:
                    self._all_gather_work = self.group._all_gather_comm(
                        self.full_param,
                        local_comm,
                        self.group._all_gather_process_group,
                        async_op=async_op,
                    )
                if self._all_gather_work is not None:
                    # Order any returned work before this stream reuses its buffers.
                    self._all_gather_work.wait()
                    self._all_gather_work = None
                event = self.group.device_handle.Event()
                event.record(comm_stream)
                self._all_gather_event = event

    @torch.no_grad()
    def wait_for_unshard(self):
        if self._all_gather_event is None:
            return
        self.group.device_handle.current_stream().wait_event(self._all_gather_event)
        if self._all_gather_work is not None:
            self._all_gather_work.wait()
            self._all_gather_work = None
        self._all_gather_event = None
        if self.wire_layout is not None:
            self._finish_wire_unshard()
        else:
            for fsdp_param in self.fsdp_params:
                fsdp_param.to_unsharded()
        self.group._sharded_state = ShardedState.UNSHARDED

    @torch.no_grad()
    def _finish_wire_unshard(self):
        for fsdp_param, placement in zip(self.fsdp_params, self.layout.param_layouts):
            meta = self._wire_meta_by_index[placement.param_index]
            wire_tensor = self._wire_views_by_index.get(placement.param_index)
            if wire_tensor is None:
                raw = self.full_param.narrow(0, meta.full_byte_offset, meta.full_nbytes)
                wire_tensor = raw.view(meta.wire_dtype).view(placement.orig_size)
                self._wire_views_by_index[placement.param_index] = wire_tensor

            if meta.needs_post_all_gather:
                extension = fsdp_param._sharded_local_tensor
                metadata = fsdp_param._extensions_data.all_gather_metadata
                if self._wire_outputs_initialized:
                    extension.fsdp_post_all_gather(
                        (wire_tensor,),
                        metadata,
                        fsdp_param.param_dtype or fsdp_param.orig_dtype,
                        out=fsdp_param._unsharded_param,
                    )
                else:
                    outputs = extension.fsdp_post_all_gather(
                        (wire_tensor,),
                        metadata,
                        fsdp_param.param_dtype or fsdp_param.orig_dtype,
                    )
                    if not isinstance(outputs, tuple) or len(outputs) != 2:
                        raise RuntimeError(
                            f"{fsdp_param._param_fqn}: fsdp_post_all_gather must "
                            "return (tensor, tensors_to_free)"
                        )
                    # Zero-copy manages full-parameter storage via bucket_manager instead of
                    # FSDPParam.free_unsharded_param(), so inner_tensors need not be retained.
                    unsharded_tensor, _ = outputs
                    fsdp_param._unsharded_param = nn.Parameter(
                        _wrap_tp_local_tensor(fsdp_param, unsharded_tensor),
                        requires_grad=fsdp_param.sharded_param.requires_grad,
                    )
                fsdp_param._extensions_data.clear()
            elif not self._wire_outputs_initialized:
                _set_unsharded_local_tensor(fsdp_param, wire_tensor)
            fsdp_param._setattr_on_modules(fsdp_param._unsharded_param)
            fsdp_param.sharded_state = ShardedState.UNSHARDED
        self._wire_outputs_initialized = True

    @torch.no_grad()
    def _unshard_wire(self):
        """Pack local parameter inputs into a uint8 bucket and launch all-gather-v.

        The wire layout supports extension-defined communication dtypes, whether
        uniform or mixed.
        """
        all_gather_stream = self.group.comm_ctx.all_gather_stream
        rank_offset = sum(self.wire_layout.rank_byte_counts[: self.layout.rank])
        local_input = self.full_param.narrow(
            0, rank_offset, self.wire_layout.rank_byte_counts[self.layout.rank]
        )
        with torch.musa.stream(all_gather_stream):
            local_input.zero_()
            copy_targets = []
            copy_sources = []
            for fsdp_param, placement in zip(
                self.fsdp_params, self.layout.param_layouts
            ):
                meta = self._wire_meta_by_index[placement.param_index]
                # For non-extension parameters, FSDPParam.all_gather_inputs
                # returns _sharded_param_data, which _bind_parameters()
                # rebinds to this placement's zero-copy local bucket view
                # rather than the original canonical padded shard.
                all_gather_inputs = fsdp_param.all_gather_inputs
                assert (
                    len(all_gather_inputs) == 1
                ), "requires exactly one all-gather input"
                input_tensor = all_gather_inputs[0]
                assert input_tensor.dtype == meta.wire_dtype
                assert input_tensor.numel() == placement.local_numel
                wire_input = input_tensor.contiguous().view(torch.uint8)
                if wire_input.numel() != meta.local_nbytes:
                    raise RuntimeError(
                        f"{fsdp_param._param_fqn}: all-gather input has "
                        f"{wire_input.numel()} bytes, expected {meta.local_nbytes}"
                    )
                copy_targets.append(
                    local_input.narrow(0, meta.local_byte_offset, meta.local_nbytes)
                )
                copy_sources.append(wire_input)
            if copy_targets:
                torch._foreach_copy_(copy_targets, copy_sources)

            # launch allGatherV
            from ..custom_overlap_patch import (  # pylint: disable=import-outside-toplevel
                IntraNodeLowContentionCommAllGather,
            )

            if isinstance(
                self.group._all_gather_comm, IntraNodeLowContentionCommAllGather
            ):
                self.group._all_gather_comm(
                    self.full_param,
                    local_input,
                    self.group._all_gather_process_group,
                    recv_counts=self.wire_layout.rank_byte_counts,
                )
            else:
                raise RuntimeError(
                    "zero copy FSDP parameter all-gather with mixed dtypes need all_gather_v"
                )
            event = self.group.device_handle.Event()
            event.record(all_gather_stream)
        self._all_gather_work = None
        self._all_gather_event = event

    @torch.no_grad()
    def reshard(self, release=None):
        release_ = self.group._reshard_after_forward if release is None else release
        if not release_:
            return
        self.to_sharded()

    def _pack_reduce_input(
        self,
        reduce_input,
        grad_sources,
        predivide_factor,
        fuse_predivide,
    ):
        """Pack gradients on ``stream``."""
        current_stream = self.group.device_handle.current_stream()
        reduce_scatter_stream = self.group.comm_ctx.reduce_scatter_stream
        if self.enable_gradient_pack_overlap:
            reduce_scatter_stream.wait_stream(current_stream)
            pack_stream = reduce_scatter_stream
        else:
            pack_stream = current_stream
        with self.group.device_handle.stream(pack_stream):
            copy_targets = []
            copy_sources = []
            zero_targets = []
            for begin, end in self.layout.padding_ranges:
                zero_targets.append(reduce_input.narrow(0, begin, end - begin))
            for grad_data, placement in zip(grad_sources, self.layout.param_layouts):
                target = reduce_input.narrow(
                    0, placement.global_offset, placement.numel
                ).view(placement.orig_size)
                if grad_data is None:
                    zero_targets.append(target)
                else:
                    copy_targets.append(target)
                    copy_sources.append(grad_data)
            if copy_targets:
                if fuse_predivide:
                    torch.ops.musa.foreach_copy_mul_(
                        copy_targets, copy_sources, 1.0 / predivide_factor
                    )
                else:
                    torch._foreach_copy_(copy_targets, copy_sources)
            if zero_targets:
                torch._foreach_zero_(zero_targets)

    @torch.no_grad()
    def post_backward(self):
        """Pack gradients and launch reduce-scatter for this group."""
        is_partial_group_backward = (
            len(self.group.modules) > 1
            and self.group._training_state == TrainingState.FORWARD
        )
        self.group._training_state = TrainingState.POST_BACKWARD

        current_stream = self.group.device_handle.current_stream()
        reduce_scatter_stream = self.group.comm_ctx.reduce_scatter_stream

        with record_function(
            self.group._with_fqn("ZeroCopyFSDP::post_backward_accumulate")
        ):
            for fsdp_param in self.group.fsdp_params:
                fsdp_param.accumulate_unsharded_grad_if_needed()
        with record_function(
            self.group._with_fqn("ZeroCopyFSDP::post_backward_reshard")
        ):
            if not self.group.reduce_grads:
                self.reshard(release=self.group.reshard_after_backward)
                for fsdp_param in self.fsdp_params:
                    fsdp_param.to_accumulated_grad_if_needed()
                return
        # Keep the gradient storages alive independently from the unsharded
        # parameters so the full-parameter bucket can be released before
        # gradient packing and reduction.
        unsharded_grads = []
        has_grad = False
        for fsdp_param in self.fsdp_params:
            grad = None
            if fsdp_param.unsharded_accumulated_grad is not None:
                grad = fsdp_param.unsharded_accumulated_grad_data
                fsdp_param.unsharded_accumulated_grad = None
            elif fsdp_param._unsharded_param.grad is not None:
                grad = fsdp_param.unsharded_grad_data
                fsdp_param._unsharded_param.grad = None
            elif (
                self.group.reduce_scatter_unused_params
                and fsdp_param.sharded_param.requires_grad
            ):
                grad = fsdp_param.unsharded_zero_grad_data
            unsharded_grads.append(grad)
            has_grad |= grad is not None
        self.reshard(release=self.group.reshard_after_backward)

        # The shared state owns the previous reduce input until its collective
        # is complete. Drop that state before allocating this group's input so
        # the allocator can reuse the released storage.
        max_input_buffers = self.group.comm_ctx.reduce_scatter_max_input_buffers
        states = self.group.comm_ctx.reduce_scatter_states
        assert self.group._num_param_groups == 1, "only single param group is supported"
        if len(states) >= max_input_buffers:
            with record_function(
                f"FSDP::post_backward_rs_wait ({self.group._module_fqn})"
            ):
                while len(states) >= max_input_buffers:
                    oldest = states.pop(0)
                    if oldest.event is not None:
                        current_stream.wait_event(oldest.event)
                    del oldest
        if not has_grad:
            return
        self.group._wait_for_post_backward()

        reduce_dtype = self.group._reduce_dtype
        if reduce_dtype is None:
            gradient_dtypes = {
                grad.dtype for grad in unsharded_grads if grad is not None
            }
            if len(gradient_dtypes) != 1:
                raise RuntimeError(
                    f"zero-copy gradients have different dtypes: {gradient_dtypes}"
                )
            reduce_dtype = next(iter(gradient_dtypes))

        _release_all_reduce_states(
            self.group.comm_ctx, keep=_MAX_INFLIGHT_ALL_REDUCE_BUFFERS - 1
        )

        # see note [use-compact-grad-for-padding-free-layout]. For uneven padding-free layouts, compact gradients use the current stream by default;
        # setting allocate_compact_grad_on_rs_stream moves their allocation to the
        # reduce-scatter stream. Other paths stay on the reduce-scatter stream.
        all_reduce_input_allocation_stream = (
            current_stream
            if self._use_compact_grad and not self.allocate_compact_grad_on_rs_stream
            else reduce_scatter_stream
        )

        all_reduce_grads = self.group.all_reduce_grads and not getattr(
            self.group, "lazy_hsdp_allreduce", False
        )
        (
            reduce_input,
            reduce_scatter_event,
            reduce_scatter_grad_sources,
            post_reduce_stream,
            self.group._post_reduce_event,
            all_reduce_input,
            all_reduce_event,
            self.group._partial_reduce_output,
        ) = self._reduce_grads(
            unsharded_grads,
            reduce_dtype,
            self.group._partial_reduce_output,
            all_reduce_grads,
            all_reduce_input_allocation_stream,
        )

        self.group.comm_ctx._last_post_reduce_events[post_reduce_stream] = (
            self.group._post_reduce_event
        )
        self.group.comm_ctx.reduce_scatter_states.append(
            _ZeroCopyReduceScatterState(
                reduce_input,
                reduce_scatter_event,
                reduce_scatter_grad_sources,
            )
        )

        if is_partial_group_backward:
            current_stream.wait_event(self.group._post_reduce_event)
        if all_reduce_input is not None:
            self.group.comm_ctx._zero_copy_all_reduce_states.append(
                _ZeroCopyAllReduceState(
                    all_reduce_input,
                    all_reduce_event,
                    all_reduce_input_allocation_stream,
                )
            )

    def _reduce_grads(
        self,
        unsharded_grads: list[torch.Tensor],
        reduce_dtype: torch.dtype,
        partial_reduce_output: torch.Tensor,  # used for HSDP
        all_reduce_grads: bool,
        all_reduce_input_allocation_stream: torch.Stream,
    ):
        current_stream = self.group.device_handle.current_stream()
        reduce_scatter_stream = self.group.comm_ctx.reduce_scatter_stream
        all_reduce_stream = self.group.comm_ctx.all_reduce_stream
        reduce_scatter_pg = self.group._reduce_scatter_process_group
        all_reduce_pg = (
            self.group._all_reduce_process_group
            if isinstance(self.group.mesh_info, (DDPMeshInfo, HSDPMeshInfo))
            else None
        )
        is_hsdp = isinstance(self.group.mesh_info, HSDPMeshInfo)
        lazy_hsdp = is_hsdp and getattr(self.group, "lazy_hsdp_allreduce", False)

        reduce_scatter_input = self.group._reduce_scatter_comm.allocate(
            (self.layout.bucket_numel,),
            dtype=reduce_dtype,
            device=self.device,
        )

        # See note [use-compact-grad-for-padding-free-layout]
        output_capacity = (
            max(self.layout.rank_numels)
            if self._use_padding_free_layout
            else self.layout.local_numel
        )
        with torch.musa.stream(reduce_scatter_stream):
            local_grad = self.group._reduce_scatter_comm.allocate(
                (output_capacity,),
                dtype=reduce_dtype,
                device=self.device,
            )
            if self._use_padding_free_layout:
                local_grad = local_grad.narrow(0, 0, self.layout.local_numel)
        compact_grad = None
        if self._use_compact_grad:
            # See note [use-compact-grad-for-padding-free-layout]
            with self.group.device_handle.stream(all_reduce_input_allocation_stream):
                compact_grad = torch.empty_like(local_grad)
        (
            predivide_factor,
            postdivide_factor,
            reduce_scatter_op,
            all_reduce_op,
        ) = _get_zero_copy_gradient_divide_factors(
            reduce_scatter_pg,
            all_reduce_pg,
            reduce_dtype,
            self.device.type,
            self.group.gradient_divide_factor,
            self.group.force_sum_reduction_for_comms,
        )
        fuse_predivide = (
            self.group.force_sum_reduction_for_comms
            and predivide_factor not in (None, 1)
        )
        self._pack_reduce_input(
            reduce_scatter_input, unsharded_grads, predivide_factor, fuse_predivide
        )
        if not self.enable_gradient_pack_overlap:
            reduce_scatter_stream.wait_stream(current_stream)

        # Keep source gradients alive while the RS stream packs them, preventing
        # later current-stream allocations from reusing their storage and racing
        # with the _pack_reduce_input's reads.
        reduce_scatter_grad_sources = (
            tuple(grad for grad in unsharded_grads if grad is not None)
            if self.enable_gradient_pack_overlap
            else ()
        )

        all_reduce_input = None
        all_reduce_event = None
        with self.group.device_handle.stream(reduce_scatter_stream):
            if not fuse_predivide:
                _div_if_needed(reduce_scatter_input, predivide_factor)
            if self._use_padding_free_layout:
                self.group._reduce_scatter_comm(
                    output_tensor=local_grad,
                    input_tensor=reduce_scatter_input,
                    recv_counts=self.layout.rank_numels,
                    group=self.group._reduce_scatter_process_group,
                    op=reduce_scatter_op,
                )
            else:
                self.group._reduce_scatter_comm(
                    output_tensor=local_grad,
                    input_tensor=reduce_scatter_input,
                    group=self.group._reduce_scatter_process_group,
                    op=reduce_scatter_op,
                )
            if compact_grad is not None:
                compact_grad.copy_(local_grad)
                local_grad = compact_grad
            reduce_scatter_event = reduce_scatter_stream.record_event()
            post_reduce_stream = reduce_scatter_stream

            if is_hsdp:
                if not all_reduce_grads:
                    if partial_reduce_output is not None:
                        partial_reduce_output += local_grad
                        if (
                            compact_grad is not None
                            and all_reduce_input_allocation_stream
                            != reduce_scatter_stream
                        ):
                            # TODO(mingyuan.wang): use another State to protect compact_grad
                            # compact_grad was allocated on a different stream, while the in-place
                            # accumulation above runs on reduce_scatter_stream. If this temporary tensor
                            # is released here, the allocator may recycle its storage before the
                            # reduce-scatter stream finishes reading it, causing a cross-stream
                            # use-after-free/data race. Retain the tensor in the reduce-scatter state and
                            # extend the event past the accumulation so its storage is released only after
                            # the stream has completed.
                            reduce_scatter_grad_sources += (compact_grad,)
                            reduce_scatter_event.record(reduce_scatter_stream)
                    else:
                        partial_reduce_output = local_grad
                        if lazy_hsdp:
                            self._lazy_postdivide_factor = postdivide_factor
                            self._lazy_grad_allocation_stream = (
                                all_reduce_input_allocation_stream
                            )

                    return (
                        reduce_scatter_input,
                        reduce_scatter_event,
                        reduce_scatter_grad_sources,
                        post_reduce_stream,
                        post_reduce_stream.record_event(),
                        all_reduce_input,
                        None,  # all_reduce_event
                        partial_reduce_output,
                    )
                # Sync gradients and consume deferred local gradients.
                if partial_reduce_output is not None:
                    local_grad += partial_reduce_output

                all_reduce_stream.wait_stream(reduce_scatter_stream)
                post_reduce_stream = all_reduce_stream
                with self.group.device_handle.stream(all_reduce_stream):
                    dist.all_reduce(
                        local_grad,
                        group=self.group._all_reduce_process_group,
                        op=all_reduce_op,
                    )
                    all_reduce_input = local_grad
                    all_reduce_event = all_reduce_stream.record_event()

        with self.group.device_handle.stream(post_reduce_stream):
            reduce_output = local_grad
            _div_if_needed(reduce_output, postdivide_factor)
            # When reduce_dtype != orig_dtype, the dtype conversion
            # returns a new allocation.
            reduce_output = _to_dtype_if_needed(reduce_output, self.group._orig_dtype)
            for fsdp_param, placement in zip(
                self.fsdp_params, self.layout.param_layouts
            ):
                sharded_grad = self._local_view(reduce_output, placement)
                global_shape, global_stride, global_offsets = _dtensor_metadata(
                    fsdp_param, placement
                )
                grad_dtensor = make_uneven_dtensor(
                    sharded_grad,
                    placement,
                    fsdp_param._spmd_mesh,
                    fsdp_param._spmd_placements,
                    global_shape,
                    global_stride,
                    global_offsets,
                    fsdp_param.shard_mesh,
                )
                if fsdp_param.sharded_param.grad is None:
                    fsdp_param.sharded_param.grad = grad_dtensor
                else:
                    if not isinstance(fsdp_param.sharded_param.grad, DTensor):
                        raise AssertionError(
                            "Expected sharded_param.grad to be DTensor, got "
                            f"{type(fsdp_param.sharded_param.grad)}"
                        )
                    fsdp_param.sharded_param.grad._local_tensor.add_(sharded_grad)

            post_reduce_event = post_reduce_stream.record_event()

        # Keep compact storage alive and order compute-stream reuse after RS post-processing.
        if (
            not is_hsdp
            and compact_grad is not None
            and all_reduce_input_allocation_stream != reduce_scatter_stream
        ):
            reduce_scatter_grad_sources += (compact_grad,)
            reduce_scatter_event = post_reduce_event

        if is_hsdp and all_reduce_input is not None:
            # Post-reduce dtype conversion and gradient publication may still consume
            # all_reduce_input buffer, so retain it until the final post-reduce event completes.
            all_reduce_event = post_reduce_event

        return (
            reduce_scatter_input,
            reduce_scatter_event,
            reduce_scatter_grad_sources,
            post_reduce_stream,
            post_reduce_event,
            all_reduce_input,
            all_reduce_event,
            None,
        )

    @torch.no_grad()
    def lazy_hsdp_all_reduce(self):
        """Submit the deferred HSDP all-reduce once per backward."""
        partial_reduce_output = self.group._partial_reduce_output
        if partial_reduce_output is None:
            return
        reduce_scatter_stream = self.group.comm_ctx.reduce_scatter_stream
        all_reduce_stream = self.group.comm_ctx.all_reduce_stream
        all_reduce_stream.wait_stream(reduce_scatter_stream)
        reduce_dtype = partial_reduce_output.dtype
        _, postdivide_factor, _, all_reduce_op = _get_zero_copy_gradient_divide_factors(
            self.group._reduce_scatter_process_group,
            self.group._all_reduce_process_group,
            reduce_dtype,
            self.device.type,
            self.group.gradient_divide_factor,
            self.group.force_sum_reduction_for_comms,
        )
        if postdivide_factor != self._lazy_postdivide_factor:
            raise AssertionError(
                "Lazy HSDP postdivide factor changed during accumulation"
            )
        with self.group.device_handle.stream(all_reduce_stream):
            dist.all_reduce(
                partial_reduce_output,
                group=self.group._all_reduce_process_group,
                op=all_reduce_op,
            )

    @torch.no_grad()
    def lazy_hsdp_update_grads(self):
        """Publish deferred HSDP reduction results as sharded gradients."""
        reduce_output = self.group._partial_reduce_output
        if reduce_output is None:
            return
        all_reduce_stream = self.group.comm_ctx.all_reduce_stream
        with self.group.device_handle.stream(all_reduce_stream):
            _div_if_needed(reduce_output, self._lazy_postdivide_factor)
            reduce_output = _to_dtype_if_needed(reduce_output, self.group._orig_dtype)
            for fsdp_param, placement in zip(
                self.fsdp_params, self.layout.param_layouts
            ):
                sharded_grad = self._local_view(reduce_output, placement)
                global_shape, global_stride, global_offsets = _dtensor_metadata(
                    fsdp_param, placement
                )
                grad_dtensor = make_uneven_dtensor(
                    sharded_grad,
                    placement,
                    fsdp_param._spmd_mesh,
                    fsdp_param._spmd_placements,
                    global_shape,
                    global_stride,
                    global_offsets,
                    fsdp_param.shard_mesh,
                )
                if fsdp_param.sharded_param.grad is None:
                    fsdp_param.sharded_param.grad = grad_dtensor
                else:
                    if not isinstance(fsdp_param.sharded_param.grad, DTensor):
                        raise AssertionError(
                            "Expected sharded_param.grad to be a DTensor"
                        )
                    fsdp_param.sharded_param.grad._local_tensor.add_(sharded_grad)
            self.group._post_reduce_event = all_reduce_stream.record_event()
            # Lazy HSDP does not overlap AR with this backward's AG. Order
            # reuse before dropping the original (possibly pre-cast) storage.
            self._lazy_grad_allocation_stream.wait_event(self.group._post_reduce_event)
            self.group.comm_ctx._last_post_reduce_events[all_reduce_stream] = (
                self.group._post_reduce_event
            )
            self.group._partial_reduce_output = None
            self._lazy_grad_allocation_stream = None


def _root_eligibility_consensus(groups, locally_eligible: bool) -> bool:
    if not dist.is_initialized():
        return locally_eligible
    flag = torch.tensor(
        int(locally_eligible), dtype=torch.int32, device=groups[0].device
    )
    dist.all_reduce(
        flag,
        op=dist.ReduceOp.MIN,
        group=groups[0]._all_gather_process_group,
    )
    if isinstance(groups[0].mesh_info, HSDPMeshInfo):
        dist.all_reduce(
            flag,
            op=dist.ReduceOp.MIN,
            group=groups[0]._all_reduce_process_group,
        )
    return bool(flag.item())


def _clear_zero_copy_migration_cache(root_state: FSDPState) -> None:
    """Release canonical-shard cache once after migrating one FSDP root."""
    if getattr(root_state, "_zero_copy_migration_cache_cleared", False):
        return
    gc.collect()
    torch.musa.empty_cache()
    root_state._zero_copy_migration_cache_cleared = True


def _materialize_zero_copy_root(root_state: FSDPState) -> None:
    enabled = getattr(root_state, "_enable_zero_copy", False)
    if any(
        getattr(state, "_enable_zero_copy", False) != enabled
        for state in root_state._state_ctx.all_states
    ):
        raise ValueError("enable_zero_copy must be consistent within one FSDP root")
    if not enabled:
        return
    if getattr(root_state, "_zero_copy_materialization_failed", False):
        raise RuntimeError(
            "zero-copy runtime construction previously failed; "
            "the FSDP root cannot be reused"
        )
    # ``all_states`` is the canonical root traversal order, so every rank
    # executes eligibility and gradient checks before planning each group.
    # FSDPState._lazy_init() deduplicates states shared by multiple modules,
    # so ``_state_ctx.all_states`` contains each state only once.
    groups = [
        state._fsdp_param_group
        for state in root_state._state_ctx.all_states
        if state._fsdp_param_group is not None and state._fsdp_param_group.fsdp_params
    ]
    materialized = [
        getattr(group, "_zero_copy_materialized", False) for group in groups
    ]
    if all(materialized):
        return

    fallback_reason = ""
    for group in groups:
        group._init_mp_dtypes()
        eligible, reason = group_eligibility(group)
        if not eligible:
            fallback_reason = f"{group._module_fqn or '<root>'}: {reason}"
            break
    if not _root_eligibility_consensus(groups, not fallback_reason):
        fallback_reason = fallback_reason or "eligibility failed on another rank"
        for group in groups:
            group._zero_copy_runtime = None
            group._zero_copy_materialized = False
            group._zero_copy_fallback_reason = reason
        warnings.warn(f"FSDP2 zero-copy root fallback: {fallback_reason}")
        return

    gradients_are_none = all(
        fsdp_param.sharded_param.grad is None
        for group in groups
        for fsdp_param in group.fsdp_params
    )
    if not _root_eligibility_consensus(groups, gradients_are_none):
        raise AssertionError(
            "zero-copy initialization requires all sharded parameter gradients to be None"
        )

    layouts = []
    rank_loads_by_group = {}
    for group in groups:
        shard_group = group._all_gather_process_group
        rank_loads = rank_loads_by_group.setdefault(
            shard_group, (0,) * dist.get_world_size(shard_group)
        )
        layout = _plan_zero_copy_layout(group, rank_loads=rank_loads)
        layouts.append(layout)
        if isinstance(layout, PaddingFreeBucketLayout):
            counts = layout.rank_numels
        else:
            # Count actual payload from legacy layouts, excluding their padding.
            counts = tuple(
                sum(
                    max(
                        0,
                        min(p.global_offset + p.numel, (rank + 1) * layout.local_numel)
                        - max(p.global_offset, rank * layout.local_numel),
                    )
                    for p in layout.param_layouts
                )
                for rank in range(layout.world_size)
            )
        rank_loads_by_group[shard_group] = tuple(
            load + count for load, count in zip(rank_loads, counts)
        )
        if layout.padding_ratio > MAX_PADDING_RATIO:
            warnings.warn(
                f"FSDP2 zero-copy bucket for {group._module_fqn or '<root>'} has "
                f"{layout.padding_numel}/{layout.bucket_numel} padding elements "
                f"({layout.padding_ratio:.3f}), exceeding the recommended "
                f"{MAX_PADDING_RATIO:.3f}; this may increase memory use",
                stacklevel=2,
            )
    try:
        for group, layout in zip(groups, layouts):
            runtime = ZeroCopyFSDPGroupRuntime(group, layout)
            group._zero_copy_runtime = runtime
            group._zero_copy_materialized = True
            group._zero_copy_fallback_reason = ""
    except Exception as error:
        root_state._zero_copy_materialization_failed = True
        raise RuntimeError(
            "zero-copy runtime construction failed after root preflight; "
            "the FSDP root cannot be reused"
        ) from error
    _clear_zero_copy_migration_cache(root_state)


def _runtime(group):
    return getattr(group, "_zero_copy_runtime", None)


@torch.no_grad()
def materialize_zero_copy(model: torch.nn.Module) -> None:
    """Materialize zero-copy groups under a fully-sharded root.

    Call after weights are materialized and before creating state snapshots.
    Before lazy initialization, the caller must identify the FSDP root.
    """
    if not isinstance(model, FSDPModule):
        raise RuntimeError(
            "materialize_zero_copy() requires the fully-sharded root module"
        )

    root_state = model._get_fsdp_state()
    if not getattr(root_state, "_enable_zero_copy", False):
        return
    if root_state._is_root is False:
        raise RuntimeError(
            "materialize_zero_copy() cannot be called on a nested FSDP module"
        )

    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        group = module._get_fsdp_state()._fsdp_param_group
        if group is not None and any(
            param.sharded_param.is_meta for param in group.fsdp_params
        ):
            raise RuntimeError(
                "materialize_zero_copy() must be called after model weights "
                "are loaded and materialized"
            )

    root_state._lazy_init()
    _materialize_zero_copy_root(root_state)


def _state_lazy_init(self):
    was_initialized = self._is_root is not None
    _ORIGINAL_METHODS["state_lazy_init"](self)
    if not was_initialized and self._is_root:
        _materialize_zero_copy_root(self)


def _unshard(self, async_op=False):
    if (runtime := _runtime(self)) is not None:
        return runtime.unshard(async_op=async_op)
    return _ORIGINAL_METHODS["unshard"](self, async_op=async_op)


def _wait_for_unshard(self):
    if (runtime := _runtime(self)) is not None:
        return runtime.wait_for_unshard()
    return _ORIGINAL_METHODS["wait_for_unshard"](self)


def _reshard(self):
    if (runtime := _runtime(self)) is not None:
        return runtime.reshard()
    return _ORIGINAL_METHODS["reshard"](self)


def _to_sharded(self):
    """Align FSDP2 state-dict pre-save hooks with zero-copy rebinding."""
    if (runtime := _runtime(self)) is not None:
        runtime.to_sharded()
        return None
    return _ORIGINAL_METHODS["to_sharded"](self)


def _fsdp_module_apply(self, *args, **kwargs):
    """Transform shards and rebuild bucket bindings using the existing layout.

    Use native FSDP behavior when no zero-copy runtime exists. Nested FSDP
    state-dict wrappers skip lazy initialization while the transform is active.
    """
    depth = _ZERO_COPY_MATERIALIZATION_GUARD_DEPTH.get()
    token = _ZERO_COPY_MATERIALIZATION_GUARD_DEPTH.set(depth + 1)
    try:
        state = self._get_fsdp_state()
        group = state._fsdp_param_group
        runtime = _runtime(group)
        if runtime is not None:
            with torch.no_grad():
                runtime.wait_for_unshard()
                runtime.to_sharded()
            # Canonical reset_sharded_param() assumes one independently padded
            # shard per parameter. Zero-copy shards are uneven bucket views, so
            # transform the module tree directly and rebuild those views below.
            result = super(FSDPModule, self)._apply(*args, **kwargs)
            runtime.finish_apply()
            return result
        return _ORIGINAL_METHODS["fsdp_module_apply"](self, *args, **kwargs)
    finally:
        _ZERO_COPY_MATERIALIZATION_GUARD_DEPTH.reset(token)


def _fsdp_module_state_dict(self, *args, **kwargs):
    """Materialize zero-copy before a pre-forward state-dict snapshot."""
    if (
        getattr(self._get_fsdp_state(), "_enable_zero_copy", False)
        and _ZERO_COPY_MATERIALIZATION_GUARD_DEPTH.get() == 0
        and all(not parameter.is_meta for parameter in self.parameters())
    ):
        self._get_fsdp_state()._lazy_init()
    return _ORIGINAL_METHODS["fsdp_module_state_dict"](self, *args, **kwargs)


def _fsdp_module_load_state_dict(self, *args, **kwargs):
    """Initialize FSDP before loading to finalize the target shard layout."""
    if _ZERO_COPY_MATERIALIZATION_GUARD_DEPTH.get() == 0 and all(
        not parameter.is_meta for parameter in self.parameters()
    ):
        self._get_fsdp_state()._lazy_init()
    return _ORIGINAL_METHODS["fsdp_module_load_state_dict"](self, *args, **kwargs)


def _post_backward(self, *unused):
    if (runtime := _runtime(self)) is not None:
        # The root callback remains responsible for groups whose inputs did not carry
        # gradients (and for the final storage cleanup).
        return runtime.post_backward()
    return _ORIGINAL_METHODS["post_backward"](self, *unused)


def _post_forward(self, module, input_, output):
    release_retired = (
        self._training_state != TrainingState.PRE_BACKWARD
        and self._state_ctx.iter_forward_root is self
    )
    output = _ORIGINAL_METHODS["post_forward"](self, module, input_, output)
    if release_retired:
        if manager := getattr(self._comm_ctx, "bucket_manager", None):
            # Root forward cleanup: release the retired full bucket now so the
            # next acquire() can reuse the same backing storage instead of
            # forcing another roll.
            manager.release_retired()
    return output


def _root_pre_forward(self, module, args, kwargs):
    is_root_forward = self._state_ctx.iter_forward_root is None
    args, kwargs = _ORIGINAL_METHODS["root_pre_forward"](self, module, args, kwargs)
    if is_root_forward:
        # Normal forward already waits for compute/optimizer. Reclaim the tail
        # here, while explicit unshard keeps it alive to preserve AR/AG overlap.
        _release_all_reduce_states(self._comm_ctx)
    return args, kwargs


def _optimizer_state_dict(self):
    """Export optimizer state and annotate DTensors with actual shard geometry.

    Newly created optimizer tensors do not inherit parameters' instance-level
    uneven metadata. After native export, attach it to matching state DTensors
    without copying or redistributing data.
    """
    state_dict = _ORIGINAL_METHODS["optimizer_state_dict"](self)
    if not any(
        getattr(param, "_uneven_bucket_layout", None) is not None
        for group in self.param_groups
        for param in group["params"]
    ):
        return state_dict
    return install_uneven_optimizer_state_dict_metadata(self, state_dict)


def apply_zero_copy_patches() -> None:
    """Install dispatching wrappers once, preserving the canonical fallback."""
    global _PATCHED
    if _PATCHED:
        return
    apply_state_dict_patches()
    for name in (
        "unshard",
        "wait_for_unshard",
        "reshard",
        "post_backward",
    ):
        _ORIGINAL_METHODS[name] = getattr(FSDPParamGroup, name)
    _ORIGINAL_METHODS["to_sharded"] = FSDPParamGroup._to_sharded
    _ORIGINAL_METHODS["state_lazy_init"] = FSDPState._lazy_init
    _ORIGINAL_METHODS["optimizer_state_dict"] = torch.optim.Optimizer.state_dict
    _ORIGINAL_METHODS["fsdp_module_apply"] = FSDPModule._apply
    _ORIGINAL_METHODS["fsdp_module_state_dict"] = nn.Module.state_dict
    _ORIGINAL_METHODS["fsdp_module_load_state_dict"] = nn.Module.load_state_dict
    _ORIGINAL_METHODS["post_forward"] = FSDPState._post_forward
    _ORIGINAL_METHODS["root_pre_forward"] = FSDPState._root_pre_forward
    FSDPParamGroup.unshard = _unshard
    FSDPParamGroup.wait_for_unshard = _wait_for_unshard
    FSDPParamGroup.reshard = _reshard
    FSDPParamGroup._to_sharded = _to_sharded
    FSDPParamGroup.post_backward = _post_backward
    FSDPState._lazy_init = _state_lazy_init
    FSDPState._post_forward = _post_forward
    FSDPState._root_pre_forward = _root_pre_forward
    torch.optim.Optimizer.state_dict = _optimizer_state_dict
    FSDPModule._apply = _fsdp_module_apply
    FSDPModule.state_dict = _fsdp_module_state_dict
    FSDPModule.load_state_dict = _fsdp_module_load_state_dict
    _PATCHED = True
