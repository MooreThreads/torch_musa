"""Custom ops for async activation offloading between GPU and CPU.

These ops encapsulate stream management internally, producing a clean 2-node
IR pattern (offload/reload + wait_tensor) similar to c10d functional collectives.

A dedicated transfer stream handles each transfer direction per device; D2H
streams are additionally separated by parameter versus activation kind.
Completion events are keyed by output tensor data_ptr() and stored in a
module-level registry, so ``torch_musa_simple_fsdp_ao.wait_tensor`` takes only the tensor itself
(plus optional ``keepalive`` and ``last_use_of_storage`` args).

Offload pattern:
    cpu_tensor = torch_musa_simple_fsdp_ao.offload(gpu_tensor)
    cpu_tensor = torch_musa_simple_fsdp_ao.wait_tensor(cpu_tensor, keepalive=gpu_tensor)
        keepalive retains the GPU tensor until the D2H copy completes.

Reload pattern:
    gpu_tensor = torch_musa_simple_fsdp_ao.reload(cpu_tensor, device)
    gpu_tensor = torch_musa_simple_fsdp_ao.wait_tensor(gpu_tensor, keepalive=cpu_tensor)
        keepalive frees the CPU tensor's storage after the H2D copy completes.

The optional ``last_use_of_storage`` arg creates a dependency on a tensor whose
storage must outlive the async transfer but is not otherwise connected by a
data-flow edge in the graph.
"""

# Shape helpers are imported when tracing needs them.
# pylint: disable=import-outside-toplevel
import os
from collections import deque

import torch
from torch._library.custom_ops import custom_op
from torch.fx import has_side_effect
from torch.multiprocessing.reductions import StorageWeakRef

# --- Global transfer streams (one per direction and device, lazily created) ---
_transfer_streams: dict[tuple[torch.device, str, str], torch.Stream] = {}
_d2h_on_comm_stream = (
    os.environ.get("TORCH_MUSA_SIMPLEFSDP_D2H_ON_COMM_STREAM", "0") == "1"
)


def _get_or_create_transfer_stream(
    device: torch.device, direction: str, transfer_kind: str = "activation"
) -> torch.Stream:
    # H2D reloads are already hidden by backward dense work. Keep one shared
    # H2D queue and only split D2H queues, where parameter and activation
    # copies otherwise head-of-line block each other's forward waits.
    stream_kind = transfer_kind if direction == "d2h" else "activation"
    key = (device, direction, stream_kind)
    if key not in _transfer_streams:
        if direction == "d2h" and _d2h_on_comm_stream:
            from torch.distributed.distributed_c10d import _get_default_group

            backend = _get_default_group()._get_backend(device)
            _transfer_streams[key] = torch.musa.ExternalStream(
                backend._get_comm_stream(device), device=device
            )
            print(
                f"[SimpleFSDP][SharedAGD2H] device={device} "
                f"stream={_transfer_streams[key].musa_stream}",
                flush=True,
            )
        else:
            _transfer_streams[key] = torch.Stream(device=device)
    return _transfer_streams[key]


# --- Pinned memory pool (avoids per-offload cudaHostAlloc overhead) ---
# Keyed by capacity and dtype. A freed slot becomes reusable only after its
# transfer completes, including when another device requests the next slot.
_pinned_pool: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
_pinned_slab_bytes = (
    int(os.environ.get("TORCH_MUSA_SIMPLEFSDP_PINNED_SLAB_MB", "1024")) * 1024**2
)
if _pinned_slab_bytes < 0 or (
    _pinned_slab_bytes and _pinned_slab_bytes & (_pinned_slab_bytes - 1)
):
    raise ValueError(
        "TORCH_MUSA_SIMPLEFSDP_PINNED_SLAB_MB must be zero or a power of two"
    )
_pool_managed_buffers: dict[int, torch.Tensor] = {}
_pinned_slabs: dict[torch.dtype, list[tuple[torch.Tensor, int]]] = {}
_pinned_slab_storages: dict[int, StorageWeakRef] = {}
_pending_pinned_buffers: list[tuple[torch.Tensor, torch.Event]] = []


def _cache_pinned_buffer(buf: torch.Tensor) -> None:
    _pinned_pool.setdefault((buf.nelement(), buf.dtype), []).append(buf)


def _maybe_pool_alloc(numel: int, dtype: torch.dtype) -> torch.Tensor:
    """Get a pinned CPU buffer from the pool (if enabled), or allocate fresh."""
    if _pinned_slab_bytes:
        pending = []
        for buf, event in _pending_pinned_buffers:
            if event.query():
                _cache_pinned_buffer(buf)
            else:
                pending.append((buf, event))
        _pending_pinned_buffers[:] = pending
        key = (numel, dtype)
        bucket = _pinned_pool.get(key)
        if not bucket:
            # Reuse nearby capacities when the sequence length changes. Do not
            # let small biases consume slots reserved for large activations.
            capacity = min(
                (
                    size
                    for (size, buffer_dtype), buffers in _pinned_pool.items()
                    if buffer_dtype == dtype and numel <= size <= 2 * numel and buffers
                ),
                default=None,
            )
            if capacity is not None:
                bucket = _pinned_pool[(capacity, dtype)]
        if bucket:
            buf = bucket.pop()
            return buf[:numel]
        if numel:
            element_size = torch._utils._element_size(dtype)
            capacity = ((numel * element_size + 255) // 256) * 256 // element_size
            slabs = _pinned_slabs.setdefault(dtype, [])
            available = [
                (slab.nelement() - used, index)
                for index, (slab, used) in enumerate(slabs)
                if slab.nelement() - used >= capacity
            ]
            if available:
                _, index = min(available)
            else:
                index = len(slabs)
                slab = torch.empty(
                    max(_pinned_slab_bytes // element_size, capacity),
                    dtype=dtype,
                    device="cpu",
                    pin_memory=True,
                )
                slabs.append((slab, 0))
                storage_ref = StorageWeakRef(slab.untyped_storage())
                _pinned_slab_storages[storage_ref.cdata] = storage_ref
            slab, used = slabs[index]
            buf = slab.narrow(0, used, capacity)
            slabs[index] = (slab, used + capacity)
        else:
            buf = torch.empty(numel, dtype=dtype, device="cpu", pin_memory=True)
        _pool_managed_buffers[buf.data_ptr()] = buf
        return buf[:numel]
    return torch.empty(numel, dtype=dtype, device="cpu", pin_memory=True)


def _pool_free(buf: torch.Tensor, completion_event: torch.Event | None = None) -> None:
    """Return a pinned buffer to the pool, or free its storage if pool disabled."""
    ptr = buf.data_ptr()
    if ptr in _pool_managed_buffers:
        slot = _pool_managed_buffers[ptr]
        if completion_event is None:
            _cache_pinned_buffer(slot)
        else:
            _pending_pinned_buffers.append((slot, completion_event))
    else:
        storage = buf.untyped_storage()
        # A view can reference a slab without starting at a managed slot.
        # Never resize shared storage when releasing just one such view.
        if storage._cdata in _pinned_slab_storages:
            return
        if storage.size() > 0:
            storage.resize_(0)


# --- Wait registry: maps data_ptr() -> (completion_event, device) ---
# Created by offload/reload and consumed by wait_tensor in this module.
# Not thread-safe -- graph execution is single-threaded Python.
_wait_registry: dict[int, tuple[torch.Event, torch.device, torch.Stream | None]] = {}


class _OffloadSourceQueue:
    """Retain GPU sources until their own D2H event completes, with backpressure."""

    def __init__(self, limit_bytes: int):
        self.limit_bytes = limit_bytes
        self.pending: deque[tuple[torch.Tensor, torch.Event, int]] = deque()
        self.pending_bytes = 0
        self.peak_pending_bytes = 0
        self.num_synchronizations = 0

    def release_completed(self) -> None:
        while self.pending and self.pending[0][1].query():
            self.pending_bytes -= self.pending.popleft()[2]

    def retain(self, source: torch.Tensor, event: torch.Event) -> None:
        """Hold a transfer source while bounding total queued source bytes."""
        self.release_completed()
        if event.query():
            return
        nbytes = source.untyped_storage().nbytes()
        self.pending.append((source, event, nbytes))
        self.pending_bytes += nbytes
        self.peak_pending_bytes = max(self.peak_pending_bytes, self.pending_bytes)
        while self.pending_bytes > self.limit_bytes:
            # Pause host submission, not the compute stream. Work already
            # queued on that stream can overlap this D2H completion.
            self.pending[0][1].synchronize()
            self.num_synchronizations += 1
            self.pending_bytes -= self.pending.popleft()[2]
            self.release_completed()


_async_source_limit_bytes = (
    int(os.environ.get("TORCH_MUSA_SIMPLEFSDP_ASYNC_SOURCE_LIMIT_MB", "4096")) * 1024**2
)
if _async_source_limit_bytes < 0:
    raise ValueError("TORCH_MUSA_SIMPLEFSDP_ASYNC_SOURCE_LIMIT_MB must be non-negative")
_offload_source_queue = (
    _OffloadSourceQueue(_async_source_limit_bytes)
    if _async_source_limit_bytes
    else None
)


def _offload_output_stride(tensor: torch.Tensor) -> tuple:
    """Preserve dense permutations so CPU/GPU copies need no layout conversion."""
    from torch._prims_common import (
        is_non_overlapping_and_dense_or_false,
        make_contiguous_strides_for,
    )

    if is_non_overlapping_and_dense_or_false(tensor):
        return tensor.stride()
    return make_contiguous_strides_for(tensor.shape)


def _register_wait(
    tensor: torch.Tensor,
    device: torch.device,
    transfer_stream: torch.Stream | None = None,
) -> torch.Event:
    """Create an event for an async transfer and register it for wait_tensor."""
    event = torch.Event()
    _wait_registry[tensor.data_ptr()] = (
        event,
        device,
        transfer_stream,
    )
    return event


def _pop_wait(
    tensor: torch.Tensor,
) -> tuple[torch.Event, torch.device, torch.Stream | None]:
    key = tensor.data_ptr()
    try:
        return _wait_registry.pop(key)
    except KeyError:
        raise RuntimeError(
            "torch_musa_simple_fsdp_ao.wait_tensor: no pending transfer for tensor "
            f"with data_ptr={key}. Every wait_tensor must be paired with a "
            "preceding offload or reload from the same runtime."
        ) from None


@custom_op("torch_musa_simple_fsdp_ao::offload", mutates_args=())
def offload(tensor: torch.Tensor, transfer_kind: str = "activation") -> torch.Tensor:
    """Async offload a GPU tensor to CPU on the dedicated transfer stream.

    Callers MUST pair this with ``wait_tensor`` from this runtime, passing the
    source GPU tensor as ``keepalive`` to outlive the async D2H copy.
    Do NOT use ``record_stream`` -- it causes memory fragmentation and
    unbounded memory growth.

    Uses pinned-memory allocation + copy_ so the transfer is compatible
    with CUDA graph capture.
    """
    if _offload_source_queue is not None:
        _offload_source_queue.release_completed()
    device = tensor.device
    transfer_stream = _get_or_create_transfer_stream(device, "d2h", transfer_kind)
    current_stream = torch.accelerator.current_stream(device)

    transfer_stream.wait_stream(current_stream)

    torch.accelerator.set_stream(transfer_stream)
    result = _maybe_pool_alloc(tensor.nelement(), tensor.dtype).as_strided(
        tensor.shape, _offload_output_stride(tensor)
    )
    completion_event = _register_wait(result, device, transfer_stream)
    result.copy_(tensor, non_blocking=True)
    transfer_stream.record_event(completion_event)
    torch.accelerator.set_stream(current_stream)

    return result


@offload.register_fake
def _(tensor: torch.Tensor, transfer_kind: str = "activation") -> torch.Tensor:
    del transfer_kind
    return torch.empty_strided(
        tensor.shape, _offload_output_stride(tensor), dtype=tensor.dtype, device="cpu"
    )


@custom_op("torch_musa_simple_fsdp_ao::reload", mutates_args=())
def reload(
    tensor: torch.Tensor,
    device: torch.device,
    original_size: list[int] | None = None,
    original_stride: list[int] | None = None,
) -> torch.Tensor:
    """Async reload a CPU tensor to GPU on the dedicated transfer stream.

    The GPU tensor is allocated on the compute stream to avoid cross-stream
    allocator ownership issues. The H2D copy runs on the transfer stream.
    The completion event is keyed by the output tensor's data_ptr.

    ``original_size`` and ``original_stride`` restore the GPU tensor's
    original layout (which may be non-contiguous, e.g. from transpose).
    When None, the tensor's own size/stride are used.
    """
    if _offload_source_queue is not None:
        _offload_source_queue.release_completed()
    size = original_size if original_size is not None else list(tensor.shape)
    stride = original_stride if original_stride is not None else list(tensor.stride())
    transfer_stream = _get_or_create_transfer_stream(device, "h2d")
    current_stream = torch.accelerator.current_stream(device)

    pending_offload = _wait_registry.pop(tensor.data_ptr(), None)

    result = torch.empty_strided(size, stride, dtype=tensor.dtype, device=device)
    completion_event = _register_wait(result, device, transfer_stream)

    # The allocation is issued on the compute stream, but the H2D copy only
    # needs to wait for that allocation. Waiting for the entire compute stream
    # would serialize the prefetch with all preceding dense work.
    allocation_event = torch.Event()
    current_stream.record_event(allocation_event)
    transfer_stream.wait_event(allocation_event)
    if pending_offload is not None:
        transfer_stream.wait_event(pending_offload[0])

    torch.accelerator.set_stream(transfer_stream)
    result.copy_(tensor, non_blocking=True)
    transfer_stream.record_event(completion_event)
    torch.accelerator.set_stream(current_stream)

    return result


@reload.register_fake
def _(
    tensor: torch.Tensor,
    device: torch.device,
    original_size: list[int] | None = None,
    original_stride: list[int] | None = None,
) -> torch.Tensor:
    size = original_size if original_size is not None else list(tensor.shape)
    stride = original_stride if original_stride is not None else list(tensor.stride())
    return torch.empty_strided(size, stride, dtype=tensor.dtype, device=device)


# torch_musa_simple_fsdp_ao::wait_tensor is defined via torch.library with an aliasing schema so the
# output can alias the input (custom_op forbids this).
#
# Uses CompositeExplicitAutograd (single impl for all devices) because the
# offload case has mixed-device args: ``tensor`` is CPU (the offload result)
# while ``keepalive`` is CUDA (the source GPU tensor). A single impl avoids
# relying on device-priority dispatch ordering.
#
# Synchronization details (completion event, device) are looked up from
# ``_wait_registry`` keyed on ``tensor.data_ptr()``.
#
# ``keepalive`` is the source tensor of the async transfer. It creates a
# graph dependency that extends the source tensor's lifetime until the
# compute stream has waited on the transfer completion event. After the
# wait, the op frees the source tensor's storage via ``resize_(0)`` since
# it is no longer needed:
#   - Offload (D2H): keepalive is the GPU tensor; freed after the D2H copy.
#   - Reload (H2D): keepalive is the CPU tensor; freed after the H2D copy.
#
# ``last_use_of_storage`` is an optional tensor whose storage is shared with
# other live tensors (views/aliases). Passing it here tells the scheduler
# that this wait_tensor call is the last consumer of that storage, creating
# a data dependency edge that prevents the storage from being freed or
# reused before the async transfer completes. This is needed when the
# storage is not otherwise kept alive by a direct data-flow edge in the
# graph -- without it, a compiler pass could schedule a storage-freeing op
# before the transfer finishes.
_lib = torch.library.Library("torch_musa_simple_fsdp_ao", "DEF")
_lib.define(
    "wait_tensor(Tensor(a) tensor, Tensor? keepalive=None, "
    "Tensor? last_use_of_storage=None) -> Tensor(a)"
)


@torch.library.impl(
    "torch_musa_simple_fsdp_ao::wait_tensor", "CompositeExplicitAutograd"
)
def _ao_wait_tensor(
    tensor: torch.Tensor,
    keepalive: torch.Tensor | None = None,
    last_use_of_storage: torch.Tensor | None = None,
) -> torch.Tensor:
    # These arguments also encode FX storage-lifetime dependencies.
    # pylint: disable=unused-argument
    pending = _wait_registry.get(tensor.data_ptr())
    is_forward_offload = (
        keepalive is not None
        and keepalive.device.type != "cpu"
        and tensor.device.type == "cpu"
    )
    if is_forward_offload:
        if _offload_source_queue is not None:
            assert pending is not None
            _offload_source_queue.retain(keepalive, pending[0])
            return tensor
        # Keep the GPU source alive through the D2H transfer without inserting a
        # compute-stream wait.  The matching reload consumes the pending event.
        transfer_stream = pending[2] if pending is not None else None
        if transfer_stream is None:
            transfer_stream = _get_or_create_transfer_stream(keepalive.device, "d2h")
        keepalive.record_stream(transfer_stream)
        return tensor

    completion_event, device, _ = _pop_wait(tensor)
    current_stream = torch.accelerator.current_stream(device)

    current_stream.wait_event(completion_event)
    if keepalive is not None:
        if keepalive.is_pinned():
            # Return CPU pinned buffer to pool for reuse
            _pool_free(
                keepalive.as_strided((keepalive.nelement(),), (1,)), completion_event
            )
        else:
            storage = keepalive.untyped_storage()
            if storage.size() > 0:
                storage.resize_(0)
    return tensor


@torch.library.register_fake("torch_musa_simple_fsdp_ao::wait_tensor")
def _ao_wait_tensor_fake(
    tensor: torch.Tensor,
    keepalive: torch.Tensor | None = None,
    last_use_of_storage: torch.Tensor | None = None,
) -> torch.Tensor:
    # pylint: disable=unused-argument
    return tensor


has_side_effect(torch.ops.torch_musa_simple_fsdp_ao.wait_tensor.default)


AO_OPS = torch.ops.torch_musa_simple_fsdp_ao
