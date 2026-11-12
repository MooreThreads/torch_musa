"""Pack PG collectives directly into event-protected symmetric workspaces."""

# pylint: disable=import-outside-toplevel

from collections import deque
from functools import lru_cache
import hashlib
import os
import socket

import torch
import torch.distributed as dist


class _CommunicationBuffer:
    def __init__(self, group, device, capacity):
        from torch.distributed import _symmetric_memory as symm_mem

        self.tensor = symm_mem.empty(capacity, dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.tensor, group)
        self.event = None

    def view(self, numel, dtype):
        nbytes = numel * torch._utils._element_size(dtype)
        return self.tensor[:nbytes].view(dtype)


class _CommunicationWorkspace:
    def __init__(self, group, device, buffer_capacity, max_inflight_buffers):
        dist.barrier(group)
        self.group = group
        backend = group._get_backend(device)
        self.stream = torch.musa.ExternalStream(
            backend._get_comm_stream(device), device=device
        )
        self.buffers = deque(
            _CommunicationBuffer(group, device, buffer_capacity)
            for _ in range(max_inflight_buffers)
        )

    def acquire(self):
        buffer = self.buffers.popleft()
        if buffer.event is not None:
            torch.musa.current_stream(buffer.tensor.device).wait_event(buffer.event)
        return buffer

    def release(self, buffer):
        if buffer.event is None:
            buffer.event = torch.musa.Event()
        buffer.event.record(self.stream)
        self.buffers.append(buffer)


@lru_cache(maxsize=None)
def _can_use_symmetric_communication(group_name):
    group = dist.distributed_c10d._resolve_process_group(group_name)
    store = dist.distributed_c10d._get_process_group_store(group)
    store.set(f"simple_fsdp/host/{group.rank()}", socket.gethostname())
    hosts = store.multi_get(
        [f"simple_fsdp/host/{rank}" for rank in range(group.size())]
    )
    return len(set(hosts)) == 1


@lru_cache(maxsize=None)
def _communication_workspace(
    group_name, device_index, _scope, buffer_capacity, max_inflight_buffers
):
    group = dist.distributed_c10d._resolve_process_group(group_name)
    return _CommunicationWorkspace(
        group, torch.device("musa", device_index), buffer_capacity, max_inflight_buffers
    )


@torch.library.custom_op("bucketing::_symmetric_all_gather", mutates_args=())
def _symmetric_all_gather(
    inputs: list[torch.Tensor],
    group_size: int,
    group_name: str,
    dtype: torch.dtype,
    scope: str,
    buffer_capacity: int,
    max_inflight_buffers: int,
) -> torch.Tensor:
    sizes = [value.numel() for value in inputs]
    state = _communication_workspace(
        group_name, inputs[0].device.index, scope, buffer_capacity, max_inflight_buffers
    )
    buffer = state.acquire()
    packed = buffer.view(sum(sizes), dtype)
    torch._foreach_copy_(packed.split(sizes), [value.reshape(-1) for value in inputs])
    gathered = packed.new_empty(group_size * packed.numel())
    work = dist.all_gather_single(gathered, packed, group=state.group, async_op=True)
    torch._C._distributed_c10d._register_work(gathered, work)
    state.release(buffer)
    return gathered


@_symmetric_all_gather.register_fake
def _symmetric_all_gather_fake(
    inputs,
    group_size,
    _group_name,
    dtype,
    _scope,
    _buffer_capacity,
    _max_inflight_buffers,
):
    return inputs[0].new_empty(
        (group_size * sum(value.numel() for value in inputs),), dtype=dtype
    )


@torch.library.custom_op("bucketing::_symmetric_reduce_scatter", mutates_args=())
def _symmetric_reduce_scatter(
    inputs: list[torch.Tensor],
    reduce_op: str,
    group_size: int,
    group_name: str,
    scope: str,
    buffer_capacity: int,
    max_inflight_buffers: int,
) -> torch.Tensor:
    state = _communication_workspace(
        group_name, inputs[0].device.index, scope, buffer_capacity, max_inflight_buffers
    )
    rows = [value.reshape(group_size, -1) for value in inputs]
    buffer = state.acquire()
    packed = buffer.view(sum(value.numel() for value in inputs), inputs[0].dtype)
    torch.cat(rows, dim=1, out=packed.view(group_size, -1))
    output = packed.new_empty(packed.numel() // group_size)
    work = dist.reduce_scatter_single(
        output,
        packed,
        op={"sum": dist.ReduceOp.SUM, "avg": dist.ReduceOp.AVG}[reduce_op],
        group=state.group,
        async_op=True,
    )
    torch._C._distributed_c10d._register_work(output, work)
    state.release(buffer)
    return output


@_symmetric_reduce_scatter.register_fake
def _symmetric_reduce_scatter_fake(
    inputs,
    _reduce_op,
    group_size,
    _group_name,
    _scope,
    _buffer_capacity,
    _max_inflight_buffers,
):
    return inputs[0].new_empty((sum(value.numel() for value in inputs) // group_size,))


def prepare_symmetric_communication_buffers(graph_module: torch.fx.GraphModule) -> None:
    """Select intra-node collectives with protected inputs and independent outputs."""
    if os.environ.get("ENABLE_INTRA_NODE_COMM", "0") != "1":
        return
    signature = [
        (str(node.target), str(value.dtype), tuple(map(str, value.shape)))
        for node in graph_module.graph.nodes
        if getattr(node.target, "namespace", None) == "_c10d_functional"
        and isinstance(value := node.meta.get("val"), torch.Tensor)
    ]
    scope = hashlib.sha256(repr(signature).encode()).hexdigest()[:16]
    gathered = 0
    scattered = 0
    for module in graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        graph = module.graph
        gathers = []
        scatters = []
        active = set()
        ag_capacity = 0
        ag_buffer_count = 0
        rs_capacity = 0
        for node in graph.nodes:
            if "wait_tensor" in str(node.target) and node.args[0] in active:
                active.remove(node.args[0])
            value = node.meta.get("val")
            if not isinstance(value, torch.Tensor) or value.device.type != "musa":
                continue
            if node.target in {
                torch.ops._c10d_functional.all_gather_into_tensor.default,
                torch.ops._c10d_functional.all_gather_into_tensor_out.default,
            }:
                packed, _, group_name = node.args
                if not isinstance(group_name, str):
                    continue
                if (
                    node.target
                    is torch.ops._c10d_functional.all_gather_into_tensor_out.default
                ):
                    preparation = node.kwargs["out"]
                    if (
                        preparation.target
                        is not torch.ops.bucketing._pre_bucket_all_gather.default
                        or packed.target is not torch.ops.aten.slice.Tensor
                        or packed.args[0] is not preparation
                        or set(preparation.users) != {packed, node}
                        or set(packed.users) != {node}
                        or len(set(preparation.args[3])) != 1
                    ):
                        continue
                    inputs = preparation.args[0]
                else:
                    if packed.target is not torch.ops.aten.cat.default:
                        continue
                    dimension = (
                        packed.args[1]
                        if len(packed.args) > 1
                        else packed.kwargs.get("dim", 0)
                    )
                    if dimension != 0:
                        continue
                    inputs = packed.args[0]
                if not _can_use_symmetric_communication(group_name):
                    continue
                active.add(node)
                ag_capacity = max(ag_capacity, value.nbytes // node.args[1])
                ag_buffer_count = max(ag_buffer_count, len(active))
                gathers.append((node, inputs))
            elif (
                node.target is torch.ops._c10d_functional.reduce_scatter_tensor.default
            ):
                packed, reduce_op, _, group_name = node.args
                if (
                    not isinstance(group_name, str)
                    or packed.target
                    is not torch.ops.bucketing._pre_bucket_reduce_scatter.default
                    or reduce_op not in {"sum", "avg"}
                    or not _can_use_symmetric_communication(group_name)
                ):
                    continue
                rs_capacity = max(rs_capacity, packed.meta["val"].nbytes)
                scatters.append(node)
        if not gathers and not scatters:
            continue
        rs_buffer_count = min(2, len(scatters))
        for node, bucket_inputs in gathers:
            _, group_size, group_name = node.args
            dtype = node.meta["val"].dtype
            inputs = []
            for input_node in bucket_inputs:
                if (
                    input_node.target is torch.ops.aten._to_copy.default
                    and input_node.kwargs.get("dtype") == dtype
                    and input_node.kwargs.get("device") is None
                ):
                    input_node = input_node.args[0]
                inputs.append(input_node)
            node.target = torch.ops.bucketing._symmetric_all_gather.default
            node.args = (
                inputs,
                group_size,
                group_name,
                dtype,
                f"{scope}:ag",
                ag_capacity,
                ag_buffer_count,
            )
            node.kwargs = {}
            gathered += 1
        for node in scatters:
            packed, reduce_op, group_size, group_name = node.args
            node.target = torch.ops.bucketing._symmetric_reduce_scatter.default
            node.args = (
                packed.args[0],
                reduce_op,
                group_size,
                group_name,
                f"{scope}:rs",
                rs_capacity,
                rs_buffer_count,
            )
            scattered += 1
        graph.eliminate_dead_code()
        graph.lint()
        module.recompile()
        if gathers or scatters:
            print(
                f"[SimpleFSDP][Graph] symmetric workspace "
                f"AG={ag_buffer_count}x{ag_capacity} RS={rs_buffer_count}x{rs_capacity}",
                flush=True,
            )
    if gathered or scattered:
        print(
            f"[SimpleFSDP][Graph] symmetric buffers: AG={gathered} RS={scattered}",
            flush=True,
        )
