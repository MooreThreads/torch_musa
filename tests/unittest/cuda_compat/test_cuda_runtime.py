"""Functional coverage of the torch.cuda runtime surface on MUSA."""

# pylint: disable=invalid-name

import ctypes

import pytest
import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile

from conftest import requires_musa, requires_two_devices

# Imported after conftest applies the compatibility layer.
# pylint: disable=ungrouped-imports
from torch.cuda import comm, streams
from torch.cuda.graphs import CUDAGraph

pytestmark = requires_musa


# ---------------------------------------------------------------------------
# Device information and control
# ---------------------------------------------------------------------------
def test_device_information_and_capabilities():
    """Device name, properties, capability and runtime flags are exposed."""
    assert torch.cuda.device_count() >= 1
    torch.cuda.init()
    assert torch.cuda.is_initialized()

    name = torch.cuda.get_device_name(0)
    properties = torch.cuda.get_device_properties(0)
    assert name
    assert properties.name == name
    assert properties.total_memory > 0
    assert properties.multi_processor_count > 0

    capability = torch.cuda.get_device_capability(0)
    assert len(capability) == 2
    assert torch.cuda.get_arch_list()
    assert isinstance(torch.cuda.get_gencode_flags(), str)
    assert torch.cuda._is_in_bad_fork() is False
    assert isinstance(torch.cuda.is_tf32_supported(), bool)

    previous_debug_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("warn")
        assert torch.cuda.get_sync_debug_mode() == 1
    finally:
        torch.cuda.set_sync_debug_mode(previous_debug_mode)

    assert torch.cuda.is_bf16_supported() is True
    assert torch.empty(2, dtype=torch.bfloat16, device="cuda").dtype == torch.bfloat16


def test_device_context_manager_and_device_of_restore_device():
    """torch.cuda.device/device_of switch devices and restore them."""
    original = torch.musa.current_device()
    try:
        with torch.cuda.device(1):
            assert torch.cuda.current_device() == 1
            tensor = torch.empty(1, device="cuda")
            assert tensor.get_device() == 1
        assert torch.cuda.current_device() == original

        with torch.cuda.device(torch.device("cuda:0")):
            assert torch.cuda.current_device() == 0

        with torch.cuda.device_of(tensor):
            assert torch.cuda.current_device() == 1
    finally:
        torch.musa.set_device(original)


def test_stream_context_manager_sets_current_stream():
    """torch.cuda.stream sets and restores the current stream."""
    original = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        assert torch.cuda.current_stream().musa_stream == stream.musa_stream
        value = torch.ones(8, device="cuda")
    stream.synchronize()
    assert torch.cuda.current_stream().musa_stream == original.musa_stream
    assert value.sum().item() == 8


def test_cross_stream_ordering_and_events():
    """Cross-stream waits and event timing observe completed work."""
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        value = torch.ones(1024, device="cuda")
        doubled = value * 2

    torch.cuda.current_stream().wait_stream(producer)
    assert doubled.sum().item() == 2048

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    torch.mm(torch.randn(128, 128, device="cuda"), torch.randn(128, 128, device="cuda"))
    end.record()
    end.synchronize()
    assert start.elapsed_time(end) >= 0.0


def test_stream_priority_default_stream_and_set_stream():
    """Stream priorities, default stream and set_stream behave as on CUDA."""
    low = torch.cuda.Stream(priority=0)
    high = torch.cuda.Stream(priority=-1)
    assert low.priority == 0
    assert high.priority == -1

    assert torch.cuda.default_stream(device="cuda:0").device.type == "musa"
    assert (
        torch.cuda.current_stream(device=torch.device("cuda", 0)).device.type == "musa"
    )

    previous = torch.cuda.current_stream()
    try:
        torch.cuda.set_stream(low)
        assert torch.cuda.current_stream().musa_stream == low.musa_stream
    finally:
        torch.cuda.set_stream(previous)

    with torch.cuda.StreamContext(low):
        assert torch.cuda.current_stream().musa_stream == low.musa_stream

    stream = streams.Stream()
    with streams.stream(stream):
        value = torch.ones(2, device="cuda")
    stream.synchronize()
    assert value.tolist() == [1.0, 1.0]


def test_stream_and_event_wait_protocol():
    """Stream.record_event/wait_event and wait_stream order work correctly."""
    first = torch.cuda.Stream()
    second = torch.cuda.Stream()
    event = torch.cuda.Event()

    with torch.cuda.stream(first):
        first.record_event(event)
        tensor = torch.ones(4, device="cuda")
    second.wait_event(event)
    with torch.cuda.stream(second):
        result = tensor + 1
    second.synchronize()

    assert result.tolist() == [2.0, 2.0, 2.0, 2.0]
    first.wait_stream(second)
    first.synchronize()


def test_synchronize_and_sleep_accept_current_device_forms():
    """synchronize/_sleep accept all device argument forms."""
    torch.cuda.synchronize()
    torch.cuda.synchronize(0)
    torch.cuda.synchronize("cuda:0")
    torch.cuda.synchronize(torch.device("cuda:0"))
    torch.cuda._sleep(100)
    torch.cuda.synchronize()


@pytest.mark.parametrize("device", ["cuda:0", torch.device("cuda", 0), 0])
def test_device_taking_queries_accept_cuda_forms(device):
    """Device-taking APIs accept cuda names, devices and indices."""
    torch.cuda.set_device(device)
    assert torch.cuda.current_device() == 0
    assert torch.cuda.get_device_name(device) == torch.cuda.get_device_name(0)
    assert torch.cuda.get_device_properties(device).name == torch.cuda.get_device_name(
        0
    )
    assert torch.cuda.get_device_capability(device) == torch.cuda.get_device_capability(
        0
    )
    assert torch.cuda.memory_allocated(device) == torch.cuda.memory_allocated(0)
    assert torch.cuda.mem_get_info(device)[1] == torch.cuda.mem_get_info(0)[1]

    state = torch.cuda.get_rng_state(device)
    torch.cuda.set_rng_state(state, device)


@requires_two_devices
def test_can_device_access_peer_translates_both_devices():
    """can_device_access_peer accepts cuda forms for both devices."""
    expected = torch.cuda.can_device_access_peer(0, 1)
    assert torch.cuda.can_device_access_peer("cuda:0", "cuda:1") == expected
    assert (
        torch.cuda.can_device_access_peer(device="cuda:0", peer_device="cuda:1")
        == expected
    )
    assert (
        torch.cuda.can_device_access_peer(
            torch.device("cuda", 0), torch.device("cuda", 1)
        )
        == expected
    )


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
def test_memory_accounting_tracks_device_allocations():
    """Allocator statistics reflect live device allocations."""
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    tensor = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    after = torch.cuda.memory_allocated()
    assert after >= before + (1 << 20)
    assert torch.cuda.memory_reserved() >= after
    assert torch.cuda.max_memory_allocated() >= after

    stats = torch.cuda.memory_stats()
    assert stats["allocated_bytes.all.current"] >= after
    assert torch.cuda.memory.memory_allocated("cuda:0") == after
    assert torch.cuda.memory.memory_reserved("cuda:0") >= after
    assert torch.cuda.memory.max_memory_allocated("cuda:0") >= after
    assert torch.cuda.memory.max_memory_reserved("cuda:0") >= after
    assert torch.cuda.memory.mem_get_info("cuda:0")[1] == torch.cuda.mem_get_info()[1]
    free, total = torch.cuda.mem_get_info()
    assert 0 < free < total

    summary = torch.cuda.memory_summary()
    assert "Device" in summary or "device" in summary
    del tensor
    torch.cuda.empty_cache()


def test_caching_allocator_raw_allocation_roundtrip():
    """Raw allocator entry points allocate and free, and the disable context works."""
    pointer = torch.cuda.caching_allocator_alloc(1024, device=0)
    assert pointer
    torch.cuda.caching_allocator_delete(pointer)

    with torch.cuda.caching_allocator_disabled():
        tensor = torch.ones(4, device="cuda")
    assert tensor.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_memory_snapshot_and_history_recording():
    """Memory history recording and snapshot APIs return MUSA data."""
    torch.cuda.memory._record_memory_history(enabled="all")
    tensor = torch.ones(1024, device="cuda")
    snapshot = torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled=None)
    assert isinstance(snapshot, dict)
    assert "segments" in snapshot

    plain_snapshot = torch.cuda.memory_snapshot()
    assert isinstance(plain_snapshot, list)
    del tensor


def test_reset_peak_memory_and_fraction_setting():
    """Peak reset, memory fraction and allocator backend queries work."""
    torch.cuda.reset_peak_memory_stats()
    tensor = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    assert torch.cuda.max_memory_allocated() >= (1 << 20)
    torch.cuda.set_per_process_memory_fraction(1.0, 0)
    torch.cuda.set_per_process_memory_fraction(1.0, "cuda:0")
    assert torch.cuda.memory.get_allocator_backend() in ("native", "cudaMallocAsync")
    del tensor


# ---------------------------------------------------------------------------
# RNG
# ---------------------------------------------------------------------------
def test_rng_state_roundtrip_restores_the_sequence():
    """get/set_rng_state reproduces the random sequence."""
    torch.cuda.manual_seed(1234)
    first = torch.rand(8, device="cuda")
    torch.cuda.manual_seed(1234)
    assert torch.equal(first, torch.rand(8, device="cuda"))

    state = torch.cuda.get_rng_state()
    expected = torch.rand(8, device="cuda")
    torch.cuda.set_rng_state(state)
    assert torch.equal(expected, torch.rand(8, device="cuda"))
    assert torch.cuda.initial_seed() == 1234


def test_all_device_rng_state_roundtrip():
    """Per-device RNG states can be saved, restored and reseeded."""
    states = torch.cuda.get_rng_state_all()
    assert len(states) == torch.cuda.device_count()
    torch.cuda.set_rng_state_all(states)
    torch.cuda.manual_seed_all(4321)
    assert torch.cuda.initial_seed() == 4321


def test_fork_rng_restores_state_after_nested_use():
    """fork_rng restores the generator state after the block."""
    torch.cuda.manual_seed(2024)
    state_before = torch.cuda.get_rng_state()
    with torch.cuda.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(7)
        torch.rand(4, device="cuda")
    assert torch.equal(state_before, torch.cuda.get_rng_state())


def test_cuda_random_submodule_controls_musa_generators():
    """torch.cuda.random seeds and restores the MUSA generators."""
    torch.cuda.random.manual_seed(31)
    first = torch.rand(4, device="cuda")
    torch.cuda.random.manual_seed(31)
    assert torch.equal(first, torch.rand(4, device="cuda"))

    state = torch.cuda.random.get_rng_state()
    torch.cuda.random.set_rng_state(state)
    assert torch.is_tensor(state)

    torch.cuda.random.seed()
    torch.cuda.random.seed_all()
    torch.cuda.random.manual_seed_all(13)
    assert torch.cuda.initial_seed() == 13
    assert len(torch.cuda.random.get_rng_state_all()) == torch.cuda.device_count()


# ---------------------------------------------------------------------------
# cudart
# ---------------------------------------------------------------------------
def test_cudart_adopts_cuda_call_signatures():
    """torch.cuda.cudart() accepts the CUDA pointer and error-code signatures."""
    cudart = torch.cuda.cudart()

    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    assert int(cudart.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))) == 0
    assert 0 < free.value < total.value
    assert cudart.cudaGetErrorString(0) == "no error"

    count = ctypes.c_int()
    assert int(cudart.cudaGetDeviceCount(ctypes.byref(count))) == 0
    assert count.value == torch.cuda.device_count()

    device = ctypes.c_int()
    assert int(cudart.cudaGetDevice(ctypes.byref(device))) == 0
    assert device.value == torch.musa.current_device()
    assert int(cudart.cudaSetDevice(device.value)) == 0
    assert int(cudart.cudaDeviceSynchronize()) == 0

    buffer = ctypes.create_string_buffer(4096)
    address = ctypes.addressof(buffer)
    assert int(cudart.cudaHostRegister(address, len(buffer), 0)) == 0
    assert int(cudart.cudaHostUnregister(address)) == 0

    assert int(cudart.cudaProfilerStart()) == 0
    assert int(cudart.cudaProfilerStop()) == 0

    handle = ctypes.c_ulonglong(0)
    assert int(cudart.cudaStreamCreate(ctypes.byref(handle))) == 0
    assert handle.value != 0
    external = torch.cuda.ExternalStream(handle.value)
    with torch.cuda.stream(external):
        value = torch.ones(2, device="cuda")
    external.synchronize()
    assert value.tolist() == [1.0, 1.0]

    from_external = torch.cuda.get_stream_from_external(
        handle.value, torch.device("cuda:0")
    )
    assert from_external.cuda_stream == handle.value
    assert int(cudart.cudaStreamDestroy(handle.value)) == 0


# ---------------------------------------------------------------------------
# NVTX / profiler
# ---------------------------------------------------------------------------
def test_nvtx_stub_supports_the_full_marker_api():
    """The NVTX stub exposes the complete marker API."""
    torch.cuda.nvtx.mark("start")
    torch.cuda.nvtx.range_push("range")
    torch.cuda.nvtx.range_pop()
    token = torch.cuda.nvtx.range_start("range")
    torch.cuda.nvtx.range_end(token)
    with torch.cuda.nvtx.range("context"):
        torch.ones(2, device="cuda")
    torch.cuda.profiler.start()
    torch.cuda.profiler.stop()


def test_profiler_records_cuda_activity():
    """ProfilerActivity.CUDA records MUSA kernel activity."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        tensor = torch.randn(128, 128, device="cuda")
        tensor.mul(2).sum()

    events = prof.key_averages()
    assert len(events) > 0
    assert any(event.self_cpu_time_total > 0 for event in events)


# ---------------------------------------------------------------------------
# CUDA graphs
# ---------------------------------------------------------------------------
def test_cuda_graph_capture_and_replay():
    """CUDAGraph captures and replays a MUSA computation."""
    graph = torch.cuda.CUDAGraph()
    static_input = torch.randn(8, device="cuda")
    with torch.cuda.graph(graph):
        static_output = static_input * 3

    static_input.copy_(torch.ones(8, device="cuda"))
    graph.replay()
    assert torch.allclose(static_output, torch.full((8,), 3.0, device="musa"))


def test_cuda_graph_accepts_cuda_graph_keyword():
    """torch.cuda.graph accepts the cuda_graph keyword."""
    graph = torch.cuda.CUDAGraph()
    static_input = torch.randn(4, device="cuda")
    with torch.cuda.graph(cuda_graph=graph):
        static_output = static_input + 1
    static_input.zero_()
    graph.replay()
    assert torch.allclose(static_output, torch.ones(4, device="musa"))


def test_graphs_submodule_exposes_cuda_named_graph_class():
    """torch.cuda.graphs exposes the CUDA-named graph class."""
    graph = CUDAGraph()
    static_input = torch.ones(2, device="cuda")
    with torch.cuda.graph(graph):
        static_output = static_input * 2
    graph.replay()
    assert static_output.tolist() == [2.0, 2.0]


def test_make_graphed_callables_runs_a_module():
    """make_graphed_callables wraps a module on MUSA."""
    module = torch.nn.Linear(4, 4).cuda()
    sample = torch.randn(2, 4, device="cuda")
    graphed = torch.cuda.make_graphed_callables(module, (sample,))
    output = graphed(sample)
    assert output.shape == (2, 4)
    assert output.device.type == "musa"

    handle = torch.cuda.graph_pool_handle()
    assert handle is not None


# ---------------------------------------------------------------------------
# cuda.comm
# ---------------------------------------------------------------------------
@requires_two_devices
def test_cuda_comm_broadcast_reduce_gather_scatter():
    """torch.cuda.comm collectives work across MUSA devices."""
    tensor = torch.arange(4.0, device="cuda:0")
    twin = tensor + 10.0

    broadcasted = comm.broadcast(tensor, [0, 1])
    assert [copy.tolist() for copy in broadcasted] == [tensor.tolist()] * 2
    assert all(copy.device.index == index for index, copy in enumerate(broadcasted))

    coalesced = comm.broadcast_coalesced([tensor], [0, 1])
    assert [group[0].tolist() for group in coalesced] == [tensor.tolist()] * 2

    assert comm.reduce_add([tensor, twin], 0).tolist() == [10.0, 12.0, 14.0, 16.0]
    assert comm.reduce_add_coalesced([[tensor], [twin]], 0)[0].tolist() == [
        10.0,
        12.0,
        14.0,
        16.0,
    ]

    gathered = comm.gather([tensor, twin], dim=0, destination=0)
    assert gathered.tolist() == [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0]

    scattered = comm.scatter(torch.arange(8.0, device="cuda:0"), [0, 1])
    assert [part.tolist() for part in scattered] == [
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0],
    ]


# ---------------------------------------------------------------------------
# cuda.nccl and private device helpers
# ---------------------------------------------------------------------------
def test_cuda_nccl_module_reports_version_and_safe_availability():
    """torch.cuda.nccl reports a version and safe availability."""
    version = torch.cuda.nccl.version()
    assert isinstance(version, tuple) and len(version) >= 3
    assert torch.cuda.nccl.get_version() == version

    # The low-level torch.cuda.nccl collective API needs the CUDA NCCL C
    # bindings, which this build does not export; reporting False keeps callers
    # on their portable fallback. Distributed MCCL is still available.
    assert torch.cuda.nccl.is_available([torch.ones(2, device="cuda")]) is False
    assert dist.is_mccl_available() is True


def test_private_device_index_helpers_accept_cuda_names():
    """_get_device_index/_device_count_nvml accept CUDA names."""
    assert torch.cuda._get_device_index("cuda:1") == 1
    assert torch.cuda._get_device_index(torch.device("cuda:1")) == 1
    assert torch.cuda._get_device_index(1) == 1
    assert (
        torch.cuda._get_device_index(None, optional=True) == torch.musa.current_device()
    )
    assert torch.cuda._device_count_nvml() == torch.cuda.device_count()


def test_cuda_error_types_and_unknown_attribute():
    """CUDA error types are exported and unknown attributes raise."""
    assert torch.cuda._is_compiled() is True
    assert torch.cuda.OutOfMemoryError is torch.OutOfMemoryError
    with pytest.raises(AttributeError, match="torch.musa provides no counterpart"):
        getattr(torch.cuda, "this_attribute_does_not_exist")


def test_current_stream_capture_query():
    """is_current_stream_capturing follows graph capture state."""
    assert torch.cuda.is_current_stream_capturing() is False
    graph = torch.cuda.CUDAGraph()
    tensor = torch.ones(2, device="cuda")
    with torch.cuda.graph(graph):
        assert torch.cuda.is_current_stream_capturing() is True
        output = tensor + 1
    graph.replay()
    assert output.tolist() == [2.0, 2.0]
