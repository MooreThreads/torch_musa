"""Integration tests for the MTTX Python bindings."""

# pylint: disable=missing-function-docstring,protected-access

import importlib
import json

import pytest
import torch
from torch.profiler import ProfilerActivity, kineto_available, profile

from torch_musa import mttx, testing

requires_mttx = pytest.mark.skipif(
    not mttx.is_available(), reason="MTTX requires MUSA rc5.3.0 or newer"
)


def test_unavailable_runtime_raises():
    if mttx.is_available():
        pytest.skip("MTTX is available in this build")

    with pytest.raises(RuntimeError, match="MTTX"):
        mttx.mark("mttx_unavailable")


def test_torch_musa_mttx_namespace():
    assert torch.musa.mttx is mttx
    assert importlib.import_module("torch.musa.mttx") is mttx


@requires_mttx
@testing.skip_if_musa_unavailable
def test_range_push_pop_calls_mttx_runtime():
    depth = mttx.range_push("mttx_real_range")
    popped_depth = mttx.range_pop()
    assert isinstance(depth, int)
    assert popped_depth == depth


@requires_mttx
@testing.skip_if_musa_unavailable
def test_nested_range_push_pop_calls_mttx_runtime():
    outer_depth = mttx.range_push("mttx_outer_range")
    inner_depth = mttx.range_push("mttx_inner_range")
    assert mttx.range_pop() == inner_depth
    assert mttx.range_pop() == outer_depth


@requires_mttx
@testing.skip_if_musa_unavailable
def test_range_start_end_calls_mttx_runtime():
    range_id = mttx.range_start("mttx_real_range_start")
    mttx.range_end(range_id)
    assert isinstance(range_id, int)


@requires_mttx
@testing.skip_if_musa_unavailable
def test_mark_calls_mttx_runtime():
    assert mttx.mark("mttx_real_mark") is None


@requires_mttx
@testing.skip_if_musa_unavailable
def test_mttx_does_not_break_torch_profiler(tmp_path):
    if not kineto_available():
        pytest.skip("Kineto is required to inspect MTTX profiler events")

    trace_path = tmp_path / "mttx_trace.json"
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA],
    ) as prof:
        with mttx.range("mttx_profiler_range {}", 1):
            mttx.mark("mttx_profiler_mark")
            torch.ones(1, device="musa").add_(1)
        torch.musa.synchronize()

    prof.export_chrome_trace(str(trace_path))
    with trace_path.open(encoding="utf-8") as trace_file:
        events = json.load(trace_file)["traceEvents"]

    # MTTX emits annotations through the external MUSA profiling tool. Kineto's
    # Chrome trace does not necessarily contain those events unless that tool is
    # attached, so verify the profiler captured the real MUSA workload instead.
    assert any(event.get("cat") == "kernel" for event in events)


@requires_mttx
@testing.skip_if_musa_unavailable
def test_device_range_calls_mttx_runtime():
    handle = mttx._device_range_start("mttx_real_device_range")
    mttx._device_range_end(handle)
    torch.musa.synchronize()
    assert handle is not None


@requires_mttx
@testing.skip_if_musa_unavailable
def test_device_range_non_default_stream():
    stream = torch.musa.Stream()
    handle = mttx._device_range_start(
        "mttx_non_default_device_range", stream.musa_stream
    )
    with torch.musa.stream(stream):
        torch.ones(1, device="musa").add_(1)
    mttx._device_range_end(handle, stream.musa_stream)
    stream.synchronize()
    assert handle is not None
