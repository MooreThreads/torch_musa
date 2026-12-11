"""Tests for MUSA stream synchronization."""

import ctypes
import subprocess
import sys
import threading

import pytest
import torch
import torch_musa


def _check_pending_waits(kind):
    producer = torch.musa.Stream()
    consumers = [torch.musa.Stream(), torch.musa.Stream()]
    with torch.musa.stream(producer):
        value = torch.full((1,), 17, device="musa", dtype=torch.int32)
        outputs = [torch.empty_like(value) for _ in consumers]
    producer.synchronize()

    entered, resume, expired = (threading.Event() for _ in range(3))
    host_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    @host_fn
    def hold_consumer(_):
        entered.set()
        if not resume.wait(15):
            expired.set()

    launch = ctypes.CDLL("libmusart.so").musaLaunchHostFunc
    launch.argtypes = [ctypes.c_void_p, host_fn, ctypes.c_void_p]
    # One callback holds both consumers. The second stream queues a wait
    # behind it so the test does not need concurrent host callbacks.
    assert launch(consumers[0].musa_stream, hold_consumer, None) == 0
    try:
        assert entered.wait(10)
        barrier = consumers[0].record_event()
        consumers[1].wait_event(barrier)
        make_event = torch.musa.Event if kind != "torch_event" else torch.Event
        kwargs = {"device": "musa"} if kind == "torch_event" else {}
        if kind == "wait_stream":
            for stream in consumers:
                stream.wait_stream(producer)
        else:
            event = make_event(**kwargs)
            event.record(producer)
            for stream in consumers:
                event.wait(stream)
            producer.synchronize()
            assert event.query()
            del event

        # A new record on a waiting stream must not redirect the older wait.
        later = make_event(**kwargs)
        later.record(consumers[-1])
        for stream, out in zip(consumers, outputs):
            with torch.musa.stream(stream):
                out.copy_(value)
        assert not barrier.query()
    finally:
        resume.set()
        for stream in consumers:
            stream.synchronize()
    assert not expired.is_set()
    assert [out.item() for out in outputs] == [17, 17]


def _check_cyclic_wait_stream():
    producer = torch.musa.Stream()
    consumer = torch.musa.Stream()

    entered, resume, expired = (threading.Event() for _ in range(3))
    host_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    @host_fn
    def hold_producer(_):
        entered.set()
        if not resume.wait(15):
            expired.set()

    launch = ctypes.CDLL("libmusart.so").musaLaunchHostFunc
    launch.argtypes = [ctypes.c_void_p, host_fn, ctypes.c_void_p]
    assert launch(producer.musa_stream, hold_producer, None) == 0
    try:
        assert entered.wait(10)
        consumer.wait_stream(producer)

        # The first temporary wait event must not be recycled here. If it is,
        # its earlier consumer wait is redirected behind this new record and
        # forms a producer <-> consumer cycle.
        producer.wait_stream(consumer)
    finally:
        resume.set()
        producer.synchronize()
        consumer.synchronize()
    assert not expired.is_set()


@pytest.mark.parametrize("kind", ["musa_event", "torch_event", "wait_stream"])
def test_pending_event_destroy_after_stream_wait(kind):
    """Isolate a stalled device wait so pytest itself cannot hang."""
    if not torch_musa.is_available():
        pytest.skip("MUSA device is required")
    subprocess.run([sys.executable, __file__, kind], check=True, timeout=60)


def test_wait_stream_pending_event_not_recycled():
    """A pending edge wait must not be redirected into a dependency cycle."""
    if not torch_musa.is_available():
        pytest.skip("MUSA device is required")
    subprocess.run(
        [sys.executable, __file__, "cyclic_wait_stream"], check=True, timeout=60
    )


if __name__ == "__main__":
    if sys.argv[1] == "cyclic_wait_stream":
        _check_cyclic_wait_stream()
    else:
        _check_pending_waits(sys.argv[1])
