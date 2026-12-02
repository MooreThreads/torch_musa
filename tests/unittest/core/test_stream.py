"""Tests for MUSA stream synchronization."""

import subprocess
import sys
import textwrap

import pytest
import torch_musa


def test_pending_event_destroy_after_stream_wait():
    """A pending event may be destroyed after a cross-stream wait."""
    if not torch_musa.is_available():
        pytest.skip("MUSA device is required")

    script = textwrap.dedent("""
        import torch
        import torch_musa

        producer = torch.musa.Stream()
        consumers = [torch.musa.Stream(), torch.musa.Stream()]
        with torch.musa.stream(producer):
            value = torch.zeros(1, device="musa", dtype=torch.int32)
        producer.synchronize()
        for i, kind in enumerate(("musa_event", "torch_event", "wait_stream"), 1):
            gates = []
            for stream in consumers:
                with torch.musa.stream(stream):
                    torch_musa._sleep(300_000_000)
                    gates.append(stream.record_event())
            with torch.musa.stream(producer):
                value.fill_(i)
            make_event = (
                (lambda: torch.Event(device="musa"))
                if kind == "torch_event" else torch.musa.Event
            )
            if kind == "wait_stream":
                for stream in consumers:
                    stream.wait_stream(producer)
            else:
                event = make_event()
                event.record(producer)
                for stream in consumers:
                    event.wait(stream)
                producer.synchronize()
                assert event.query()
                del event
            assert any(not gate.query() for gate in gates), "consumer backlog missed"

            outputs = []
            for stream in consumers:
                with torch.musa.stream(stream):
                    outputs.append(value + 1)
            # A new record after the wait must not redirect that wait to itself.
            next_event = make_event()
            next_event.record(consumers[-1])
            for stream in consumers:
                stream.synchronize()
            assert [out.item() for out in outputs] == [i + 1, i + 1]
        """)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
