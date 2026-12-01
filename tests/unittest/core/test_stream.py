"""Tests for MUSA stream synchronization."""

import subprocess
import sys
import textwrap

import pytest
import torch


def test_pending_event_destroy_after_stream_wait():
    """A pending event may be destroyed after a cross-stream wait."""
    if not torch.musa.is_available():
        pytest.skip("MUSA device is required")

    script = textwrap.dedent("""
        import gc

        import torch
        import torch_musa

        producer = torch.musa.Stream()
        consumer = torch.musa.Stream()

        for _ in range(32):
            with torch.musa.stream(producer):
                torch_musa._sleep(20_000_000)

            event = torch.musa.Event()
            event.record(producer)
            consumer.wait_event(event)
            del event
            gc.collect()

            with torch.musa.stream(consumer):
                torch_musa._sleep(1)
            consumer.synchronize()

        for _ in range(32):
            with torch.musa.stream(producer):
                torch_musa._sleep(20_000_000)

            consumer.wait_stream(producer)
            gc.collect()

            with torch.musa.stream(consumer):
                torch_musa._sleep(1)
            consumer.synchronize()

        torch.musa.synchronize()
        """)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
