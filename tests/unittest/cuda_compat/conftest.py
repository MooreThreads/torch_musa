"""Shared setup for the CUDA-to-MUSA compatibility tests.

Importing ``torch_musa.cuda_compat`` applies the patches process-wide, so it
must happen before any test module is collected.
"""

import os
import subprocess
import sys
import tempfile

import pytest

import torch_musa  # noqa: F401

# Applying the compatibility layer is the subject under test.
import torch_musa.cuda_compat  # noqa: F401,E402

requires_musa = pytest.mark.skipif(
    not torch_musa.is_available(), reason="requires a MUSA device"
)
requires_two_devices = pytest.mark.skipif(
    torch_musa.device_count() < 2, reason="requires at least two MUSA devices"
)


def import_or_skip(module_name):
    """Import a module, skipping the test when the module is absent."""
    return pytest.importorskip(module_name)


def run_python_with_compat(code, extra_env=None, timeout=300):
    """Run ``code`` in a fresh interpreter with the compatibility layer on.

    Process-level settings (device visibility, allocator, first-use
    initialisation) cannot be tested in-process, so those tests pay for a
    subprocess.
    """
    env = dict(os.environ, TORCH_MUSA_CUDA_COMPAT="1")
    for name in (
        "MUSA_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_LAUNCH_BLOCKING",
        "MUSA_LAUNCH_BLOCKING",
    ):
        env.pop(name, None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=tempfile.gettempdir(),
        timeout=timeout,
        check=False,
    )
