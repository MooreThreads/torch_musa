"""Process-level switches: visibility, launch blocking, availability, lazy init."""

# pylint: disable=invalid-name

import os
import subprocess
import sys
import tempfile

import pytest

from conftest import requires_musa, run_python_with_compat

pytestmark = requires_musa

_STATE_CODE = (
    "import os, torch, torch_musa;"
    "print(torch.musa.device_count(),"
    "os.environ.get('MUSA_VISIBLE_DEVICES'),"
    "os.environ.get('CUDA_VISIBLE_DEVICES'),"
    "torch.zeros(1, device='cuda').device.type)"
)


def _device_count_from_code(code, extra_env=None):
    result = run_python_with_compat(code, extra_env)
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


def test_env_var_enables_layer_during_torch_musa_import():
    """TORCH_MUSA_CUDA_COMPAT applies the layer during import."""
    count, musa_visible, cuda_visible, device_type = _device_count_from_code(
        _STATE_CODE
    )
    assert int(count) >= 1
    assert musa_visible == "None"
    assert cuda_visible == "None"
    assert device_type == "musa"


def test_cuda_visible_devices_restricts_musa_devices():
    """CUDA_VISIBLE_DEVICES restricts the visible MUSA device set."""
    baseline = int(_device_count_from_code(_STATE_CODE)[0])
    if baseline < 3:
        pytest.skip("needs at least three visible devices for this check")

    count, musa_visible, cuda_visible, device_type = _device_count_from_code(
        _STATE_CODE, {"CUDA_VISIBLE_DEVICES": "2"}
    )
    assert int(count) == 1
    assert musa_visible == "2"
    assert cuda_visible == "2"
    assert device_type == "musa"


def test_musa_visible_devices_wins_and_mirrors_to_cuda():
    """MUSA_VISIBLE_DEVICES wins and is mirrored to CUDA_VISIBLE_DEVICES."""
    count, musa_visible, cuda_visible, device_type = _device_count_from_code(
        _STATE_CODE,
        {"MUSA_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "0,1"},
    )
    assert int(count) == 1
    assert musa_visible == "2"
    assert cuda_visible == "2"
    assert device_type == "musa"


def test_cuda_launch_blocking_maps_to_musa():
    """CUDA_LAUNCH_BLOCKING maps to MUSA_LAUNCH_BLOCKING."""
    result = run_python_with_compat(
        "import os, torch_musa; print(os.environ.get('MUSA_LAUNCH_BLOCKING'))",
        {"CUDA_LAUNCH_BLOCKING": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"


def test_availability_report_can_be_disabled():
    """The opt-out switch reports the original CUDA availability."""
    baseline = int(_device_count_from_code(_STATE_CODE)[0])
    result = run_python_with_compat(
        "import torch;"
        "print(torch.cuda.is_available(),"
        "torch.cuda.device_count(),"
        "torch.zeros(1, device='cuda').device.type)",
        {"TORCH_MUSA_CUDA_COMPAT_REPORT_CUDA_AVAILABLE": "0"},
    )
    assert result.returncode == 0, result.stderr
    available, count, device_type = result.stdout.split()
    assert available == "False"
    assert int(count) == baseline
    assert device_type == "musa"


def test_first_device_use_initializes_the_runtime_lazily():
    """The MUSA runtime initializes on first device use."""
    result = run_python_with_compat(
        "import torch, torch_musa;"
        "print(torch.musa.is_initialized());"
        "torch.zeros(1, device='cuda');"
        "print(torch.musa.is_initialized())"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "True"]


def test_manual_import_applies_layer_without_env_var():
    """Importing torch_musa.cuda_compat alone applies the layer."""
    env = dict(os.environ)
    env.pop("TORCH_MUSA_CUDA_COMPAT", None)
    env.pop("MUSA_VISIBLE_DEVICES", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; import torch_musa.cuda_compat;"
            "print(torch.zeros(1, device='cuda').device.type)",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tempfile.gettempdir(),
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "musa"
