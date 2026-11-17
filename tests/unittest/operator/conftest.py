"""Pytest hooks for operator unit tests."""

import gc
import os

import pytest
import torch

_EMPTY_CACHE_AFTER_TEST = os.getenv("TORCH_MUSA_EMPTY_CACHE_AFTER_TEST") == "1"


@pytest.fixture(params=[False, True], ids=["default", "deterministic"])
def deterministic(request):
    """Run an operator test in both modes and restore the caller's settings."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(request.param, warn_only=False)
        yield request.param
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _clear_musa_cache():
    if not torch.musa.is_available():
        return

    gc.collect()
    torch.musa.empty_cache()


def pytest_runtest_teardown(item, nextitem):
    if not _EMPTY_CACHE_AFTER_TEST:
        return

    if nextitem is None or item.path != nextitem.path:
        _clear_musa_cache()
