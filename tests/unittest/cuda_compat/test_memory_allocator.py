"""CUDA-named memory pool and pluggable allocator compatibility."""

# pylint: disable=invalid-name

import os
import shutil
import subprocess
import sys

import pytest
import torch

from conftest import requires_musa
from torch.cuda.memory import CUDAPluggableAllocator, MUSAPluggableAllocator
from torch_musa.utils.musa_extension import MUSA_HOME

pytestmark = requires_musa


def test_mempool_and_use_mem_pool_with_cuda_names():
    """MemPool/use_mem_pool work through the CUDA names."""
    pool = torch.cuda.MemPool()
    baseline = pool.use_count()
    with torch.cuda.use_mem_pool(pool):
        assert pool.use_count() == baseline + 1
        tensor = torch.ones(1024, device="cuda")
    assert tensor.device.type == "musa"
    assert pool.use_count() == baseline
    assert tensor.sum().item() == 1024.0


def test_cuda_named_pool_entry_points_allocate_from_the_pool():
    """CUDA-named pool entry points allocate and release from a MemPool."""
    pool = torch.cuda.MemPool()
    device = torch.musa.current_device()

    torch._C._cuda_beginAllocateCurrentThreadToPool(device, pool.id)
    try:
        tensor = torch.ones(4, device="cuda")
    finally:
        torch._C._cuda_endAllocateToPool(device, pool.id)

    assert tensor.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert pool.use_count() >= 1
    torch._C._cuda_releasePool(device, pool.id)


def test_cuda_pluggable_allocator_alias():
    """torch.cuda.memory exposes the MUSA pluggable allocator."""
    assert CUDAPluggableAllocator is MUSAPluggableAllocator
    assert torch.cuda.CUDAPluggableAllocator is MUSAPluggableAllocator


def test_cuda_pluggable_allocator_allocates_through_cuda_name(tmp_path):
    """A real allocator .so loaded through ``torch.cuda.memory`` controls memory."""
    if shutil.which("g++") is None:
        pytest.skip("g++ is required to build the test allocator")

    source = tmp_path / "allocator.cpp"
    library = tmp_path / "allocator.so"
    source.write_text("""
        #include <sys/types.h>
        #include <musa_runtime_api.h>

        extern "C" {
            int musa_malloc_cnt = 0;
            int musa_free_cnt = 0;

            void* my_alloc(size_t size, int device, void* stream) {
                void* ptr;
                musaMalloc(&ptr, size);
                musa_malloc_cnt += 1;
                return ptr;
            }

            void my_free(void* ptr, size_t size, int device, void* stream) {
                musaFree(ptr);
                musa_free_cnt += 1;
            }
        }
        """)
    compile_result = subprocess.run(
        [
            "g++",
            str(source),
            "-o",
            str(library),
            f"-I{MUSA_HOME}/include",
            "-lmusart",
            f"-L{MUSA_HOME}/lib",
            "-shared",
            "-fPIC",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if compile_result.returncode != 0:
        pytest.skip(f"allocator build failed: {compile_result.stderr[:200]}")

    code = f"""
import ctypes
import torch
from torch.cuda.memory import CUDAPluggableAllocator

allocator = CUDAPluggableAllocator({str(library)!r}, "my_alloc", "my_free")
torch.cuda.memory.change_current_allocator(allocator)
lib = ctypes.CDLL({str(library)!r})
malloc_cnt = ctypes.c_int.in_dll(lib, "musa_malloc_cnt")
free_cnt = ctypes.c_int.in_dll(lib, "musa_free_cnt")

first = torch.randn(16, device="cuda")
second = torch.randn(16, device="cuda")
print("allocated", malloc_cnt.value, free_cnt.value)
del first
print("freed_one", free_cnt.value)
del second
print("freed_both", free_cnt.value)
"""
    env = dict(os.environ, TORCH_MUSA_CUDA_COMPAT="1")
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [
        "allocated",
        "2",
        "0",
        "freed_one",
        "1",
        "freed_both",
        "2",
    ]
