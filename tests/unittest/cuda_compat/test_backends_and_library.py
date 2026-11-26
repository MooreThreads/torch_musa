"""torch.backends, torch.library, cpp_extension and ctypes compatibility."""

# pylint: disable=invalid-name

import ctypes
import os
import warnings

import pytest
import torch
from torch.utils import cpp_extension

from conftest import requires_musa, run_python_with_compat
from torch_musa.utils import musa_extension

pytestmark = requires_musa


# ---------------------------------------------------------------------------
# torch.backends.cuda / cudnn
# ---------------------------------------------------------------------------
def test_backends_cuda_reports_built_and_cudnn_available():
    """torch.backends.cuda/cudnn report a usable build on MUSA."""
    assert torch.backends.cuda.is_built() is True
    assert torch.backends.cudnn.is_available() is True

    previous = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = True
        assert torch.backends.cudnn.benchmark is True
        torch.backends.cudnn.deterministic = True
        assert torch.backends.cudnn.deterministic is True
    finally:
        torch.backends.cudnn.benchmark = previous
        torch.backends.cudnn.deterministic = False


def test_backends_cuda_matmul_legacy_tf32_flag_controls_musa():
    """The legacy allow_tf32 flag switches the MUSA matmul setting."""
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.musa.matmul.allow_tf32 is True

        torch.backends.cuda.matmul.allow_tf32 = False
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.musa.matmul.allow_tf32 is False
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def test_float32_matmul_precision_syncs_to_musa():
    """set_float32_matmul_precision updates the MUSA TF32 flag."""
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.musa.matmul.allow_tf32 is True
        assert torch.backends.cuda.matmul.fp32_precision == "tf32"

        torch.set_float32_matmul_precision("highest")
        assert torch.backends.musa.matmul.allow_tf32 is False
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_backends_cuda_matmul_fp32_precision_new_api():
    """The new API keeps CUDA's legacy/new mixing semantics."""
    code = """
import torch
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.fp32_precision = "tf32"
print(torch.backends.cuda.matmul.fp32_precision, torch.backends.musa.matmul.allow_tf32)
try:
    torch.get_float32_matmul_precision()
    print("no-error")
except RuntimeError as exc:
    print("mixed" if "mix of the legacy and new APIs" in str(exc) else "other")
"""
    result = run_python_with_compat(code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["tf32", "True", "mixed"]


def test_sdp_kernel_context_and_preferred_blas_library():
    """SDP kernel selection and preferred BLAS library remain queryable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_math=True, enable_mem_efficient=False
        ):
            assert torch.backends.cuda.math_sdp_enabled() is True
            assert torch.backends.cuda.flash_sdp_enabled() is False
            assert torch.backends.cuda.mem_efficient_sdp_enabled() is False

    previous = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library("cublas")
    assert torch.backends.cuda.preferred_blas_library() == previous


# ---------------------------------------------------------------------------
# torch.library dispatch keys
# ---------------------------------------------------------------------------
def test_library_cuda_dispatch_key():
    """A CUDA dispatch-key implementation runs for MUSA tensors."""
    library = torch.library.Library("cuda_compat_dispatch", "DEF")
    library.define("double_it(Tensor x) -> Tensor")
    library.impl("double_it", lambda x: x * 2, "CUDA")

    result = torch.ops.cuda_compat_dispatch.double_it(torch.ones(3, device="cuda"))
    assert result.device.type == "musa"
    assert result.tolist() == [2.0, 2.0, 2.0]


def test_library_impl_block_with_cuda_dispatch_key():
    """A CUDA-keyed Library(IMPL) block registers on MUSA."""
    namespace = "cuda_compat_block"
    definition = torch.library.Library(namespace, "DEF")
    definition.define("block_double(Tensor x) -> Tensor")

    implementation = torch.library.Library(namespace, "IMPL", "CUDA")
    implementation.impl("block_double", lambda x: x * 2, "CUDA")

    result = torch.ops.cuda_compat_block.block_double(torch.ones(2, device="cuda"))
    assert result.tolist() == [2.0, 2.0]


def test_library_autograd_cuda_dispatch_key():
    """AutogradCUDA implementations register on MUSA."""
    library = torch.library.Library("cuda_compat_autograd", "DEF")
    library.define("triple_it(Tensor x) -> Tensor")
    library.impl("triple_it", lambda x: x * 3, "AutogradCUDA")

    result = torch.ops.cuda_compat_autograd.triple_it(
        torch.ones(2, device="cuda", requires_grad=True)
    )
    assert result.tolist() == [3.0, 3.0]


def test_custom_op_with_torch_device_annotation():
    """custom_op accepts a torch.device annotation with cuda."""

    @torch.library.custom_op("cuda_compat_device_op::zeros_on", mutates_args=())
    def zeros_on(size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(size, device=device)

    result = torch.ops.cuda_compat_device_op.zeros_on(3, torch.device("cuda"))
    assert result.device.type == "musa"
    assert result.tolist() == [0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# torch.utils.cpp_extension
# ---------------------------------------------------------------------------
def test_cpp_extension_cuda_paths_resolve_to_musa_installation():
    """cpp_extension CUDA paths and extension class map to the MUSA install."""
    assert cpp_extension.CUDA_HOME == musa_extension.MUSA_HOME
    assert os.path.isdir(cpp_extension.CUDA_HOME)

    cuda_include_paths = cpp_extension.include_paths(device_type="cuda")
    # cuda=True is the legacy spelling accepted by the compatibility layer.
    # pylint: disable-next=unexpected-keyword-arg
    legacy_include_paths = cpp_extension.include_paths(cuda=True)
    assert cuda_include_paths == legacy_include_paths
    assert os.path.join(cpp_extension.CUDA_HOME, "include") in cuda_include_paths
    assert all(os.path.isdir(path) for path in cuda_include_paths)

    cuda_library_paths = cpp_extension.library_paths(device_type="cuda")
    # pylint: disable-next=unexpected-keyword-arg
    assert cuda_library_paths == cpp_extension.library_paths(cuda=True)
    assert all(os.path.isdir(path) for path in cuda_library_paths)

    extension = cpp_extension.CUDAExtension("cuda_compat_probe", [])
    assert extension.name == "cuda_compat_probe"


# ---------------------------------------------------------------------------
# ctypes.CDLL symbol translation
# ---------------------------------------------------------------------------
def test_ctypes_cdll_translates_cuda_symbols():
    """ctypes resolves cuda-prefixed symbols against a MUSA library."""
    try:
        library = ctypes.CDLL("libmusart.so")
    except OSError:  # pragma: no cover - depends on the loader path
        pytest.skip("libmusart.so is not loadable directly")

    error_string = library.cudaGetErrorString
    error_string.argtypes = [ctypes.c_int]
    error_string.restype = ctypes.c_char_p
    assert error_string(0) == b"no error"

    buffer = ctypes.create_string_buffer(4096)
    register = library.cudaHostRegister
    register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    register.restype = ctypes.c_int
    unregister = library.cudaHostUnregister
    unregister.argtypes = [ctypes.c_void_p]
    unregister.restype = ctypes.c_int

    assert register(ctypes.addressof(buffer), len(buffer), 0) == 0
    assert unregister(ctypes.addressof(buffer)) == 0
