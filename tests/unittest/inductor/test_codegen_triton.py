"""Test CodegenTriton"""

# pylint: disable=missing-function-docstring, unused-import, import-outside-toplevel
import sys
import subprocess
import pytest
import torch
from torch._inductor import config as inductor_config
from torch._inductor.codecache import PyCodeCache
from torch.testing._internal.common_utils import (
    TestCase as TorchTestCase,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)
from torch._inductor.utils import fresh_inductor_cache, run_and_get_code
import torch_musa
from torch_musa import mttx
from torch_musa.testing.base_test_tool import MUSA_AVAILABLE, _HAS_TRITON

_AVG_POOL_KWARGS = [
    subtest({}, name="default"),
    subtest({"count_include_pad": False}, name="count_exclude_pad"),
    subtest({"divisor_override": 123}, name="divisor_override"),
]

_GENERATED_MODULE_TIMEOUT_S = 600

requires_mttx = pytest.mark.skipif(
    not mttx.is_available(), reason="MTTX requires MUSA rc5.3.0 or newer"
)


@instantiate_parametrized_tests
@pytest.mark.skipif(not MUSA_AVAILABLE, reason="No MUSA device is detected")
@pytest.mark.skipif(not _HAS_TRITON, reason="Triton not enabled")
class TestCodegenTriton(TorchTestCase):
    """Test class of CodegenTriton"""

    def get_compiled_module(self):
        """Return the one generated module with a harness; needs a fresh cache."""
        compiled_modules = [
            module
            for module in PyCodeCache.modules
            if hasattr(module, "benchmark_compiled_module")
        ]
        self.assertEqual(
            len(compiled_modules),
            1,
            f"Expected exactly one compiled module, found {len(compiled_modules)}",
        )
        return compiled_modules[0]

    def _assert_matches_eager(self, func, *args, rtol=None, atol=None):
        expected = func(*args)
        with fresh_inductor_cache():
            result = torch.compile(func, fullgraph=True)(*args)
        self.assertEqual(result, expected, rtol=rtol, atol=atol)
        return result

    def _assert_backward_matches_eager(
        self, func, x, *, rtol, atol, grad_rtol, grad_atol
    ):
        expected_x = x.detach().clone().requires_grad_()
        expected = func(expected_x)
        expected.backward()
        with fresh_inductor_cache():
            result = torch.compile(func, fullgraph=True)(x)
            result.backward()
        self.assertEqual(result, expected, rtol=rtol, atol=atol)
        self.assertEqual(x.grad, expected_x.grad, rtol=grad_rtol, atol=grad_atol)

    def test_add(self):
        def _add_mul_fused(a, b, c):
            return (a + b) * c

        a = torch.randn((8, 8), device="musa")
        b = torch.randn((8, 8), device="musa")
        c = torch.randn((8, 8), device="musa")
        expected = _add_mul_fused(a, b, c)

        with fresh_inductor_cache():
            result = torch.compile(_add_mul_fused)(a, b, c)
            self.assertEqual(result, expected)

            compiled_module = self.get_compiled_module()
            benchmark = subprocess.run(
                [sys.executable, compiled_module.__file__],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=_GENERATED_MODULE_TIMEOUT_S,
                check=False,
            )

        # A crashing harness may emit undecodable bytes; don't mask it.
        bench_output = benchmark.stdout.decode(errors="replace")
        self.assertEqual(
            benchmark.returncode,
            0,
            f"benchmark harness exited with {benchmark.returncode}:\n{bench_output}",
        )
        self.assertTrue(bench_output.strip(), "benchmark harness printed nothing")

    @requires_mttx
    @inductor_config.patch("annotate_training", True)
    def test_annotate_training_mttx(self):
        def _add(a, b):
            return a + b

        a = torch.randn((8, 8), device="musa")
        b = torch.randn((8, 8), device="musa")
        expected = _add(a, b)

        with fresh_inductor_cache():
            result, (code,) = run_and_get_code(
                torch.compile(_add, fullgraph=True), a, b
            )

        self.assertEqual(result, expected)
        self.assertNotIn("from torch.cuda import nvtx", code)
        self.assertIn("nvtx = torch.musa.mttx", code)
        self.assertIn("nvtx._device_range_start(", code)
        self.assertIn("nvtx._device_range_end(", code)

    @inductor_config.patch("allow_buffer_reuse", True)
    def test_triton_input_buffer_reuse(self):
        """Reuse Triton kernel buffers while keeping the required allocations."""
        from torch.testing._internal.triton_utils import mul2_kernel

        numel = 10

        def _mul2(x):
            y = torch.empty_like(x)
            mul2_kernel[(numel,)](
                in_ptr0=x,
                out_ptr=y,
                n_elements=x.numel(),
                BLOCK_SIZE=1,
            )
            return y

        def f(x):
            for _ in range(4):
                # The output of one kernel is the input to the next kernel, but
                # at some point we should reuse buffers not allocate new ones.
                x = _mul2(x)
            return x + 1

        x = torch.randn(numel, device="musa", dtype=torch.float32)
        eager_out = f(x)
        with fresh_inductor_cache():
            compiled_out, (code,) = run_and_get_code(torch.compile(f), x)
        self.assertEqual(compiled_out, eager_out)

        # Check that we're allocating the minimal # of buffers.
        if inductor_config.cpp_wrapper:
            num_bufs_allocated = code.count("aoti_torch_empty_strided(")
        else:
            num_bufs_allocated = code.count(
                f" = empty_strided(({numel}, ), (1, ), "
                f"device='{x.device.type}', dtype=torch.float32)"
            )
        self.assertEqual(num_bufs_allocated, 2)

        # Check we're reusing buffers if not allocating.
        num_bufs_reused = code.count(
            "// reuse" if inductor_config.cpp_wrapper else "# reuse"
        )
        self.assertEqual(num_bufs_reused, 3)

    def test_sqrt_match_eager(self):
        def _sqrt(x):
            return torch.sqrt(x)

        x = torch.tensor(
            [68.2929458618164, 23.02151870727539, 93.42744445800781],
            device="musa",
            dtype=torch.float32,
        )
        self._assert_matches_eager(_sqrt, x, rtol=0, atol=0)

    def test_normalize_match_eager(self):
        def _normalize(x):
            return torch.nn.functional.normalize(x, dim=-1)

        x = torch.tensor(
            [
                [3.799999, 0.0, 0.0],
                [68.2929458618164, 1.0, 0.0],
                [-0.2819808, 1.1561252, -0.3455162],
            ],
            device="musa",
            dtype=torch.float32,
        )
        self._assert_matches_eager(_normalize, x, rtol=1e-6, atol=0)

    def test_normalize_norm_leq_one(self):
        def _normalize(x):
            return torch.nn.functional.normalize(x, dim=-1)

        x = torch.tensor([[3.799999, 0.0, 0.0]], device="musa", dtype=torch.float32)
        with fresh_inductor_cache():
            result = torch.compile(_normalize, fullgraph=True)(x)
        self.assertTrue(torch.all(result.norm(dim=-1) <= 1.0))

    @parametrize("pool_kwargs", _AVG_POOL_KWARGS)
    def test_avg_pool_large(self, pool_kwargs):
        def _avg_pool(x):
            return torch.nn.functional.avg_pool2d(
                x,
                kernel_size=(32, 32),
                stride=(32, 32),
                ceil_mode=True,
                **pool_kwargs,
            )

        x = torch.randn((1, 32, 9, 9), device="musa", dtype=torch.float16)
        self._assert_matches_eager(_avg_pool, x, rtol=1e-3, atol=1e-5)

    @parametrize("pool_kwargs", _AVG_POOL_KWARGS)
    def test_avg_pool_large_backward(self, pool_kwargs):
        def _avg_pool(x):
            return torch.nn.functional.avg_pool2d(
                x,
                kernel_size=(32, 32),
                stride=(32, 32),
                ceil_mode=True,
                **pool_kwargs,
            ).sum()

        x = torch.randn(
            (1, 1, 9, 9), device="musa", dtype=torch.float32, requires_grad=True
        )
        self._assert_backward_matches_eager(
            _avg_pool, x, rtol=1e-5, atol=1e-6, grad_rtol=1e-6, grad_atol=0
        )

    def test_avg_pool1d_large_backward(self):
        def _avg_pool(x):
            return torch.nn.functional.avg_pool1d(
                x, kernel_size=32, stride=32, ceil_mode=True
            ).sum()

        x = torch.randn(
            (1, 1, 9), device="musa", dtype=torch.float32, requires_grad=True
        )
        self._assert_backward_matches_eager(
            _avg_pool, x, rtol=1e-5, atol=1e-6, grad_rtol=1e-6, grad_atol=0
        )

    def test_avg_pool3d(self):
        def _avg_pool(x):
            return torch.nn.functional.avg_pool3d(
                x,
                kernel_size=(9, 9, 9),
                stride=(9, 9, 9),
                ceil_mode=True,
            )

        x = torch.randn((1, 4, 9, 9, 9), device="musa", dtype=torch.float16)
        self._assert_matches_eager(_avg_pool, x, rtol=1e-3, atol=1e-5)
