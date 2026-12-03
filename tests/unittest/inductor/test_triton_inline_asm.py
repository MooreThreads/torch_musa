# pylint: disable=missing-module-docstring, missing-function-docstring, invalid-name
import pytest
import torch
from torch._inductor import config as inductor_config
from torch._inductor.test_case import TestCase
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)

import torch_musa  # pylint: disable=unused-import
from torch_musa.testing.base_test_tool import MUSA_AVAILABLE

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")


@triton.jit
def kernel_inline_asm_double_quotes(in_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    data = tl.load(in_ptr + offsets, mask=offsets < numel)
    cos_pow = tl.inline_asm_elementwise(
        asm="""
        .mtx
        ftrm1.cos $0.f32, $1.f32;
        ftrm1.ex2 $0.f32, $0.f32;
        """,
        constraints="=f, f",
        args=[data],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + offsets, cos_pow, mask=offsets < numel)


@triton.jit
def kernel_inline_asm_single_quotes(in_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    data = tl.load(in_ptr + offsets, mask=offsets < numel)
    cos_pow = tl.inline_asm_elementwise(
        asm='''
        .mtx
        // double quotes to pacify the linter """!!!"""
        ftrm1.cos $0.f32, $1.f32;
        ftrm1.ex2 $0.f32, $0.f32;
        ''',
        constraints="=f, f",
        args=[data],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(out_ptr + offsets, cos_pow, mask=offsets < numel)


@instantiate_parametrized_tests
@pytest.mark.skipif(not MUSA_AVAILABLE, reason="No MUSA device is detected")
class TestTritonInlineAsm(TestCase):
    """Test Triton inline assembly on MUSA."""

    @inductor_config.patch({"triton.autotune_at_compile_time": True})
    @parametrize("quotes", ["single", "double"])
    def test_kernel_inline_asm(self, quotes):
        kernel = (
            kernel_inline_asm_single_quotes
            if quotes == "single"
            else kernel_inline_asm_double_quotes
        )

        def fn(inp):
            sz = inp.size(0)
            x = torch.empty(sz, device="musa")
            BLOCK_SIZE = 32
            grid = (triton.cdiv(sz, BLOCK_SIZE),)
            kernel[grid](inp, x, sz, BLOCK_SIZE)
            return x

        inp = torch.randn(345, device="musa")
        actual = fn(inp)
        expected = torch.compile(fn, fullgraph=True)(inp)
        self.assertEqual(actual, expected)
