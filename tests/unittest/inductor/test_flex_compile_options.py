"""FlexAttention compiler options must remain separate from kernel constexprs."""

import copy
from unittest import mock

import pytest
import torch
from torch._inductor import config
from torch._inductor.utils import fresh_inductor_cache, run_and_get_code
from torch.nn.attention.flex_attention import flex_attention

import torch_musa  # pylint: disable=unused-import
from torch_musa.testing.base_test_tool import _HAS_TRITON


pytestmark = pytest.mark.skipif(not _HAS_TRITON, reason="Triton not installed")


@pytest.fixture(autouse=True)
def isolated_compile_cache():
    torch._dynamo.reset()
    with fresh_inductor_cache(), config.patch({"compile_threads": 1}):
        yield
    torch._dynamo.reset()


def inputs(requires_grad=False):
    torch.manual_seed(0)
    torch.musa.manual_seed_all(0)
    return [
        torch.randn(
            1,
            2,
            128,
            64,
            device="musa",
            dtype=torch.bfloat16,
            requires_grad=requires_grad,
        )
        for _ in range(3)
    ]


def kernel_options(**extra):
    return {
        "BACKEND": "TRITON",
        "BLOCK_M": 32,
        "BLOCK_N": 64,
        "num_warps": 4,
        "num_stages": 1,
        "USE_TMA": False,
        **extra,
    }


def capture_compile(calls):
    """Capture options and compiled metadata for FlexAttention template kernels."""
    import triton  # pylint: disable=import-outside-toplevel

    original = triton.compile

    def compile_kernel(source, *args, **kwargs):
        binary = original(source, *args, **kwargs)
        if source.name.startswith("triton_tem_") and "flex_attention" in source.name:
            calls.append((source.name, kwargs["options"].copy(), binary.metadata))
        return binary

    return mock.patch.object(triton, "compile", compile_kernel)


@pytest.mark.parametrize(
    "compiler_option", ["enable_fp_fusion", "allow_native_exp2_ftz"]
)
def test_compile_options_cache_and_constexprs(compiler_option):
    """Keep compiler options in cache identity and out of kernel constexprs."""
    from torch._inductor.runtime.triton_helpers import (  # pylint: disable=import-outside-toplevel
        get_backend_options,
    )

    if compiler_option not in get_backend_options():
        pytest.skip(f"Installed Triton does not support {compiler_option}")
    query, k, v = inputs()
    expected = torch.nn.functional.scaled_dot_product_attention(query, k, v)
    compiled = torch.compile(flex_attention, fullgraph=True)
    calls = []
    with capture_compile(calls):
        for index, enabled in enumerate((True, False, True)):
            compile_options = {compiler_option: enabled}
            if compiler_option == "allow_native_exp2_ftz":
                compile_options["enable_fp_fusion"] = False
            options = kernel_options(triton_compile_options=compile_options)
            before = copy.deepcopy(options)
            count = len(calls)
            actual, code = run_and_get_code(
                compiled, query, k, v, kernel_options=options
            )
            torch.musa.synchronize()
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
            assert options == before
            for source in code:
                assert "triton_compile_options : tl.constexpr" not in source
                assert f"{compiler_option} : tl.constexpr" not in source
            if index == 2:
                assert len(calls) == count  # The first True graph is reused.
            else:
                assert len(calls) == count + 1
                _, passed, metadata = calls[-1]
                for key, value in compile_options.items():
                    assert passed[key] is value
                    assert getattr(metadata, key) is value


@pytest.mark.parametrize("extra", [{}, {"triton_compile_options": {}}])
def test_compile_options_defaults(extra):
    """Preserve backend defaults when no explicit options are supplied."""
    query, k, v = inputs()
    calls = []
    with capture_compile(calls):
        actual = torch.compile(flex_attention, fullgraph=True)(
            query,
            k,
            v,
            kernel_options=kernel_options(**extra),
        )
    torch.musa.synchronize()
    expected = torch.nn.functional.scaled_dot_product_attention(query, k, v)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    assert calls
    assert all("allow_native_exp2_ftz" not in passed for _, passed, _ in calls)
    assert all(
        getattr(metadata, "allow_native_exp2_ftz", False) is False
        for _, _, metadata in calls
    )
    assert all(metadata.enable_fp_fusion is True for _, _, metadata in calls)


@pytest.mark.parametrize(
    "options, message",
    [
        (True, "must be a dict with string keys"),
        ({1: True}, "must be a dict with string keys"),
        ({"num_warps": 8}, "cannot override launch or target options"),
        ({"num_ctas": 2}, "cannot override launch or target options"),
        ({"arch": 32}, "cannot override launch or target options"),
        ({"allow_native_exp2_typo": True}, "Unsupported triton_compile_options"),
    ],
)
def test_compile_options_errors(options, message):
    """Reject malformed, reserved, and unsupported compiler options."""
    query, k, v = inputs()
    with pytest.raises(Exception, match=message):
        torch.compile(flex_attention, fullgraph=True)(
            query,
            k,
            v,
            kernel_options=kernel_options(triton_compile_options=options),
        )


def test_compile_options_forward_backward_prefixes():
    """Apply direction-specific options and preserve output and gradients."""
    query, k, v = inputs(requires_grad=True)
    ref_inputs = [x.detach().cpu().float().requires_grad_() for x in (query, k, v)]
    expected = torch.nn.functional.scaled_dot_product_attention(*ref_inputs)
    grad = torch.randn_like(query)
    expected.backward(grad.cpu().float())
    calls = []
    with capture_compile(calls):
        actual = torch.compile(flex_attention, fullgraph=True)(
            query,
            k,
            v,
            kernel_options=kernel_options(
                triton_compile_options={"enable_fp_fusion": False},
                fwd_triton_compile_options={"enable_fp_fusion": True},
                bwd_triton_compile_options={"enable_fp_fusion": False},
                bwd_BLOCK_M1=32,
                bwd_BLOCK_N1=32,
                bwd_BLOCK_M2=32,
                bwd_BLOCK_N2=32,
            ),
        )
        actual.backward(grad)
    torch.musa.synchronize()
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.02, rtol=0.02)
    for result, reference in zip((query, k, v), ref_inputs):
        torch.testing.assert_close(
            result.grad.cpu().float(), reference.grad, atol=0.04, rtol=0.04
        )
    forward = [passed for name, passed, _ in calls if "backward" not in name]
    backward = [passed for name, passed, _ in calls if "backward" in name]
    assert forward and backward
    assert all(passed["enable_fp_fusion"] is True for passed in forward)
    assert all(passed["enable_fp_fusion"] is False for passed in backward)


def test_compile_options_decode():
    """Forward compiler options through the decode template path."""
    query, k, v = inputs()
    query = query[:, :, :16].contiguous()
    expected = torch.nn.functional.scaled_dot_product_attention(query, k, v)
    calls = []
    with capture_compile(calls):
        actual = torch.compile(flex_attention, fullgraph=True)(
            query,
            k,
            v,
            kernel_options=kernel_options(
                BACKEND="TRITON_DECODE",
                BLOCK_M=16,
                triton_compile_options={"enable_fp_fusion": False},
            ),
        )
    torch.musa.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    assert calls
    assert all(passed["enable_fp_fusion"] is False for _, passed, _ in calls)
