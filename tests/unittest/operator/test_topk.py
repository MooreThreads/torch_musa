"""Test topk operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import torch
import pytest
import torch_musa

from torch_musa import testing

input_data = testing.get_raw_data()
float_dtypes = [torch.float32, torch.float16]
# bf16 is not supported on arch older than qy2
if testing.get_musa_arch() >= 22:
    float_dtypes.append(torch.bfloat16)
largest = [False, True]


# TODO(MT-AI): fix error when testing on GPU 1
@testing.test_on_nonzero_card_if_multiple_musa_device(0)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize("largest", largest)
@pytest.mark.parametrize("sort", [True])
def test_topk_sorted_true(input_data, dtype, largest, sort):
    input_args = {}
    input_args["input"] = input_data.to(dtype)
    dim = torch.randint(input_data.dim(), (1,)).item()
    if input_data.size()[dim] == 0:
        return
    k = torch.randint(input_data.size()[dim], (1,)).item()
    input_args["dim"] = dim
    input_args["k"] = k
    input_args["largest"] = largest
    input_args["sorted"] = sort
    test = testing.OpTest(func=torch.topk, input_args=input_args)
    if dtype == torch.float32:
        test.check_result()
    if dtype == torch.float16:
        test.check_musafp16_vs_musafp32()
    if dtype == torch.bfloat16:
        test.check_musabf16_vs_musafp16()
    test.check_out_ops()
    test.check_grad_fn()


# TODO(MT-AI): fix error when testing on GPU 1
@testing.test_on_nonzero_card_if_multiple_musa_device(0)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize("largest", largest)
@pytest.mark.parametrize("sort", [False])
@pytest.mark.parametrize("k", [1, 2])
def test_topk_sorted_false(input_data, dtype, largest, sort, k):
    input_args = {}
    input_args["input"] = input_data.to(dtype)
    input_args["dim"] = 0
    input_args["k"] = k
    input_args["largest"] = largest
    input_args["sorted"] = sort
    test = testing.OpTest(
        func=torch.topk, input_args=input_args, ignored_result_indices=[1]
    )
    if dtype == torch.float32:
        test.check_result()
    if dtype == torch.float16:
        test.check_musafp16_vs_musafp32()
    if dtype == torch.bfloat16:
        test.check_musabf16_vs_musafp16()
    test.check_out_ops()
    test.check_grad_fn()


def _check_wide_topk_result(x_cpu, vals_m, idx_m, k, dim, largest, sorted_flag):
    vals_ref, _ = torch.topk(x_cpu, k, dim=dim, largest=largest, sorted=True)
    vals_got = vals_m.cpu()
    idx_got = idx_m.cpu()
    assert vals_got.shape == vals_ref.shape
    assert idx_got.shape == vals_ref.shape
    assert idx_got.dtype == torch.int64
    if k == 0:
        return

    width = x_cpu.size(dim)
    assert (idx_got >= 0).all() and (idx_got < width).all()

    # Every returned (value, index) must match x[index] exactly (including NaN).
    gathered = torch.gather(x_cpu, dim, idx_got)
    torch.testing.assert_close(vals_got, gathered, atol=0.0, rtol=0.0, equal_nan=True)

    # Indices along dim must be unique within every slice.
    idx_moved = idx_got.movedim(dim, -1).reshape(-1, k)
    if k > 1:
        idx_sorted, _ = torch.sort(idx_moved, dim=-1)
        assert (idx_sorted[:, 1:] > idx_sorted[:, :-1]).all()

    if sorted_flag:
        torch.testing.assert_close(
            vals_got, vals_ref, atol=0.0, rtol=0.0, equal_nan=True
        )
    else:
        vals_got_sorted, _ = torch.sort(vals_got, dim=dim, descending=largest)
        torch.testing.assert_close(
            vals_got_sorted, vals_ref, atol=0.0, rtol=0.0, equal_nan=True
        )


@testing.test_on_nonzero_card_if_multiple_musa_device(0)
@pytest.mark.parametrize(
    "shape,k,dim",
    [
        ((64, 8192), 512, -1),
        ((16, 16384), 512, -1),
        ((32, 5123), 64, -1),
        ((4, 32768), 128, -1),
        ((2, 129280), 64, -1),
        ((2, 4, 8192), 128, -1),
        ((8192, 16), 128, 0),
        ((2, 8192, 4), 64, 1),
        ((4, 6000), 0, -1),
    ],
)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("sorted_flag", [True, False])
def test_topk_wide_fp32_accuracy(shape, k, dim, largest, sorted_flag):
    torch.manual_seed(1234)
    x_cpu = torch.randn(shape, dtype=torch.float32)
    vals_m, idx_m = torch.topk(
        x_cpu.musa(), k, dim=dim, largest=largest, sorted=sorted_flag
    )
    _check_wide_topk_result(x_cpu, vals_m, idx_m, k, dim, largest, sorted_flag)


@testing.test_on_nonzero_card_if_multiple_musa_device(0)
@pytest.mark.parametrize("largest", [True, False])
def test_topk_wide_fp32_k_equals_width_unsorted(largest):
    torch.manual_seed(7)
    x_cpu = torch.randn(4, 6000, dtype=torch.float32)
    vals_m, idx_m = torch.topk(
        x_cpu.musa(), 6000, dim=-1, largest=largest, sorted=False
    )
    _check_wide_topk_result(x_cpu, vals_m, idx_m, 6000, -1, largest, False)


@testing.test_on_nonzero_card_if_multiple_musa_device(0)
@pytest.mark.parametrize("rows,width,k", [(16, 8192, 512), (4, 32768, 256)])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("sorted_flag", [True, False])
def test_topk_wide_fp32_ties_and_poisoned_out(rows, width, k, largest, sorted_flag):
    """Regression test for #180: wide tied inputs must overwrite every tail slot."""
    x_cpu = torch.ones((rows, width), dtype=torch.float32) * 0.25
    x_cpu[:, ::1024] = 1.0
    x_cpu[:, 1::2048] = -1.0

    vals_out = torch.full((rows, k), -99999.0, device="musa", dtype=torch.float32)
    idx_out = torch.full((rows, k), -1, device="musa", dtype=torch.int64)
    torch.topk(
        x_cpu.musa(),
        k,
        dim=-1,
        largest=largest,
        sorted=sorted_flag,
        out=(vals_out, idx_out),
    )
    _check_wide_topk_result(x_cpu, vals_out, idx_out, k, -1, largest, sorted_flag)


@testing.test_on_nonzero_card_if_multiple_musa_device(0)
@pytest.mark.parametrize("rows,width", [(8, 8192), (2, 20000)])
@pytest.mark.parametrize("largest", [True, False])
def test_topk_wide_fp32_special_values(rows, width, largest):
    """Verify +NaN, -NaN, +Inf, -Inf, -0.0, and +0.0 ordering matches CPU."""
    torch.manual_seed(99)
    x_cpu = torch.randn((rows, width), dtype=torch.float32)
    neg_nan = torch.tensor(float("nan"), dtype=torch.float32)
    neg_nan = torch.copysign(neg_nan, torch.tensor(-1.0, dtype=torch.float32))
    for row in range(rows):
        x_cpu[row, 3] = float("nan")
        x_cpu[row, 17] = neg_nan
        x_cpu[row, 42] = float("inf")
        x_cpu[row, 105] = float("-inf")
        x_cpu[row, 200] = -0.0
        x_cpu[row, 201] = 0.0
    vals_m, idx_m = torch.topk(x_cpu.musa(), 16, dim=-1, largest=largest, sorted=True)
    _check_wide_topk_result(x_cpu, vals_m, idx_m, 16, -1, largest, True)

    # All-NaN row must also select valid unique indices without colliding with padding.
    all_nan = torch.full((2, 6000), float("nan"), dtype=torch.float32)
    all_nan[:, ::2] = neg_nan
    vals_n, idx_n = torch.topk(all_nan.musa(), 32, dim=-1, largest=largest, sorted=True)
    _check_wide_topk_result(all_nan, vals_n, idx_n, 32, -1, largest, True)


@testing.test_on_nonzero_card_if_multiple_musa_device(0)
def test_topk_wide_fp32_non_contiguous_and_aliased():
    """Verify unaligned slices, non-contiguous out buffers, and aliased out."""
    torch.manual_seed(55)
    base = torch.randn((8, 8195), dtype=torch.float32)
    x_slice = base[:, 1:]  # width=8194, non-contiguous & unaligned row stride
    vals_m, idx_m = torch.topk(x_slice.musa(), 64, dim=-1, largest=True, sorted=True)
    _check_wide_topk_result(x_slice, vals_m, idx_m, 64, -1, True, True)

    # Non-contiguous out tensors
    x_cpu = torch.randn((8, 8192), dtype=torch.float32)
    vals_buf = torch.empty((8, 128), device="musa", dtype=torch.float32)[:, ::2]
    idx_buf = torch.empty((8, 128), device="musa", dtype=torch.int64)[:, ::2]
    torch.topk(x_cpu.musa(), 64, dim=-1, out=(vals_buf, idx_buf))
    _check_wide_topk_result(x_cpu, vals_buf, idx_buf, 64, -1, True, True)

    # Contiguous aliased out buffer overlapping input storage
    x_musa = x_cpu.musa()
    vals_alias = x_musa.view(-1)[: 8 * 64].view(8, 64)
    idx_out = torch.empty((8, 64), device="musa", dtype=torch.int64)
    torch.topk(x_musa, 64, dim=-1, out=(vals_alias, idx_out))
    _check_wide_topk_result(x_cpu, vals_alias, idx_out, 64, -1, True, True)
