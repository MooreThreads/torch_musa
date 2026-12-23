"""Test addmm operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import copy
import torch
import pytest
import torch_musa
from torch_musa.testing import get_musa_arch
from torch_musa import testing

input_data = [
    {
        "input": torch.randn(4, 2),
        "mat1": torch.randn(4, 0),
        "mat2": torch.randn(0, 2),
        "beta": 1,
        "alpha": 1.2,
    },
    {
        "input": torch.randn(0, 2),
        "mat1": torch.randn(0, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(2, 2),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1,
        "alpha": 1,
    },
    {
        "input": torch.randn(2),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1,
        "alpha": 1,
    },
    {
        "input": torch.randn(2, 2),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1.7,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(2, 2),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.tensor(112.5),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(5, 1),
        "mat1": torch.randn(30, 5).t(),
        "mat2": torch.randn(30, 5),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(1, 5),
        "mat1": torch.randn(5, 30),
        "mat2": torch.randn(30, 5),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(1, 5),
        "mat1": torch.randn(30, 5).t(),
        "mat2": torch.randn(5, 30).t(),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(1, 5),
        "mat1": torch.randn(5, 30),
        "mat2": torch.randn(5, 30).t(),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(128, 128),
        "mat1": torch.randn(128, 128),
        "mat2": torch.randn(128, 128),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.tensor(2.1),
        "mat1": torch.randn(128, 256),
        "mat2": torch.randn(256, 64),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        # input is broadcasted
        "input": torch.as_strided(torch.randn(1, 256), (1, 256), (0, 1), 0),
        # mat1 is broadcasted
        "mat1": torch.as_strided(torch.randn(1, 256), (1, 256), (0, 1), 0),
        "mat2": torch.randn(256, 256),
        "beta": 1,
        "alpha": 1,
    },
    {
        # input is broadcasted, m != 1
        "input": torch.as_strided(torch.randn(1, 256), (4, 256), (0, 1), 0),
        # mat1 is broadcasted, m != 1
        "mat1": torch.as_strided(torch.randn(1, 256), (4, 256), (0, 1), 0),
        "mat2": torch.randn(256, 256),
        "beta": 1,
        "alpha": 1,
    },
    {
        "input": torch.randn(1, 1),
        # mat1 is broadcasted
        "mat1": torch.as_strided(torch.randn(1, 256), (1, 256), (0, 1), 0),
        # mat2 is implicitly transposed
        "mat2": torch.as_strided(torch.randn(256, 1), (256, 1), (1, 256), 0),
        "beta": 1,
        "alpha": 1,
    },
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
def test_addmm(input_data):
    test = testing.OpTest(
        func=torch.addmm,
        input_args=input_data,
        comparators=testing.DefaultComparator(abs_diff=1e-3),
    )
    test.check_result()
    test.check_out_ops()
    test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
def test_addmm_fp16(input_data):
    test = testing.OpTest(
        func=torch.addmm,
        input_args=input_data,
        comparators=testing.DefaultComparator(abs_diff=5e-2, rel_diff=5e-3),
    )
    test.check_musafp16_vs_musafp32()
    test.check_out_ops(fp16=True)
    test.check_grad_fn(fp16=True)


@pytest.mark.skipif(get_musa_arch() <= 21, reason="Only support arch greater equal 21")
@pytest.mark.parametrize("input_data", input_data)
def test_addmm_bf16(input_data):
    test = testing.OpTest(
        func=torch.addmm,
        input_args=input_data,
        comparators=testing.DefaultComparator(abs_diff=1, rel_diff=2e-2),
    )
    test.check_musabf16_vs_musafp16()
    test.check_out_ops(bf16=True)
    test.check_grad_fn(bf16=True)


inplace_input_data = [
    {
        "input": torch.randn(4, 2),
        "mat1": torch.randn(4, 0),
        "mat2": torch.randn(0, 2),
        "beta": 1,
        "alpha": 1.2,
    },
    {
        "input": torch.randn(0, 2),
        "mat1": torch.randn(0, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(2, 2),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1,
        "alpha": 1,
    },
    {
        "input": torch.randn(2, 2),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1.7,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(2, 2),
        "mat1": torch.randn(2, 30),
        "mat2": torch.randn(30, 2),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(128, 128),
        "mat1": torch.randn(128, 128),
        "mat2": torch.randn(128, 128),
        "beta": 1.2,
        "alpha": 1.7,
    },
    {
        "input": torch.randn(128, 64),
        "mat1": torch.randn(128, 256),
        "mat2": torch.randn(256, 64),
        "beta": 1.2,
        "alpha": 1.7,
    },
]

inplace_data_type = [torch.float32, torch.float16]
if testing.get_musa_arch() >= 22:
    inplace_data_type.append(torch.bfloat16)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", inplace_input_data)
@pytest.mark.parametrize("dtype", inplace_data_type)
def test_addmm_inplace(input_data, dtype):
    input_data_tmp = copy.deepcopy(input_data)
    self_ = input_data_tmp["input"].to(dtype)
    input_data_tmp["mat1"] = input_data_tmp["mat1"].to(dtype)
    input_data_tmp["mat2"] = input_data_tmp["mat2"].to(dtype)

    input_data_tmp.pop("input")
    if dtype == torch.bfloat16:
        comparator = testing.DefaultComparator(
            abs_diff=1, rel_diff=2e-2, equal_nan=True
        )
    else:
        comparator = testing.DefaultComparator(
            abs_diff=5e-2, rel_diff=5e-3, equal_nan=True
        )
    test = testing.InplaceOpChek(
        func_name=torch.addmm.__name__ + "_",
        self_tensor=self_,
        input_args=input_data_tmp,
        comparators=[comparator],
    )
    test.check_address()
    test.check_res(cpu_to_fp32=True)


out_input_data = [
    {
        "input": torch.randn(128, 64),
        "mat1": torch.randn(128, 256),
        "mat2": torch.randn(256, 64),
        "beta": 1.2,
        "alpha": 1.7,
    }
]
out_data_type = [torch.float32]
if testing.get_musa_arch() >= 22:
    out_data_type.append(torch.bfloat16)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("out_input_data", out_input_data)
@pytest.mark.parametrize("dtype", out_data_type)
def test_addmm_out(out_input_data, dtype):
    # get musa res
    musa_input_data = {}
    for key in out_input_data:
        if isinstance(out_input_data[key], torch.Tensor):
            musa_input_data[key] = out_input_data[key].clone().to("musa")
        else:
            musa_input_data[key] = out_input_data[key]
    musa_input_data["out"] = musa_input_data["input"].clone()
    musa_res = torch.addmm(**musa_input_data)
    # get musa res
    out_input_data["out"] = out_input_data["input"]
    cpu_res = torch.addmm(**out_input_data)

    if dtype == torch.bfloat16:
        comparator = testing.DefaultComparator(
            abs_diff=1, rel_diff=2e-2, equal_nan=True
        )
    else:
        comparator = testing.DefaultComparator(
            abs_diff=5e-2, rel_diff=5e-3, equal_nan=True
        )
    assert comparator(cpu_res, musa_res)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "config",
    [
        # input_shape, mat1_shape, mat2_shape, beta, alpha, trans_l, trans_r
        [(128, 64), (128, 256), (256, 64), 1.2, 1.7, False, False],
        [(128, 64), (256, 128), (256, 64), 1.2, 1.7, True, False],
        [(64,), (128, 256), (64, 256), 1.6, 2.0, False, True],
        [(64,), (128, 256), (256, 64), 1.6, 2.0, False, False],
    ],
)
@pytest.mark.parametrize("dtype", out_data_type)
@pytest.mark.parametrize("use_gelu", [True, False])
@pytest.mark.parametrize("test_out", [True, False])
def test_addmm_activation(config, dtype, use_gelu, test_out):
    input_ = torch.randn(config[0], dtype=dtype)
    mat1 = torch.randn(config[1], dtype=dtype)
    mat2 = torch.randn(config[2], dtype=dtype)
    beta, alpha = config[3], config[4]
    trans_l, trans_r = config[-2:]

    if trans_l:
        mat1 = mat1.transpose(-2, -1)
    if trans_r:
        mat2 = mat2.transpose(-2, -1)

    input_data = {
        "input": input_,
        "mat1": mat1,
        "mat2": mat2,
        "beta": beta,
        "alpha": alpha,
        "use_gelu": use_gelu,
    }

    if test_out:
        out = torch.empty(mat1.shape[0], mat2.shape[1], dtype=dtype)
        input_data["out"] = out

    if dtype == torch.bfloat16:
        comparator = testing.DefaultComparator(abs_diff=2e-2, rel_diff=2e-2)
    else:
        comparator = testing.DefaultComparator(abs_diff=5e-3, rel_diff=5e-3)
    test = testing.OpTest(
        func=torch._addmm_activation, input_args=input_data, comparators=comparator
    )
    test.check_result(test_out=test_out)


sspaddmm_input_data = [
    {
        "input": torch.randn(64, 64),
        "mat1": torch.randn(64, 32),
        "mat2": torch.randn(32, 64),
        "beta": 0.8,
        "alpha": 1.2,
    }
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", sspaddmm_input_data)
def test_sspaddmm(input_data):
    input_data_tmp = copy.deepcopy(input_data)

    def dense_to_sparse(tensor, sparsity=0.7):
        mask = torch.rand_like(tensor) > sparsity
        return (tensor * mask).to_sparse()

    input_data_tmp["input"] = dense_to_sparse(input_data_tmp["input"])
    input_data_tmp["mat1"] = dense_to_sparse(input_data_tmp["mat1"])

    musa_input_data = {}
    for key in input_data_tmp:
        if isinstance(input_data_tmp[key], torch.Tensor):
            musa_input_data[key] = input_data_tmp[key].clone().to("musa")
        else:
            musa_input_data[key] = input_data_tmp[key]

    # CPU path should run successfully
    _ = torch.sspaddmm(**input_data_tmp).to_dense()

    # Current backend行为：调用 MUSA 版本会抛 NYI 错误
    with pytest.raises(RuntimeError, match="NYI: CUDA sspaddmm is not implemented"):
        torch.sspaddmm(**musa_input_data).to_dense()


@pytest.mark.parametrize("beta", (0, 2))
def test_double_addmm_out(beta):
    bias = torch.full((5,), float("nan") if beta == 0 else 2.0, dtype=torch.float64)
    left = torch.randn(3, 4, dtype=bias.dtype)
    right = torch.randn(5, 4, dtype=bias.dtype).t()
    out = torch.empty(0, device="musa", dtype=bias.dtype)
    torch.addmm(bias.musa(), left.musa(), right.musa(), beta=beta, alpha=3, out=out)
    torch.testing.assert_close(
        out.cpu(), torch.addmm(bias, left, right, beta=beta, alpha=3)
    )
