"""Test activation operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import random
from typing import Tuple
import copy
import numpy as np
import torch
import pytest
import torch_musa
from torch_musa import testing

input_datas = [
    {"input": torch.randn(60)},
    {"input": torch.randn(60, 1)},
]
float_dtypes = [torch.float32, torch.float16]
all_dtypes = testing.get_all_support_types()
# bf16 is not supported on arch older than qy2
if testing.get_musa_arch() >= 22:
    float_dtypes.append(torch.bfloat16)
    all_dtypes.append(torch.bfloat16)
    all_dtypes.append(torch.float64)

integer_dtypes = [torch.int8, torch.int16, torch.int32, torch.int64]


for data in testing.get_raw_data():
    input_datas.append({"input": data})

all_basic_funcs = [
    torch.abs,
    torch.sqrt,
    torch.rsqrt,
    torch.tanh,
    torch.tan,
    torch.reciprocal,
    torch.sigmoid,
    torch.exp,
    torch.exp2,
    torch.cos,
    torch.sin,
    torch.log,
    torch.asin,
    torch.acos,
    torch.cosh,
    torch.atan,
    torch.asinh,
    torch.acosh,
    torch.atanh,
    torch.round,
    torch.sgn,
    torch.log1p,
    torch.log10,
    torch.log2,
    torch.floor,
    torch.logical_not,
    torch.sinc,
    torch.sinh,
    torch.trunc,
    torch.ceil,
]

all_inplace_funcs = [
    torch.abs_,
    torch.sqrt_,
    torch.rsqrt_,
    torch.tan_,
    torch.tanh_,
    torch.reciprocal_,
    torch.sigmoid_,
    torch.exp_,
    torch.exp2_,
    torch.cos_,
    torch.sin_,
    torch.log_,
    torch.asin_,
    torch.acos_,
    torch.cosh_,
    torch.atan_,
    torch.asinh_,
    torch.acosh_,
    torch.atanh_,
    torch.round_,
    torch.log10_,
    torch.log1p_,
    torch.floor_,
    torch.sinc_,
    torch.sinh_,
    torch.trunc_,
    torch.ceil_,
]


all_nn_funcs = [
    torch.nn.ReLU(),
    torch.nn.GELU(approximate="none"),
    torch.nn.GELU(approximate="tanh"),
    torch.nn.SiLU(),
    torch.nn.LeakyReLU(),
    torch.nn.Hardswish(),
    torch.nn.Hardsigmoid(),
    torch.nn.Softshrink(),
]

ACT_TEST_TOLERANCE = {
    # abs_diff, rel_diff
    torch.float32: (1e-6, 1e-6),
    torch.float16: (5e-4, 5e-4),
    torch.bfloat16: (2e-2, 5e-3),
}


def function(input_data, dtype, func, train=False):
    if isinstance(input_data["input"], torch.Tensor):
        # NOTE: we should avoid using same input_data between multiple tests
        input_data_new = copy.deepcopy(input_data)
        input_data_new["input"] = input_data_new["input"].to(dtype)
    if "out" in input_data.keys() and isinstance(input_data["out"], torch.Tensor):
        input_data_new["out"] = input_data_new["out"].to(dtype)
    if "min" in input_data.keys() and isinstance(input_data["min"], torch.Tensor):
        input_data_new["min"] = input_data_new["min"].to(dtype)
    if "max" in input_data.keys() and isinstance(input_data["max"], torch.Tensor):
        input_data_new["max"] = input_data_new["max"].to(dtype)
    if func in (torch.reciprocal, torch.reciprocal_):
        input_data_new["input"] = input_data_new["input"] + 2.0

    abs_diff, rel_diff = ACT_TEST_TOLERANCE.get(
        dtype, ACT_TEST_TOLERANCE[torch.float32]
    )
    if dtype == torch.float16 and repr(func) == "Hardswish()":
        abs_diff, rel_diff = (2e-3, 5e-4)
    if dtype == torch.float and repr(func) == "GELU(approximate='none')":
        abs_diff = 5e-6
    if dtype == torch.bfloat16 and func == torch.rsqrt:
        abs_diff, rel_diff = (2e-1, 5e-3)
    comparator = testing.DefaultComparator(abs_diff, rel_diff, equal_nan=True)
    test = testing.OpTest(
        func=func,
        input_args=input_data_new,
        comparators=comparator,
    )

    if dtype == torch.float16:
        test.check_musafp16_vs_musafp32()
        test.check_out_ops(fp16=True)
        test.check_grad_fn(fp16=True)
    else:
        bf16 = dtype == torch.bfloat16
        test.check_result(train=train)
        test.check_out_ops(bf16=bf16)
        test.check_grad_fn(bf16=bf16)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize("func", all_basic_funcs + all_inplace_funcs)
def test_all_basic_funcs(input_data, dtype, func):
    if func in [
        torch.sqrt,
        torch.rsqrt,
        torch.sqrt_,
        torch.rsqrt_,
        torch.log,
        torch.log_,
        torch.log2,
        torch.log2_,
        torch.log10,
        torch.log10_,
        torch.log1p,
        torch.log1p_,
    ]:
        input_data = copy.deepcopy(input_data)
        input_data["input"] = input_data["input"].clone().uniform_(0, 20)
    elif func in [torch.acos, torch.acos_]:
        input_data = copy.deepcopy(input_data)
        input_data["input"] = input_data["input"].clone().uniform_(-1, 1)
    function(input_data, dtype, func)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize("func", all_basic_funcs)
def test_all_basic_funcs_out(input_data, dtype, func):
    if func in [
        torch.sqrt,
        torch.rsqrt,
        torch.sqrt_,
        torch.rsqrt_,
        torch.log,
        torch.log_,
        torch.log2,
        torch.log2_,
        torch.log10,
        torch.log10_,
        torch.log1p,
        torch.log1p_,
    ]:
        input_data = copy.deepcopy(input_data)
        input_data["input"] = input_data["input"].clone().uniform_(0, 20)
    elif func in [torch.acos, torch.acos_]:
        input_data = copy.deepcopy(input_data)
        input_data["input"] = input_data["input"].clone().uniform_(-1, 1)
    out = torch.tensor(np.array([]))
    input_args = {"input": input_data["input"], "out": out}
    function(input_args, dtype, func)
    inplace_input = copy.deepcopy(input_data["input"])
    # Prevent inf caused by input absolute values being too small
    if func == torch.reciprocal:
        inplace_input = inplace_input * 100
    test = testing.InplaceOpChek(
        func_name=func.__name__ + "_",
        self_tensor=inplace_input.to(dtype),
        comparators=[
            testing.DefaultComparator(abs_diff=5e-2, rel_diff=5e-3, equal_nan=True)
        ],
    )
    test.check_address()
    test.check_res(cpu_to_fp32=True)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("func", [torch.log])
def test_log_double(input_data, dtype, func):
    input_data = copy.deepcopy(input_data)
    input_data["input"] = input_data["input"].clone().uniform_(0, 20).to(dtype)
    comparator = testing.DefaultComparator(
        abs_diff=1e-12, rel_diff=1e-12, equal_nan=True
    )
    test = testing.OpTest(
        func=func,
        input_args=input_data,
        comparators=comparator,
    )
    test.check_result()
    test.check_out_ops()
    test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
def test_sqrt_double(input_data):
    input_data = copy.deepcopy(input_data)
    input_data["input"] = input_data["input"].clone().uniform_(0, 20).to(torch.float64)
    test = testing.OpTest(
        func=torch.sqrt,
        input_args=input_data,
        comparators=testing.DefaultComparator(
            abs_diff=1e-12, rel_diff=1e-12, equal_nan=True
        ),
    )
    test.check_result()
    test.check_out_ops()
    test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
# torch.bitwise_not only support integral and Boolean type
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("func", [torch.bitwise_not])
def test_bitwise_not(input_data, dtype, func):
    function(input_data, dtype, func)
    test = testing.InplaceOpChek(
        func_name=func.__name__ + "_", self_tensor=input_data["input"].to(dtype)
    )
    test.check_address()
    test.check_res()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("func", [torch.bitwise_not])
def test_bitwise_not_out(input_data, dtype, func):
    out = torch.tensor(np.array([]))
    input_args = {"input": input_data["input"], "out": out}
    function(input_args, dtype, func)


# =================================== Test torch.neg begin =================================== #
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", all_dtypes)
def test_neg(input_data, dtype):
    function(input_data, dtype, torch.neg)
    test = testing.InplaceOpChek(
        func_name=torch.neg.__name__ + "_", self_tensor=input_data["input"].to(dtype)
    )
    test.check_address()
    test.check_res()


complex_input_data = [
    {
        "input": torch.randn(5, 3, dtype=torch.bfloat16)
        + 1j * torch.randn(5, 3, dtype=torch.bfloat16)
    },
    {
        "input": torch.randn(10, 5, 3, dtype=torch.float32)
        + 1j * torch.randn(10, 5, 3, dtype=torch.float32)
    },
    {
        "input": torch.randn(4096, 2048, dtype=torch.float64)
        + 1j * torch.randn(4096, 2048, dtype=torch.float64)
    },
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas + complex_input_data)
@pytest.mark.parametrize("dtype", all_dtypes)
def test_neg_out(input_data, dtype):
    out = torch.tensor(np.array([]))
    input_args = {"input": input_data["input"], "out": out}
    function(input_args, dtype, torch.neg)


# =================================== Test torch.neg end =================================== #


# ============================ Test torch.nn.Threshold backward begin ========================== #

threshold_values = [round(random.uniform(-10, 10), 3) for i in range(2)]
to_set_values = [round(random.uniform(-10, 10), 3) for i in range(2)]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("threshold", threshold_values)
@pytest.mark.parametrize("value", to_set_values)
@pytest.mark.parametrize("train", [False, True])
def test_threshold_backward_and_forward(input_data, dtype, threshold, value, train):
    func = torch.nn.Threshold(threshold=threshold, value=value)
    if train:
        comparator = testing.DefaultComparator(abs_diff=1e-6, equal_nan=True)
        tensor = input_data["input"]
        if tensor.requires_grad:
            tensor.grad = None  # reset the grad
        else:
            tensor.requires_grad = True
        test = testing.OpTest(
            func=func,
            input_args=input_data,
            comparators=comparator,
        )
        test.check_result(train=True)
        tensor.requires_grad = False
        test = testing.OpTest(
            func=func,
            input_args=input_data,
            comparators=comparator,
        )
        test.check_grad_fn()
    else:
        function(input_data, dtype, func)


# ============================ Test torch.nn.Threshold backward end ============================= #


# =================================== Test nn functions begin =================================== #
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize("func", all_nn_funcs)
def test_nn_funcs(input_data, dtype, func):
    if func == torch.nn.SiLU:
        input_data = copy.deepcopy(input_data)
        input_data["input"] = input_data["input"].clone().uniform_(-1, 1)
    function(input_data, dtype, func)


# =================================== Test nn functions end ================================== #

# =================================== Test torch.pow begin =================================== #
input_datas = [
    {"input": torch.randn(60), "exponent": 1.0},
    {"input": torch.rand(60, 2), "exponent": 2.0},
    {"input": torch.rand(60, 2, 3), "exponent": 3.0},
    {"input": torch.rand(60, 2, 0), "exponent": 3.0},
    {"input": torch.rand(60, 2, 3, 4), "exponent": 4.0},
    {"input": torch.rand(60, 0, 3, 0), "exponent": 4.0},
    {
        "input": torch.rand(60, 2, 3, 4).to(memory_format=torch.channels_last),
        "exponent": 4.0,
    },
    {
        "input": torch.rand(60, 1, 3, 4).to(memory_format=torch.channels_last),
        "exponent": 4.0,
    },
    {
        "input": torch.rand(60, 1, 0, 4).to(memory_format=torch.channels_last),
        "exponent": 4.0,
    },
    {
        "input": torch.rand(3, 2, 1, 1).to(memory_format=torch.channels_last),
        "exponent": 4.0,
    },
    {"input": torch.arange(0, 24 * 5).reshape(1, 2, 3, 4, -1), "exponent": 2.0},
    {"input": torch.arange(0, 24 * 5).reshape(1, 2, 3, 4, 5, -1), "exponent": 1.0},
    {
        "input": torch.linspace(-10, 10, 24 * 5 * 6).reshape(1, 2, 3, 4, 5, 6, -1),
        "exponent": 2.0,  # avoid over/under flow when testing low precision
    },
    {
        "input": torch.linspace(-100, 100, 24 * 5 * 6 * 4).reshape(
            1, 2, 3, 4, 5, 6, 2, 2
        ),
        "exponent": 2.0,
    },
    {
        "input": torch.rand(4, 6, 0, 4, 1),
        "exponent": 4.0,
    },
    {
        "input": torch.rand(4, 6, 0, 4).to(memory_format=torch.channels_last),
        "exponent": 4.0,
    },
    {
        "input": torch.rand(4, 6, 0, 4).to(memory_format=torch.channels_last),
        "exponent": 0.0,
    },
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", float_dtypes)
def test_pow(input_data, dtype):
    function(input_data, dtype, torch.pow)
    test = testing.InplaceOpChek(
        func_name=torch.pow.__name__ + "_",
        self_tensor=input_data["input"].to(dtype),
        input_args={"exponent": input_data["exponent"]},
        comparators=[
            testing.DefaultComparator(abs_diff=5e-2, rel_diff=5e-3, equal_nan=True)
        ],
    )
    test.check_address()
    test.check_res()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_pow_out(input_data, dtype):
    out = torch.tensor(np.array([]))
    input_args = {"out": out}
    input_args.update(input_data)
    function(input_args, dtype, torch.pow)


# =================================== Test torch.pow end =================================== #


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "input_data",
    [
        torch.randn(2, requires_grad=True),
        torch.randn(2, 0, 16, 0, requires_grad=True),
        torch.randn(2, 3, 16, 16, requires_grad=True),
        torch.randn(2, 3, 0, 16, requires_grad=True),
        torch.randn(2, 3, 16, 16, requires_grad=True).to(
            memory_format=torch.channels_last
        ),
        torch.randn(2, 3, 1, 1, requires_grad=True).to(
            memory_format=torch.channels_last
        ),
        torch.randn(4, 1, 3, 2, requires_grad=True).to(
            memory_format=torch.channels_last
        ),
        torch.randn(4, 1, 1, 1, requires_grad=True).to(
            memory_format=torch.channels_last
        ),
        torch.randn(4, 1, 0, 1, requires_grad=True).to(
            memory_format=torch.channels_last
        ),
        torch.randn(0, 0, 1, 1, requires_grad=True).to(
            memory_format=torch.channels_last
        ),
        torch.randn(2, 3, 4, 5, 6, requires_grad=True),
        torch.randn(2, 3, 16, 16, 1, 2, requires_grad=True),
        torch.randn(2, 3, 16, 16, 1, 2, 3, requires_grad=True),
        torch.randn(2, 3, 16, 16, 1, 2, 3, 4, requires_grad=True),
    ],
)
@pytest.mark.parametrize("bounds", [[-1.0, 1.0], [-0.5, 0.5], [-0.99, 0.89]])
def test_hardtanh(input_data, bounds):
    params = {"min_val": bounds[0], "max_val": bounds[1]}
    test = testing.OpTest(func=torch.nn.Hardtanh, input_args=params)
    test.check_result({"input": input_data}, train=True)
    test.check_grad_fn()


def generate_inf_nan_tensor(shape, mode):
    assert mode in ["nan", "inf"]
    assert isinstance(shape, (list, tuple))
    value = float("nan") if mode == "nan" else float("inf")
    t = torch.normal(5, 2, shape)
    if t.dim() == 4 and random.random() < 0.5:
        t = t.to(memory_format=torch.channels_last)
    mask = torch.rand(shape) < 0.5
    t[mask] = value

    return t


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "input_data",
    [
        generate_inf_nan_tensor((10,), "nan"),
        generate_inf_nan_tensor((10, 2), "nan"),
        generate_inf_nan_tensor((10, 2, 2), "nan"),
        generate_inf_nan_tensor((10, 2, 3), "nan"),
        generate_inf_nan_tensor((10, 9, 8, 1), "nan"),
        generate_inf_nan_tensor((10, 9, 8, 7, 2), "nan"),
        generate_inf_nan_tensor((10, 9, 2, 2, 1, 4), "nan"),
        generate_inf_nan_tensor((10, 0, 2, 0, 1, 4), "nan"),
        generate_inf_nan_tensor((10, 9, 2, 2, 1, 4, 2), "nan"),
        generate_inf_nan_tensor((10, 9, 2, 2, 1, 4, 2, 1), "nan"),
    ],
)
@pytest.mark.parametrize("dtype", float_dtypes + integer_dtypes)
def test_isnan(input_data, dtype):
    test = testing.OpTest(func=torch.isnan, input_args={"input": input_data.to(dtype)})
    test.check_result()
    test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "input_data",
    [
        generate_inf_nan_tensor((10,), "inf"),
        generate_inf_nan_tensor((10, 2), "inf"),
        generate_inf_nan_tensor((10, 2, 2), "inf"),
        generate_inf_nan_tensor((10, 2, 3), "inf"),
        generate_inf_nan_tensor((10, 9, 8, 1), "inf"),
        generate_inf_nan_tensor((10, 9, 8, 7, 2), "inf"),
        generate_inf_nan_tensor((10, 9, 2, 2, 1, 4), "inf"),
        generate_inf_nan_tensor((10, 0, 2, 0, 1, 4), "inf"),
        generate_inf_nan_tensor((10, 9, 2, 2, 1, 4, 2), "inf"),
        generate_inf_nan_tensor((10, 9, 2, 2, 1, 4, 2, 1), "inf"),
    ],
)
@pytest.mark.parametrize("dtype", float_dtypes + integer_dtypes)
def test_isinf(input_data, dtype):
    test = testing.OpTest(func=torch.isinf, input_args={"input": input_data.to(dtype)})
    test.check_result()
    test.check_grad_fn()


# test SoftPlus
def gen_softplus_case(
    shape: Tuple[int],
    beta: int = 1,
    threshold: int = 20,
    dtype: torch.dtype = torch.float32,
):
    """
    Generate cases for softplus tests.
    """
    scale = threshold * beta
    return torch.randn(size=shape, dtype=dtype) * 2 * scale


@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize("beta", [1, 2, 3, 4])
@pytest.mark.parametrize("threshold", [10, 20, 30])
@pytest.mark.parametrize("test_out", [True, False])
@pytest.mark.parametrize("shape", [s.shape for s in testing.get_raw_data()])
def test_softplus(shape, dtype, beta, threshold, test_out):
    """
    SoftPlus tests.
    """
    input_args = {
        "input": gen_softplus_case(shape, beta, threshold, dtype),
        "beta": beta,
        "threshold": threshold,
    }
    if test_out:
        out = torch.tensor(np.array([]), dtype=dtype)
        input_args["out"] = out
    abs_diff, rel_diff = ACT_TEST_TOLERANCE[dtype]
    comparator = testing.DefaultComparator(abs_diff, rel_diff)
    test = testing.OpTest(
        func=torch.nn.functional.softplus, input_args=input_args, comparators=comparator
    )
    if dtype == torch.float16:
        test.check_musafp16_vs_musafp32()
    elif dtype == torch.bfloat16:
        test.check_musabf16_vs_musafp16()
    else:
        test.check_result()


# test softplus end


@pytest.mark.parametrize("value", testing.get_raw_data())
def test_softplus_backward(value):
    """
    SoftPlus_backward tests.
    """
    cpu_input = value
    m_input = cpu_input.clone().detach().to("musa")
    cpu_input.requires_grad = True
    m_input.requires_grad = True
    func = torch.nn.Softplus()
    func(cpu_input).sum().backward()
    func(m_input).sum().backward()
    testing.DefaultComparator()(cpu_input.grad, m_input.grad)


# test SoftPlus_backward end


@pytest.mark.parametrize("value", testing.get_raw_data())
def test_leaky_relu_backward(value):
    """
    LeakyReLu_backward tests.
    """
    cpu_input = value
    m_input = cpu_input.clone().detach().to("musa")
    cpu_input.requires_grad = True
    m_input.requires_grad = True
    func = torch.nn.LeakyReLU(0.1)
    func(cpu_input).sum().backward()
    func(m_input).sum().backward()
    testing.DefaultComparator()(cpu_input.grad, m_input.grad)


# test test_leaky_relu_backward end


@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize(
    "alpha,scale,input_scale",
    [(2.0, 1.0, 1.0), (2.0, 3.0, 1.0), (2.0, 1.0, 4.0), (2.0, -3.0, 1.0)],
    ids=["default_scales", "scale", "input_scale", "negative_scale"],
)
@pytest.mark.parametrize("variant", ["functional", "inplace", "out"])
def test_elu_scales(dtype, alpha, scale, input_scale, variant):
    cpu_input = torch.tensor([[-2.0, -1.0, -0.125], [0.0, 2.0, 8.72]], dtype=dtype).t()
    musa_input = cpu_input.to("musa")
    params = (alpha, scale, input_scale)
    expected = torch.ops.aten.elu(cpu_input, *params)

    if variant == "inplace":
        actual = torch.ops.aten.elu_(musa_input, *params)
        assert actual is musa_input
    elif variant == "out":
        out = torch.empty_like(musa_input)
        actual = torch.ops.aten.elu.out(musa_input, *params, out=out)
        assert actual is out
    else:
        actual = torch.ops.aten.elu(musa_input, *params)

    atol, rtol = ACT_TEST_TOLERANCE[dtype]
    torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_elu_out_strided(scale):
    cpu_input = torch.tensor([[-2.0, 0.0], [2.0, 8.72]])
    musa_input = cpu_input.to("musa")
    backing = torch.full((2, 4), -99.0, device="musa")
    out = backing[:, ::2]

    actual = torch.ops.aten.elu.out(musa_input, 2.0, scale, out=out)

    assert actual is out
    assert out.stride() == (4, 2)
    torch.testing.assert_close(out.cpu(), torch.ops.aten.elu(cpu_input, 2.0, scale))
    torch.testing.assert_close(backing[:, 1::2].cpu(), torch.full((2, 2), -99.0))


@pytest.mark.parametrize("height,width", [(1, 1), (4, 5)])
def test_elu_out_mixed_memory_formats(height, width):
    shape = (2, 3, height, width)
    cpu_input = torch.linspace(-2.0, 2.0, 6 * height * width).reshape(shape)
    musa_input = torch.empty(shape, device="musa", memory_format=torch.channels_last)
    musa_input.copy_(cpu_input)
    out = torch.empty_like(musa_input, memory_format=torch.contiguous_format)
    out_stride = out.stride()
    assert musa_input.stride() != out_stride

    actual = torch.ops.aten.elu.out(musa_input, 2.0, out=out)

    assert actual is out and out.stride() == out_stride
    torch.testing.assert_close(out.cpu(), torch.ops.aten.elu(cpu_input, 2.0))


@pytest.mark.parametrize("rank", [10, 11])
def test_elu_high_rank(rank):
    cpu_input = torch.tensor([-2.0, 0.0, 2.0]).reshape((1,) * (rank - 1) + (3,))
    expected = torch.ops.aten.elu(cpu_input, 2.0)
    actual = torch.ops.aten.elu(cpu_input.to("musa"), 2.0)

    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize("inplace", [False, True])
def test_selu_matches_cpu(inplace):
    cpu_input = torch.tensor([-1.0, 0.0, 2.0, 8.72], dtype=torch.float32)
    musa_input = cpu_input.to("musa")
    expected = torch.nn.functional.selu(cpu_input, inplace=inplace)
    actual = torch.nn.functional.selu(musa_input, inplace=inplace)
    torch.testing.assert_close(actual.cpu(), expected)


def test_elu_inplace_backward_with_input_scale():
    cpu_input = torch.tensor([-1.0, -0.125, 0.0, 2.0], requires_grad=True)
    musa_input = cpu_input.detach().to("musa").requires_grad_()
    params = (2.0, 3.0, 4.0)

    torch.ops.aten.elu_(cpu_input.clone(), *params).sum().backward()
    torch.ops.aten.elu_(musa_input.clone(), *params).sum().backward()
    torch.testing.assert_close(musa_input.grad.cpu(), cpu_input.grad)


# ============================== Test complex abs kernel func begin ============================== #


input_complex_datas = []
for data in testing.get_raw_data():
    if len(data.size()) < 8:
        cpu_complex = torch.randn_like(data, dtype=torch.complex64)
        input_complex_datas.append({"input": cpu_complex})


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_complex_datas)
def test_complex_abs_kernel_func(input_data):
    test = testing.OpTest(func=torch.abs, input_args=input_data)
    test.check_result()


# ============================== Test complex abs kernel func end ============================== #


unary_compare_datas = [
    # uint @ int
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.uint8),
        "other": 1,
    },
    # int @ int
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int8),
        "other": 0,
    },
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int16),
        "other": 0,
    },
    # int @ float
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int8),
        "other": 1.1,
    },
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int16),
        "other": 1.1,
    },
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int16),
        "other": 1.0,
    },
    # uint @ float
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.uint8),
        "other": 1.1,
    },
    # float @ int
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float16),
        "other": -1,
    },
    # float @ float
    {
        "input": torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float16),
        "other": -0.9,
    },
]
unary_compare_ops = [
    torch.eq,
    torch.ne,
    torch.gt,
    torch.ge,
    torch.lt,
    torch.le,
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", unary_compare_datas)
@pytest.mark.parametrize("func", unary_compare_ops)
def test_unary_compare_mixed_dtypes_ops(input_data, func):
    comparator = testing.BooleanComparator()
    test = testing.OpTest(
        func=func,
        input_args=input_data,
        comparators=comparator,
    )
    test.check_result()
    test.check_out_ops()
    test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", unary_compare_datas)
@pytest.mark.parametrize("func", unary_compare_ops)
def test_unary_compare_no_bool_output_ops(input_data, func):
    lhs_cpu, rhs_cpu = input_data["input"], input_data["other"]
    out_cpu = torch.empty_like(lhs_cpu)
    lhs_musa, out_musa = lhs_cpu.musa(), out_cpu.musa()

    func(lhs_cpu, rhs_cpu, out=out_cpu)
    func(lhs_musa, rhs_cpu, out=out_musa)
    assert torch.allclose(out_cpu, out_musa.cpu())


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("func", unary_compare_ops)
@pytest.mark.parametrize(
    "dtype, values, scalar",
    [(dtype, [3.14, 1.0, 3.140625, 0.0], 3.14) for dtype in float_dtypes]
    + [
        (torch.int8, [-1, 0, 1], 255),
        (torch.int32, [1, 2], 1.5),
        (torch.float32, [2**63, 0], 2**63 - 1),
    ],
)
def test_scalar_comparison_common_dtype(func, dtype, values, scalar):
    cpu = torch.tensor(values, dtype=dtype)
    print("cpu tensor: ", cpu)
    musa = cpu.musa()
    expected = func(cpu, scalar)
    print("expected tensor: ", expected)
    result = func(musa, scalar).cpu()
    print("result: ", result)
    assert torch.equal(func(musa, scalar).cpu(), expected)

    out = torch.empty_like(musa, dtype=torch.bool)
    assert func(musa, scalar, out=out) is out
    assert torch.equal(out.cpu(), expected)

    inplace = getattr(musa, func.__name__ + "_")
    assert inplace(scalar) is musa
    assert torch.equal(musa.cpu(), expected.to(dtype))


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "shape",
    [
        {
            "shape": [128, 128],
            "uncontig_func": lambda t: t[:64, 64:],
        },
        {
            "shape": [128, 0],
            "uncontig_func": lambda t: t[:64, :],
        },
    ],
)
@pytest.mark.parametrize(
    "io_types",
    [
        [[torch.uint8, torch.int8], [torch.float16, torch.int32, torch.float]],
        [[torch.int16], [torch.int32, torch.float]],
        [[torch.int32], [torch.int64]],
        [[torch.int64], []],
    ],
)
@pytest.mark.parametrize("alpha", [2, 2.0, -2.0, -2])
def test_unary_fmod_int(shape, io_types, alpha):
    i_raw = torch.randint(-100, 100, shape["shape"])
    i_ts, o_ts = io_types
    u_f = shape["uncontig_func"]

    def do_assert(golden, result):
        assert golden.dtype == result.dtype
        assert golden.shape == result.shape
        assert torch.allclose(golden, result.cpu())

    for i_t in i_ts:
        cpu_i = i_raw.to(i_t)
        musa_i = cpu_i.musa()

        cpu_o = cpu_i.fmod(alpha)
        musa_o = musa_i.fmod(alpha)
        do_assert(cpu_o, musa_o)

        uncontig_cpu_o = u_f(cpu_i).fmod(alpha)
        uncontig_musa_o = u_f(musa_i).fmod(alpha)
        do_assert(uncontig_cpu_o, uncontig_musa_o)

        cpu_o.copy_(cpu_i)
        cpu_o.fmod_(alpha)
        musa_o.copy_(musa_i)
        musa_o.fmod_(alpha)
        do_assert(cpu_o, musa_o)

        for o_t in o_ts:
            can_run = False
            try:
                cpu_o.zero_()
                cpu_o = cpu_o.to(o_t)
                torch.fmod(cpu_i, alpha, out=cpu_o)
                can_run = True
            except RuntimeError:
                pass
            finally:
                if can_run:
                    musa_o.zero_()
                    musa_o = musa_o.to(o_t)
                    torch.fmod(musa_i, alpha, out=musa_o)
                    do_assert(cpu_o, musa_o)


dtypes = [
    [[torch.float16], [torch.float]],
    [[torch.float], []],
]
if testing.get_musa_arch() >= 22:
    dtypes.append([[torch.bfloat16], [torch.float]])


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("shape", [[128, 128]])
@pytest.mark.parametrize("io_types", dtypes)
@pytest.mark.parametrize("alpha", [2, 2.0, -2.0, -2, 0])
def test_unary_fmod_float(shape, io_types, alpha):
    i_raw = torch.empty(shape)
    i_raw.uniform_(-9.0, 9.0)
    i_ts, o_ts = io_types

    def do_assert(golden, result):
        if result.dtype == torch.bfloat16:
            assert golden.dtype == result.dtype
        assert golden.shape == result.shape
        atol = 2e-5
        if result.dtype == torch.float16:
            atol = 2e-3
        elif result.dtype == torch.bfloat16:
            atol = 2e-2
        assert torch.allclose(
            golden.float(), result.cpu().float(), atol=atol, equal_nan=True
        )

    for i_t in i_ts:
        cpu_i = i_raw.to(i_t)
        musa_i = cpu_i.musa()
        if i_t != torch.bfloat16:
            cpu_i = cpu_i.float()

        cpu_o = cpu_i.fmod(alpha)
        musa_o = musa_i.fmod(alpha)
        do_assert(cpu_o, musa_o)

        musa_o.copy_(musa_i)
        musa_o.fmod_(alpha)
        do_assert(cpu_o, musa_o)

        for o_t in o_ts:
            musa_o.zero_()
            musa_o = musa_o.to(o_t)
            torch.fmod(musa_i, alpha, out=musa_o)
            do_assert(cpu_o, musa_o)


# ============================== Test round.decimals begin ============================== #


@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("decimals", [0, 1, 2, -1])
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
def test_round_with_decimals(input_data, dtype, decimals):
    tensor = input_data["input"].to(dtype)
    out_cpu = torch.round(tensor, decimals=decimals)
    out_musa = torch.round(tensor.musa(), decimals=decimals).cpu()
    abs_diff, rel_diff = ACT_TEST_TOLERANCE[dtype]
    comparator = testing.DefaultComparator(abs_diff, rel_diff, equal_nan=True)
    assert comparator(
        out_cpu, out_musa
    ), f"round(decimals={decimals}) mismatch on dtype={dtype}"


# ============================== Test round.decimals end ============================== #

# ============================== Test hardshrink begin ============================== #


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_datas)
@pytest.mark.parametrize("dtype", float_dtypes)
@pytest.mark.parametrize("lambd", [0.0, 0.5, 1.5])
def test_hardshrink_forward_backward(input_data, dtype, lambd):
    func = torch.nn.Hardshrink(lambd=lambd)

    inp = copy.deepcopy(input_data["input"]).to(dtype).requires_grad_(True)

    out_cpu = func(inp.cpu())

    inp_m = inp.clone().detach().to("musa").requires_grad_(True)
    out_musa = func(inp_m).cpu()

    abs_diff, rel_diff = ACT_TEST_TOLERANCE[dtype]
    comparator = testing.DefaultComparator(abs_diff, rel_diff, equal_nan=True)
    assert comparator(
        out_cpu, out_musa
    ), f"Hardshrink forward mismatch (λ={lambd}) on dtype={dtype}"

    out_cpu.sum().backward()
    out_musa.sum().backward()

    grad_cpu = inp.grad
    grad_musa = inp_m.grad.cpu()
    assert comparator(
        grad_cpu, grad_musa
    ), f"Hardshrink backward mismatch (λ={lambd}) on dtype={dtype}"


# ============================== Test hardshrink begin ============================== #


def test_neg_uint8_wraparound():
    values = torch.tensor([0, 1, 127, 128, 255], dtype=torch.uint8)
    torch.testing.assert_close((-values.musa()).cpu(), -values)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_complex_isnan(dtype):
    nan = float("nan")
    values = torch.tensor([complex(nan, 0), complex(1, nan), 2j], dtype=dtype)
    torch.testing.assert_close(values.musa().isnan().cpu(), values.isnan())


@pytest.mark.parametrize(
    "dtype", (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
)
def test_integer_relu_and_round(dtype):
    values = torch.tensor(
        [0, 1, 127, 255] if dtype == torch.uint8 else [-3, 0, 1, 2], dtype=dtype
    )
    torch.testing.assert_close(torch.relu(values.musa()).cpu(), torch.relu(values))
    torch.testing.assert_close(values.musa().relu_().cpu(), torch.relu(values))
    torch.testing.assert_close(values.musa().round_().cpu(), values)


def test_double_round():
    values = torch.tensor([0.5, 1.5, 2.5, -1.5, 1000000.25], dtype=torch.float64)
    out = torch.empty(0, dtype=values.dtype, device="musa")
    torch.round(values.musa(), out=out)
    torch.testing.assert_close(out.cpu(), values.round())


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_round_halfway_values(dtype):
    values = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=dtype)
    torch.testing.assert_close(values.musa().round().cpu(), values.round())


@pytest.mark.skipif(torch.musa.device_count() < 2, reason="requires two MUSA devices")
@pytest.mark.parametrize("op", (torch.round, torch.neg))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_unary_device_guard(op, dtype):
    values = torch.tensor([-2.5, 0.0, 1.5], dtype=dtype)
    with torch.musa.device(0):
        source = values.to("musa:1")
        out = torch.empty_like(source)
        result = op(source, out=out)
        assert torch.musa.current_device() == 0
        assert result.device == source.device
        torch.testing.assert_close(result.cpu(), op(values))
