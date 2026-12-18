"""Test index_add operator."""

import torch
import pytest
from torch_musa import testing

# fmt: off
index_add_coverage_test_config = [
    # self_shape, source_shape, dim, alpha, permute
    # case 0
    [(4, 1024 * 128), (0, 1024 * 128), 0, 2.0],
    [(4, 1024 * 128), (4, 1024 * 128), 0, 2.0],
    [(4, 1024, 127), (4, 1024, 127), 0, 2.0],
    [(1024, 4, 129), (1024, 4, 129), 1, 2.0],
    [(2, 4, 16, 7, 1024), (2, 4, 16, 7, 1024), 3, 2.0, ((1, 0, 2, 3, 4), (1, 0, 2, 3, 4))],
    [(1024, 64, 2, 2), (1024, 64, 2, 3), 3, 2.0, ((1, 0, 2, 3), (1, 0, 2, 3))],
    [(1024, 32, 2, 2, 4), (1024, 32, 2, 2, 4), 4, 2.0, ((3, 2, 1, 0, 4), (3, 2, 1, 0, 4))],
    [(1024, 32, 2, 2, 2), (32, 1024, 2, 2, 2), 4, 2.0, ((0, 1, 2, 3, 4), (1, 0, 2, 3, 4))],
    # case 1
    [(128, 17), (128, 17), 0, 2.0],
    [(128, 2, 22), (128, 4, 22), 1, 2.0],
    [(2, 3, 4, 5), (2, 3, 4, 5), 2, 1.0, ((1, 0, 2, 3), (1, 0, 2, 3))],
    [[1024,], [1024,], 0, 2.0],
    [(3, 8, 1024), (3, 8, 128), 2, 2.0, ((1, 0, 2), (1, 0, 2))],
    [(3, 8, 9, 2), (3, 8, 9, 4), 3, 2.0, ((1, 0, 2, 3), (1, 0, 2, 3))],
    [(4, 4, 9, 2, 14), (4, 4, 9, 2, 15), 4, 2.0, ((0, 1, 2, 3, 4), (1, 0, 2, 3, 4))],
    # case 2
    [(8193, 128), (8193, 128), 0, 1.0],
    [(4, 8193, 9), (4, 8193, 9), 1, 2.0],
    [[8193,], [8193,], 0, 2.0],
    [(2, 2, 2, 16), (2, 2, 2, 8193), 3, 2.0, ((1, 0, 2, 3), (1, 0, 2, 3))],
    [(2, 3, 4, 2, 8193), (3, 2, 4, 2, 8193), 4, 2.0, ((0, 1, 2, 3, 4), (1, 0, 2, 3, 4))],
    [(2, 3, 4, 2, 8193), (3, 2, 4, 2, 8193), 3, 2.0, ((0, 1, 2, 3, 4), (1, 0, 2, 3, 4))],
]

@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", index_add_coverage_test_config)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_index_add_coverage(config, dtype):
    """logic coverage test index_add, fp32 is enough"""
    add_dim = config[2]

    _input = torch.ones(config[0]).to(dtype)
    _source = torch.randint(0, 4, config[1]).to(dtype)
    if len(config) > 4:
        _input = _input.permute(config[4][0])
        _source = _source.permute(config[4][1])
    input_data = {
        "input": _input,
        "dim": add_dim,
        "index": torch.ones((config[1][add_dim],)).to(torch.int32),
        "source": _source,
        "alpha": config[3],
    }
    # pylint: disable=redefined-builtin
    def func(input, dim, index, source, alpha):
        input.index_add_(dim, index, source, alpha=alpha)
        return input
    test = testing.OpTest(func=func, input_args=input_data)
    test.check_result()

@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "config",
    [
        # self_shape, source_shape, dim, alpha
        [[4, 1024], [6, 1024], 0, 2.0],
        [[16, 128, 2], [16, 128, 2], 1, 1.5],
        [[128, 16, 1024], [128, 8, 1024], 1, 2.5],
    ],
)
@pytest.mark.parametrize("dtype", [
    torch.float32, torch.half, torch.bfloat16, torch.bool,
    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
])
def test_index_add(config, dtype, deterministic):
    """test index_add with supported dtypes"""
    add_dim = config[2]
    input_data = {
        "input": torch.ones(config[0], dtype=dtype),
        "dim": add_dim,
        "index": torch.randint(
            0, config[0][add_dim], (config[1][add_dim],), dtype=torch.int32
        ),
        "source": torch.ones(config[1], dtype=dtype),
        "alpha": config[3],
    }
    if deterministic and dtype == torch.float32:
        input_data["source"] = torch.randn(config[1], dtype=dtype)
    if dtype == torch.float16:
        abs_diff, rel_diff = (1e-2, 5e-4)
    elif dtype == torch.bfloat16:
        abs_diff, rel_diff = (5e-2, 5e-3)
    else:
        abs_diff, rel_diff = (1e-6, 1e-6)

    comparator = testing.DefaultComparator(abs_diff, rel_diff, equal_nan=True)
    test = testing.OpTest(func=torch.index_add, input_args=input_data, comparators=comparator)
    test.check_result(check_deterministic=deterministic)


# copy from https://github.com/pytorch/pytorch/blob/v2.0.0/test/test_torch.py#L3966
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("device", ["musa"])
def test_index_add_special(device):
    """test special cases of index_add"""
    shape = (0, 1, 2, 0)
    x = torch.randn(shape, device=device)
    c = x.clone()
    c_clone = c.clone()
    ind_empty = torch.tensor([], dtype=torch.int64, device=device)
    ind_01 = torch.tensor([0, 1], dtype=torch.int64, device=device)

    testing.DefaultComparator()(
        c_clone, c.index_add_(0, ind_empty, torch.empty((0, 1, 2, 0), device=device))
    )
    testing.DefaultComparator()(
        c_clone, c.index_add_(2, ind_empty, torch.empty((0, 1, 0, 0), device=device))
    )
    testing.DefaultComparator()(
        c_clone, c.index_add_(2, ind_01, torch.empty((0, 1, 2, 0), device=device))
    )


def _make_strided_index(num_indices: int, stride: int, idx_dtype: torch.dtype):
    """Build deterministic 1D CPU/MUSA index tensors with exact stride (0, 2, 3, ...)."""
    vals = [(i * 7 + 1) % 66 for i in range(num_indices)]
    if stride == 0:
        assert num_indices >= 2
        idx_cpu = torch.tensor([vals[0]], dtype=idx_dtype).expand(num_indices)
        idx_musa = torch.tensor([vals[0]], dtype=idx_dtype, device="musa").expand(num_indices)
    else:
        buf = torch.zeros((num_indices, stride), dtype=idx_dtype)
        buf[:, 0] = torch.tensor(vals, dtype=idx_dtype)
        for col in range(1, stride):
            buf[:, col] = torch.arange(num_indices, dtype=idx_dtype) % 10
        idx_cpu = buf[:, 0]
        idx_musa = buf.to("musa")[:, 0]
    assert idx_cpu.stride() == (stride,)
    assert idx_musa.stride() == (stride,)
    return idx_cpu, idx_musa


def _run_index_add_strided_case(
    num_indices: int, stride: int, dtype: torch.dtype, idx_dtype: torch.dtype
):
    """Compare CPU vs MUSA index_add / index_add_ for a given index stride."""
    torch.manual_seed(0)
    idx_cpu, idx_musa = _make_strided_index(num_indices, stride, idx_dtype)
    if dtype == torch.bfloat16:
        comparator = testing.DefaultComparator(5e-2, 5e-3, equal_nan=True)
    elif dtype.is_floating_point:
        comparator = testing.DefaultComparator(1e-5, 1e-5, equal_nan=True)
    else:
        comparator = testing.DefaultComparator(0, 0)

    for dim in (0, 1):
        self_shape = (66, 128) if dim == 0 else (64, 66)
        src_shape = (num_indices, 128) if dim == 0 else (64, num_indices)
        base_cpu = torch.zeros(self_shape, dtype=dtype)
        if dtype == torch.bfloat16:
            src_cpu = torch.randint(-2, 3, src_shape, dtype=dtype) * 0.25
        elif dtype.is_floating_point:
            src_cpu = torch.randn(src_shape, dtype=dtype)
        else:
            src_cpu = torch.randint(-5, 6, src_shape, dtype=dtype)
        src_musa = src_cpu.to("musa")

        ref = base_cpu.index_add(dim, idx_cpu, src_cpu)
        out_oo = base_cpu.to("musa").index_add(dim, idx_musa, src_musa)
        assert comparator(out_oo, ref)

        out_ip = base_cpu.to("musa")
        out_ip.index_add_(dim, idx_musa, src_musa)
        assert comparator(out_ip, ref)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("num_indices", [1, 2, 4, 16, 17, 32])
@pytest.mark.parametrize("stride", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_index_add_noncontiguous_index(num_indices, stride, dtype, idx_dtype):
    """Verify ThreadScan/BlockScan/GridScan all respect non-unit index strides."""
    _run_index_add_strided_case(num_indices, stride, dtype, idx_dtype)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("num_indices", [2, 4, 16, 17, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_index_add_expanded_index(num_indices, dtype, idx_dtype):
    """Verify expanded stride-0 index tensors do not read past index storage."""
    _run_index_add_strided_case(num_indices, 0, dtype, idx_dtype)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
def test_index_add_and_select_backward_where_noncontiguous():
    """Verify torch.where(2D) -> index_add_ forward and IndexSelectBackward0 match CPU."""
    torch.manual_seed(0)
    ti_cpu = torch.stack([torch.randperm(16)[:4] for _ in range(32)], dim=0)
    tw_cpu = torch.softmax(torch.randn(32, 4, dtype=torch.float32), dim=-1)
    x_cpu = torch.randn(32, 128, dtype=torch.float32, requires_grad=True)

    ti_musa = ti_cpu.to("musa")
    tw_musa = tw_cpu.to("musa")
    x_musa = x_cpu.detach().to("musa").requires_grad_(True)

    out_cpu = torch.zeros(32, 128, dtype=torch.float32)
    out_musa = torch.zeros(32, 128, dtype=torch.float32, device="musa")
    loss_cpu = x_cpu.new_zeros(())
    loss_musa = x_musa.new_zeros(())

    for eid in range(16):
        tm_c, sm_c = torch.where(ti_cpu == eid)
        if tm_c.numel() == 0:
            continue
        tm_m, sm_m = torch.where(ti_musa == eid)
        assert tm_m.numel() <= 16

        sel_c = x_cpu.index_select(0, tm_c) * tw_cpu[tm_c, sm_c].unsqueeze(-1)
        sel_m = x_musa.index_select(0, tm_m) * tw_musa[tm_m, sm_m].unsqueeze(-1)
        out_cpu.index_add_(0, tm_c, sel_c.detach())
        out_musa.index_add_(0, tm_m, sel_m.detach())
        loss_cpu = loss_cpu + (sel_c**2).sum()
        loss_musa = loss_musa + (sel_m**2).sum()

    loss_cpu.backward()
    loss_musa.backward()

    comparator = testing.DefaultComparator(1e-4, 1e-4)
    assert comparator(out_musa, out_cpu)
    assert comparator(x_musa.grad, x_cpu.grad)
