"""Regression tests for strided indices in index_add and index_reduce."""

import pytest
import torch
import torch_musa  # pylint: disable=unused-import


def make_index(device, dtype, stride, n):
    # All padding values are legal indices, so a flat read silently misroutes.
    base = torch.tensor(
        [0] + [2, 0, 1, 0, 2, 0, 0, 1] * ((n + 3) // 4 + 1), dtype=dtype, device=device
    )
    if stride == 0:
        return base[1:2].expand(n)
    return base[1 : 1 + n * stride : stride]


def results(index, irregular):
    n = index.numel()
    src = torch.arange(n * 12, device=index.device, dtype=torch.float32) % 13
    src = src.view(n, 3, 4)
    if irregular:
        src = src.transpose(1, 2)
    dst = src.new_full((3, *src.shape[1:]), 7)
    out = [dst.clone().index_add_(0, index, src)]
    for include in (False, True):
        out.append(
            dst.clone().index_reduce_(0, index, src, "amax", include_self=include)
        )
    dst.requires_grad_()
    dst.index_select(0, index).backward(src)
    return [x.cpu() for x in (*out, dst.grad)]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("stride", [0, 1, 2])
@pytest.mark.parametrize("n", [0, 1, 2, 4, 16, 17])
@pytest.mark.parametrize("irregular", [False, True])
def test_index_scan_stride(dtype, stride, n, irregular):
    index = make_index("musa", dtype, stride, n)
    expected = results(make_index("cpu", dtype, stride, n), irregular)
    for candidate in (index, index.contiguous()):
        torch.testing.assert_close(
            results(candidate, irregular), expected, rtol=0, atol=0
        )
