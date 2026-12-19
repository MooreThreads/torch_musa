"""Lazy conjugation with ambiguous or sliced batch layouts."""

import pytest
import torch
from torch_musa import testing


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("layout", ["one", "singleton", "rows"])
def test_conjugate_bmm_layout(side, layout):
    m, k = {"one": (1, 1), "singleton": (1, 5), "rows": (4, 6)}[layout]
    torch.manual_seed(5)
    shape = (2, 2 * m, k) if layout == "rows" else (2, k, m)
    x = torch.randn(shape, dtype=torch.complex64)
    w = torch.randn(2, k, 3, dtype=torch.complex64)

    def run(device):
        a = x.to(device).detach().requires_grad_()
        b = w.to(device).detach().requires_grad_()
        t = a[:, ::2, :].conj() if layout == "rows" else a.mH
        y = torch.bmm(t, b) if side == "left" else torch.bmm(b.mT, t.mT)
        da, db = torch.autograd.grad(torch.view_as_real(y).square().mean(), (a, b))
        return y.detach().cpu(), da.cpu(), db.cpu()

    torch.testing.assert_close(run("musa"), run("cpu"), rtol=1e-4, atol=1e-4)
