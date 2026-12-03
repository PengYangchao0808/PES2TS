"""compute_gae: the four termination cases, hand-calculated (<= 1e-6)."""

from __future__ import annotations

import pytest
import torch

from pes2ts_v5.training.gae import compute_gae


def _t(*rows):
    return torch.tensor([list(rows)], dtype=torch.float64)


# Case 1: terminated at the last step -> no bootstrap, A_T = r_T - V_T
def test_terminated_no_bootstrap():
    adv, ret = compute_gae(_t(1.0, 1.0), _t(0.5, 0.25), _t(False, True), _t(False, False),
                           bootstrap_values=torch.tensor([99.0]))
    a2 = 1.0 - 0.25
    a1 = 1.0 + 0.25 - 0.5 + 0.95 * a2          # running step, gamma = 1 (V_2 = 0.25)
    assert adv[0, 1] == pytest.approx(a2, abs=1e-9) and adv[0, 0] == pytest.approx(a1, abs=1e-9)
    assert ret[0, 0] == pytest.approx(a1 + 0.5, abs=1e-9)


# Case 2: truncated -> bootstrap with V(s_T)
def test_truncated_bootstraps_with_v_st():
    adv, _ = compute_gae(_t(1.0, 1.0), _t(0.5, 0.25), _t(False, False), _t(False, True),
                         bootstrap_values=torch.tensor([2.0]))
    a2 = 1.0 + 2.0 - 0.25
    a1 = 1.0 + 0.25 - 0.5 + 0.95 * a2
    assert adv[0, 1] == pytest.approx(a2, abs=1e-9) and adv[0, 0] == pytest.approx(a1, abs=1e-9)
    # censoring (bootstrap_truncated=False) treats the truncation as terminal
    adv_c, _ = compute_gae(_t(1.0, 1.0), _t(0.5, 0.25), _t(False, False), _t(False, True),
                           bootstrap_values=torch.tensor([2.0]), bootstrap_truncated=False)
    assert adv_c[0, 1] == pytest.approx(0.75, abs=1e-9)


# Case 3: padding contributes nothing (zeros), and never leaks into valid steps
def test_padding_is_inert():
    r, v = _t(1.0, 1.0, 7.0, 7.0), _t(0.5, 0.25, 5.0, 5.0)
    term, trunc = _t(False, True, False, False), _t(False, False, False, False)
    mask = torch.tensor([[True, True, False, False]])
    adv, ret = compute_gae(r, v, term, trunc, mask=mask)
    ref, _ = compute_gae(_t(1.0, 1.0), _t(0.5, 0.25), _t(False, True), _t(False, False))
    assert torch.allclose(adv[0, :2], ref[0], atol=1e-9)
    assert torch.all(adv[0, 2:] == 0) and torch.all(ret[0, 2:] == 0)
    assert torch.all(ret[0, 2:] == 0)


# Case 4: running sequence with gamma/lam propagated backwards (3 steps, gamma=1, lam=0.95)
def test_running_sequence_hand_calc():
    r, v = _t(0.1, 0.2, 0.3), _t(1.0, 1.1, 1.2)
    adv, _ = compute_gae(r, v, _t(False, False, False), _t(False, False, False))
    d = [0.1 + 1.1 - 1.0, 0.2 + 1.2 - 1.1, 0.3 - 1.2]
    a3 = d[2]
    a2 = d[1] + 0.95 * a3
    a1 = d[0] + 0.95 * a2
    for got, want in zip(adv[0].tolist(), (a1, a2, a3), strict=True):
        assert got == pytest.approx(want, abs=1e-9)
    # gamma != 1 is honoured by the function (the RP config forbids it)
    adv_g, _ = compute_gae(r, v, _t(False, False, False), _t(False, False, False), gamma=0.5, lam=1.0)
    dg = [0.1 + 0.5 * 1.1 - 1.0, 0.2 + 0.5 * 1.2 - 1.1, 0.3 - 1.2]
    assert adv_g[0, 1] == pytest.approx(dg[1] + 0.5 * dg[2], abs=1e-9)


def test_mixed_batch_and_validation():
    r = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    v = torch.zeros_like(r)
    adv, _ = compute_gae(r, v, torch.tensor([[False, True], [False, False]]), torch.tensor([[False, False], [False, True]]),
                         bootstrap_values=torch.tensor([0.0, 3.0]))
    assert adv[0, 0] == pytest.approx(1.0 + 0.95 * 1.0, abs=1e-9)   # row 0 terminated at step 1 (last)
    assert adv[1, 0] == pytest.approx(1.0 + 0.95 * 4.0, abs=1e-9)   # row 1 truncated -> bootstrap 3
    with pytest.raises(ValueError):
        compute_gae(r, v, torch.tensor([[True, False], [False, False]]), torch.tensor([[True, False], [False, False]]))
