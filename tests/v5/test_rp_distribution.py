"""MaskedGaussian: contract parity (numpy gaussian_log_prob), masking, KL, entropy."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from pes2ts_core.contracts.rp_actions import RPActionError, gaussian_log_prob
from pes2ts_v5.models.rp_rl import MaskedGaussian, masked_gaussian_kl
from tests.v5.rp_testkit import ACTIVE, COMPONENT_MASK, Z, make_state  # noqa: F401

STD = 0.01


def _dist(mean, std=STD, mask=COMPONENT_MASK):
    return MaskedGaussian(torch.tensor(mean, dtype=torch.float64), std, torch.tensor(mask))


def test_log_prob_matches_numpy_contract_on_hand_cases():
    rng = np.random.default_rng(0)
    for _ in range(25):
        mean = rng.normal(0.0, 0.02, size=(4, 3)) * COMPONENT_MASK
        action = rng.normal(0.0, 0.02, size=(4, 3)) * COMPONENT_MASK
        d = _dist(mean)
        expected = gaussian_log_prob(action, mean, STD, COMPONENT_MASK)
        got = float(d.log_prob(torch.tensor(action)))
        assert abs(got - expected) <= 1e-6
        # hand formula on the 9 active components
        z = (action - mean)[COMPONENT_MASK] / STD
        hand = -0.5 * float(z @ z) - 9 * (0.5 * math.log(2 * math.pi)) - 9 * math.log(STD)
        assert abs(got - hand) <= 1e-6


def test_non_core_components_contribute_nothing_and_sample_is_exactly_zero():
    d = _dist(np.zeros((4, 3)))
    a = np.zeros((4, 3))
    a[~COMPONENT_MASK] = 123.0        # garbage on the spectator would dominate if summed
    assert abs(float(d.log_prob(torch.tensor(a))) - gaussian_log_prob(np.zeros((4, 3)), np.zeros((4, 3)), STD,
                                                                     COMPONENT_MASK)) <= 1e-6
    sample = d.sample()
    assert torch.all(sample[~torch.tensor(COMPONENT_MASK)] == 0)
    assert torch.all(d.mean[~torch.tensor(COMPONENT_MASK)] == 0)
    assert d.n_components == 9


def test_std_validation_is_typed():
    with pytest.raises(RPActionError):
        _dist(np.zeros((4, 3)), std=0.0)
    with pytest.raises(RPActionError):
        _dist(np.full((4, 3), np.nan))


def test_batch_shape_log_prob_is_bt():
    mean = torch.zeros((2, 3, 4, 3))
    mask = torch.tensor(COMPONENT_MASK)[None, None].expand(2, 3, 4, 3)
    d = MaskedGaussian(mean, STD, mask)
    lp = d.log_prob(torch.zeros((2, 3, 4, 3)))
    assert lp.shape == (2, 3)
    assert torch.allclose(lp, torch.full((2, 3), float(gaussian_log_prob(np.zeros((4, 3)), np.zeros((4, 3)), STD,
                                                                    COMPONENT_MASK))), atol=1e-5)


def test_kl_hand_cases_closed_form():
    m0 = np.zeros((4, 3))
    m1 = np.zeros((4, 3))
    m1[0] = [0.01, 0.0, 0.0]
    p, q = _dist(m0), _dist(m1)
    # equal std -> KL = ||m_p - m_q||^2 / (2 s^2) over masked dims; here one component of 0.01 A
    hand = 0.01 ** 2 / (2 * STD ** 2)
    assert abs(float(p.kl_divergence(q)) - hand) <= 1e-6
    assert abs(float(q.kl_divergence(p)) - hand) <= 1e-6
    assert float(p.kl_divergence(p)) == pytest.approx(0.0, abs=1e-12)
    # unequal std: KL(p||q) = log(sq/sp) + (sp^2 + dm^2)/(2 sq^2) - 1/2 per dim
    p2, q2 = _dist(m0, std=0.01), _dist(m0, std=0.02)
    per = math.log(2.0) + (0.01 ** 2) / (2 * 0.02 ** 2) - 0.5
    assert abs(float(p2.kl_divergence(q2)) - 9 * per) <= 1e-6
    dm = 0.03
    per2 = math.log(2.0) + (0.01 ** 2 + dm ** 2) / (2 * 0.02 ** 2) - 0.5
    m_shift = np.zeros((4, 3))
    m_shift[0, 0] = dm
    assert abs(float(_dist(m0).kl_divergence(_dist(m_shift, std=0.02))) - (8 * per + per2)) <= 1e-6
    # the batched helper reduces over the last two axes only
    t = masked_gaussian_kl(torch.zeros(1, 4, 3), torch.full((1, 4, 3), 0.01), torch.ones(1, 4, 3),
                           torch.full((1, 4, 3), 0.01), torch.tensor(COMPONENT_MASK)[None])
    assert t.shape == (1,) and abs(float(t) - 9 * 1.0 / (2 * 0.01 ** 2)) <= 1e-3


def test_approx_kl_and_entropy_have_no_gradient_with_fixed_std():
    d = _dist(np.zeros((4, 3)))
    ent = d.entropy()
    assert not ent.requires_grad and d.entropy_has_gradient is False
    assert abs(float(ent) - 9 * (0.5 * math.log(2 * math.pi * math.e) + math.log(STD))) <= 1e-6
    a = d.sample()
    other = _dist(np.full((4, 3), 0.005) * COMPONENT_MASK)
    ratio = float(d.approx_kl(other, a))
    assert abs(ratio - (float(d.log_prob(a)) - float(other.log_prob(a)))) <= 1e-9


def test_entropy_flag_flips_when_std_is_learned():
    mean = torch.zeros((4, 3), requires_grad=True)
    std = torch.full((4, 3), 0.01, requires_grad=True)
    d = MaskedGaussian(mean, std, torch.tensor(COMPONENT_MASK))
    assert d.entropy_has_gradient and d.entropy().requires_grad
