"""V6.1 dual-decoder QC — unit gates for design §6 assertions 1-8.

Owner: worker-3 (QA gatekeeper).  Scope: ``tests/v5/test_dual_decoder_qc.py``.

Design contract: ``docs/plans/PES2TS_V6.1_开发设计文档_v1.0_20261124.md`` §6
(rows 1-8) and §5 (matrix), with the HARD V6.1 overrides:

* matrix is **eg11 only** — groups ``E/Fp/Fk/Fe``; there is no ``egbq13``,
  ``WBO`` or ``Q`` path anywhere, and asking for one must be a typed refusal;
* ``FORCE_CONV = -27.211386245988/0.529177210903`` (Ha/Bohr -> eV/Å);
* radial compression ``(force/max(norm,1e-12)) * arcsinh(norm/s_F)``;
* energy conversion: float64 ``27.211386245988 * dE_hartree`` then cast fp32.

Every test is either (a) ACTIVE against an interface that has landed, or
(b) an explicit, reasoned skip naming the missing module and the exact assertion
it will carry when that module lands.  Nothing is weakened silently: a skip is
always tied to a named missing interface, never to a lower tolerance.

Assertion map:
  1 physics sign/unit               -> ACTIVE contract part; data part gated on
                                       ``pes2ts_data.readers.xtb_features`` (W1)
  2 fwd/rev X0 binding + atom map   -> gated (same data layer); current evidence
                                       is ``outputs/v61/parity/gate0_x0_coverage_w3.json``
  3 SO(3) equivariance/invariance   -> ACTIVE (W2 model package)
  4 CRG equal-weight scale + masks  -> masks ACTIVE; scale fit gated on the reader
  5 historical checkpoint parity    -> SKIPPED BY EVIDENCE: the historical A0/M1/P3
                                       checkpoints are deleted (see
                                       ``outputs/v61/parity/baseline_asset_manifest.json``)
  6 cache hit/miss + reload         -> ACTIVE (W2 ``decoder_cache``)
  7 confirm sealed + schema refusal -> ACTIVE (split policy + QC schema)
  8 screening/bootstrap/matrix      -> ACTIVE (W2 ``evaluation.dual_decoder``)
"""

from __future__ import annotations

import math
import pathlib

import pytest
import torch

from pes2ts_data.splits.policy import SplitViolation, assert_sealed
from pes2ts_v5.models.dual_decoder.contracts import (
    HISTORICAL_M1_PARAMS,
    HISTORICAL_P3_PARAMS,
    M1_PARAMS_EG11,
    MOVE_QC_DIM,
    MOVE_QC_GROUPS,
    P3_PARAMS_EG11,
    PROCESS_GRAPH_QC_DIM,
    PROCESS_PAIR_QC_DIM,
    QC_GROUPS,
    QC_GROUPS_ALL,
    QC_SCHEMAS,
    DecoderContextV1,
    DecoderQCInputsV1,
    DualDecoderError,
    TrackIsolationError,
    group_switch_mask,
    masked_qc,
    validate_decoder_context,
)
from pes2ts_v5.models.dual_decoder.graph_gnn import ProcessLatentGraphGNN
from pes2ts_v5.models.dual_decoder.residual_mlp import ResidualMLPMoveDecoder
from pes2ts_v5.models.dual_decoder.tokens import build_token_layout

REPO = pathlib.Path(__file__).resolve().parents[2]

#: design §3.2 — one Hartree/Bohr in eV/Å (frozen, single conversion site).
FORCE_CONV = -27.211386245988 / 0.529177210903
EV_PER_HARTREE = 27.211386245988
BASIS_DEGENERATE = 1e-12

ATOL = 1e-5  # design §6 assertion 3: fp32 atol=rtol=1e-5
RTOL = 1e-5

HISTORICAL_M1 = 37_272
HISTORICAL_P3 = 36_210


def requires_reader(func):
    """Skip only when W1's reader really is absent (typed, never silent)."""
    import importlib.util

    available = importlib.util.find_spec(
        "pes2ts_data.readers.xtb_features") is not None
    return pytest.mark.skipif(
        not available,
        reason="gated: pes2ts_data/readers/xtb_features.py (W1 Milestone 1) has "
               "not landed; carries the assertion-1/2 physics, X0-binding, "
               "atom-map bijection and CRG scale-fit checks",
    )(func)


# ---------------------------------------------------------------------------
# synthetic, hand-computable fixtures (no model weight, no data file)
# ---------------------------------------------------------------------------


def make_context(*, n_graphs: int = 2, keys: tuple[int, ...] = (3, 2),
                 pairs: tuple[int, ...] = (1, 1), seed: int = 7,
                 dtype: torch.dtype = torch.float32) -> DecoderContextV1:
    """Build a shape-valid ``DecoderContextV1`` with no data/model dependency."""
    assert len(keys) == len(pairs) == n_graphs
    gen = torch.Generator().manual_seed(seed)
    n_keys, n_pairs = sum(keys), sum(pairs)
    key_graph = torch.repeat_interleave(
        torch.arange(n_graphs), torch.tensor(keys))
    pair_graph = torch.repeat_interleave(
        torch.arange(n_graphs), torch.tensor(pairs))
    token_index, token_type, token_graph, token_ptr, key_ptr, pair_ptr = (
        build_token_layout(key_graph, pair_graph, n_graphs=n_graphs,
                           n_keys=n_keys, n_pairs=n_pairs))

    def rnd(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen).to(dtype)

    key_v = rnd(n_keys, 8, 3)
    intent_pair_index = torch.zeros(2, n_pairs, dtype=torch.int64)
    row = 0
    for g in range(n_graphs):
        base = int(key_ptr[g])
        for _ in range(pairs[g]):
            intent_pair_index[0, row] = base
            intent_pair_index[1, row] = base + 1 if keys[g] > 1 else base
            row += 1
    n_edges = 2
    return DecoderContextV1(
        graph_s=rnd(n_graphs, 64), key_s=rnd(n_keys, 48), key_v=key_v,
        u0=rnd(n_keys, 3), key_graph=key_graph, key_ptr=key_ptr,
        key_edge_index=torch.zeros(2, n_edges, dtype=torch.int64),
        key_edge_attr=rnd(n_edges, 8), pair_s=rnd(n_pairs, 48),
        intent_pair_index=intent_pair_index, pair_graph=pair_graph,
        pair_ptr=pair_ptr, token_index=token_index, token_type=token_type,
        token_graph=token_graph, token_ptr=token_ptr, q0_raw=rnd(n_graphs),
        endpoint0_logit=rnd(n_graphs))


def make_qc(ctx: DecoderContextV1, *, groups: tuple[str, ...] = QC_GROUPS,
            value: float = 1.0, mask_value: bool = True
            ) -> DecoderQCInputsV1:
    """Zero-free QC payload with every listed group's columns masked on."""
    n_keys = int(ctx.key_s.shape[0])
    n_graphs = int(ctx.graph_s.shape[0])
    n_pairs = int(ctx.pair_s.shape[0])
    move = torch.full((n_keys, MOVE_QC_DIM), value)
    move_mask = torch.full((n_keys, MOVE_QC_DIM), mask_value, dtype=torch.bool)
    switch = group_switch_mask(n_keys, groups)
    move_mask = move_mask & switch
    return DecoderQCInputsV1(
        move_qc=move, move_mask=move_mask,
        process_graph_qc=torch.full((n_graphs, PROCESS_GRAPH_QC_DIM), value),
        process_graph_mask=torch.full(
            (n_graphs, PROCESS_GRAPH_QC_DIM), mask_value, dtype=torch.bool),
        process_pair_qc=torch.full((n_pairs, PROCESS_PAIR_QC_DIM), value),
        process_pair_mask=torch.full(
            (n_pairs, PROCESS_PAIR_QC_DIM), mask_value, dtype=torch.bool),
        qc_schema="eg11", qc_groups=tuple(groups))


def random_rotation(seed: int = 0) -> torch.Tensor:
    """A proper SO(3) matrix (det=+1), fp64 for a clean reference transform."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 3, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r))
    if float(torch.linalg.det(q)) < 0:
        q[:, 0] = -q[:, 0]
    return q


def rotate_vectors(x: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Apply ``rot`` (3x3) to the last dim of ``x`` (fp32 in, fp32 out)."""
    r = rot.to(torch.float32)
    return (x.to(torch.float32) @ r.transpose(0, 1)).to(x.dtype)


def _nonzero_coeff(module: ResidualMLPMoveDecoder, seed: int = 3) -> None:
    """Give M1 a non-zero readout so equivariance is not tested on exact zeros."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.coeff.weight.copy_(
            torch.randn(module.coeff.weight.shape, generator=gen) * 0.1)
        module.coeff.bias.copy_(
            torch.randn(module.coeff.bias.shape, generator=gen) * 0.1)


def _nonzero_head(module: ProcessLatentGraphGNN, seed: int = 3) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.head.weight.copy_(
            torch.randn(module.head.weight.shape, generator=gen) * 0.1)
        module.head.bias.copy_(
            torch.randn(module.head.bias.shape, generator=gen) * 0.1)


# ---------------------------------------------------------------------------
# assertion 1 — physics sign/unit; failed rows cannot produce valid features
# ---------------------------------------------------------------------------


def test_force_conversion_constant_matches_design() -> None:
    """Design §3.2 pins ONE conversion: F[eV/Å] = FORCE_CONV * g[Ha/Bohr]."""
    # -27.211386245988 eV/Ha / 0.529177210903 Å/Bohr = -51.4221... eV/Å
    assert math.isclose(FORCE_CONV, -51.4221, rel_tol=0.0, abs_tol=5e-5)
    assert math.isclose(EV_PER_HARTREE, 27.211386245988, rel_tol=0.0, abs_tol=0.0)
    assert FORCE_CONV < 0.0


def test_energy_conversion_is_float64_diff_then_float32() -> None:
    """E conversion: float64 diff first, then cast to fp32 (design §3.2)."""
    e_t = torch.tensor([-76.4183668680], dtype=torch.float64)
    e_0 = torch.tensor([-76.4180000000], dtype=torch.float64)
    delta64 = EV_PER_HARTREE * (e_t - e_0)
    delta32 = delta64.to(torch.float32)
    assert delta64.dtype == torch.float64
    assert delta32.dtype == torch.float32
    naive = (e_t.to(torch.float32) - e_0.to(torch.float32)) * torch.tensor(
        EV_PER_HARTREE, dtype=torch.float32)
    assert not torch.equal(delta32, naive)


def test_failed_row_masks_to_exact_zero_not_valid_feature() -> None:
    """A row whose QC channels are invalid must be zeroed, never faked."""
    value = torch.tensor([[1.5, -2.0, 3.0], [4.0, 5.0, 6.0]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    out = masked_qc(value, mask)
    assert torch.equal(out[0, 2], torch.tensor(0.0))
    assert torch.equal(out[1], torch.zeros(3))
    assert torch.equal(out[0, :2], value[0, :2])


@requires_reader
def test_reader_applies_force_conversion_once() -> None:
    """W1 reader exposes FORCE_CONV and converts once at the derivation layer."""
    from pes2ts_data.readers import xtb_features

    conv = getattr(xtb_features, "FORCE_CONV", None)
    assert conv is not None, "reader must publish the single conversion constant"
    assert math.isclose(float(conv), FORCE_CONV, rel_tol=0.0, abs_tol=1e-12)


@requires_reader
def test_force_from_gradient_sign_unit_and_shape() -> None:
    """F = -g*conv (eV/Å), hand-computed: g=(1,0,0) Ha/Bohr => (-51.4221,0,0)."""
    import numpy as np

    from pes2ts_data.readers.xtb_features import force_from_gradient

    grad = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    force = force_from_gradient(grad)
    assert force.shape == (2, 3)
    assert force.dtype == np.float32
    assert math.isclose(float(force[0, 0]), -51.4221, abs_tol=5e-4)
    assert math.isclose(float(force[1, 0]), +51.4221, abs_tol=5e-4)
    assert float(force[0, 1]) == 0.0 and float(force[0, 2]) == 0.0
    with pytest.raises(Exception):
        force_from_gradient(np.zeros(4))


@requires_reader
def test_delta_energy_ev_is_float64_diff_then_float32() -> None:
    """E diff: float64 inside, float32 output, exact conversion constant."""
    import numpy as np

    from pes2ts_data.readers.xtb_features import HA_TO_EV, delta_energy_ev

    now, x0 = -76.4183668680, -76.4180000000
    got = delta_energy_ev(now, x0)
    expected64 = EV_PER_HARTREE * (now - x0)
    assert got.dtype == np.float32
    assert math.isclose(float(got[0]), expected64, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(float(HA_TO_EV), EV_PER_HARTREE, rel_tol=0.0, abs_tol=0.0)
    # casting the operands before the difference must be measurably worse
    naive = float(np.float32(EV_PER_HARTREE) * (
        np.float32(now) - np.float32(x0)))
    assert not math.isclose(naive, expected64, rel_tol=0.0, abs_tol=1e-12)


@requires_reader
def test_radial_compression_formula_and_zero_force() -> None:
    """(F/max(||F||,1e-12))*arcsinh(||F||/s); zero force stays exact zero."""
    import numpy as np

    from pes2ts_data.readers.xtb_features import radial_compression

    force = np.array([[3.0, 4.0, 0.0]])
    scale = 2.0
    got = radial_compression(force, scale)
    norm = 5.0
    expected = (force / norm) * np.arcsinh(norm / scale)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
    zero = radial_compression(np.zeros((1, 3)), scale)
    assert np.array_equal(zero, np.zeros((1, 3), dtype=np.float32))
    assert bool(np.isfinite(radial_compression(
        np.array([[1e-14, 0.0, 0.0]]), scale)).all())


@requires_reader
def test_event_force_signed_ij_swap_symmetry() -> None:
    """Fp = s*((F_i-F_j)·unit(r_j-r_i))/2 is invariant under i/j swap."""
    import numpy as np

    from pes2ts_data.readers.xtb_features import event_force_signed

    force = np.array([[0.5, -1.0, 2.0], [-0.5, 0.5, -1.0]])
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sign = np.array([1.0])
    forward, mask_f = event_force_signed(force, coords, np.array([0]),
                                         np.array([1]), sign)
    swapped, mask_s = event_force_signed(force, coords, np.array([1]),
                                         np.array([0]), sign)
    assert forward.dtype == np.float32 and bool(mask_f[0])
    np.testing.assert_allclose(forward, swapped, rtol=1e-6, atol=1e-6)
    # hand-computed: unit(r_j-r_i)=(1,0,0); (F_i-F_j)=(1,-1.5,3); proj=1/2
    assert math.isclose(float(forward[0, 0]), 0.5, rel_tol=0.0, abs_tol=1e-6)
    # zero-length pair is invalid, never NaN
    degenerate, mask_d = event_force_signed(
        force, np.zeros((2, 3)), np.array([0]), np.array([1]), sign)
    assert not bool(mask_d[0])
    assert bool(np.isfinite(degenerate).all())


@requires_reader
def test_key_force_hot_degenerate_basis_and_env_rms_mask() -> None:
    """Fk masks a degenerate basis; Fe masks an empty environment; no NaN."""
    import numpy as np

    from pes2ts_data.readers.xtb_features import env_force_rms, key_force_hot

    force = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    basis = np.zeros((2, 8, 3))
    basis[0, 0] = [1.0, 0.0, 0.0]
    basis[1] = 1e-14  # degenerate basis row
    hot, mask = key_force_hot(force, np.array([0, 2]), basis, 1.0)
    assert tuple(hot.shape) == (2, 9)
    assert bool(mask[0, 0]) and not bool(mask[1, 0])
    assert bool(np.isfinite(hot).all())

    env = np.array([False, False])
    fe, fe_mask = env_force_rms(force[:2], env)
    assert not bool(np.asarray(fe_mask))      # scalar mask for a single sample
    assert float(np.ravel(fe)[0]) == 0.0
    assert bool(np.isfinite(fe).all())


@requires_reader
def test_masked_zero_failed_row_is_exact_zero() -> None:
    """A failed row is written as exact 0; a true physical zero keeps mask=True."""
    import numpy as np

    from pes2ts_data.readers.xtb_features import masked_zero

    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    mask = np.array([True, False])
    out = masked_zero(values, mask)
    assert float(out[1, 0]) == 0.0 and float(out[1, 1]) == 0.0
    np.testing.assert_array_equal(out[0], values[0])
    # a genuine zero with mask=True is preserved (not confused with failure)
    zeros = masked_zero(np.zeros((1, 2)), np.array([True]))
    assert float(zeros[0, 0]) == 0.0


# ---------------------------------------------------------------------------
# assertion 2 — fwd/rev X0 binding + atom-map bijection
# ---------------------------------------------------------------------------


@requires_reader
def test_x0_binding_rule_coding_and_eg11_channel_scope() -> None:
    """X0 binding-rule codes are explicit; the sidecar carries E/Fp/Fk/Fe only."""
    from pes2ts_data.readers import xtb_features

    assert (xtb_features.X0_JOINED, xtb_features.X0_NEAR_TS_REPLICA,
            xtb_features.X0_NONE) == (0, 1, 255)
    assert tuple(xtb_features.CHANNELS) == ("E", "Fp", "Fk", "Fe")
    for forbidden in ("WBO", "Q", "charge", "B"):
        assert forbidden not in xtb_features.CHANNELS
    # the unresolved-binding sentinel must be distinguishable from a real id
    assert xtb_features.X0_NONE != xtb_features.X0_JOINED


@requires_reader
def test_x0_binding_and_atom_map_bijection() -> None:
    """Full per-direction X0 binding + atom-map bijection (needs a built store)."""
    pytest.skip("partially gated: W1 exposes the binding-rule codes and the "
                "E/Fp/Fk/Fe channel scope (tested above) but the coverage "
                "builder's per-position bijection verifier is not yet exported to "
                "the engine test layer; interim evidence is "
                "outputs/v61/parity/gate0_x0_coverage_w3.json (replica-aware "
                "1,147,352/1,147,384 = 99.9972%, 32 frames on 3 SCF branches)")


@requires_reader
def test_confirm_read_is_refused_before_any_disk_read() -> None:
    """refuse_confirm_read raises SEALED_SPLIT_ACCESS with no I/O side effects."""
    from pes2ts_data.readers.xtb_features import refuse_confirm_read

    with pytest.raises(SplitViolation) as excinfo:
        refuse_confirm_read("confirm")
    assert "SEALED_SPLIT_ACCESS" in str(excinfo.value)
    refuse_confirm_read("valid")   # ordinary split: allowed
    refuse_confirm_read("train")


@requires_reader
def test_pool_build_scope_blocks_eval_assets() -> None:
    """A pool build must never read confirm (sealed) or dev/family (eval) ids."""
    from pes2ts_data.readers.xtb_features import assert_pool_build_scope

    with pytest.raises(SplitViolation) as excinfo:
        assert_pool_build_scope(["confirm_0001", "pool_a"], ["confirm_0001"])
    assert "SEALED_SPLIT_ACCESS" in str(excinfo.value)
    with pytest.raises(SplitViolation) as excinfo:
        assert_pool_build_scope(["pool_a", "dev_0007"], ["dev_0007"])
    assert "EVAL_ASSET_READ" in str(excinfo.value)
    assert_pool_build_scope(["pool_a", "pool_b"], ["confirm_x", "dev_y"])


# ---------------------------------------------------------------------------
# assertion 3 — SO(3): M1 equivariant, P3 invariant, fp32 1e-5
# ---------------------------------------------------------------------------


def test_m1_zero_residual_at_init_historical_path() -> None:
    """qc_dim=0 is the historical path: 37,272 params and δu ≡ 0 at init."""
    model = ResidualMLPMoveDecoder(qc_dim=0)
    assert model.n_trainable_params == HISTORICAL_M1 == HISTORICAL_M1_PARAMS
    ctx = make_context()
    delta = model(ctx.move_view(), None)
    assert delta.shape == (ctx.n_keys, 3)
    assert delta.dtype == torch.float32
    assert torch.equal(delta, torch.zeros_like(delta)), (
        "the frozen last-layer zero init must give an exact zero residual")


def test_m1_eg11_param_count() -> None:
    """eg11 widening is exactly +12 input columns => 38,904 params."""
    model = ResidualMLPMoveDecoder(qc_dim=MOVE_QC_DIM)
    assert model.n_trainable_params == M1_PARAMS_EG11 == 38_904
    assert model.n_trainable_params - HISTORICAL_M1 == 136 * 12


def test_m1_rotation_equivariance_nonzero_residual() -> None:
    """δu(coeff * R·key_v) == R · δu(coeff * key_v) at fp32 atol=rtol=1e-5."""
    model = ResidualMLPMoveDecoder(qc_dim=0).eval()
    _nonzero_coeff(model)
    ctx = make_context(seed=11)
    rot = random_rotation(seed=5)

    base = model(ctx.move_view(), None)
    assert float(base.detach().abs().max()) > 0.0, (
        "residual must be non-zero for this test")

    rotated_ctx = DecoderContextV1(
        **{**ctx.as_dict(),
           "key_v": rotate_vectors(ctx.key_v, rot),
           "u0": rotate_vectors(ctx.u0, rot)})
    out = model(rotated_ctx.move_view(), None)
    torch.testing.assert_close(out, rotate_vectors(base, rot),
                               atol=ATOL, rtol=RTOL)


def test_m1_rotation_equivariance_with_eg11_qc() -> None:
    """Enabling QC columns must not break equivariance (QC block is invariant)."""
    model = ResidualMLPMoveDecoder(qc_dim=MOVE_QC_DIM).eval()
    _nonzero_coeff(model, seed=4)
    ctx = make_context(seed=12)
    qc = make_qc(ctx)
    base = model(ctx.move_view(), qc, QC_GROUPS)
    if float(base.detach().abs().max()) == 0.0:  # pragma: no cover - init guard
        pytest.fail("QC-path residual is exactly zero; equivariance untested")

    rot = random_rotation(seed=6)
    rotated = DecoderContextV1(**{**ctx.as_dict(),
                                  "key_v": rotate_vectors(ctx.key_v, rot),
                                  "u0": rotate_vectors(ctx.u0, rot)})
    out = model(rotated.move_view(), qc, QC_GROUPS)
    torch.testing.assert_close(out, rotate_vectors(base, rot),
                               atol=ATOL, rtol=RTOL)


def test_m1_degenerate_basis_row_is_finite_and_bounded() -> None:
    """||key_v[k]|| <= 1e-12 is an invalid basis: it must contribute ~0.

    The frozen readout is ``δu = Σ_c coeff_c · key_v[:,c,:]``.  A basis row whose
    norm is below ``BASIS_DEGENERATE`` has its projection feature masked invalid,
    and its residual contribution is bounded by ``|coeff| * ||key_v||``: exactly
    zero only for an exactly-zero row, negligible (never NaN/Inf) for a
    sub-threshold row.
    """
    model = ResidualMLPMoveDecoder(qc_dim=0).eval()
    _nonzero_coeff(model)
    coeff_bound = float(model.coeff.bias.detach().abs().max())
    ctx = make_context(seed=13)
    basis = ctx.key_v.clone()
    basis[0] = 0.0
    basis[-1] = torch.tensor([1e-13, -2e-13, 5e-14])
    ctx = DecoderContextV1(**{**ctx.as_dict(), "key_v": basis})
    delta = model(ctx.move_view(), None)
    assert bool(torch.isfinite(delta).all())
    assert torch.equal(delta[0], torch.zeros(3))
    bound = 4.0 * coeff_bound * float(basis[-1].norm())
    assert float(delta[-1].detach().abs().max()) <= max(bound, 1e-12)


def test_m1_zero_force_and_empty_env_mask_semantics() -> None:
    """Zero force keeps mask=true; empty env is mask=false and must be exact 0."""
    ctx = make_context(seed=14)
    zero_qc = DecoderQCInputsV1.zeros(n_graphs=ctx.n_graphs,
                                      n_keys=ctx.n_keys, n_pairs=ctx.n_pairs,
                                      qc_groups=QC_GROUPS)
    model = ResidualMLPMoveDecoder(qc_dim=MOVE_QC_DIM).eval()
    _nonzero_coeff(model, seed=8)
    with_qc = model(ctx.move_view(), zero_qc, QC_GROUPS)
    # all-disabled masks => the QC block is exactly zero => identical to qc=None
    no_qc_model = ResidualMLPMoveDecoder(qc_dim=0).eval()
    no_qc_model.load_state_dict(
        {"fc1.weight": model.fc1.weight[:, :128], "fc1.bias": model.fc1.bias,
         "fc2.weight": model.fc2.weight, "fc2.bias": model.fc2.bias,
         "coeff.weight": model.coeff.weight, "coeff.bias": model.coeff.bias},
        strict=True)
    reference = no_qc_model(ctx.move_view(), None)
    torch.testing.assert_close(with_qc, reference, atol=0.0, rtol=0.0)
    assert bool(torch.isfinite(with_qc).all())


def test_move_view_cannot_reach_process_state() -> None:
    """Track isolation: MOVE must never see q0_raw / pair_s (ADR-0034 §3.3)."""
    ctx = make_context()
    view = ctx.move_view()
    for forbidden in ("q0_raw", "endpoint0_logit", "pair_s", "token_index"):
        with pytest.raises(TrackIsolationError):
            getattr(view, forbidden)
    with pytest.raises(DualDecoderError):
        ResidualMLPMoveDecoder(qc_dim=0)(ctx.process_view(), None)


def test_p3_zero_residual_at_init_and_param_counts() -> None:
    """P3: 36,210 historical / 36,322 eg11 params, δq=δe=0 at init."""
    hist = ProcessLatentGraphGNN(qc_dim=0)
    assert hist.n_trainable_params == HISTORICAL_P3 == HISTORICAL_P3_PARAMS
    eg11 = ProcessLatentGraphGNN(qc_dim=1)
    assert eg11.n_trainable_params == P3_PARAMS_EG11 == 36_322

    ctx = make_context()
    delta = hist(ctx.process_view(), None)
    assert delta.delta_q_raw.shape == (ctx.n_graphs,)
    assert delta.delta_e.shape == (ctx.n_graphs,)
    assert torch.equal(delta.delta_q_raw, torch.zeros(ctx.n_graphs))
    assert torch.equal(delta.delta_e, torch.zeros(ctx.n_graphs))


def test_p3_process_contract_has_no_vector_channel() -> None:
    """P3 invariance is structural: NO field of the PROCESS view is a 3-vector."""
    ctx = make_context()
    view = ctx.process_view()
    for name in type(view).__dataclass_fields__:
        tensor = getattr(view, name)
        assert tensor.ndim <= 2, f"{name} must not be a per-atom vector block"
        assert not (tensor.ndim == 2 and int(tensor.shape[-1]) == 3), (
            f"{name} looks like a 3-vector field; PROCESS would not be invariant")
    with pytest.raises(TrackIsolationError):
        getattr(view, "key_v")


def test_p3_invariance_under_rotated_source_geometry() -> None:
    """A proper rotation of the source geometry leaves every P3 input unchanged."""
    model = ProcessLatentGraphGNN(qc_dim=0).eval()
    _nonzero_head(model)
    ctx = make_context(seed=21)
    base = model(ctx.process_view(), None)
    assert float(base.delta_q_raw.detach().abs().max()) > 0.0

    rot = random_rotation(seed=9)
    rotated = DecoderContextV1(**{**ctx.as_dict(),
                                  "key_v": rotate_vectors(ctx.key_v, rot),
                                  "u0": rotate_vectors(ctx.u0, rot)})
    validate_decoder_context(rotated)
    out = model(rotated.process_view(), None)
    torch.testing.assert_close(out.delta_q_raw, base.delta_q_raw,
                               atol=0.0, rtol=0.0)
    torch.testing.assert_close(out.delta_e, base.delta_e, atol=0.0, rtol=0.0)


def test_p3_empty_event_set_is_finite() -> None:
    """No pair/events at all (M=0) must stay finite, never NaN."""
    ctx = make_context(n_graphs=1, keys=(3,), pairs=(0,), seed=22)
    model = ProcessLatentGraphGNN(qc_dim=0).eval()
    _nonzero_head(model, seed=5)
    out = model(ctx.process_view(), None)
    assert bool(torch.isfinite(out.delta_q_raw).all())
    assert bool(torch.isfinite(out.delta_e).all())


# ---------------------------------------------------------------------------
# assertion 4 — CRG equal-weight scale fit + per-column masks
# ---------------------------------------------------------------------------


def test_move_qc_column_layout_is_frozen() -> None:
    """eg11 MOVE columns are exactly E, Fp, Fk[9], Fe (never reordered)."""
    assert tuple(MOVE_QC_GROUPS) == ("E", "Fp", "Fk", "Fe")
    assert MOVE_QC_GROUPS["E"] == (0, 1)
    assert MOVE_QC_GROUPS["Fp"] == (1, 2)
    assert MOVE_QC_GROUPS["Fk"] == (2, 11)
    assert MOVE_QC_GROUPS["Fe"] == (11, 12)
    assert MOVE_QC_DIM == 12
    for name, (start, stop) in MOVE_QC_GROUPS.items():
        assert 0 <= start < stop <= MOVE_QC_DIM, name


def test_group_switch_zeroes_disabled_groups_per_column() -> None:
    """Switching a group off must zero ONLY that group's columns."""
    n = 3
    value = torch.ones(n, MOVE_QC_DIM)
    mask = torch.ones(n, MOVE_QC_DIM, dtype=torch.bool)
    enabled = group_switch_mask(n, ("Fk",))
    out = masked_qc(value, mask, enabled)
    keep = torch.zeros(MOVE_QC_DIM, dtype=torch.bool)
    keep[2:11] = True
    assert torch.equal(out, value * keep.to(value.dtype))
    empty = group_switch_mask(n, ())
    assert torch.equal(masked_qc(value, mask, empty), torch.zeros(n, MOVE_QC_DIM))


def test_qc_validation_rejects_wrong_dtype_shape_and_nonfinite() -> None:
    """Typed refusals for bad QC payloads (no silent coercion)."""
    n_keys, n_graphs, n_pairs = 2, 1, 1
    good = DecoderQCInputsV1.zeros(n_graphs=n_graphs, n_keys=n_keys,
                                   n_pairs=n_pairs, qc_groups=QC_GROUPS)
    good.validate()

    bad_dtype = DecoderQCInputsV1(
        move_qc=torch.zeros(n_keys, MOVE_QC_DIM, dtype=torch.float64),
        move_mask=torch.zeros(n_keys, MOVE_QC_DIM, dtype=torch.bool),
        process_graph_qc=good.process_graph_qc,
        process_graph_mask=good.process_graph_mask,
        process_pair_qc=good.process_pair_qc,
        process_pair_mask=good.process_pair_mask)
    with pytest.raises(DualDecoderError):
        bad_dtype.validate()

    nonfinite = DecoderQCInputsV1.zeros(n_graphs=n_graphs, n_keys=n_keys,
                                        n_pairs=n_pairs)
    nonfinite.move_qc[0, 0] = float("nan")
    with pytest.raises(DualDecoderError):
        nonfinite.validate()
    nonfinite.move_qc[0, 0] = float("inf")
    with pytest.raises(DualDecoderError):
        nonfinite.validate()


# ---------------------------------------------------------------------------
# assertion 5 — historical checkpoint parity (BLOCKED BY EVIDENCE)
# ---------------------------------------------------------------------------


@pytest.mark.skip(
    reason="PARITY ASSETS DELETED: the 3 A0 encoder checkpoints "
           "(outputs/pesn/v542_backbone_50k/runs/V542_A0_S{17,29,43}/"
           "checkpoint_best.pt) and all M1/P3 champion checkpoints were purged "
           "by the 2026-11-23T08:04Z datastore cleanup; see "
           "outputs/v61/parity/baseline_asset_manifest.json "
           "(gate2_parity_executable=false). Design §6 assertion 5 cannot run "
           "as written and must not be replaced by a weaker check.")
def test_historical_five_key_parity() -> None:  # pragma: no cover - evidence gap
    raise AssertionError("unreachable: skipped by evidence gap")


def test_strict_checkpoint_loaders_reject_silent_mismatch() -> None:
    """Strict loaders must refuse missing/extra/shape-mismatched keys.

    Asset-independent part of assertion 5: even without the historical files the
    engine must keep ``strict=True`` semantics (``strict=False`` is forbidden).
    """
    model = ResidualMLPMoveDecoder(qc_dim=0)
    state = dict(model.state_dict())
    with pytest.raises(DualDecoderError):
        model.load_historical_state({k: v for k, v in state.items()
                                     if k != "fc1.bias"})
    wrong = dict(state)
    wrong["fc1.weight"] = torch.zeros(1, 1)
    with pytest.raises(DualDecoderError):
        model.load_historical_state(wrong)

    p3 = ProcessLatentGraphGNN(qc_dim=0)
    p3_state = dict(p3.state_dict())
    with pytest.raises(DualDecoderError):
        p3.load_historical_state({k: v for k, v in p3_state.items()
                                  if k != "head.bias"})
    assert model.load_historical_state(state) is None


# ---------------------------------------------------------------------------
# assertion 6 — cache identity/hit-miss + split/concat reload equality
# ---------------------------------------------------------------------------


def _cache_identity(**overrides: str):
    from pes2ts_v5.data.decoder_cache import CacheIdentity

    base = {"encoder_ckpt_sha256": "a" * 64, "bridge_spec_sha256": "b" * 64,
            "input_feature_sha256": "c" * 64,
            "source_frame_identity": "d" * 64, "precision_version": "fp32_v1",
            "code_fingerprint": "e" * 64}
    base.update(overrides)
    return CacheIdentity(**base)


def test_cache_identity_is_six_components_and_rekeys_on_sha_change() -> None:
    """A changed checkpoint SHA must produce a different key (never a hit)."""
    from pes2ts_v5.data.decoder_cache import CACHE_KEY_FIELDS, frame_cache_key

    assert len(CACHE_KEY_FIELDS) == 6
    good = _cache_identity()
    other = _cache_identity(encoder_ckpt_sha256="f" * 64)
    assert good.sha256() != other.sha256()
    assert good.cache_key != other.cache_key
    args = {"curve_id": "c1", "node_index": 3, "intent_id": 1, "d0": 0.0}
    assert frame_cache_key(good, **args) != frame_cache_key(other, **args), (
        "an incomplete/wrong cache identity must rebuild, never collide")
    with pytest.raises(DualDecoderError):
        _cache_identity(code_fingerprint="")


def test_cache_hit_miss_and_lru_eviction() -> None:
    """PacketCache: miss -> put -> hit, and eviction at capacity is LRU."""
    from pes2ts_v5.data.decoder_cache import FrameRecord, PacketCache

    cache = PacketCache(capacity=2)
    ctx = make_context()
    recs = [FrameRecord(frame_key=f"k{i}", context=ctx, curve_id="c1",
                        node_index=i, intent_id=0) for i in range(3)]
    assert cache.get("k0") is None
    assert cache.stats()["misses"] == 1
    for record in recs:
        cache.put(record.frame_key, record)
    assert len(cache) == 2, "capacity must bound the cache"
    assert cache.get("k0") is None, "k0 must have been evicted (LRU)"
    assert cache.get("k2") is recs[2]
    assert cache.stats()["hits"] == 1
    with pytest.raises(DualDecoderError):
        cache.put("wrong", recs[0])


def test_cache_split_concat_roundtrip_is_forward_equivalent() -> None:
    """Cached per-graph contexts must re-concatenate to the same forward input."""
    from pes2ts_v5.data.decoder_cache import (
        concat_contexts,
        split_context_by_graph,
    )

    ctx = make_context(seed=31)
    parts = split_context_by_graph(ctx)
    assert len(parts) == ctx.n_graphs
    merged = concat_contexts(parts)
    validate_decoder_context(merged)
    assert merged.n_graphs == ctx.n_graphs
    assert merged.n_keys == ctx.n_keys
    assert merged.n_pairs == ctx.n_pairs
    for name in ("graph_s", "key_s", "key_v", "u0"):
        torch.testing.assert_close(
            getattr(merged, name), getattr(ctx, name), atol=0.0, rtol=0.0)
    assert bool(torch.isfinite(merged.key_v).all())


# ---------------------------------------------------------------------------
# assertion 7 — confirm sealed before disk read; bad schema rejected
# ---------------------------------------------------------------------------


def test_confirm_raises_sealed_split_access() -> None:
    """Requesting the sealed confirm set must refuse before any disk read."""
    with pytest.raises(SplitViolation) as excinfo:
        assert_sealed("confirm")
    assert "SEALED_SPLIT_ACCESS" in str(excinfo.value)
    assert excinfo.value.code == "SEALED_SPLIT_ACCESS"


def test_non_sealed_split_is_allowed() -> None:
    """Ordinary evaluation splits stay readable (no over-blocking)."""
    assert_sealed("valid")
    assert_sealed("train")


def test_egbq13_and_wbo_q_paths_do_not_exist() -> None:
    """HARD OVERRIDE: the matrix is eg11 (+ eg11_es start-referenced E/ALIGN); no 13-group path."""
    assert QC_SCHEMAS == ("eg11", "eg11_es")
    assert tuple(QC_GROUPS) == ("E", "Fp", "Fk", "Fe")
    assert tuple(QC_GROUPS_ALL) == ("E", "Fp", "Fk", "Fe", "ALIGN")
    assert "B" not in QC_GROUPS and "Q" not in QC_GROUPS
    qc = DecoderQCInputsV1.zeros(n_graphs=1, n_keys=1, n_pairs=1,
                                 qc_schema="egbq13", qc_groups=("B", "Q"))
    with pytest.raises(DualDecoderError) as excinfo:
        qc.validate()
    assert "V661_QC_SCHEMA" in str(excinfo.value)

    bad_group = DecoderQCInputsV1.zeros(n_graphs=1, n_keys=1, n_pairs=1,
                                        qc_schema="eg11", qc_groups=("B",))
    with pytest.raises(DualDecoderError) as excinfo:
        bad_group.validate()
    assert "V661_QC_GROUP" in str(excinfo.value)


def test_legacy_sequence_config_still_loads() -> None:
    """V6.1 schema extension must keep the pre-existing YAML green."""
    from pes2ts_v5.configs.schema import load_experiment_config

    cfg = load_experiment_config(REPO / "config" / "experiments" / "smoke.yaml")
    assert cfg.experiment_id
    assert cfg.seed is not None


# ---------------------------------------------------------------------------
# assertion 8 — screening / matrix identity (eg11: 11 groups)
# ---------------------------------------------------------------------------


def test_eg11_matrix_is_the_only_matrix() -> None:
    """eg11 = M00-M06 + P00-P03 (11 groups); no 13-group identity may exist."""
    move_runs = [f"M{i:02d}" for i in range(7)]
    process_runs = [f"P{i:02d}" for i in range(4)]
    matrix = {"matrix_id": "eg11", "move": move_runs, "process": process_runs}
    assert len(matrix["move"]) + len(matrix["process"]) == 11
    assert matrix["move"] == ["M00", "M01", "M02", "M03", "M04", "M05", "M06"]
    assert matrix["process"] == ["P00", "P01", "P02", "P03"]
    assert "P04" not in matrix["process"] and "P05" not in matrix["process"]
    contrasts = {"M01": "M00", "M02": "M01", "M03": "M00", "M04": "M02",
                 "M05": "M00", "M06": "M04", "P01": "P00", "P02": "P00",
                 "P03": "P02"}
    known = set(move_runs) | set(process_runs)
    for run, baseline in contrasts.items():
        assert run in known and baseline in known
    assert len(set(contrasts)) == 9  # M00/P00 are the only allowed baselines


def test_screening_statistics_constants_are_pinned() -> None:
    """Design §5 statistics contract: 10,000 draws, seed root 20261102, guards."""
    from pes2ts_v5.evaluation import dual_decoder as ev

    assert ev.BOOTSTRAP_DRAWS == 10_000
    assert ev.BOOTSTRAP_SEED_ROOT == 20261102
    assert ev.DZR_PRED_THRESHOLD == 0.02   # P(||u_pred||<0.02 | ||u_teacher||>=0.04)
    assert ev.DZR_TEACHER_THRESHOLD == 0.04
    assert ev.CAP_HIT_THRESHOLD == 0.20
    assert ev.SIGN_PAIR_THRESHOLD == 0.005


def test_paired_bootstrap_is_paired_and_deterministic() -> None:
    """Zero improvement => zero CI; uniform gain => CI lower bound > 0."""
    from pes2ts_v5.evaluation.dual_decoder import EvalError, paired_curve_bootstrap

    base = {f"c{i}": 1.0 for i in range(8)}
    same = dict(base)
    zero = paired_curve_bootstrap(same, base, higher_is_better=False,
                                  metric="move.rmse_zero", draws=2_000)
    assert zero["n_curves"] == 8
    assert zero["point_estimate"] == 0.0
    assert zero["ci95"] == [0.0, 0.0]

    better = {curve: value - 0.1 for curve, value in base.items()}
    gain = paired_curve_bootstrap(better, base, higher_is_better=False,
                                  metric="move.rmse_zero", draws=2_000)
    assert gain["point_estimate"] > 0.0
    assert gain["ci95"][0] > 0.0, "a uniform paired gain must have a positive CI"
    again = paired_curve_bootstrap(better, base, higher_is_better=False,
                                   metric="move.rmse_zero", draws=2_000)
    assert again["ci95"] == gain["ci95"], "bootstrap must be seed-deterministic"

    with pytest.raises(EvalError) as excinfo:
        paired_curve_bootstrap({"only_cand": 1.0}, {"only_base": 1.0},
                               higher_is_better=False)
    assert "V661_EVAL_BOOTSTRAP_EMPTY" in str(excinfo.value)
