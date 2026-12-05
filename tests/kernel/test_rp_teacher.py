"""Wave 1-B teacher tests: IRC curve math, causal/global alignment, vector field,
curve metrics and the frozen ``teacher_at_step`` / ``score_trajectory`` signatures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pes2ts_core.contracts.rp_frozen import assert_frozen_signature
from pes2ts_core.evaluation.causal_alignment import (
    CausalAlignmentConfig,
    CausalAlignmentError,
    align_prefix,
    as_trajectory,
)
from pes2ts_core.evaluation.curve_metrics import (
    CURVE_SCORE_SCHEMA_VERSION,
    EPS,
    RPTeacherConfig,
    cosine_weighted,
    flow_error,
    score_trajectory,
    spectator_error,
    teacher_at_step,
    terminal_reward,
)
from pes2ts_core.evaluation.global_alignment import GlobalAlignmentConfig, align_trajectory
from pes2ts_core.evaluation.irc_curve import (
    IRCCurve,
    IRCCurveBundle,
    IRCCurveError,
    atomic_masses,
    rigid_transform,
)
from pes2ts_core.evaluation.vector_field import VectorFieldError, teacher_field

Z4 = (6, 6, 8, 1)
MASK3 = np.array([True, True, True, False])
CAUSAL = CausalAlignmentConfig()
GLOBAL = GlobalAlignmentConfig()


def _line_curve(n: int = 11, step: float = 0.05) -> IRCCurve:
    """Straight, uniform-segment path: atom 0 slides along +x, atom 1 stays (bond shrinks)."""
    frames = np.zeros((n, 4, 3))
    frames[:, 0, 0] = np.arange(n) * step
    frames[:, 1, 0] = 1.0
    frames[:, 2] = (0.0, 1.0, 0.0)
    frames[:, 3] = (0.0, 0.0, 2.0)
    return IRCCurve.from_frames(frames, Z4)


def _bent_curve(seed: int = 0, n: int = 12) -> IRCCurve:
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(scale=0.1, size=(n, 3, 3)), axis=0)
    frames = np.zeros((n, 4, 3))
    frames[:, :3] = walk + np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    frames[:, 3] = (0.0, 0.0, 2.0)
    return IRCCurve.from_frames(frames, Z4)


def _bundle(curve: IRCCurve) -> IRCCurveBundle:
    return IRCCurveBundle.of(curve, "RXN_0000000001::side_a", "B3LYP-D3/TZVP")


def _traj(curve: IRCCurve, stops: list[float], mask=MASK3, noise: float = 0.0, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    xyz = np.stack([curve.interpolate(u) + rng.normal(scale=noise, size=(curve.n_atoms, 3))
                    for u in stops])
    return {"xyz": xyz, "active_mask": mask, "atomic_numbers": curve.atomic_numbers}


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


# -- IRC curve -----------------------------------------------------------------


def test_arc_length_hand_calc_with_masses():
    # atom 0 (C, 12.011) moves 1.0 A then 2.0 A; atom 1 (O, 15.999) moves 3.0 A then stays.
    frames = np.zeros((3, 2, 3))
    frames[1, 0, 0] = 1.0
    frames[1, 1, 1] = 3.0
    frames[2, 0, 0] = 3.0
    frames[2, 1, 1] = 3.0
    curve = IRCCurve.from_frames(frames, (6, 8))
    l0 = np.sqrt(12.011 * 1.0 + 15.999 * 9.0)
    l1 = np.sqrt(12.011 * 4.0)
    assert curve.arc_length == pytest.approx(l0 + l1, abs=1e-12)
    assert curve.s == pytest.approx(np.array([0.0, l0 / (l0 + l1), 1.0]), abs=1e-12)
    assert curve.cartesian_arc_length == pytest.approx(np.sqrt(10.0) + 2.0, abs=1e-12)
    assert atomic_masses((6, 99)) == pytest.approx([12.011, 198.0])


def test_resampling_invariance_and_reverse():
    base = _line_curve(6, 0.1)
    for n in (11, 21, 41):  # nodes fall on the same polyline
        res = base.resample(n)
        assert res.arc_length == pytest.approx(base.arc_length, abs=1e-10)
        assert res.cartesian_arc_length == pytest.approx(base.cartesian_arc_length, abs=1e-10)
        for u in (0.0, 0.13, 0.5, 0.77, 1.0):
            assert res.interpolate(u) == pytest.approx(base.interpolate(u), abs=1e-10)
            assert res.tangent(u) == pytest.approx(base.tangent(u), abs=1e-6)
    rev = base.reversed()
    assert rev.arc_length == pytest.approx(base.arc_length)
    assert rev.s == pytest.approx(1.0 - base.s[::-1])
    assert rev.reversed().frames == pytest.approx(base.frames)
    assert rev.interpolate(1.0) == pytest.approx(base.frames[0])
    bent = _bent_curve()
    assert bent.resample(23).arc_length <= bent.arc_length + 1e-12  # chord shortening only


def test_interpolation_clamp_and_errors(tmp_path):
    curve = _line_curve(5)
    assert np.array_equal(curve.interpolate(-0.7), curve.frames[0])
    assert np.array_equal(curve.interpolate(1.5), curve.frames[-1])
    for k in range(curve.n_frames):
        assert curve.interpolate(curve.s[k]) == pytest.approx(curve.frames[k])
    mid = curve.interpolate(0.5 * (curve.s[1] + curve.s[2]))
    assert mid == pytest.approx(0.5 * (curve.frames[1] + curve.frames[2]))
    assert curve.tangent(0.0) == pytest.approx(curve.tangent(0.25))  # straight, uniform path
    with pytest.raises(IRCCurveError) as exc:
        IRCCurve.from_frames(np.zeros((1, 2, 3)), (6, 6))
    assert exc.value.code == "CURVE_SHAPE"
    with pytest.raises(IRCCurveError):
        IRCCurve(curve.frames, Z4, np.full(curve.n_frames, 0.5))
    with pytest.raises(IRCCurveError) as exc:
        IRCCurveBundle(curve, "id", "m", "short")
    assert exc.value.code == "BUNDLE_SHA_INVALID"
    path = tmp_path / "curve.npz"  # npz round trip keeps the content sha
    curve.save(path)
    assert IRCCurve.load(path).content_sha256 == curve.content_sha256
    assert _bundle(curve).atom_order_sha256 == _bundle(curve.resample(9)).atom_order_sha256


def test_rigid_transform_maps_onto_target():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, 3))
    rot = _random_rotation(rng)
    y = (rot @ x.T).T + np.array([0.3, -0.2, 1.0])
    r, t = rigid_transform(x, y)
    assert (r @ x.T).T + t == pytest.approx(y, abs=1e-10)
    r2, _ = rigid_transform(x[:2], y[:2])  # collinear / two-point input: proper rotation
    assert np.linalg.det(r2) == pytest.approx(1.0)
    r3, t3 = rigid_transform(np.zeros((3, 3)), np.ones((3, 3)) * 2.0)
    assert np.array_equal(r3, np.eye(3)) and np.array_equal(t3, np.full(3, 2.0))


# -- vector field --------------------------------------------------------------


def test_kappa_decomposition_and_cap():
    curve = _bent_curve()
    xyz = curve.interpolate(0.3)
    xyz[0] += (0.02, 0.03, 0.0)  # internal distortion of the active core
    f0 = teacher_field(curve, 0.3, xyz, MASK3, kappa=0.0)
    f5 = teacher_field(curve, 0.3, xyz, MASK3, kappa=0.5)
    f1 = teacher_field(curve, 0.3, xyz, MASK3, kappa=1.0)
    assert np.linalg.norm(f5.v_perp[MASK3]) > 1e-3
    assert f0.target_displacement == pytest.approx(f0.v_parallel)
    assert f1.target_displacement == pytest.approx(f1.v_parallel + f1.v_perp)
    assert f5.target_displacement == pytest.approx(0.5 * (f0.target_displacement + f1.target_displacement))
    assert f5.target_displacement == pytest.approx(f5.v_parallel + 0.5 * f5.v_perp)
    for f in (f0, f5, f1):
        assert np.all(f.target_displacement[~MASK3] == 0.0)
        assert np.all(f.target_active_action[~MASK3] == 0.0)
        assert np.abs(f.target_active_action).max() <= 0.20 + 1e-15
    big_xyz = xyz.copy()
    big_xyz[0, 2] += 5.0  # huge internal distortion: uncapped target large, capped target bounded
    big = teacher_field(curve, 0.3, big_xyz, MASK3, kappa=1.0)
    assert np.abs(big.target_displacement).max() > 0.20
    assert np.abs(big.target_active_action).max() <= 0.20 + 1e-15


def test_distortion_correction_and_tangential_slide():
    curve = _bent_curve()
    on = curve.interpolate(0.3)
    distorted = on.copy()
    distorted[0, 1] += 0.05  # atom 0 pushed off the path
    f = teacher_field(curve, 0.3, distorted, MASK3, kappa=1.0)
    assert f.v_perp[0, 1] < -0.02            # correction pulls atom 0 back
    assert f.s_projected == pytest.approx(0.3, abs=0.02)
    fixed = curve.project(distorted + f.v_perp, MASK3)[1]
    assert fixed < curve.project(distorted, MASK3)[1]
    # sliding along the path: the projection follows, no lateral term, tangential push remains
    line = _line_curve()
    slid = line.interpolate(0.5)
    g = teacher_field(line, 0.4, slid, MASK3, kappa=1.0, projection_window=0.2)
    assert g.s_projected == pytest.approx(0.5, abs=1e-3)
    assert np.linalg.norm(g.v_perp[MASK3]) == pytest.approx(0.0, abs=1e-8)
    assert g.v_parallel[0] == pytest.approx((line.interpolate(0.42) - line.interpolate(0.4))[0], abs=1e-12)
    assert g.v_parallel[1] == pytest.approx(np.zeros(3), abs=1e-12)
    assert f.rotation.shape == (3, 3) and np.linalg.det(f.rotation) == pytest.approx(1.0)


def test_translation_invariance_and_rotation_equivariance_100_seeds():
    curve = _bent_curve(seed=5)
    xyz = curve.interpolate(0.35)
    xyz[2] += (0.02, -0.03, 0.01)
    reference = teacher_field(curve, 0.35, xyz, MASK3, kappa=0.5)
    for seed in range(100):
        rng = np.random.default_rng(seed)
        rot = _random_rotation(rng)
        shift = rng.normal(scale=3.0, size=3)
        moved = teacher_field(curve, 0.35, (rot @ xyz.T).T + shift, MASK3, kappa=0.5)
        assert moved.target_displacement == pytest.approx((rot @ reference.target_displacement.T).T,
                                                          abs=1e-8)
        assert moved.s_projected == pytest.approx(reference.s_projected, abs=1e-9)
        assert moved.rotation == pytest.approx(rot @ reference.rotation, abs=1e-8)
    pure = teacher_field(curve, 0.35, xyz + 7.0, MASK3, kappa=0.5)  # translation invariant
    assert pure.target_displacement == pytest.approx(reference.target_displacement, abs=1e-10)
    assert pure.target_active_action == pytest.approx(reference.target_active_action, abs=1e-10)


def test_vector_field_guards():
    curve = _line_curve()
    with pytest.raises(VectorFieldError) as exc:
        teacher_field(curve, 0.2, np.zeros((3, 3)), MASK3)
    assert exc.value.code == "SHAPE"
    with pytest.raises(VectorFieldError) as exc:
        teacher_field(curve, 0.2, curve.frames[0], np.zeros(4, dtype=bool))
    assert exc.value.code == "INPUT_INVALID"
    with pytest.raises(VectorFieldError) as exc:
        teacher_field(curve, 0.2, curve.frames[0], MASK3, kappa=-1.0)
    assert exc.value.code == "CONFIG_INVALID"
    # zero tangent: duplicate frames -> s uniform, tangent 0 -> no tangential term
    dup = IRCCurve.from_frames(np.repeat(curve.frames[:1], 4, axis=0), Z4)
    assert np.all(dup.tangent(0.5) == 0.0)
    distorted = curve.frames[0].copy()
    distorted[0, 1] += 0.1
    f = teacher_field(dup, 0.5, distorted, MASK3, kappa=0.5)
    assert np.all(f.v_parallel == 0.0)
    assert f.v_perp[0, 1] < 0.0
    assert f.target_displacement == pytest.approx(0.5 * f.v_perp)


# -- causal alignment ----------------------------------------------------------


def test_causal_prefix_is_monotone_windowed_and_jump_limited():
    curve = _line_curve(21, 0.05)
    traj = _traj(curve, [0.0, 0.0, 0.2, 0.5, 0.5, 0.25, 0.9])["xyz"]
    align = align_prefix(curve, traj, CausalAlignmentConfig(window=0.05, jump=0.02, backtrack=0.02))
    assert align.progress[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(align.progress) >= -1e-12)
    assert np.all(np.diff(align.progress_signed) <= 0.02 + 1e-6)
    assert np.all(np.diff(align.progress_signed) >= -0.02 - 1e-6)
    assert align.progress[-1] == pytest.approx(5 * 0.02, abs=1e-6)  # capped advance
    assert align.progress_signed[1] == pytest.approx(0.0, abs=1e-6)
    slow = align_prefix(curve, _traj(curve, [0.0, 0.01, 0.02])["xyz"],
                        CausalAlignmentConfig(window=0.05, jump=0.02, backtrack=0.02))
    assert slow.progress_signed == pytest.approx([0.0, 0.01, 0.02], abs=1e-6)
    assert slow.increments[1] == pytest.approx(0.01, abs=1e-6)
    with pytest.raises(CausalAlignmentError) as exc:
        CausalAlignmentConfig(window=0.01, jump=0.5)
    assert exc.value.code == "CONFIG_INVALID"
    with pytest.raises(CausalAlignmentError) as exc:
        as_trajectory(np.zeros((2, 3)))
    assert exc.value.code == "TRAJECTORY_SHAPE"


def test_future_frame_perturbation_invariance_is_bit_identical():
    curve = _bent_curve(seed=2)
    rng = np.random.default_rng(11)
    prefix = _traj(curve, list(np.linspace(0.0, 0.7, 9)), noise=0.01)["xyz"]
    for t in range(1, 9):
        # frames after t are perturbed arbitrarily in the full trajectories; the
        # prefix handed to the teacher is the shared frames 0..t
        future_a = rng.normal(scale=50.0, size=(9 - t, 4, 3))
        future_b = rng.normal(scale=50.0, size=(9 - t, 4, 3))
        full_a = {"xyz": np.concatenate([prefix[:t], future_a]), "active_mask": MASK3}
        full_b = {"xyz": np.concatenate([prefix[:t], future_b]), "active_mask": MASK3}
        rec_a = teacher_at_step(_bundle(curve), {**full_a, "xyz": full_a["xyz"][:t]},
                                alignment=CAUSAL).to_payload()
        rec_b = teacher_at_step(_bundle(curve), {**full_b, "xyz": full_b["xyz"][:t]},
                                alignment=CAUSAL).to_payload()
        assert rec_a == rec_b, t
        assert rec_a["terminal_reward"] is None and rec_a["global_aligned_progress"] is None
        assert rec_a["teacher_version"] == "rp_teacher_v2"
        assert rec_a["alignment_version"] == "causal_align_v1"
    # the causal anchors / step rewards of the first t frames never depend on later frames
    full_a = {"xyz": np.concatenate([prefix, rng.normal(scale=50.0, size=(5, 4, 3))]), "active_mask": MASK3}
    full_b = {"xyz": np.concatenate([prefix, rng.normal(scale=50.0, size=(5, 4, 3))]), "active_mask": MASK3}
    a = align_prefix(curve, full_a)
    b = align_prefix(curve, full_b)
    assert np.array_equal(a.progress_signed[:9], b.progress_signed[:9])
    steps_a = score_trajectory(full_a, _bundle(curve), alignment=GLOBAL)["steps"]
    steps_b = score_trajectory(full_b, _bundle(curve), alignment=GLOBAL)["steps"]
    assert steps_a[:8] == steps_b[:8]


# -- global alignment ----------------------------------------------------------


def test_global_alignment_stagnation_backtrack_early_stop():
    curve = _line_curve(21, 0.05)
    # early stop: walks to s = 0.6 and stops
    g = align_trajectory(curve, _traj(curve, [0.0, 0.2, 0.4, 0.6]), GLOBAL)
    assert g.coverage == pytest.approx(0.6, abs=0.02)
    assert np.all(np.diff(g.progress) >= 0.0)
    assert g.backtracking_distance == pytest.approx(0.0, abs=1e-9)
    # stagnation: repeated identical frames
    stag = {"xyz": np.repeat(curve.interpolate(0.3)[None], 6, axis=0), "active_mask": MASK3}
    g2 = align_trajectory(curve, stag, GLOBAL)
    assert np.all(g2.progress == g2.progress[0]) and g2.coverage == pytest.approx(0.3, abs=0.02)
    assert g2.rmsd.max() < 1e-6
    # backtrack: forward to 0.6 then back to 0.2 (monotone DP stays, free anchors retreat)
    g3 = align_trajectory(curve, _traj(curve, [0.0, 0.3, 0.6, 0.4, 0.2]), GLOBAL)
    assert np.all(np.diff(g3.progress) >= 0.0)
    assert g3.coverage == pytest.approx(0.6, abs=0.02)
    assert g3.backtracking_distance == pytest.approx(0.4, abs=0.03)
    # single frame: coverage = anchor, no backtrack
    g4 = align_trajectory(curve, _traj(curve, [0.45]), GLOBAL)
    assert g4.coverage == pytest.approx(0.45, abs=0.02) and g4.backtracking_distance == 0.0


# -- metrics: hand calculations --------------------------------------------------


def test_metrics_hand_calc_on_straight_curve():
    curve = _line_curve()  # L = 0.5 A along +x, s linear in the atom-0 slide
    assert curve.cartesian_arc_length == pytest.approx(0.5)
    start = curve.frames[0].copy()
    step = start.copy()
    step[0, 0] += 0.02            # core atom 0 advances 0.02 A along the path
    step[3, 1] += 0.03            # spectator (atom 3) drifts 0.03 A
    traj = {"xyz": np.stack([start, step]), "active_mask": MASK3, "atomic_numbers": Z4}
    rec = teacher_at_step(_bundle(curve), traj, alignment=CAUSAL)
    assert rec.direction_score == pytest.approx(1.0, abs=1e-6)
    # v* = R*(0.02) - R*(0): atom 0 slides 0.01 A; atoms 1-3 zero; K = 3 active atoms
    assert rec.target_displacement == pytest.approx(np.array([[0.01, 0, 0], [0, 0, 0], [0, 0, 0],
                                                              [0, 0, 0]]), abs=1e-6)
    assert rec.flow_error == pytest.approx((0.02 - 0.01) ** 2 / (3 * 0.08 ** 2), abs=1e-6)
    assert rec.spectator_error == pytest.approx(0.03 ** 2 / (1 * 0.08 ** 2), abs=1e-6)
    assert rec.reward_direction == pytest.approx(min(0.02, 0.08) / 0.08, abs=1e-6)   # monitor (l_max normalised)
    assert rec.reward_progress == pytest.approx(0.02, abs=1e-6)   # jump-limited anchor
    assert rec.reward_cost == pytest.approx(1.0 / 6.0) and rec.reward_failure == 0.0
    assert rec.reward_perp == pytest.approx(0.0, abs=1e-9) and rec.d_path == pytest.approx(0.0, abs=1e-6)
    cfg = RPTeacherConfig()
    assert rec.reward_total == pytest.approx(cfg.w_progress * 0.02 - cfg.c_step, abs=1e-5)   # on-path step
    assert rec.reference_arc_length == pytest.approx(curve.arc_length)
    assert rec.causal_progress == pytest.approx(0.02, abs=1e-6)
    assert rec.reference_access_log_ref is None
    score = score_trajectory(traj, _bundle(curve), alignment=GLOBAL)
    assert score["schema_version"] == CURVE_SCORE_SCHEMA_VERSION
    assert score["n_steps"] == 1
    assert score["direction_score"] == pytest.approx(1.0, abs=1e-6)
    assert score["flow_error"] == pytest.approx(0.01 ** 2 / (3 * 0.08 ** 2), abs=1e-6)
    assert score["spectator_error"] == pytest.approx(0.140625, abs=1e-6)
    assert score["coverage"] == pytest.approx(0.04, abs=0.01)
    assert score["backtracking_distance"] == pytest.approx(0.0, abs=1e-9)
    cov = score["coverage"]
    assert score["terminal_score_monitor"] == pytest.approx(cov - 0.5 * 0.01 ** 2 / (3 * 0.08 ** 2), abs=1e-6)
    assert score["reward_step_sum"] == pytest.approx(rec.reward_total, abs=1e-9)
    assert score["global_aligned_progress"] == pytest.approx([0.0, cov])
    assert score["config"]["w_direction"] == 0.0 and score["config"]["w_progress"] == 10.0


def test_s_dir_is_length_weighted():
    curve = _line_curve()
    a = curve.frames[0].copy()
    b = a.copy()
    b[0, 0] += 0.015            # along the path: cos = 1, l = 0.015
    c = b.copy()
    c[0, 0] -= 0.01             # atom 0 moves back (cos = -1), l = 0.01
    score = score_trajectory({"xyz": np.stack([a, b, c]), "active_mask": MASK3}, _bundle(curve),
                             alignment=GLOBAL)
    rows = score["steps"]
    assert rows[0]["step_length"] == pytest.approx(0.015)
    assert rows[0]["direction_score"] == pytest.approx(1.0, abs=1e-6)
    assert rows[1]["direction_score"] == pytest.approx(-1.0, abs=1e-6)
    expected = (rows[0]["step_length"] * 1.0 + rows[1]["step_length"] * -1.0) \
        / (rows[0]["step_length"] + rows[1]["step_length"] + EPS)
    assert score["direction_score"] == pytest.approx(expected, abs=1e-8)


def test_zero_denominators_and_degenerate_inputs():
    curve = _line_curve()
    zero = np.zeros((4, 3))
    assert cosine_weighted(zero, np.ones((4, 3)), np.ones(4)) == 0.0
    assert cosine_weighted(np.ones((4, 3)), zero, np.ones(4)) == 0.0
    assert flow_error(zero, zero, np.ones(4)) == 0.0
    assert flow_error(np.ones((4, 3)), zero, np.zeros(4)) == 0.0   # K = 0
    assert spectator_error(np.ones((4, 3)), np.zeros(4)) == 0.0
    # single frame trajectory: everything zero, no transition
    one = {"xyz": curve.interpolate(0.5)[None], "active_mask": MASK3, "atomic_numbers": Z4}
    rec = teacher_at_step(_bundle(curve), one, alignment=CAUSAL)
    assert rec.direction_score == rec.flow_error == rec.reward_total == 0.0
    assert rec.causal_progress == pytest.approx(0.5, abs=1e-6)
    score = score_trajectory(one, _bundle(curve), alignment=GLOBAL)
    assert score["n_steps"] == 0 and score["flow_error"] == 0.0 and score["reward_step_sum"] == 0.0
    assert score["coverage"] == pytest.approx(0.5, abs=0.01)
    # duplicate frames (zero displacement): direction 0, flow = ||a*||^2 / (K d0^2)
    dup = {"xyz": np.repeat(curve.interpolate(0.5)[None], 3, axis=0), "active_mask": MASK3}
    rec2 = teacher_at_step(_bundle(curve), dup, alignment=CAUSAL)
    assert rec2.direction_score == 0.0 and rec2.spectator_error == 0.0
    assert rec2.flow_error == pytest.approx(0.01 ** 2 / (3 * 0.08 ** 2), abs=1e-6)
    assert rec2.reward_progress == pytest.approx(0.0, abs=1e-5)
    # degenerate 2-atom collinear core, no spectator
    two = IRCCurve.from_frames(np.stack([np.zeros((2, 3)), np.ones((2, 3)) * 0.2,
                                         np.ones((2, 3)) * 0.5]), (1, 1))
    mask2 = np.array([True, True])
    f = teacher_field(two, 0.0, two.frames[0], mask2)
    assert f.target_displacement.shape == (2, 3) and np.all(np.isfinite(f.target_displacement))
    rec3 = teacher_at_step(_bundle(two), {"xyz": two.frames[:2], "active_mask": mask2}, alignment=CAUSAL)
    assert np.all(np.isfinite(rec3.to_payload()["target_displacement"]))
    assert spectator_error(np.ones((2, 3)), np.zeros(2)) == 0.0


def test_cost_and_failure_terms_from_trajectory_metadata():
    curve = _line_curve()
    traj = {"xyz": np.stack([curve.frames[0], curve.frames[1], curve.frames[2]]),
            "active_mask": MASK3, "step_cost": [1.0, 3.0], "step_status": ["CONVERGED", "SCF_FAIL"]}
    rec = teacher_at_step(_bundle(curve), traj, alignment=CAUSAL)
    # hard failures never carry the per-step soft penalty (the rollout adds the terminal abort term)
    assert rec.reward_cost == pytest.approx(3.0 / 6.0) and rec.reward_failure == pytest.approx(0.0)
    cfg = RPTeacherConfig()
    assert rec.reward_total == pytest.approx(cfg.w_progress * rec.reward_progress - cfg.c_step
                                             - cfg.w_perp * rec.reward_perp - cfg.w_path * rec.reward_path, abs=1e-9)
    traj_soft = {**traj, "step_status": ["MAXITER_SOFT", "MAXITER_SOFT"]}
    rec_soft = teacher_at_step(_bundle(curve), traj_soft, alignment=CAUSAL)
    assert rec_soft.reward_failure == pytest.approx(0.1)
    assert rec_soft.reward_total == pytest.approx(rec.reward_total - 0.1, abs=1e-9)
    assert terminal_reward("PHYSICAL_ABORT") == pytest.approx(-RPTeacherConfig().physical_abort_penalty)
    assert terminal_reward("BUDGET_STOP") == 0.0 and terminal_reward(None) == 0.0


def test_score_is_rigid_invariant_and_identity_is_checked():
    curve = _bent_curve(seed=7)
    traj = _traj(curve, [0.0, 0.1, 0.3, 0.45, 0.5, 0.7], noise=0.005, seed=3)
    base = score_trajectory(traj, _bundle(curve), alignment=GLOBAL)
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        rot = _random_rotation(rng)
        moved = {**traj, "xyz": (rot @ traj["xyz"].transpose(0, 2, 1)).transpose(0, 2, 1)
                 + rng.normal(scale=2.0, size=3)}
        other = score_trajectory(moved, _bundle(curve), alignment=GLOBAL)
        for key in ("direction_score", "flow_error", "spectator_error", "coverage",
                    "backtracking_distance", "terminal_score_monitor", "reward_step_sum"):
            assert other[key] == pytest.approx(base[key], abs=1e-8), (seed, key)
    wrong = {**traj, "atomic_numbers": (6, 6, 1, 8)}
    with pytest.raises(CausalAlignmentError) as exc:
        teacher_at_step(_bundle(curve), wrong, alignment=CAUSAL)
    assert exc.value.code == "ATOM_ORDER_MISMATCH"
    with pytest.raises(CausalAlignmentError) as exc:
        score_trajectory({"xyz": np.zeros((2, 3, 3))}, _bundle(curve), alignment=GLOBAL)
    assert exc.value.code == "ATOM_COUNT_MISMATCH"


def test_frozen_signatures_and_reward_defaults():
    assert_frozen_signature(teacher_at_step, "teacher_at_step")
    assert_frozen_signature(score_trajectory, "score_trajectory")
    cfg = RPTeacherConfig()
    assert (cfg.w_direction, cfg.w_progress, cfg.w_perp, cfg.w_path, cfg.path_cap) == (0.0, 10.0, 0.10, 0.05, 4.0)
    assert (cfg.w_terminal_coverage, cfg.w_terminal_flow, cfg.w_backtrack) == (1.0, 0.5, 0.5)
    assert (cfg.kappa, cfg.hs, cfg.d0, cfg.action_cap, cfg.maxiter_soft_penalty, cfg.c_step) == (
        0.5, 0.02, 0.08, 0.20, 0.1, 0.02)
    # frozen scales must equal the registry file derived from the train-split Frozen-BC transfers
    scales = json.loads((Path(__file__).resolve().parents[2] / "config" / "registry"
                         / "rp_reward_scales_v1.json").read_text(encoding="utf-8"))
    assert {k: getattr(cfg, k) for k in scales["frozen"]} == scales["frozen"]
    with pytest.raises(ValueError):
        RPTeacherConfig(w_direction=1.0)   # the independent direction reward cannot be re-enabled
    assert (CAUSAL.window, CAUSAL.jump, CAUSAL.backtrack) == (0.05, 0.02, 0.02)
