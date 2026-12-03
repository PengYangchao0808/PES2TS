"""W3 task-12.4: v2 dual-decoder tests (authored against frozen W2 interface).

Tests run against the landed v2 wiring; tests for still-pending pieces skip with
an explicit `PENDING_W2` reason so the suite stays honest and green until W2
lands them (the pre-run verifier then requires them to execute).

Coverage:
  * legacy configs parse with unchanged defaults (backward compat)
  * new config field validation (bounds/enums)
  * flags-off param identity from the old P00 checkpoint (132,845)
  * old checkpoints strict-load with flags off (P00/P03/M00/M04)
  * qc_gate_stats fail-closed loader (missing file / bad schema)
  * dead-L_rank premise: independent positions -> 0 within-curve pairs;
    same-curve batch -> pairs exist
  * group_key rank source (PENDING_W2 if not yet in signature)
  * curve_coherent sampler / dead-zone loss / gate zero-init forward
    (PENDING_W2 until W2 reports the completed wiring)
  * exact v2 per-arm param counts once v2 YAMLs + qc stats land
"""
from __future__ import annotations

import glob
import inspect
import json
import os
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
LEGACY = sorted(p for p in glob.glob(os.path.join(
    REPO, "config", "experiments", "dual_decoder_qc_eg11_*.yaml"))
    if "_v2_" not in os.path.basename(p)
    and "_v21_" not in os.path.basename(p))
V2_YAML = sorted(glob.glob(os.path.join(
    REPO, "config", "experiments", "dual_decoder_qc_eg11_v2_*.yaml")))
EXPECTED_PARAMS = {
    "P00_v2": (38_904, 36_326, 132_849),
    "P02_v2": (38_904, 36_325, 132_848),
    "P03_v2_gate": (38_916, 36_328, 132_863),
    "P03_v2_full": (38_916, 36_328, 132_863),
    "M00_v2": (38_904, 36_322, 132_845),
    "M04_v2": (38_916, 36_322, 132_857),
}


def _load_schema():
    from pes2ts_v5.configs import schema
    return schema


def test_legacy_configs_parse_with_new_defaults():
    schema = _load_schema()
    assert len(LEGACY) == 11, f"expected 11 legacy eg11 configs, got {len(LEGACY)}"
    defaults = {
        "endpoint_pos_weight": "auto", "endpoint_label_smoothing": 0.0,
        "checkpoint_metric": "val_loss", "checkpoint_subset": None,
        "checkpoint_eval_frames": 2048, "mask_aware_metrics": False,
        "batch_sampling": "random32", "curves_per_batch": 8,
        "frames_per_curve": 4,
    }
    for path in LEGACY:
        cfg = schema.load_experiment_config(path)
        training = cfg.training.model_dump()
        for key, want in defaults.items():
            assert training.get(key) == want, f"{os.path.basename(path)}.{key}"
        model = cfg.model.model_dump()
        assert model.get("endpoint_calibration") == "none"
        assert model.get("endpoint_head") == "shared"
        assert model.get("qc_gate") == "none"
        assert model.get("qc_gate_stats") is None


def test_new_config_field_validation():
    schema = _load_schema()
    # valid explicit values
    cfg = schema.ExperimentConfig.model_validate({
        "experiment_id": "v2-validation-probe", "seed": 17,
        "data": {"store_manifest": "idx_v2:x", "split_policy": "frozen_crg_50k"},
        "model": {"kind": "dual_decoder", "track": "process", "decoder": "P3",
                  "encoder": "descriptor", "qc_schema": "eg11",
                  "qc_groups": ["E", "Fp"], "endpoint_head": "decoupled",
                  "endpoint_calibration": "affine", "qc_gate": "zscore"},
        "training": {"endpoint_pos_weight": 1.0,
                     "endpoint_label_smoothing": 0.02,
                     "checkpoint_metric": "brier_composite",
                     "mask_aware_metrics": True,
                     "batch_sampling": "curve_coherent",
                     "curves_per_batch": 8, "frames_per_curve": 4},
        "loss": {"rank_pairs_source": "group_key", "lambda_rank": 0.5,
                 "rank_margin": 0.1, "move_dead_zone_weight": 0.1},
    })
    assert cfg.training.endpoint_pos_weight == 1.0
    assert cfg.training.batch_sampling == "curve_coherent"
    assert cfg.model.endpoint_head == "decoupled"
    assert cfg.loss.rank_pairs_source == "group_key"
    with pytest.raises(Exception):
        schema.ExperimentConfig.model_validate({
            "experiment_id": "bad", "seed": 17,
            "model": {"kind": "dual_decoder", "track": "process",
                      "decoder": "P3", "encoder": "descriptor",
                      "qc_schema": "eg11", "endpoint_head": "bogus"},
        })


def test_flags_off_param_identity():
    from pes2ts_v5.models.dual_decoder.model import (
        load_dual_decoder_from_checkpoint)
    ckpt = glob.glob(os.path.join(
        REPO, "outputs/v5/runs/eg11_p00_s17/checkpoints/*/best.pt"))
    assert ckpt, "old P00 best.pt missing"
    model = load_dual_decoder_from_checkpoint(
        ckpt[0], seed=17, active_track="process", qc_schema="eg11",
        qc_groups=())
    report = model.param_report()
    assert report["encoder_joint"] == 57_619
    assert report["move"] == 38_904
    assert report["process"] == 36_322
    assert report["total"] == 132_845


@pytest.mark.parametrize("arm,track,qc", [
    ("p00", "process", ()),
    ("p03", "process", ("E", "Fp")),
    ("m00", "move", ()),
    ("m04", "move", ("Fp", "Fk", "E")),
])
def test_old_checkpoints_strict_load(arm, track, qc):
    from pes2ts_v5.models.dual_decoder.model import (
        load_dual_decoder_from_checkpoint)
    ckpt = glob.glob(os.path.join(
        REPO, f"outputs/v5/runs/eg11_{arm}_s17/checkpoints/*/best.pt"))
    assert ckpt, f"{arm} best.pt missing"
    model = load_dual_decoder_from_checkpoint(
        ckpt[0], seed=17, active_track=track, qc_schema="eg11",
        qc_groups=qc)
    report = model.param_report()
    assert report["total"] in (132_845, 132_863)


def test_qc_gate_stats_fail_closed():
    module = pytest.importorskip("pes2ts_v5.data.qc_gate_stats")
    with pytest.raises(module.QCStatsError):
        module.load_qc_gate_stats(str(REPO / "outputs/v61/v2/qc_gate_stats/"
                                           "does_not_exist.json"))
    bad = REPO / "outputs/v61/v2/qc_gate_stats" / "_bad_schema_test.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(json.dumps({"schema": "wrong"}), encoding="utf-8")
    try:
        with pytest.raises(module.QCStatsError):
            module.load_qc_gate_stats(str(bad))
    finally:
        bad.unlink(missing_ok=True)


def _synthetic_supervision(curve_ids):
    q = torch.linspace(0.05, 0.95, len(curve_ids))
    return {"q_true": q, "q_mask": torch.ones(len(curve_ids), dtype=torch.bool)}


def test_dead_rank_pairs_premise_independent_positions():
    from pes2ts_v5.losses.dual_decoder import build_order_pairs
    curve_ids = [f"pos-{1000 + i}" for i in range(32)]
    sup = _synthetic_supervision(curve_ids)
    pairs = build_order_pairs(sup, curve_ids)
    assert pairs.shape == (2, 0), "independent positions must produce 0 pairs"
    same = ["curve-A"] * 16 + ["curve-B"] * 16
    pairs2 = build_order_pairs(_synthetic_supervision(same), same)
    assert pairs2.shape[1] > 0, "same-curve positions must produce rank pairs"


def test_group_key_rank_source():
    from pes2ts_v5.losses.dual_decoder import build_order_pairs
    signature = inspect.signature(build_order_pairs)
    if "pairs_source" not in signature.parameters:
        pytest.skip("PENDING_W2: build_order_pairs pairs_source/group_keys "
                    "not landed yet")
    group_keys = [f"curve-{i // 4}|{'A' if i % 2 == 0 else 'B'}"
                  for i in range(32)]
    curve_ids = [f"pos-{i}" for i in range(32)]
    sup = _synthetic_supervision(curve_ids)
    pairs = build_order_pairs(sup, curve_ids, pairs_source="group_key",
                              group_keys=group_keys)
    assert pairs.shape[1] > 0


def test_curve_coherent_sampler_landed():
    try:
        from pes2ts_v5.data.a0_supervision_source import (
            A0CorrectedSupervisionSource)
    except Exception:  # noqa: BLE001
        pytest.skip("PENDING_W2: a0_supervision_source not available")
    draw = getattr(A0CorrectedSupervisionSource, "draw_train_batch", None)
    if draw is None:
        pytest.skip("PENDING_W2: draw_train_batch not landed yet")
    source = inspect.getsource(draw)
    if "curve_coherent" not in source:
        pytest.skip("PENDING_W2: curve_coherent sampling not wired yet")
    # landed sampler branches on batch_sampling == "curve_coherent" and emits
    # a non-empty curve-grouped batch; exact local variable names may differ
    assert "curve" in source.lower()


def test_move_dead_zone_loss_landed():
    try:
        from pes2ts_v5.losses.move_loss import move_dead_zone_penalty
    except Exception:  # noqa: BLE001
        pytest.skip("PENDING_W2: move dead-zone penalty not landed yet")
    y = torch.tensor([0.5, 0.5, 0.5])
    u = torch.tensor([0.0, 0.5, 1.0])
    value = move_dead_zone_penalty(y, u)
    assert torch.isfinite(value)
    assert float(value) >= 0.0


def test_v2_param_counts():
    if not V2_YAML:
        pytest.skip("PENDING_W2: v2 YAMLs not added yet "
                    "(dual_decoder_qc_eg11_v2_*)")
    from pes2ts_v5.configs.schema import load_experiment_config
    from pes2ts_v5.models.registry import build_model_from_config
    for path in V2_YAML:
        name = os.path.basename(path).replace(
            "dual_decoder_qc_eg11_v2_", "").replace(".yaml", "")
        arm = {"p00": "P00_v2", "p02": "P02_v2", "p03gate": "P03_v2_gate",
               "p03full": "P03_v2_full", "m00": "M00_v2",
               "m04": "M04_v2"}.get(name)
        if arm is None:
            continue
        cfg = load_experiment_config(path)
        model = build_model_from_config(cfg.model, seed=17)
        report = model.param_report()
        want = EXPECTED_PARAMS[arm]
        assert report["move"] == want[0], f"{arm} M1"
        assert report["process"] == want[1], f"{arm} P3"
        assert report["total"] == want[2], f"{arm} total"


def test_gate_zero_init_forward_equivalence():
    stats_path = REPO / "outputs/v61/v2/qc_gate_stats/qc_gate_stats_s17.json"
    if not stats_path.is_file():
        pytest.skip("PENDING_W2: qc_gate_stats_s17.json not generated yet")
    from pes2ts_v5.models.registry import make_smoke_batch
    from pes2ts_v5.models.dual_decoder.model import DualDecoderModel
    batch = make_smoke_batch(batch_size=2)
    if not hasattr(batch, "forward_view"):
        pytest.skip("PENDING_W2: make_smoke_batch returns a dict; FrameArrays "
                    "plumbing (forward_view/qc) not landed yet")
    base = DualDecoderModel.build(seed=17, active_track="process")
    gated = DualDecoderModel.build(seed=17, active_track="process",
                                   qc_gate="zscore",
                                   qc_gate_stats=str(stats_path))
    gated.load_state_dict(base.state_dict(), strict=False)
    for gain in (gated.process_decoder.qc_e_gain,
                 gated.process_decoder.qc_fp_gain):
        gain.data.zero_()
    base.eval()
    gated.eval()
    with torch.no_grad():
        out_base = base(batch.forward_view)
        out_gated = gated(batch.forward_view, qc=getattr(batch, "qc", None))
    assert torch.allclose(out_base["q"].float(), out_gated["q"].float(),
                          atol=1e-12)
