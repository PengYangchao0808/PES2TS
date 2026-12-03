"""V6.1 eg11 v2.1 tests (D2 decision: control ablation + low-rank + MOVE).

Covers the v2.1 deltas over the frozen v2 wiring:

  * ``model.endpoint_head_detach`` config field (backward compatible default
    True == v2 behaviour) and its plumbing into the P3 endpoint head
  * the v2.1 arm configs (control ablations, MOVE arms, conditional QC arms)
  * ``training.rank_warmup_updates`` / probe fields and their bounds
  * the rank activation-point probe arithmetic (band intersection, linear
    scaling, fail-closed recalibration) without training a model

No data access and no training loop here; the end-to-end gradient/probe
evidence lives in ``outputs/v61/v21/preflight/preflight_v21.json``.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
V21_YAML = sorted(glob.glob(os.path.join(
    REPO, "config", "experiments", "dual_decoder_qc_eg11_v21_*.yaml")))

# arm tag -> (track, expected total params)
EXPECTED_PARAMS = {
    "p00nodetach": ("process", 132_849),
    "p00posw": ("process", 132_849),
    "p00both": ("process", 132_849),
    "m04conly": ("move", 132_857),
    "m04dz002": ("move", 132_857),
    "p03gate": ("process", 132_863),
    "p03gaterank": ("process", 132_863),
}


def _tag(path: str) -> str:
    return os.path.basename(path).replace(
        "dual_decoder_qc_eg11_v21_", "").replace(".yaml", "")


def test_v21_configs_present_and_parse():
    from pes2ts_v5.configs.schema import load_experiment_config

    assert len(V21_YAML) == 7, f"expected 7 v2.1 eg11 configs, got {len(V21_YAML)}"
    tags = {_tag(p) for p in V21_YAML}
    assert tags == set(EXPECTED_PARAMS), tags
    for path in V21_YAML:
        cfg = load_experiment_config(path)
        assert cfg.seed == 17
        assert cfg.training.max_updates == 9575
        assert cfg.model.encoder_expected_sha256.startswith("d79da702")


def test_v21_control_ablation_flags():
    """The two control ablations must be exactly one-flag-apart from v2 P00."""
    from pes2ts_v5.configs.schema import load_experiment_config

    base = load_experiment_config(
        REPO / "config/experiments/dual_decoder_qc_eg11_v2_p00.yaml")
    nodetach = load_experiment_config(
        REPO / "config/experiments/dual_decoder_qc_eg11_v21_p00nodetach.yaml")
    posw = load_experiment_config(
        REPO / "config/experiments/dual_decoder_qc_eg11_v21_p00posw.yaml")
    both = load_experiment_config(
        REPO / "config/experiments/dual_decoder_qc_eg11_v21_p00both.yaml")
    # v2 P00 == detach + pos_weight=1.0
    assert base.model.endpoint_head_detach is True
    assert base.training.endpoint_pos_weight == 1.0
    # nodetach: only the detach flag moves
    assert nodetach.model.endpoint_head_detach is False
    assert nodetach.training.endpoint_pos_weight == 1.0
    # posw: only pos_weight moves
    assert posw.model.endpoint_head_detach is True
    assert posw.training.endpoint_pos_weight == "auto"
    # both: both move
    assert both.model.endpoint_head_detach is False
    assert both.training.endpoint_pos_weight == "auto"


def test_v21_detach_plumbing_and_param_counts():
    from pes2ts_v5.configs.schema import load_experiment_config
    from pes2ts_v5.models.registry import build_model_from_config

    for path in V21_YAML:
        tag = _tag(path)
        if tag not in EXPECTED_PARAMS:
            continue
        track, total = EXPECTED_PARAMS[tag]
        cfg = load_experiment_config(path)
        assert cfg.model.track == track
        model = build_model_from_config(cfg.model, seed=17)
        report = model.param_report()
        assert report["total"] == total, f"{tag} total"
        if track == "process":
            assert (model.process_decoder.endpoint_head_detach
                    is cfg.model.endpoint_head_detach), tag
            assert report["endpoint_head_detach"] is cfg.model.endpoint_head_detach
        # the detach flag must not change the parameter count
        del model


def test_v21_rank_arm_fields():
    from pes2ts_v5.configs.schema import load_experiment_config

    cfg = load_experiment_config(
        REPO / "config/experiments/"
               "dual_decoder_qc_eg11_v21_p03gaterank.yaml")
    assert cfg.loss.lambda_rank == pytest.approx(0.01)
    assert cfg.loss.rank_pairs_source == "group_key"
    # D needs same-curve pairs: random32 gives 0 pairs per batch
    assert cfg.training.batch_sampling == "curve_coherent"
    assert 3000 <= int(cfg.training.rank_warmup_updates) <= 4000
    assert int(cfg.training.rank_probe_updates) >= 8
    assert cfg.training.rank_loss_ratio_min == pytest.approx(0.05)
    assert cfg.training.rank_loss_ratio_max == pytest.approx(0.30)
    assert 0.05 <= cfg.training.rank_loss_ratio_target <= 0.30
    # the gate arm itself must stay legacy-sampled (declared confound)
    gate = load_experiment_config(
        REPO / "config/experiments/dual_decoder_qc_eg11_v21_p03gate.yaml")
    assert gate.training.batch_sampling == "random32"
    assert gate.model.qc_groups == ["E", "Fp"]
    assert gate.model.qc_gate == "zscore"
    assert gate.loss.lambda_rank == pytest.approx(0.5)


def test_v21_rank_probe_schema_bounds():
    from pes2ts_v5.configs.schema import ExperimentConfig

    base = {
        "experiment_id": "v21-probe-schema", "seed": 17,
        "data": {"store_manifest": "idx_v2:x",
                 "split_policy": "frozen_crg_50k"},
        "model": {"kind": "dual_decoder", "track": "process",
                  "decoder": "P3", "encoder": "descriptor",
                  "qc_schema": "eg11"},
    }
    cfg = ExperimentConfig.model_validate(base)
    assert cfg.training.rank_warmup_updates is None   # legacy behaviour
    assert cfg.training.rank_probe_updates == 32
    ok = ExperimentConfig.model_validate(
        {**base, "training": {"max_updates": 100,
                              "rank_warmup_updates": 40,
                              "rank_probe_updates": 8,
                              "rank_loss_ratio_target": 0.10}})
    assert ok.training.rank_warmup_updates == 40
    with pytest.raises(Exception):
        ExperimentConfig.model_validate(
            {**base, "training": {"max_updates": 100,
                                  "rank_probe_updates": 0}})


class _ProbeStub:
    """Minimal stand-in to exercise the probe arithmetic without a trainer."""

    def __init__(self, lambda_base=0.01, band=(0.05, 0.30), target=0.10):
        from pes2ts_v5.training.trainer import DualDecoderTrainer

        self._finalize = DualDecoderTrainer._finalize_rank_probe
        self.cfg = type("C", (), {
            "rank_loss_ratio_min": band[0],
            "rank_loss_ratio_max": band[1],
            "rank_loss_ratio_target": target})()
        self._rank_warmup = 100
        self._lambda_rank_base = float(lambda_base)
        self._lambda_rank_effective = float(lambda_base)
        self._rank_probe_samples = []
        self.rank_probe = {"status": "IN_PROGRESS",
                           "warmup_updates": 100,
                           "probe_updates": 8}
        self.out_dir = None
        self.provenance = {}
        self._write_rank_probe = lambda report: None


def _observe(stub, l_rank, l_q):
    if l_q > 0.0:
        lit, wgt = l_rank / l_q, l_rank / (0.5 * l_q)
    else:
        lit = wgt = float("nan")
    stub._rank_probe_samples.append({
        "update": 108, "l_rank": l_rank, "l_q": l_q, "n_rank_pairs": 40,
        "rank_over_q": lit, "rank_over_weighted_q": wgt})


def test_v21_rank_probe_in_band_keeps_base():
    stub = _ProbeStub()
    # literal ratio at base = 0.01 * L_rank/L_q = 0.01 * 10 = 0.10 -> in band
    _observe(stub, l_rank=1.0, l_q=0.1)
    report = stub._finalize(stub, 108)
    assert report["status"] == "IN_BAND"
    assert stub._lambda_rank_effective == pytest.approx(0.01)
    assert report["hard_guard"] is True
    assert report["ratio_weighted_at_base"] == pytest.approx(0.20)


def test_v21_rank_probe_downscales_when_high():
    stub = _ProbeStub()
    # literal ratio at base = 0.01 * 130 = 1.30 (the v2 60-90x regime)
    _observe(stub, l_rank=1.3, l_q=0.01)
    report = stub._finalize(stub, 108)
    assert report["status"] == "DOWNSCALED"
    assert stub._lambda_rank_effective < 0.01
    assert report["hard_guard"] is True
    assert report["ratio_literal_at_effective"] == pytest.approx(0.10, abs=1e-6)
    assert report["ratio_weighted_at_effective"] == pytest.approx(0.20, abs=1e-6)


def test_v21_rank_probe_below_band_keeps_base():
    stub = _ProbeStub()
    # literal ratio 0.001 -> rank is inert; never scale up above the spec
    _observe(stub, l_rank=0.1, l_q=1000.0)
    report = stub._finalize(stub, 108)
    assert report["status"] == "BELOW_BAND_KEPT_BASE"
    assert stub._lambda_rank_effective == pytest.approx(0.01)
    assert report["hard_guard"] is False


def test_v21_rank_probe_no_signal():
    stub = _ProbeStub()
    _observe(stub, l_rank=0.0, l_q=0.0)
    report = stub._finalize(stub, 108)
    assert report["status"] == "NO_SIGNAL"
    assert stub._lambda_rank_effective == pytest.approx(0.01)


def test_v21_v2_config_hashes_unchanged():
    """New v2.1 defaults must not perturb the frozen v2 config hashes."""
    import json

    from pes2ts_v5.configs.schema import config_hash, load_experiment_config

    recorded = {
        "p00": "eg11_v2_p00_s17", "p02": "eg11_v2_p02_s17",
        "p03gate": "eg11_v2_p03gate_s17",
        "p03full": "eg11_v2_p03full_s17",
        "m00": "eg11_v2_m00_s17", "m04": "eg11_v2_m04_s17",
    }
    for tag, run in recorded.items():
        summary = REPO / f"outputs/v5/runs/{run}/summary.json"
        if not summary.is_file():
            pytest.skip(f"{summary} missing")
        cfg = load_experiment_config(
            REPO / f"config/experiments/dual_decoder_qc_eg11_v2_{tag}.yaml")
        want = json.loads(summary.read_text(encoding="utf-8"))["config_hash"]
        assert config_hash(cfg) == want, tag
