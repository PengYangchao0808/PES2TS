"""Declarative contract of the seven config/experiments/rp_rl_*.yaml files.

The pydantic schema (``rl`` block / ``rp_rl`` kind) is owned by Agent C
(pes2ts_v5/configs/rl.py); here we pin only the YAML shape the plan froze:
``model.kind: rp_rl``, ``training.mode: rp_rl``, the ``rl`` block keys, the
fake/real backend split and the 24H-scale episode numbers.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config" / "experiments"
PLAN_KEYS = {
    "physics": {"method", "orca_version", "maxiter", "opt_level", "threads", "wall_timeout_s",
                "constraint_epsilon_a", "max_attempts", "keep_output"},
    "rollout": {"episodes_per_batch", "orca_workers", "max_steps", "seed"},
    "ppo": {"gamma", "lam", "clip", "epochs", "actor_lr", "critic_lr", "coef_value", "coef_kl",
            "coef_flow", "max_kl"},
    "reward": {"c_ref", "l_max", "h_s", "window", "kappa", "d0", "u_max"},
    "resources": {"host_commit_floor_gib", "vmmem_peak_gib", "circuit_break_commit_gib"},
}
FROZEN_PPO = {"gamma": 1.0, "lam": 0.95, "clip": 0.15, "epochs": 4, "actor_lr": 1e-4, "critic_lr": 3e-4}
FROZEN_REWARD = {"kappa": 0.5, "d0": 0.08, "u_max": 0.20}
FROZEN_RESOURCES = {"host_commit_floor_gib": 15, "vmmem_peak_gib": 20, "circuit_break_commit_gib": 12}
FAKE = {"rp_rl_smoke.yaml", "rp_rl_bc.yaml", "rp_rl_flow.yaml"}
SCALE = {"rp_rl_smoke.yaml": 8, "rp_rl_oracle.yaml": 32, "rp_rl_bc.yaml": 128, "rp_rl_flow.yaml": 256,
         "rp_rl_ppo_kl.yaml": 160, "rp_rl_ppo_flow.yaml": 160, "rp_rl_stress.yaml": 32}


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(SCALE))
def test_rp_rl_config_shape(name: str) -> None:
    doc = _load(name)
    assert doc["model"]["kind"] == "rp_rl" and doc["training"]["mode"] == "rp_rl"
    assert doc["seed"] == 17
    assert doc["data"]["cohort_manifest"] == "data/manifests/v7_rl_pilot_5k_v1.json"
    assert "confirm" not in doc["data"]["roles"]
    rl = doc["training"]["rl"]
    for block, keys in PLAN_KEYS.items():
        assert keys <= set(rl[block]), f"{name}: rl.{block} missing {keys - set(rl[block])}"
    for key, value in FROZEN_PPO.items():
        if key != "epochs":
            assert rl["ppo"][key] == value, f"{name}: rl.ppo.{key}"
    assert rl["ppo"]["epochs"] in (0, 1, 4)  # 0 = frozen rollout, 1 = smoke, 4 = PPO
    assert {k: rl["reward"][k] for k in FROZEN_REWARD} == FROZEN_REWARD
    assert {k: rl["resources"][k] for k in FROZEN_RESOURCES} == FROZEN_RESOURCES  # superset allowed (engine keys)
    assert rl["rollout"]["seed"] == 17
    assert doc["campaign"]["total_episodes"] == SCALE[name]


@pytest.mark.parametrize("name", sorted(SCALE))
def test_backend_fake_vs_real(name: str) -> None:
    doc = _load(name)
    backend, method = doc["physics"]["backend"], doc["training"]["rl"]["physics"]["method"]
    assert (method == backend) if name in FAKE else method == "GFN2-xTB"
    if name in FAKE:
        assert backend == "fake" and doc["physics"]["orca_version"] is None
        assert doc["evaluation"]["fake_vs_real"] == "fake"
    else:
        assert backend == "local_orca" and doc["physics"]["orca_version"]
        assert doc["evaluation"]["fake_vs_real"] == "real"


def test_stress_scan_and_arms() -> None:
    s = _load("rp_rl_stress.yaml")
    assert s["campaign"]["w_scan"] == [1, 2, 4, 8]
    assert s["campaign"]["w_scan_optional"] == [12]
    assert s["campaign"]["episodes_per_w"] * 4 == s["campaign"]["total_episodes"] == 32
    assert s["campaign"]["lock_wstar"] == {"min_efficiency": 0.70}
    assert s["campaign"]["day2"] == {"episodes": [512, 3200]}
    f = _load("rp_rl_flow.yaml")
    assert f["campaign"]["rounds"] * f["campaign"]["episodes_per_round"] == 256
    assert _load("rp_rl_ppo_kl.yaml")["campaign"]["iterations"] == 10
    assert _load("rp_rl_ppo_kl.yaml")["training"]["rl"]["rollout"]["episodes_per_batch"] == 16
    reports = {r for n in SCALE for r in _load(n)["evaluation"]["reports"]}
    assert reports == {"local_orca_smoke_and_stress", "oracle_32_report",
                       "v7a_bc_vs_v7b_flow_128", "mini_ppo_10iter_diag"}
