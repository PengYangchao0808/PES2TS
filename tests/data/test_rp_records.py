"""RPRunReader: round trip, chain-sha tamper detection, missing fields, censoring,
read-only behaviour (pure numpy, <1 s)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pes2ts_core.contracts.rp_records import (
    RPEpisodeRecordV1,
    RPTeacherRecordV1,
    RPTransitionRecordV1,
    canonical_sha256,
)
from pes2ts_data.readers.rp_records import (
    EPISODES,
    RUN_MANIFEST,
    TEACHER_RECORDS,
    TRAJECTORIES,
    RPRunReader,
    RPRunReaderError,
)

XYZ = np.zeros((3, 3), dtype=np.float32) + np.arange(9, dtype=np.float32).reshape(3, 3) * 0.1


def transition(episode_id: str, step_id: int, parent: str | None, **over) -> RPTransitionRecordV1:
    kwargs = dict(
        reaction_id="rxn_0001", episode_id=episode_id, step_id=step_id, policy_version="bc@v0",
        physics_version="orca5.0/local", parent_record_sha256=parent,
        atomic_numbers=(6, 1, 8), active_mask=(True, True, False), xyz_before=XYZ, xyz_relaxed_raw=None, xyz_relaxed_aligned=None,
        delta_xyz_effective=None,
        action_sampled=XYZ, action_executed=XYZ, xyz_proposed=XYZ + 0.01,
        action_mean_old=XYZ, action_std_old=XYZ + 1.0, old_log_prob=-0.5, shield_intervened=False,
        shield_code="OK", step_status="ok", orca_status="NORMAL_TERMINATION", request_ref="req:1",
        evidence_ref="ev:1", cpu_seconds=1.5, wall_seconds=2.0,
    )
    kwargs.update(over)
    return RPTransitionRecordV1(**kwargs)


def teacher(reward_total: float = -0.25) -> RPTeacherRecordV1:
    return RPTeacherRecordV1(
        reference_irc_id="irc_0001", reference_arc_length=1.0, causal_progress=0.1,
        causal_progress_signed=0.1, global_aligned_progress=None, target_displacement=XYZ[0],
        target_active_action=XYZ[0], direction_score=0.9, flow_error=0.1, spectator_error=0.0,
        reward_direction=0.1, reward_progress=0.05, reward_cost=-0.3, reward_failure=0.0,
        reward_total=reward_total, terminal_reward=None, teacher_version="t@v1",
        alignment_version="kabsch@v1", reference_access_log_ref="log:1")


def episode(episode_id: str, steps: int, **over) -> RPEpisodeRecordV1:
    kwargs = dict(
        reaction_id="rxn_0001", cohort_id="v7_rl_pilot_5k_v1", role="interaction_train",
        episode_id=episode_id, seed=17, policy_version="bc@v0", physics_version="orca5.0/local",
        reward_spec_sha256="f" * 64, termination_reason="max_steps", total_steps=steps,
        total_energy_calls=steps, total_gradient_calls=steps, total_cpu_seconds=1.5 * steps,
        total_wall_seconds=2.0 * steps, verified_target_ts=True)
    kwargs.update(over)
    return RPEpisodeRecordV1(**kwargs)


def _write(path, rows) -> None:
    path.write_text("".join(json.dumps(r.to_payload() if hasattr(r, "to_payload") else r) + "\n"
                            for r in rows), encoding="utf-8")


def build_run(root, *, n_steps: int = 3, mutate=None, censored: bool = False):
    """Write a valid run directory; ``mutate(rows_transitions, rows_episodes)`` tampers."""
    run = root / "outputs" / "v7" / "runs" / "run_ok"
    run.mkdir(parents=True)
    (run / RUN_MANIFEST).write_text(json.dumps({
        "schema_version": "pes2ts_rp_run_manifest_v1", "run_id": "run_ok", "seed": 17}),
        encoding="utf-8")
    rows, parent = [], None
    for k in range(n_steps):
        rec = transition("ep_1", k, parent, truncated=censored and k == n_steps - 1,
                         censored_reason="censored_budget" if (censored and k == n_steps - 1) else None,
                         cpu_seconds=None if (censored and k == n_steps - 1) else 1.5,
                         cost_missing_reason="censored_budget" if (censored and k == n_steps - 1) else None)
        parent = rec.record_sha256()
        rows.append(rec.to_payload())
    eps = [episode("ep_1", n_steps, verified_target_ts=None if censored else True,
                   optts_result="verified_target_ts" if not censored else "unattempted",
                   cost_complete=not censored, censored_reason="censored_budget" if censored else None,
                   total_cpu_seconds=None if censored else 1.5 * n_steps)]
    if mutate:
        rows, eps = mutate(rows, eps)
    _write(run / TRAJECTORIES, rows)
    _write(run / TEACHER_RECORDS, [teacher()])
    _write(run / EPISODES, eps)
    return run


def test_round_trip_and_resume_index(tmp_path) -> None:
    run = build_run(tmp_path)
    reader = RPRunReader(run)
    assert reader.read_only is True
    assert reader.run_id == "run_ok" and reader.problems == []
    assert [r["step_id"] for r in reader.iter_transitions("ep_1")] == [0, 1, 2]
    assert reader.episode("ep_1")["total_steps"] == 3
    assert len(reader.teacher_records) == 1
    idx = reader.resume_index()["ep_1"]
    assert idx["n_steps"] == 3 and idx["last_step_id"] == 2 and idx["complete"]
    assert len(idx["last_record_sha256"]) == 64
    # the cursor equals the sha of the last on-disk step (parent for the next step on resume)
    assert idx["last_record_sha256"] == canonical_sha256(list(reader.iter_transitions("ep_1"))[-1])


def test_chain_sha_break_detected(tmp_path) -> None:
    def tamper(rows, eps):
        rows[1]["parent_record_sha256"] = "0" * 64
        return rows, eps

    with pytest.raises(RPRunReaderError) as exc:
        RPRunReader(build_run(tmp_path, mutate=tamper))
    assert exc.value.code == "RUN_INVALID"
    problems = RPRunReader(build_run(tmp_path / "c", mutate=tamper), strict=False).problems
    assert any(p.startswith("CHAIN_BROKEN") for p in problems)


def test_payload_tamper_breaks_chain(tmp_path) -> None:
    def edit_energy(rows, eps):
        rows[0]["energy_absolute"] = -1.0  # changes step-0 sha -> step-1 parent mismatch
        return rows, eps

    reader = RPRunReader(build_run(tmp_path, mutate=edit_energy), strict=False)
    assert any(p.startswith("CHAIN_BROKEN") for p in reader.problems)


def test_missing_field_and_bad_schema(tmp_path) -> None:
    def drop(rows, eps):
        rows[2].pop("shield_code")
        rows[2]["schema_version"] = "pes2ts_rp_transition_v0"
        return rows, eps

    problems = RPRunReader(build_run(tmp_path, mutate=drop), strict=False).problems
    assert any(p.startswith("FIELD_MISSING") for p in problems)
    assert any(p.startswith("SCHEMA_VERSION") for p in problems)


def test_censored_episode_is_retained_and_flagged(tmp_path) -> None:
    reader = RPRunReader(build_run(tmp_path, censored=True))
    assert reader.problems == []
    ep = reader.episode("ep_1")
    assert ep["censored_reason"] == "censored_budget" and ep["cost_complete"] is False
    last = [r for r in reader.iter_transitions("ep_1")][-1]
    assert last["truncated"] is True and last["cost_missing_reason"] == "censored_budget"
    assert reader.resume_index()["ep_1"]["truncated"] is True


def test_truncated_without_reason_rejected(tmp_path) -> None:
    def bad(rows, eps):
        rows[2]["truncated"] = True
        rows[2]["censored_reason"] = "because"
        return rows, eps

    problems = RPRunReader(build_run(tmp_path, mutate=bad), strict=False).problems
    assert any(p.startswith("CENSORED_REASON_UNKNOWN") for p in problems)


def test_reader_never_mutates_files(tmp_path) -> None:
    run = build_run(tmp_path)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    reader = RPRunReader(run)
    rows = reader.transitions
    rows[0]["step_id"] = 99
    reader.episodes[0]["total_steps"] = 99
    _ = reader.resume_index()
    after = {p.name: p.read_bytes() for p in run.iterdir()}
    assert before == after
    assert reader.transitions[0]["step_id"] == 0


def test_missing_run_dir_and_episode(tmp_path) -> None:
    with pytest.raises(RPRunReaderError) as exc:
        RPRunReader(tmp_path / "nope")
    assert exc.value.code == "RUN_DIR_MISSING"
    with pytest.raises(RPRunReaderError) as exc:
        RPRunReader(build_run(tmp_path / "x")).episode("ep_missing")
    assert exc.value.code == "EPISODE_NOT_FOUND"
