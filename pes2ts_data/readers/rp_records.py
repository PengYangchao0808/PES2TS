"""Read-only loader for ``outputs/v7/runs/<run_id>/`` RP-RL record files.

Layout (all JSONL, one ``to_payload()`` row per line)::

    run_manifest.json        cohort / split / policy / physics provenance
    trajectories.jsonl       RPTransitionRecordV1 rows
    teacher_records.jsonl    RPTeacherRecordV1 rows
    episodes.jsonl           RPEpisodeRecordV1 rows

The reader never mutates or writes anything.  It validates ``schema_version``
per row, the ``parent_record_sha256`` chain inside every episode (first step
has ``None``), required fields, and the censoring / cost-completeness flags
(``truncated`` needs a known ``censored_reason``; a missing cost needs
``cost_missing_reason``).  Every failure is a :class:`RPRunReaderError` with a
stable ``.code``; :meth:`RPRunReader.problems` lists *all* findings when the
reader is constructed with ``strict=False``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pes2ts_core.contracts.rp_records import (
    CENSORED_REASONS,
    EPISODE_SCHEMA_VERSION,
    TEACHER_SCHEMA_VERSION,
    TRANSITION_SCHEMA_VERSION,
    canonical_sha256,
)

RUN_MANIFEST = "run_manifest.json"
TRAJECTORIES = "trajectories.jsonl"
TEACHER_RECORDS = "teacher_records.jsonl"
EPISODES = "episodes.jsonl"
RUN_MANIFEST_SCHEMA = "pes2ts_rp_run_manifest_v1"

REQUIRED_TRANSITION_FIELDS = (
    "schema_version", "reaction_id", "episode_id", "step_id", "parent_record_sha256",
    "step_status", "shield_intervened", "shield_code", "n_attempts", "truncated",
    "censored_reason", "cost_missing_reason", "cpu_seconds", "wall_seconds",
)
REQUIRED_TEACHER_FIELDS = ("schema_version", "reference_irc_id", "reward_total",
                           "teacher_version", "alignment_version")
REQUIRED_EPISODE_FIELDS = (
    "schema_version", "reaction_id", "cohort_id", "role", "episode_id", "seed",
    "policy_version", "physics_version", "termination_reason", "total_steps",
    "cost_complete", "censored_reason", "optts_result",
)


class RPRunReaderError(ValueError):
    """Typed rejection for malformed / tampered run records."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _check(condition: bool, code: str, detail: str, problems: list[str]) -> bool:
    if not condition:
        problems.append(f"{code}: {detail}")
    return condition


def _require_fields(row: dict[str, Any], fields: tuple[str, ...], where: str,
                    problems: list[str]) -> None:
    missing = [f for f in fields if f not in row]
    _check(not missing, "FIELD_MISSING", f"{where}: missing {missing}", problems)


def _parse_jsonl(path: Path, problems: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"JSON_INVALID: {path.name}:{lineno}: {exc}")
            continue
        if not _check(isinstance(row, dict), "ROW_NOT_OBJECT", f"{path.name}:{lineno}", problems):
            continue
        rows.append(row)
    return rows


class RPRunReader:
    """Immutable view of one run directory (``read_only=True`` by construction)."""

    read_only = True

    def __init__(self, run_dir: str | Path, *, strict: bool = True):
        self.run_dir = Path(run_dir)
        self.run_id = self.run_dir.name
        self.problems: list[str] = []
        if not self.run_dir.is_dir():
            raise RPRunReaderError("RUN_DIR_MISSING", str(self.run_dir))
        self.run_manifest: dict[str, Any] = {}
        manifest_path = self.run_dir / RUN_MANIFEST
        if manifest_path.is_file():
            self.run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            _check(self.run_manifest.get("schema_version") == RUN_MANIFEST_SCHEMA,
                   "RUN_MANIFEST_SCHEMA", str(self.run_manifest.get("schema_version")),
                   self.problems)
        else:
            self.problems.append("RUN_MANIFEST_MISSING: run_manifest.json")
        self._transitions = _parse_jsonl(self._expect(TRAJECTORIES), self.problems)
        self._teacher = _parse_jsonl(self._expect(TEACHER_RECORDS), self.problems)
        self._episodes = _parse_jsonl(self._expect(EPISODES), self.problems)
        self._validate()
        if strict and self.problems:
            raise RPRunReaderError("RUN_INVALID", f"{len(self.problems)} problem(s); first: "
                                                    f"{self.problems[0]}")

    def _expect(self, name: str) -> Path:
        path = self.run_dir / name
        if not path.is_file():
            self.problems.append(f"FILE_MISSING: {name}")
        return path

    # -- validation -----------------------------------------------------------
    def _validate(self) -> None:
        p = self.problems
        by_episode: dict[str, list[dict[str, Any]]] = {}
        for i, row in enumerate(self._transitions):
            where = f"trajectories[{i}]"
            _require_fields(row, REQUIRED_TRANSITION_FIELDS, where, p)
            if "schema_version" in row:
                _check(row["schema_version"] == TRANSITION_SCHEMA_VERSION, "SCHEMA_VERSION",
                       f"{where}: {row['schema_version']!r}", p)
            if row.get("truncated"):
                _check(row.get("censored_reason") in CENSORED_REASONS, "CENSORED_REASON_UNKNOWN",
                       f"{where}: truncated with {row.get('censored_reason')!r}", p)
            cost_missing = row.get("cpu_seconds") is None or row.get("wall_seconds") is None
            if cost_missing:
                _check(bool(row.get("cost_missing_reason")), "COST_MISSING",
                       f"{where}: null cost without cost_missing_reason", p)
            elif row.get("cost_missing_reason") is not None:
                p.append(f"COST_REASON_WITHOUT_MISSING: {where}")
            if "episode_id" in row:
                by_episode.setdefault(str(row["episode_id"]), []).append(row)
        for ep_id, rows in by_episode.items():
            self._check_chain(ep_id, rows)
        for i, row in enumerate(self._teacher):
            _require_fields(row, REQUIRED_TEACHER_FIELDS, f"teacher_records[{i}]", p)
            if "schema_version" in row:
                _check(row["schema_version"] == TEACHER_SCHEMA_VERSION, "SCHEMA_VERSION",
                       f"teacher_records[{i}]: {row['schema_version']!r}", p)
        for i, row in enumerate(self._episodes):
            where = f"episodes[{i}]"
            _require_fields(row, REQUIRED_EPISODE_FIELDS, where, p)
            if "schema_version" in row:
                _check(row["schema_version"] == EPISODE_SCHEMA_VERSION, "SCHEMA_VERSION",
                       f"{where}: {row['schema_version']!r}", p)
            if row.get("cost_complete") is False:
                _check(bool(row.get("censored_reason")) or row.get("total_cpu_seconds") is None,
                       "COST_INCOMPLETE_REASON", f"{where}: cost_complete=False without reason", p)
            ep_id = row.get("episode_id")
            if row.get("total_steps") is not None and ep_id is not None:
                n = len(by_episode.get(str(ep_id), []))
                _check(n == row["total_steps"], "STEP_COUNT_MISMATCH",
                       f"{where}: episode has {n} transitions, total_steps={row['total_steps']}", p)

    def _check_chain(self, ep_id: str, rows: list[dict[str, Any]]) -> None:
        rows = sorted(rows, key=lambda r: int(r.get("step_id", -1)))
        prev_sha: str | None = None
        for k, row in enumerate(rows):
            _check(row.get("step_id") == k, "STEP_SEQUENCE",
                   f"episode {ep_id}: step_id {row.get('step_id')} != {k}", self.problems)
            _check(row.get("parent_record_sha256") == prev_sha, "CHAIN_BROKEN",
                   f"episode {ep_id}: step {k} parent {row.get('parent_record_sha256')!r} "
                   f"!= {prev_sha!r}", self.problems)
            prev_sha = canonical_sha256(row)

    # -- access (copies; the reader never exposes mutable internals) -----------
    @property
    def transitions(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._transitions]

    @property
    def teacher_records(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._teacher]

    @property
    def episodes(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._episodes]

    def iter_transitions(self, episode_id: str | None = None) -> Iterator[dict[str, Any]]:
        for row in self._transitions:
            if episode_id is None or row.get("episode_id") == episode_id:
                yield dict(row)

    def episode(self, episode_id: str) -> dict[str, Any]:
        for row in self._episodes:
            if row.get("episode_id") == episode_id:
                return dict(row)
        raise RPRunReaderError("EPISODE_NOT_FOUND", episode_id)

    def resume_index(self) -> dict[str, dict[str, Any]]:
        """Per-episode resume cursor: last step id, its record sha and completion."""
        index: dict[str, dict[str, Any]] = {}
        for row in self._transitions:
            ep = str(row.get("episode_id"))
            cur = index.setdefault(ep, {"episode_id": ep, "n_steps": 0, "last_step_id": None,
                                        "last_record_sha256": None, "terminated": False,
                                        "truncated": False, "episode_recorded": False})
            cur["n_steps"] += 1
            cur["last_step_id"] = row.get("step_id")
            cur["last_record_sha256"] = canonical_sha256(row)
            cur["terminated"] = bool(row.get("terminated"))
            cur["truncated"] = bool(row.get("truncated"))
        for row in self._episodes:
            ep = str(row.get("episode_id"))
            index.setdefault(ep, {"episode_id": ep, "n_steps": 0, "last_step_id": None,
                                  "last_record_sha256": None, "terminated": False,
                                  "truncated": False, "episode_recorded": False})
            index[ep]["episode_recorded"] = True
        for cur in index.values():
            cur["complete"] = bool(cur["episode_recorded"] and cur["n_steps"] > 0)
        return index


__all__ = [
    "EPISODES", "RUN_MANIFEST", "RUN_MANIFEST_SCHEMA", "TEACHER_RECORDS", "TRAJECTORIES",
    "RPRunReader", "RPRunReaderError",
]
