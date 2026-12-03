"""``RPRunStore``: immutable, atomic JSONL record storage for an RP-RL run.

Layout: ``outputs/v7/runs/<run_id>/{trajectories,teacher_records,episodes}/``
plus ``run_manifest.json`` and ``resume_index.json``.  Every record is one
canonical-JSON line written to a temp file in the same directory and moved
into place with ``os.replace`` (atomic on POSIX and Windows), named by its
sequence number and payload sha256 — archived records are never rewritten.
The resume index lists the per-kind record hashes so a resumed run can
verify what is already on disk before continuing.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Final, Mapping

from pes2ts_core.contracts.rp_records import canonical_sha256
from pes2ts_v5.data.rp_rollout import RPEpisode

RECORD_KINDS: Final[tuple[str, ...]] = ("trajectories", "teacher_records", "episodes")
MANIFEST_SCHEMA: Final[str] = "pes2ts_rp_run_manifest_v1"


class RPRunStoreError(RuntimeError):
    """Typed run-store failure (``code`` / ``detail``)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)
        self.detail = str(detail)


def code_commit() -> str:
    """Current git commit of the working tree (``unknown`` outside a repo)."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - no git on host
        return "unknown"


class RPRunStore:
    """Append-only record store of one run."""

    def __init__(self, root: str | Path, *, run_id: str, create: bool = True) -> None:
        if not run_id or any(c in run_id for c in "/\\:*?\"<>|"):
            raise RPRunStoreError("RUN_ID_INVALID", f"run_id {run_id!r}")
        self.run_id = str(run_id)
        self.root = Path(root) / self.run_id
        self.manifest_path = self.root / "run_manifest.json"
        self.index_path = self.root / "resume_index.json"
        if create:
            for kind in RECORD_KINDS:
                (self.root / kind).mkdir(parents=True, exist_ok=True)

    # -- append ------------------------------------------------------------------
    def _next_seq(self, kind_dir: Path) -> int:
        return len([p for p in kind_dir.iterdir() if p.suffix == ".json" and not p.name.startswith(".")])

    def append(self, kind: str, payload: Mapping[str, Any]) -> str:
        """Atomically write one canonical record; returns its sha256."""
        if kind not in RECORD_KINDS:
            raise RPRunStoreError("KIND_INVALID", f"kind {kind!r} must be in {RECORD_KINDS}")
        kind_dir = self.root / kind
        kind_dir.mkdir(parents=True, exist_ok=True)
        sha = canonical_sha256(dict(payload))
        seq = self._next_seq(kind_dir)
        final = kind_dir / f"{seq:06d}-{sha[:16]}.json"
        tmp = kind_dir / f".{seq:06d}-{sha[:16]}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)
        return sha

    def append_episode(self, episode: RPEpisode) -> dict[str, Any]:
        """Persist every transition, teacher record and the episode record."""
        transitions = [self.append("trajectories", t.to_payload()) for t in episode.transitions]
        teachers = [None if tr is None else self.append("teacher_records", tr.to_payload())
                    for tr in episode.teacher_records]
        ep_sha = self.append("episodes", episode.record.to_payload())
        return {"episode_id": episode.episode_id, "episode_sha256": ep_sha,
                "transition_sha256": transitions, "teacher_sha256": teachers}

    # -- manifest / index ------------------------------------------------------------
    def write_manifest(self, manifest: Mapping[str, Any]) -> str:
        body = {"schema": MANIFEST_SCHEMA, "run_id": self.run_id, **dict(manifest)}
        if "code_commit" not in body:
            body["code_commit"] = code_commit()
        sha = canonical_sha256(body)
        tmp = self.root / ".run_manifest.tmp"
        self.root.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({**body, "manifest_sha256": sha}, fh, indent=2, sort_keys=True, ensure_ascii=False)
        os.replace(tmp, self.manifest_path)
        return sha

    def resume_index(self) -> dict[str, Any]:
        """Record hashes already on disk, per kind, in sequence order."""
        index: dict[str, Any] = {"run_id": self.run_id, "manifest_present": self.manifest_path.is_file()}
        for kind in RECORD_KINDS:
            kind_dir = self.root / kind
            files = sorted(p for p in kind_dir.iterdir() if p.suffix == ".json") if kind_dir.is_dir() else []
            index[kind] = {"count": len(files), "sha256": [p.stem.split("-")[-1] for p in files]}
        return index

    def write_index(self) -> dict[str, Any]:
        index = self.resume_index()
        tmp = self.root / ".resume_index.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=2, sort_keys=True)
        os.replace(tmp, self.index_path)
        return index


__all__ = ["MANIFEST_SCHEMA", "RECORD_KINDS", "RPRunStore", "RPRunStoreError", "code_commit"]
