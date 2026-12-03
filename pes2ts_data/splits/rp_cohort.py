"""V7.0 RP-RL interaction cohort (pointer to the frozen 5K pool prefix).

The cohort is *inherited*, never re-sampled: :func:`load_pilot_cohort` follows
``data/manifests/v7_rl_pilot_5k_v1.json`` to the parent ``v53mp_split_50k_ids_v1``
selector ``$.subsets.pool['5k']`` and verifies the frozen digests before any
id is handed out.  Failed / censored samples are retained (no backfill).

Inner split: the v5 runner owns the frozen rule
(``pes2ts_v5.data.curve_strata.v53mp_pool_split``).  ``pes2ts_data`` must not
import ``pes2ts_v5`` (one-way v5 -> data -> core), so :func:`inner_split` takes
the v5 splitter as an injected callable; :func:`numpy_inner_split` is a pure
numpy mirror whose equality with the v5 function is pinned in
``tests/v5/test_rp_cohort_split_parity.py``.

Roles: ``interaction_train`` and ``checkpoint_select`` only.  ``confirm`` is
SEALED and refused with a typed error (code ``SEALED_CONFIRM``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

COHORT_SCHEMA_VERSION = "pes2ts_rp_run_manifest_entries_v1"
PILOT_MANIFEST = Path("data/manifests/v7_rl_pilot_5k_v1.json")
PILOT_SCHEMA = "pes2ts_v7_rl_pilot_5k_v1"
EXPECTED_UNIQUE_IDS = 5000
EXPECTED_DEV = 589
EXPECTED_CONFIRM = 2000
ROLE_INTERACTION_TRAIN = "interaction_train"
ROLE_CHECKPOINT_SELECT = "checkpoint_select"
COHORT_ROLES = (ROLE_INTERACTION_TRAIN, ROLE_CHECKPOINT_SELECT)
SEALED_ROLES = ("confirm", "test", "holdout")
SPLIT_SEED_XOR = 0x5EED53
DEFAULT_INNER_VAL_FRACTION = 0.2


class RPCohortError(ValueError):
    """Typed rejection for cohort misuse (stable ``.code``)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise RPCohortError(code, detail)


def sha256_ids(ids: Sequence[str]) -> str:
    """Frozen digest: sha256('\\n'.join(ids)), no trailing newline."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class CurveRef:
    """Lightweight record: ``curve_id`` (+ ``node_index``/``direction`` the v5
    splitter also reads; one record per curve, so ``node_index`` is always 0)."""

    curve_id: str
    node_index: int = 0
    direction: str = "forward"


@dataclass(frozen=True, slots=True)
class RPCohort:
    manifest_path: Path
    manifest_sha256: str
    parent_path: Path
    parent_sha256: str
    ids: tuple[str, ...]
    ids_sha256: str
    canonical_reaction_groups: int
    dev_ids: frozenset[str]
    confirm_ids: frozenset[str]
    inner_split_function: str

    @property
    def size(self) -> int:
        return len(self.ids)

    def curve_refs(self) -> list[CurveRef]:
        return [CurveRef(curve_id=c) for c in self.ids]


@dataclass(frozen=True, slots=True)
class InnerSplit:
    seed: int
    inner_val_fraction: float
    function: str
    interaction_train: tuple[str, ...]
    checkpoint_select: tuple[str, ...]

    @property
    def roles(self) -> dict[str, tuple[str, ...]]:
        return {ROLE_INTERACTION_TRAIN: self.interaction_train,
                ROLE_CHECKPOINT_SELECT: self.checkpoint_select}


Splitter = Callable[..., "tuple[list[int], list[int]]"]


def _load_json(path: Path) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RPCohortError("MANIFEST_UNREADABLE", f"{path}: {exc}") from exc
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RPCohortError("MANIFEST_INVALID", f"{path}: {exc}") from exc
    return doc, hashlib.sha256(raw).hexdigest()


def _resolve(path: str, manifest_path: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    # Manifest paths are repo-relative ("data/manifests/...").
    repo_root = manifest_path.resolve().parents[2]
    return repo_root / p


def load_pilot_cohort(manifest_path: str | Path = PILOT_MANIFEST,
                      *, repo_root: str | Path | None = None) -> RPCohort:
    """Follow the frozen pointer manifest and validate every digest."""
    path = Path(manifest_path)
    if not path.is_absolute() and repo_root is not None:
        path = Path(repo_root) / path
    _require(path.is_file(), "MANIFEST_MISSING", str(path))
    doc, manifest_sha = _load_json(path)
    _require(doc.get("schema") == PILOT_SCHEMA, "MANIFEST_SCHEMA", str(doc.get("schema")))
    _require(doc.get("status") == "frozen_pointer", "MANIFEST_STATUS", str(doc.get("status")))
    parent = doc["parent"]
    parent_path = _resolve(parent["path"], path)
    _require(parent_path.is_file(), "PARENT_MISSING", str(parent_path))
    pdoc, parent_sha = _load_json(parent_path)
    _require(parent_sha == parent["sha256"], "PARENT_SHA_MISMATCH",
             f"disk {parent_sha} != manifest {parent['sha256']}")
    selector = parent["selector"]
    _require(selector == "$.subsets.pool['5k']", "SELECTOR_UNSUPPORTED", selector)
    ids_raw = pdoc["subsets"]["pool"]["5k"]
    _require(all(isinstance(i, str) and i for i in ids_raw), "IDS_INVALID", "non-string id")
    ids = tuple(ids_raw)
    _require(len(ids) == EXPECTED_UNIQUE_IDS, "COHORT_SIZE",
             f"expected {EXPECTED_UNIQUE_IDS}, got {len(ids)}")
    _require(len(set(ids)) == len(ids), "IDS_NOT_UNIQUE", "duplicate ids in pool['5k']")
    ids_sha = sha256_ids(ids)
    _require(ids_sha == doc["ids_sha256_join_newline_no_trailing"], "IDS_SHA_MISMATCH",
             f"disk {ids_sha} != manifest {doc['ids_sha256_join_newline_no_trailing']}")
    dev = frozenset(pdoc["subsets"]["dev"])
    confirm = frozenset(pdoc["subsets"]["confirm"])
    _require(len(dev) == EXPECTED_DEV and len(confirm) == EXPECTED_CONFIRM, "SPLIT_SIZES",
             f"dev={len(dev)} confirm={len(confirm)}")
    leak_dev, leak_confirm = set(ids) & dev, set(ids) & confirm
    _require(not leak_dev, "DEV_LEAK", f"{len(leak_dev)} ids intersect dev")
    _require(not leak_confirm, "CONFIRM_LEAK", f"{len(leak_confirm)} ids intersect confirm")
    counts = doc["counts"]
    _require(counts["intersection_dev"] == 0 and counts["intersection_confirm"] == 0,
             "MANIFEST_COUNTS", "manifest reports a non-zero intersection")
    pool50 = pdoc["subsets"]["pool"].get("50k", [])
    _require(not pool50 or tuple(pool50[: len(ids)]) == ids, "NOT_PREFIX_OF_50K",
             "pool['5k'] is no longer a strict prefix of pool['50k']")
    return RPCohort(
        manifest_path=path, manifest_sha256=manifest_sha, parent_path=parent_path,
        parent_sha256=parent_sha, ids=ids, ids_sha256=ids_sha,
        canonical_reaction_groups=int(counts["canonical_reaction_groups"]),
        dev_ids=dev, confirm_ids=confirm,
        inner_split_function=str(doc["inner_split"]["function"]),
    )


def numpy_inner_split(ids: Sequence[str], *, seed: int,
                      inner_val_fraction: float = DEFAULT_INNER_VAL_FRACTION
                      ) -> tuple[list[str], list[str]]:
    """Pure-numpy mirror of ``v53mp_pool_split`` on a 1:1 curve/id cohort.

    curves = sorted(set(ids)); rng = RandomState(seed ^ 0x5EED53); shuffle;
    n_val = max(1, round(f * n)) clamped to n-1; val = first n_val shuffled
    curves; both id lists returned sorted.
    """
    curves = sorted({str(c) for c in ids})
    _require(len(curves) >= 2, "SPLIT_CURVES", f"need >=2 curves, got {len(curves)}")
    rng = np.random.RandomState(int(seed) ^ SPLIT_SEED_XOR)
    shuffled = list(curves)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(float(inner_val_fraction) * len(shuffled))))
    n_val = min(n_val, len(shuffled) - 1)
    val_curves = set(shuffled[:n_val])
    return (sorted(c for c in curves if c not in val_curves),
            sorted(c for c in curves if c in val_curves))


def inner_split(cohort: RPCohort, seed: int, splitter: Splitter | None = None, *,
                inner_val_fraction: float = DEFAULT_INNER_VAL_FRACTION) -> InnerSplit:
    """Curve-level 80/20 split of the cohort (curve == id in the current store).

    ``splitter`` is the v5 function ``v53mp_pool_split(records, pool_curve_ids=,
    seed=, inner_val_fraction=)`` returning ``(train_positions, val_positions)``.
    Without it the pure-numpy mirror is used (parity is pinned by tests/v5).
    """
    _require(0.0 < inner_val_fraction < 1.0, "SPLIT_FRACTION", str(inner_val_fraction))
    if splitter is None:
        train, val = numpy_inner_split(cohort.ids, seed=seed,
                                       inner_val_fraction=inner_val_fraction)
    else:
        refs = cohort.curve_refs()
        tr_pos, va_pos = splitter(refs, pool_curve_ids=list(cohort.ids), seed=int(seed),
                                  inner_val_fraction=float(inner_val_fraction))
        train = sorted(refs[p].curve_id for p in tr_pos)
        val = sorted(refs[p].curve_id for p in va_pos)
    _require(not (set(train) & set(val)), "SPLIT_OVERLAP", "train/val share a curve")
    _require(len(train) + len(val) == cohort.size, "SPLIT_INCOMPLETE",
             f"{len(train)}+{len(val)} != {cohort.size}")
    _require(train and val, "SPLIT_EMPTY_SIDE", "both sides must be non-empty")
    return InnerSplit(seed=int(seed), inner_val_fraction=float(inner_val_fraction),
                      function=cohort.inner_split_function,
                      interaction_train=tuple(train), checkpoint_select=tuple(val))


def _entry(role: str, ids: tuple[str, ...]) -> dict[str, Any]:
    return {"role": role, "count": len(ids), "ids": list(ids), "sha256": sha256_ids(ids),
            "digest_input": "sha256('\\n'.join(sorted(ids))), no trailing newline",
            "retain_failed_and_censored": True, "backfill": None}


def write_run_manifest_entries(cohort: RPCohort, split: InnerSplit, *,
                               out_path: str | Path | None = None,
                               roles: Sequence[str] = COHORT_ROLES,
                               extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Exact id lists + digests for a run manifest.  ``confirm`` is refused."""
    _require(split.roles and set(split.roles).issubset({ROLE_INTERACTION_TRAIN,
                                                       ROLE_CHECKPOINT_SELECT}),
             "SPLIT_ROLE_UNKNOWN", str(sorted(split.roles)))
    for role in roles:
        if role in SEALED_ROLES:
            raise RPCohortError("SEALED_CONFIRM",
                                f"role {role!r} is sealed; RP cohort roles={list(COHORT_ROLES)}")
        _require(role in COHORT_ROLES, "ROLE_UNKNOWN", f"{role!r} not in {COHORT_ROLES}")
    entries = {role: _entry(role, split.roles[role]) for role in roles}
    doc: dict[str, Any] = {
        "schema_version": COHORT_SCHEMA_VERSION,
        "cohort": {
            "manifest_path": cohort.manifest_path.as_posix(),
            "manifest_sha256": cohort.manifest_sha256,
            "parent_path": cohort.parent_path.as_posix(),
            "parent_sha256": cohort.parent_sha256,
            "selector": "$.subsets.pool['5k']",
            "ids_sha256": cohort.ids_sha256,
            "unique_ids": cohort.size,
            "canonical_reaction_groups": cohort.canonical_reaction_groups,
            "role": "RL interaction/development cohort (NOT a test set)",
        },
        "inner_split": {"function": split.function, "seed": split.seed,
                        "inner_val_fraction": split.inner_val_fraction,
                        "ratio": "80/20" if split.inner_val_fraction == 0.2 else None},
        "entries": entries,
        "sealed_roles": list(SEALED_ROLES),
    }
    if extra:
        doc["extra"] = dict(extra)
    if out_path is not None:
        Path(out_path).write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n",
                                  encoding="utf-8")
    return doc


__all__ = [
    "COHORT_ROLES", "COHORT_SCHEMA_VERSION", "DEFAULT_INNER_VAL_FRACTION", "CurveRef",
    "EXPECTED_CONFIRM", "EXPECTED_DEV", "EXPECTED_UNIQUE_IDS", "PILOT_MANIFEST",
    "PILOT_SCHEMA", "ROLE_CHECKPOINT_SELECT", "ROLE_INTERACTION_TRAIN", "SEALED_ROLES",
    "SPLIT_SEED_XOR", "InnerSplit", "RPCohort", "RPCohortError",
    "inner_split", "load_pilot_cohort", "numpy_inner_split", "sha256_file",
    "sha256_ids", "write_run_manifest_entries",
]
