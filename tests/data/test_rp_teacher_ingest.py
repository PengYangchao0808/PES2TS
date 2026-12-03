"""Wave 1-B ingest tests: ``pes2ts_data.ingest.rp_irc_teacher`` with a fake truth bridge.

The real quarantined truth and the real audit log are never touched: the
bridge module attribute of the ingest is monkeypatched with a recording fake
that writes ``truth_access_log.jsonl`` the way ``truth_reader`` does.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pes2ts_core.evaluation.causal_alignment import CausalAlignmentConfig
from pes2ts_core.evaluation.curve_metrics import teacher_at_step
from pes2ts_core.utils.hashing import sha256_file
from pes2ts_data import ingest
from pes2ts_data.ingest import rp_irc_teacher as ingest_mod
from pes2ts_data.ingest.rp_irc_teacher import CALLER, RPTeacherIngestError, build_teacher_bundle
from pes2ts_data.readers import rp_teacher
from pes2ts_data.readers.rp_teacher import RPTeacherReader, RPTeacherReadError
from pes2ts_data.splits.policy import SplitViolation

RID = "RXN_0000000007"
METHOD = "B3LYP-D3/TZVP"
Z = [6, 6, 8]


def _frames() -> np.ndarray:
    """[TS, side_a (5 frames, +x), side_b (5 frames, -x)] of a 3-atom system."""
    frames = np.zeros((11, 3, 3))
    frames[:, 1, 0] = 1.0
    frames[:, 2, 1] = 1.0
    for k in range(1, 6):
        frames[k, 0, 0] = 0.1 * k          # side a: atom 0 slides +x
    for j, k in enumerate(range(6, 11), start=1):
        frames[k, 0, 1] = 0.1 * j          # side b: atom 0 slides +y
    return frames


class FakeBridge:
    def __init__(self, manifests: Path, *, level: str | None = None, ts_numbers=None, ts_xyz=None):
        self.manifests = manifests
        self.level = level
        self.ts_numbers = Z if ts_numbers is None else ts_numbers
        self.ts_xyz = _frames()[0] if ts_xyz is None else ts_xyz
        self.calls: list[str] = []

    def _log(self, function: str, reaction_id: str) -> None:
        self.manifests.mkdir(parents=True, exist_ok=True)
        with (self.manifests / "truth_access_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"function": function, "reaction_id": reaction_id,
                                     "caller": CALLER}) + "\n")

    def load_irc_index(self, *, manifests_dir=None, **_):
        self.calls.append("index")
        self._log("load_irc_index", "<index>")
        row = {"reaction_id": RID, "n_atoms": 3, "n_frames": 11, "ts_index": 0}
        if self.level is not None:
            row["level"] = self.level
        return [row]

    def load_irc_frames(self, reaction_id, *, manifests_dir=None, caller=None, **_):
        self.calls.append(f"frames:{reaction_id}:{caller}")
        self._log("load_irc_frames", reaction_id)
        return {"reaction_id": reaction_id, "n_atoms": 3, "n_frames": 11, "has_forces": False,
                "coordinates": _frames(), "EHG": None, "atomic_numbers": Z}

    def load_ts_geometry(self, reaction_id, *, manifests_dir=None, caller=None, **_):
        self.calls.append(f"ts:{reaction_id}")
        self._log("load_ts_geometry", reaction_id)
        return {"reaction_id": reaction_id, "atomic_numbers": self.ts_numbers,
                "coordinates": self.ts_xyz, "charge": 0, "multiplicity": 1}


@pytest.fixture
def fake(monkeypatch, tmp_path) -> FakeBridge:
    bridge = FakeBridge(tmp_path / "manifests")
    bridge.DEFAULT_MANIFESTS_DIR = bridge.manifests
    monkeypatch.setattr(ingest_mod, "truth_bridge", bridge)
    return bridge


def _build(fake: FakeBridge, tmp_path: Path, rid=RID, **kwargs) -> dict:
    fake.calls.clear()
    return build_teacher_bundle([rid], split="train", out_dir=tmp_path / "bundle", method=METHOD,
                                manifests_dir=fake.manifests, **kwargs)


# ---------------------------------------------------------------------------
# authorization before any read
# ---------------------------------------------------------------------------


def test_confirm_split_is_refused_before_any_read(fake, tmp_path):
    with pytest.raises(SplitViolation) as excinfo:
        build_teacher_bundle([RID], split="confirm", out_dir=tmp_path / "b", method=METHOD,
                             manifests_dir=fake.manifests)
    assert excinfo.value.code == "SEALED_SPLIT_ACCESS"
    assert fake.calls == []
    assert not (tmp_path / "b").exists()


def test_unknown_and_unauthorized_splits_are_refused(fake, tmp_path):
    for split, code in (("train_fit", "UNKNOWN_SPLIT"), ("", "UNKNOWN_SPLIT"),
                        ("valid", "SPLIT_NOT_AUTHORIZED"), ("test", "SPLIT_NOT_AUTHORIZED"),
                        ("id_dev", "SPLIT_NOT_AUTHORIZED")):
        with pytest.raises((SplitViolation, RPTeacherIngestError)) as excinfo:
            build_teacher_bundle([RID], split=split, out_dir=tmp_path / "b", method=METHOD,
                                 manifests_dir=fake.manifests)
        assert excinfo.value.code == code, split
    assert fake.calls == []


# ---------------------------------------------------------------------------
# bundle build, access log, round trip
# ---------------------------------------------------------------------------


def test_build_writes_access_log_and_reader_round_trip(fake, tmp_path):
    manifest = _build(fake, tmp_path)
    assert fake.calls[0] == "index"                       # audited reads, caller recorded
    assert f"frames:{RID}:{CALLER}" in fake.calls and f"ts:{RID}" in fake.calls
    log = tmp_path / "manifests" / "truth_access_log.jsonl"
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert {row["function"] for row in lines} == {"load_irc_index", "load_irc_frames", "load_ts_geometry"}
    assert all(row["caller"] == CALLER for row in lines)
    assert manifest["access_log_ref"] == f"truth_access_log.jsonl#{sha256_file(log)}"
    assert manifest["method"] == METHOD and manifest["method_verified"] is False
    assert [c["reference_irc_id"] for c in manifest["curves"]] == [f"{RID}::side_a", f"{RID}::side_b"]
    assert len(manifest["bundle_sha256"]) == 64

    reader = RPTeacherReader(tmp_path / "bundle", expected_method=METHOD, expected_atomic_numbers=tuple(Z))
    assert reader.reference_ids == (f"{RID}::side_a", f"{RID}::side_b")
    bundles = reader.load_all()
    for bundle in bundles:
        assert bundle.bundle_sha256 == manifest["bundle_sha256"]
        assert bundle.method == METHOD and bundle.reference_access_log_ref == manifest["access_log_ref"]
        assert bundle.curve.n_frames == 6 and bundle.curve.n_atoms == 3
        assert bundle.curve.frames[-1] == pytest.approx(_frames()[0])      # s = 1 is the TS
        assert bundle.curve.s[0] == 0.0 and bundle.curve.s[-1] == 1.0
        assert bundle.atom_order_sha256 == manifest["curves"][0]["atom_order_sha256"]
    a, b = bundles
    assert a.curve.arc_length == pytest.approx(b.curve.arc_length)
    rec = teacher_at_step(a, {"xyz": a.curve.interpolate(0.1)[None], "active_mask": [True, True, True],
                              "atomic_numbers": a.curve.atomic_numbers},
                          alignment=CausalAlignmentConfig())
    assert rec.reference_access_log_ref == manifest["access_log_ref"]
    # a second build is deterministic (same content shas, same bundle sha)
    again = _build(fake, tmp_path / "second")
    assert [c["content_sha256"] for c in again["curves"]] == [c["content_sha256"] for c in manifest["curves"]]
    assert again["bundle_sha256"] != manifest["bundle_sha256"]   # access_log_ref differs (log grew)


def test_single_branch_and_level_column(fake, tmp_path):
    frames = _frames()
    frames[6:, 0, :] = 0.0
    for k in range(1, 11):                                 # one continuous side: atom 0 slides +x
        frames[k, 0, 0] = 0.1 * k
    fake.load_irc_frames = lambda reaction_id, **kw: {"reaction_id": reaction_id, "n_atoms": 3,
                                                      "n_frames": 11, "coordinates": frames,
                                                      "atomic_numbers": Z}
    fake.level = METHOD
    manifest = _build(fake, tmp_path)
    assert [c["reference_irc_id"] for c in manifest["curves"]] == [f"{RID}::side_a"]
    assert manifest["method_verified"] is True
    assert manifest["curves"][0]["n_frames"] == 11


# ---------------------------------------------------------------------------
# identity / method / atom number / atom order verification
# ---------------------------------------------------------------------------


def test_identity_mismatches_are_typed(fake, tmp_path):
    fake.level = "wB97X-D3"
    with pytest.raises(RPTeacherIngestError) as excinfo:
        _build(fake, tmp_path)
    assert excinfo.value.code == "METHOD_MISMATCH"

    fake2 = FakeBridge(fake.manifests, ts_numbers=[6, 6, 7])
    ingest_mod.truth_bridge = fake2
    try:
        with pytest.raises(RPTeacherIngestError) as excinfo:
            _build(fake2, tmp_path)
        assert excinfo.value.code == "ATOM_NUMBER_MISMATCH"
    finally:
        ingest_mod.truth_bridge = fake

    permuted = _frames()[0][[1, 0, 2]]                     # atom order swapped in the TS row
    fake3 = FakeBridge(fake.manifests, ts_xyz=permuted)
    ingest_mod.truth_bridge = fake3
    try:
        with pytest.raises(RPTeacherIngestError) as excinfo:
            _build(fake3, tmp_path / "b3")
        assert excinfo.value.code == "ATOM_ORDER_MISMATCH"
    finally:
        ingest_mod.truth_bridge = fake

    with pytest.raises(RPTeacherIngestError) as excinfo:
        build_teacher_bundle([RID], split="train", out_dir=tmp_path / "b4", method="",
                             manifests_dir=fake.manifests)
    assert excinfo.value.code == "METHOD_MISSING"
    fake.level = None
    with pytest.raises(RPTeacherIngestError) as excinfo:
        build_teacher_bundle([RID, RID], split="train", out_dir=tmp_path / "b5", method=METHOD,
                             manifests_dir=fake.manifests)
    assert excinfo.value.code == "REACTION_DUPLICATE"
    assert not (tmp_path / "b5" / "bundle_manifest.json").exists()


def test_reader_rejects_tampering(fake, tmp_path):
    manifest = _build(fake, tmp_path)
    bundle_dir = tmp_path / "bundle"
    entry = manifest["curves"][0]
    path = bundle_dir / entry["file"]
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["frames"] = arrays["frames"] + 0.01
    np.savez(path, **arrays)
    reader = RPTeacherReader(bundle_dir)
    with pytest.raises(RPTeacherReadError) as excinfo:
        reader.load(entry["reference_irc_id"])
    assert excinfo.value.code == "CURVE_SHA_MISMATCH"
    with pytest.raises(RPTeacherReadError) as excinfo:
        reader.load("RXN_0000000007::side_z")
    assert excinfo.value.code == "REFERENCE_UNKNOWN"
    with pytest.raises(RPTeacherReadError) as excinfo:
        RPTeacherReader(bundle_dir, expected_method="HF").load(entry["reference_irc_id"])
    assert excinfo.value.code == "CURVE_SHA_MISMATCH"   # file tampered first, identity checked after
    with pytest.raises(RPTeacherReadError) as excinfo:
        RPTeacherReader(bundle_dir, expected_method="HF").load(manifest["curves"][1]["reference_irc_id"])
    assert excinfo.value.code == "METHOD_MISMATCH"
    reader2 = RPTeacherReader(bundle_dir, expected_atomic_numbers=(6, 6, 8, 1))
    with pytest.raises(RPTeacherReadError) as excinfo:
        reader2.load(manifest["curves"][1]["reference_irc_id"])
    assert excinfo.value.code == "ATOM_NUMBER_MISMATCH"
    # tampered manifest: bundle sha mismatch
    doc = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    doc["method"] = "tampered"
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RPTeacherReadError) as excinfo:
        RPTeacherReader(bundle_dir)
    assert excinfo.value.code == "BUNDLE_SHA_MISMATCH"
    with pytest.raises(RPTeacherReadError) as excinfo:
        RPTeacherReader(tmp_path / "missing")
    assert excinfo.value.code == "BUNDLE_MISSING"


def test_reader_never_imports_truth_bridge_and_r1_packaging():
    source = Path(rp_teacher.__file__).read_text(encoding="utf-8")
    assert "import truth_bridge" not in source and "from pes2ts_data import truth_bridge" not in source
    for package in (ingest, __import__("pes2ts_data.readers", fromlist=["__init__"])):
        text = Path(package.__file__).read_text(encoding="utf-8")
        assert "rp_irc_teacher" not in text and "rp_teacher" not in text
        assert all(name not in package.__all__ for name in ("rp_irc_teacher", "rp_teacher"))
    # importing the reader (the training-side loader) never loads the R1 bridge
    code = ("import sys; import pes2ts_data.readers.rp_teacher; "
            "assert 'pes2ts_data.truth_bridge' not in sys.modules")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
