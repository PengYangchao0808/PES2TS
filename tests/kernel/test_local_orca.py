"""Local ORCA executor: input compiler, parser (real 6.1.1 fixtures + hand-written), evidence.

Offline: every parser/validator test runs on the recorded real outputs under
``tests/kernel/fixtures/local_orca``.  Real runs are marked ``orca`` and
gated by ``PES2TS_ORCA_EXECUTABLE``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from pes2ts_core.contracts.rp_actions import RPBudget, RPPhysicalStateV1
from pes2ts_core.contracts.rp_records import canonical_sha256
from pes2ts_core.contracts.rp_relax import (
    RelaxBackend,
    RelaxBackendError,
    RPPhysicsConfigV1,
    build_relax_request,
)
from pes2ts_core.generation.planning.rp_shield import decide_action
from pes2ts_core.integration.local_orca import (
    LocalOrcaRelaxBackend,
    NativeLauncher,
    OrcaRequestError,
    OrcaSemaphore,
    RawRun,
    WslLauncher,
    build_evidence,
    build_orca_input,
    constraint_block,
    default_launcher,
    parse_engrad,
    parse_orca_output,
    parse_property,
    validate_evidence,
)
from pes2ts_core.integration.local_orca import runner as runner_mod
from pes2ts_core.integration.local_orca.request_builder import scratch_dirname

FIX = Path(__file__).parent / "fixtures" / "local_orca"
CONVERGED = FIX / "h2co_gfn2_converged"
MAXITER = FIX / "h2o_gfn2_maxiter"


def _read(d: Path, name: str) -> str:
    return (d / name).read_text(encoding="utf-8", errors="replace")


def _input_geometry(d: Path) -> tuple[list[int], np.ndarray, int, int]:
    text = _read(d, "job.inp")
    charge_s, mult_s, body = re.search(r"\* xyz (-?\d+) (\d+)\n(.*?)\n\*", text, flags=re.S).groups()
    symbols = {"H": 1, "C": 6, "N": 7, "O": 8}
    z, xyz = [], []
    for line in body.splitlines():
        parts = line.split()
        z.append(symbols[parts[0]] if parts[0].isalpha() else int(parts[0]))
        xyz.append([float(v) for v in parts[1:4]])
    return z, np.asarray(xyz), int(charge_s), int(mult_s)


def _parse(d: Path, **kw) -> object:
    return parse_orca_output(_read(d, "job.out"), engrad=_read(d, "job.engrad"), xyz=_read(d, "job.xyz"),
                             trj=_read(d, "job_trj.xyz"), property_text=_read(d, "job.property.txt"),
                             exit_code=0, **kw)


def _request(d: Path, active: list[int], **config_kw) -> dict:
    z, xyz, charge, mult = _input_geometry(d)
    state = RPPhysicalStateV1(
        reaction_id="RXN_FIX", episode_id="RXN_FIX:ep", step_id=0, atomic_numbers=tuple(z), xyz=xyz,
        charge=charge, multiplicity=mult, reaction_graph_ref="f" * 64,
        active_mask=tuple(i in active for i in range(len(z))),
        budget_remaining=RPBudget(steps=48, gradient_calls=100, cpu_seconds=60.0, wall_seconds=120.0))
    action = decide_action(state, state.action_space(), np.zeros_like(xyz), mean=0.0, std=0.01)
    return build_relax_request(state, action, RPPhysicsConfigV1(**config_kw))


# ---------------------------------------------------------------- request builder


def test_input_deck_uses_verified_keywords_and_freezes_active_atoms() -> None:
    deck = build_orca_input(_request(CONVERGED, [2, 3]))
    assert deck.startswith("! GFN2-XTB EnGrad Opt LooseOpt\n")
    assert "%pal nprocs 1 end" in deck and "MaxIter 25" in deck
    assert "{ C 2 C }" in deck and "{ C 3 C }" in deck and "end" in deck
    assert "* xyz 0 1" in deck and deck.rstrip().endswith("*")
    assert constraint_block([3, 2, 2], maxiter=7).count("{ C") == 2  # duplicates/sorted
    with pytest.raises(OrcaRequestError):
        build_orca_input(_request(CONVERGED, [2, 3], method="B3LYP"))
    name = scratch_dirname(_request(CONVERGED, [2, 3]))
    assert name.endswith("_a1") and re.fullmatch(r"[0-9a-f]{16}_a1", name)  # filesystem-safe


def test_runner_template_has_no_nested_quote_conflict_and_semaphore() -> None:
    inner = runner_mod._INNER.format(job="job", orca=runner_mod.ORCA_PATH,
                                     time=runner_mod._time_wrapper(True, "job"))
    assert "-f \"%U %S\" -o job.cpu" in inner and "'%U" not in inner
    script = runner_mod._OUTER.format(dir="/tmp/x", job="job", inner=inner)
    assert script.count("'") == 2 and script.rstrip().endswith("'")  # exactly one quoted inner script
    assert "setsid -w bash -c" in script and "ORCA_NUM_THREADS=1" in script
    assert runner_mod._parse_cpu(b"0.03 0.10\n") == pytest.approx(0.13)
    assert runner_mod._parse_cpu(b"Command exited with non-zero status 11\n0.00 0.06") == pytest.approx(0.06)
    assert runner_mod._parse_cpu(None) is None and runner_mod._parse_cpu(b"garbage") is None
    sem = OrcaSemaphore(max_workers=2)
    with sem, sem:
        pass
    with pytest.raises(ValueError):
        OrcaSemaphore(max_workers=0)
    assert isinstance(default_launcher(), WslLauncher if os.name == "nt" else NativeLauncher)
    assert isinstance(LocalOrcaRelaxBackend(), RelaxBackend)
    assert LocalOrcaRelaxBackend.name == "local_orca_6_1_1" and LocalOrcaRelaxBackend.kind == "real"


# ---------------------------------------------------------------- parser (real fixtures)


def test_parse_real_converged_fixture() -> None:
    run = _parse(CONVERGED)
    assert run.status == "CONVERGED" and run.error is None
    assert run.diagnostics["frame_source"] == "job.property.txt:GeometryIndex 4"  # final SP after convergence
    assert not run.diagnostics["engrad_coords_stale"]
    assert run.opt_converged and run.scf_converged and run.same_frame
    assert run.energy == pytest.approx(-7.175542443910)
    assert run.xyz.shape == (4, 3) and run.gradient.shape == (4, 3)
    assert run.n_iterations == 3 and run.n_energy_eval == 4 and run.n_gradient_eval == 3
    assert run.frame_max_dev_a is not None and run.frame_max_dev_a < 1e-6
    assert run.orca_wall_seconds == pytest.approx(0.278)
    assert run.charges is None and run.wbo is None  # xTB path prints neither
    # frozen H atoms did not move in the raw frame (7e-8 Å = Bohr round-trip)
    _, start, _, _ = _input_geometry(CONVERGED)
    assert np.max(np.abs(run.xyz[2:] - start[2:])) < 1e-4
    assert np.max(np.abs(run.xyz[:2] - start[:2])) > 0.02  # C/O relaxed
    en = parse_engrad(_read(CONVERGED, "job.engrad"))
    assert np.allclose(en["xyz_bohr"] * 0.529177210903, run.xyz, atol=1e-6)
    with pytest.raises(ValueError):
        parse_engrad("#\n#\n 4\n#\n#\n -1.0\n#\n#\n 1.0\n")


def test_exit_zero_without_convergence_is_maxiter_soft_never_converged() -> None:
    out = _read(MAXITER, "job.out")
    run = _parse(MAXITER)
    assert run.status == "MAXITER_SOFT" and not run.opt_converged and run.scf_converged
    assert run.n_iterations == 1 and run.energy == pytest.approx(-5.008657304640)
    # real ORCA 6.1.1 behaviour: engrad holds the *predicted* step next to the last evaluated E/g;
    # the frame is bound through job.property.txt to the last evaluated (initial) geometry
    assert run.diagnostics["engrad_coords_stale"] and not run.same_frame
    assert run.diagnostics["frame_source"] == "job.property.txt:GeometryIndex 1"
    _, start, _, _ = _input_geometry(MAXITER)
    assert np.allclose(run.xyz, start, atol=1e-6) and run.frame_max_dev_a == pytest.approx(0.127, abs=1e-3)
    # without the property binding the stale engrad coordinates are a hard frame error
    bare = parse_orca_output(out, engrad=_read(MAXITER, "job.engrad"), xyz=_read(MAXITER, "job.xyz"), exit_code=0)
    assert bare.status == "PARSER_FAIL" and bare.error["code"] == "FRAME_MISMATCH"
    stripped = out.replace("The optimization has not yet converged - more geometry cycles are needed", "")
    assert parse_orca_output(stripped, engrad=_read(MAXITER, "job.engrad"), xyz=_read(MAXITER, "job.xyz"),
                             exit_code=0).status == "PARSER_FAIL"
    assert _parse(MAXITER, timed_out=True).status == "TIMEOUT"
    prop = parse_property(_read(MAXITER, "job.property.txt"))
    assert [f["index"] for f in prop] == [1] and prop[0]["scf_converged"] is True
    assert [f["index"] for f in parse_property(_read(CONVERGED, "job.property.txt"))] == [1, 2, 3, 4]


# ---------------------------------------------------------------- parser (hand-written)

_OUT_HEAD = "\n".join([
    "  ***********************************", "* Starting time: x", "  ***********************************", "",
])
_ENERGY = "FINAL SINGLE POINT ENERGY      -5.070544381950\n"
_CONVERGED = "                    ***        THE OPTIMIZATION HAS CONVERGED     ***\n"


def _grad_block(n: int = 2) -> str:
    rows = "".join(f"   {i + 1}  X  :    0.000000000   {0.1 * i:.9f}  -0.000000000\n" for i in range(n))
    return f"CARTESIAN GRADIENT\n------------------\n\n{rows}"


def _xyz_block(coords: list[tuple[float, float, float]]) -> str:
    rows = "".join(f"  X  {c[0]:.8f}  {c[1]:.8f}  {c[2]:.8f}\n" for c in coords)
    return f"CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n{rows}\n"


def test_hand_written_failures_are_typed() -> None:
    charges = ("MULLIKEN ATOMIC CHARGES\n----------------\n\n  0 C :  -0.123456\n  1 O :   0.123456\n\n"
               "WIBERG LOEWDIN BOND INDICES\n----------------\n\n  0( C) -  1( O) :   0.987654\n\n")
    coords = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.2)]
    good = (_OUT_HEAD + _ENERGY + _grad_block() + _xyz_block(coords) + charges + _CONVERGED
            + "****ORCA TERMINATED NORMALLY****\nTOTAL RUN TIME: 0 days 0 hours 0 minutes 1 seconds 500 msec\n")
    run = parse_orca_output(good, exit_code=0)
    assert run.status == "CONVERGED" and run.charges is not None and run.wbo == {"0-1": 0.987654}
    assert run.orca_wall_seconds == pytest.approx(1.5) and run.orca_cpu_proxy_seconds is None
    assert parse_orca_output(good.replace("ORCA TERMINATED NORMALLY", "SCF NOT CONVERGED AFTER  50 CYCLES"),
                             exit_code=0).status == "SCF_FAIL"  # an SCF failure marker wins over the converged flag
    scf = _OUT_HEAD + "SCF NOT CONVERGED AFTER  50 CYCLES\n" + "****ORCA TERMINATED NORMALLY****\n"
    assert parse_orca_output(scf, exit_code=0).status == "SCF_FAIL"
    inp = _OUT_HEAD + "  INPUT ERROR\nUNRECOGNIZED OR DUPLICATED KEYWORD(S) IN SIMPLE INPUT LINE\n"
    bad = parse_orca_output(inp, exit_code=11)
    assert bad.status == "PARSER_FAIL" and bad.error["stage"] == "input"
    geom = _OUT_HEAD + "ERROR: atoms too close\n" + "****ORCA TERMINATED ABNORMALLY****\n"
    assert parse_orca_output(geom, exit_code=10).status == "GEOMETRY_FAIL"
    assert parse_orca_output(_OUT_HEAD + _ENERGY, exit_code=0).status == "PARSER_FAIL"  # no frame/gradient
    assert parse_orca_output(_OUT_HEAD + _ENERGY + _grad_block() + _xyz_block(coords) + " Sum of individual times          ...        0.162 sec (=   0.003 min)\n",
                             exit_code=139).status == "PARSER_FAIL"  # crash exit
    mismatch = parse_orca_output(good, engrad="#\n 2\n -5.070544381950\n 0.0\n0.0\n0.0\n0.0\n0.0\n0.0\n 6 0.0 0.0 0.0\n 8 0.0 0.0 3.0\n",
                                 exit_code=0)
    assert mismatch.status == "PARSER_FAIL" and mismatch.error["code"] == "FRAME_MISMATCH"
    # engrad with the documented 3N count line is tolerated
    documented = "#\n 2\n -1.5\n 6\n0.0\n0.0\n0.0\n0.0\n0.0\n0.0\n 6 0.0 0.0 0.0\n 8 0.0 0.0 1.0\n"
    assert parse_engrad(documented)["gradient"].shape == (2, 3)


# ---------------------------------------------------------------- evidence + validator


def test_build_and_validate_real_evidence() -> None:
    request = _request(CONVERGED, [2, 3])
    raw = RawRun(0, "", {}, 1.31, 0.15, False, False, None)
    run = _parse(CONVERGED)
    evidence = build_evidence(run, request, wall_seconds=raw.wall_seconds, cpu_seconds=raw.cpu_seconds,
                              cpu_source="/usr/bin/time user+sys", raw=raw)
    assert evidence["kind"] == "real" and evidence["engine"] == "orca" and evidence["method"] == "GFN2-XTB"
    assert evidence["physics_version"] == "local_orca_6_1_1_gfn2xtb_v1"
    assert evidence["energy_frame_id"] == evidence["gradient_frame_id"] == "final"
    assert evidence["frame_source"] == "job.property.txt:GeometryIndex 4" and not evidence["engrad_coords_stale"]
    assert validate_evidence(evidence, request, constraint_epsilon_a=1e-4) == []
    drifted = np.asarray(evidence["xyz"], dtype=np.float64)
    drifted[3] += [0.0, 0.0, 5e-3]  # a frozen H atom moved beyond epsilon
    tampered = dict(evidence, xyz=drifted.tolist())
    assert any("frozen active atoms moved" in i for i in validate_evidence(tampered, request, constraint_epsilon_a=1e-4))
    failed = build_evidence(parse_orca_output(_OUT_HEAD + "SCF NOT CONVERGED\n", exit_code=0), request,
                            wall_seconds=1.0, cpu_seconds=None, cpu_source="none")
    assert failed["status"] == "SCF_FAIL" and failed["error"]["source"] == "orca"
    assert failed["xyz"] is None and failed["energy"] is None
    assert validate_evidence(failed, request, constraint_epsilon_a=1e-4) == []
    assert canonical_sha256(failed)  # JSON-safe
    assert validate_evidence(dict(evidence, kind="fake"), request, constraint_epsilon_a=1e-4)


def test_backend_rejects_invalid_requests_and_unavailable_launcher() -> None:
    request = _request(CONVERGED, [2, 3])
    broken = dict(request, attempt_id=3)
    with pytest.raises(RelaxBackendError) as exc:
        LocalOrcaRelaxBackend().submit(broken)
    assert exc.value.code == "REQUEST_INVALID"
    with pytest.raises(RelaxBackendError) as exc:
        LocalOrcaRelaxBackend(evidence_dir=FIX, keep_fraction=2.0)
    assert exc.value.code == "KEEP_FRACTION_INVALID"

    class Down(WslLauncher):
        def available(self) -> bool:
            return False

    with pytest.raises(RelaxBackendError) as exc:
        LocalOrcaRelaxBackend(launcher=Down()).submit(request)
    assert exc.value.code == "ORCA_UNAVAILABLE"


# ---------------------------------------------------------------- real ORCA (gated)


@pytest.mark.orca
@pytest.mark.skipif(not os.environ.get("PES2TS_ORCA_EXECUTABLE"), reason="set PES2TS_ORCA_EXECUTABLE")
def test_real_orca_relax_step_end_to_end(tmp_path: Path) -> None:
    from pes2ts_core.generation.planning.rp_environment import relax_step

    z, xyz, charge, mult = _input_geometry(CONVERGED)
    state = RPPhysicalStateV1(
        reaction_id="RXN_REAL", episode_id="RXN_REAL:ep", step_id=0, atomic_numbers=tuple(z), xyz=xyz,
        charge=charge, multiplicity=mult, reaction_graph_ref="a" * 64, active_mask=(False, False, True, True),
        budget_remaining=RPBudget(steps=48, gradient_calls=100, cpu_seconds=60.0, wall_seconds=120.0))
    rng = np.random.default_rng(0)
    sampled = (0.01 * rng.normal(size=xyz.shape)).astype(np.float32)
    sampled[:2] = 0.0
    action = decide_action(state, state.action_space(), sampled, mean=0.0, std=0.01)
    backend = LocalOrcaRelaxBackend(launcher=WslLauncher() if os.name == "nt" else NativeLauncher(),
                                    evidence_dir=tmp_path, keep_fraction=1.0)
    record = relax_step(state, action, backend=backend, config=RPPhysicsConfigV1())
    assert record.step_status == "CONVERGED", record.to_payload()
    assert record.energy_absolute is not None and record.gradient_raw.shape == xyz.shape
    assert record.n_attempts == 1 and record.cpu_seconds is not None and record.wall_seconds > 0.0
    assert np.max(np.abs(record.xyz_relaxed_raw[2:] - (xyz + sampled)[2:])) < 1e-4
    assert list(tmp_path.iterdir())  # outputs kept (keep_fraction=1.0)
