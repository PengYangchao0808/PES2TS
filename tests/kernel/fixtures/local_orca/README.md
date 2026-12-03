# Local ORCA 6.1.1 fixtures (real outputs, recorded 2026-12-03)

Recorded on this workstation: ORCA 6.1.1 inside WSL distro `Ubuntu`
(`/opt/orca_6_1_1/orca`, xTB 6.7.1 via `otool_xtb`), driven from Windows.
The offline parser tests in `tests/kernel/test_local_orca.py` run on these
files; the real run is `@pytest.mark.orca` and gated by `PES2TS_ORCA_EXECUTABLE`.

| fixture | input | result | wall (ORCA) | cpu (user+sys) |
|---|---|---|---|---|
| `h2co_gfn2_converged/` | formaldehyde, `! GFN2-XTB EnGrad Opt LooseOpt`, `MaxIter 25`, `{ C 2 C }` + `{ C 3 C }` (both H frozen) | `THE OPTIMIZATION HAS CONVERGED` after 3 cycles + final SP, E = -7.175542443910 Eh | 0.278 s | 0.03 + 0.10 s |
| `h2o_gfn2_maxiter/` | distorted water, `MaxIter 1`, `{ C 2 C }` | "not yet converged" -> `MAXITER_SOFT`, E = -5.008657304640 Eh | 0.070 s | 0.01 + 0.04 s |

## Facts verified on the real binary (drive the parser/validator)

* Keyword: `! GFN2-XTB` is accepted (no fallback to `! XTB2` needed).
* Cartesian freezing syntax is `{ C <i> C }` (0-based).  The forms
  `{ C i 0 0 0 0 0 end }` / `{ C i C 0 0 0 0 0 0 end }` are **rejected** by ORCA 6.1.1
  ("Expecting C(onstraint)" / "expecting closing bracket"); `MaxIter` lives in `%geom`,
  not on the keyword line; `PrintFiles` is not a `%geom` key (the `_trj.xyz` is written anyway).
* Frozen atoms move by <= 7e-8 Å (Bohr round-trip of the printed output), well inside the
  1e-4 Å raw-frame epsilon; the raw-frame constraint check is therefore meaningful.
* `.engrad` = `N` / energy / `3N` gradient lines (no `3N` count line) / `Z x y z` in **Bohr**.
  On a converged run its coordinates match `job.xyz` to 2.5e-8 Å.
* On the **unconverged** exit path ORCA pairs the last *evaluated* E/g with the
  *predicted, unevaluated* step coordinates in `.engrad`, and `job.xyz`/`_trj.xyz` hold
  the initial frame.  `job.property.txt` (`$Geometry` + `$Single_Point_Data`, bound by
  `GeometryIndex`) is the authoritative geometry<->energy binding; the parser uses it.
* xTB-in-ORCA prints neither MULLIKEN charges nor WBO (`charge_available=False`,
  `wbo_available=False`); the parser extracts them when present.
* Timings: `TOTAL RUN TIME: 0 days 0 hours 0 minutes 0 seconds 278 msec` (ORCA wall);
  CPU from `/usr/bin/time -f "%U %S"` (present in the distro).

## Launcher command used on Windows (exactly what `runner.WslLauncher` builds)

```
wsl -d Ubuntu -- bash -c "set -u; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ORCA_NUM_THREADS=1; cd /tmp/pes2ts_rp/<sha16>_a1 || exit 97; setsid -w bash -c 'echo \$\$ > job.pgid; /usr/bin/time -f \"%U %S\" -o job.cpu /opt/orca_6_1_1/orca job.inp > job.out 2>&1; echo \$? > job.exit'"
```

Timeout path: `wsl -d Ubuntu -- cat <dir>/job.pgid` ->
`wsl -d Ubuntu -- kill -KILL -- -<pgid>` -> `wsl -d Ubuntu -- pgrep -g <pgid>` (empty = clean).
Results are fetched with `tar -C <dir> --ignore-failed-read -cf - <files>` and the scratch dir
is deleted immediately; `/tmp` inside WSL is wiped when the idle VM recycles, so kept outputs
must be copied to the repo side (the backend does this for failed steps / the keep fraction).

Operational note: a cold WSL instance (idle VM recycled) blocks the first `wsl.exe` call for
~60 s; warm attempts take 0.7-1.5 s end to end.  Keep the instance alive during rollouts.

## Reproduce

```
wsl -d Ubuntu -- bash /mnt/e/Calculations/AI4S_ML_Studys/PES2TS-wt-A/tests/kernel/fixtures/local_orca/smoke/run_smoke.sh h2co_gfn2_converged GFN2-XTB <out_dir> h2co
python tests/kernel/fixtures/local_orca/smoke/run_backend_smoke.py <keep_dir>   # relax_step end to end
```
