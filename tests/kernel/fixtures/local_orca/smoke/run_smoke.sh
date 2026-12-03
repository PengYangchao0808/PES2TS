#!/usr/bin/env bash
# Real-ORCA smoke for the V7.0 local relax executor.
# Usage (from Windows):
#   wsl -d Ubuntu -- bash run_smoke.sh <job_name> <KEYWORD> <out_dir> <geometry>
# Geometry: h2co | h2o_bad (distorted water, MaxIter 1 -> MAXITER_SOFT fixture).
# Process-group pattern == pes2ts_core/integration/local_orca/runner.py (WslLauncher).
set -u
JOB="${1:-h2co_gfn2}"
KEYWORD="${2:-GFN2-XTB}"
OUT="${3:-/tmp/pes2ts_rp/smoke_out}"
GEO="${4:-h2co}"
SCRATCH="/tmp/pes2ts_rp/smoke_${JOB}"
rm -rf "$SCRATCH" "$OUT"; mkdir -p "$SCRATCH" "$OUT"
case "$GEO" in
  h2co)
    GEOM="* xyz 0 1
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.220000
H 0.000000 0.940000 -0.600000
H 0.000000 -0.940000 -0.600000
*"; CONS="{ C 2 C }
    { C 3 C }"; MAXIT=25 ;;
  h2o_bad)
    GEOM="* xyz 0 1
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 1.300000
H 0.000000 1.100000 -0.200000
*"; CONS="{ C 2 C }"; MAXIT=1 ;;
  *) echo "unknown geometry $GEO"; exit 2 ;;
esac
cat > "$SCRATCH/job.inp" <<EOF
! $KEYWORD EnGrad Opt LooseOpt
%pal nprocs 1 end
%geom
  MaxIter $MAXIT
  Constraints
    $CONS
  end
end
$GEOM
EOF
cd "$SCRATCH" || exit 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ORCA_NUM_THREADS=1
START=$(date +%s.%N)
setsid -w bash -c 'echo $$ > job.pgid; /usr/bin/time -f "%U %S" -o job.cpu /opt/orca_6_1_1/orca job.inp > job.out 2>&1; echo $? > job.exit'
END=$(date +%s.%N)
echo "wall_s=$(echo "$END - $START" | bc)" > "$SCRATCH/smoke_meta.txt"
echo "keyword=$KEYWORD" >> "$SCRATCH/smoke_meta.txt"
echo "geometry=$GEO" >> "$SCRATCH/smoke_meta.txt"
rm -f job.gbw job.opt job.xtbrestart job_XTB.* job_bibtex* 2>/dev/null
cp -r "$SCRATCH"/* "$OUT/"
echo "done rc=$(cat job.exit) $(tr '\n' ' ' < smoke_meta.txt) cpu=$(cat job.cpu)"
ls "$SCRATCH"
pgrep -x orca; pgrep -x otool_xtb; echo "(pgrep above; empty = no leftovers)"
