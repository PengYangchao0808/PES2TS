#!/usr/bin/env bash
# Probe ORCA 6.1.1 Cartesian-constraint syntax variants on a 3-atom water (round 2).
set -u
BASE=/tmp/pes2ts_rp/probe2
rm -rf "$BASE"; mkdir -p "$BASE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ORCA_NUM_THREADS=1
run() {
  name="$1"; cons="$2"
  d="$BASE/$name"; mkdir -p "$d"
  cat > "$d/job.inp" <<EOF
! GFN2-XTB EnGrad Opt LooseOpt
%pal nprocs 1 end
%geom
  MaxIter 5
  Constraints
    $cons
  end
end
* xyz 0 1
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.970000
H 0.000000 0.930000 -0.240000
*
EOF
  (cd "$d" && /opt/orca_6_1_1/orca job.inp > job.out 2>&1; echo "rc=$?" >> job.out)
  if grep -q "THE OPTIMIZATION HAS CONVERGED" "$d/job.out"; then echo "$name: CONVERGED"; 
  elif grep -q "HAD TOO MANY OPTIMIZATION CYCLES\|NOT CONVERGED" "$d/job.out"; then echo "$name: RAN (not converged in MaxIter)"; 
  else echo "$name: ERROR -> $(grep -m1 -A1 'INPUT ERROR\|Error in\|Error -' "$d/job.out" | head -2 | tr '\n' ' ')"; fi
}
run w1 "{ C 2 C 0.0 0.0 0.0 0 0 0 end }"
run w4 "{ C 2 C 1 1 1 }"
run w6 "{ C 2 0 0 0 C }"
run w7 "{ C 2 C 0 0 0 C }"
run w8 "{ C 2 C }"
run w9 "{ C 2 C 0.0 0.0 0.0 C }"
run w10 "{ C 2 0.0 0.0 0.0 C }"
run w11 "{ C 2 C 0.0 0.0 0.0 1 1 1 C }"
