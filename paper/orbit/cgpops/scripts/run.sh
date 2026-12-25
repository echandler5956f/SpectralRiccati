#!/bin/bash
# Each CGPOPS solve runs on cores 0-7 inside capped.sh so large MUMPS factorizations cannot exhaust workstation memory.
# Arguments are build (global or stock), memory cap in GiB, interval count, points per interval, and IPOPT tolerance.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
build_directory=$(cd "${BUILD_DIR:-$root/../../../build}" && pwd)
build=$1 cap=$2 intervals=$3 points=$4 tolerance=$5
name=$build/tol$tolerance/${intervals}x$points
runs=${CGPOPS_RUNS:-$build_directory/cgpops-runs}
log=$runs/$name.log
work=$runs/$name
mkdir -p "$(dirname "$log")" "$work"
exec 9> "$runs/.lock"
flock -n 9 || { echo "run.sh: another solve is running" >&2; exit 1; }
case $build in global) mesh=time ;; stock) mesh=angle ;; *) echo "run.sh: unknown build $build" >&2; exit 1 ;; esac
# Post-solve mesh error estimation in CGPOPS also loads the LGR table of degree points + 1.
[ "$build" = stock ] || "$root/scripts/capped.sh" "$cap" python3 "$root/scripts/lgr_tables.py" \
    "${CGPOPS_THIRD_PARTY:-$root/third-party}/cgpops/src/LGR_Binary_Files" "$points" $((points + 1))
cd "$work"
# Writing ipoptOPTIONS.txt switches CGPOPS from its proprietary MA57 default to open-source MUMPS.
echo "linear_solver mumps" > ipoptOPTIONS.txt
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MKL_THREADING_LAYER=GNU
status=0
# CGPOPS allocates full-horizon working arrays on the call stack.
ulimit -s unlimited
"$root/scripts/capped.sh" "$cap" taskset -c 0-7 /usr/bin/time -f "peak memory %M kB, wall %e s" \
    "$build_directory/paper/orbit/cgpops/solve_orbit_cgpops_$build" "$intervals" "$points" "$tolerance" "$mesh" > "$log" 2>&1 9>&- || status=$?
verdict=$(grep '^EXIT' "$log" || true)
case $status in
    0) outcome=finished ;;
    137) outcome="out of memory at $cap GiB" ;;
    *) outcome="status $status" ;;
esac
# Stock 50-point runs finish IPOPT cleanly before CGPOPS aborts looking for a missing 51-point error table.
[ -z "$verdict" ] || [ "$status" = 0 ] || outcome="solved; CGPOPS's error estimate after it ended with $outcome"
echo "outcome: $outcome; ${verdict:-no IPOPT result}" | tee -a "$log"
