#!/bin/bash
# Running inside a user systemd scope with zero swap and an elevated OOM score lets exhausted solves fail cleanly without destabilizing the host.
# At least 2 GiB of headroom above the requested cap must already be free before launch.
set -eu
cap=$1
shift
reserve=2
available=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if [ $((cap + reserve)) -gt "$available" ]; then
    echo "capped.sh: a ${cap} GiB cap needs $((cap + reserve)) GiB available, and only ${available} GiB are" >&2
    exit 75
fi
exec choom -n 1000 -- systemd-run --user --scope --quiet -p MemoryMax="${cap}G" -p MemorySwapMax=0 -p OOMPolicy=continue "$@"
