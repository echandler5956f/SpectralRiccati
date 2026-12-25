#!/bin/bash
# Lifting the 50-point cap in a copy leaves the stock release untouched. 46340 is the largest N with N * N in an int.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
release=${CGPOPS_DIR:-$HOME/Downloads/CGPOPS-Release-2026}
"$root/scripts/check_release.sh"
copy=${CGPOPS_THIRD_PARTY:-$root/third-party}/cgpops
rm -rf "$copy"
mkdir -p "$copy"
cp -r "$release/src" "$copy/src"
sed -i 's/if (N>50)/if (N>46340)/' "$copy/src/LGRClass.cpp"
echo "differences from the release:"
diff -r "$release/src" "$copy/src" || true
