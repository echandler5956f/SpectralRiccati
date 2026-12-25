#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cd "${CGPOPS_DIR:-$HOME/Downloads/CGPOPS-Release-2026}"
sha256sum --quiet -c "$root/config/cgpops_release.sha256"
[ "$(find . -type f | wc -l)" -eq "$(wc -l < "$root/config/cgpops_release.sha256")" ] || { echo "files added or removed" >&2; exit 1; }
echo "CGPOPS release unmodified ($(wc -l < "$root/config/cgpops_release.sha256") files)"
