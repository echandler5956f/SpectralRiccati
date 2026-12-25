set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../versions.sh"
sources=${SOURCES:-/tmp/spectral-riccati-dependencies}
jobs=${JOBS:-$(nproc)}

fetch() {
    local directory=$sources/$1 repository=$2 commit=$3
    shift 3
    mkdir -p "$directory"
    git -C "$directory" init -q
    git -C "$directory" fetch -q --depth 1 "$repository" "$commit"
    git -C "$directory" checkout -q --detach FETCH_HEAD
    [ $# -eq 0 ] || git -C "$directory" submodule update -q --init --depth 1 "$@"
}

build() {
    local directory=$sources/$1
    shift
    cmake -S "$directory" -B "$directory/build" -DCMAKE_BUILD_TYPE=Release "$@"
    cmake --build "$directory/build" -j "$jobs"
    cmake --install "$directory/build"
}
