#!/bin/sh
# CPU-only regression replay; optional argument: repository root.
set -eu
pkg=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
src=$(CDPATH= cd -- "${1:-$pkg/../../../..}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -I"$src/fpr/core/include" -I"$src/fpr/core/src/scheduler"   "$src/fpr/core/src/scheduler/rank_scheduler.cpp" "$src/fpr/core/src/kv/kv_manager.cpp" "$pkg/replay.cpp" -o "$tmp/candidate"
python3 "$pkg/cases.py" "$tmp"
