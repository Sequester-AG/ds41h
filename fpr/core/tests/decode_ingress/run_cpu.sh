#!/bin/sh
# CPU-only core regression; optional argument: repository root.
set -eu
pkg=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "${1:-$pkg/../../../..}" && pwd)
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
p="$d/fpr/core"
mkdir -p "$p/src"
cp -R "$repo/fpr/core/include" "$p/"
for dir in core grammar v1wire scheduler kv; do cp -R "$repo/fpr/core/src/$dir" "$p/src/"; done
cd "$d"
# Run the actual core/lifecycle/queue and native rank scheduler. Only the GPU worker
# is simulated; the xgrammar backend is unreachable (structured_outputs=false).
python3 - "$p/src/grammar/grammar.cc" <<'PY'
import sys,pathlib
p=pathlib.Path(sys.argv[1]);s=p.read_text()
a=s.index('// ------------------------------------------------------------------ xgrammar backend')
b=s.rindex('\n',0,s.index('Manager::Manager('))
s=s[:a]+'std::unique_ptr<Backend> make_xgrammar_backend(const BackendConfig&, std::string*) { std::abort(); }\n'+s[b:]
p.write_text('\n'.join(l for l in s.split('\n') if not l.startswith(('#include <dlpack/','#include <picojson','#include <xgrammar/'))))
PY
cxx=${CXX:-c++}
pids=""
for src in "$p/src/core/core.cc" "$p/src/core/lifecycle.cc" "$p/src/core/blockhash.cc" "$p/src/grammar/grammar.cc" "$p/src/v1wire/v1wire.cc" "$p/src/v1wire/pyfloat.cc" "$p/src/scheduler/rank_scheduler.cpp" "$p/src/kv/kv_manager.cpp" "$pkg/check.cc"; do
  "$cxx" -std=c++17 -O1 -pthread -I"$p/include" -I"$p/src/core" -I"$p/src/kv" -I"$p/src/scheduler" -c "$src" -o "$d/$(basename "$src").o" &
  pids="$pids $!"
done
rc=0
for job in $pids; do wait "$job" || rc=1; done
[ "$rc" = 0 ] || exit 1
"$cxx" -pthread "$d"/*.o -o "$d/check"
"$d/check"
