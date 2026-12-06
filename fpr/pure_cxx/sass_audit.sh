#!/bin/bash
# sass_audit.sh -- Inspect Hopper sm_90a SASS, register pressure, local spills, and barrier/MMA ratios
# across pure-cxx hot kernels (run on vegeta without touching live :8000 traffic).
set -euo pipefail

DIST=${FPR_PURE_DIST:-/data/claude-ds/r8_stage/pure_cxx_build/dist}
CUOBJDUMP=${CUOBJDUMP:-$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)}

if [ ! -x "$CUOBJDUMP" ]; then
    echo "ERROR: cuobjdump not found (run this script on vegeta with CUDA 13 installed)"
    exit 1
fi

if [ "$#" -gt 0 ]; then
    LIBS=("$@")
else
    LIBS=(
        "$DIST/lib/libfpr_k_moe_x2.so"
        "$DIST/lib/libfpr_k_c1mega_k7.so"
        "$DIST/lib/libfpr_k_c1d_k7.so"
        "$DIST/lib/libfpr_k_dtail.so"
        "$DIST/lib/libfpr_pure_m1.so"
    )
fi

printf "%-28s | %-6s | %-8s | %-8s | %-8s | %-8s | %-8s\n" \
    "LIBRARY" "KERNELS" "QGMMA" "HMMA" "TMA" "DEPBAR" "STL/LDL"
printf -- "-----------------------------+--------+----------+----------+----------+----------+---------\n"

for lib in "${LIBS[@]}"; do
    [ -f "$lib" ] || continue
    name=$(basename "$lib")
    sass=$("$CUOBJDUMP" --dump-sass "$lib" 2>/dev/null || true)
    nk=$(printf "%s\n" "$sass" | grep -c "^[[:space:]]*Function :" || true)
    nq=$(printf "%s\n" "$sass" | grep -c "QGMMA\|GMMA" || true)
    nh=$(printf "%s\n" "$sass" | grep -c "HMMA" || true)
    nt=$(printf "%s\n" "$sass" | grep -c "UTMALDG\|UTMASTG" || true)
    nd=$(printf "%s\n" "$sass" | grep -c "WARPGROUP.DEPBAR\|DEPBAR" || true)
    ns=$(printf "%s\n" "$sass" | grep -cE "\b(STL|LDL)\b" || true)
    printf "%-28s | %6d | %8d | %8d | %8d | %8d | %8d\n" \
        "$name" "$nk" "$nq" "$nh" "$nt" "$nd" "$ns"
done

echo ""
echo "=== Per-kernel resource usage (registers, SMEM, local spills) ==="
for lib in "${LIBS[@]}"; do
    [ -f "$lib" ] || continue
    echo "--- $(basename "$lib") ---"
    "$CUOBJDUMP" --dump-resource-usage "$lib" 2>/dev/null | grep -E "Function|REG:|STACK:|SHARED:|LOCAL:" | head -n 40 || true
done
