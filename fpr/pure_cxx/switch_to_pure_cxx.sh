#!/bin/bash
# switch_to_pure_cxx.sh -- Deploy 100% Zero-Python, Zero-libtorch, Zero-vLLM C++20 + CUDA 13 stack on vegeta:8000.
# Rollback to R12 at any time: bash /data/claude-ds/r8_stage/switch_to_r8.sh
set -euo pipefail

DIST=${FPR_PURE_DIST:-/data/claude-ds/r8_stage/pure_cxx_build/dist}
CU=${FPR_CUDA_ROOT:-/data/claude-ds/venv/lib/python3.12/site-packages/nvidia/cu13}
MODEL=${MODEL:-/home/dachtuer/claude-ds/model}
WCACHE=${PHYS_WCACHE:-/data/claude-ds/r8_stage/wcache_official}
DG_CACHE=${FPR_DG_CACHE_DIR:-/data/claude-ds/r8_stage/cache/deepgemm/cache}
TLS_DIR=${TLS_DIR:-/data/claude-ds/serve/tls}
AUTH_CONFIG=${AUTH_CONFIG:-/data/claude-ds/serve/keys/endpoint_auth.yaml}
WEBP_LIB=${FE_WEBP_LIB_DIR:-/data/claude-ds/venv/lib/python3.12/site-packages/pillow.libs}
LOG_DIR=${LOG_DIR:-/data/claude-ds/r8_stage/logs}
RUN_DIR=${DS41H_RUN:-/data/claude-ds/r8_stage/run_pure_cxx}
PORT=${PORT:-8000}
HOST=${HOST:-0.0.0.0}
KEEP_PAUSE=${KEEP_PAUSE:-0}
PAUSE_FILE=/data/claude-ds/serve/SUPERVISOR_PAUSE

mkdir -p "$LOG_DIR" "$RUN_DIR"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG_FILE="$LOG_DIR/endpoint_${STAMP}_pure_cxx.log"

echo "[pure-cxx] Setting SUPERVISOR_PAUSE and stopping current :$PORT server..."
touch "$PAUSE_FILE"
trap 'rm -f "$PAUSE_FILE"' ERR

# Stop existing listener + any pure-cxx stack / GPU compute apps cleanly (SIGTERM, never pkill -f)
OLD_PIDS=$(ss -tlnp 2>/dev/null | awk -v p=":$PORT" '$4 ~ p {print $6}' | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
for pid in $OLD_PIDS; do
    echo "[pure-cxx] Sending SIGTERM to listener pid=$pid"
    kill -TERM "$pid" 2>/dev/null || true
done
for pid in $(ps -eo pid,comm | awk '$2=="fpr_launch" || $2=="frontend_cxx" || $2=="fpr_core_cxx" {print $1}'); do
    echo "[pure-cxx] Sending SIGTERM to existing pure-cxx pid=$pid"
    kill -TERM "$pid" 2>/dev/null || true
done
for _ in $(seq 1 40); do
    LEFT=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c "[0-9]" || true)
    if ! ss -tln 2>/dev/null | grep -q ":$PORT " && [ "$LEFT" = "0" ]; then break; fi
    sleep 0.5
done

echo "[pure-cxx] Launching 100% Zero-Python stack -> $LOG_FILE"
export LD_LIBRARY_PATH="$DIST/lib:$CU/lib:$WEBP_LIB:/usr/local/lib:${LD_LIBRARY_PATH:-}"
export FE_WEBP_LIB_DIR="$WEBP_LIB"
export DS41H_RUN="$RUN_DIR"
export FPR_SPEC_K=${FPR_SPEC_K:-7}
export ENG_C1_PDL=${ENG_C1_PDL:-1}
export MALLOC_MMAP_THRESHOLD_=67108864
export AUTH_CONFIG="$AUTH_CONFIG"

nohup "$DIST/bin/fpr_launch" \
    --frontend "$DIST/bin/frontend_cxx" \
    --model "$MODEL" \
    --served-model-name deepseek-v41-flash-h200 \
    --host "$HOST" \
    --port "$PORT" \
    --ssl-certfile "$TLS_DIR/server.crt" \
    --ssl-keyfile "$TLS_DIR/server.key" \
    --auth-config "$AUTH_CONFIG" \
    -- "$DIST/bin/fpr_core_cxx" \
       --model "$MODEL" \
       --wcache "$WCACHE" \
       --kernel-dir "$DIST/lib" \
       --dg-cache "$DG_CACHE" \
       --token-map "$DIST/share/token_map.npy" > "$LOG_FILE" 2>&1 < /dev/null &

LPID=$!
echo "[pure-cxx] fpr_launch pid=$LPID — waiting for https://127.0.0.1:$PORT/health == 200..."
READY=0
for _ in $(seq 1 180); do
    if ! kill -0 "$LPID" 2>/dev/null; then
        echo "[pure-cxx] ERROR: fpr_launch exited early! Last 30 log lines:"
        tail -n 30 "$LOG_FILE"
        exit 1
    fi
    if curl -skf "https://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 1
done

if [ "$READY" -ne 1 ]; then
    echo "[pure-cxx] ERROR: Timed out waiting for health! Last 30 log lines:"
    tail -n 30 "$LOG_FILE"
    exit 1
fi

echo "[pure-cxx] READY! Process tree (verifying ZERO python processes):"
ps -o pid,ppid,comm --ppid "$LPID" -p "$LPID"
if [ "$PORT" = "8000" ] && [ "$KEEP_PAUSE" != "1" ]; then
    cat > /data/claude-ds/serve/endpoint_state <<EOF
gpu_pid=$LPID
log=$LOG_FILE
code=pure-cxx zero-Python (rollback: bash /data/claude-ds/r8_stage/switch_to_r8.sh)
started=$STAMP
EOF
fi
if [ "$KEEP_PAUSE" != "1" ]; then
    rm -f "$PAUSE_FILE"
    echo "[pure-cxx] SUPERVISOR_PAUSE removed. Live on https://127.0.0.1:$PORT (log: $LOG_FILE)"
else
    echo "[pure-cxx] KEEP_PAUSE=1 — SUPERVISOR_PAUSE kept active for staging verification on https://127.0.0.1:$PORT (log: $LOG_FILE)"
fi
