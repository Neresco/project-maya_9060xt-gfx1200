#!/usr/bin/env bash
# Stop the Project Maya server currently using the GPUs, then start Hy4-Flash Uncensored Q6_K.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/.venv/bin/python"
CFG="$ROOT/maya-hy4-flash-uncensored-q6_k.json"
LOG="$ROOT/switch-to-hy4-uncensored.log"

# Only processes of this checkout: the dashboard launcher, its server, and the maya-hy4 engine.
maya_pids() {
    ps -eo pid=,args= | awk -v r="$ROOT" '
        index($0, "maya.py --gpus") ||
        index($0, "maya.py --config") ||
        index($0, r "/serve/server.py --engine maya") ||
        index($0, r "/build-hip/maya-hy4 --serve") {print $1}'
}

echo "Stopping the current Maya server ..."
pids="$(maya_pids)"
if [ -n "$pids" ]; then
    for pid in $pids; do
        kill "$pid" 2>/dev/null || true
    done
    for _ in $(seq 1 20); do
        pids="$(maya_pids)"
        [ -z "$pids" ] && break
        sleep 0.5
    done
    if [ -n "$pids" ]; then
        echo "Some Maya processes did not stop gracefully; forcing them."
        for pid in $pids; do
            kill -9 "$pid" 2>/dev/null || true
        done
        sleep 1
    fi
else
    echo "No running Maya server found."
fi

echo "Starting Hy4-Flash Uncensored Q6_K ..."
nohup "$PY" "$ROOT/maya.py" \
    --config "$CFG" \
    --gpus 0,1,2,3 \
    --host 0.0.0.0 \
    --port 8080 \
    >"$LOG" 2>&1 &
echo "Started PID $! - log: $LOG"
