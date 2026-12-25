#!/bin/bash
# Start only the processes owned by this run. Default to an offline replay.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
mode="${1:-bench}"
runtime="${2:-${ONEJEV_RUNTIME:-}}"
port="${SKYDIVE_ONEJEV_PORT:-8791}"
support="$HOME/Library/Application Support/MiniSkydive-Jev"
app="$HOME/Applications/MiniSkydive-Jev.app"
if [[ -z "$runtime" && -s "$support/onejev-runtime" ]]; then
    runtime="$(<"$support/onejev-runtime")"
fi
if [[ "$mode" != bench && "$mode" != app && "$mode" != trial && "$mode" != brain ]] || [[ ! -d "$runtime" ]]; then
    echo "Usage: bash scripts/run_onejev.sh bench|app|trial [/path/to/JevMac/.runtime]" >&2
    exit 2
fi
runtime="$(cd "$runtime" && pwd)"
cd "$root"
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 || port == 8790 || port == 8792 )); then
    echo "Invalid OneJev port: $port" >&2
    exit 2
fi
if [[ "$mode" == app || "$mode" == trial ]]; then
    if [[ ! -x "$app/Contents/MacOS/MiniSkydive-Jev" ]]; then
        echo "Run bash app/scripts/install_jev.sh first (see docs/onejev.zh-CN.md)." >&2
        exit 1
    fi
    # trial: legacy alias; normal app launch already defaults to enforce.
    if [[ "$mode" == trial ]]; then
        if pgrep -x MiniSkydive-Jev >/dev/null || nc -z 127.0.0.1 8792; then
            echo "请先完全退出 Jev，再启动。" >&2
            exit 1
        fi
        exec open --env "ONEJEV_RUNTIME=$runtime" --env "SKYDIVE_ONEJEV_PORT=$port" \
            --env "SKYDIVE_INTERACTION_MODE=enforce" "$app"
    fi
    exec open --env "ONEJEV_RUNTIME=$runtime" --env "SKYDIVE_ONEJEV_PORT=$port" "$app"
fi
if nc -z 127.0.0.1 "$port" || { [[ "$mode" == brain ]] && nc -z 127.0.0.1 8792; }; then
    echo "Local service already running. Stop it first to avoid using the wrong backend." >&2
    exit 1
fi
export SKYDIVE_ONEJEV_PORT="$port"
children=()
cleanup() {
    for child in "${children[@]}"; do
        kill -TERM "$child" 2>/dev/null || true
    done
    wait || true
}
ready() {
    local pid="$1" endpoint="http://127.0.0.1:$2/health"
    for ((i=0; i<60; i++)); do
        kill -0 "$pid" 2>/dev/null || return 1
        if curl -fs --max-time 1 --noproxy '*' "$endpoint" >/dev/null; then return 0; fi
        sleep 0.5
    done
    echo "Timed out: $endpoint" >&2
    return 1
}
bash scripts/serve_onejev.sh "$runtime" &
children+=("$!")
trap cleanup EXIT
trap 'exit 130' INT TERM
ready "${children[0]}" "$port"
if [[ "$mode" == bench ]]; then
    .venv/bin/python scripts/bench_onejev.py --port "$port"
    .venv/bin/python scripts/bench_onejev.py --port "$port" --validation
    .venv/bin/python scripts/bench_onejev.py --port "$port" --router
else
    export SKYDIVE_JEV_EDITION=1
    .venv/bin/skydive-agent serve --config config.toml --host 127.0.0.1 --port 8792 &
    children+=("$!")
    wait "${children[1]}"
fi
