#!/bin/bash
# Reuse the local JevMac installation, without downloading weights or starting a second capture loop.
set -euo pipefail
cd "${1:?Usage: bash scripts/serve_onejev.sh /path/to/JevMac/.runtime}"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
snapshot() {
    local repo="$HF_HOME/hub/models--$1"
    [[ -r "$repo/refs/main" ]] || { echo "Missing cached snapshot: $1" >&2; return 1; }
    printf '%s/snapshots/%s' "$repo" "$(<"$repo/refs/main")"
}
model="$(snapshot mradermacher--OneJev1.6-0.8B-GGUF)/OneJev1.6-0.8B"
tokenizer="$(snapshot OmniJev--OneJev1.6-0.8B)"
for file in "$model.Q8_0.gguf" "$model.mmproj-f16.gguf" "$tokenizer/tokenizer.json" \
            .venv/bin/qev llama-b13368/llama-server; do
    [[ -r "$file" ]] || { echo "Missing JevMac file: $file" >&2; exit 1; }
done
if [[ "${JEV_METAL:-1}" == 0 ]]; then
    export LLAMA_ARG_DEVICE=none LLAMA_ARG_N_GPU_LAYERS=0 LLAMA_ARG_MMPROJ_OFFLOAD=0
fi
exec .venv/bin/qev serve --gguf "$model.Q8_0.gguf" --mmproj "$model.mmproj-f16.gguf" \
    --tokenizer "$tokenizer" --llama-server "$PWD/llama-b13368/llama-server" \
    --max-branch-tokens 8192 --host 127.0.0.1 --port "${SKYDIVE_ONEJEV_PORT:-8791}"
