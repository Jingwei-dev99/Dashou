#!/bin/bash
# Both the managed runtime and existing JevMac installations run offline.
set -euo pipefail
cd "${1:?Usage: bash scripts/serve_onejev.sh /path/to/JevMac/.runtime}"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
snapshot() {
    local repo="$HF_HOME/hub/models--$1"
    [[ -r "$repo/refs/main" ]] || { echo "Missing cached snapshot: $1" >&2; return 1; }
    printf '%s/snapshots/%s' "$repo" "$(<"$repo/refs/main")"
}
if [[ -f models/OneJev1.6-0.8B.Q8_0.gguf ]]; then
    model="$PWD/models/OneJev1.6-0.8B"
    tokenizer="$PWD/models"
else
    model="$(snapshot mradermacher--OneJev1.6-0.8B-GGUF)/OneJev1.6-0.8B"
    tokenizer="$(snapshot OmniJev--OneJev1.6-0.8B)"
fi
for file in "$model.Q8_0.gguf" "$model.mmproj-f16.gguf" "$tokenizer/tokenizer.json" "$tokenizer/config.json"; do
    [[ -s "$file" && -r "$file" ]] || { echo "缺少 OneJev 文件：$file" >&2; exit 1; }
done
for file in .venv/bin/qev llama-b13368/llama-server; do
    [[ -x "$file" ]] || { echo "缺少可执行文件：$PWD/$file" >&2; exit 1; }
done
[[ "${2:-}" != --check ]] || exit 0
if [[ "${JEV_METAL:-1}" == 0 ]]; then
    export LLAMA_ARG_DEVICE=none LLAMA_ARG_N_GPU_LAYERS=0 LLAMA_ARG_MMPROJ_OFFLOAD=0
fi
exec .venv/bin/qev serve --gguf "$model.Q8_0.gguf" --mmproj "$model.mmproj-f16.gguf" \
    --tokenizer "$tokenizer" --llama-server "$PWD/llama-b13368/llama-server" \
    --max-branch-tokens 8192 --host 127.0.0.1 --port "${SKYDIVE_ONEJEV_PORT:-8791}"
