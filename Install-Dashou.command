#!/bin/bash
# Finder and Terminal use the same source-linked install/update path.
set -euo pipefail
cd "$(dirname "$0")"
support="$HOME/Library/Application Support/MiniSkydive-Jev"
managed="$support/runtime"
runtime="${ONEJEV_RUNTIME:-}"
if [[ -z "$runtime" && -s "$support/onejev-runtime" ]]; then
    runtime="$(<"$support/onejev-runtime")"
fi
runtime="${runtime:-$managed}"
app="$HOME/Applications/搭手.app"
legacy="$HOME/Applications/MiniSkydive-Jev.app"
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1
die() { echo "搭手：$*" >&2; exit 1; }
case "${1:-}" in
    --help|-h) echo "bash Install-Dashou.command [--check]  安装或更新搭手（Dashou）；--check 仅离线检查现有环境"; exit 0 ;;
    --check|"") ;;
    *) die "未知选项。用法：bash Install-Dashou.command [--check]" ;;
esac
[[ $# -le 1 ]] || die "参数过多。"
[[ "$EUID" != 0 ]] || die "请以当前登录用户运行，不要使用 sudo。"
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || die "需要 Apple Silicon Mac，请勿通过 Rosetta 运行。"
[[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 15 ]] || die "本地语音模型需要 macOS 15 或更新版本。"

check_runtime() {
    bash scripts/serve_onejev.sh "$runtime" --check || return 1
    "$runtime/.venv/bin/qev" serve --help >/dev/null || return 1
    "$runtime/llama-b13368/llama-server" --version
}
if [[ "${1:-}" == --check ]]; then
    export HF_HUB_OFFLINE=1
    [[ -x .venv/bin/skydive-agent ]] || die "缺少 Python 环境，请运行 bash Install-Dashou.command。"
    check_runtime
    .venv/bin/python scripts/prepare_jev_models.py --check
    [[ -s "$support/signing.sha1" ]] || die "未找到签名记录。"
    pin="$(<"$support/signing.sha1")"
    [[ "$pin" =~ ^[[:xdigit:]]{40}$ ]] || die "签名记录无效。"
    codesign --verify --strict -R="identifier \"ai.miniskydive.jev\" and certificate leaf = H\"$pin\"" "$app"
    [[ "$(plutil -extract root raw "$support/brain.json")" -ef "$PWD" ]] || die "应用未关联当前源码目录，请重新安装。"
    echo "搭手环境检查通过：OneJev 文件与工具、语音模型、应用签名和源码路径。"
    exit 0
fi

xcode-select -p >/dev/null 2>&1 && xcrun --find swiftc >/dev/null 2>&1 ||
    die "请先在终端执行 xcode-select --install，完成后重新运行本脚本。"
if pgrep -x 'Dashou|MiniSkydive-Jev' >/dev/null; then
    die "请先从菜单栏完全退出搭手（含旧版），再运行安装程序。"
fi
if [[ ( -e "$app" || -e "$legacy" ) && ! -s "$support/signing.sha1" ]]; then
    die "已安装搭手或旧版应用，但缺少原签名记录，请先恢复 signing.sha1，不会自动换证。"
fi
if [[ "$runtime" != "$managed" ]]; then
    echo "复用已有 OneJev 环境：$runtime"
    check_runtime || die "已有运行时不可用。要创建独立环境，请指定 ONEJEV_RUNTIME=\"$managed\" 重试。"
fi

echo "安装搭手（Dashou）到 ~/Applications。首次约需下载 1.9 GB 模型，并在登录钥匙串创建本地代码签名证书。"
mkdir -p "$support"
stage="$(mktemp -d "$support/.prepare.XXXXXXXX")"
trap 'rm -rf "$stage"' EXIT
download() {
    local url="$1" sha="$2" name="$3"
    curl --proto '=https' --retry 3 --connect-timeout 20 -fL "$url" -o "$stage/$name.tar.gz"
    (cd "$stage" && printf '%s  %s.tar.gz\n' "$sha" "$name" | shasum -a 256 -c -)
    tar -xzf "$stage/$name.tar.gz" -C "$stage"
}

echo "[1/5] 准备 Python 环境"
if ! command -v uv >/dev/null; then
    download https://github.com/astral-sh/uv/releases/download/0.14.0/uv-aarch64-apple-darwin.tar.gz \
        9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1 uv
    export PATH="$stage/uv-aarch64-apple-darwin:$PATH"
fi
ensure_venv() {
    if [[ ! -x "$1/bin/python" ]]; then
        [[ ! -e "$1" ]] || die "虚拟环境已损坏，请先检查 ${1}。"
        uv venv --python 3.12 "$1"
    fi
}
ensure_venv .venv
uv pip install --python .venv/bin/python -e '.[jev-asr]'
uv pip install --python .venv/bin/python --no-deps 'silero-vad==6.3'

echo "[2/5] 准备 OneJev 与 llama.cpp"
if [[ "$runtime" == "$managed" ]]; then
    mkdir -p "$managed"
    ensure_venv "$managed/.venv"
    uv pip install --python "$managed/.venv/bin/python" \
        'qev @ https://github.com/OmniJev/OneJev/archive/183246c0ff9269486d00c274e75031b0957104e1.zip' 'socksio==1.0.0'
    if [[ ! -x "$managed/llama-b13368/llama-server" ]]; then
        [[ ! -e "$managed/llama-b13368" ]] || die "llama.cpp 目录不完整，请检查 $managed/llama-b13368。"
        download https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-macos-arm64.tar.gz \
            615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c llama
        mv "$stage/llama-b13368" "$managed/"
    fi
fi

echo "[3/5] 缓存模型，验证本地语音与 Metal"
if [[ "$runtime" == "$managed" ]]; then
    .venv/bin/python scripts/prepare_jev_models.py --runtime "$managed"
    check_runtime
else
    .venv/bin/python scripts/prepare_jev_models.py
fi
echo "[4/5] 创建或复用本机签名"
bash app/scripts/setup_jev_signing.sh
echo "[5/5] 编译并安装桌面应用"
bash app/scripts/install_jev.sh "$runtime"
echo "安装成功。打开「${app}」，按需授权屏幕录制、辅助功能和麦克风，并配置支持图片输入的模型。"
echo "请保留源码目录。启动命令：open ~/Applications/搭手.app"
