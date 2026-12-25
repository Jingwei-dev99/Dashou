#!/bin/bash
# Install Dashou, retaining the signed identity and user data of the previous edition.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
support="$HOME/Library/Application Support/MiniSkydive-Jev"
dest="$HOME/Applications/搭手.app"
legacy="$HOME/Applications/MiniSkydive-Jev.app"
if [[ ! -f "$support/signing.sha1" ]]; then
    echo "请先运行 bash app/scripts/setup_jev_signing.sh 创建固定签名。" >&2
    exit 1
fi
sign_id="$(<"$support/signing.sha1")"
[[ "$sign_id" =~ ^[[:xdigit:]]{40}$ ]] || { echo "无效的签名指纹" >&2; exit 1; }
runtime="${1:-${ONEJEV_RUNTIME:-}}"
if [[ -z "$runtime" && -s "$support/onejev-runtime" ]]; then
    runtime="$(<"$support/onejev-runtime")"
fi
if [[ ! -x "$runtime/.venv/bin/qev" || ! -x "$root/.venv/bin/skydive-agent" ]]; then
    echo "缺少搭手或 OneJev 运行环境，请运行 bash Install-Dashou.command。" >&2
    exit 1
fi
runtime="$(cd "$runtime" && pwd)"
requirement="identifier \"ai.miniskydive.jev\" and certificate leaf = H\"$sign_id\""
if [[ -L "$dest" || -L "$legacy" || ( -e "$dest" && -e "$legacy" ) ]]; then
    echo "发现同名链接或新旧应用同时存在，请检查 ~/Applications 后重试。不会自动覆盖。" >&2
    exit 1
fi
current="$dest"
if [[ -e "$legacy" ]]; then current="$legacy"; fi
if [[ -e "$current" ]]; then
    codesign --verify --strict -R="$requirement" "$current"
fi
if pgrep -x 'Dashou|MiniSkydive-Jev' >/dev/null; then
    echo "请先完全退出搭手（含旧版）再更新。" >&2
    exit 1
fi
mkdir -p "$HOME/Applications"
stage="$(mktemp -d "$HOME/Applications/.jev-install.XXXXXXXX")"
trap 'if [[ ! -e "$stage/previous.app" ]]; then rm -rf "$stage"; fi' EXIT
if [[ -z "${SDKROOT:-}" && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
    export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
SKYDIVE_JEV_BUILD=1 SKYDIVE_BUNDLE_OUT="$stage" SKYDIVE_SIGN_ID="$sign_id" \
    bash "$root/app/scripts/bundle.sh"
app="$stage/搭手.app"
codesign --verify --strict -R="$requirement" "$app"
umask 077
plutil -create xml1 "$stage/brain.json"
plutil -insert root -string "$root" "$stage/brain.json"
plutil -insert python -string "$root/.venv/bin/python" "$stage/brain.json"
plutil -convert json "$stage/brain.json"
if [[ -e "$current" ]]; then
    # Reject a new build that cannot satisfy the previously installed identity.
    old="$(codesign -d -r- "$current" 2>&1 | awk -F' => ' '/^designated => / {print $2}')"
    [[ -n "$old" ]] && codesign --verify --strict -R="$old" "$app" || exit 1
    mv "$current" "$stage/previous.app"
fi
if [[ -e "$dest" || -L "$dest" ]] || ! mv "$app" "$dest"; then
    [[ ! -e "$stage/previous.app" || -e "$current" ]] || mv "$stage/previous.app" "$current"
    exit 1
fi
rm -rf "$stage/previous.app"
mv "$stage/brain.json" "$support/brain.json"
printf '%s\n' "$runtime" > "$support/onejev-runtime"
echo "已安装：$dest"
codesign -d -r- "$dest"
