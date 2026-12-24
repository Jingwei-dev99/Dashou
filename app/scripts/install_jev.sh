#!/bin/bash
# Install a local, source-linked Jev edition. Never replace the upstream MiniSkydive.app.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
support="$HOME/Library/Application Support/MiniSkydive-Jev"
dest="$HOME/Applications/MiniSkydive-Jev.app"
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
    echo "需要 MiniSkydive 虚拟环境和 JevMac .runtime 路径。" >&2
    exit 1
fi
runtime="$(cd "$runtime" && pwd)"
requirement="identifier \"ai.miniskydive.jev\" and certificate leaf = H\"$sign_id\""
if [[ -e "$dest" ]]; then
    [[ ! -L "$dest" ]] || exit 1
    codesign --verify --strict -R="$requirement" "$dest"
    if pgrep -x MiniSkydive-Jev >/dev/null; then
        echo "请先退出 MiniSkydive-Jev 再更新。" >&2
        exit 1
    fi
fi
mkdir -p "$HOME/Applications"
stage="$(mktemp -d "$HOME/Applications/.jev-install.XXXXXXXX")"
trap 'if [[ ! -e "$stage/previous.app" ]]; then rm -rf "$stage"; fi' EXIT
if [[ -z "${SDKROOT:-}" && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
    export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
SKYDIVE_JEV_BUILD=1 SKYDIVE_BUNDLE_OUT="$stage" SKYDIVE_SIGN_ID="$sign_id" \
    bash "$root/app/scripts/bundle.sh"
app="$stage/MiniSkydive-Jev.app"
codesign --verify --strict -R="$requirement" "$app"
umask 077
plutil -create xml1 "$stage/brain.json"
plutil -insert root -string "$root" "$stage/brain.json"
plutil -insert python -string "$root/.venv/bin/python" "$stage/brain.json"
plutil -convert json "$stage/brain.json"
if [[ -e "$dest" ]]; then
    # Reject a new build that cannot satisfy the previously installed identity.
    old="$(codesign -d -r- "$dest" 2>&1 | awk -F' => ' '/^designated => / {print $2}')"
    [[ -n "$old" ]] && codesign --verify --strict -R="$old" "$app" || exit 1
    mv "$dest" "$stage/previous.app"
fi
if ! mv "$app" "$dest"; then
    [[ ! -e "$stage/previous.app" ]] || mv "$stage/previous.app" "$dest"
    exit 1
fi
rm -rf "$stage/previous.app"
mv "$stage/brain.json" "$support/brain.json"
printf '%s\n' "$runtime" > "$support/onejev-runtime"
echo "已安装：$dest"
codesign -d -r- "$dest"
