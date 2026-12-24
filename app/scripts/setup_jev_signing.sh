#!/bin/bash
# One-time, per-user development identity. Never grant system-wide trust or change other keys' ACLs.
set -euo pipefail
umask 077
name="MiniSkydive-Jev Local Development"
support="$HOME/Library/Application Support/MiniSkydive-Jev"
pin="$support/signing.sha1"
keychain="$HOME/Library/Keychains/login.keychain-db"
if [[ -e "$pin" ]]; then
    echo "已有固定证书记录：${pin}。不会自动换证。"
    exit 0
fi
if security find-certificate -c "$name" "$keychain" >/dev/null 2>&1; then
    echo "同名证书已存在，请核对证书后手动指定指纹，不会创建重复身份。" >&2
    exit 1
fi
mkdir -p "$support"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/jev-sign.XXXXXXXX")"
trap 'rm -f "$tmp/identity.pem" "$tmp/cert.pem"; rmdir "$tmp"' EXIT
# Only a signing leaf, not a CA. The short-lived import files are in a private 0700 directory.
/usr/bin/openssl req -new -x509 -newkey rsa:3072 -sha256 -nodes -days 3650 \
    -subj "/CN=$name" -config <(printf '[req]\ndistinguished_name=dn\n[dn]\nCN=Common Name\n') \
    -addext "basicConstraints=critical,CA:FALSE" \
    -addext "keyUsage=critical,digitalSignature" \
    -addext "extendedKeyUsage=critical,codeSigning" \
    -keyout "$tmp/identity.pem" -out "$tmp/cert.pem"
/usr/bin/openssl x509 -in "$tmp/cert.pem" >> "$tmp/identity.pem"
fingerprint="$(/usr/bin/openssl x509 -in "$tmp/cert.pem" -noout -sha1 -fingerprint | cut -d= -f2 | tr -d :)"
[[ "$fingerprint" =~ ^[[:xdigit:]]{40}$ ]]
security import "$tmp/identity.pem" -k "$keychain" -f pemseq -x -T /usr/bin/codesign
printf '%s\n' "$fingerprint" > "$pin"
echo "本地开发证书已固定：$fingerprint"
