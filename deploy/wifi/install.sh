#!/usr/bin/env bash
# One-time install of the Wi-Fi switch helper. Run once with sudo by the owner:
#   sudo deploy/wifi/install.sh [node-user]
# Idempotent: safe to re-run. Node user defaults to the user who ran sudo.
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
NODE_USER="${1:-${SUDO_USER:-}}"
[ -n "$NODE_USER" ] && id "$NODE_USER" >/dev/null 2>&1 || { echo "pass the node user: install.sh <user>" >&2; exit 1; }
case "$NODE_USER" in *[!A-Za-z0-9._-]*) echo "bad user name" >&2; exit 1 ;; esac

install -o root -g root -m 755 "$HERE/argus-wifi-switch" /usr/local/sbin/argus-wifi-switch
echo "installed /usr/local/sbin/argus-wifi-switch (root:root 755)"

install -d -o root -g root -m 755 /var/lib/argus
echo "ensured /var/lib/argus"

TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
printf '%s ALL=(root) NOPASSWD: /usr/local/sbin/argus-wifi-switch\n' "$NODE_USER" > "$TMP"
visudo -cf "$TMP" >/dev/null
install -o root -g root -m 440 "$TMP" /etc/sudoers.d/030-argus-wifi
visudo -c >/dev/null
echo "wrote /etc/sudoers.d/030-argus-wifi for user $NODE_USER (visudo-checked)"

for tool in nmcli systemd-run python3 curl ip; do
    command -v "$tool" >/dev/null || echo "WARNING: $tool not found; the helper needs it"
done
echo "done. Restart argus-node so the API can see the helper."
