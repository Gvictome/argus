#!/usr/bin/env bash
# ARGUS autostart for A and B (no working systemd unit). Run by the user
# crontab at boot: "@reboot sleep 30 && ~/bin/argus-boot.sh >> ~/argus-boot.log 2>&1".
# Starts the node app only if it is not already running, so it never starts a
# second copy and never restarts a running app (start-argus.sh would).
exec 9>/tmp/argus-boot.lock
flock -n 9 || { echo "$(date '+%F %T') another argus-boot is running, skip"; exit 0; }
if pgrep -u "$USER" -f '^python main.py' >/dev/null; then
  echo "$(date '+%F %T') ARGUS already running (pid $(pgrep -u "$USER" -f '^python main.py' | head -1)), not starting"
  exit 0
fi
echo "$(date '+%F %T') starting ARGUS via ~/start-argus.sh"
"$HOME/start-argus.sh"
