#!/usr/bin/env bash
# ARGUS daily compaction (A, B, C). Installed 2026-11-14 in ~/bin, run from the
# user crontab at 03:30 and at boot. Appends one line to ~/argus-compact.log.
#  1. ~/.cache/pip: pip download cache only (no model weights live in ~/.cache)
#  2. ~/bin/argus-retention.py: deletes old/excess footage (see its docstring)
#  3. data/database.db: VACUUM only when it has free pages, 2 s lock timeout,
#     skipped if the app holds a lock. Rows are never changed.
set -u
exec 9>/tmp/argus-compact.lock
flock -n 9 || exit 0
free_gb() { df -BM --output=avail / | tail -1 | tr -dc 0-9 | awk '{printf "%.1fG", $1/1024}'; }
pct() { df --output=pcent / | tail -1 | tr -dc 0-9; }
B_FREE=$(free_gb); B_PCT=$(pct)

PIP="pip cache none"
if [ -d "$HOME/.cache/pip" ]; then
  PIP="pip cache $(du -sh "$HOME/.cache/pip" 2>/dev/null | cut -f1) removed"
  rm -rf "$HOME/.cache/pip"
fi

RET=$(/usr/bin/python3 "$HOME/bin/argus-retention.py" 2>&1 | paste -sd";" -)

DB=$(/usr/bin/python3 - "$HOME/argus/data/database.db" <<'PY' 2>&1
import sqlite3, sys, os
p = sys.argv[1]
if not os.path.exists(p):
    print("db missing"); sys.exit()
try:
    c = sqlite3.connect(p, timeout=2)
    free = c.execute("pragma freelist_count").fetchone()[0]
    if free == 0:
        print("db vacuum skipped (no free pages)")
    else:
        c.execute("vacuum"); print(f"db vacuumed ({free} free pages)")
    c.close()
except sqlite3.OperationalError as e:
    print(f"db vacuum skipped ({e})")
PY
)

echo "$(date '+%F %T') free ${B_FREE} (${B_PCT}%) -> $(free_gb) ($(pct)%) | ${RET} | ${PIP} | ${DB}" >> "$HOME/argus-compact.log"
