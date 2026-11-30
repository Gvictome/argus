#!/usr/bin/env bash
# Disk use per node, live (every 15 s). Read-only.
K=/c/Users/colab/.ssh/id_ed25519_argus
while true; do
  clear; echo "== ARGUS disk use, $(date +%H:%M:%S) (refreshes every 15 s; recording stops itself under 3 GB free)"
  for pair in "A admin@10.0.0.140" "B admin@10.0.0.128" "C argus3@10.0.0.139"; do set -- $pair
    line=$(timeout 10 ssh -n -i "$K" -o BatchMode=yes -o ConnectTimeout=5 "$2" 'df -h / | tail -1 | awk "{printf \"used %s  free %-6s\", \$5, \$4}"; printf "  clips %s" "$(du -sh ~/argus/media 2>/dev/null | cut -f1)"; printf "  streaming %s" "$(curl -s -m 3 localhost:8000/api/node/streaming | grep -o "\"enabled\":[a-z]*" | cut -d: -f2)"' 2>/dev/null)
    echo "Node $1: ${line:-UNREACHABLE}"
  done
  sleep 15
done
