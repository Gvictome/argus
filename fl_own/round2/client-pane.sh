#!/usr/bin/env bash
# ARGUS round 2, Flower CLIENT on one node: trains on the node's OWN events, sends weights + example count.
N=$1; HOST=$2; K=/c/Users/colab/.ssh/id_ed25519_argus
echo "== Node $N ($HOST): waiting for the server on 10.0.0.99:8080 ..."
ssh -t -i "$K" -o BatchMode=yes "$HOST" "until timeout 2 bash -c '</dev/tcp/10.0.0.99/8080' 2>/dev/null; do sleep 2; done; echo 'server is up: connecting'; cd ~/argus && PYTHONPATH=\$HOME/argus .venv/bin/python ~/argus-fl/code/client.py own $N ~/argus-fl/data ~/argus-fl/runs/round2-\$(date +%Y%m%d-%H%M) --address 10.0.0.99:8080 --epochs 30 --beta 10"
echo "== Node $N client finished"
read -r -p "Press Enter to close this pane"
