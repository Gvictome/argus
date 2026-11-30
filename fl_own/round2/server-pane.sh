#!/usr/bin/env bash
# ARGUS round 2, Flower SERVER on Gio's PC (10.0.0.99:8080). Averaging only: weighted FedAvg by examples.
R=/c/Users/colab/ARGUS/round2; RUN=$R/run-$(date +%Y%m%d-%H%M); mkdir -p "$RUN"
REPO=/c/Users/colab/prometheus_workspace/argus-node-controls
VPY=/c/Users/colab/ARGUS/fl-server-venv/Scripts/python.exe
START=/c/Users/colab/ARGUS/fl-own/saved/round1-fedavg-distill10/global.npz
echo "== ARGUS ROUND 2: Flower server on this PC, port 8080"
echo "   averaging: weighted FedAvg (each node counts by its number of training examples)"
echo "   starting model: saved round 1 ($(sha256sum "$START" | cut -c1-12))"
echo "   waiting for Nodes A, B and C to connect..."
cd "$REPO" && "$VPY" fl_own/server.py --aggregation fedavg --init "$(cygpath -m "$START")" --rounds 1 --out "$(cygpath -m "$RUN")" 2>&1 | tee "$RUN/server.log"
if [ -f "$RUN/global-final.npz" ]; then
  echo; echo "== Server done. New global model received from the averaging. Scoring it on every node..."
  bash "$R/finish-round2.sh" "$RUN"
else
  echo "== NO new global model: the round did not finish. See $RUN/server.log"
fi
read -r -p "Press Enter to close this pane"
