#!/usr/bin/env bash
# After the server: send the new global to the nodes, score base / round 1 / round 2 on every node, show the table.
RUN=$1; K=/c/Users/colab/.ssh/id_ed25519_argus; REPO=/c/Users/colab/prometheus_workspace/argus-node-controls
SAVED=/c/Users/colab/ARGUS/fl-own/saved/round2-fedavg-distill10
declare -A H=([A]=admin@10.0.0.140 [B]=admin@10.0.0.128 [C]=argus3@10.0.0.139)
for n in A B C; do ( timeout 60 scp -q -i $K "$RUN/global-final.npz" ${H[$n]}:argus-fl/models/round2.npz && \
  timeout 900 ssh -n -i $K -o BatchMode=yes ${H[$n]} "cd ~/argus && PYTHONPATH=\$HOME/argus nice -n 10 .venv/bin/python ~/argus-fl/code/evaluate.py ~/argus-fl/data ~/argus-fl/results/report-round2.json base=\$HOME/argus-fl/models/base.npz round1=\$HOME/argus-fl/models/current-global.npz round2=\$HOME/argus-fl/models/round2.npz > /dev/null" && \
  mkdir -p "$RUN/results/$n" && timeout 60 scp -q -i $K ${H[$n]}:argus-fl/results/report-round2.json "$RUN/results/$n/report.json" && echo "   Node $n scored" ) & done; wait
python "$REPO/fl_own/round_report.py" "$(cygpath -m "$RUN/results")" "$(cygpath -m "$RUN/RESULTS.md")" --prev round1 --new round2
mkdir -p "$SAVED" && cp "$RUN/global-final.npz" "$SAVED/global.npz" && cp -r "$RUN/results" "$RUN/RESULTS.md" "$RUN/server.log" "$SAVED/" 2>/dev/null
echo "Saved as $SAVED (round 2 model + results). The live detector was not changed."
code "$(cygpath -m "$RUN/RESULTS.md")" 2>/dev/null
