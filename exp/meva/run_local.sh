#!/usr/bin/env bash
# Local MEVA training on this node: 5 seeds real, 5 seeds shuffled labels, 1 from fl-r1. Then score all on test.
set -u
N="$1"; E=~/argus-exp/meva; C=$E/code; D=$E/node-$N.jsonl; M=$E/models; R=$E/results; mkdir -p $M $R
cd ~/argus; export PYTHONPATH=$HOME/argus OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python"; date +%s > $R/local.start
jobs=()
for s in 0 1 2 3 4; do jobs+=("$C/local_train.py $D untrained $M/local-s$s.npz --seed $s"); jobs+=("$C/local_train.py $D untrained $M/shuffled-s$s.npz --seed $s --shuffle-labels"); done
jobs+=("$C/local_train.py $D $HOME/argus/data/fl_models/fl-r1.npz $M/local-from-flr1.npz --seed 0")
for j in "${jobs[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 2; done
  nice -n 15 $PY $j >> $R/local-train.log 2>&1 &
done
wait
args=""; for s in 0 1 2 3 4; do args="$args local-s$s=$M/local-s$s.npz shuffled-s$s=$M/shuffled-s$s.npz"; done
$PY $C/eval_head.py $D fl-r1=$HOME/argus/data/fl_models/fl-r1.npz untrained=untrained local-from-flr1=$M/local-from-flr1.npz $args --json $R/after-local.json > /dev/null
date +%s > $R/local.done; echo DONE
