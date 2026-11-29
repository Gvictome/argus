#!/usr/bin/env bash
# Node side of the MEVA cycle. Live model untouched; everything under ~/argus-exp/meva/cyc.
#   cycle_node.sh client <N> <cycle> <seed> [tag]   start a federated client in the background
#   cycle_node.sh local  <N> <cycle> [tag] [local_train args...]   for seeds 0-4: fine-tune F<c>-s<s> -> L<c>-s<s> (<=10 epochs,
#                                             early stopping on validation), score F and L on 3 test sets
set -u
cmd="$1"; N="$2"; c="$3"; E=~/argus-exp; C=$E/meva/code
cd ~/argus; export PYTHONPATH=$HOME/argus OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; PY=.venv/bin/python
if [ "$cmd" = client ]; then
  s="$4"; Y=$E/meva/${5:-cyc}; mkdir -p $Y/res; O=$Y/fedrun-c$c-s$s; mkdir -p $O
  setsid nohup nice -n 15 $PY $C/client.py $E/meva/node-$N.jsonl untrained $O --address 10.0.0.99:8080 \
    --node-name $N --epochs 4 --seed $s > $O/client.out 2>&1 < /dev/null &
  echo "client $N c$c s$s pid $!"; exit 0
fi
Y=$E/meva/${4:-cyc}; mkdir -p $Y/res; shift 4 2>/dev/null || shift $#; EXTRA="$*"
for s in 0 1 2 3 4; do
  nice -n 15 $PY $C/local_train.py $E/meva/node-$N.jsonl $Y/F$c-s$s.npz $Y/L$c-s$s.npz --epochs 10 --seed $s $EXTRA >> $Y/res/local.log 2>&1
  for t in meva:$E/meva/node-$N.jsonl coco:$E/coco/node-$N.jsonl own:$E/own/node-$N.jsonl; do
    nice -n 15 $PY $C/eval_head.py ${t#*:} F=$Y/F$c-s$s.npz L=$Y/L$c-s$s.npz --json $Y/res/c$c-s$s-${t%%:*}.json > /dev/null
  done
done
echo "local $N c$c done"
