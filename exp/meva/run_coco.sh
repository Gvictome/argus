#!/usr/bin/env bash
# COCO local training from fl-r1 (5 seeds) + MEVA from fl-r1 seeds 1-4, ONE run at a time.
# Then every model is scored on three test sets: MEVA test, COCO test, own camera (YOLO class).
set -u
N="$1"; E=~/argus-exp; C=$E/meva/code; MV=$E/meva/node-$N.jsonl; CO=$E/coco/node-$N.jsonl; OWN=$E/own/node-$N.jsonl
M=$E/meva/models; MC=$E/coco/models; R=$E/compare; mkdir -p $MC $R $E/own
cd ~/argus; export PYTHONPATH=$HOME/argus OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python"; FL=$HOME/argus/data/fl_models/fl-r1.npz; date +%s > $R/start
$PY $C/own_camera.py $HOME/argus/data/training/samples.jsonl $OWN > $R/own.json
for s in 0 1 2 3 4; do nice -n 15 $PY $C/local_train.py $CO $FL $MC/coco-flr1-s$s.npz --seed $s >> $R/train.log 2>&1; done
for s in 1 2 3 4; do nice -n 15 $PY $C/local_train.py $MV $FL $M/meva-flr1-s$s.npz --seed $s >> $R/train.log 2>&1; done
cp $M/local-from-flr1.npz $M/meva-flr1-s0.npz
heads="fl-r1=$FL untrained=untrained"
for s in 0 1 2 3 4; do heads="$heads meva-s$s=$M/meva-flr1-s$s.npz coco-s$s=$MC/coco-flr1-s$s.npz"; done
for t in meva:$MV coco:$CO own:$OWN; do nice -n 15 $PY $C/eval_head.py ${t#*:} $heads --json $R/test-${t%%:*}.json > /dev/null; done
date +%s > $R/done; echo DONE
