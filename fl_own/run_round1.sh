#!/usr/bin/env bash
# PC driver for ARGUS federated learning on the nodes' own events (approved plan, 2026-11-29).
# The PC ONLY averages (Flower server). Every bit of training runs on the nodes.
#   1. base: nodes train on their COCO shares, server averages (BASE_ROUNDS rounds)
#   2. report 0: every node scores the base model on its fixed test sets
#   3. round 1: every node trains on its OWN events from the base, sends its update,
#      server averages, global comes back; every node scores base, its local model, global
set -u
BASE_ROUNDS=${BASE_ROUNDS:-20}; BASE_EPOCHS=${BASE_EPOCHS:-2}; OWN_EPOCHS=${OWN_EPOCHS:-30}
K=/c/Users/colab/.ssh/id_ed25519_argus
REPO=/c/Users/colab/prometheus_workspace/argus-node-controls
W=/c/Users/colab/ARGUS/fl-own/run-$(date +%Y%m%d-%H%M); mkdir -p $W/results
VPY=/c/Users/colab/ARGUS/fl-server-venv/Scripts/python.exe
declare -A HOST=([A]=admin@10.0.0.140 [B]=admin@10.0.0.128 [C]=argus3@10.0.0.139)
log() { echo "$(date +%T) $*" | tee -a $W/run.log; }
win() { cygpath -m "$1"; }
on() { timeout ${3:-60} ssh -n -i $K -o BatchMode=yes -o ConnectTimeout=10 "${HOST[$1]}" "$2"; }
check() { for n in A B C; do on $n true 15 || { log "NODE $n UNREACHABLE - stopping"; exit 3; }; done; }

start_client() {  # node mode outdir epochs
  timeout 30 ssh -i $K -o BatchMode=yes "${HOST[$1]}" "bash -s" <<EOF
cd ~/argus; export PYTHONPATH=\$HOME/argus OMP_NUM_THREADS=2; mkdir -p $3
setsid nohup nice -n 10 .venv/bin/python ~/argus-fl/code/client.py $2 $1 ~/argus-fl/data $3 --address 10.0.0.99:8080 --epochs $4 > $3/client.out 2>&1 < /dev/null &
echo "client $1 $2 started"
EOF
}

serve() {  # outdir init rounds mode epochs nodedir
  local O=$1
  (cd $REPO && $VPY fl_own/server.py --out $(win $O) --init $2 --rounds $3 > $O.server.out 2>&1) &
  local SP=$!
  for i in $(seq 1 30); do netstat -an | grep -q "0.0.0.0:8080 .*LISTENING" && break; sleep 1; done
  for n in A B C; do start_client $n $4 $6 $5 >> $W/run.log 2>&1 || { log "client $n failed to start"; kill $SP; exit 4; }; done
  for i in $(seq 1 1800); do kill -0 $SP 2>/dev/null || break; sleep 1; done
  if kill -0 $SP 2>/dev/null; then log "server timed out"; kill $SP; exit 5; fi
  [ -f $O/global-final.npz ] || { log "no global model from $O"; exit 6; }
}

push_model() {  # local file, remote name
  for n in A B C; do timeout 60 scp -q -i $K $1 ${HOST[$n]}:argus-fl/models/$2 || { log "copy to $n failed"; exit 7; }; done
}

evaluate_all() {  # tag, model args (remote paths), extra
  for n in A B C; do
    on $n "cd ~/argus && PYTHONPATH=\$HOME/argus nice -n 10 .venv/bin/python ~/argus-fl/code/evaluate.py ~/argus-fl/data ~/argus-fl/results/$1.json $2 $3" 900 >> $W/run.log 2>&1 &
  done
  wait
  for n in A B C; do mkdir -p $W/results/$n; timeout 60 scp -q -i $K ${HOST[$n]}:argus-fl/results/$1.json $W/results/$n/ || log "fetch $1 from $n failed"; done
}

check
for n in A B C; do on $n "mkdir -p ~/argus-fl/models ~/argus-fl/results ~/argus-fl/runs"; done
log "1. base model: nodes train on COCO shares, $BASE_ROUNDS rounds x $BASE_EPOCHS epochs; PC averages"
serve $W/base untrained $BASE_ROUNDS base $BASE_EPOCHS '~/argus-fl/runs/base'
push_model $W/base/global-final.npz base.npz
log "base done"
check
log "2. report 0: base model on every node"
evaluate_all report0 "base=\$HOME/argus-fl/models/base.npz" "--shuffled-from \$HOME/argus-fl/models/base.npz"
log "report 0 done"
check
log "3. round 1: nodes train on their OWN events from the base, PC averages"
serve $W/round1 $(win $W/base/global-final.npz) 1 own $OWN_EPOCHS '~/argus-fl/runs/round1'
push_model $W/round1/global-final.npz global-r1.npz
evaluate_all report1 "base=\$HOME/argus-fl/models/base.npz local=\$HOME/argus-fl/runs/round1/local-r1.npz global_r1=\$HOME/argus-fl/models/global-r1.npz" ""
for n in A B C; do timeout 60 scp -q -i $K "${HOST[$n]}:argus-fl/runs/round1/client.jsonl" $W/results/$n/round1-client.jsonl; timeout 60 scp -q -i $K "${HOST[$n]}:argus-fl/data/embed_summary.json" $W/results/$n/; done
cp $W/round1/server.jsonl $W/results/round1-server.jsonl
log "ROUND 1 DONE -> $W"
