#!/usr/bin/env bash
# PC driver: (federated step -> local fine-tune) x up to MAXC cycles, 5 seed chains.
# F1 = federated from fl-r1 (5 rounds x 4 epochs). Each later F<c> starts from the train-size-weighted
# average of the nodes' L<c-1> models. L<c> = local fine-tune from F<c>. Stops early if a node drops,
# or if the mean MEVA balanced accuracy over nodes stops improving (< +0.005) for both F and L.
set -u
MAXC=${MAXC:-3}; SEEDS="0 1 2 3 4"; K=/c/Users/colab/.ssh/id_ed25519_argus
REPO=/c/Users/colab/prometheus_workspace/argus-node-controls; X=/c/Users/colab/ARGUS/exp-meva
# TAG names the run (node dir ~/argus-exp/meva/<TAG>, PC dir $X/<TAG>); LOCAL_ARGS go to local_train.py;
# REUSE_F1 = a previous run dir whose F1-s* models are reused (paired comparison).
TAG=${TAG:-cyc}; LOCAL_ARGS=${LOCAL_ARGS:-}; REUSE_F1=${REUSE_F1:-}
W=$X/$([ $TAG = cyc ] && echo cycle || echo $TAG); mkdir -p $W/res
VPY=/c/Users/colab/ARGUS/fl-server-venv/Scripts/python.exe
declare -A HOST=([A]=admin@10.0.0.140 [B]=admin@10.0.0.128 [C]=argus3@10.0.0.139)
declare -A NTRAIN=([A]=8669 [B]=11081 [C]=11043)
log() { echo "$(date +%T) $*" | tee -a $W/cycle.log; }
on() { timeout ${3:-60} ssh -n -i $K -o BatchMode=yes -o ConnectTimeout=10 "${HOST[$1]}" "$2"; }
check_nodes() { for n in A B C; do on $n true 15 || { log "NODE $n UNREACHABLE - stopping"; exit 3; }; done; }
win() { cygpath -m "$1"; }
prev_f=0; prev_l=0
for c in $(seq 1 $MAXC); do
  check_nodes
  for s in $SEEDS; do
    F=$W/F$c-s$s.npz
    if [ $c = 1 ] && [ -n "$REUSE_F1" ] && [ -f $REUSE_F1/F1-s$s.npz ]; then cp $REUSE_F1/F1-s$s.npz $F; log "F1-s$s reused from $REUSE_F1"
    elif [ $c = 1 ] && [ $s = 0 ] && [ -f $X/fed-s0/global-final.npz ]; then cp $X/fed-s0/global-final.npz $F; log "F1-s0 reused from round 1"
    else
      if [ $c = 1 ]; then INIT=$X/fl-r1.npz; else
        INIT=$W/init-c$c-s$s.npz; args=""
        for n in A B C; do scp -q -i $K ${HOST[$n]}:argus-exp/meva/$TAG/L$((c-1))-s$s.npz $W/L$((c-1))-s$s-$n.npz; args="$args $(win $W/L$((c-1))-s$s-$n.npz):${NTRAIN[$n]}"; done
        python $REPO/exp/meva/avg_models.py $(win $INIT) $args >> $W/cycle.log
      fi
      O=$W/fedrun-c$c-s$s; mkdir -p $O
      (cd $REPO && OMP_NUM_THREADS=2 $VPY exp/meva/server.py --address 0.0.0.0:8080 --clients 3 --rounds 5 \
         --init $(win $INIT) --out $(win $O) > $W/server-c$c-s$s.out 2>&1) &
      SP=$!
      for i in $(seq 1 30); do netstat -an | grep -q "0.0.0.0:8080 .*LISTENING" && break; sleep 1; done
      for n in A B C; do on $n "~/argus-exp/meva/code/cycle_node.sh client $n $c $s $TAG" 20 >> $W/cycle.log; done
      for i in $(seq 1 600); do kill -0 $SP 2>/dev/null || break; sleep 1; done
      if kill -0 $SP 2>/dev/null; then log "server c$c s$s timed out - stopping"; kill $SP; exit 4; fi
      [ -f $O/global-final.npz ] || { log "no global model c$c s$s - stopping"; exit 5; }
      cp $O/global-final.npz $F; log "F$c-s$s done ($(grep -c '"aggregation"' $O/server.jsonl) rounds)"
    fi
    for n in A B C; do on $n "mkdir -p ~/argus-exp/meva/$TAG/res" 15; scp -q -i $K $F ${HOST[$n]}:argus-exp/meva/$TAG/F$c-s$s.npz; done
  done
  check_nodes
  for n in A B C; do on $n "~/argus-exp/meva/code/cycle_node.sh local $n $c $TAG $LOCAL_ARGS" 3600 >> $W/cycle.log & done
  wait
  for n in A B C; do mkdir -p $W/res/$n; scp -q -i $K "${HOST[$n]}:argus-exp/meva/$TAG/res/c$c-*.json" $W/res/$n/; done
  read f l < <(python - $(win $W/res) $c <<'PY'
import json,sys,numpy as np
R,c=sys.argv[1],sys.argv[2]
def m(k): return np.mean([json.load(open(f"{R}/{n}/c{c}-s{s}-meva.json"))["results"][k]["balanced_accuracy"] for n in "ABC" for s in range(5)])
print(round(m("F"),4), round(m("L"),4))
PY
)
  log "cycle $c: mean MEVA bal acc over nodes+seeds  federated $f  local $l"
  if [ $c -gt 1 ] && python -c "import sys; sys.exit(0 if ($f-$prev_f < 0.005 and $l-$prev_l < 0.005) else 1)"; then log "no improvement - stopping after cycle $c"; break; fi
  prev_f=$f; prev_l=$l
done
log "CYCLE DONE"
