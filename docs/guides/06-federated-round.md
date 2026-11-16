# 06. Running a federated round, end to end

In a round, each node trains the shared model on its **own** labels, sends
only the model update (never footage) to an aggregator, gets the combined
model back, and decides **on its own** whether to keep it.

Gio runs rounds himself. Nothing starts a round automatically
(`FL_ENABLED=false` on every node).

## 1. The pieces

| Piece | Where it runs | What it is |
|---|---|---|
| `run-round.sh` | Gio's PC, `C:\Users\colab\ARGUS\` | The script that runs the whole round |
| `run-round-console.sh` | Gio's PC, same folder | Wrapper the console button uses: shows the window, saves the log |
| Aggregator (Flower server) | **Node C**, port **8080** | `python sim/fl.py serve --rounds 1 --clients 3 --address 0.0.0.0:8080`, started by the script over SSH; log `/tmp/argus_fl_server.log` on C |
| Round client | Each node (A, B, C) | Started by `POST /api/federated/round` on the node; trains, uploads, then runs the acceptance gate |
| Round panel | Console, `/dashboard/federated` | Shows counts and results; **Check labels** and **Run federated round** buttons |

Settings the script sends (change with environment variables, e.g.
`MIN=30 bash run-round.sh`):

| Setting | Value | Meaning |
|---|---|---|
| `MIN` | 20 | Human labels a node needs to join (`min_samples`) |
| `EPOCHS` | 30 | Training passes on each node |
| `human_only` | true | Train only on human-reviewed labels ([guide 05](05-labeling.md)) |
| Node IPs | `A=`, `B=`, `C=` line at the top | Edit after any network move |

## 2. Before you start (checklist)

1. All three nodes online: the **All nodes** page shows three online cards.
2. Enough labels: click **Check labels** on the Federated page, or
   `bash /c/Users/colab/ARGUS/run-round.sh --check`. Every node at 20+
   human labels, ideally 20+ anomalies each.
3. The IPs at the top of `run-round.sh` match the nodes' current IPs.
4. Node C reachable over SSH (the script starts the aggregator there):
   `ssh -i /c/Users/colab/.ssh/id_ed25519_argus argus3@<C-ip> true` returns
   with no error.
5. Each node has the class-weighted training fix (uncommitted edit, see
   [guide 01 step 9](01-node-setup.md#9-copy-the-fl-training-fix-until-it-is-merged)).
   Check: `ssh -i ... <user>@<ip> 'cd ~/argus && git diff --stat src/federated/head.py'`
   shows `16 ++++++++++++++--`.

## 3. Start the round

### From the console (normal way)
1. On Gio's PC open http://localhost:3004/dashboard/federated (it only works
   from the PC itself, signed in).
2. Click **Run federated round**, then **Yes, start round**.
3. A **Git Bash window** opens (it can open *behind* Chrome; look in the
   taskbar). Its first line is `ARGUS federated round (<time>)  log: <path>`.

### From Git Bash (same thing, by hand)
```bash
bash /c/Users/colab/ARGUS/run-round.sh
```

### Direct node API (advanced)
The script calls this on each node; you can too:
```bash
curl -s -X POST http://<node-ip>:8000/api/federated/round -H 'Content-Type: application/json' \
  -d '{"server": "<C-ip>:8080", "epochs": 30, "min_samples": 20, "human_only": true}'
```
If you leave out `min_samples` the node uses **200**, and `human_only`
defaults to **false**. Always send both. The aggregator must already be
running on C.

## 4. What the window shows

The window prints four blocks. A real run from 2026-11-15 2:01pm (trimmed):

```
== label counts (need 20 human labels each) ==
10.0.0.140 only 239 human-reviewed labels      <- each node's count; 20+ is fine
...
== starting aggregator on Node C (10.0.0.139:8080) ==
started
aggregator is up                               <- Flower server running on C
== asking each node to join ==
10.0.0.140 {"started":true,"server":"10.0.0.139:8080","human_only":true,"labelled_samples":239,...}
...                                            <- every node must say "started":true
== waiting for results (Ctrl+C to stop watching; the round keeps going) ==
[10s] 10.0.0.140: {"running":false,"exit_code":0,...,"result":{"accepted" ...
== aggregator log (Node C) ==
INFO : ... "accepted", "norm": 8.960807, "cosine": 0.6286 ...   <- server screened each update
INFO : {'accuracy': [(1, 0.6237...)], 'balanced_accuracy': [(1, 0.6314...)]}
RESULT: round finished
```

- `"running":true` lines repeat every 10 s while nodes train (watched for up
  to 10 min).
- In the aggregator log, `"accepted"` with `norm` and `cosine` is the
  **server** checking each node's update for poisoning (robust aggregation).
  It is not the node's final decision; that is section 5.
- On success the window says `== DONE (exit 0) ==` and closes after 10 s. On
  failure it says `== FAILED (exit N) ==` and waits for a key.

| Exit code | Meaning | What to do |
|---|---|---|
| 0 | Round finished | Read the results (section 5) |
| 1 | Aggregator did not start on C | Read the last log lines it printed; check SSH to C and that C's `~/argus/.venv` works |
| 3 | A node did not join | That node's line says why (e.g. `only 12 human-reviewed labels, need 20`; no answer = offline) |
| 4 | Still running after 10 min | Nodes keep training; check again later on the Federated page |

Logs: `C:\Users\colab\ARGUS\logs\round-<date-time>.log`; the last job is in
`logs\round-last.json`. On Node C: `/tmp/argus_fl_server.log`.

## 5. Read the result

Open the **Federated** page. For each node it shows **accepted** or
**rejected**, old vs new accuracy, balanced accuracy, anomaly recall, loss,
and the reason. Or from Git Bash:
```bash
curl -s http://<node-ip>:8000/api/federated/round | grep -o '"result":{.*' | head -c 400
```

Each node runs this gate on its own held-out labels
(`accept_candidate` in `src/federated/model_state.py`):

| Case | Decision |
|---|---|
| First model ever on the node | Accept, unless anomaly recall is below 0.5 |
| Balanced accuracy drops by more than 0.01 | **Reject** ("regressed past") |
| Balanced accuracy about the same but loss got worse | **Reject** ("loss rose") |
| Anomaly recall below 0.5 (`FL_MIN_ANOMALY_RECALL`) | **Reject** ("below the 0.5 floor") |
| Otherwise | **Accept**: the node switches to the new model right away |

A rejection is the gate working, not an error. The node keeps its old model.

Results of the 11-15 2:01pm round: **A accepted** (balanced accuracy
0.43 to 0.71), **B accepted** (first model, 0.73), **C rejected**
(0.64 to 0.30: `candidate balanced accuracy 0.3007 regressed past 0.6405 - 0.01`).
Model versions on 11-16: A `fl-r2`, B and C `fl-r1`.

## 6. When a node is rejected

1. **Read the reason** (section 5). It names which check failed.
2. **Balanced accuracy regressed** (Node C on 11-15): that node's data is
   unlike the others (non-IID). C saw mostly vehicles; A and B mostly people.
   Fix: on that node, label more of the classes it is short on, and more
   anomalies; make sure the other nodes have some vehicle labels too. Then run
   another round.
3. **Anomaly recall below 0.5:** the node needs more anomaly labels (swipe
   right, or use staging mode, [guide 05](05-labeling.md#4-staging-mode-acted-out-anomalies)).
4. **Loss rose:** usually too few labels on that node; add labels.
5. Do **not** force a model onto a node, and don't loosen the gate to get an
   "accepted" for a demo. One node rejecting while others accept is a valid
   result to show.
6. Don't run a round with only one node live; show the last results instead.

## If it breaks

| Symptom | Fix |
|---|---|
| Button does nothing or says refused | It only works from `localhost` on Gio's PC, signed in, with no other job running and 15 s after the last launch |
| No window appears | Look behind Chrome or in the taskbar |
| Exit 1 | See section 4; also make sure nothing else holds port 8080 on C |
| A node says `a round is already running` | Wait for it (Federated page) or restart ARGUS on that node |
| A node says `could not reach the aggregator` | Wrong C IP in `run-round.sh`, or the aggregator stopped. Check `/tmp/argus_fl_server.log` on C |
| Federated page shows no result for a node | The node restarted since the round; round results live in memory and reset on restart (the accepted model itself is saved) |
