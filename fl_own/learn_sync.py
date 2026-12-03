"""Send the recorded numbers behind the console's "Learn More" tab (PC side).

    python fl_own/learn_sync.py            (all finished rounds)
    python fl_own/learn_sync.py --dry-run  (print, do not post)

Reads only what the rounds recorded, plus one measurement per saved model:
  round 1  = the saved round 1 global (compare run, weighted FedAvg, distill beta 10,
             seed 0): node updates and example counts in ARGUS/fl-own/compare.
  round 2  = live runs in ARGUS/fl-own/live/run-<id> that finished (results-A/B/C.json
             and global-final.npz), with each node's ~/argus-fl/runs/live-<id>/client.jsonl.
On each node the starting model, the node's own update and the new global are scored
on that node's held-out own events (val split, YOLO labels at confidence >= 0.6), so
"val loss before vs after local training" uses the exact weights that were sent.
Posts one record per round to the console (POST /api/fl/learn, runner token).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

CONSOLE = "http://10.0.0.139:3004/api/fl/learn"
TOKEN_FILE = Path(r"C:\Users\colab\ARGUS\round2\runner-token.txt")
KEY = r"C:\Users\colab\.ssh\id_ed25519_argus"
FL = Path(r"C:\Users\colab\ARGUS\fl-own")
ROUND1 = FL / "saved" / "round1-fedavg-distill10"
COMPARE = FL / "compare"
NODES = {"A": "admin@10.0.0.140", "B": "admin@10.0.0.128", "C": "argus3@10.0.0.139"}
TESTS = ("coco", "own", "human")
MAX_EPOCHS = 30  # --epochs used by local_update.py (round 1) and the live clients
TMP = "argus-fl/learn-tmp"

# Runs on the node: score each model on the node's held-out own events.
NODE_EVAL = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "argus-fl" / "code"))
from client import load_data
from common import Head, wilson
_, _, Xv, yv = load_data("own", str(Path.home() / "argus-fl" / "data"))[:4]  # 5 values since 12-01
out = {"n": int(len(yv))}
for name in sys.argv[1:]:
    h = Head(seed=0).load(str(Path.home() / "argus-fl" / "learn-tmp" / f"{name}.npz"))
    k = int((h.predict(Xv) == yv).sum())
    out[name] = {"val_loss": round(float(h.loss(Xv, yv)), 4), "val_acc": round(k / max(1, len(yv)), 4),
                 "val_acc_95": wilson(k, int(len(yv)))}
print(json.dumps(out))
"""


def weights(path: Path) -> list[np.ndarray]:
    z = np.load(path)
    return [z[f"arr_{i}"].astype(np.float64) for i in range(4)]


def norm(ws) -> float:
    return float(np.sqrt(sum((w ** 2).sum() for w in ws)))


def dist(a, b) -> float:
    return norm([x - y for x, y in zip(a, b)])


def ssh(node: str, cmd: str, timeout: int = 120, stdin: str | None = None) -> str:
    r = subprocess.run(["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", NODES[node], cmd],
                       input=stdin, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"Node {node}: {r.stderr.strip()[-300:]}")
    return r.stdout


def score_on_node(node: str, files: dict[str, Path]) -> dict:
    """Val loss / accuracy of each model on the node's held-out own events."""
    ssh(node, f"mkdir -p ~/{TMP}", 30)
    try:
        for name, src in files.items():
            subprocess.run(["scp", "-q", "-i", KEY, str(src), f"{NODES[node]}:{TMP}/{name}.npz"],
                           check=True, timeout=60)
        out = ssh(node, f"cd ~/argus && PYTHONPATH=$HOME/argus nice -n 10 .venv/bin/python - {' '.join(files)}",
                  300, stdin=NODE_EVAL)
        return json.loads(out.strip().splitlines()[-1])
    finally:
        ssh(node, f"rm -rf ~/{TMP}", 30)


def client_log(node: str, run_id: str) -> dict:
    lines = ssh(node, f"cat ~/argus-fl/runs/live-{run_id}/client.jsonl 2>/dev/null; true", 30).splitlines()
    st: dict = {}
    for ln in lines:
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if d.get("kind") == "ready":
            st["train"], st["per_class"] = d["train"], d.get("train_per_class")
        elif d.get("kind") == "fit":
            st.update(kept_epoch=d["kept_epoch"], update_norm=d["update_norm"], val_after=d["val_loss"])
        elif d.get("kind") == "global":
            st["val_global"] = d["val_loss"]
    return st


def node_record(train, per_class, kept, upd, start_norm, scores, val_after_logged=None, val_global=None) -> dict:
    s0, s1, s2 = scores.get("start", {}), scores.get("local", {}), scores.get("global", {})
    return {
        "train": train, "perClass": per_class, "keptEpoch": kept, "maxEpochs": MAX_EPOCHS,
        "updateNorm": round(upd, 4), "updatePct": round(100 * upd / start_norm, 2), "valN": scores.get("n"),
        "valBefore": s0.get("val_loss"), "valAfter": s1.get("val_loss", val_after_logged),
        "valGlobal": s2.get("val_loss", val_global),
        "accBefore": s0.get("val_acc"), "accBefore95": s0.get("val_acc_95"),
        "accAfter": s1.get("val_acc"), "accAfter95": s1.get("val_acc_95"),
        "accGlobal": s2.get("val_acc"), "accGlobal95": s2.get("val_acc_95"),
    }


def round1_record() -> dict:
    base, g1 = ROUND1 / "base.npz", ROUND1 / "global.npz"
    counts = json.loads((COMPARE / "globals-b10" / "aggregate.json").read_text())["counts"]
    wb, w1 = weights(base), weights(g1)
    nodes = {}
    for n in NODES:
        local = COMPARE / "updates-b10" / n / "local-s0.npz"
        sc = score_on_node(n, {"start": base, "local": local, "global": g1})
        c = counts[n]
        nodes[n] = node_record(c["n"], c["per_class"], c["kept_epoch"]["0"], dist(weights(local), wb), norm(wb), sc)
    numbers = json.loads((ROUND1 / "numbers.json").read_text())
    acc = [{"node": n, "test": t, "points": [{"model": "base", "value": v["base"], "ci95": None},
                                             {"model": "round1", "value": v["round1"], "ci95": v.get("round1_95")}]}
           for n, tests in numbers.items() for t, v in tests.items()]
    return {"id": "round1", "round": 1, "label": "Round 1", "startModel": "base",
            "source": "weighted FedAvg of the nodes' own-event updates, distill beta 10, seed 0 "
                      "(saved as round1-fedavg-distill10)",
            "startNorm": round(norm(wb), 3), "newNorm": round(norm(w1), 3),
            "globalMove": round(dist(w1, wb), 4), "nodes": nodes, "accuracy": acc}


def live_record(run: Path) -> dict | None:
    run_id = run.name.removeprefix("run-")
    res = {n: run / f"results-{n}.json" for n in NODES}
    if not (run / "global-final.npz").exists() or not all(p.exists() for p in res.values()):
        return None  # the round did not finish
    start = next((Path(d["init"]) for d in map(json.loads, (run / "server.jsonl").read_text().splitlines())
                  if d.get("kind") == "server_start"), None)
    if start is None or not start.exists():
        return None
    ws, wn = weights(start), weights(run / "global-final.npz")
    nodes = {}
    for n in NODES:
        log = client_log(n, run_id)
        tmp = run / f".local-{n}.npz"  # the weights the node sent (it saves them as local-r1.npz)
        subprocess.run(["scp", "-q", "-i", KEY, f"{NODES[n]}:argus-fl/runs/live-{run_id}/local-r1.npz", str(tmp)],
                       check=True, timeout=60)
        try:
            sc = score_on_node(n, {"start": start, "local": tmp, "global": run / "global-final.npz"})
            upd = log.get("update_norm", dist(weights(tmp), ws))
        finally:
            tmp.unlink(missing_ok=True)
        nodes[n] = node_record(log.get("train"), log.get("per_class"), log.get("kept_epoch"), upd, norm(ws), sc,
                               log.get("val_after"), log.get("val_global"))
    acc = []
    for n, p in res.items():
        r = json.loads(p.read_text())
        for t in TESTS:
            if t in r.get("base", {}):
                acc.append({"node": n, "test": t, "points": [
                    {"model": m, "value": r[m][t]["balanced_accuracy"], "ci95": r[m][t].get("balanced_accuracy_95")}
                    for m in ("base", "round1", "round2") if t in r.get(m, {})]})
    return {"id": run_id, "round": 2, "label": f"Round 2 (run {run_id})", "startModel": "round1",
            "source": f"live run {run_id}: Flower server on the PC, clients on Nodes A, B and C",
            "startNorm": round(norm(ws), 3), "newNorm": round(norm(wn), 3),
            "globalMove": round(dist(wn, ws), 4), "nodes": nodes, "accuracy": acc}


def post(rec: dict) -> None:
    token = TOKEN_FILE.read_text().strip()
    req = urllib.request.Request(CONSOLE, method="POST", data=json.dumps(rec).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        print(f"posted {rec['id']}: HTTP {r.status}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    recs = [round1_record()] + [r for r in map(live_record, sorted((FL / "live").glob("run-*"))) if r]
    for rec in recs:
        print(json.dumps(rec, indent=1)) if a.dry_run else post(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
