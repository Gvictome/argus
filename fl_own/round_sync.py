"""Send each finished round's recorded details to the console (PC side).

    python fl_own/round_sync.py              (every finished round)
    python fl_own/round_sync.py --round 3    (one round; the live runner calls this after 'done')
    python fl_own/round_sync.py --dry-run    (print, do not post)

The console already saves every round from the runner's 'done' post. This adds what
only the PC and the nodes hold, for the round history and the Learn More tab:
  * per-class test counts; classes with fewer than MIN_TEST examples are "too few to
    score" and are left out of the headline balanced accuracy and its 95% interval
  * per node: training class mix, epochs kept, update size (L2 distance between the
    weights received and the weights sent), FedAvg weight (examples / total)
  * val loss (cross-entropy on the node's held-out own events) of the starting model,
    the node's own update and the new global
  * global move (L2 distance between the round's starting and new global model)
Rounds: round 1 is the saved model (compare run, weighted FedAvg, distill beta 10,
seed 0); every finished live run in live_dir is the next round (rounds.json).
No hand labels: the human-label test is never scored or sent.
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from live_runner import load_config  # noqa: E402  (addresses shared with the runner)

MIN_TEST = 10          # fewer test examples than this: "too few to score"
MAX_EPOCHS = 30        # --epochs of local_update.py (round 1) and the live clients
TESTS = ("coco", "own")  # never "human" (hand labels)
CLASSES = ("person", "vehicle", "animal", "package")
ROUND1_COUNTS = "compare/globals-b10/aggregate.json"
ROUND1_LOCAL = "compare/updates-b10/{node}/local-s0.npz"
TMP = "argus-fl/round-sync-tmp"


def filtered_metrics(y, pred, groups, metrics, min_n):
    """metrics() on the examples whose true class has at least min_n test examples.
    Balanced accuracy is then the mean recall over the scored classes and the 95%
    bootstrap interval is for that same number. Returns (metrics, too_few)."""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    counts = np.bincount(y, minlength=4) if len(y) else np.zeros(4, int)
    keep = [c for c in range(4) if counts[c] >= min_n]
    too_few = [{"cls": c, "n": int(counts[c])} for c in range(4) if 0 < counts[c] < min_n]
    mask = np.isin(y, keep)
    if not mask.any():
        return None, too_few
    return metrics(y[mask], pred[mask], groups=groups[mask]), too_few


# Runs on the node: scores each model on the node's test sets (coco, own) and the
# val loss on its held-out own events. argv: names of models in ~/TMP/<name>.npz.
NODE_SCORE = r'''
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home() / "argus-fl" / "code"))
from common import CONF_MIN, Head, metrics
from client import load_data
MIN_TEST = %d
%s
d = Path.home() / "argus-fl" / "data"
own, coco = np.load(d / "own.npz"), np.load(d / "coco.npz")
cte, ote = coco["split"] == "test", own["split"] == "test"
tests = {"coco": (coco["emb"][cte], coco["y"][cte], coco["group"][cte]),
         "own": (own["emb"][ote], own["yolo"][ote], own["block"][ote])}
_, _, Xv, yv = load_data("own", str(d))[:4]  # client.py >= 12-01 also returns the filter info
out = {"valN": int(len(yv)), "tests": {k: np.bincount(v[1], minlength=4).tolist() for k, v in tests.items()},
       "models": {}}
for name in sys.argv[1:]:
    h = Head(seed=0).load(str(Path.home() / "%s" / (name + ".npz")))
    m = {"valLoss": round(float(h.loss(Xv, yv)), 4)}
    for k, (X, y, g) in tests.items():
        pred = h.predict(X)
        full = metrics(y, pred, groups=g)
        sc, few = filtered_metrics(y, pred, g, metrics, MIN_TEST)
        m[k] = {"all": full["balanced_accuracy"], "tooFew": few,
                "value": sc["balanced_accuracy"] if sc else None, "ci95": sc["balanced_accuracy_95"] if sc else None,
                "recall": {c: full["per_class"][c]["recall"] for c in full["per_class"]}}
    out["models"][name] = m
print(json.dumps(out))
'''


def node_script() -> str:
    return NODE_SCORE % (MIN_TEST, inspect.getsource(filtered_metrics), TMP)


def weights(path: Path) -> list:
    z = np.load(path)
    return [z[f"arr_{i}"].astype(np.float64) for i in range(4)]


def l2(ws) -> float:
    return float(np.sqrt(sum((w ** 2).sum() for w in ws)))


def dist(a, b) -> float:
    return l2([x - y for x, y in zip(a, b)])


def fedavg_weights(train: dict) -> dict:
    """Weighted FedAvg: each node counts in proportion to its training examples."""
    total = sum(v for v in train.values() if v)
    return {n: round(v / total, 4) if total and v else None for n, v in train.items()}


def verdict_inputs(test_entry: dict) -> dict:
    """Trim a node's per-model test score to what the console shows."""
    return {k: test_entry[k] for k in ("value", "ci95", "all", "recall")}


class Sync:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.nodes = dict(cfg["nodes"])
        self.key = cfg["ssh_key"]
        self.live = Path(cfg["live_dir"])
        self.start_model = Path(cfg["start_model"])
        self.fl = self.start_model.parent.parent.parent       # ...\fl-own
        self.url = cfg["console_url"].replace("/api/fl/live/runner", "/api/fl/rounds")

    # ---- transport -------------------------------------------------------
    def ssh(self, n: str, cmd: str, timeout: int = 60, stdin: str | None = None) -> str:
        r = subprocess.run(["ssh", "-i", self.key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                            self.nodes[n], cmd], input=stdin, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"Node {n}: {r.stderr.strip()[-300:]}")
        return r.stdout

    def scp(self, n: str, src: Path, name: str) -> None:
        subprocess.run(["scp", "-q", "-i", self.key, str(src), f"{self.nodes[n]}:{TMP}/{name}.npz"],
                       check=True, timeout=60)

    def score(self, n: str, pc_models: dict, node_models: dict) -> dict:
        """pc_models: name -> PC path (copied up); node_models: name -> path on the node."""
        self.ssh(n, f"rm -rf ~/{TMP} && mkdir -p ~/{TMP}", 30)
        try:
            for name, src in pc_models.items():
                self.scp(n, src, name)
            for name, src in node_models.items():
                self.ssh(n, f"cp {src} ~/{TMP}/{name}.npz", 30)
            names = " ".join(list(pc_models) + list(node_models))
            out = self.ssh(n, f"cd ~/argus && PYTHONPATH=$HOME/argus nice -n 10 .venv/bin/python - {names}",
                           600, stdin=node_script())
            return json.loads(out.strip().splitlines()[-1])
        finally:
            try:
                self.ssh(n, f"rm -rf ~/{TMP}", 30)
            except Exception:  # cleanup only; the next run clears it too
                pass

    def client_log(self, n: str, run_id: str) -> dict:
        lines = self.ssh(n, f"cat ~/argus-fl/runs/live-{run_id}/client.jsonl 2>/dev/null; true", 30).splitlines()
        st: dict = {}
        for ln in lines:
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if d.get("kind") == "ready":
                st.update(train=d.get("train"), perClass=d.get("train_per_class"))
            elif d.get("kind") == "fit":
                st.update(keptEpoch=d.get("kept_epoch"), updateNorm=d.get("update_norm"))
        return st

    # ---- rounds ----------------------------------------------------------
    def rounds(self) -> list[dict]:
        """[{round, runId, dir, start, new, finished}] for every finished round."""
        saved = self.start_model.parent
        out = [{"round": 1, "runId": "saved", "dir": saved, "start": saved / "base.npz",
                "new": self.start_model, "finished": None}]
        f = self.live / "rounds.json"
        for r in json.loads(f.read_text(encoding="utf-8")) if f.exists() else []:
            if r.get("round") == 1:
                out[0]["finished"] = r.get("finished")
            d = Path(r["dir"])
            if r.get("round", 0) >= 2 and (d / "global-final.npz").exists():
                out.append({"round": r["round"], "runId": r["runId"], "dir": d, "start": Path(r["startedFrom"]),
                            "new": d / "global-final.npz", "finished": r.get("finished"),
                            "startRound": r.get("startRound", r["round"] - 1),
                            "accepted": r.get("accepted", True), "gate": r.get("gate", "")})
        return sorted(out, key=lambda r: r["round"])

    def record(self, r: dict) -> dict:
        rnd = r["round"]
        ws, wn = weights(r["start"]), weights(r["new"])
        start_norm = l2(ws)
        prev_round = r.get("startRound", rnd - 1)   # rejected rounds: the chain skips them
        prev_name = "base" if rnd == 1 else f"round{prev_round}"
        nodes, tests = {}, []
        counts = json.loads((self.fl / ROUND1_COUNTS).read_text())["counts"] if rnd == 1 else {}
        for n in self.nodes:
            if rnd == 1:
                local_pc = self.fl / ROUND1_LOCAL.format(node=n)
                c = counts[n]
                info = {"train": c["n"], "perClass": c["per_class"], "keptEpoch": c["kept_epoch"]["0"],
                        "updateNorm": round(dist(weights(local_pc), ws), 4)}
                sc = self.score(n, {"start": r["start"], "new": r["new"], "local": local_pc}, {})
            else:
                info = self.client_log(n, r["runId"])
                sc = self.score(n, {"start": r["start"], "new": r["new"]},
                                {"local": f"~/argus-fl/runs/live-{r['runId']}/local-r1.npz",
                                 "base": "~/argus-fl/models/base.npz"})
            m = sc["models"]
            base = m.get("base", m["start"])  # round 1 starts from base
            upd = info.get("updateNorm")
            nodes[n] = {**info, "maxEpochs": MAX_EPOCHS,
                        "updatePct": round(100 * upd / start_norm, 2) if upd is not None else None,
                        "valN": sc["valN"], "valBefore": m["start"]["valLoss"], "valAfter": m["local"]["valLoss"],
                        "valGlobal": m["new"]["valLoss"]}
            for t in TESTS:
                tests.append({"node": n, "test": t, "perClass": sc["tests"][t], "tooFew": m["new"][t]["tooFew"],
                              "base": verdict_inputs(base[t]), "prev": verdict_inputs(m["start"][t]),
                              "next": verdict_inputs(m["new"][t])})
        fw = fedavg_weights({n: v.get("train") for n, v in nodes.items()})
        for n in nodes:
            nodes[n]["fedavgWeight"] = fw[n]
        source = ("saved round 1: weighted FedAvg of the nodes' own-event updates, distill beta 10, seed 0"
                  if rnd == 1 else f"live run {r['runId']}: Flower server on the PC, clients on the nodes")
        if r.get("gate"):
            source += (". COCO gate: " if r.get("accepted", True) else ". NOT KEPT, COCO gate: ") + r["gate"]
        return {"round": rnd, "prevRound": prev_round, "prevName": prev_name, "runId": r["runId"],
                "finished": r["finished"], "minTest": MIN_TEST, "classes": list(CLASSES),
                "startNorm": round(start_norm, 3), "newNorm": round(l2(wn), 3),
                "globalMove": round(dist(wn, ws), 4), "nodes": nodes, "tests": tests,
                "accepted": r.get("accepted", True), "source": source}

    def post(self, rec: dict) -> None:
        token = Path(self.cfg["token_file"]).read_text().strip()
        req = urllib.request.Request(self.url, method="POST", data=json.dumps(rec).encode(),
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"round {rec['round']}: posted, HTTP {resp.status}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    s = Sync(load_config())
    todo = [r for r in s.rounds() if a.round is None or r["round"] == a.round]
    if not todo:
        print(f"no finished round {a.round}", file=sys.stderr)
        return 1
    for r in todo:
        rec = s.record(r)
        print(json.dumps(rec, indent=1)) if a.dry_run else s.post(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
