"""Score heads on a node's fixed MEVA test split (runs on a node or the PC).

    python exp/meva/eval_head.py <node-X.jsonl> NAME=PATH [NAME=PATH ...]
        [--untrained-seeds 5] [--json out.json]

PATH is a .npz head. "untrained" is scored over --untrained-seeds random
initialisations (mean +/- 95% t-interval). Every model also gets a 95%
bootstrap interval over the test events. The majority-class baseline (most
common class in the node's train split) is always included. Only the test
split is read for scoring; train is read only to find the majority class.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import bootstrap_bal_acc, counts, load, metrics  # noqa: E402

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("heads", nargs="*")
    ap.add_argument("--untrained-seeds", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    from src.federated.head import FederatedHead

    parts = load(Path(a.data))
    Xs, ys = parts["test"]
    _, yt = parts["train"]
    # A test-only file (the node's own camera events) has no train split:
    # its majority baseline then comes from the test labels themselves.
    majority = int(np.bincount(yt if len(yt) else ys).argmax())
    out = {"data": a.data, "test_per_class": counts(ys), "results": {}}

    def scored(pred):
        m = metrics(ys, pred)
        m["bal_acc_95"] = bootstrap_bal_acc(ys, pred)
        return m

    out["results"]["majority"] = scored(np.full(len(ys), majority))
    for spec in a.heads:
        name, path = spec.split("=", 1)
        if path == "untrained":
            runs = []
            for s in range(a.untrained_seeds):
                runs.append(metrics(ys, FederatedHead(seed=s).predict(Xs)))
            v = np.array([r["balanced_accuracy"] for r in runs])
            half = T95.get(len(v), 1.96) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            res = dict(runs[0])
            res["balanced_accuracy_mean"] = round(float(v.mean()), 4)
            res["balanced_accuracy_pm95"] = round(float(half), 4)
            res["accuracy_mean"] = round(float(np.mean([r["accuracy"] for r in runs])), 4)
            out["results"][name] = res
        else:
            h = FederatedHead(seed=0)
            h.load(Path(path))
            out["results"][name] = scored(h.predict(Xs))
    text = json.dumps(out, indent=1)
    if a.json:
        Path(a.json).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
