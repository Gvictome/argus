"""Score models on a node's fixed test sets. Runs ON THE NODE.

    python fl_own/evaluate.py <data dir> <out.json> NAME=PATH [NAME=PATH ...] [--shuffled-from PATH]

Test sets (never trained on):
  coco   COCO crops with human boxes: TRUTH (groups = photo for the interval)
  human  Node C only: crops a person labelled: TRUTH
  own    this node's own test blocks, labelled by YOLO: AGREEMENT WITH YOLO, not truth
Baselines: majority class (of the node's own confident training labels); with
--shuffled-from, a model trained from PATH on shuffled own labels (chance floor).
Also a leakage check: track ids shared between own train and own test, and own
test crops whose nearest own-train crop is a near copy (cosine > 0.98).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONF_MIN, Head, metrics, train_early_stop  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--shuffled-from")
    ap.add_argument("--on", choices=("test", "val"), default="test",
                    help="val: score on the validation splits instead (for choosing settings; never test)")
    a = ap.parse_args()
    d = Path(a.data)
    own = np.load(d / "own.npz")
    coco = np.load(d / "coco.npz")
    human = np.load(d / "human.npz") if (d / "human.npz").exists() else None

    cte = coco["split"] == a.on
    ote = own["split"] == a.on
    if a.on == "val":
        ote = ote & (own["conf"] >= CONF_MIN)
    tests = {"coco": (coco["emb"][cte], coco["y"][cte], coco["group"][cte]),
             "own": (own["emb"][ote], own["yolo"][ote], own["block"][ote])}
    if human is not None and a.on == "test":
        tests["human"] = (human["emb"], human["y"], human["block"])
    ok = own["conf"] >= CONF_MIN
    tr = (own["split"] == "train") & ok
    va = (own["split"] == "val") & ok
    majority = int(np.bincount(own["yolo"][tr], minlength=4).argmax()) if tr.any() else 0

    heads = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        heads[name] = Head(seed=0).load(path)
    if a.shuffled_from:
        h = Head(seed=0).load(a.shuffled_from)
        ys = np.random.default_rng(7).permutation(own["yolo"][tr])
        train_early_stop(h, own["emb"][tr], ys, own["emb"][va], own["yolo"][va], 20, seed=7)
        heads["shuffled_labels"] = h

    res = {"tests": {k: {"n": int(len(v[1])), "per_class": np.bincount(v[1], minlength=4).tolist(),
                         "kind": "agreement with YOLO" if k == "own" else "truth"} for k, v in tests.items()},
           "majority_class": majority, "results": {}}
    for name, h in list(heads.items()) + [("majority", None)]:
        res["results"][name] = {}
        for k, (X, y, g) in tests.items():
            pred = np.full(len(y), majority) if h is None else h.predict(X)
            res["results"][name][k] = metrics(y, pred, groups=g)

    tr_all, te_all = own["split"] == "train", own["split"] == "test"
    # Track ids restart with the service, so only the same id within 60 s counts.
    tr_t = {}
    for tid, t in zip(own["track"][tr_all], own["t"][tr_all]):
        tr_t.setdefault(tid, []).append(t)
    shared_tracks = sum(1 for tid, t in zip(own["track"][te_all], own["t"][te_all])
                        if tid != "None" and any(abs(t - s) < 60 for s in tr_t.get(tid, [])))
    near = 0
    if tr_all.any() and te_all.any():
        A = own["emb"][tr_all]; B = own["emb"][te_all]
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
        near = int(((B @ A.T).max(1) > 0.98).sum())
    res["leakage"] = {"track_ids_in_train_and_test": shared_tracks,
                      "test_crops_with_near_copy_in_train": near, "own_test_crops": int(te_all.sum())}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: {t: v[t]["balanced_accuracy"] for t in v} for k, v in res["results"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
