"""Honest evaluation of a node's head on its own fixed test split.

    python scripts/eval_node.py <copy of node DATA_DIR> [--seeds 5]
        [--routine-only] [--human-only] [--json out.json]

Uses the node's id-fixed split (store.split_of): train 64% / validation 16%
/ test 20%. Training and early stopping see train and validation only; every
number printed is on the test rows. Rows reported:

  majority      always the most common train class
  detector      the detector's class one-hot (x[0:4]) read back as the label:
                if this scores ~100%, the label is a copy of an input
  before        the node's live head (fl_head.npz), as it is
  after         live head fine-tuned (early stopping on validation), N seeds
  scratch       fresh head trained from random init, N seeds
  no-detector   fresh head with x[0:4] zeroed in train and test, N seeds:
                what the head can learn without the detector's answer
  shuffled      fresh head on randomly permuted train labels, N seeds:
                the chance floor

Interval: single models get a 95% bootstrap interval over test rows
(1000 resamples); seeded rows give mean and 95% t-interval over seeds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--routine-only", action="store_true")
    ap.add_argument("--human-only", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--head", help="score this .npz as 'before' instead of fl_head.npz")
    ap.add_argument("--no-train", action="store_true",
                    help="only the baselines and 'before'; no seeded training")
    a = ap.parse_args()
    os.environ["FL_ROUTINE_ONLY"] = "true" if a.routine_only else "false"

    from src.config import settings
    settings.FL_ROUTINE_ONLY = a.routine_only
    from src.api.trial_routes import fit_with_early_stopping
    from src.federated.features import LABEL_NAMES, N_CLASSES
    from src.federated.head import FederatedHead
    from src.federated.store import SampleStore, is_reviewed

    d = Path(a.data_dir)
    store = SampleStore(d / "training" / "samples.jsonl")
    sp = store.labelled_split(human_only=a.human_only)
    Xt, yt, Xv, yv, Xs, ys = sp["Xt"], sp["yt"], sp["Xv"], sp["yv"], sp["Xtest"], sp["ytest"]
    if len(ys) == 0 or len(yt) == 0:
        print(json.dumps({"error": "empty split", "train": len(yt), "test": len(ys)}))
        return 1
    classes = [c for c in range(N_CLASSES) if (ys == c).any() or (yt == c).any()]

    def metrics(pred) -> dict:
        cm = np.zeros((N_CLASSES, N_CLASSES), int)
        for t, p in zip(ys, pred):
            cm[t, p] += 1
        present = [c for c in range(N_CLASSES) if (ys == c).any()]
        rec = {LABEL_NAMES[c]: round(cm[c, c] / cm[c].sum(), 4) for c in present}
        prec = {LABEL_NAMES[c]: (round(cm[c, c] / cm[:, c].sum(), 4) if cm[:, c].sum() else None)
                for c in present}
        return {"accuracy": float((pred == ys).mean()),
                "balanced_accuracy": float(np.mean([cm[c, c] / cm[c].sum() for c in present])),
                "recall": rec, "precision": prec,
                "confusion": {LABEL_NAMES[c]: {LABEL_NAMES[k]: int(cm[c, k]) for k in classes}
                              for c in present}}

    def boot(pred) -> list:
        rng = np.random.default_rng(0)
        vals = []
        for _ in range(1000):
            i = rng.integers(0, len(ys), len(ys))
            t, p = ys[i], pred[i]
            pres = [c for c in range(N_CLASSES) if (t == c).any()]
            vals.append(np.mean([(p[t == c] == c).mean() for c in pres]))
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    def single(pred) -> dict:
        m = metrics(pred)
        m["bal_acc_95"] = boot(pred)
        return m

    def seeded(make) -> dict:
        runs = [metrics(make(s)) for s in range(a.seeds)]
        out = {}
        for k in ("accuracy", "balanced_accuracy"):
            v = np.array([r[k] for r in runs])
            half = T95.get(len(v), 1.96) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            out[k] = round(float(v.mean()), 4)
            out[k + "_pm95"] = round(float(half), 4)
        out["recall_mean"] = {n: round(float(np.mean([r["recall"][n] for r in runs])), 4)
                              for n in runs[0]["recall"]}
        out["precision_mean"] = {n: (None if any(r["precision"][n] is None for r in runs)
                                     else round(float(np.mean([r["precision"][n] for r in runs])), 4))
                                 for n in runs[0]["precision"]}
        out["confusion_seed0"] = runs[0]["confusion"]
        return out

    live = FederatedHead(seed=0)
    if a.head != "untrained":
        live.load(Path(a.head) if a.head else d / "fl_head.npz")
    counts = lambda y: {LABEL_NAMES[c]: int((y == c).sum()) for c in classes}
    majority = int(np.bincount(yt, minlength=N_CLASSES).argmax())

    def det_pred(X):
        p = X[:, :4].argmax(1)
        return np.where(X[:, :4].any(1), p, majority)

    def train(seed, X1, y1, Xv1, start=None):
        h = FederatedHead(seed=seed)
        if start is not None:
            h.set_weights([w.copy() for w in start.get_weights()])
        fit_with_early_stopping(h, X1, y1, Xv1, yv, a.epochs)
        return h

    def no_det(X):
        Z = X.copy()
        Z[:, :4] = 0.0
        return Z

    rows_all = store._labelled_rows(a.human_only)
    lab = np.array([r["y"] for r in rows_all])
    det = np.array([int(np.argmax(r["x"][:4])) if any(r["x"][:4]) else -1 for r in rows_all])
    routine = lab < 4
    report = {
        "node_dir": str(d),
        "mode": {"routine_only": a.routine_only, "human_only": a.human_only, "seeds": a.seeds},
        "sizes": {"train": counts(yt), "validation": counts(yv), "test": counts(ys)},
        "human_rows": {"test": int(sp["test_reviewed"].sum()), "all": int(sum(is_reviewed(r) for r in rows_all))},
        "label_equals_detector_class": round(float((lab[routine] == det[routine]).mean()), 4) if routine.any() else None,
        "results": {
            "majority": single(np.full(len(ys), majority)),
            "detector": single(det_pred(Xs)),
            "before": single(live.predict(Xs)),
        },
    }
    if not a.no_train:
        report["results"].update({
            "after": seeded(lambda s: train(s, Xt, yt, Xv, start=live).predict(Xs)),
            "scratch": seeded(lambda s: train(s, Xt, yt, Xv).predict(Xs)),
            "no-detector": seeded(lambda s: train(s, no_det(Xt), yt, no_det(Xv)).predict(no_det(Xs))),
            "shuffled": seeded(lambda s: train(s, Xt, np.random.default_rng(100 + s).permutation(yt), Xv).predict(Xs)),
        })
    text = json.dumps(report, indent=1)
    if a.json:
        Path(a.json).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
