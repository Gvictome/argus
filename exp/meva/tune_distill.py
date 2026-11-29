"""Pick the distillation settings on VALIDATION ONLY (runs on the PC, one node per call).

    python exp/meva/tune_distill.py <node> <meva node-X.jsonl> <coco node-X.jsonl> <teacher .npz> <out.json>

For every setting in the grid (plus plain fine-tuning), fine-tune from the
federated model exactly as local_train.py does (<=10 epochs, early stopping
on MEVA validation loss) and score on the node's MEVA validation split and its
COCO validation split. COCO validation is the only validation data with
vehicles for Node A, so it is what can see A forgetting them. Test is never read.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, metrics  # noqa: E402
from distill import fit_distill  # noqa: E402

GRID = [("none", 0.0, 1.0, 0.0)] + [
    (m, b, t, mu) for m, b, t, mu in itertools.product(("ntd", "kd"), (1.0, 3.0, 10.0), (1.0, 3.0), (0.0, 0.01))
]


def main() -> int:
    node, meva, coco, teacher_path, out = sys.argv[1:6]
    from src.federated.head import FederatedHead

    mp, cp = load(Path(meva)), load(Path(coco))
    Xt, yt = mp["train"]
    Xv, yv = mp["val"]
    Xcv, ycv = cp["val"]
    teacher = FederatedHead(seed=0)
    teacher.load(Path(teacher_path))
    rows = []
    for mode, beta, temp, mu in GRID:
        h = FederatedHead(seed=0)
        h.set_weights([w.copy() for w in teacher.get_weights()])
        best = (h.evaluate(Xv, yv)[0], [w.copy() for w in h.get_weights()])
        for e in range(1, 11):
            if mode == "none" and mu == 0:
                h.fit(Xt, yt, epochs=1, seed=e)
            else:
                fit_distill(h, teacher, Xt, yt, epochs=1, seed=e, mode=mode, beta=beta, temp=temp, mu=mu)
            loss = h.evaluate(Xv, yv)[0]
            if loss < best[0] - 1e-6:
                best = (loss, [w.copy() for w in h.get_weights()])
        h.set_weights(best[1])
        mv = metrics(yv, h.predict(Xv))
        cv = metrics(ycv, h.predict(Xcv))
        rows.append({"mode": mode, "beta": beta, "temp": temp, "mu": mu,
                     "meva_val_bal": mv["balanced_accuracy"], "meva_val_recall": mv["recall"],
                     "coco_val_bal": cv["balanced_accuracy"], "coco_val_recall": cv["recall"]})
        print(json.dumps(rows[-1]), flush=True)
    Path(out).write_text(json.dumps({"node": node, "rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
