"""Local training on a node's MEVA train split (step 3; not run before Gio's OK).

    python exp/meva/local_train.py <node-X.jsonl> <init .npz | untrained> <out .npz>
        [--epochs 30] [--seed 0] [--shuffle-labels]

Up to --epochs, keeping the epoch with the lowest validation loss. Reads
train and validation only, never test. --shuffle-labels permutes the train
labels: the chance baseline. Writes only <out>; the live model is untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("init")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--kd-mode", choices=("none", "ntd", "kd"), default="none",
                    help="distil toward the starting (federated) model; see distill.py")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx proximal weight")
    a = ap.parse_args()
    from src.federated.head import FederatedHead

    parts = load(Path(a.data))
    Xt, yt = parts["train"]
    Xv, yv = parts["val"]
    if a.shuffle_labels:
        yt = np.random.default_rng(100 + a.seed).permutation(yt)
    h = FederatedHead(seed=a.seed)
    if a.init != "untrained":
        h.load(Path(a.init))
    teacher = None
    if a.kd_mode != "none" or a.mu > 0:
        from distill import fit_distill
        teacher = FederatedHead(seed=a.seed)
        teacher.set_weights([w.copy() for w in h.get_weights()])
    t0 = time.perf_counter()
    best = (h.evaluate(Xv, yv)[0], [w.copy() for w in h.get_weights()], 0)
    for e in range(1, a.epochs + 1):
        if teacher is None:
            h.fit(Xt, yt, epochs=1, seed=1000 * a.seed + e)
        else:
            fit_distill(h, teacher, Xt, yt, epochs=1, seed=1000 * a.seed + e,
                        mode=a.kd_mode if a.kd_mode != "none" else "kd",
                        beta=a.beta if a.kd_mode != "none" else 0.0, temp=a.temp, mu=a.mu)
        loss = h.evaluate(Xv, yv)[0]
        if loss < best[0] - 1e-6:
            best = (loss, [w.copy() for w in h.get_weights()], e)
    h.set_weights(best[1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    h.save(Path(a.out))
    print(json.dumps({"out": a.out, "kept_epoch": best[2], "val_loss": round(float(best[0]), 4),
                      "train": int(len(yt)), "val": int(len(yv)),
                      "seconds": round(time.perf_counter() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
