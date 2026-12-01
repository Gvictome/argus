"""One node's local update on its OWN events, for several seeds. Runs ON THE NODE.

    python fl_own/local_update.py <data dir> <start .npz> <out dir> [--seeds 0 1 2 3 4] [--epochs 30]

Exactly the training client.py does in a round (YOLO-confident labels, early
stopping on own validation blocks, distillation toward the starting model), but
without the network: each seed's updated weights are saved as local-s<seed>.npz
together with counts.json (training examples per class), so the server-side
averaging rules can be compared on identical updates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAP_RATIO, CONF_MIN, N_CLASSES, Head, cap_split, train_early_stop  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("start")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--cap-ratio", type=float, default=CAP_RATIO,
                    help="cap each class at this x the 2nd most common class (floor 50); 0 = off")
    a = ap.parse_args()
    z = np.load(Path(a.data) / "own.npz")
    ok = z["conf"] >= CONF_MIN
    tr, va = (z["split"] == "train") & ok, (z["split"] == "val") & ok
    Xt, yt, Xv, yv = z["emb"][tr], z["yolo"][tr], z["emb"][va], z["yolo"][va]
    Xt, yt, cap_t = cap_split(Xt, yt, a.cap_ratio)   # train/val only; test untouched
    Xv, yv, cap_v = cap_split(Xv, yv, a.cap_ratio)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    kept, val_loss = {}, {}
    for s in a.seeds:
        start = Head(seed=0).load(a.start)
        h = Head(seed=0).load(a.start)
        before = start.loss(Xv, yv)
        kept[s] = train_early_stop(h, Xt, yt, Xv, yv, a.epochs, seed=1000 * s + 1, teacher=start, beta=a.beta)
        val_loss[s] = [round(before, 4), round(h.loss(Xv, yv), 4)]
        h.save(out / f"local-s{s}.npz")
    info = {"n": int(len(yt)), "per_class": np.bincount(yt, minlength=N_CLASSES).tolist(), "kept_epoch": kept,
            "val_loss_start_end": val_loss, "cap": {"train": cap_t, "val": cap_v}}
    (out / "counts.json").write_text(json.dumps(info), encoding="utf-8")
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
