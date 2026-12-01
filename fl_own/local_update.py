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
from common import CAP_RATIO, FALLBACK_EPOCHS, N_CLASSES, Head, cap_split, train_early_stop  # noqa: E402
from own_data import load_own  # noqa: E402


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
    ap.add_argument("--train-layers", choices=("all", "output"), default="output")
    ap.add_argument("--prox-mu", type=float, default=0.0)
    ap.add_argument("--fallback-epochs", type=int, default=FALLBACK_EPOCHS)
    ap.add_argument("--no-static", action="store_true")
    a = ap.parse_args()
    z, m, data_info = load_own(a.data, use_static=not a.no_static)
    Xt, yt, Xv, yv = z["emb"][m["train"]], z["yolo"][m["train"]], z["emb"][m["val"]], z["yolo"][m["val"]]
    Xt, yt, cap_t = cap_split(Xt, yt, a.cap_ratio)   # train/val only; test untouched
    Xv, yv, cap_v = cap_split(Xv, yv, a.cap_ratio)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    kept, val_loss = {}, {}
    for s in a.seeds:
        start = Head(seed=0).load(a.start)
        h = Head(seed=0).load(a.start)
        before = start.loss(Xv, yv)
        kept[s] = train_early_stop(h, Xt, yt, Xv, yv, a.epochs, seed=1000 * s + 1, teacher=start, beta=a.beta,
                                   fallback_epochs=a.fallback_epochs, train_layers=a.train_layers,
                                   prox_mu=a.prox_mu, anchor=start.get_weights() if a.prox_mu > 0 else None)
        val_loss[s] = [round(before, 4), round(h.loss(Xv, yv), 4)]
        h.save(out / f"local-s{s}.npz")
    info = {"n": int(len(yt)), "per_class": np.bincount(yt, minlength=N_CLASSES).tolist(), "kept_epoch": kept,
            "val_loss_start_end": val_loss, "cap": {"train": cap_t, "val": cap_v}, "data": data_info}
    (out / "counts.json").write_text(json.dumps(info), encoding="utf-8")
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
