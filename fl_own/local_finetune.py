"""Local fine-tuning between hourly V2 chain rounds (Sunday 12-06). Never touches a global model.

    python local_finetune.py --start <V2 chain head .npz> --chunk <chunk or own.npz> --out <new local .npz>
        [--epochs 30] [--beta 1] [--train-layers all] [--cap-ratio 3] [--seed 0]

Same training step as a V2 round on a node (client.py own mode: cap_split, train_early_stop with distillation toward the
start model, keep the epoch with the lowest class-balanced validation loss), but run on its own, with no server and no
aggregation. Trains on the chunk's TRAIN split, validates on its VAL split; its TEST split is never used.
Accepts a slice/chunk file (emb, y, split) or a node own.npz (emb, yolo, split; truth labels in the yolo field).
Safety: refuses to write over an existing file, over the start model, or to any name containing "global" or "current".
Writes <out> and <out>.json (start sha, chunk sha, counts, kept epoch).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from common import Head, cap_split, train_early_stop

PROTECTED_WORDS = ("global", "current")


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_chunk(path: Path) -> tuple:
    z = np.load(path)
    y = z["y"] if "y" in z.files else z["yolo"]
    split = z["split"].astype(str)
    tr, va = split == "train", split == "val"
    return z["emb"][tr], y[tr].astype(np.int64), z["emb"][va], y[va].astype(np.int64)


def check_out(out: Path, start: Path) -> None:
    if out.exists():
        raise SystemExit(f"refusing: {out} already exists (pick a new name)")
    if out.resolve() == start.resolve():
        raise SystemExit("refusing: --out is the start model")
    if any(w in out.name.lower() for w in PROTECTED_WORDS):
        raise SystemExit(f"refusing: output name {out.name!r} looks like a global model")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, type=Path, help="current V2 chain head (read only)")
    ap.add_argument("--chunk", required=True, type=Path, help="this hour's chunk (or its own.npz)")
    ap.add_argument("--out", required=True, type=Path, help="new local model file, e.g. local-ft-r2-A.npz")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--train-layers", choices=("all", "output"), default="all")
    ap.add_argument("--cap-ratio", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    check_out(a.out, a.start)
    Xt, yt, Xv, yv = load_chunk(a.chunk)
    Xt, yt, _ = cap_split(Xt, yt, a.cap_ratio)
    Xv, yv, _ = cap_split(Xv, yv, a.cap_ratio)
    head, teacher = Head(seed=0).load(a.start), Head(seed=0).load(a.start)
    kept = train_early_stop(head, Xt, yt, Xv, yv, a.epochs, seed=a.seed, teacher=teacher, beta=a.beta,
                            train_layers=a.train_layers, prox_mu=0.0, anchor=None, aux=None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    head.save(a.out)
    info = {"start": str(a.start), "start_sha12": sha12(a.start), "chunk": str(a.chunk), "chunk_sha12": sha12(a.chunk),
            "out_sha12": sha12(a.out), "recipe": {"epochs": a.epochs, "beta": a.beta, "train_layers": a.train_layers,
            "cap_ratio": a.cap_ratio, "seed": a.seed}, "train_per_class": np.bincount(yt, minlength=4).tolist(),
            "val_per_class": np.bincount(yv, minlength=4).tolist(), "kept_epoch": int(kept)}
    Path(str(a.out) + ".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("out_sha12", "train_per_class", "kept_epoch")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
