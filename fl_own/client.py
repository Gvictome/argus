"""Flower client: local training ON THE NODE, weights + example count to the server.

    python fl_own/client.py <base|own> <node> <data dir> <out dir> --address 10.0.0.99:8080
        [--epochs N] [--seed S]

base: train on this node's COCO share (the base model is learned by the nodes
      together; the server only averages).
own:  the real local update. Start from the global model the server sends, train
      on this node's OWN events (labels = YOLO's class where confidence >= 0.6),
      early stopping on its own validation blocks, distillation toward the global
      model so classes this node never sees are not forgotten. The local model is
      saved (local-r<round>.npz) before it is sent.
Every round the aggregated global model comes back and is saved as global.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAP_RATIO, FALLBACK_EPOCHS, Head, cap_split, train_early_stop  # noqa: E402
from own_data import load_own  # noqa: E402

REPLAY_PER_CLASS = 100   # rehearsal pool: this many of the node's COCO train crops per class


def load_data(mode, data, use_static=True):
    """(Xt, yt, Xv, yv, info). own: YOLO-confident rows, fixed objects (posters) dropped."""
    if mode == "base":
        z = np.load(Path(data) / "coco.npz")
        tr, va = z["split"] == "train", z["split"] == "val"
        return z["emb"][tr], z["y"][tr], z["emb"][va], z["y"][va], {}
    z, m, info = load_own(data, use_static=use_static)
    return z["emb"][m["train"]], z["yolo"][m["train"]], z["emb"][m["val"]], z["yolo"][m["val"]], info


def replay_pool(data, per_class=REPLAY_PER_CLASS, seed=0):
    """Class-balanced sample of this node's own COCO TRAIN shard (public, human-boxed
    labels; never the COCO test crops the gate scores)."""
    z = np.load(Path(data) / "coco.npz")
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero((z["split"] == "train") & (z["y"] == c)))[:per_class]
                          for c in range(4)])
    return z["emb"][idx], z["y"][idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("base", "own"))
    ap.add_argument("node")
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--address", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=1.0, help="distillation weight (own mode)")
    ap.add_argument("--cap-ratio", type=float, default=CAP_RATIO,
                    help="own mode: cap each class at this x the 2nd most common class (floor 50); 0 = off")
    ap.add_argument("--train-layers", choices=("all", "output"), default="output",
                    help="own mode: 'output' trains only the 64->4 layer (hidden layer frozen)")
    ap.add_argument("--prox-mu", type=float, default=0.0, help="own mode: FedProx mu toward the global")
    ap.add_argument("--replay", type=float, default=0.0,
                    help="own mode: weight of COCO-shard rehearsal CE (0 = off; Gio's decision)")
    ap.add_argument("--fallback-epochs", type=int, default=FALLBACK_EPOCHS,
                    help="own mode: epochs when validation has < 2 classes")
    ap.add_argument("--no-static", action="store_true", help="own mode: keep fixed-object rows")
    a = ap.parse_args()
    import flwr as fl

    Xt, yt, Xv, yv, data_info = load_data(a.mode, a.data, use_static=not a.no_static)
    aux = (*replay_pool(a.data), a.replay) if (a.mode == "own" and a.replay > 0) else None
    cap = {"train": None, "val": None}
    if a.mode == "own":  # class-proportional caps on train/val only; the test split is never touched
        Xt, yt, cap["train"] = cap_split(Xt, yt, a.cap_ratio)
        Xv, yv, cap["val"] = cap_split(Xv, yv, a.cap_ratio)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    head = Head(seed=0)

    def log(**kw):
        kw["t"] = time.time()
        with open(out / "client.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    class Client(fl.client.NumPyClient):
        rnd = 0

        def get_parameters(self, config):
            return head.get_weights()

        def fit(self, parameters, config):
            Client.rnd += 1
            head.set_weights(parameters)
            t0 = time.perf_counter()
            if a.mode == "base":
                head.fit(Xt, yt, epochs=a.epochs, seed=1000 * a.seed + Client.rnd)
                kept = a.epochs
            else:
                teacher = Head(seed=0); teacher.set_weights(parameters)
                kept = train_early_stop(head, Xt, yt, Xv, yv, a.epochs, seed=1000 * a.seed + Client.rnd,
                                        teacher=teacher, beta=a.beta, fallback_epochs=a.fallback_epochs,
                                        train_layers=a.train_layers, prox_mu=a.prox_mu,
                                        anchor=teacher.get_weights() if a.prox_mu > 0 else None, aux=aux)
                head.save(out / f"local-r{Client.rnd}.npz")
            delta = float(np.sqrt(sum(((w - p) ** 2).sum() for w, p in zip(head.get_weights(), parameters))))
            val = head.loss(Xv, yv)
            log(kind="fit", mode=a.mode, round=Client.rnd, train=int(len(yt)), val=int(len(yv)),
                kept_epoch=kept, val_loss=round(val, 4), update_norm=round(delta, 4),
                secs=round(time.perf_counter() - t0, 2), cap=cap, data=data_info,
                train_layers=a.train_layers, prox_mu=a.prox_mu, replay=a.replay)
            # FedAvg weight = the capped training count (what this update was trained on)
            return head.get_weights(), int(len(yt)), {"node_id": a.node, "loss": float(val),
                                                      "update_norm": delta, "kept_epoch": int(kept),
                                                      "cap_ratio": float(a.cap_ratio), "cap": json.dumps(cap)}

        def evaluate(self, parameters, config):
            head.set_weights(parameters)
            head.save(out / "global.npz")
            val = head.loss(Xv, yv)
            acc = float((head.predict(Xv) == yv).mean()) if len(yv) else 0.0
            log(kind="global", round=Client.rnd, val_loss=round(val, 4), val_acc=round(acc, 4))
            return float(val), int(max(1, len(yv))), {"node_id": a.node, "accuracy": acc}

    log(kind="ready", node=a.node, mode=a.mode, train=int(len(yt)), val=int(len(yv)),
        train_per_class=np.bincount(yt, minlength=4).tolist(), cap=cap, data=data_info,
        train_layers=a.train_layers, prox_mu=a.prox_mu, replay=a.replay)
    fl.client.start_client(server_address=a.address, client=Client().to_client())
    log(kind="done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
