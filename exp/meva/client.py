"""Federated round client for the MEVA experiment (runs on a node).

    python exp/meva/client.py <node-X.jsonl> <init .npz> <out dir>
        --address 10.0.0.99:8080 --node-name A [--epochs 4]

Each round: take the global weights, train --epochs on the train split,
send weights + biases back, score the aggregated model on validation and
save it as <out dir>/global.npz. Test is never read here; it is scored
afterwards with eval_head.py. The live model is untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("init")
    ap.add_argument("out")
    ap.add_argument("--address", required=True)
    ap.add_argument("--node-name", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="varies the local shuffling per run")
    a = ap.parse_args()
    import flwr as fl
    from src.federated.head import FederatedHead

    parts = load(Path(a.data))
    Xt, yt = parts["train"]
    Xv, yv = parts["val"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = FederatedHead(seed=0)
    if a.init != "untrained":
        head.load(Path(a.init))

    def log(**kw):
        kw["t"] = time.time()
        with open(out / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    class Client(fl.client.NumPyClient):
        rnd = 0

        def get_parameters(self, config):
            return head.get_weights()

        def fit(self, parameters, config):
            head.set_weights(parameters)
            Client.rnd += 1
            t0 = time.perf_counter()
            m = head.fit(Xt, yt, epochs=a.epochs, seed=1000 * a.seed + Client.rnd)
            loss, acc = head.evaluate(Xv, yv)
            bal = head.balanced_accuracy(Xv, yv)
            log(kind="fit", round=Client.rnd, secs=round(time.perf_counter() - t0, 2),
                val_loss=round(loss, 4), val_bal=round(bal, 4))
            return head.get_weights(), len(Xt), {
                "node_id": a.node_name, "train_loss": float(m["loss"]), "loss": float(loss),
                "accuracy": float(acc), "balanced_accuracy": float(bal)}

        def evaluate(self, parameters, config):
            head.set_weights(parameters)
            loss, acc = head.evaluate(Xv, yv)
            bal = head.balanced_accuracy(Xv, yv)
            head.save(out / "global.npz")
            log(kind="global", round=Client.rnd, val_loss=round(loss, 4), val_bal=round(bal, 4))
            return float(loss), len(Xv), {"node_id": a.node_name, "accuracy": float(acc),
                                          "balanced_accuracy": float(bal)}

    log(kind="ready", node=a.node_name, train=int(len(yt)), val=int(len(yv)))
    fl.client.start_client(server_address=a.address, client=Client().to_client())
    log(kind="done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
