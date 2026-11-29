"""Federated server on Gio's PC: averaging only, no training.

    python fl_own/server.py --out <dir> [--init untrained|<.npz>] [--rounds N]
        [--address 0.0.0.0:8080] [--clients 3]

RobustFedAvg (screens each node's update against the global model, then averages,
weighted by examples). Saves global-r<N>.npz after every round, from what
aggregate_fit returned, and a report per round in server.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="untrained")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--address", default="0.0.0.0:8080")
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--aggregation", default="robust")
    a = ap.parse_args()
    import flwr as fl
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

    from common import Head
    from src.federated.robust_strategy import RobustFedAvg

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def log(**kw):
        kw["t"] = time.time()
        with open(out / "server.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, default=str) + "\n")
        print(json.dumps(kw, default=str), flush=True)

    head = Head(seed=0)
    if a.init != "untrained":
        head.load(a.init)
    strategy = RobustFedAvg(
        aggregation=a.aggregation,
        on_report=lambda rnd, rep: log(kind="aggregation", round=rnd, **rep.as_dict()),
        initial_parameters=ndarrays_to_parameters(head.get_weights()),
        min_fit_clients=a.clients, min_evaluate_clients=a.clients, min_available_clients=a.clients,
    )
    inner = strategy.aggregate_fit

    def aggregate_fit(server_round, results, failures):
        params, metrics = inner(server_round, results, failures)
        if params is not None:
            g = Head(seed=0); g.set_weights(parameters_to_ndarrays(params))
            g.save(out / f"global-r{server_round}.npz")
            g.save(out / "global-final.npz")
        return params, metrics

    strategy.aggregate_fit = aggregate_fit
    log(kind="server_start", address=a.address, clients=a.clients, rounds=a.rounds, init=a.init)
    fl.server.start_server(server_address=a.address, config=fl.server.ServerConfig(num_rounds=a.rounds),
                           strategy=strategy)
    log(kind="server_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
