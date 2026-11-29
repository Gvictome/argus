"""Federated server for the MEVA experiment (runs on Gio's PC).

    python exp/meva/server.py --address 0.0.0.0:8080 --clients 3 --rounds 5
        --init <.npz | untrained> --out <dir>

RobustFedAvg (the sims' aggregator) over the three nodes. Waits for all
--clients each round. The starting model is sent to the nodes as round 0.
Each round's aggregation report goes to <out>/server.jsonl and the final
global model to <out>/global-final.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--address", default="0.0.0.0:8080")
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--aggregation", default="robust")
    ap.add_argument("--init", default="untrained")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import flwr as fl
    from flwr.common import ndarrays_to_parameters

    from src.federated.head import FederatedHead
    from src.federated.robust_strategy import RobustFedAvg

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(**kw):
        kw["t"] = time.time()
        with open(out / "server.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, default=str) + "\n")
        print(json.dumps(kw, default=str), flush=True)

    head = FederatedHead(seed=0)
    if a.init != "untrained":
        head.load(Path(a.init))
    strategy = RobustFedAvg(
        aggregation=a.aggregation,
        on_report=lambda rnd, rep: log(kind="aggregation", round=rnd, **rep.as_dict()),
        initial_parameters=ndarrays_to_parameters(head.get_weights()),
        min_fit_clients=a.clients, min_evaluate_clients=a.clients,
        min_available_clients=a.clients,
    )
    # strategy._global is the model SENT at the start of a round, so after the
    # last round it is one round behind. Keep what aggregate_fit returns.
    from flwr.common import parameters_to_ndarrays
    final = {}
    inner = strategy.aggregate_fit

    def aggregate_fit(server_round, results, failures):
        params, metrics = inner(server_round, results, failures)
        if params is not None:
            final["w"] = parameters_to_ndarrays(params)
        return params, metrics

    strategy.aggregate_fit = aggregate_fit
    log(kind="server_start", address=a.address, clients=a.clients, rounds=a.rounds,
        aggregation=a.aggregation, init=a.init)
    fl.server.start_server(server_address=a.address,
                           config=fl.server.ServerConfig(num_rounds=a.rounds),
                           strategy=strategy)
    if "w" in final:
        head.set_weights(final["w"])
        head.save(out / "global-final.npz")
    log(kind="server_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
