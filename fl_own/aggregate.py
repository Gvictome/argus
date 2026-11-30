"""Server-side averaging rules, compared on identical node updates (PC; averaging only).

    python fl_own/aggregate.py <base .npz> <updates dir> <out dir> [--seeds 0 1 2 3 4]

<updates dir>/<node>/local-s<seed>.npz and <node>/counts.json come from
local_update.py on each node. For every seed, three global models:

  robust     the repo's RobustAggregator (screening + trimmed mean; with three
             nodes this is the middle value of each weight): what round 1 used
  fedavg     plain FedAvg: average weighted by each node's number of examples
  classwise  FedAvg for the hidden layer; for the output layer, class c's
             weights are averaged with each node weighted by how many examples
             of class c it trained on (a node with no vehicles does not pull
             the vehicle output toward its own), base weights kept where no
             node had that class
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import N_CLASSES, Head  # noqa: E402
from src.federated.robust import ClientUpdate, RobustAggregator  # noqa: E402

NODES = ("A", "B", "C")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("updates")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    base = Head(seed=0).load(a.base).get_weights()
    counts = {n: json.load(open(Path(a.updates) / n / "counts.json")) for n in NODES}
    report = {"counts": counts, "robust_reports": {}}
    for s in a.seeds:
        local = {n: Head(seed=0).load(Path(a.updates) / n / f"local-s{s}.npz").get_weights() for n in NODES}
        w = np.array([counts[n]["n"] for n in NODES], float)

        new, rep = RobustAggregator().aggregate(
            base, [ClientUpdate(n, local[n], counts[n]["n"]) for n in NODES])
        report["robust_reports"][s] = rep.as_dict()
        rules = {"robust": new}

        rules["fedavg"] = [sum(wi * local[n][k] for wi, n in zip(w, NODES)) / w.sum() for k in range(4)]

        cw = np.array([[counts[n]["per_class"][c] for c in range(N_CLASSES)] for n in NODES], float)
        W1 = np.array(base[2], np.float64).copy(); b1 = np.array(base[3], np.float64).copy()
        for c in range(N_CLASSES):
            if cw[:, c].sum() > 0:
                W1[:, c] = sum(cw[i, c] * local[n][2][:, c] for i, n in enumerate(NODES)) / cw[:, c].sum()
                b1[c] = sum(cw[i, c] * local[n][3][c] for i, n in enumerate(NODES)) / cw[:, c].sum()
        rules["classwise"] = [rules["fedavg"][0], rules["fedavg"][1], W1, b1]

        for name, ws in rules.items():
            h = Head(seed=0); h.set_weights(ws); h.save(out / f"global-{name}-s{s}.npz")
    (out / "aggregate.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print("wrote", len(a.seeds) * 3, "global models to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
