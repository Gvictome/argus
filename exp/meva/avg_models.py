"""Weighted average of head files (runs on the PC): the start of a federated step.

    python exp/meva/avg_models.py <out.npz> <model.npz>:<weight> ...

Plain FedAvg of the nodes' locally fine-tuned models, weighted by train size,
so each federated step starts from what every node just learned.
"""
import sys

import numpy as np


def main() -> int:
    out, specs = sys.argv[1], sys.argv[2:]
    files = [(s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in specs]
    total = sum(w for _, w in files)
    loaded = [(np.load(p), w) for p, w in files]
    keys = loaded[0][0].files
    avg = {k: sum(z[k].astype(np.float64) * w for z, w in loaded) / total for k in keys}
    np.savez(out, **{k: v.astype(loaded[0][0][k].dtype) for k, v in avg.items()})
    print(f"averaged {len(files)} models -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
