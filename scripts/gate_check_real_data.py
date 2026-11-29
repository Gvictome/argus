"""Prove the fine-tune gate on a copy of a node's real data.

    python scripts/gate_check_real_data.py <node data dir> [epochs]

<node data dir> is a copy of a node's DATA_DIR (training/samples.jsonl,
fl_head.npz, fl_model_state.json). It is copied again to a temp dir, so the
copy given is never modified. Three candidates go through the real
accept_candidate gate against the node's live head:

  good      live weights fine-tuned on the train split (what /head/train does)
  shuffled  same rows, labels randomly permuted: a model that learned noise
  flipped   same rows, every label moved to another class: a model that
            learned the wrong answer

Expected: good accepted, shuffled and flipped rejected. Exit 1 otherwise.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def main() -> int:
    src = Path(sys.argv[1]).resolve()
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    work = Path(tempfile.mkdtemp(prefix="gatecheck-"))
    shutil.copytree(src, work, dirs_exist_ok=True)
    os.environ["DATA_DIR"] = str(work)
    os.environ.setdefault("FL_ANOMALY_HUMAN_ONLY", "true")

    import numpy as np
    from types import SimpleNamespace

    from src.config import settings
    settings.DATA_DIR = str(work)
    from src.federated import model_state
    from src.federated.features import N_CLASSES
    from src.federated.head import FederatedHead
    from src.federated.store import SampleStore

    store = SampleStore(work / "training" / "samples.jsonl")
    live = FederatedHead(seed=0)
    live.load(work / "fl_head.npz")
    split = store.labelled_split()
    Xt, yt = split["Xt"], split["yt"]
    rng = np.random.default_rng(1)

    def make(name: str, labels) -> Path:
        h = FederatedHead(seed=0)
        h.set_weights(live.get_weights())
        h.fit(Xt, labels, epochs=epochs)
        p = work / f"cand-{name}.npz"
        h.save(p)
        return p

    shuffled = rng.permutation(yt)
    present = np.flatnonzero(np.bincount(yt, minlength=N_CLASSES))
    # Move each label to the next class that occurs on this node.
    nxt = {int(c): int(present[(i + 1) % len(present)]) for i, c in enumerate(present)}
    flipped = np.array([nxt[int(c)] for c in yt], dtype=yt.dtype)
    cands = {"good": make("good", yt), "shuffled": make("shuffled", shuffled),
             "flipped": make("flipped", flipped)}

    out = {"node_dir": str(src), "train": int(len(yt)),
           "train_per_class": np.bincount(yt, minlength=N_CLASSES).tolist(),
           "results": {}}
    ok = True
    for name, path in cands.items():
        # Restore the live head and state before each candidate so each one
        # is judged against the same live model.
        app = SimpleNamespace(state=SimpleNamespace(
            fl_store=store, fl_head=FederatedHead(seed=0), fl_model_state=None))
        app.state.fl_head.load(src / "fl_head.npz")
        shutil.copy(src / "fl_head.npz", work / "fl_head.npz")
        shutil.copy(src / "fl_model_state.json", work / "fl_model_state.json")
        d = model_state.accept_candidate(app, path, "local-train")
        out["results"][name] = {
            k: d.get(k) for k in ("accepted", "reason", "gate_set", "val_samples",
                                  "val_human", "val_per_class", "loss_margin",
                                  "current", "candidate")}
        if bool(d["accepted"]) != (name == "good"):
            ok = False
    print(json.dumps(out, indent=1))
    shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
