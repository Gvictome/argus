"""Flag fixed objects (wall posters) in a node's own.npz. Runs ON THE NODE, read-only
on the event store; writes one sidecar next to own.npz. Seconds on a Pi, no training.

    python fl_own/mark_static.py ~/argus-fl/data [--samples ~/argus/data/training/samples.jsonl]

own.npz files embedded before 2026-12-01 carry no boxes, so this reads each event's box
from samples.jsonl (meta.box, normalised x1,y1,x2,y2) and writes own_static.npz:
  id      the own.npz event id
  box     float32 [N, 4] (NaN when the row had no box: never flagged)
  static  bool: same box + same look in >= STATIC_MIN_BLOCKS other 10-minute blocks
client.py, local_update.py and evaluate.py pick the sidecar up automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES  # noqa: E402
from own_data import SIDECAR, static_mask  # noqa: E402

DEFAULT_SAMPLES = os.path.expanduser("~/argus/data/training/samples.jsonl")


def boxes_for(ids, samples_path) -> np.ndarray:
    want = set(ids)
    found = {}
    with open(samples_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            box = (r.get("meta") or {}).get("box")
            if r.get("id") in want and isinstance(box, list) and len(box) == 4:
                found[r["id"]] = box
    return np.array([found.get(i, [np.nan] * 4) for i in ids], np.float32)


def mark(data_dir, samples_path) -> dict:
    own = np.load(Path(data_dir) / "own.npz")
    ids = own["id"].tolist()
    box = boxes_for(ids, samples_path)
    have = ~np.isnan(box).any(1)
    static = np.zeros(len(ids), bool)
    if have.any():
        static[have] = static_mask(box[have], own["emb"][have], own["block"][have])
    np.savez(Path(data_dir) / SIDECAR, id=own["id"], box=box, static=static)
    y = own["yolo"]
    return {"events": len(ids), "with_box": int(have.sum()), "static": int(static.sum()),
            "static_by_class": {CLASSES[c]: int((static & (y == c)).sum()) for c in range(4)},
            "static_by_split": {s: int((static & (own["split"] == s)).sum()) for s in ("train", "val", "test")}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    a = ap.parse_args()
    print(json.dumps(mark(a.data, a.samples)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
