"""A node's own events: which rows train, validate and test (class-drift fix, 2026-12-01).

Two automatic cleaning rules, applied the same way to train, val AND test:

1. Confidence: YOLO's class is used as a label only at conf >= CONF_MIN. Before this,
   evaluate.py scored the own test split at every confidence, so ~45% of Node A's own
   test rows carried labels the model was never trained to agree with.
2. Fixed objects: a detection whose box and appearance recur at the same place in many
   different 10-minute blocks is a fixed object (a wall poster), not an event. On the
   2026-11-30 data the rule (IoU >= 0.9, embedding cosine >= 0.9, >= 5 other blocks)
   flagged 352 of Node A's and 251 of Node B's "person" events: a boxing poster YOLO
   re-detects as a person all night. Real people move, so their box/look does not
   repeat that exactly across blocks. No hand labels: the rule only uses the box,
   the frozen embedding and the time block.

Boxes come from own.npz["box"] (embed_node.py writes it from 2026-12-01) or, for data
embedded before that, from the sidecar own_static.npz written by mark_static.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from common import CONF_MIN

STATIC_IOU = 0.9         # same place: box IoU at least this
STATIC_COS = 0.9         # same look: cosine of the frozen 576-d embeddings at least this
STATIC_MIN_BLOCKS = 5    # ...seen in at least this many OTHER 10-minute blocks
SIDECAR = "own_static.npz"


def _iou_matrix(B: np.ndarray) -> np.ndarray:
    x1 = np.maximum(B[:, None, 0], B[None, :, 0]); y1 = np.maximum(B[:, None, 1], B[None, :, 1])
    x2 = np.minimum(B[:, None, 2], B[None, :, 2]); y2 = np.minimum(B[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (area[:, None] + area[None, :] - inter + 1e-9)


def static_mask(boxes, emb, blocks, iou: float = STATIC_IOU, cos: float = STATIC_COS,
                min_blocks: int = STATIC_MIN_BLOCKS) -> np.ndarray:
    """True for events that are a fixed object: the same box (IoU >= iou) with the same
    look (cosine >= cos) appears in at least `min_blocks` other time blocks.
    O(N^2) in float32: N = 1000 events -> three 4 MB matrices, well within a Pi's RAM.
    min_blocks <= 0 turns the filter off."""
    n = len(blocks)
    if n == 0 or min_blocks <= 0:
        return np.zeros(n, bool)
    B = np.asarray(boxes, np.float32)
    E = np.asarray(emb, np.float32)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    blocks = np.asarray(blocks)
    near = (_iou_matrix(B) >= iou) & ((E @ E.T) >= cos) & (blocks[:, None] != blocks[None, :])
    out = np.zeros(n, bool)
    for i in range(n):
        j = np.flatnonzero(near[i])
        out[i] = len(j) >= min_blocks and len(np.unique(blocks[j])) >= min_blocks
    return out


def own_masks(own, static: Optional[np.ndarray] = None, test_conf: bool = True) -> Dict[str, np.ndarray]:
    """Boolean row masks for train / val / test. Confidence applies to every split
    (test too unless test_conf=False, the pre-2026-12-01 definition); fixed objects
    are dropped from every split."""
    ok = np.asarray(own["conf"]) >= CONF_MIN
    keep = ~static if static is not None else np.ones(len(ok), bool)
    split = np.asarray(own["split"])
    return {"train": (split == "train") & ok & keep,
            "val": (split == "val") & ok & keep,
            "test": (split == "test") & (ok if test_conf else True) & keep}


def own_static(own, data_dir: Optional[Path] = None):
    """(flags or None, source, rows without a flag). Uses own.npz boxes when at least
    one row has one (rows with a NaN box are never flagged), else the sidecar written
    by mark_static.py (rows whose id is not in it - a stale sidecar - count as
    unmatched and are not flagged). None when neither source has boxes."""
    if "box" in getattr(own, "files", own):
        box = np.asarray(own["box"], np.float32)
        have = ~np.isnan(box).any(1)
        if have.any():
            flags = np.zeros(len(box), bool)
            flags[have] = static_mask(box[have], own["emb"][have], own["block"][have])
            return flags, "own.npz box", int((~have).sum())
    side = Path(data_dir) / SIDECAR if data_dir is not None else None
    if side is None or not side.exists():
        return None, "no boxes", len(own["id"])
    s = np.load(side)
    flag = dict(zip(s["id"].tolist(), s["static"].tolist()))
    ids = own["id"].tolist()
    return (np.array([bool(flag.get(i, False)) for i in ids]), SIDECAR,
            int(sum(i not in flag for i in ids)))


def load_own(data_dir, use_static: bool = True, test_conf: bool = True):
    """(own npz, masks, info) for a node's data dir."""
    own = np.load(Path(data_dir) / "own.npz")
    static, source, unmatched = own_static(own, data_dir) if use_static else (None, "off", 0)
    masks = own_masks(own, static, test_conf=test_conf)
    info = {"static_filter": "off" if not use_static else ("no boxes" if static is None else "on"),
            "static_source": source, "static_unflagged_rows": unmatched,
            "static_dropped": int(static.sum()) if static is not None else 0,
            "static_by_class": (np.bincount(own["yolo"][static], minlength=4).tolist()
                                if static is not None else None)}
    return own, masks, info
