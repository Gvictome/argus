"""Shared pieces of the MEVA base-class experiment (Gio, 2026-11-29).

Self-contained on purpose: on a node it imports only FederatedHead from
~/argus, so the live node's code and model are never touched.

- NODE_CAMERAS: the non-IID slice each node trains on (by camera).
- DROP: inputs removed from every row before it reaches a head. 0-3 are the
  class one-hot (MEVA ground truth, i.e. the label itself) and 18 is the
  detector confidence, a constant 1.0 for ground-truth tracks.
- split_of_clip: test 20% / validation 16% / train 64%, fixed by a hash of
  the video clip, so near-duplicate events of one clip never sit on both
  sides and nothing reshuffles.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

NODE_CAMERAS: Dict[str, List[str]] = {
    "A": ["G299", "G326", "G329"],
    "B": ["G330", "G340"],
    "C": ["G328", "G331", "G336", "G339"],
}
DROP = (0, 1, 2, 3, 18)
BASE_NAMES = ("person", "vehicle", "animal", "package")
HEAD_NAMES = BASE_NAMES + ("anomaly",)  # the head's 5th output, never a label here
TEST_FRAC, VALID_FRAC = 0.2, 0.2


def split_of_clip(clip: str) -> str:
    u = int.from_bytes(hashlib.sha256(clip.encode("utf-8")).digest()[:8], "big") / 2.0 ** 64
    if u < TEST_FRAC:
        return "test"
    if u < TEST_FRAC + (1.0 - TEST_FRAC) * VALID_FRAC:
        return "val"
    return "train"


def mask(X: np.ndarray) -> np.ndarray:
    Z = np.array(X, dtype=np.float32, copy=True)
    Z[:, list(DROP)] = 0.0
    return Z


def load(path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """{"train"|"val"|"test": (X masked, y)} from a node slice file."""
    parts: Dict[str, list] = {"train": [], "val": [], "test": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            parts[r["meta"]["split"]].append(r)
    out = {}
    for k, rows in parts.items():
        X = np.array([r["x"] for r in rows], dtype=np.float32).reshape(-1, 19)
        y = np.array([r["y"] for r in rows], dtype=np.int64)
        out[k] = (mask(X), y)
    return out


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    n = len(HEAD_NAMES)
    cm = np.zeros((n, n), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    present = [c for c in range(n) if (y == c).any()]
    recall = {HEAD_NAMES[c]: round(cm[c, c] / cm[c].sum(), 4) for c in present}
    precision = {HEAD_NAMES[c]: (round(cm[c, c] / cm[:, c].sum(), 4) if cm[:, c].sum() else None)
                 for c in present}
    cols = sorted(set(present) | {int(p) for p in np.unique(pred)})
    return {
        "n": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 4),
        "balanced_accuracy": round(float(np.mean([cm[c, c] / cm[c].sum() for c in present])), 4),
        "recall": recall,
        "precision": precision,
        "confusion": {HEAD_NAMES[c]: {HEAD_NAMES[k]: int(cm[c, k]) for k in cols} for c in present},
    }


def bootstrap_bal_acc(y: np.ndarray, pred: np.ndarray, reps: int = 1000) -> List[float]:
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        t, p = y[i], pred[i]
        vals.append(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def counts(y: np.ndarray) -> Dict[str, int]:
    return {HEAD_NAMES[c]: int((y == c).sum()) for c in range(len(BASE_NAMES))}
