"""
Privacy guards for the identity layer.

Two boundaries, two checks:

1. Federated round (node -> aggregator): the payload must be exactly the
   behaviour head's weight tensors, with the head's shapes. Any extra
   array (an embedding matrix, a gallery) or wrong shape is rejected
   before it leaves the node.

2. Console events (node -> cloud dashboard): an allow-list of typed
   scalar fields -- bounded finite numbers, an enum, and short patterned
   strings. No vectors, no crops, no base64 blobs.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, List, Mapping, Sequence, Tuple

import numpy as np

# Every field that may leave the node, with its allowed type. Strings are
# held to short, narrow patterns so free text cannot become a covert
# channel for an embedding (base64 needs '/', '=' and long runs).
_ID = re.compile(r"^[\w:.@' -]{1,64}$")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_REASON = re.compile(r"^[\w ()+.,'-]{0,120}$")
_RANGES = {"similarity": (-1.0, 1.0), "behaviour": (0.0, 1.0), "unfamiliarity": (0.0, 1.0),
           "threat": (0.0, 1.0), "duration_s": (0.0, 86_400.0)}
_STRINGS = {"event_id": _ID, "camera": _ID, "identity": _ID, "display_name": _ID,
            "person_id": _ID, "ts": _TS, "reason": _REASON}
LEVELS = frozenset({"low", "medium", "high"})
CONSOLE_EVENT_FIELDS = frozenset(set(_RANGES) | set(_STRINGS) | {"track_id", "level"})
MAX_STRING_LEN = 120


class PrivacyViolation(ValueError):
    pass


def assert_weights_only(payload: Sequence[np.ndarray],
                        head_shapes: Iterable[Tuple[int, ...]]) -> None:
    expected: List[Tuple[int, ...]] = [tuple(s) for s in head_shapes]
    if len(payload) != len(expected):
        raise PrivacyViolation(
            f"FL payload has {len(payload)} arrays, head has {len(expected)}")
    for i, (arr, shape) in enumerate(zip(payload, expected)):
        if not isinstance(arr, np.ndarray) or tuple(arr.shape) != shape:
            got = getattr(arr, "shape", type(arr).__name__)
            raise PrivacyViolation(f"FL payload[{i}] is {got}, expected {shape}")


def _check_field(k: str, v):
    """Validated, plain-Python copy of one value (None always allowed)."""
    if v is None:
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, (list, tuple, dict, bytes, bytearray, np.ndarray)):
        raise PrivacyViolation(f"{k}: only scalars may leave the node")
    if k in _RANGES:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise PrivacyViolation(f"{k}: must be a finite number")
        lo, hi = _RANGES[k]
        if not lo <= v <= hi:
            raise PrivacyViolation(f"{k}: {v} outside [{lo}, {hi}]")
        return float(v)
    if k == "track_id":
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**31:
            raise PrivacyViolation("track_id: must be a non-negative int")
        return v
    if k == "level":
        if v not in LEVELS:
            raise PrivacyViolation(f"level: must be one of {sorted(LEVELS)}")
        return v
    if not isinstance(v, str) or not _STRINGS[k].match(v):
        raise PrivacyViolation(f"{k}: string not allowed (format or length)")
    return v


def sanitize_console_event(event: Mapping) -> dict:
    """Return a validated copy holding only allow-listed scalar fields."""
    extra = set(event) - CONSOLE_EVENT_FIELDS
    if extra:
        raise PrivacyViolation(f"fields not allowed off-node: {sorted(extra)}")
    return {k: _check_field(k, v) for k, v in event.items()}
