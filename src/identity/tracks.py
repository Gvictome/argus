"""
Per-track embedding aggregation.

A single crop is noisy (motion blur, occlusion, half out of frame). The
track's identity is decided on the running mean of its good crops, and
only once it has MIN_SAMPLES of them, so one bad frame cannot flip a
resident to "unfamiliar" or the other way round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.identity.embedder import l2_normalize

MIN_SAMPLES = 3
MAX_SAMPLES = 64
MIN_CROP_HEIGHT_PX = 48


@dataclass
class _TrackState:
    vectors: List[np.ndarray] = field(default_factory=list)
    seen: int = 0


class TrackEmbeddings:
    def __init__(self, min_samples: int = MIN_SAMPLES,
                 min_crop_height: int = MIN_CROP_HEIGHT_PX):
        self.min_samples = min_samples
        self.min_crop_height = min_crop_height
        self._tracks: Dict[int, _TrackState] = {}

    def accept(self, crop_height_px: int) -> bool:
        """Cheap gate so the embedder is not run on crops too small to help."""
        return crop_height_px >= self.min_crop_height

    def add(self, track_id: int, embedding: np.ndarray) -> None:
        st = self._tracks.setdefault(track_id, _TrackState())
        st.seen += 1
        vec = np.asarray(embedding, np.float32).ravel()
        if len(st.vectors) < MAX_SAMPLES:
            st.vectors.append(vec)
        else:  # rolling replacement keeps a sample spread over the whole track
            st.vectors[st.seen % MAX_SAMPLES] = vec

    def ready(self, track_id: int) -> bool:
        st = self._tracks.get(track_id)
        return st is not None and len(st.vectors) >= self.min_samples

    def mean(self, track_id: int) -> Optional[np.ndarray]:
        st = self._tracks.get(track_id)
        if st is None or not st.vectors:
            return None
        return l2_normalize(np.mean(np.stack(st.vectors), axis=0))

    def samples(self, track_id: int) -> Optional[np.ndarray]:
        st = self._tracks.get(track_id)
        if st is None or not st.vectors:
            return None
        return np.stack(st.vectors)

    def drop(self, track_id: int) -> None:
        """Forget a closed track. Embeddings are not retained past the track."""
        self._tracks.pop(track_id, None)

    def track_ids(self) -> List[int]:
        return list(self._tracks)
