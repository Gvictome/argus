"""
Shared offline pipeline for the identity prototype.

    video -> YOLOv8n person detections + ByteTrack ids -> crops
          -> appearance embeddings -> cached .npz

The cache lets the demo and the metrics script reuse one detection pass
(the slow part on a desktop CPU), and lets the histogram baseline and
OSNet be compared on exactly the same boxes.

Runs on the desktop against recorded footage only. Nothing here talks to
a node.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.identity.embedder import Embedder, crop_person, embed_many

logger = logging.getLogger(__name__)

DATA_DIR = Path("lab_data/identity")
YOLO_WEIGHTS = Path("yolov8n.pt")
PERSON_CLASS = 0
DET_CONF = 0.35
MIN_EMBED_HEIGHT_PX = 48


@dataclass(frozen=True)
class Detections:
    """Flat per-detection arrays (one row per person box per frame)."""

    frame: np.ndarray   # (N,) int
    track: np.ndarray   # (N,) int, -1 when the tracker gave no id
    box: np.ndarray     # (N, 4) float, xyxy pixels
    conf: np.ndarray    # (N,) float
    emb: np.ndarray     # (N, D) float32; zero row when crop was too small
    has_emb: np.ndarray  # (N,) bool
    meta: dict

    def rows_of(self, track_id: int) -> np.ndarray:
        return np.flatnonzero(self.track == track_id)

    def track_ids(self, min_embedded: int = 1) -> List[int]:
        ids, counts = np.unique(self.track[(self.track >= 0) & self.has_emb],
                                return_counts=True)
        return [int(i) for i, c in zip(ids, counts) if c >= min_embedded]


def cache_path(video: Path, embedder_name: str) -> Path:
    safe = embedder_name.replace(":", "_").replace("/", "_")
    return DATA_DIR / f"cache_{video.stem}_{safe}.npz"


def _detect_and_track(video: Path, max_frames: Optional[int]) -> Dict[str, list]:
    from ultralytics import YOLO

    model = YOLO(str(YOLO_WEIGHTS))
    out: Dict[str, list] = {"frame": [], "track": [], "box": [], "conf": []}
    stream = model.track(source=str(video), stream=True, persist=True,
                         classes=[PERSON_CLASS], conf=DET_CONF,
                         tracker="bytetrack.yaml", verbose=False)
    for fi, res in enumerate(stream):
        if max_frames is not None and fi >= max_frames:
            break
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        ids = (boxes.id.int().tolist() if boxes.id is not None
               else [-1] * len(boxes))
        for tid, xyxy, c in zip(ids, boxes.xyxy.tolist(), boxes.conf.tolist()):
            out["frame"].append(fi)
            out["track"].append(tid)
            out["box"].append(xyxy)
            out["conf"].append(c)
    return out


def _embed_rows(video: Path, raw: Dict[str, list], embedder: Embedder):
    import cv2

    n = len(raw["frame"])
    emb = np.zeros((n, embedder.dim), np.float32)
    has = np.zeros(n, bool)
    by_frame: Dict[int, List[int]] = {}
    for i, f in enumerate(raw["frame"]):
        by_frame.setdefault(f, []).append(i)
    cap = cv2.VideoCapture(str(video))
    fi = 0
    try:
        while by_frame:
            ok, frame = cap.read()
            if not ok:
                break
            rows = by_frame.pop(fi, [])
            crops, keep = [], []
            for i in rows:
                crop = crop_person(frame, raw["box"][i])
                if crop is not None and crop.shape[0] >= MIN_EMBED_HEIGHT_PX:
                    crops.append(crop)
                    keep.append(i)
            if crops:
                emb[keep] = embed_many(embedder, crops)
                has[keep] = True
            fi += 1
    finally:
        cap.release()
    return emb, has


def build_detections(video: Path, embedder: Embedder,
                     max_frames: Optional[int] = None,
                     raw: Optional[Dict[str, list]] = None) -> Detections:
    """Run (or reuse) detection+tracking, then embed every usable crop."""
    import cv2

    t0 = time.perf_counter()
    raw = raw or _detect_and_track(video, max_frames)
    t1 = time.perf_counter()
    emb, has = _embed_rows(video, raw, embedder)
    t2 = time.perf_counter()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    meta = {
        "video": str(video), "fps": fps, "size": size, "embedder": embedder.name,
        "n_frames_with_people": len(set(raw["frame"])),
        "detect_track_s": round(t1 - t0, 2), "embed_s": round(t2 - t1, 2),
        "n_embedded": int(has.sum()),
        "embed_ms_per_crop": round(1000 * (t2 - t1) / max(1, int(has.sum())), 2),
    }
    return Detections(np.asarray(raw["frame"], int), np.asarray(raw["track"], int),
                      np.asarray(raw["box"], float).reshape(-1, 4),
                      np.asarray(raw["conf"], float), emb, has, meta)


def save(det: Detections, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frame=det.frame, track=det.track, box=det.box,
                        conf=det.conf, emb=det.emb, has_emb=det.has_emb,
                        meta=json.dumps(det.meta))


def load(path: Path) -> Detections:
    with np.load(path) as z:
        return Detections(z["frame"], z["track"], z["box"], z["conf"], z["emb"],
                          z["has_emb"], json.loads(str(z["meta"])))


def raw_from(det: Detections) -> Dict[str, list]:
    """Reuse another cache's boxes so a second embedder sees identical crops."""
    return {"frame": det.frame.tolist(), "track": det.track.tolist(),
            "box": det.box.tolist(), "conf": det.conf.tolist()}


def get_detections(video: Path, embedder: Embedder, refresh: bool = False,
                   reuse_boxes_from: Optional[Detections] = None) -> Detections:
    path = cache_path(video, embedder.name)
    if path.exists() and not refresh:
        logger.info("using cached detections %s", path)
        return load(path)
    raw = raw_from(reuse_boxes_from) if reuse_boxes_from is not None else None
    det = build_detections(video, embedder, raw=raw)
    save(det, path)
    return det
