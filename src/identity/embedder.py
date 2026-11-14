"""
Appearance embedders for person crops.

OSNetEmbedder is the real one: OSNet x0.25 (Zhou et al., ICCV 2019) via
torchreid, 0.2M params / ~2.5 MB, 256x128 input, 512-d output. It is the
smallest model in the torchreid zoo that was trained for person re-ID
(not ImageNet), and it is cheap enough for a Pi 5 CPU (see the DESIGN
doc, "Model choice", for measured desktop timings and the Pi estimate).

ColorHistogramEmbedder is a dependency-free baseline: an HSV histogram
over upper / lower body halves. It is what the tests use (no torch
weights needed) and what the metrics script compares OSNet against, so
the numbers show how much the learned model actually buys.

Every embedder returns L2-normalised float32 rows, so cosine similarity
is a dot product everywhere downstream.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)

REID_INPUT_HW = (256, 128)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_WEIGHTS = Path("lab_data/models/osnet_x0_25_msmt17.pt")
DEFAULT_ONNX = Path("lab_data/models/osnet_x0_25_msmt17.onnx")
MIN_CROP_W, MIN_CROP_H = 8, 16


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """(N, dim) float32, L2-normalised. N == len(crops_bgr)."""


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), eps)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


class ColorHistogramEmbedder:
    """HSV histogram of the upper and lower half of the crop (baseline)."""

    name = "hsv-histogram"

    def __init__(self, h_bins: int = 16, s_bins: int = 4, v_bins: int = 4):
        self.bins = (h_bins, s_bins, v_bins)
        self.dim = 2 * h_bins * s_bins * v_bins

    def _one(self, crop: np.ndarray) -> np.ndarray:
        import cv2

        if crop is None or crop.size == 0:
            return np.zeros(self.dim, dtype=np.float32)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mid = max(1, hsv.shape[0] // 2)
        parts = []
        for half in (hsv[:mid], hsv[mid:]):
            hist = cv2.calcHist([half], [0, 1, 2], None, list(self.bins),
                                [0, 180, 0, 256, 0, 256])
            parts.append(hist.flatten())
        return np.sqrt(np.concatenate(parts)).astype(np.float32)  # Hellinger

    def embed(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if len(crops_bgr) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._one(c) for c in crops_bgr]))


class OSNetEmbedder:
    """OSNet x0.25 re-ID features via torchreid (CPU)."""

    dim = 512

    def __init__(self, weights: Optional[Path] = None, arch: str = "osnet_x0_25",
                 threads: Optional[int] = None):
        import torch
        from torchreid.reid.models import build_model
        from torchreid.reid.utils import load_pretrained_weights

        weights = Path(weights or DEFAULT_WEIGHTS)
        if not weights.exists():
            raise FileNotFoundError(
                f"{weights} missing. Run lab/fetch_reid_weights.py first.")
        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        self.model = build_model(name=arch, num_classes=1, pretrained=False)
        load_pretrained_weights(self.model, str(weights))
        self.model.eval()
        self.name = f"{arch}:{weights.stem}"

    @staticmethod
    def _preprocess_np(crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        import cv2

        h, w = REID_INPUT_HW
        batch = np.empty((len(crops_bgr), 3, h, w), dtype=np.float32)
        for i, crop in enumerate(crops_bgr):
            rgb = cv2.cvtColor(cv2.resize(crop, (w, h)), cv2.COLOR_BGR2RGB)
            norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            batch[i] = norm.transpose(2, 0, 1)
        return batch

    def _preprocess(self, crops_bgr: Sequence[np.ndarray]):
        return self._torch.from_numpy(self._preprocess_np(crops_bgr))

    def embed(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if len(crops_bgr) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._torch.inference_mode():
            feats = self.model(self._preprocess(crops_bgr)).cpu().numpy()
        return l2_normalize(feats)


class OnnxOSNetEmbedder(OSNetEmbedder):
    """Same OSNet weights exported to ONNX, run with onnxruntime.

    This is the node path: onnxruntime ships aarch64 wheels, needs no
    torch at runtime, and is ~25x faster than eager PyTorch on OSNet's
    depthwise convolutions (4.5 ms vs 130 ms per crop on the lab desktop,
    one thread). Outputs match the torch model to ~1e-5.
    """

    def __init__(self, onnx_path: Optional[Path] = None, threads: int = 1):
        import onnxruntime as ort

        path = Path(onnx_path or DEFAULT_ONNX)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing. Run lab/fetch_reid_weights.py first.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(str(path), opts,
                                          providers=["CPUExecutionProvider"])
        self.name = f"onnx:{path.stem}"

    def embed(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if len(crops_bgr) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = self._preprocess_np(crops_bgr)
        return l2_normalize(self._sess.run(None, {"input": batch})[0])


def build_embedder(kind: str = "osnet", weights: Optional[Path] = None) -> Embedder:
    """'osnet' = ONNX runtime, then torchreid, then the histogram baseline
    (each fallback logs a warning). 'histogram' forces the baseline."""
    if kind == "histogram":
        return ColorHistogramEmbedder()
    for factory in (OnnxOSNetEmbedder, OSNetEmbedder):
        try:
            return factory(weights) if weights else factory()
        except (ImportError, FileNotFoundError) as exc:
            logger.warning("%s unavailable: %s", factory.__name__, exc)
    logger.warning("No OSNet backend; using the colour-histogram baseline. "
                   "Identity accuracy will be much lower.")
    return ColorHistogramEmbedder()


def crop_person(frame: np.ndarray, box_xyxy: Sequence[float],
                pad: float = 0.05) -> Optional[np.ndarray]:
    """Crop with a small pad, clipped to the frame. None if degenerate."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    x2, y2 = int(min(fw, x2 + pw)), int(min(fh, y2 + ph))
    if x2 - x1 < MIN_CROP_W or y2 - y1 < MIN_CROP_H:
        return None
    return frame[y1:y2, x1:x2]


def embed_many(embedder: Embedder, crops: List[np.ndarray],
               batch: int = 32) -> np.ndarray:
    """Embed in fixed-size batches so a crowded frame cannot spike memory."""
    out = [embedder.embed(crops[i:i + batch]) for i in range(0, len(crops), batch)]
    return np.concatenate(out) if out else np.zeros((0, embedder.dim), np.float32)
