"""
Fetch what the identity prototype needs into lab_data/ (gitignored):

  * OSNet x0.25 re-ID weights, MSMT17-trained (torchreid model zoo, 3 MB)
  * the same model exported to ONNX (what the node would run)
  * the lab footage, OpenCV's public sample pedestrian clip vtest.avi

Idempotent: skips anything already present. Downloads come only from the
torchreid model-zoo Google Drive link and the OpenCV GitHub repository.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger("argus.lab.fetch")

MODELS = Path("lab_data/models")
MEDIA = Path("lab_data/media")
OSNET_PT = MODELS / "osnet_x0_25_msmt17.pt"
OSNET_ONNX = MODELS / "osnet_x0_25_msmt17.onnx"
OSNET_GDRIVE_ID = "1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF"  # torchreid zoo: osnet_x0_25_msmt17
VTEST = MEDIA / "vtest.avi"
VTEST_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"


def fetch_weights() -> None:
    if OSNET_PT.exists():
        return
    import gdown

    MODELS.mkdir(parents=True, exist_ok=True)
    gdown.download(id=OSNET_GDRIVE_ID, output=str(OSNET_PT), quiet=False)
    if not OSNET_PT.exists() or OSNET_PT.stat().st_size < 1_000_000:
        raise SystemExit(f"download of {OSNET_PT} failed")


def export_onnx() -> None:
    if OSNET_ONNX.exists():
        return
    import torch

    from src.identity.embedder import OSNetEmbedder

    model = OSNetEmbedder(weights=OSNET_PT).model
    torch.onnx.export(model, torch.randn(1, 3, 256, 128), str(OSNET_ONNX),
                      input_names=["input"], output_names=["feat"],
                      dynamic_axes={"input": {0: "n"}, "feat": {0: "n"}},
                      opset_version=17, dynamo=False)
    logger.info("exported %s", OSNET_ONNX)


def fetch_footage() -> None:
    if VTEST.exists():
        return
    MEDIA.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s", VTEST_URL)
    tmp = VTEST.with_suffix(".part")
    urllib.request.urlretrieve(VTEST_URL, tmp)  # noqa: S310 (fixed https URL)
    tmp.replace(VTEST)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[fetch] %(message)s")
    fetch_weights()
    export_onnx()
    fetch_footage()
    for p in (OSNET_PT, OSNET_ONNX, VTEST):
        logger.info("%-45s %8.1f KB", p, p.stat().st_size / 1024)


if __name__ == "__main__":
    main()
