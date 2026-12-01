"""Turn a node's own event crops (and its COCO share) into embeddings. Runs ON THE NODE.

    python fl_own/embed_node.py <node A|B|C> <manifest dir> <out dir> [--max-own 1000]

Frozen MobileNetV3-Small (torchvision, ImageNet weights) on the Pi CPU -> 576 numbers
per crop. Nothing is trained here. Writes <out>/own.npz, human.npz (if the node has
human labels), coco.npz, and embed_summary.json. Downloaded COCO photos are deleted
as soon as their crops are embedded; the node's own images never leave the node.

Own events: up to --max-own events whose crop file still exists. Every non-person
event is kept first (they are rare), then the most recent person events. Rows a
person labelled (Node C) go to human.npz, never into own.npz.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, block_key, split_of, unit  # noqa: E402

DATA = Path(os.path.expanduser("~/argus/data"))


def load_model():
    import torch
    import torchvision
    torch.set_num_threads(3)
    m = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1").eval()
    tf = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()

    def embed(images):
        with torch.no_grad():
            x = torch.stack([tf(im) for im in images])
            f = m.avgpool(m.features(x)).flatten(1)
        return f.numpy().astype(np.float32)
    return embed


def embed_all(embed, images, batch=32, load=None):
    """Embed in batches; with `load`, `images` are paths opened one batch at a time
    (1,000 full-size crops at once would take over 1 GB of RAM on a Pi)."""
    out = []
    for s in range(0, len(images), batch):
        chunk = images[s:s + batch]
        out.append(embed([load(p) for p in chunk] if load else chunk))
    return np.concatenate(out) if out else np.zeros((0, 576), np.float32)


def open_rgb(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def _box(r):
    b = (r.get("meta") or {}).get("box")
    return b if isinstance(b, list) and len(b) == 4 else [float("nan")] * 4


def yolo_class(r) -> int:
    return max(range(4), key=lambda i: r["x"][i])


def own_events(node, max_own):
    rows = []
    for line in open(DATA / "training" / "samples.jsonl", encoding="utf-8", errors="replace"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        x = r.get("x") or []
        crop = (r.get("meta") or {}).get("crop")
        if len(x) != 19 or not any(x[:4]) or not crop:
            continue
        path = DATA / "snapshots" / os.path.basename(crop)
        if path.exists():
            rows.append((r, path))
    human = [(r, p) for r, p in rows
             if (r.get("prov") or {}).get("origin") == "human" and r.get("y") in (0, 1, 2, 3)]
    human_ids = {r["id"] for r, _ in human}
    rest = [(r, p) for r, p in rows if r["id"] not in human_ids]
    rare = [rp for rp in rest if yolo_class(rp[0]) != 0]
    people = [rp for rp in rest if yolo_class(rp[0]) == 0]
    rare = rare[-max_own:]
    k = max(0, max_own - len(rare))
    chosen = rare + (people[-k:] if k > 0 else [])

    def pack(items, label_from_human=False):
        imgs = [p for _, p in items]  # paths; opened batch by batch in embed_all
        meta = {
            "yolo": np.array([yolo_class(r) for r, _ in items], np.int64),
            "conf": np.array([float(r["x"][18]) for r, _ in items], np.float32),
            "t": np.array([float(r.get("t", 0)) for r, _ in items], np.float64),
            "track": np.array([str((r.get("meta") or {}).get("track_id")) for r, _ in items]),
            "id": np.array([r["id"] for r, _ in items]),
            "block": np.array([block_key(node, float(r.get("t", 0))) for r, _ in items]),
            # normalised x1,y1,x2,y2 (NaN if missing): own_data.static_mask uses it
            "box": np.array([_box(r) for r, _ in items], np.float32).reshape(-1, 4),
        }
        meta["split"] = np.array([split_of(b) for b in meta["block"]])
        if label_from_human:
            meta["y"] = np.array([int(r["y"]) for r, _ in items], np.int64)
        return imgs, meta
    return pack(chosen), (pack(human, True) if human else None)


def fetch(url, folder):
    dst = Path(folder) / url.rsplit("/", 1)[1]
    if not dst.exists():
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, dst)
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
    return dst


def coco_crops(manifest_dir, node, tmp):
    from PIL import Image
    test = json.load(open(Path(manifest_dir) / "test.json"))
    shard = json.load(open(Path(manifest_dir) / f"shard-{node}.json"))
    items = [(b, "test") for b in test] + [(b, "train" if unit(f"coco-{b['image']}") >= 0.2 else "val") for b in shard]
    urls = sorted({b["url"] for b, _ in items})
    with ThreadPoolExecutor(8) as ex:
        paths = dict(zip(urls, ex.map(lambda u: fetch(u, tmp), urls)))
    imgs, ys, splits, groups = [], [], [], []
    for b, s in items:
        p = paths[b["url"]]
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        x, y, w, h = b["box"]
        pad = 0.1
        box = (max(0, x - pad * w), max(0, y - pad * h), min(im.width, x + w * (1 + pad)), min(im.height, y + h * (1 + pad)))
        imgs.append(im.crop(box)); ys.append(b["cls"]); splits.append(s); groups.append(str(b["image"]))
    return imgs, {"y": np.array(ys, np.int64), "split": np.array(splits), "group": np.array(groups)}, len(urls)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("node")
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--max-own", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    embed = load_model()
    summary = {"node": a.node, "model": "torchvision mobilenet_v3_small IMAGENET1K_V1 (frozen), 576-d"}

    (own_imgs, own), human = own_events(a.node, a.max_own)
    t1 = time.time()
    own["emb"] = embed_all(embed, own_imgs, load=open_rgb)
    summary["own"] = {"events": int(len(own["yolo"])), "embed_seconds": round(time.time() - t1, 1),
                      "yolo_class": {CLASSES[c]: int((own["yolo"] == c).sum()) for c in range(4)},
                      "confident": int((own["conf"] >= 0.6).sum()),
                      "split": {s: int((own["split"] == s).sum()) for s in ("train", "val", "test")},
                      "blocks": int(len(set(own["block"]))),
                      "first": time.strftime("%Y-%m-%d %H:%M", time.localtime(own["t"].min())) if len(own["t"]) else None,
                      "last": time.strftime("%Y-%m-%d %H:%M", time.localtime(own["t"].max())) if len(own["t"]) else None}
    np.savez(out / "own.npz", **own)
    if human:
        h_imgs, hm = human
        hm["emb"] = embed_all(embed, h_imgs, load=open_rgb)
        np.savez(out / "human.npz", **hm)
        summary["human"] = {"events": int(len(hm["y"])), "class": {CLASSES[c]: int((hm["y"] == c).sum()) for c in range(4)}}

    with tempfile.TemporaryDirectory(prefix="coco-", dir=str(out)) as tmp:
        t2 = time.time()
        c_imgs, cm, n_photos = coco_crops(a.manifest, a.node, tmp)
        t3 = time.time()
        cm["emb"] = embed_all(embed, c_imgs)
        summary["coco"] = {"photos_downloaded": n_photos, "download_seconds": round(t3 - t2, 1),
                           "embed_seconds": round(time.time() - t3, 1),
                           "split": {s: {CLASSES[c]: int(((cm["split"] == s) & (cm["y"] == c)).sum()) for c in range(4)}
                                     for s in ("train", "val", "test")}}
    np.savez(out / "coco.npz", **cm)
    summary["total_seconds"] = round(time.time() - t0, 1)
    (out / "embed_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
