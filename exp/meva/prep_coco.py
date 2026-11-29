"""Build each node's COCO slice (runs on the PC) in the same row format as MEVA.

    python exp/meva/prep_coco.py <instances_train2017.json> <instances_val2017.json> <out dir>
        [--per-node 15000] [--alpha 0.5] [--seed 0]

Classes (COCO -> ours): person -> person; bicycle, car, motorcycle, bus,
truck -> vehicle; backpack, handbag, suitcase -> package (an approximation:
COCO has no package class). Animals are left out to match MEVA's 3 classes.

Features, same layout and formulas as src/federated/features.extract:
4-9 box geometry from the annotation (normalised by image size), 14-17
hour and weekday from the photo's date_captured. A photo has no motion, so
10-13 are 0. Inputs 0-3 (class) and 18 (confidence) are 0: no leakage.

Non-IID: COCO has no cameras, so each node gets a different class mix. For
each class a Dirichlet(alpha) draw gives its share per node; a photo goes to
a node by its main class. Split test/val/train by photo id (all boxes of a
photo on one side), same fractions as MEVA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import counts, split_of_clip  # noqa: E402

COCO_TO_OURS = {1: 0, 2: 1, 3: 1, 4: 1, 6: 1, 8: 1, 27: 3, 31: 3, 33: 3}
NODES = ("A", "B", "C")


def features(box, W, H, when) -> list:
    x, y, w, h = box
    wn, hn = w / W, h / H
    v = [0.0] * 19
    v[4], v[5] = wn, hn
    v[6] = math.sqrt(max(0.0, wn * hn))
    v[7] = min(wn / max(hn, 1e-3), 6.0) / 6.0
    v[8], v[9] = (x + w / 2) / W, (y + h / 2) / H
    if when is not None:
        ah = 2 * math.pi * (when.hour + when.minute / 60.0) / 24.0
        ad = 2 * math.pi * when.weekday() / 7.0
        v[14], v[15], v[16], v[17] = math.sin(ah), math.cos(ah), math.sin(ad), math.cos(ad)
    return [round(f, 6) for f in v]


def unit(s: str) -> float:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big") / 2.0 ** 64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("train_json")
    ap.add_argument("val_json")
    ap.add_argument("out")
    ap.add_argument("--per-node", type=int, default=15000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    images, anns = {}, defaultdict(list)
    for path in (a.train_json, a.val_json):
        d = json.load(open(path, encoding="utf-8"))
        for im in d["images"]:
            images[im["id"]] = im
        for an in d["annotations"]:
            if an.get("iscrowd") or an["category_id"] not in COCO_TO_OURS:
                continue
            if an["bbox"][2] < 4 or an["bbox"][3] < 4:
                continue
            anns[an["image_id"]].append(an)

    rng = np.random.default_rng(a.seed)
    share = {c: rng.dirichlet([a.alpha] * len(NODES)) for c in (0, 1, 3)}
    by_node = defaultdict(list)
    for img_id, lst in anns.items():
        main = Counter(COCO_TO_OURS[x["category_id"]] for x in lst).most_common(1)[0][0]
        u, cum = unit(f"node-{a.seed}-{img_id}"), 0.0
        for i, p in enumerate(share[main]):
            cum += p
            if u < cum or i == len(NODES) - 1:
                by_node[NODES[i]].append(img_id)
                break

    summary = {"dirichlet_share": {k: [round(float(x), 3) for x in v] for k, v in share.items()}}
    for node in NODES:
        imgs = sorted(by_node[node], key=lambda i: unit(f"order-{a.seed}-{i}"))
        rows = []
        for img_id in imgs:
            if len(rows) >= a.per_node:
                break
            im = images[img_id]
            try:
                when = datetime.strptime(im.get("date_captured", ""), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                when = None
            split = split_of_clip(f"coco-{img_id}")
            for an in anns[img_id]:
                rows.append({"id": f"coco-{img_id}-{an['id']}",
                             "x": features(an["bbox"], im["width"], im["height"], when),
                             "y": COCO_TO_OURS[an["category_id"]],
                             "meta": {"image": img_id, "split": split}})
        with open(out / f"node-{node}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        per = {}
        for s in ("train", "val", "test"):
            y = np.array([r["y"] for r in rows if r["meta"]["split"] == s], dtype=np.int64)
            per[s] = {"events": int(len(y)), "per_class": counts(y)}
        summary[node] = {"images": len({r["meta"]["image"] for r in rows}), "events": len(rows), "split": per}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
