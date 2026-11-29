"""Pick the COCO boxes each node will download and crop (data prep on the PC; no training).

    python fl_own/coco_manifest.py <instances_train2017.json> <instances_val2017.json> <out dir>

- test.json: one fixed truth test set shared by every node, from val2017
  (TEST_PER_CLASS crops per class).
- shard-A.json / shard-B.json / shard-C.json: each node's own COCO share for the
  base model, from train2017 (TRAIN_PER_CLASS crops per class per node, no
  overlap between nodes). Each node splits its shard into train/val by photo.
Boxes at least MIN_SIDE px on both sides, not crowd, at most 3 per photo.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

PERSON, VEHICLE, ANIMAL, PACKAGE = 0, 1, 2, 3
CAT = {1: PERSON, 2: VEHICLE, 3: VEHICLE, 4: VEHICLE, 6: VEHICLE, 8: VEHICLE,
       16: ANIMAL, 17: ANIMAL, 18: ANIMAL, 19: ANIMAL, 20: ANIMAL, 21: ANIMAL,
       22: ANIMAL, 23: ANIMAL, 24: ANIMAL, 25: ANIMAL,
       27: PACKAGE, 31: PACKAGE, 33: PACKAGE}
MIN_SIDE, PER_IMAGE = 48, 3
TEST_PER_CLASS, TRAIN_PER_CLASS = 150, 500
NODES = ("A", "B", "C")


def boxes(path: str, split: str):
    d = json.load(open(path, encoding="utf-8"))
    imgs = {i["id"]: i for i in d["images"]}
    per_img = defaultdict(list)
    for a in d["annotations"]:
        c = CAT.get(a["category_id"])
        x, y, w, h = a["bbox"]
        if c is None or a.get("iscrowd") or w < MIN_SIDE or h < MIN_SIDE:
            continue
        per_img[a["image_id"]].append({"cls": c, "box": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)], "ann": a["id"]})
    out = defaultdict(list)  # class -> boxes
    for img_id, lst in per_img.items():
        im = imgs[img_id]
        url = f"http://images.cocodataset.org/{split}/{im['file_name']}"
        for b in lst[:PER_IMAGE]:
            out[b["cls"]].append({"image": img_id, "url": url, "box": b["box"], "cls": b["cls"], "ann": b["ann"]})
    return out


def take(pool, n, rng, used_images):
    rng.shuffle(pool)
    picked = []
    for b in pool:
        if len(picked) >= n:
            break
        if b["image"] in used_images:
            continue
        picked.append(b)
    for b in picked:
        used_images.add(b["image"])
    return picked


def main() -> int:
    train_json, val_json, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    val = boxes(val_json, "val2017")
    test, used = [], set()
    for c in range(4):
        test += take(list(val[c]), TEST_PER_CLASS, rng, used)
    (out / "test.json").write_text(json.dumps(test), encoding="utf-8")
    tr = boxes(train_json, "train2017")
    used = set()
    summary = {"test": {c: sum(b["cls"] == c for b in test) for c in range(4)}}
    for node in NODES:
        shard = []
        for c in range(4):
            shard += take(list(tr[c]), TRAIN_PER_CLASS, rng, used)
        (out / f"shard-{node}.json").write_text(json.dumps(shard), encoding="utf-8")
        summary[node] = {"crops": len(shard), "images": len({b["image"] for b in shard}),
                         "per_class": {c: sum(b["cls"] == c for b in shard) for c in range(4)}}
    summary["test"]["images"] = len({b["image"] for b in test})
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
