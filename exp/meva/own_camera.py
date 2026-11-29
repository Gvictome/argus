"""Turn a node's own camera events into a test-only file (runs on the node).

    python exp/meva/own_camera.py <node samples.jsonl> <out.jsonl>

Label = the class YOLO gave the detection (its class one-hot), NOT a human
label: this measures how well a head re-derives YOLO's class from box shape,
motion and time on this camera. Animals are skipped (MEVA and the COCO
slices have none). The class one-hot and confidence are zeroed by load().
"""

from __future__ import annotations

import json
import sys
from collections import Counter

KEEP = {0: 0, 1: 1, 3: 3}


def main() -> int:
    src, dst = sys.argv[1], sys.argv[2]
    n = Counter()
    with open(src, encoding="utf-8", errors="replace") as f, open(dst, "w", encoding="utf-8") as out:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            x = r.get("x") or []
            if len(x) != 19 or not any(x[:4]):
                continue
            cls = max(range(4), key=lambda i: x[i])
            if cls not in KEEP:
                continue
            n[cls] += 1
            out.write(json.dumps({"id": r["id"], "x": x, "y": KEEP[cls],
                                  "meta": {"split": "test", "source": "own-camera"}},
                                 separators=(",", ":")) + "\n")
    print(json.dumps({"events": sum(n.values()), "per_class": {str(k): v for k, v in n.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
