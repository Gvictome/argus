"""Build each node's MEVA slice (runs on the PC).

    python exp/meva/prep_meva.py <meva events dir> <out dir>

Label = the event's MEVA ground-truth class (person 0, vehicle 1, bag ->
package 3), read from its class one-hot before that one-hot is zeroed. The
anomaly label of the old sims is ignored: base classes only. Writes
node-A.jsonl, node-B.jsonl, node-C.jsonl and summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DROP, NODE_CAMERAS, counts, split_of_clip  # noqa: E402


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for node, cams in NODE_CAMERAS.items():
        rows, clips, skipped = [], {}, 0
        for cam in cams:
            with open(src / cam / "samples.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    x = list(r["x"])
                    if not any(x[:4]):
                        skipped += 1
                        continue
                    y = int(np.argmax(x[:4]))
                    for i in DROP:
                        x[i] = 0.0
                    clip = r["meta"]["clip"]
                    split = split_of_clip(clip)
                    clips[clip] = split
                    rows.append({"id": f"{cam}-{r['id']}", "x": x, "y": y,
                                 "meta": {"camera": cam, "clip": clip, "split": split}})
        with open(out / f"node-{node}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        per = {}
        for s in ("train", "val", "test"):
            y = np.array([r["y"] for r in rows if r["meta"]["split"] == s], dtype=np.int64)
            per[s] = {"events": int(len(y)), "clips": sum(1 for v in clips.values() if v == s),
                      "per_class": counts(y)}
        summary[node] = {"cameras": cams, "events": len(rows), "skipped_no_class": skipped, "split": per}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
