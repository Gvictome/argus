"""Comparison tables from the nodes' result files (runs on the PC).

    python exp/meva/compare_table.py <results dir>

Expects, per node X in A B C: compare-X/test-{meva,coco,own}.json (from
run_coco.sh) and after-local-X.json (from run_local.sh, MEVA untrained-start
seeds and shuffled-label seeds). Prints Markdown: one table per node.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

T95 = 2.776  # t, 4 degrees of freedom (5 seeds)


def seeded(res: dict, prefix: str) -> dict:
    runs = [res[f"{prefix}-s{s}"] for s in range(5) if f"{prefix}-s{s}" in res]
    b = np.array([r["balanced_accuracy"] for r in runs])
    a = np.array([r["accuracy"] for r in runs])
    rec = {c: float(np.mean([r["recall"][c] for r in runs])) for c in runs[0]["recall"]}
    return {"acc": a.mean(), "acc_pm": T95 * a.std(ddof=1) / np.sqrt(len(a)),
            "bal": b.mean(), "bal_pm": T95 * b.std(ddof=1) / np.sqrt(len(b)), "recall": rec,
            "confusion": runs[0]["confusion"]}


def single(r: dict) -> dict:
    return {"acc": r.get("accuracy_mean", r["accuracy"]), "acc_pm": None,
            "bal": r.get("balanced_accuracy_mean", r["balanced_accuracy"]),
            "bal_pm": r.get("balanced_accuracy_pm95"), "ci": r.get("bal_acc_95"), "recall": r["recall"],
            "confusion": r["confusion"]}


def fmt(m: dict) -> str:
    if m["bal_pm"] is not None:
        bal = f"{m['bal']:.3f} +/- {m['bal_pm']:.3f}"
    elif m.get("ci"):
        bal = f"{m['bal']:.3f} [{m['ci'][0]:.2f}-{m['ci'][1]:.2f}]"
    else:
        bal = f"{m['bal']:.3f}"
    rec = ", ".join(f"{k} {v:.2f}" for k, v in m["recall"].items())
    return f"{m['acc']:.3f} | {bal} | {rec}"


def main() -> int:
    R = Path(sys.argv[1])
    for n in "ABC":
        sets = {t: json.load(open(R / f"compare-{n}" / f"test-{t}.json")) for t in ("meva", "coco", "own")}
        loc = json.load(open(R / f"after-local-{n}.json"))["results"]
        print(f"\n### Node {n}\n")
        for t, label in (("meva", "MEVA test (its cameras)"), ("coco", "COCO test (its photos)"),
                         ("own", "Own camera, YOLO's class as label")):
            d = sets[t]
            res = d["results"]
            tc = ", ".join(f"{k} {v}" for k, v in d["test_per_class"].items() if v)
            print(f"**{label}** - test events: {tc}\n")
            print("| Model | Accuracy | Balanced accuracy | Recall per class |")
            print("|---|---|---|---|")
            rows = [("Majority guess", single(res["majority"])),
                    ("Before: untrained (5 inits)", single(res["untrained"])),
                    ("Before: fl-r1", single(res["fl-r1"])),
                    ("After MEVA (from fl-r1, 5 seeds)", seeded(res, "meva")),
                    ("After COCO (from fl-r1, 5 seeds)", seeded(res, "coco"))]
            if t == "meva":
                rows.append(("Shuffled labels, MEVA (5 seeds)", seeded(loc, "shuffled")))
            for name, m in rows:
                print(f"| {name} | {fmt(m)} |")
            cm_m, cm_c = seeded(res, "meva")["confusion"], seeded(res, "coco")["confusion"]
            print(f"\nConfusion (seed 0, rows = true class): after MEVA {json.dumps(cm_m)}; "
                  f"after COCO {json.dumps(cm_c)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
