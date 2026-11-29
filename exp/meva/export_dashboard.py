"""Compile every experiment step into one file for the console + a Markdown report (PC).

    python exp/meva/export_dashboard.py <results dir> <cycle res dir> <out.json> <out.md> [<distill cycle res dir>]

Per node: majority, untrained, fl-r1 (before), shuffled labels, local MEVA,
local COCO, then each cycle's federated (F) and local fine-tune (L) step,
each on the MEVA, COCO and own-camera test sets.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
TESTS = {"meva": "MEVA test", "coco": "COCO test", "own": "Own camera (YOLO label)"}


def single(r: dict) -> dict:
    return {"bal": round(r.get("balanced_accuracy_mean", r["balanced_accuracy"]), 4),
            "bal_pm": r.get("balanced_accuracy_pm95"), "ci": r.get("bal_acc_95"),
            "acc": round(r.get("accuracy_mean", r["accuracy"]), 4), "recall": r["recall"],
            "precision": r.get("precision"), "confusion": r.get("confusion"), "seeds": 1}


def seeded(runs: list) -> dict:
    b = np.array([r["balanced_accuracy"] for r in runs])
    a = np.array([r["accuracy"] for r in runs])
    pm = float(T95.get(len(b), 1.96) * b.std(ddof=1) / np.sqrt(len(b))) if len(b) > 1 else None
    prec = {c: (None if any(r["precision"].get(c) is None for r in runs)
                else round(float(np.mean([r["precision"][c] for r in runs])), 4)) for c in runs[0]["precision"]}
    return {"bal": round(float(b.mean()), 4), "bal_pm": None if pm is None else round(pm, 4), "ci": None,
            "acc": round(float(a.mean()), 4),
            "recall": {c: round(float(np.mean([r["recall"][c] for r in runs])), 4) for c in runs[0]["recall"]},
            "precision": prec, "confusion": runs[0]["confusion"], "seeds": len(runs)}


def main() -> int:
    R, CY, out_json, out_md = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    KD = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    cycles = sorted({int(p.name.split("-")[0][1:]) for p in (CY / "A").glob("c*-s0-meva.json")})
    kd_cycles = (sorted({int(p.name.split("-")[0][1:]) for p in (KD / "A").glob("c*-s0-meva.json")})
                 if KD and (KD / "A").exists() else [])
    nodes = {}
    for n in "ABC":
        cmp_ = {t: json.load(open(R / f"compare-{n}" / f"test-{t}.json")) for t in TESTS}
        loc = json.load(open(R / f"after-local-{n}.json"))["results"]
        cyc = {(c, s, t): json.load(open(CY / n / f"c{c}-s{s}-{t}.json"))["results"]
               for c in cycles for s in range(5) for t in TESTS}
        steps = [
            ("majority", "Majority guess", {t: single(cmp_[t]["results"]["majority"]) for t in TESTS}),
            ("untrained", "Before: untrained (5 inits)", {t: single(cmp_[t]["results"]["untrained"]) for t in TESTS}),
            ("flr1", "Before: fl-r1", {t: single(cmp_[t]["results"]["fl-r1"]) for t in TESTS}),
            ("shuffled", "Shuffled labels (chance)", {"meva": seeded([loc[f"shuffled-s{s}"] for s in range(5)])}),
            ("local-meva", "Local, MEVA", {t: seeded([cmp_[t]["results"][f"meva-s{s}"] for s in range(5)]) for t in TESTS}),
            ("local-coco", "Local, COCO", {t: seeded([cmp_[t]["results"][f"coco-s{s}"] for s in range(5)]) for t in TESTS}),
        ]
        for c in cycles:
            for k, lab in (("F", f"Federated {c}"), ("L", f"Local fine-tune {c}")):
                steps.append((f"{k}{c}", lab, {t: seeded([cyc[(c, s, t)][k] for s in range(5)]) for t in TESTS}))
        for c in kd_cycles:
            kdr = {(s, t): json.load(open(KD / n / f"c{c}-s{s}-{t}.json"))["results"] for s in range(5) for t in TESTS}
            for k, lab in (("F", f"Distill: federated {c}"), ("L", f"Distill: fine-tune {c}")):
                if c == 1 and k == "F":
                    continue  # same models as the plain run's Federated 1 (paired)
                steps.append((f"KD{k}{c}", lab, {t: seeded([kdr[(s, t)][k] for s in range(5)]) for t in TESTS}))
        nodes[n] = {"test_per_class": {t: cmp_[t]["test_per_class"] for t in TESTS},
                    "steps": [{"key": k, "label": lab, "results": res} for k, lab, res in steps]}

    a_vehicle = []
    for st in nodes["A"]["steps"]:
        def rec(t, st=st):
            return st["results"].get(t, {}).get("recall", {}).get("vehicle")
        a_vehicle.append({"step": st["label"], "coco": rec("coco"), "own": rec("own")})

    distill = None
    if kd_cycles:
        last = max(kd_cycles)
        distill = {
            "settings": "Full distillation toward the federated model (KL on softened outputs, weight 1, temperature 1) + FedProx proximal term 0.01, chosen on validation only. FedNTD (not-true) distillation was also tried and did not keep Node A's vehicles on validation.",
            # Same cycle number on both sides, so the comparison is like for like.
            "plain_key": f"L{last}", "distill_key": f"KDL{last}",
            "plain_fed_key": f"F{last}", "distill_fed_key": f"KDF{last}",
            "cycles_done": last,
        }

    doc = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "notes": [
            "Base classes person, vehicle, package (MEVA has no animals). The detector's class and confidence are removed from the inputs: 14 features (box shape and position, motion, time).",
            "Every number is on a test set the model never trained on (split by video clip or photo). Validation picked the epoch.",
            "Local MEVA / COCO and every cycle start from fl-r1. Each federated step: server on Gio's PC, RobustFedAvg, 5 rounds x 4 local epochs; from cycle 2 it starts from the average of the nodes' last local models. Local fine-tune: up to 10 epochs from the federated model.",
            "Own camera uses YOLO's class as the label (not human ground truth). Node B's own events are almost all people (4 packages): not measurable. Node A has 1 vehicle in its MEVA test.",
        ],
        "tests": TESTS,
        "nodes": nodes,
        "a_vehicle": a_vehicle,
        "distill": distill,
    }
    out_json.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")

    def fmt(s):
        if not s:
            return "-"
        if s.get("bal_pm") is not None:
            return f"{s['bal']:.3f} ± {s['bal_pm']:.3f}"
        if s.get("ci"):
            return f"{s['bal']:.3f} [{s['ci'][0]:.2f}-{s['ci'][1]:.2f}]"
        return f"{s['bal']:.3f}"

    lines = []
    for n, blk in nodes.items():
        lines += [f"\n### Node {n}\n", "| Step | MEVA test | COCO test | Own camera (YOLO label) | Recall per class (MEVA) |",
                  "|---|---|---|---|---|"]
        for st in blk["steps"]:
            r = st["results"]
            rc = ", ".join(f"{k} {v:.2f}" for k, v in r["meva"]["recall"].items()) if "meva" in r else "-"
            lines.append(f"| {st['label']} | {fmt(r.get('meva'))} | {fmt(r.get('coco'))} | {fmt(r.get('own'))} | {rc} |")
    lines += ["\n### Node A vehicle recall\n", "| Step | COCO test | Own camera |", "|---|---|---|"]
    for r in a_vehicle:
        c = "-" if r["coco"] is None else f"{r['coco']:.2f}"
        o = "-" if r["own"] is None else f"{r['own']:.2f}"
        lines.append(f"| {r['step']} | {c} | {o} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
