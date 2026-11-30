"""Results at a glance after a round (PC; reads the nodes' evaluate.py output).

    python fl_own/round_report.py <results dir> <out.md> [--prev round1] [--new round2]

<results dir>/<A|B|C>/report.json, each scored on the node with models
base, <prev>, <new>. Prints a coloured table (green up, red down, gray when the
change is inside the 95% interval of either model) and writes it to <out.md>.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GREEN, RED, GRAY, END = "\033[92m", "\033[91m", "\033[90m", "\033[0m"
LABEL = {"coco": "COCO photos (truth)", "own": "own camera (agreement with YOLO)", "human": "human labels (truth)"}


def verdict(old, new):
    a, b = old["balanced_accuracy"], new["balanced_accuracy"]
    if a is None or b is None:
        return "gray", "n/a"
    ci_a, ci_b = old.get("balanced_accuracy_95") or [a, a], new.get("balanced_accuracy_95") or [b, b]
    noise = max((ci_a[1] - ci_a[0]) / 2, (ci_b[1] - ci_b[0]) / 2)
    d = b - a
    if abs(d) <= noise:
        return "gray", f"{d * 100:+.1f} (within noise)"
    return ("green", f"{d * 100:+.1f}") if d > 0 else ("red", f"{d * 100:+.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--prev", default="round1")
    ap.add_argument("--new", default="round2")
    a = ap.parse_args()
    col = {"green": GREEN, "red": RED, "gray": GRAY}
    arrow = {"green": "UP", "red": "DOWN", "gray": "same"}
    md = [f"# Round results at a glance ({a.new} vs {a.prev} vs base)", "",
          "| Node | Test | Base | " + a.prev + " | " + a.new + " | " + a.new + " vs base | " + a.new + " vs " + a.prev + " |",
          "|---|---|---|---|---|---|---|"]
    print(f"\n{'Node':5}{'Test':36}{'Base':>8}{a.prev:>10}{a.new:>10}   vs base        vs {a.prev}")
    for n in "ABC":
        p = Path(a.results) / n / "report.json"
        if not p.exists():
            print(f"{n}: no results ({p})"); md.append(f"| {n} | no results | | | | | |"); continue
        r = json.load(open(p))["results"]
        for t in r["base"]:
            b, o, w = r["base"][t], r[a.prev][t], r[a.new][t]
            c1, t1 = verdict(b, w); c2, t2 = verdict(o, w)
            pct = lambda m: "-" if m["balanced_accuracy"] is None else f"{m['balanced_accuracy'] * 100:.1f}%"
            print(f"{n:5}{LABEL[t]:36}{pct(b):>8}{pct(o):>10}{pct(w):>10}   "
                  f"{col[c1]}{arrow[c1]:4} {t1:16}{END} {col[c2]}{arrow[c2]:4} {t2}{END}")
            md.append(f"| {n} | {LABEL[t]} | {pct(b)} | {pct(o)} | {pct(w)} | {arrow[c1]} {t1} | {arrow[c2]} {t2} |")
    md += ["", "UP/DOWN only when the change is larger than the 95% interval; 'same' = inside the noise.",
           "Own camera = agreement with YOLO, not truth. B's own test is all people."]
    Path(a.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
