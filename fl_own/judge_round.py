"""Judge a finished live round against round 1 (PC; read-only).

    python fl_own/judge_round.py                 (latest round in rounds.json)
    python fl_own/judge_round.py 6               (round 6)
    python fl_own/judge_round.py <run dir>       (any run-* dir)
    options: --live DIR  --baseline round1  --coco coco.npz  --round1-model PATH  --json OUT  --no-color

Reads what the live runner saved: rounds.json (gate decision) and the run dir's
results-<node>.json (evaluate.py on each node). Prints COCO package recall first,
then per-class COCO recall of the new global against round 1, the predicted-person
count (the drift signal), and each node's own-camera scores, which are AGREEMENT
WITH YOLO, not truth. If the runner saved eval-<node>.json (fix/class-drift and
later), it also shows whether the fixed-object filter was on for each node.

With --coco (a node's coco.npz, the same 600 test crops on every node) it also
re-scores both global models on the PC and runs an exact McNemar test on the
paired per-crop predictions. That is scoring two live models on the fixed test
set, not training. Nothing here trains, writes to a node or changes the chain.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import CLASSES  # noqa: E402

DEFAULT_LIVE = Path(r"C:\Users\colab\ARGUS\fl-own\live")
DEFAULT_ROUND1 = Path(r"C:\Users\colab\ARGUS\fl-own\saved\round1-fedavg-distill10\global.npz")
NODES = ("A", "B", "C")
MIN_CLASS_N = 10            # fewer test examples than this: no verdict for that class
PERSON_DRIFT_CROPS = 5      # more extra "person" predictions than this counts as drift
GREEN, RED, GRAY, BOLD, END = "\033[92m", "\033[91m", "\033[90m", "\033[1m", "\033[0m"


@dataclass(frozen=True)
class Change:
    old: float | None
    new: float | None
    verdict: str            # "up", "down", "same" (inside the noise) or "n/a"
    text: str


def wilson_half(p: float, n: int, z: float = 1.96) -> float:
    """Half-width of the Wilson 95% interval for a proportion p over n trials."""
    if n <= 0:
        return 1.0
    den = 1 + z * z / n
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den


def compare(old: float | None, new: float | None, n: int) -> Change:
    """Up / down only when the change exceeds the 95% band of a difference of two
    proportions, sqrt(h_old^2 + h_new^2) from the Wilson half-widths; otherwise 'same'.
    This is a screen for the printout; --coco adds the paired McNemar test."""
    if n < MIN_CLASS_N:
        return Change(old, new, "n/a", "too few to judge")
    if old is None or new is None:
        return Change(old, new, "n/a", "n/a")
    d = new - old
    noise = math.hypot(wilson_half(old, n), wilson_half(new, n))
    if abs(d) <= noise:
        return Change(old, new, "same", f"{100 * d:+.1f} (within noise, +/-{100 * noise:.1f})")
    return Change(old, new, "up" if d > 0 else "down", f"{100 * d:+.1f}")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b = crops only the old model got right,
    c = crops only the new model got right (binomial(b + c, 1/2))."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def read_rounds(live: Path) -> list[dict]:
    f = live / "rounds.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def resolve(target: str | None, live: Path) -> tuple[dict, Path]:
    """(rounds.json record, run dir) for a round number, a run dir, or the latest."""
    rounds = read_rounds(live)
    if target and Path(target).is_dir():
        run = Path(target).resolve()
        rec = next((r for r in rounds if Path(r.get("dir", "")).resolve() == run), None)
        if rec is None:
            raise SystemExit(f"{run} is not in {live / 'rounds.json'}; pass --live for its live dir")
        return rec, run
    if not rounds:
        raise SystemExit(f"no rounds recorded in {live / 'rounds.json'}")
    if target is None:
        rec = max(rounds, key=lambda r: r["round"])
    elif not target.isdigit():
        raise SystemExit(f"expected a round number or a run dir, got {target!r}")
    else:
        rec = next((r for r in rounds if r["round"] == int(target)), None)
        if rec is None:
            raise SystemExit(f"round {target} is not in rounds.json (recorded: {[r['round'] for r in rounds]})")
    return rec, Path(rec["dir"])


def _load_per_node(run: Path, prefix: str) -> dict[str, dict]:
    out = {}
    for n in NODES:
        f = run / f"{prefix}-{n}.json"
        if f.exists():
            out[n] = json.loads(f.read_text(encoding="utf-8"))
    return out


def load_results(run: Path) -> dict[str, dict]:
    res = _load_per_node(run, "results")
    if not res:
        raise SystemExit(f"no results-<node>.json in {run}")
    return res


def coco_block(results: dict[str, dict], key: str) -> dict | None:
    """COCO metrics of model `key`. Every node scores the same weights on the same
    crops, so the nodes must agree; a disagreement means different test sets."""
    blocks = [r[key]["coco"] for r in results.values() if key in r and "coco" in r[key]]
    if not blocks:
        return None
    first = json.dumps(blocks[0]["confusion"])
    if any(json.dumps(b["confusion"]) != first for b in blocks[1:]):
        print("WARNING: nodes disagree on the COCO confusion matrix; using the first node's", file=sys.stderr)
    return blocks[0]


def predicted_counts(block: dict) -> list[int]:
    """Column sums of the confusion matrix: how often each class was predicted."""
    cm = block["confusion"]
    return [sum(row[c] for row in cm) for c in range(len(CLASSES))]


def _own_node(old_own: dict, new_own: dict) -> dict:
    return {"n": new_own["n"],
            "per_class_n": {c: new_own["per_class"][c]["n"] for c in CLASSES},
            "balanced": asdict(compare(old_own.get("balanced_accuracy"), new_own["balanced_accuracy"],
                                       new_own["n"])),
            "per_class": {c: asdict(compare(old_own.get("per_class", {}).get(c, {}).get("recall"),
                                            new_own["per_class"][c]["recall"], new_own["per_class"][c]["n"]))
                          for c in CLASSES}}


def judge(rec: dict, results: dict[str, dict], baseline: str = "round1",
          evals: dict[str, dict] | None = None) -> dict:
    """Everything the printout shows, as plain data (also written by --json)."""
    new_key = f"round{rec['round']}"
    new = coco_block(results, new_key)
    if new is None:
        raise SystemExit(f"{new_key} is not in the results files")
    base_key = baseline if coco_block(results, baseline) else f"round{rec.get('startRound', 1)}"
    if base_key != baseline:
        print(f"WARNING: {baseline} is not in the results; comparing against {base_key} instead", file=sys.stderr)
    missing = [n for n in NODES if n not in results or new_key not in results[n]]
    if missing:
        print(f"WARNING: no {new_key} results from Node(s) {', '.join(missing)}", file=sys.stderr)
    old = coco_block(results, base_key)
    if old is None:
        raise SystemExit(f"neither {baseline} nor the start round is in the results files")
    per_class = {c: asdict(compare(old["per_class"][c]["recall"], new["per_class"][c]["recall"],
                                   new["per_class"][c]["n"])) | {"n": new["per_class"][c]["n"]}
                 for c in CLASSES}
    own = {n: _own_node(r.get(base_key, {}).get("own", {}), r[new_key]["own"])
           for n, r in results.items() if new_key in r and "own" in r[new_key]}
    filters = {n: e.get("own_filter") for n, e in (evals or {}).items()}
    pk = per_class["package"]
    return {"round": rec["round"], "baseline": base_key, "accepted": rec.get("accepted"),
            "gate": rec.get("gate", ""),
            "coco_balanced": asdict(compare(old["balanced_accuracy"], new["balanced_accuracy"], new["n"])),
            "coco_per_class": per_class,
            "predicted": {"old": predicted_counts(old), "new": predicted_counts(new)},
            "package_held": pk["new"] is not None and pk["old"] is not None and pk["new"] >= pk["old"],
            "own": own, "own_filter": filters}


def mcnemar_from_models(coco_npz: Path, old_model: Path, new_model: Path) -> dict:
    """Re-score both globals on the COCO test split and compare per crop."""
    import numpy as np
    from common import Head
    d = np.load(coco_npz)
    te = d["split"] == "test"
    X, y = d["emb"][te], d["y"][te]
    po = Head(seed=0).load(old_model).predict(X)
    pn = Head(seed=0).load(new_model).predict(X)
    def paired(mask) -> dict:
        ro, rn = po[mask] == y[mask], pn[mask] == y[mask]
        b, c = int((ro & ~rn).sum()), int((~ro & rn).sum())
        return {"n": int(mask.sum()), "lost": b, "gained": c, "p": round(mcnemar_exact(b, c), 4)}

    pkg = CLASSES.index("package")
    return paired(np.ones(len(y), bool)) | {"package": paired(y == pkg)}


def baseline_model(j: dict, rec: dict, round1_model: Path) -> Path:
    """The weights of the model the printout compares against: round 1's saved global,
    or the global the round started from when the comparison fell back to it."""
    return round1_model if j["baseline"] == "round1" else Path(rec["startedFrom"])


def arrow(verdict: str, color: bool) -> str:
    sym = {"up": "^", "down": "v", "same": "=", "n/a": "-"}[verdict]
    if not color:
        return sym
    return {"up": GREEN, "down": RED}.get(verdict, GRAY) + sym + END


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _render_filters(j: dict) -> list[str]:
    if not j["own_filter"]:
        return ["Fixed-object filter: no eval-<node>.json saved (runner predates fix/class-drift), "
                "so the filter state is unknown for this round."]
    out = []
    for n, f in j["own_filter"].items():
        if not f:
            out.append(f"  Node {n}: no filter info")
        else:
            out.append(f"  Node {n}: filter {f.get('static_filter')} ({f.get('static_source')}), "
                       f"dropped {f.get('static_dropped')} fixed-object events")
    return ["Fixed-object filter per node:"] + out


def render(j: dict, color: bool = True) -> str:
    bo, be = (BOLD, END) if color else ("", "")
    pk, cb = j["coco_per_class"]["package"], j["coco_balanced"]
    lines = [f"{bo}Round {j['round']} vs {j['baseline']} (COCO, 600 test crops, 150 per class: truth){be}",
             f"{bo}PACKAGE recall: {pct(pk['old'])}% -> {pct(pk['new'])}%  {arrow(pk['verdict'], color)} "
             f"{pk['text']}{be}",
             f"Balanced accuracy: {pct(cb['old'])}% -> {pct(cb['new'])}%  {arrow(cb['verdict'], color)} {cb['text']}",
             f"Gate: {'ACCEPTED' if j['accepted'] else 'REJECTED'}: {j['gate']}", "",
             f"{'class':8} {'n':>4} {j['baseline']:>7} {'new':>6}  change"]
    for c, v in j["coco_per_class"].items():
        lines.append(f"{c:8} {v['n']:4d} {pct(v['old']):>7} {pct(v['new']):>6}  "
                     f"{arrow(v['verdict'], color)} {v['text']}")
    po, pn = j["predicted"]["old"], j["predicted"]["new"]
    drift = pn[0] - po[0]
    lines += ["", "Predicted per class (150 true each): "
              + ", ".join(f"{c} {o}->{n}" for c, o, n in zip(CLASSES, po, pn)),
              f"Person drift: {drift:+d} crops predicted person vs {j['baseline']} ("
              + ("drifting toward person" if drift > PERSON_DRIFT_CROPS else "no drift toward person") + ")"]
    if "mcnemar" in j:
        m = j["mcnemar"]
        for label, r in (("all crops", m), ("package crops", m["package"])):
            lines.append(f"McNemar on {label} (paired, re-scored on the PC, n={r['n']}): lost {r['lost']}, "
                         f"gained {r['gained']}, p = {r['p']} "
                         f"({'significant' if r['p'] < 0.05 else 'not significant'} at 0.05)")
        if not j["accepted"]:
            lines.append("(The new model is the rejected candidate; the chain did not move.)")
    lines += ["", f"Own camera per node: AGREEMENT WITH YOLO, not truth "
                  f"(classes under {MIN_CLASS_N} test examples are not judged)"]
    for n, o in j["own"].items():
        counts = "/".join(str(o["per_class_n"][c]) for c in CLASSES)
        bal = o["balanced"]
        cls = ", ".join(f"{c} {arrow(v['verdict'], color)}" for c, v in o["per_class"].items()
                        if v["verdict"] != "n/a")
        lines.append(f"  Node {n}: n={o['n']} (P/V/A/Pk {counts}), balanced {pct(bal['old'])} -> "
                     f"{pct(bal['new'])} {arrow(bal['verdict'], color)}; {cls or 'no class with enough examples'}")
    lines += [""] + _render_filters(j) + [""]
    below = "package recall below " + ("(within noise) " if pk["verdict"] == "same" else "")
    lines.append("Verdict: " + ("package recall held or improved vs " if j["package_held"] else below)
                 + j["baseline"] + "; "
                 + ("gate accepted the round." if j["accepted"] else "gate rejected the round."))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", nargs="?", help="round number or run dir (default: latest round)")
    ap.add_argument("--live", type=Path, default=DEFAULT_LIVE)
    ap.add_argument("--baseline", default="round1")
    ap.add_argument("--coco", type=Path, help="a node's coco.npz: adds the paired McNemar test")
    ap.add_argument("--round1-model", type=Path, default=DEFAULT_ROUND1)
    ap.add_argument("--json", type=Path, help="also write the judgement as JSON")
    ap.add_argument("--no-color", action="store_true")
    a = ap.parse_args(argv)
    rec, run = resolve(a.target, a.live)
    j = judge(rec, load_results(run), a.baseline, _load_per_node(run, "eval"))
    if a.coco:
        j["mcnemar"] = mcnemar_from_models(a.coco, baseline_model(j, rec, a.round1_model),
                                           run / "global-final.npz")
    print(render(j, color=not a.no_color))
    if a.json:
        a.json.write_text(json.dumps(j, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
