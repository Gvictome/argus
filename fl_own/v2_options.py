"""Optional switches for the V2 chain live runner (sim-to-live amendment, Sun 2026-12-06 ~3:30 PM).

Pre-registered in 05 FL Logs and Results/FAIR ITERATION PROTOCOL.md, "Amendment, Sun 2026-12-06 ~3:30 PM (sim-to-live)".
With NO options file the runner behaves exactly as before (COCO gate vs the previous V2 round, chunk k only,
start from the chain head, no stale-client check). The file is separate from live_runner.config.json on
purpose: live_runner.py refuses unknown keys there, so adding keys to it would stop the main runner.

File: fl_own/v2_options.json (or the path in ARGUS_V2_OPTIONS). Keys, all optional:
  "gate":  "coco_prev"  (default) COCO balanced accuracy >= the previous V2 round's (the original gate)
           "truth_dev"  option 1: advance on the DEV truth rule vs round 1 (truth_pooled BA up with cluster
                        bootstrap p < 0.05, and no truth class significantly worse), with a COCO floor vs base;
                        COCO per class is reported as a watch, it does not gate.
  "coco_floor_mode": "point" (default; COCO BA >= coco_floor) or "mcnemar" (COCO not significantly worse than
                        base: exact McNemar on the 600 crops, p < 0.05 with losses > gains fails)
  "coco_floor": 0.88   (base's COCO 600 balanced accuracy; used by "point")
  "data":  "chunk" (default) chunk k only;  "full_plus_chunk" option 2: the node's full V2 slice + chunk k
  "start_from_base_at_round": null (default) or N: option 3, round N (only that round) starts from base.npz
  "retro_accept_rounds": [] (default) or e.g. [5]: rounds the gate rejected but that pass the rule adopted
                        later (amendment Sun 12-06 ~5 PM, rounds 6-7: r5v2). The runner treats them as accepted when
                        picking the start model; rounds-v2.json is NOT rewritten (r5v2 keeps "accepted": false and
                        its original gate text). A post-hoc decision, stated as such in the protocol.
  "refuse_stale_clients": false (default) or true: before training, stop if any `client.py own` process is
                        already running on a node (r3v2 aggregated a 4th, foreign client in Node C's place)
Nothing here touches TEST, the recipe, the nodes' current-global or the main chain.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from argus_paths import FL_OWN, ROUND1  # noqa: E402

OPTIONS_FILE = Path(os.environ["ARGUS_V2_OPTIONS"]) if os.environ.get("ARGUS_V2_OPTIONS") else HERE / "v2_options.json"
BENCH = FL_OWN / "benchmarks"
FULL_SLICES = BENCH / "data" / "slices-v2chain"
CHUNKS = BENCH / "data" / "slices-v2chain-hourly"
BASE = ROUND1 / "base.npz"

DEFAULTS = {"gate": "coco_prev", "coco_floor_mode": "point", "coco_floor": 0.88, "data": "chunk",
            "start_from_base_at_round": None, "refuse_stale_clients": False,
            "retro_accept_rounds": []}
CHOICES = {"gate": ("coco_prev", "truth_dev"), "coco_floor_mode": ("point", "mcnemar"),
           "data": ("chunk", "full_plus_chunk")}


def load(path: Path | None = None) -> dict:
    """Defaults overlaid with the options file; no file = defaults = the original behaviour. Fails fast."""
    path = OPTIONS_FILE if path is None else Path(path)
    user = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    unknown = set(user) - set(DEFAULTS) - {"_comment"}
    if unknown:
        raise SystemExit(f"{path.name}: unknown keys {sorted(unknown)}")
    o = {**DEFAULTS, **{k: v for k, v in user.items() if k in DEFAULTS}}
    for k, allowed in CHOICES.items():
        if o[k] not in allowed:
            raise SystemExit(f"{path.name}: {k} must be one of {allowed}, got {o[k]!r}")
    if not isinstance(o["coco_floor"], (int, float)) or not 0 < o["coco_floor"] < 1:
        raise SystemExit(f"{path.name}: coco_floor must be a fraction like 0.88, got {o['coco_floor']!r}")
    r = o["start_from_base_at_round"]
    if r is not None and (not isinstance(r, int) or isinstance(r, bool) or r < 1):
        raise SystemExit(f"{path.name}: start_from_base_at_round must be null or a round number >= 1, got {r!r}")
    ra = o["retro_accept_rounds"]
    if not isinstance(ra, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in ra):
        raise SystemExit(f"{path.name}: retro_accept_rounds must be a list of round numbers >= 1, got {ra!r}")
    if not isinstance(o["refuse_stale_clients"], bool):
        raise SystemExit(f"{path.name}: refuse_stale_clients must be true or false")
    o["_file"] = str(path) if path.exists() else None
    return o


def is_default(o: dict) -> bool:
    return all(o[k] == v for k, v in DEFAULTS.items())


# ---------- option 3: one round restarts from base ----------

def apply_start(p: dict, o: dict, base: Path = BASE) -> dict:
    """If this round is the configured restart round, start it from base.npz (round 0). The round keeps its
    own number (rejected/earlier rounds keep theirs; r1v2's record is never overwritten)."""
    if o["start_from_base_at_round"] is not None and p["round"] == o["start_from_base_at_round"]:
        p.update(startRound=0, startName="base", startModel=str(base), restartFromBase=True)
    return p


def apply_retro(p: dict, o: dict, rounds: list[dict], model_of, name_of) -> dict:
    """Start from the newest round that is accepted OR listed in retro_accept_rounds (model file must exist),
    if that is newer than the plan's start. Only rounds before this one count. rounds-v2.json is not changed."""
    ra = set(o["retro_accept_rounds"])
    cands = [r for r in rounds if r.get("round", 0) < p["round"] and (r.get("accepted") or r.get("round") in ra)
             and Path(model_of(r)).exists()]
    if not cands:
        return p
    best = max(cands, key=lambda r: r["round"])
    if best["round"] > p["startRound"]:
        p.update(startRound=best["round"], startName=name_of(best["round"]), startModel=str(model_of(best)),
                 retroAccepted=best["round"])
    return p


# ---------- option 2: full V2 slice + chunk k ----------

def _manifest_has(manifest: Path, path: Path) -> bool:
    return hashlib.sha256(path.read_bytes()).hexdigest() in manifest.read_text(encoding="utf-8")


def merge_full_chunk(full: Path, chunk: Path) -> dict:
    """The node's full V2 slice plus chunk k, each row keeping its own train/val/test split. Refuses id overlap."""
    a, b = np.load(full, allow_pickle=False), np.load(chunk, allow_pickle=False)
    keys = ["emb", "y", "split", "id"] + (["source"] if "source" in a.files and "source" in b.files else [])
    for z, f in ((a, full), (b, chunk)):
        missing = [k for k in ("emb", "y", "split", "id") if k not in z.files]
        if missing:
            raise ValueError(f"{f.name}: missing {missing}")
    ov = set(a["id"].tolist()) & set(b["id"].tolist())
    if ov:
        raise ValueError(f"{full.name} and {chunk.name} share {len(ov)} ids")
    return {k: np.concatenate([a[k], b[k]]) for k in keys}


def counts(m: dict) -> dict:
    return {s: np.bincount(m["y"][m["split"] == s], minlength=4).tolist() for s in ("train", "val", "test")}


def full_plus_chunk(k: int, nodes, out_dir: Path | None, chunks: Path = CHUNKS, full: Path = FULL_SLICES) -> dict:
    """{node: merged npz path} (out_dir given: written there) or {node: counts} (out_dir None: dry, no write).
    Both inputs must match their sha256 manifests."""
    res = {}
    for n in nodes:
        f, c = full / f"slice_{n}.npz", chunks / f"chunk{k}_{n}.npz"
        for src, man in ((f, full / "slices.manifest.json"), (c, chunks / "chunks.manifest.json")):
            if not src.is_file():
                raise FileNotFoundError(str(src))
            if not _manifest_has(man, src):
                raise ValueError(f"{src.name}: sha256 not in {man.name}")
        m = merge_full_chunk(f, c)
        if out_dir is None:
            res[n] = counts(m)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"full_plus_chunk{k}_{n}.npz"
        if dst.exists():
            raise FileExistsError(str(dst))
        np.savez(dst, **m)
        res[n] = dst
    return res


# ---------- stale clients (r3v2) ----------

STALE_CMD = "pgrep -af '[c]lient.py own' ; true"   # [c] keeps pgrep from matching this shell itself


def stale_clients(ssh, nodes) -> str | None:
    found = []
    for n in nodes:
        out = ssh(n, STALE_CMD, 20).strip()
        if out:
            found.append(f"Node {n}: {out.splitlines()[0][:160]}")
    return ("a client.py is already running before the round starts (it could join this round in a node's "
            "place, as in r3v2): " + " | ".join(found)) if found else None


# ---------- completeness of a finished round (r4v2: Node A power-cycled, its log and local model were lost) ----------

def completeness(states: dict, out: Path, nodes) -> list[str]:
    """Problems that make a round's record incomplete: a node with no fit record (e.g. still 'connecting'),
    update norm 0 (kept epoch 0), a missing or 0-byte local-<N>.npz, or more Flower clients than nodes
    in server.log (a stray client, as in r3v2). Empty list = complete."""
    import re
    probs = []
    for n in nodes:
        s = states.get(n) or {}
        if s.get("update_norm") is None:
            probs.append(f"Node {n}: no fit record (status {s.get('status', 'unknown')!r}); its metrics are not available")
        elif not s.get("update_norm"):
            probs.append(f"Node {n}: update norm 0 (kept epoch {s.get('kept_epoch', '?')}), no learning on this node")
        f = out / f"local-{n}.npz"
        if not f.exists():
            probs.append(f"Node {n}: local model not pulled (local-{n}.npz missing)")
        elif f.stat().st_size == 0:
            probs.append(f"Node {n}: local-{n}.npz is 0 bytes")
    log = out / "server.log"
    if log.exists():
        for step, k, m in re.findall(r"configure_(fit|evaluate): strategy sampled (\d+) clients \(out of (\d+)\)",
                                     log.read_text(errors="replace")):
            if int(m) > len(nodes) or int(k) != len(nodes):
                probs.append(f"server.log: {step} sampled {k} clients (out of {m}) with {len(nodes)} nodes (stray client?)")
    else:
        probs.append("server.log missing")
    return probs


# ---------- option 1: DEV truth gate with a COCO floor vs base ----------

def truth_dev_decision(rule: dict, truth: dict, coco_next: float | None, coco_vs_base: dict, o: dict) -> tuple[bool, str]:
    """Pure decision. rule = truthslice_eval rule dict; truth = {"ba_r1","ba","delta","p"};
    coco_vs_base = {"lost","gained","p","worse_classes"}."""
    t_ok = bool(rule.get("2_truth_ba")) and bool(rule.get("3_no_class_worse"))
    if coco_next is None:
        return False, "COCO score missing; chain stays"
    if o["coco_floor_mode"] == "point":
        f_ok = coco_next + 1e-9 >= o["coco_floor"]
        f_txt = f"COCO {100 * coco_next:.1f}% vs floor {100 * o['coco_floor']:.1f}% (base)"
    else:
        f_ok = not (coco_vs_base["p"] < 0.05 and coco_vs_base["lost"] > coco_vs_base["gained"])
        f_txt = (f"COCO {100 * coco_next:.1f}% vs base: lost {coco_vs_base['lost']} gained {coco_vs_base['gained']} "
                 f"(McNemar p={coco_vs_base['p']:.3f})")
    watch = coco_vs_base.get("worse_classes") or []
    txt = (f"DEV truth vs round 1 {100 * truth['ba_r1']:.1f}->{100 * truth['ba']:.1f} "
           f"(d {100 * truth['delta']:+.2f}, p={truth['p']:.3f}), truth class worse: "
           f"{'no' if rule.get('3_no_class_worse') else 'YES'}; {f_txt} {'ok' if f_ok else 'BELOW FLOOR'}; "
           f"COCO watch, classes significantly worse vs round 1: {', '.join(watch) if watch else 'none'}")
    return t_ok and f_ok, txt


def dev_judge(model: Path) -> dict:
    """truthslice_eval.judge on DEV, candidate vs round 1, fresh rng seed 11 = `truthslice_eval.py --split dev MODEL`
    with the candidate as the FIRST (or only) model. The cluster-bootstrap p depends on that order (the rng is
    shared across models in one call; about +-0.01 on 12-06), so a manual call that scores other models first can
    differ slightly. DEV only: TEST is never loaded."""
    sys.path.insert(0, str(BENCH))
    import truthslice_eval as T  # noqa: E402
    from bench_common import MODELS, Head, mcnemar_exact  # noqa: E402
    from score import load_bench  # noqa: E402
    r1 = Head(seed=0).load(MODELS["round1"])
    cand = Head(seed=0).load(model)
    j = T.judge(cand, r1, "dev", np.random.default_rng(11))
    X, y, _, _ = load_bench("coco600", "dev")
    ok_b, ok_c = Head(seed=0).load(MODELS["base"]).predict(X) == y, cand.predict(X) == y
    lost, gained = int((ok_b & ~ok_c).sum()), int((~ok_b & ok_c).sum())
    j["coco_vs_base"] = {"lost": lost, "gained": gained, "p": mcnemar_exact(lost, gained),
                         "worse_classes": [k for k, v in j["coco600"]["classes"].items() if v["worse"]]}
    return j


def truth_dev_gate(model: Path, coco_next: float | None, o: dict, judge=dev_judge) -> tuple[bool, str, dict]:
    try:
        j = judge(model)
    except Exception as exc:  # noqa: BLE001  fail closed
        return False, f"DEV truth judge failed ({exc}); chain stays", {}
    t = j["truth_pooled"]
    truth = {"ba_r1": t["ba_r1"], "ba": t["ba"], "delta": t["cluster"]["delta_ba"], "p": t["cluster"]["p_cluster"]}
    ok, txt = truth_dev_decision(j["rule"], truth, coco_next, j["coco_vs_base"], o)
    extra = {"gate_mode": "truth_dev", "coco_floor_mode": o["coco_floor_mode"], "coco_floor": o["coco_floor"],
             "dev_truth": truth, "dev_rule_1_3": j["rule"], "coco_vs_base": j["coco_vs_base"]}
    return ok, txt, {"judge": j, "extra": extra}


def describe(o: dict) -> str:
    if is_default(o):
        return "default (no options): COCO gate vs previous V2 round, chunk k only, start from chain head"
    return json.dumps({k: o[k] for k in DEFAULTS}, separators=(", ", ": "))
