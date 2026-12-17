"""V2 chain runner (Gio, 2026-12-05): a second federated chain that starts from base.npz
and trains on the truth slices, kept apart from the main chain.

What is separate from the main chain (live_runner.py):
  - history:     09 Data/fl-own/live/V2 chain/rounds-v2.json (never live/rounds.json)
  - PC folders:  live/V2 chain/V2 chain r<N>v2 run-<id>/  and  live/V2 chain/V2 chain slices <id>/
  - round names: r1v2, r2v2, ...; round 0 = saved/round1-fedavg-distill10/base.npz
  - gate:        COCO balanced accuracy vs the chain's own previous accepted round (base for r1v2)
  - node files:  ~/argus-fl/data-v2chain, ~/argus-fl/runs/v2chain/, ~/argus-fl/models/v2chain/,
                 ~/argus-fl/results/v2chain/
What it never touches: the nodes' current-global.npz (stays round 11), ~/argus-fl/data,
the main chain's rounds.json and run folders, the saved round 1 model, the console
(no status posts, no round_sync history).

Usage (from fl_own):
  python v2_chain_runner.py plan --recipe "--epochs 30 --beta 10 --train-layers output ..."
  python v2_chain_runner.py stage --slice A=<a.npz> --slice B=<b.npz> --slice C=<c.npz> [--dry-run]
  python v2_chain_runner.py run --recipe "<client flags>" [--dry-run]
`plan` and `--dry-run` make no SSH call and write nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_runner as L  # noqa: E402  (shared config, ssh, client_state, coco_score)
from argus_paths import FL_OWN, ROUND1  # noqa: E402

V2_DIR = FL_OWN / "live" / "V2 chain"
ROUNDS_FILE = V2_DIR / "rounds-v2.json"
BASE = ROUND1 / "base.npz"
BASE_SHA256 = "3a8ba78ba266de6e46a9176b15fec71c076916fa033f88fd4868bc5f2442255c"
NODE_DATA = "~/argus-fl/data-v2chain"
NODE_RUNS = "~/argus-fl/runs/v2chain"
NODE_MODELS = "argus-fl/models/v2chain"          # scp target, relative to the node home
NODE_RESULTS = "~/argus-fl/results/v2chain"
ROUND_TIMEOUT_S = 900
POLL_S = 3
# client.py flags a recipe may set. There is no learning-rate flag (lr is fixed in common.py).
RECIPE_FLAGS = {"--epochs", "--beta", "--train-layers", "--cap-ratio", "--prox-mu", "--replay",
                "--fallback-epochs", "--no-static", "--seed"}
VALUELESS_FLAGS = {"--no-static"}


def name(rnd: int) -> str:
    return "base" if rnd == 0 else f"r{rnd}v2"


# ---------- chain history (rounds-v2.json) ----------

def read_rounds() -> list[dict]:
    return json.loads(ROUNDS_FILE.read_text(encoding="utf-8")) if ROUNDS_FILE.exists() else []


def round_model(r: dict) -> Path:
    return Path(r["dir"]) / "global-final.npz"


def head() -> tuple[int, Path]:
    """(round, model) of the newest accepted V2 round; (0, base.npz) before any."""
    ok = [r for r in read_rounds() if r.get("accepted") and round_model(r).exists()]
    if not ok:
        return 0, BASE
    best = max(ok, key=lambda r: r["round"])
    return best["round"], round_model(best)


def next_round() -> int:
    """Rejected rounds keep their number, as in the main chain."""
    return max([head()[0], *[r["round"] for r in read_rounds()]]) + 1


def gate(prev: float | None, new: float | None, prev_rnd: int, rnd: int) -> tuple[bool, str]:
    p, n = name(prev_rnd), name(rnd)
    if prev is None or new is None:
        return False, f"COCO score missing ({p}: {prev}, {n}: {new}); chain stays on {p}"
    if new + 1e-9 >= prev:
        return True, f"COCO balanced accuracy {100 * new:.1f}% vs {100 * prev:.1f}% for {p}: did not drop, {n} accepted"
    return False, f"COCO balanced accuracy {100 * new:.1f}% < {100 * prev:.1f}% for {p}: rejected, chain stays on {p}"


def record(rnd: int, run_id: str, out: Path, prev_rnd: int, prev_model: Path, recipe: str,
           accepted: bool, reason: str, coco: dict) -> None:
    rounds = [r for r in read_rounds() if r.get("round") != rnd]
    rounds.append({"round": rnd, "name": name(rnd), "runId": run_id, "dir": str(out),
                   "startedFrom": str(prev_model), "startRound": prev_rnd, "startName": name(prev_rnd),
                   "recipe": recipe, "dataDir": NODE_DATA, "finished": time.strftime("%Y-%m-%d %H:%M"),
                   "accepted": accepted, "gate": reason, "coco": coco})
    V2_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ROUNDS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sorted(rounds, key=lambda r: r["round"]), indent=1), encoding="utf-8")
    tmp.replace(ROUNDS_FILE)


# ---------- recipe ----------

def parse_recipe(recipe: str) -> list[str]:
    """Split and check the client flags; refuse anything client.py would not take."""
    toks = shlex.split(recipe)
    i = 0
    while i < len(toks):
        flag = toks[i]
        if flag not in RECIPE_FLAGS:
            raise ValueError(f"recipe flag {flag!r} is not allowed (allowed: {sorted(RECIPE_FLAGS)})")
        if flag in VALUELESS_FLAGS:
            i += 1
            continue
        if i + 1 >= len(toks) or toks[i + 1].startswith("--"):
            raise ValueError(f"recipe flag {flag} needs a value")
        i += 2
    if "--epochs" not in toks or "--beta" not in toks:
        raise ValueError("recipe must set --epochs and --beta explicitly")
    return toks


# ---------- staging the slices ----------

def slice_to_own(src: Path, node: str, out: Path) -> dict:
    """argus-6f's truth slice npz -> own.npz that client.py and evaluate.py read unchanged
    (same conversion as round 11)."""
    import numpy as np
    z = np.load(src, allow_pickle=False)
    emb = z["emb"].astype(np.float32)
    y = z["y"].astype(np.int64)
    split = z["split"].astype("<U5")
    if emb.shape != (len(y), 576) or not set(np.unique(split)) <= {"train", "val", "test"} or y.min() < 0 or y.max() > 3:
        raise ValueError(f"{src}: not a valid slice (emb {emb.shape}, labels {y.min()}..{y.max()})")
    ids = z["id"].astype("<U64") if "id" in z.files else np.array([f"truth-{node}-{i:06d}" for i in range(len(y))])
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{src}: ids not unique")
    h = np.array([int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) for i in ids], np.float64)
    t = 1.7e9 + h
    own = {"emb": emb, "yolo": y, "conf": np.ones(len(y), np.float32), "t": t,
           "track": np.array(["truth"] * len(y), "<U5"), "id": ids,
           "block": np.array([f"{node}-{int(x // 600)}" for x in t]), "box": np.full((len(y), 4), np.nan, np.float32),
           "split": split}
    if "source" in z.files:
        own["source"] = z["source"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "own.npz", **own)
    return {s: np.bincount(y[split == s], minlength=4).tolist() for s in ("train", "val", "test")}


def stage(slices: dict[str, Path], dry: bool) -> int:
    """Convert each node's slice on the PC, then put it in ~/argus-fl/data-v2chain with a
    copy of the node's own coco.npz. An existing data-v2chain is renamed, never deleted."""
    missing = set(L.NODES) - set(slices)
    if missing:
        print("missing --slice for node(s):", ", ".join(sorted(missing)))
        return 2
    sid = time.strftime("%Y%m%d%H%M")
    local = V2_DIR / f"V2 chain slices {sid}"
    for n, src in slices.items():
        if not src.is_file():
            print(f"Node {n}: slice {src} not found")
            return 2
    for n, src in sorted(slices.items()):
        cmd = (f"if [ -e {NODE_DATA} ]; then mv {NODE_DATA} {NODE_DATA}.bak-{sid}; fi && mkdir -p {NODE_DATA} "
               f"&& cp -p ~/argus-fl/data/coco.npz {NODE_DATA}/coco.npz && echo ok")
        if dry:
            print(f"[dry] Node {n}: convert {src} -> {local / n / 'own.npz'}")
            print(f"[dry] Node {n}: ssh: {cmd}")
            print(f"[dry] Node {n}: scp own.npz -> {NODE_DATA}/own.npz, then sha256 check")
            continue
        counts = slice_to_own(src, n, local / n)
        sha = hashlib.sha256((local / n / "own.npz").read_bytes()).hexdigest()
        L.ssh(n, cmd, 60)
        subprocess.run(["scp", "-q", "-i", L.KEY, str(local / n / "own.npz"),
                        f"{L.NODES[n]}:{NODE_DATA.replace('~/', '')}/own.npz"], check=True, timeout=120)
        remote = L.ssh(n, f"sha256sum {NODE_DATA}/own.npz", 30).split()[0]
        if remote != sha:
            print(f"Node {n}: own.npz sha mismatch after copy ({remote[:8]} vs {sha[:8]}); stopping")
            return 1
        print(f"Node {n}: staged {sha[:8]} train/val/test per class {counts}")
    return 0


# ---------- the round ----------

def preflight(base_sha: str) -> str | None:
    """Every node reachable, has the staged slice and coco.npz, and its base.npz is ours."""
    for n in L.NODES:
        try:
            out = L.ssh(n, f"test -f {NODE_DATA}/own.npz && test -f {NODE_DATA}/coco.npz "
                           f"&& sha256sum ~/argus-fl/models/base.npz", 20)
        except Exception as exc:
            return f"Node {n} unreachable or slice not staged in {NODE_DATA}: {exc}"
        if out.split()[0] != base_sha:
            return f"Node {n}: ~/argus-fl/models/base.npz is not the saved base.npz ({out.split()[0][:8]})"
    if not L.port_free():
        return f"Port {L.FLOWER_PORT} on the PC is already in use (another round running?)"
    return None


def plan(recipe: list[str], run_id: str) -> dict:
    prev_rnd, prev_model = head()
    rnd = next_round()
    return {"round": rnd, "name": name(rnd), "startRound": prev_rnd, "startName": name(prev_rnd),
            "startModel": str(prev_model), "out": str(V2_DIR / f"V2 chain {name(rnd)} run-{run_id}"),
            "nodeRundir": f"{NODE_RUNS}/{name(rnd)}-{run_id}", "nodeData": NODE_DATA,
            "nodeResults": f"{NODE_RESULTS}/{name(rnd)}.json", "recipe": " ".join(recipe),
            "rounds_file": str(ROUNDS_FILE)}


def stop_clients(nodes: list[str], run_id: str) -> None:
    for m in nodes:
        try:
            L.ssh(m, f"pkill -f 'client.py own {m} .*v2chain/.*-{run_id}'; true", 15)
        except Exception as exc:
            print(f"could not stop the client on Node {m}: {exc}")


def train(p: dict, out: Path, run_id: str) -> str | None:
    """Flower server on the PC from the chain head, one client per node on the slice."""
    log = open(out / "server.log", "w", encoding="utf-8")
    server = subprocess.Popen([L.VPY, str(L.REPO / "fl_own" / "server.py"), "--aggregation", "fedavg", "--init",
                               p["startModel"], "--rounds", "1", "--out", str(out),
                               "--address", f"0.0.0.0:{L.FLOWER_PORT}"],
                              cwd=str(L.REPO), stdout=log, stderr=subprocess.STDOUT)
    time.sleep(4)
    if server.poll() is not None:
        return "Flower server exited at start: " + (out / "server.log").read_text(errors="replace")[-300:]
    rundir = p["nodeRundir"]
    launch = (f"cd ~/argus && mkdir -p {rundir} && (PYTHONPATH=$HOME/argus setsid nohup .venv/bin/python "
              f"~/argus-fl/code/client.py own {{n}} {NODE_DATA} {rundir} --address {L.FLOWER} "
              f"{p['recipe']} > {rundir}/client.out 2>&1 < /dev/null &) && echo started")
    started: list[str] = []
    for n in L.NODES:
        try:
            L.ssh(n, launch.format(n=n), 45)
            started.append(n)
        except Exception as exc:
            server.kill()
            stop_clients(started, run_id)
            return f"could not start the client on Node {n}: {exc}"
    t0 = time.time()
    while server.poll() is None:
        if time.time() - t0 > ROUND_TIMEOUT_S:
            server.kill()
            stop_clients(started, run_id)
            return f"round did not finish in {ROUND_TIMEOUT_S // 60} minutes; server stopped"
        time.sleep(POLL_S)
    log.close()
    states = {n: L.client_state(n, rundir) for n in L.NODES}
    (out / "clients.json").write_text(json.dumps(states, indent=1), encoding="utf-8")
    if not (out / "global-final.npz").exists():
        return "round ended without a new global model; see server.log"
    return None


def score(p: dict, out: Path) -> tuple[dict | None, str | None]:
    """evaluate.py on each node's slice test split and COCO: base, the chain head, the new round."""
    pk, nk = p["startName"], p["name"]
    sends = [(Path(p["startModel"]), pk)] if pk != "base" else []
    sends.append((out / "global-final.npz", nk))
    keys = "base=$HOME/argus-fl/models/base.npz " + " ".join(
        f"{k}=$HOME/{NODE_MODELS}/{k}.npz" for _, k in sends)
    results = {}
    for n in L.NODES:
        try:
            L.ssh(n, f"mkdir -p ~/{NODE_MODELS} {NODE_RESULTS}", 15)
            for src, k in sends:
                subprocess.run(["scp", "-q", "-i", L.KEY, str(src), f"{L.NODES[n]}:{NODE_MODELS}/{k}.npz"],
                               check=True, timeout=60)
            L.ssh(n, f"cd ~/argus && PYTHONPATH=$HOME/argus nice -n 10 .venv/bin/python ~/argus-fl/code/evaluate.py "
                     f"{NODE_DATA} {p['nodeResults']} {keys} > /dev/null", 900)
            full = json.loads(L.ssh(n, f"cat {p['nodeResults']}", 30))
        except Exception as exc:
            return None, f"scoring failed on Node {n}: {exc}"
        (out / f"results-{n}.json").write_text(json.dumps(full["results"]), encoding="utf-8")
        (out / f"eval-{n}.json").write_text(json.dumps(L.eval_extras(full)), encoding="utf-8")
        results[n] = full["results"]
    return results, None


def pull_locals(p: dict, out: Path) -> None:
    for n in L.NODES:
        r = subprocess.run(["scp", "-q", "-i", L.KEY, f"{L.NODES[n]}:{p['nodeRundir'].replace('~/', '')}/local-r1.npz",
                            str(out / f"local-{n}.npz")], timeout=60)
        print(f"Node {n}: local model", "pulled" if r.returncode == 0 else "MISSING")


def run(recipe: list[str], dry: bool) -> int:
    run_id = time.strftime("%Y%m%d%H%M")
    p = plan(recipe, run_id)
    print(json.dumps(p, indent=1))
    if dry:
        print("[dry] no SSH, no server, nothing written")
        return 0
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_SHA256:
        print(f"{BASE} changed (sha mismatch); stopping")
        return 1
    err = preflight(BASE_SHA256)
    if err:
        print("preflight:", err)
        return 1
    out = Path(p["out"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    err = train(p, out, run_id)
    if err:
        print("train:", err)
        return 1
    results, err = score(p, out)
    if err:
        print("score:", err)
        return 1
    coco = {"prev": L.coco_score(results, p["startName"]), "next": L.coco_score(results, p["name"])}
    accepted, reason = gate(coco["prev"], coco["next"], p["startRound"], p["round"])
    record(p["round"], run_id, out, p["startRound"], Path(p["startModel"]), p["recipe"], accepted, reason, coco)
    pull_locals(p, out)
    print(f"{p['name']}: {reason}")
    print("current-global.npz on the nodes NOT changed (stays the main chain's round 11)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--recipe", required=True)
    a = sub.add_parser("stage")
    a.add_argument("--slice", action="append", default=[], metavar="NODE=PATH")
    a.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("run")
    a.add_argument("--recipe", required=True)
    a.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "stage":
        slices = {}
        for s in args.slice:
            node, _, path = s.partition("=")
            if node not in L.NODES or not path:
                ap.error(f"bad --slice {s!r} (want A=path, B=path, C=path)")
            slices[node] = Path(path)
        return stage(slices, args.dry_run)
    try:
        recipe = parse_recipe(args.recipe)
    except ValueError as exc:
        ap.error(str(exc))
    if args.cmd == "plan":
        print(json.dumps(plan(recipe, "<id>"), indent=1))
        return 0
    return run(recipe, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
