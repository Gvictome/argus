"""V2 chain live runner (laptop, Chipotle day 2026-12-06): Gio's flow, same as the main runner.

  1. Gio starts this runner (Documents\\ARGUS\\3 - START RUNNER V2.cmd).
  2. Gio clicks "Start round" on the console's Federated page.
  3. This runner stages chunk k (k = the next V2 round) on A, B, C, trains the V2 round
     from the chain head (base for r1v2) with the pre-registered recipe, scores, gates on
     COCO, records rounds-v2.json, and posts every phase and the result to the console,
     so the Federated page shows it like any other round.

Everything that touches the nodes and the chain comes from v2_chain_runner.py (unchanged):
~/argus-fl/data-v2chain, runs/v2chain, results/v2chain, rounds-v2.json. The main chain,
rounds.json and the nodes' current-global.npz are never touched. No round_sync.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_runner as L  # noqa: E402  (console api/post, ssh, client_state, coco_score)
import v2_chain_runner as V  # noqa: E402
import v2_options as O  # noqa: E402  (optional amendment switches; no v2_options.json = original behaviour)
from round_report import verdict  # noqa: E402
from argus_paths import FL_OWN  # noqa: E402

RECIPE = "--epochs 30 --beta 1 --train-layers all"          # pre-registered; do not change
CHUNKS = FL_OWN / "benchmarks" / "data" / "slices-v2chain-hourly"
# The console keeps one history keyed by round number; V2 rounds are shown as 100 + k
# (r1v2 = round 101) so they never overwrite the main chain's rounds 1..N.
CONSOLE_OFFSET = 100
LABEL = {"coco": "COCO photos (truth)", "own": "truth slice test split", "human": "human labels (truth)"}

_ssh_plain = L.ssh


def ssh_retry(node: str, cmd: str, timeout: int = 30, tries: int = 3) -> str:
    """The hotspot drops packets for a few seconds at a time: retry pure connection failures."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            return _ssh_plain(node, cmd, timeout)
        except Exception as exc:  # noqa: BLE001
            last = exc
            msg = str(exc)
            if not any(s in msg for s in ("timed out", "Connection", "No route", "ssh failed", "Timeout")):
                raise
            print(f"ssh Node {node} attempt {attempt + 1}/{tries}: {msg[-120:]}", flush=True)
            time.sleep(3)
    raise RuntimeError(str(last))


L.ssh = ssh_retry  # v2_chain_runner calls L.ssh, so it gets the retries too


def chunk_paths(k: int) -> dict[str, Path]:
    return {n: CHUNKS / f"chunk{k}_{n}.npz" for n in L.NODES}


def rows_for_console(results: dict, pk: str, nk: str, prev_rnd: int, rnd: int) -> tuple[list, list]:
    rows, summary = [], []
    m = {"green": "up", "red": "down", "gray": "same"}
    for n, res in results.items():
        for t in res["base"]:
            b, o, w = res["base"][t], res[pk][t], res[nk][t]
            vb, tb = verdict(b, w)
            vp, tp = verdict(o, w)
            rows.append({"node": n, "test": t, "label": LABEL.get(t, t), "base": b["balanced_accuracy"],
                         "prev": o["balanced_accuracy"], "next": w["balanced_accuracy"],
                         "prev_round": CONSOLE_OFFSET + prev_rnd, "next_round": CONSOLE_OFFSET + rnd,
                         "vs_base": tb, "vs_prev": tp, "verdict_base": m[vb], "verdict_prev": m[vp]})
    for n in results:
        mine = [r for r in rows if r["node"] == n]
        ups = [r["label"] for r in mine if r["verdict_prev"] == "up"]
        downs = [r["label"] for r in mine if r["verdict_prev"] == "down"]
        summary.append(f"Node {n}: " + (f"better than {pk} on " + ", ".join(ups) if ups else f"no real change vs {pk}")
                       + ("; worse on " + ", ".join(downs) if downs else ""))
    return rows, summary


class Beat:
    """Keeps the console's runnerSeen fresh for the whole round. The console marks the runner
    offline after 25 s without a post; staging and scoring run long ssh/scp calls, so a side
    thread posts a light heartbeat every 8 s, and node client states only while training."""

    def __init__(self, rnd: int) -> None:
        self.rnd, self.phase, self.message, self.rundir, self.out = rnd, "waiting", "", "", None
        self.stop = threading.Event()
        self.th = threading.Thread(target=self.loop, daemon=True)

    def set(self, phase: str, message: str = "", rundir: str = "", out: Path | None = None) -> None:
        self.phase, self.message = phase, message
        if rundir:
            self.rundir = rundir
        if out is not None:
            self.out = out
        L.post(phase=phase, message=message, server={"status": phase, "round": CONSOLE_OFFSET + self.rnd})

    def end(self, **final) -> None:
        """Stop the heartbeat, THEN post the final state (done / error). Before 12-06 a heartbeat whose slow
        L.disk() ssh was still running when the round ended could post phase "scoring" after "done"/"error",
        so the console stayed stuck in an active phase and Start round stayed blocked (r4v2, round 104)."""
        self.stop.set()
        self.th.join(timeout=60)
        L.post(**final)
        if self.th.is_alive():          # still inside L.disk() after 60 s: it will not post (stop checked), but
            self.th.join(timeout=60)    # wait once more and repeat the final state to be safe
            L.post(**final)

    def loop(self) -> None:
        while not self.stop.wait(8):
            try:
                if self.phase in ("training",) and self.rundir:
                    nodes = {n: L.client_state(n, self.rundir) for n in L.NODES}
                    phase = "aggregating" if all(v.get("sent") for v in nodes.values()) else (
                        "training" if any(v.get("train") for v in nodes.values()) else "waiting")
                    tail = []
                    if self.out is not None and (self.out / "server.log").exists():
                        tail = (self.out / "server.log").read_text(errors="replace").splitlines()[-12:]
                    d = L.disk()
                    if self.stop.is_set():      # the round ended while L.disk() ran: never post over done/error
                        break
                    L.post(phase=phase, nodes=nodes, server={"status": "running", "round": CONSOLE_OFFSET + self.rnd,
                                                             "log": tail}, disk=d)
                else:
                    d = L.disk()
                    if self.stop.is_set():
                        break
                    L.post(phase=self.phase, message=self.message, disk=d)
            except Exception as exc:  # noqa: BLE001
                print("heartbeat:", exc, flush=True)


def scoring_error(nk: str, err: str | None) -> str:
    """V.score's "scoring failed on Node X: ..." -> "V2 round rNv2: scoring incomplete: Node X (...)"."""
    m = re.match(r"scoring failed on Node (\w+): (.*)", err or "", re.S)
    if m:
        return f"V2 round {nk}: scoring incomplete: Node {m.group(1)} ({m.group(2).strip()[:200]})"
    return f"V2 round {nk}: scoring incomplete: {err or 'no results'}"


def run_v2_round(run_id: str) -> None:
    recipe = V.parse_recipe(RECIPE)
    opts = O.load()
    p = O.apply_start(O.apply_retro(V.plan(recipe, run_id), opts, V.read_rounds(), V.round_model, V.name), opts)
    rnd, pk, nk = p["round"], p["startName"], p["name"]
    k = rnd
    slices = chunk_paths(k)
    missing = [str(s) for s in slices.values() if not s.is_file()]
    if missing:
        return L.post(phase="error", error=f"V2 round {nk}: chunk {k} missing on the laptop: {missing[0]}")
    print(f"{nk}: options: {O.describe(opts)}", flush=True)
    if opts["data"] == "full_plus_chunk":
        try:
            slices = O.full_plus_chunk(k, L.NODES, V.V2_DIR / f"V2 chain merged {nk} {run_id}")
        except Exception as exc:  # noqa: BLE001
            return L.post(phase="error", error=f"V2 round {nk}: building full V2 slice + chunk {k} failed: {exc}")
    beat = Beat(rnd)
    beat.th.start()
    t0 = time.time()
    try:
        beat.set("waiting", f"V2 chain {nk}: staging chunk {k} (truth labels) on Node A, B, C")
        print(f"{nk}: staging chunk {k}", flush=True)
        if V.stage(slices, dry=False) != 0:
            return beat.end(phase="error", error=f"V2 round {nk}: staging chunk {k} failed; see the runner window")
        if hashlib.sha256(V.BASE.read_bytes()).hexdigest() != V.BASE_SHA256:
            return beat.end(phase="error", error="base.npz on the laptop changed (sha mismatch); stopping")
        beat.set("waiting", f"V2 chain {nk}: preflight (slice + coco.npz + base.npz on every node)")
        err = V.preflight(V.BASE_SHA256)
        if not err and opts["refuse_stale_clients"]:
            err = O.stale_clients(L.ssh, L.NODES)
        if err:
            return beat.end(phase="error", error=f"V2 preflight: {err}")
        out = Path(p["out"])
        out.mkdir(parents=True, exist_ok=False)
        (out / "plan.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
        (out / "v2-options.json").write_text(json.dumps(opts, indent=1), encoding="utf-8")
        beat.set("training", f"V2 chain {nk} (chunk {k}): Flower server on the laptop ({L.FLOWER}), "
                             f"starting from {pk}, recipe {RECIPE}; node clients training", p["nodeRundir"], out)
        err = V.train(p, out, run_id)
        if err:
            return beat.end(phase="error", error=f"V2 round {nk}: {err}")
        nodes = {n: L.client_state(n, p["nodeRundir"]) for n in L.NODES}
        beat.set("scoring", f"New V2 global received. Scoring base, {pk} and {nk} on every node "
                            f"(truth slice test split + COCO); takes a few minutes")
        L.post(phase="scoring", nodes=nodes, server={"status": "finished", "round": CONSOLE_OFFSET + rnd,
                                                     "log": (out / "server.log").read_text(errors="replace").splitlines()[-12:]})
        results, err = V.score(p, out)
        if err or results is None:
            msg = scoring_error(nk, err)
            print(msg, flush=True)
            return beat.end(phase="error", error=msg, message=msg)
        coco = {"prev": L.coco_score(results, pk), "next": L.coco_score(results, nk)}
        if opts["gate"] == "truth_dev":
            beat.set("scoring", f"V2 chain {nk}: DEV truth judge vs round 1 on the laptop (gate option 1)")
            accepted, reason, dj = O.truth_dev_gate(out / "global-final.npz", coco["next"], opts)
            coco.update(dj.get("extra", {}), base=L.coco_score(results, "base"))
            if dj.get("judge") is not None:
                (out / "dev-judge.json").write_text(json.dumps(dj["judge"], indent=1, default=float), encoding="utf-8")
            reason = (f"{nk} accepted: " if accepted else f"{nk} rejected, chain stays on {V.name(V.head()[0])}: ") + reason
        else:
            accepted, reason = V.gate(coco["prev"], coco["next"], p["startRound"], rnd)
        try:  # pulled BEFORE the record so a missing/0-byte local model is in the record (r4v2, 12-06)
            V.pull_locals(p, out)
        except Exception as exc:  # noqa: BLE001
            print("pull_locals:", exc, flush=True)
        # Completeness check (warn loudly, never silent; it does not change the gate decision):
        # a node with no fit record, update norm 0, a missing/0-byte local model, or a stray client in server.log.
        problems = O.completeness(nodes, out, L.NODES)
        if problems:
            coco["incomplete"] = problems
            reason += " | WARNING INCOMPLETE ROUND, verify before use: " + "; ".join(problems)
            (out / "incomplete.json").write_text(json.dumps(problems, indent=1), encoding="utf-8")
            print("\n" + "!" * 70 + f"\n{nk} INCOMPLETE:\n  " + "\n  ".join(problems) + "\n" + "!" * 70, flush=True)
        V.record(rnd, run_id, out, p["startRound"], Path(p["startModel"]), p["recipe"], accepted, reason, coco)
        rows, summary = rows_for_console(results, pk, nk, p["startRound"], rnd)
        summary.insert(0, ("Accepted: " if accepted else "Rejected: ") + reason
                       + ". V2 chain only; the nodes' current-global is unchanged. Next: DEV judge (truthslice_eval.py --split dev).")
        print(f"{nk}: {reason}", flush=True)
    except Exception as exc:  # noqa: BLE001  any crash ends the round as "error", never a stuck active phase
        traceback.print_exc()
        return beat.end(phase="error", error=f"V2 round {nk}: runner error: {exc}")
    finally:
        beat.stop.set()
    beat.end(phase="done", message=f"V2 round {nk} (chunk {k}; shown as round {CONSOLE_OFFSET + rnd}) finished in "
                                 f"{int(time.time() - t0)} s. " + ("Accepted" if accepted else "Rejected")
                                 + (" by the DEV truth gate (option 1)" if opts["gate"] == "truth_dev" else " by the COCO gate")
                                 + f": {reason}",
           results={"rows": rows, "summary": summary, "saved": str(out), "round": CONSOLE_OFFSET + rnd,
                    "prevRound": CONSOLE_OFFSET + p["startRound"], "v2Round": rnd,
                    "accepted": accepted, "gate": reason, "coco": coco, "chain": "v2", "name": nk, "chunk": k,
                    "recipe": p["recipe"], "options": O.describe(opts)})


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--plan" in argv:  # dry run: no SSH, no console, writes nothing
        opts = O.load()
        p = O.apply_start(O.apply_retro(V.plan(V.parse_recipe(RECIPE), "<id>"), opts, V.read_rounds(), V.round_model, V.name), opts)
        p["chunk"] = {n: str(s) for n, s in chunk_paths(p["round"]).items()}
        p["chunk_present"] = all(s.is_file() for s in chunk_paths(p["round"]).values())
        p["options"] = {k: opts[k] for k in O.DEFAULTS} | {"file": opts["_file"]}
        p["gate"] = (f"truth_dev: DEV truth rule vs round 1 + COCO floor ({opts['coco_floor_mode']}"
                     + (f", {opts['coco_floor']}" if opts["coco_floor_mode"] == "point" else ", McNemar vs base")
                     + ")") if opts["gate"] == "truth_dev" else f"coco_prev: COCO >= {p['startName']}"
        if opts["data"] == "full_plus_chunk":
            p["data"] = {"mode": "full V2 slice + chunk %d" % p["round"],
                         "train/val/test per class": O.full_plus_chunk(p["round"], L.NODES, None)}
        else:
            p["data"] = {"mode": "chunk %d only" % p["round"]}
        print(json.dumps(p, indent=1))
        return 0
    print("ARGUS V2 chain runner: polling", L.CONSOLE, "| recipe:", RECIPE, "| chunks:", CHUNKS, flush=True)
    print("Click Start round on the Federated page; this runner stages chunk k and runs V2 round k.", flush=True)
    last_disk = 0.0
    while True:
        try:
            cmd = L.api("GET")
            if cmd.get("start"):
                print("start requested, run", cmd.get("runId"), flush=True)
                try:
                    run_v2_round(cmd["runId"])
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    L.post(phase="error", error=f"V2 runner error: {exc}")
                print("round finished", flush=True)
            elif time.time() - last_disk > 15:
                L.post(disk=L.disk())
                last_disk = time.time()
        except Exception as exc:  # noqa: BLE001
            print("console unreachable:", exc, flush=True)
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main())
