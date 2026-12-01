"""PC-side runner for live federated rounds started from the console (Gio, 2026-11-29).

    python fl_own/live_runner.py        (Start-Runner.cmd runs it)

Outgoing connections only: it polls the console (http://10.0.0.139:3004
/api/fl/live/runner, shared token from C:\\Users\\colab\\ARGUS\\round2\\runner-token.txt)
and SSHes to the nodes. When an admin presses "Start round 2" on the Federated
page it runs the REAL round: the Flower server on this PC (weighted FedAvg,
starting from the saved round 1) and the Flower clients on Nodes A, B and C
(training on their own events), posting progress, disk use and results back.
One round at a time; a node or port problem stops the run with a clear error.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from round_report import verdict  # noqa: E402

# Network addresses (and optional paths) live in live_runner.config.json next to this
# file, so a new site (e.g. FAU) only means editing that file. Missing keys fall back
# to these home defaults, so with no config file the runner behaves exactly as before.
CONFIG_FILE = HERE / "live_runner.config.json"
DEFAULTS = {
    "console_url": "http://10.0.0.139:3004/api/fl/live/runner",
    "flower_server": "10.0.0.99:8080",
    "nodes": {"A": "admin@10.0.0.140", "B": "admin@10.0.0.128", "C": "argus3@10.0.0.139"},
    "token_file": r"C:\Users\colab\ARGUS\round2\runner-token.txt",
    "ssh_key": r"C:\Users\colab\.ssh\id_ed25519_argus",
    "server_python": r"C:\Users\colab\ARGUS\fl-server-venv\Scripts\python.exe",
    "start_model": r"C:\Users\colab\ARGUS\fl-own\saved\round1-fedavg-distill10\global.npz",
    "live_dir": r"C:\Users\colab\ARGUS\fl-own\live",
}


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Home defaults overlaid with the JSON config (if present); fails fast on bad values."""
    user = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    unknown = set(user) - set(DEFAULTS) - {"_comment"}
    if unknown:
        raise SystemExit(f"{path.name}: unknown keys {sorted(unknown)}")
    cfg = {**DEFAULTS, **{k: v for k, v in user.items() if k in DEFAULTS}}
    host, _, port = str(cfg["flower_server"]).rpartition(":")
    if not host or not port.isdigit():
        raise SystemExit(f"{path.name}: flower_server must be host:port, got {cfg['flower_server']!r}")
    nodes = cfg["nodes"]
    if not isinstance(nodes, dict) or not nodes or not all(isinstance(v, str) and "@" in v for v in nodes.values()):
        raise SystemExit(f"{path.name}: nodes must map a name to user@host, got {nodes!r}")
    return cfg


CFG = load_config()
CONSOLE = CFG["console_url"]
FLOWER = CFG["flower_server"]                       # what the node clients connect to
FLOWER_PORT = int(FLOWER.rpartition(":")[2])        # the PC server listens on 0.0.0.0:<this>
NODES = dict(CFG["nodes"])
TOKEN = Path(CFG["token_file"]).read_text().strip()
KEY = CFG["ssh_key"]
VPY = CFG["server_python"]
START_MODEL = Path(CFG["start_model"])
LIVE = Path(CFG["live_dir"])
LABEL = {"coco": "COCO photos (truth)", "own": "own camera (agreement with YOLO)", "human": "human labels (truth)"}
# Class-drift fix (night of 2026-11-30): output layer only, balanced early stopping (in common.py),
# fixed objects dropped via own_static.npz (mark_static.py). COCO rehearsal stays OFF
# (--replay 0) until Gio decides; FedProx off (the frozen hidden layer already bounds drift).
CLIENT_FIX_ARGS = "--train-layers output --prox-mu 0 --replay 0"


def api(method: str, body=None):
    req = urllib.request.Request(CONSOLE, method=method, headers={"Authorization": f"Bearer {TOKEN}",
                                                                  "Content-Type": "application/json"},
                                 data=json.dumps(body).encode() if body is not None else None)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read() or b"{}")


def post(**patch):
    try:
        api("POST", patch)
    except Exception as exc:
        print("post failed:", exc, flush=True)


def ssh(node: str, cmd: str, timeout: int = 30) -> str:
    r = subprocess.run(["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", NODES[node], cmd],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"Node {node}: {(r.stderr or r.stdout).strip()[-200:] or 'ssh failed'}")
    return r.stdout


def disk() -> dict:
    out = {}
    for n in NODES:
        try:
            line = ssh(n, "df -h / | tail -1; du -sh ~/argus/media 2>/dev/null | cut -f1; "
                          "curl -s -m 3 localhost:8000/api/node/streaming", 15).splitlines()
            f = line[0].split()
            out[n] = {"used": f[4], "free": f[3], "clips": line[1] if len(line) > 1 else "?",
                      "streaming": "on" if '"enabled":true' in (line[2] if len(line) > 2 else "") else "off"}
        except Exception:
            out[n] = {"used": "unreachable", "free": "?"}
    return out


def port_free(port: int = FLOWER_PORT) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def client_state(node: str, rundir: str) -> dict:
    try:
        lines = ssh(node, f"cat {rundir}/client.jsonl 2>/dev/null; true", 15).splitlines()
    except Exception as exc:
        return {"status": f"unreachable ({exc})"}
    st = {"status": "connecting"}
    for ln in lines:
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if d["kind"] == "ready":
            st.update(status="connected, training", train=d["train"], per_class=d.get("train_per_class"))
        elif d["kind"] == "fit":
            st.update(status="weights sent", val_loss=d["val_loss"], update_norm=d["update_norm"], sent=True)
        elif d["kind"] == "global":
            st.update(status="new global received", received=True)
        elif d["kind"] == "done":
            st["status"] = "done"
    return st


def read_rounds(live: Path | None = None) -> list[dict]:
    f = (live or LIVE) / "rounds.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def round_model(r: dict, start: Path | None = None) -> Path:
    """Global model a rounds.json record produced (round 1 = the saved start model)."""
    return (start or START_MODEL) if r.get("round") == 1 else Path(r["dir"]) / "global-final.npz"


def latest_global(live: Path | None = None, start: Path | None = None) -> tuple[int, Path]:
    """(round number, model) of the newest ACCEPTED global, the head of the chain.
    rounds.json records every round, accepted or not; a record without 'accepted'
    predates the COCO gate and counts as accepted. Round 1 is the saved model.
    With no rounds.json, every finished run dir counts (the pre-gate behaviour)."""
    live, start = live or LIVE, start or START_MODEL
    rounds = read_rounds(live)
    if not rounds:
        rnd, model = 1, start
        for d in sorted(live.glob("run-*")):
            if (d / "global-final.npz").exists() and all((d / f"results-{n}.json").exists() for n in NODES):
                rnd, model = rnd + 1, d / "global-final.npz"
        return rnd, model
    ok = [r for r in rounds if r.get("accepted", True) and round_model(r, start).exists()]
    head = max(ok, key=lambda r: r["round"], default={"round": 1})
    return head["round"], round_model(head, start)


def next_round_number(live: Path | None = None, start: Path | None = None) -> int:
    """Rejected rounds keep their number in the history, so the next round is
    max(recorded) + 1, not chain head + 1."""
    recorded = [r["round"] for r in read_rounds(live)]
    return max([latest_global(live, start)[0], *recorded]) + 1


def coco_score(results: dict, key: str) -> float | None:
    """Mean COCO balanced accuracy of model `key` over the nodes' results. Every node
    scores the same 600 COCO test crops, so the values are identical; the mean just
    tolerates a node that failed to report."""
    vals = [res[key]["coco"]["balanced_accuracy"] for res in results.values()
            if key in res and "coco" in res[key] and res[key]["coco"].get("balanced_accuracy") is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def coco_gate(prev: float | None, new: float | None, prev_round: int, rnd: int) -> tuple[bool, str]:
    """Server-side COCO truth gate: keep the new global only if its COCO balanced
    accuracy did not drop below the global the round started from."""
    if prev is None or new is None:
        return False, f"COCO score missing (round {prev_round}: {prev}, round {rnd}: {new}); kept round {prev_round}"
    if new + 1e-9 >= prev:
        return True, (f"COCO balanced accuracy {100 * new:.1f}% vs {100 * prev:.1f}% for round {prev_round}: "
                      f"did not drop, round {rnd} accepted")
    return False, (f"COCO balanced accuracy {100 * new:.1f}% < {100 * prev:.1f}% for round {prev_round}: "
                   f"rejected, chain stays on round {prev_round}")


def record_round(rnd: int, run_id: str, out: Path, prev: Path, prev_round: int | None = None,
                 accepted: bool = True, reason: str = "", coco: dict | None = None,
                 live: Path | None = None) -> None:
    f = (live or LIVE) / "rounds.json"
    rounds = [r for r in read_rounds(live) if r.get("round") != rnd]
    rounds.append({"round": rnd, "runId": run_id, "dir": str(out), "startedFrom": str(prev),
                   "startRound": prev_round if prev_round is not None else rnd - 1,
                   "finished": time.strftime("%Y-%m-%d %H:%M"), "accepted": accepted,
                   "gate": reason, "coco": coco or {}})
    f.write_text(json.dumps(sorted(rounds, key=lambda r: r["round"]), indent=1), encoding="utf-8")


def eval_extras(full: dict) -> dict:
    """The parts of a node's evaluate.py output besides the scores: test-set sizes,
    the majority class, and own_filter (absent when the node runs pre-fix code)."""
    return {k: full[k] for k in ("tests", "majority_class", "own_filter") if k in full}


def push_current_global(model: Path) -> list[str]:
    """Copy the chain head to every node as ~/argus-fl/models/current-global.npz.
    Returns the nodes that failed (a failure never undoes the round record)."""
    failed = []
    for n in NODES:
        try:
            subprocess.run(["scp", "-q", "-i", KEY, str(model), f"{NODES[n]}:argus-fl/models/current-global.npz"],
                           check=True, timeout=60)
        except Exception as exc:
            print(f"current-global to Node {n} failed: {exc}", flush=True)
            failed.append(n)
    return failed


def run_round(run_id: str) -> None:
    prev_round, start_model = latest_global()
    rnd = next_round_number()
    out = LIVE / f"run-{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    rundir = f"~/argus-fl/runs/live-{run_id}"
    for n in NODES:
        try:
            ssh(n, "test -f ~/argus-fl/data/own.npz && test -f ~/argus-fl/models/base.npz && echo ok", 15)
        except Exception as exc:
            return post(phase="error", error=f"Cannot reach Node {n} or its training data: {exc}")
    if not port_free():
        return post(phase="error", error=f"Port {FLOWER_PORT} on the PC is already in use (another server running?).")
    log = open(out / "server.log", "w", encoding="utf-8")
    server = subprocess.Popen([VPY, str(REPO / "fl_own" / "server.py"), "--aggregation", "fedavg", "--init",
                               str(start_model), "--rounds", "1", "--out", str(out),
                               "--address", f"0.0.0.0:{FLOWER_PORT}"],
                              cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
    time.sleep(4)
    if server.poll() is not None:
        return post(phase="error", error="The Flower server on the PC exited at start: "
                    + (out / "server.log").read_text(errors="replace")[-300:])
    post(phase="waiting", message=f"Round {rnd}: Flower server up on the PC ({FLOWER}), starting from "
                                  f"the round {prev_round} model, starting the node clients",
         server={"status": "listening", "round": rnd})
    # Only the client itself goes to the background, inside a subshell with every fd
    # redirected, so SSH returns at once (backgrounding the whole cd && mkdir && ...
    # chain kept the SSH channel open until training ended and tripped the timeout).
    launch = (f"cd ~/argus && mkdir -p {rundir} && (PYTHONPATH=$HOME/argus setsid nohup .venv/bin/python "
              f"~/argus-fl/code/client.py own {{n}} ~/argus-fl/data {rundir} --address {FLOWER} "
              f"--epochs 30 --beta 10 {CLIENT_FIX_ARGS} > {rundir}/client.out 2>&1 < /dev/null &) && echo started")
    started = []
    for n in NODES:
        try:
            ssh(n, launch.format(n=n), 45)
            started.append(n)
        except Exception as exc:
            server.kill()
            for m in started:  # don't leave orphan clients on the nodes that did start
                try:
                    ssh(m, f"pkill -f 'client.py own {m} .*live-{run_id}'; true", 15)
                except Exception:
                    pass
            return post(phase="error", error=f"Could not start the client on Node {n}: {exc}")
    t0 = time.time()
    while server.poll() is None:
        if time.time() - t0 > 900:
            server.kill()
            return post(phase="error", error="The round did not finish in 15 minutes; server stopped.")
        nodes = {n: client_state(n, rundir) for n in NODES}
        phase = "aggregating" if all(v.get("sent") for v in nodes.values()) else (
            "training" if any(v.get("train") for v in nodes.values()) else "waiting")
        tail = (out / "server.log").read_text(errors="replace").splitlines()[-12:]
        post(phase=phase, nodes=nodes, server={"status": "running", "round": rnd, "log": tail}, disk=disk())
        time.sleep(3)
    nodes = {n: client_state(n, rundir) for n in NODES}
    if not (out / "global-final.npz").exists():
        return post(phase="error", nodes=nodes, error="The round ended without a new global model; see the server log.")
    post(phase="scoring", nodes=nodes, server={"status": "finished", "round": rnd,
                                               "log": (out / "server.log").read_text(errors="replace").splitlines()[-12:]},
         message=f"New global model received. Scoring base, round {prev_round} and round {rnd} on every node")
    pk, nk = f"round{prev_round}", f"round{rnd}"
    rows, summary, results = [], [], {}
    for n in NODES:
        try:
            for src, name in ((start_model, pk), (out / "global-final.npz", nk)):
                subprocess.run(["scp", "-q", "-i", KEY, str(src), f"{NODES[n]}:argus-fl/models/{name}.npz"],
                               check=True, timeout=60)
            ssh(n, "mkdir -p ~/argus-fl/results && cd ~/argus && PYTHONPATH=$HOME/argus nice -n 10 .venv/bin/python ~/argus-fl/code/evaluate.py "
                   f"~/argus-fl/data ~/argus-fl/results/live-{nk}.json base=$HOME/argus-fl/models/base.npz "
                   f"{pk}=$HOME/argus-fl/models/{pk}.npz {nk}=$HOME/argus-fl/models/{nk}.npz > /dev/null", 900)
            full = json.loads(ssh(n, f"cat ~/argus-fl/results/live-{nk}.json", 30))
            res = full["results"]
        except Exception as exc:
            return post(phase="error", error=f"Scoring failed on Node {n}: {exc}")
        (out / f"results-{n}.json").write_text(json.dumps(res), encoding="utf-8")
        # Test-set sizes and the fixed-object filter state, for judge_round.py.
        (out / f"eval-{n}.json").write_text(json.dumps(eval_extras(full)), encoding="utf-8")
        results[n] = res
        for t in res["base"]:
            b, o, w = res["base"][t], res[pk][t], res[nk][t]
            vb, tb = verdict(b, w)
            vp, tp = verdict(o, w)
            m = {"green": "up", "red": "down", "gray": "same"}
            rows.append({"node": n, "test": t, "label": LABEL[t], "base": b["balanced_accuracy"],
                         "prev": o["balanced_accuracy"], "next": w["balanced_accuracy"],
                         "prev_round": prev_round, "next_round": rnd,
                         "vs_base": tb, "vs_prev": tp, "verdict_base": m[vb], "verdict_prev": m[vp]})
    for n in NODES:
        mine = [r for r in rows if r["node"] == n]
        ups = [r["label"] for r in mine if r["verdict_prev"] == "up"]
        downs = [r["label"] for r in mine if r["verdict_prev"] == "down"]
        summary.append(f"Node {n}: " + (f"better than round {prev_round} on " + ", ".join(ups) if ups
                                        else f"no real change vs round {prev_round}")
                       + ("; worse on " + ", ".join(downs) if downs else ""))
    coco = {"prev": coco_score(results, pk), "next": coco_score(results, nk)}
    accepted, reason = coco_gate(coco["prev"], coco["next"], prev_round, rnd)
    record_round(rnd, run_id, out, start_model, prev_round, accepted, reason, coco)
    head = out / "global-final.npz" if accepted else start_model
    failed = push_current_global(head)
    summary.insert(0, ("Accepted: " if accepted else "Rejected: ") + reason
                   + (f" (current-global not updated on Node {', '.join(failed)})" if failed else ""))
    print(f"round {rnd}: {reason}", flush=True)
    post(phase="done", message=f"Round {rnd} finished in {int(time.time() - t0)} s. "
                               + ("Accepted" if accepted else "Rejected") + f" by the COCO gate: {reason}",
         results={"rows": rows, "summary": summary, "saved": str(out), "round": rnd, "prevRound": prev_round,
                  "accepted": accepted, "gate": reason, "coco": coco})
    start_round_sync(rnd, out)


def start_round_sync(rnd: int, out: Path) -> None:
    """Send the round's extras (per-class test counts, epochs kept, val loss before
    training, global move) to the console's round history. Runs in the background so
    the runner keeps its heartbeat; a sync failure never affects the round."""
    try:
        with open(out / "round_sync.log", "w", encoding="utf-8") as log:  # the child keeps its own handle
            subprocess.Popen([sys.executable, str(HERE / "round_sync.py"), "--round", str(rnd)],
                             cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
        print(f"round {rnd}: round_sync started (log {out / 'round_sync.log'})", flush=True)
    except Exception as exc:
        print("round_sync could not start:", exc, flush=True)

def main() -> int:
    print("ARGUS live round runner: polling", CONSOLE, flush=True)
    last_disk = 0.0
    while True:
        try:
            cmd = api("GET")
            if cmd.get("start"):
                print("start requested, run", cmd.get("runId"), flush=True)
                try:
                    run_round(cmd["runId"])
                except Exception as exc:
                    post(phase="error", error=f"Runner error: {exc}")
                print("round finished", flush=True)
            elif time.time() - last_disk > 15:
                post(disk=disk())
                last_disk = time.time()
        except Exception as exc:
            print("console unreachable:", exc, flush=True)
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main())
