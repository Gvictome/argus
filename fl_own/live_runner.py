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

CONSOLE = "http://10.0.0.139:3004/api/fl/live/runner"
TOKEN = Path(r"C:\Users\colab\ARGUS\round2\runner-token.txt").read_text().strip()
KEY = r"C:\Users\colab\.ssh\id_ed25519_argus"
VPY = r"C:\Users\colab\ARGUS\fl-server-venv\Scripts\python.exe"
START_MODEL = Path(r"C:\Users\colab\ARGUS\fl-own\saved\round1-fedavg-distill10\global.npz")
LIVE = Path(r"C:\Users\colab\ARGUS\fl-own\live")
NODES = {"A": "admin@10.0.0.140", "B": "admin@10.0.0.128", "C": "argus3@10.0.0.139"}
LABEL = {"coco": "COCO photos (truth)", "own": "own camera (agreement with YOLO)", "human": "human labels (truth)"}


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


def port_free(port=8080) -> bool:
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


def run_round(run_id: str) -> None:
    out = LIVE / f"run-{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    rundir = f"~/argus-fl/runs/live-{run_id}"
    for n in NODES:
        try:
            ssh(n, "test -f ~/argus-fl/data/own.npz && test -f ~/argus-fl/models/base.npz && echo ok", 15)
        except Exception as exc:
            return post(phase="error", error=f"Cannot reach Node {n} or its training data: {exc}")
    if not port_free():
        return post(phase="error", error="Port 8080 on the PC is already in use (another server running?).")
    log = open(out / "server.log", "w", encoding="utf-8")
    server = subprocess.Popen([VPY, str(REPO / "fl_own" / "server.py"), "--aggregation", "fedavg", "--init",
                               str(START_MODEL), "--rounds", "1", "--out", str(out)],
                              cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
    time.sleep(4)
    if server.poll() is not None:
        return post(phase="error", error="The Flower server on the PC exited at start: "
                    + (out / "server.log").read_text(errors="replace")[-300:])
    post(phase="waiting", message="Flower server up on the PC (10.0.0.99:8080), starting the node clients",
         server={"status": "listening", "round": 1})
    launch = (f"cd ~/argus && mkdir -p {rundir} && PYTHONPATH=$HOME/argus setsid nohup .venv/bin/python "
              f"~/argus-fl/code/client.py own {{n}} ~/argus-fl/data {rundir} --address 10.0.0.99:8080 "
              f"--epochs 30 --beta 10 > {rundir}/client.out 2>&1 < /dev/null & echo started")
    for n in NODES:
        try:
            ssh(n, launch.format(n=n), 20)
        except Exception as exc:
            server.kill()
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
        post(phase=phase, nodes=nodes, server={"status": "running", "round": 1, "log": tail}, disk=disk())
        time.sleep(3)
    nodes = {n: client_state(n, rundir) for n in NODES}
    if not (out / "global-final.npz").exists():
        return post(phase="error", nodes=nodes, error="The round ended without a new global model; see the server log.")
    post(phase="scoring", nodes=nodes, server={"status": "finished", "round": 1,
                                               "log": (out / "server.log").read_text(errors="replace").splitlines()[-12:]},
         message="New global model received. Scoring base, round 1 and round 2 on every node")
    rows, summary = [], []
    for n in NODES:
        try:
            subprocess.run(["scp", "-q", "-i", KEY, str(out / "global-final.npz"),
                            f"{NODES[n]}:argus-fl/models/round2.npz"], check=True, timeout=60)
            ssh(n, "mkdir -p ~/argus-fl/results && cd ~/argus && PYTHONPATH=$HOME/argus nice -n 10 .venv/bin/python ~/argus-fl/code/evaluate.py "
                   "~/argus-fl/data ~/argus-fl/results/live-round2.json base=$HOME/argus-fl/models/base.npz "
                   "round1=$HOME/argus-fl/models/current-global.npz round2=$HOME/argus-fl/models/round2.npz > /dev/null", 900)
            res = json.loads(ssh(n, "cat ~/argus-fl/results/live-round2.json", 30))["results"]
        except Exception as exc:
            return post(phase="error", error=f"Scoring failed on Node {n}: {exc}")
        (out / f"results-{n}.json").write_text(json.dumps(res), encoding="utf-8")
        for t in res["base"]:
            b, o, w = res["base"][t], res["round1"][t], res["round2"][t]
            vb, tb = verdict(b, w)
            vp, tp = verdict(o, w)
            m = {"green": "up", "red": "down", "gray": "same"}
            rows.append({"node": n, "test": t, "label": LABEL[t], "base": b["balanced_accuracy"],
                         "prev": o["balanced_accuracy"], "next": w["balanced_accuracy"],
                         "vs_base": tb, "vs_prev": tp, "verdict_base": m[vb], "verdict_prev": m[vp]})
    for n in NODES:
        mine = [r for r in rows if r["node"] == n]
        ups = [r["label"] for r in mine if r["verdict_prev"] == "up"]
        downs = [r["label"] for r in mine if r["verdict_prev"] == "down"]
        summary.append(f"Node {n}: " + ("better than round 1 on " + ", ".join(ups) if ups else "no real change vs round 1")
                       + ("; worse on " + ", ".join(downs) if downs else ""))
    post(phase="done", message=f"Round finished in {int(time.time() - t0)} s",
         results={"rows": rows, "summary": summary, "saved": str(out)})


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
