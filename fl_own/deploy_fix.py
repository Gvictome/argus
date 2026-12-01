"""Deploy the class-drift fix to Nodes A, B, C and restart the PC runner (one command).

    python fl_own/deploy_fix.py            plan only: prints every step, touches nothing
    python fl_own/deploy_fix.py --check    read-only preflight on the PC and the nodes
    python fl_own/deploy_fix.py --go       deploy (Gio's go only), stops at the first failure
    python fl_own/deploy_fix.py --rollback <stamp>   put back the node code saved by a --go run

Order matters. The runner on this PC passes the fix's client flags (--train-layers ...),
and the OLD client.py on a node rejects them, so the nodes are updated and verified
FIRST and the runner is restarted LAST:

  0 preflight  repo has the fix; every node reachable, has its data, no client running;
               Flower port free on the PC (no round in progress)
  1 backup     cp -a ~/argus-fl/code ~/argus-fl/code.bak-<stamp> on every node
  2 copy       the 7 fl_own files into ~/argus-fl/code/
  3 verify     sha256 on the node == sha256 here; client.py --help lists --train-layers
  4 mark       mark_static.py writes own_static.npz; load_own must report the filter ON,
               and the dropped count is compared with the 2026-12-01 smoke run
  5 runner     (port re-checked) stop the live_runner.py process(es), start Start-Runner.cmd,
               require a new runner that stays up
It never starts a round. Gio presses Start round on the console afterwards.
Any failure during --go prints the stamp and the rollback command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FILES = ("common.py", "own_data.py", "client.py", "evaluate.py", "local_update.py", "mark_static.py",
         "embed_node.py")
NODE_CODE = "~/argus-fl/code"
NODE_DATA = "~/argus-fl/data"
START_RUNNER = Path(r"C:\Users\colab\ARGUS\round2\Start-Runner.cmd")
SUPERVISOR_WAIT_S = 25      # the console's runnerProcess.ts relaunches a dead runner after 10 s
# Fixed-object events flagged by mark_static.py on copies of the node data (smoke run, 2026-12-01).
EXPECTED_STATIC = {"A": 352, "B": 251, "C": 21}
STATIC_TOLERANCE = 0.25     # new events since then move the count; more than 25% off is a warning
SSH_TIMEOUT = 60
RUNNER_START_TIMEOUT_S = 30  # the runner imports numpy/flwr; give it time before calling it failed
RUNNER_SURVIVE_S = 4         # a new runner must still be alive this long after it appears
OLD_RUNNER_EXIT_S = 10
# The runner's own command line (Start-Runner.cmd runs `python fl_own\live_runner.py`), not
# tests/test_live_runner.py or anything else that merely mentions the file name.
RUNNER_CMD = re.compile(r'(^|[\s"])fl_own[\\/]live_runner\.py("|\s|$)')
PS_LIST = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
           "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress")


@dataclass(frozen=True)
class Target:
    name: str
    host: str               # user@ip


class StepFailed(RuntimeError):
    pass


class RunnerFailed(StepFailed):
    """The nodes are deployed and verified; only the PC runner restart failed."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_hashes(code_dir: Path = HERE) -> dict[str, str]:
    missing = [f for f in FILES if not (code_dir / f).exists()]
    if missing:
        raise StepFailed(f"missing in {code_dir}: {missing}")
    return {f: sha256(code_dir / f) for f in FILES}


def repo_has_fix(code_dir: Path = HERE) -> bool:
    """The runner and node code in this checkout are the fix/class-drift versions."""
    if not (code_dir / "own_data.py").exists():
        return False
    runner = (code_dir / "live_runner.py").read_text(encoding="utf-8")
    common = (code_dir / "common.py").read_text(encoding="utf-8")
    return "CLIENT_FIX_ARGS" in runner and "train_layers" in common


def parse_sha256sum(text: str) -> dict[str, str]:
    """`sha256sum a b` output -> {basename: hash}."""
    out = {}
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[Path(parts[1].lstrip("*")).name] = parts[0]
    return out


def hash_mismatches(local: dict[str, str], remote: dict[str, str]) -> list[str]:
    return [f for f in local if remote.get(f) != local[f]]


def static_check(node: str, info: dict) -> tuple[bool, str]:
    """(ok, message) from load_own's info dict on the node. Filter off = failure;
    a count far from the smoke run = warning only (new events since then)."""
    if not info.get("static_filter"):
        return False, f"Node {node}: fixed-object filter is OFF ({info.get('static_source')})"
    got, want = int(info.get("static_dropped", 0)), EXPECTED_STATIC.get(node)
    msg = f"Node {node}: filter ON ({info.get('static_source')}), {got} fixed-object events dropped"
    if want and abs(got - want) > STATIC_TOLERANCE * want:
        msg += f"  WARNING: smoke run flagged {want}; check the crops before trusting the round"
    return True, msg


def runner_pids(ps_json: str) -> list[int]:
    """PIDs of live runner processes from PowerShell's ConvertTo-Json output. A venv
    launcher and its base-python child both match; both must go."""
    if not ps_json.strip():
        return []
    rows = json.loads(ps_json)
    rows = rows if isinstance(rows, list) else [rows]
    return [int(r["ProcessId"]) for r in rows if RUNNER_CMD.search(r.get("CommandLine") or "")]


def plan(targets: list[Target], stamp: str) -> list[str]:
    steps = ["0 preflight: repo has the fix, nodes reachable with data and no client running, port free"]
    for t in targets:
        steps += [f"1 Node {t.name} ({t.host}): cp -a {NODE_CODE} {NODE_CODE}.bak-{stamp}",
                  f"2 Node {t.name}: scp {' '.join(FILES)} -> {NODE_CODE}/",
                  f"3 Node {t.name}: sha256sum matches; client.py --help lists --train-layers",
                  f"4 Node {t.name}: mark_static.py {NODE_DATA}; load_own reports the filter ON"]
    steps.append(f"5 PC: port free, stop live_runner.py, start {START_RUNNER}, a new runner stays up")
    steps.append("Then: Gio presses Start round on the console. Judge it with: python fl_own/judge_round.py")
    return steps


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def powershell(cmd: str) -> str:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise StepFailed(f"PowerShell did not finish: {exc}") from exc
    if r.returncode != 0:
        raise StepFailed(f"PowerShell `{cmd[:60]}` failed ({r.returncode}): {r.stderr.strip()[-300:]}")
    return r.stdout


def wait_until(cond: Callable[[], bool], timeout_s: float, step_s: float = 1.0) -> bool:
    end = time.monotonic() + timeout_s
    while True:
        if cond():
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(step_s)


class Deployer:
    def __init__(self, targets: list[Target], key: str, flower_port: int):
        self.targets, self.key, self.port = targets, key, flower_port

    def ssh(self, t: Target, cmd: str, timeout: int = SSH_TIMEOUT) -> str:
        try:
            r = subprocess.run(["ssh", "-i", self.key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", t.host, cmd],
                               capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise StepFailed(f"Node {t.name}: `{cmd[:80]}` did not finish: {exc}") from exc
        if r.returncode != 0:
            raise StepFailed(f"Node {t.name}: `{cmd[:80]}` failed ({r.returncode}): {r.stderr.strip()[-300:]}")
        return r.stdout

    def scp(self, t: Target, files: list[Path], dest: str) -> None:
        try:
            r = subprocess.run(["scp", "-q", "-i", self.key, *map(str, files), f"{t.host}:{dest}/"],
                               capture_output=True, text=True, timeout=120)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise StepFailed(f"Node {t.name}: scp did not finish: {exc}") from exc
        if r.returncode != 0:
            raise StepFailed(f"Node {t.name}: scp failed: {r.stderr.strip()[-300:]}")

    def preflight(self) -> None:
        if not repo_has_fix():
            raise StepFailed(f"{HERE} does not contain the class-drift fix; check out fix/class-drift first")
        local_hashes()
        for t in self.targets:
            self.ssh(t, f"test -f {NODE_DATA}/own.npz && test -d {NODE_CODE} && test -x ~/argus/.venv/bin/python")
            busy = self.ssh(t, "pgrep -af 'client.py own' | grep -v pgrep || true").strip()
            if busy:
                raise StepFailed(f"Node {t.name}: a round client is running ({busy[:120]}); wait for it to finish")
            print(f"  Node {t.name}: reachable, data present, idle", flush=True)
        if port_in_use(self.port):
            raise StepFailed(f"port {self.port} is in use on this PC: a round may be in progress")
        print(f"  PC: fix present in {HERE}, port {self.port} free", flush=True)

    def deploy_node(self, t: Target, stamp: str, hashes: dict[str, str]) -> None:
        self.ssh(t, f"cp -a {NODE_CODE} {NODE_CODE}.bak-{stamp}")
        self.scp(t, [HERE / f for f in FILES], NODE_CODE)
        remote = parse_sha256sum(self.ssh(t, f"cd {NODE_CODE} && sha256sum {' '.join(FILES)}"))
        bad = hash_mismatches(hashes, remote)
        if bad:
            raise StepFailed(f"Node {t.name}: copied files differ: {bad}")
        helptext = self.ssh(t, f"cd ~/argus && PYTHONPATH=$HOME/argus .venv/bin/python {NODE_CODE}/client.py --help")
        if "--train-layers" not in helptext:
            raise StepFailed(f"Node {t.name}: new client.py does not list --train-layers")
        print(f"  Node {t.name}: code backed up to code.bak-{stamp}, {len(FILES)} files copied and verified",
              flush=True)

    def mark_node(self, t: Target) -> str:
        out = self.ssh(t, f"cd ~/argus && .venv/bin/python {NODE_CODE}/mark_static.py {NODE_DATA}", 600)
        print(f"  Node {t.name}: mark_static {out.strip()}", flush=True)
        probe = ("import json, os, sys; sys.path.insert(0, os.path.expanduser('~/argus-fl/code')); "
                 "from own_data import load_own; "
                 "print(json.dumps(load_own(os.path.expanduser('~/argus-fl/data'))[2]))")
        raw = self.ssh(t, f'cd ~/argus && .venv/bin/python -c "{probe}"', 300)
        try:
            info = json.loads(raw.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            raise StepFailed(f"Node {t.name}: load_own probe printed no JSON: {raw[-200:]!r}") from exc
        ok, msg = static_check(t.name, info)
        if not ok:
            raise StepFailed(msg)
        return msg

    def restart_runner(self) -> int:
        """Stop the old runner, start Start-Runner.cmd, and require a new runner that stays up.
        Refuses while a round is running (Flower port busy): mark_static can take minutes,
        and a round could have been started from the console in the meantime."""
        if port_in_use(self.port):
            raise StepFailed(f"port {self.port} is in use: a round is running; restart the runner after it ends")
        old = runner_pids(powershell(PS_LIST))
        for pid in old:
            # Killing the venv launcher also ends its child, so a later PID may already be gone;
            # Stop-Process exits 1 for a missing PID, which is not a failure here.
            powershell(f"try {{ Stop-Process -Id {pid} -Force -ErrorAction Stop }} catch {{}}")
        new: list[int] = []

        def started() -> bool:
            new[:] = [p for p in runner_pids(powershell(PS_LIST)) if p not in old]
            return bool(new)

        if not wait_until(lambda: not set(old) & set(runner_pids(powershell(PS_LIST))), OLD_RUNNER_EXIT_S):
            raise StepFailed(f"old runner process(es) {old} did not exit; close the runner window by hand")
        print(f"  PC: stopped runner process(es) {old or 'none running'}", flush=True)
        # The production console (ARGUS_RUNNER_CMD in its .env.local) supervises the runner and
        # relaunches it about 10 s after it exits. Starting Start-Runner.cmd as well would give two
        # runners fighting over port 8080, so only start it when no supervisor brings one back.
        if wait_until(started, SUPERVISOR_WAIT_S):
            print("  PC: the console relaunched the runner", flush=True)
        else:
            subprocess.Popen(["cmd", "/c", "start", "", str(START_RUNNER)], cwd=str(REPO))
        if not new and not wait_until(started, RUNNER_START_TIMEOUT_S):
            raise StepFailed("the runner did not start; read the Start-Runner window before starting another")
        time.sleep(RUNNER_SURVIVE_S)
        alive = [p for p in runner_pids(powershell(PS_LIST)) if p in new]
        if not alive:
            raise StepFailed("the runner started and then exited; read the Start-Runner window")
        print(f"  PC: runner up again (pid {alive})", flush=True)
        return alive[0]

    def rollback(self, stamp: str) -> None:
        """Restore every node that has the backup; a node the deploy never reached is skipped.
        Copy first, then swap, so a failed copy never leaves a node without code."""
        bak = f"{NODE_CODE}.bak-{stamp}"
        for t in self.targets:
            if self.ssh(t, f"test -d {bak} && echo yes || echo no").strip() != "yes":
                print(f"  Node {t.name}: no code.bak-{stamp}, left as is", flush=True)
                continue
            self.ssh(t, f"rm -rf {NODE_CODE}.restore && cp -a {bak} {NODE_CODE}.restore && "
                        f"rm -rf {NODE_CODE} && mv {NODE_CODE}.restore {NODE_CODE}")
            print(f"  Node {t.name}: code restored from code.bak-{stamp}", flush=True)
        print("  Runner: check out the previous branch (git checkout feat/own-data-fl) and restart "
              "Start-Runner.cmd, or the restored nodes will reject the fix's client flags.", flush=True)


def targets_from_config() -> tuple[list[Target], str, int]:
    sys.path.insert(0, str(HERE))
    from live_runner import CFG  # the addresses the runner itself uses (live_runner.config.json)
    nodes = [Target(n, h) for n, h in sorted(CFG["nodes"].items())]
    return nodes, CFG["ssh_key"], int(str(CFG["flower_server"]).rpartition(":")[2])


def deploy(d: Deployer, stamp: str) -> list[str]:
    hashes = local_hashes()
    for t in d.targets:
        print(f"1-3 Node {t.name}", flush=True)
        d.deploy_node(t, stamp, hashes)
    msgs = []
    for t in d.targets:
        print(f"4 Node {t.name}", flush=True)
        msgs.append(d.mark_node(t))
    print("5 runner", flush=True)
    try:
        d.restart_runner()
    except StepFailed as exc:
        raise RunnerFailed(str(exc)) from exc
    return msgs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="read-only preflight")
    g.add_argument("--go", action="store_true", help="deploy (needs Gio's go)")
    g.add_argument("--rollback", metavar="STAMP", help="restore ~/argus-fl/code.bak-STAMP on every node")
    a = ap.parse_args(argv)
    targets, key, port = targets_from_config()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = Deployer(targets, key, port)
    if not (a.check or a.go or a.rollback):
        print("PLAN (nothing is run; --check for a read-only preflight, --go to deploy):")
        print("\n".join("  " + s for s in plan(targets, stamp)))
        return 0
    try:
        if a.rollback:
            d.rollback(a.rollback)
            return 0
        print("0 preflight", flush=True)
        d.preflight()
        if a.check:
            print("Preflight OK. Nothing was changed.")
            return 0
        msgs = deploy(d, stamp)
    except RunnerFailed as exc:
        print(f"STOPPED at the runner: {exc}\nThe nodes are deployed and verified; only the runner needs "
              f"restarting (Start-Runner.cmd). Node rollback, if wanted: "
              f"python fl_own/deploy_fix.py --rollback {stamp}")
        return 1
    except (Exception, KeyboardInterrupt) as exc:  # any failure mid-deploy must still print the stamp
        print(f"STOPPED: {type(exc).__name__}: {exc}")
        if a.go:
            print(f"Rollback for the nodes: python fl_own/deploy_fix.py --rollback {stamp}")
        return 1
    print(f"\nDEPLOYED (stamp {stamp})\n" + "\n".join("  " + m for m in msgs))
    print("Next: press Start round on the console, then: python fl_own/judge_round.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
