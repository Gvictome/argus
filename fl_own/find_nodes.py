"""Find the ARGUS nodes on whatever network this computer is on (FAU hotspot, home, ...).

    python fl_own/find_nodes.py            show what it finds, change nothing
    python fl_own/find_nodes.py --write    also update live_runner.config.json (backup first)

How it works (Gio, 2026-11-29, for the FAU move):
  1. Takes this computer's IP on the active network and asks every address in that /24
     for http://<ip>:8000/api/status. Each node answers with its NODE_NAME ("Node A").
  2. SSH trust without blind accepting: the node's host key at its new IP must equal
     the key already known for that node (known_hosts entries for its home/config IP,
     or node_host_keys.txt). Only then is "<new ip> <key>" added to known_hosts.
  3. Logs in over SSH (strict host key checking) and checks the console on Node C:3004.
  4. --write: only VERIFIED nodes (key matched and login worked) go into the config;
     console_url (which receives the runner token) only moves to a verified Node C.
Exit code 0 only when every node in the config is verified and the console answers.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import ipaddress
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

HERE = Path(__file__).resolve().parent
from argus_paths import RUNNER_CONFIG  # noqa: E402
CONFIG_FILE = RUNNER_CONFIG  # ARGUS_RUNNER_CONFIG, else next to this file
KNOWN_HOSTS = Path.home() / ".ssh" / "known_hosts"
SSH_KEY = str(Path.home() / ".ssh" / "id_ed25519_argus")  # replaced by the config's ssh_key when set
# Public SSH host keys of the nodes ("A ssh-ed25519 AAAA..."), taken at home on 2026-11-29 and
# checked against known_hosts. Lets a laptop that never saw the nodes trust them safely.
HOST_KEYS_FILE = HERE / "node_host_keys.txt"
HOME_IPS = {"A": "10.0.0.140", "B": "10.0.0.128", "C": "10.0.0.139"}  # identity anchors for host keys
NODE_PORT = 8000
CONSOLE_PORT = 3004
PROBE_TIMEOUT_S = 1.5
WORKERS = 64
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # LAN probes never use a proxy
ADDED = "key matches, added to known_hosts"
TRUSTED = ("already known", ADDED)


def local_ip() -> str:
    """This computer's IP on the network that holds the default route (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError as exc:
        raise SystemExit(f"Cannot tell this computer's IP ({exc}); pass it with --ip") from exc


def scan_targets(my_ip: str) -> list[str]:
    if ipaddress.ip_address(my_ip).version != 4:
        raise SystemExit(f"--ip must be an IPv4 address, got {my_ip}")
    net = ipaddress.ip_network(f"{my_ip}/24", strict=False)
    return [str(h) for h in net.hosts() if str(h) != my_ip]


def node_key(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    parts = name.strip().split()
    if len(parts) == 2 and parts[0].lower() == "node" and len(parts[1]) == 1 and parts[1].isalpha():
        return parts[1].upper()
    return None


def key_blobs(text: str) -> set[tuple[str, str]]:
    """(type, base64) pairs from known_hosts or ssh-keyscan output."""
    out = set()
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 3 and not line.startswith("#"):
            out.add((f[1], f[2]))
    return out


def updated_config(cfg: dict, verified: dict[str, str], my_ip: str) -> dict:
    """New config with the verified addresses; the input dict is not changed."""
    new = copy.deepcopy(cfg)
    new["nodes"] = {k: f"{v.split('@', 1)[0]}@{verified[k]}" if k in verified else v
                    for k, v in cfg["nodes"].items()}
    port = str(cfg.get("flower_server", "x:8080")).rpartition(":")[2] or "8080"
    new["flower_server"] = f"{my_ip}:{port}"
    # The console now runs on this PC/laptop (127.0.0.1); only a console on Node C follows C's IP.
    local = urlsplit(cfg.get("console_url", "")).hostname in ("127.0.0.1", "localhost")
    if "C" in verified and "console_url" in cfg and not local:
        u = urlsplit(cfg["console_url"])
        new["console_url"] = urlunsplit((u.scheme, f"{verified['C']}:{u.port or CONSOLE_PORT}",
                                         u.path, u.query, u.fragment))
    return new


def probe(ip: str) -> tuple[str, str] | None:
    try:
        with OPENER.open(f"http://{ip}:{NODE_PORT}/api/status", timeout=PROBE_TIMEOUT_S) as r:
            data = json.loads(r.read(65536))
    except Exception:
        return None
    key = node_key(data.get("node")) if isinstance(data, dict) else None
    return (key, ip) if key else None


def scan(my_ip: str) -> dict[str, list[str]]:
    """Every IP that claims each node name (a clone or stale device could claim one too)."""
    found: dict[str, list[str]] = {}
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        for hit in pool.map(probe, scan_targets(my_ip)):
            if hit:
                found.setdefault(hit[0], []).append(hit[1])
    return found


def run(cmd: list[str], timeout: int = 20) -> subprocess.CompletedProcess:
    """Run a tool; a missing tool or a timeout becomes a failed result, never a crash."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(cmd, 255, "", f"{cmd[0]}: {exc}")


def known_keys_for(hosts: list[str]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for h in hosts:
        if h and KNOWN_HOSTS.exists():
            keys |= key_blobs(run(["ssh-keygen", "-F", h, "-f", str(KNOWN_HOSTS)]).stdout)
    return keys


def shipped_keys(node: str, path: Path | None = None) -> set[tuple[str, str]]:
    """Keys for one node from node_host_keys.txt (lines: '<node> <type> <base64>')."""
    p = path or HOST_KEYS_FILE
    if not p.exists():
        return set()
    rows = [ln.split() for ln in p.read_text(encoding="utf-8-sig").splitlines()]
    return {(r[1], r[2]) for r in rows if len(r) >= 3 and r[0] == node}


def append_known_host(ip: str, keys: set[tuple[str, str]]) -> None:
    KNOWN_HOSTS.parent.mkdir(parents=True, exist_ok=True)
    needs_nl = KNOWN_HOSTS.exists() and KNOWN_HOSTS.stat().st_size > 0 \
        and not KNOWN_HOSTS.read_bytes().endswith(b"\n")
    with KNOWN_HOSTS.open("a", encoding="utf-8", newline="\n") as f:
        if needs_nl:
            f.write("\n")
        for ktype, blob in sorted(keys):
            f.write(f"{ip} {ktype} {blob}\n")


def trust_host_key(node: str, ip: str, cfg_hosts: list[str]) -> str:
    """Add ip to known_hosts only if its key equals a key already trusted for this node."""
    trusted = known_keys_for([HOME_IPS.get(node, ""), *cfg_hosts]) | shipped_keys(node)
    if not trusted:
        return "NO KEY ON FILE for this node; check it by hand before trusting it"
    scanned = key_blobs(run(["ssh-keyscan", "-T", "5", ip]).stdout)
    if not scanned:
        return "no SSH answer (ssh-keyscan failed)"
    match = scanned & trusted
    if not match:
        return "KEY MISMATCH: not trusted (another device has this IP?)"
    if match <= known_keys_for([ip]):
        return "already known"
    append_known_host(ip, match)
    return ADDED


def ssh_ok(user_host: str) -> bool:
    r = run(["ssh", "-i", SSH_KEY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "ConnectTimeout=8", user_host, "echo ok"])
    return r.returncode == 0 and "ok" in r.stdout


def console_ok(ip: str) -> bool:
    try:
        with OPENER.open(f"http://{ip}:{CONSOLE_PORT}/", timeout=5) as r:
            return r.status < 500
    except Exception:
        return False


def load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} not found (copy it from the repo or the kit)")
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg.get("nodes"), dict) or "console_url" not in cfg or "flower_server" not in cfg:
        raise SystemExit(f"{path.name} must have console_url, flower_server and nodes")
    return cfg


def verify(cfg: dict, candidates: dict[str, list[str]]) -> dict[str, str]:
    """Node -> IP for nodes whose key matched and whose SSH login worked."""
    verified: dict[str, str] = {}
    for node in sorted(cfg["nodes"]):
        ips = candidates.get(node, [])
        if not ips:
            print(f"  Node {node}: NOT FOUND (powered? on the hotspot? argus-node running?)")
            continue
        if len(ips) > 1:
            print(f"  Node {node}: WARNING {len(ips)} devices claim this name: {', '.join(ips)}")
        user, old_host = cfg["nodes"][node].split("@", 1)
        for ip in ips:
            trust = trust_host_key(node, ip, [old_host])
            login = trust in TRUSTED and ssh_ok(f"{user}@{ip}")
            state = "OK" if login else ("FAILED" if trust in TRUSTED else "not tried")
            print(f"  Node {node}: {ip}  | ssh key: {trust} | ssh login: {state}")
            if login:
                verified[node] = ip
                break
    return verified


def main() -> int:
    global SSH_KEY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="update live_runner.config.json (backup first)")
    ap.add_argument("--ip", help="this computer's IP, if the guess is wrong (e.g. VPN on)")
    args = ap.parse_args()

    cfg = load(CONFIG_FILE)
    SSH_KEY = cfg.get("ssh_key", SSH_KEY)
    my_ip = args.ip or local_ip()
    print(f"This computer: {my_ip}  (scanning {my_ip.rsplit('.', 1)[0]}.1-254 port {NODE_PORT})")
    verified = verify(cfg, scan(my_ip))
    console_up = "C" in verified and console_ok(verified["C"])
    if "C" in verified:
        print(f"  Console:  http://{verified['C']}:{CONSOLE_PORT}  {'answers' if console_up else 'NOT ANSWERING'}")
    new = updated_config(cfg, verified, my_ip)

    print("\nRunner config should be:")
    print(json.dumps({k: v for k, v in new.items() if k in ("console_url", "flower_server", "nodes")}, indent=1))
    if args.write:
        if new == cfg:
            print("\nConfig already up to date; nothing written.")
        else:
            backup = CONFIG_FILE.with_name(f"{CONFIG_FILE.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
            backup.write_text(CONFIG_FILE.read_text(encoding="utf-8-sig"), encoding="utf-8")
            tmp = CONFIG_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
            tmp.replace(CONFIG_FILE)
            print(f"\nWrote {CONFIG_FILE.name} (backup {backup.name}). Restart the runner window to use it.")
    else:
        print("\n(dry run: add --write to save it)")
    ready = len(verified) == len(cfg["nodes"]) and console_up
    print("\nALL NODES READY" if ready else "\nNOT READY: see the lines above")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
