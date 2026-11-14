"""
Simulated ARGUS node for the lab console (prototype 2).

    1. claim:     POST /api/node/claim with the code shown in the console
                  -> receives node_id + node_token (stored locally)
    2. heartbeat: POST /api/node/heartbeat every few seconds
    3. roster:    PUT  /api/node/roster   (names + sample counts only)
    4. events:    POST /api/node/identity-events, replayed from the
                  identity demo's events.jsonl (or a small synthetic set)

Every event is run through src.identity.privacy.sanitize_console_event
before it is sent, so the node itself enforces "no embeddings, no crops
off-node"; the console re-checks on receipt.

Talks only to the lab console URL given (default 127.0.0.1:8150). It does
not know about, and never contacts, the real nodes.

Usage:
  python -m lab.fake_node --code ABCD-EFGH --name lab-node-1
  python -m lab.fake_node --name lab-node-1          # reuse the saved token
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import httpx

from src.identity.privacy import sanitize_console_event

logger = logging.getLogger("argus.lab.fake_node")

STATE_DIR = Path("lab_data/fake_node")
DEFAULT_CONSOLE = "http://127.0.0.1:8150"
DEFAULT_RUN = Path("lab_data/identity/run_0230")
BATCH = 4
HEARTBEAT_S = 5.0


def _state_file(name: str) -> Path:
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "node"
    return STATE_DIR / f"{safe}.json"


def claim(client: httpx.Client, code: str, name: str) -> dict:
    r = client.post("/api/node/claim", json={
        "code": code, "node_name": name, "hardware_id": f"sim-{uuid.getnode():x}"})
    if r.status_code != 201:
        raise SystemExit(f"claim failed ({r.status_code}): {r.json().get('detail')}")
    creds = r.json()
    path = _state_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**creds, "console": str(client.base_url)}, indent=2))
    try:
        path.chmod(0o600)
    except OSError:
        pass
    logger.info("claimed as %s (%s); token saved to %s", creds["name"], creds["node_id"], path)
    return creds


def load_creds(name: str) -> Optional[dict]:
    path = _state_file(name)
    return json.loads(path.read_text()) if path.exists() else None


def synthetic_run() -> tuple:
    """Fallback when the identity demo has not been run yet."""
    now = datetime.now(timezone.utc)
    roster = [{"person_id": "res-a", "display_name": "Resident A", "n_exemplars": 32},
              {"person_id": "res-b", "display_name": "Resident B", "n_exemplars": 28}]
    rows = [("familiar:Resident A", "Resident A", "res-a", 0.81, 0.10, "low"),
            ("unfamiliar", None, None, 0.31, 0.15, "medium"),
            ("unfamiliar", None, None, 0.22, 0.97, "high"),
            ("familiar:Resident B", "Resident B", "res-b", 0.74, 0.92, "medium")]
    threat = {"low": 0.2, "medium": 0.5, "high": 0.9}
    events = []
    for i, (ident, name, pid, sim, beh, lvl) in enumerate(rows):
        events.append({"event_id": f"synthetic-{uuid.uuid4().hex[:8]}",
                       "ts": (now + timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "camera": "sim-cam", "track_id": i, "identity": ident,
                       "display_name": name, "person_id": pid, "similarity": sim,
                       "behaviour": beh, "threat": threat[lvl], "level": lvl,
                       "reason": "synthetic event"})
    return roster, events


def load_run(run_dir: Path) -> tuple:
    ev_path, ro_path = run_dir / "events.jsonl", run_dir / "roster.json"
    if not ev_path.exists() or not ro_path.exists():
        logger.warning("%s not found; sending a small synthetic event set. Run "
                       "lab/run_identity_demo.ps1 first for the real ones.", run_dir)
        return synthetic_run()
    roster = json.loads(ro_path.read_text())
    events = [json.loads(line) for line in ev_path.read_text().splitlines() if line.strip()]
    return roster, events


def _post(client: httpx.Client, path: str, body: dict, method: str = "POST") -> dict:
    r = client.request(method, path, json=body)
    if r.status_code == 401:
        raise SystemExit("console rejected the node token (revoked?). Claim again.")
    r.raise_for_status()
    return r.json()


def replay(client: httpx.Client, roster: List[dict], events: List[dict], pace_s: float,
           status: dict) -> None:
    _post(client, "/api/node/heartbeat", {"status": status})
    people = [{k: p.get(k) for k in ("person_id", "display_name", "n_exemplars", "enrolled_at")}
              for p in roster]
    _post(client, "/api/node/roster", {"people": people}, method="PUT")
    logger.info("roster sent: %s", ", ".join(p["display_name"] for p in people))
    clean = [sanitize_console_event(e) for e in events]
    for i in range(0, len(clean), BATCH):
        res = _post(client, "/api/node/identity-events", {"events": clean[i:i + BATCH]})
        logger.info("events %d-%d: accepted %d, duplicates %d", i + 1,
                    min(i + BATCH, len(clean)), res["accepted"], res["duplicates"])
        time.sleep(pace_s)


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulated ARGUS node for the lab console")
    ap.add_argument("--console", default=DEFAULT_CONSOLE)
    ap.add_argument("--code", help="claim code from the console's Add node button")
    ap.add_argument("--name", default="lab-node-1")
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN,
                    help="identity demo output folder to replay")
    ap.add_argument("--pace", type=float, default=1.0, help="seconds between event batches")
    ap.add_argument("--once", action="store_true", help="exit after replaying")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[fake-node] %(message)s")

    with httpx.Client(base_url=args.console, timeout=10) as client:
        creds = claim(client, args.code, args.name) if args.code else load_creds(args.name)
        if creds is None:
            raise SystemExit(f"no saved token for {args.name}; pass --code from the console")
        client.headers["X-Node-Token"] = creds["node_token"]
        roster, events = load_run(args.run)
        cam = events[0].get("camera", "sim-cam") if events else "sim-cam"
        status = {"camera": cam, "enrolled": len(roster), "embedder": "osnet_x0_25 (onnx)",
                  "lab": True}
        replay(client, roster, events, args.pace, status)
        if args.once:
            return
        logger.info("replay done; heartbeating every %.0fs (Ctrl+C to stop)", HEARTBEAT_S)
        try:
            while True:
                time.sleep(HEARTBEAT_S)
                _post(client, "/api/node/heartbeat", {"status": status})
        except KeyboardInterrupt:
            logger.info("stopped")


if __name__ == "__main__":
    main()
