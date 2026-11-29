"""
Request side of the Wi-Fi switch.

The node process is an ordinary user and NetworkManager wants root for this,
so the API only validates, writes the request to a private file (mode 600,
no secret ever in argv, a log line or a response) and starts the root helper
through `sudo -n`. The helper (deploy/wifi/argus-wifi-switch) does the work
and a dead-man timer guarantees the old network comes back.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

HELPER_PATH = "/usr/local/sbin/argus-wifi-switch"
STATUS_FILE = Path(os.getenv("ARGUS_WIFI_STATUS_FILE", "/var/lib/argus/wifi-status.json"))
TIMEOUT_S = 90
IFACE = "wlan0"
FINAL_STATES = ("connected-new", "fell-back", "error")
STATES = ("idle", "switching") + FINAL_STATES
_RESULT_KEYS = ("job", "ssid", "state", "reason", "ip", "finished_at", "fallback_ssid")


def _has_bad_chars(value: str) -> bool:
    return any(ord(c) < 0x20 or ord(c) == 0x7F for c in value)


def validate_credentials(ssid: str, password: str) -> Optional[str]:
    """An error message, or None when acceptable. Never echoes the password."""
    if not 1 <= len(ssid) <= 32 or len(ssid.encode("utf-8")) > 32:
        return "ssid must be 1-32 characters"
    if _has_bad_chars(ssid):
        return "ssid contains control characters"
    if password and not 8 <= len(password) <= 63:
        return "password must be 8-63 characters, or empty for an open network"
    if _has_bad_chars(password):
        return "password contains control characters"
    return None


def _run(args: list) -> Optional[str]:
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def current_ssid() -> Optional[str]:
    out = _run(["nmcli", "-t", "-f", "ACTIVE,SSID", "device", "wifi"])
    for line in (out or "").splitlines():
        if line.startswith("yes:"):
            return line[4:].replace("\\:", ":") or None
    return None


def current_ip() -> Optional[str]:
    out = _run(["nmcli", "-g", "IP4.ADDRESS", "device", "show", IFACE])
    first = (out or "").split("|")[0].strip()
    return first.split("/")[0] or None


def read_status() -> dict:
    """The helper's status file reduced to non-secret, known keys."""
    try:
        data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    state = data.get("state") if data.get("state") in STATES else "idle"
    last = None
    if state in FINAL_STATES:
        last = {k: data[k] for k in _RESULT_KEYS if k in data}
    return {"state": state, "last_result": last}


def wifi_status() -> dict:
    return {"current_ssid": current_ssid(), "ip": current_ip(), **read_status()}


def _request_dir(data_dir: Path) -> Path:
    d = Path(data_dir) / "wifi"
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    return d


def _write_request(path: Path, job: str, ssid: str, password: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"job": job, "ssid": ssid, "password": password}, f)


def _watch(proc, path: Path) -> None:
    """If sudo or the helper failed before consuming the request, wipe it."""
    try:
        rc = proc.wait()
    except Exception:  # a watcher must never raise
        return
    if rc != 0:
        logger.error("argus-wifi-switch exited with status %s", rc)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not remove wifi request file: %s", exc)


def start_switch(data_dir: Path, ssid: str, password: str) -> dict:
    """Write the request and launch the helper. Returns the 202 body."""
    job = uuid.uuid4().hex[:12]
    fallback = current_ssid() or ""
    path = (_request_dir(data_dir) / f"req-{job}.json").resolve()
    _write_request(path, job, ssid, password)
    try:
        proc = subprocess.Popen(
            ["sudo", "-n", HELPER_PATH, str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        path.unlink(missing_ok=True)
        logger.error("Could not launch the Wi-Fi helper: %s", type(exc).__name__)
        raise
    threading.Thread(target=_watch, args=(proc, path), daemon=True,
                     name="argus-wifi-watch").start()
    logger.info("Wi-Fi switch %s started (fallback %r)", job, fallback)
    return {"accepted": True, "job": job, "fallback_ssid": fallback,
            "timeout_s": TIMEOUT_S}
