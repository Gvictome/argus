"""Where ARGUS keeps its data, found relative to the Dropbox folder (Gio, 2026-12-05).

Layout: Dropbox/gio/argus/08 Code/argus-node-controls/fl_own (this file) and
Dropbox/gio/argus/09 Data/fl-own. ARGUS_ROOT overrides the Dropbox folder. Run from a checkout
outside Dropbox, it falls back to the old main-PC folder ~/ARGUS/fl-own.
Secrets never live in Dropbox: the runner token is in ~/.argus, the SSH key in ~/.ssh.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["ARGUS_ROOT"]) if os.environ.get("ARGUS_ROOT") else HERE.parents[2]
FL_OWN = ROOT / "09 Data" / "fl-own"
if not FL_OWN.is_dir():
    FL_OWN = Path.home() / "ARGUS" / "fl-own"
SECRETS = Path.home() / ".argus"
SSH_KEY = Path.home() / ".ssh" / "id_ed25519_argus"
ROUND1 = FL_OWN / "saved" / "round1-fedavg-distill10"
RUNNER_CONFIG = Path(os.environ["ARGUS_RUNNER_CONFIG"]) if os.environ.get("ARGUS_RUNNER_CONFIG") else HERE / "live_runner.config.json"
