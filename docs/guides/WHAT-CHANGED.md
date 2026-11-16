# What changed since the old guides

The old guides (now in `docs/archive/guides-2026-10/`), `PHASE2_GUIDE.md`,
`docs/operations/SETUP_TESTING.md` and the early-November reports say things
that are no longer true. As of 2026-11-15:

1. **Branch.** All nodes run `deploy/demo-2026-11-13` (9d3c92f), not `main`
   or `feat/hailo-runtime`. It contains all of `main` plus Hailo-10H, threat
   detection, label provenance, swipe labeling, Cloud Connect and the USB
   camera MJPG fix. Do not check out `deploy/cloud-swipe` f7d2079 on a node;
   it lacks the MJPG fix.
2. **Accelerator.** All three nodes use the **Hailo-10H** (AI HAT+ 2) with
   `hailo-h10-all` 5.1.1 and `models/hailo10h/yolov8m_v1.hef`. The old
   `hailo-all` package and `yolo export ... format=hailo` steps were for the
   Hailo-8L and are not used. Node A moved from CPU to Hailo-10H on 11-15.
3. **OS.** Raspberry Pi OS **Trixie** (Debian 13), required by the Hailo-10H
   packages.
4. **Dashboard.** The console moved to `C:\Users\colab\Documents\argus-dashboard`
   `master` (2a1cbc0) on **port 3004**, not 3000/3002. It has **one dashboard
   login** for all nodes and no longer asks for each node's password. The
   console signs in to the nodes itself.
5. **Node passwords.** The node app login (`set_password.py`) is separate from
   the dashboard login and from the Pi user password, and is unused while
   `AUTH_REQUIRED=false` (all nodes today).
6. **Federated rounds.** Not `python -m src.federated.server` on the PC, and
   not the docker `central_server`. Rounds are run by
   `C:\Users\colab\ARGUS\run-round.sh` (or the console's **Run federated round**
   button), which starts a one-off aggregator on **Node C :8080** and asks each
   node to join with `min_samples=20`, `human_only=true`, `epochs=30`.
7. **Human-only training.** `FL_HUMAN_ONLY=true` on every node. Only labels a
   person reviewed count. Machine auto labels never count.
8. **Labeling.** Swipe labeling (`/dashboard/swipe`), the review queue and
   staging mode replace the old one-by-one Confirm/Correct flow as the main way
   to label.
9. **Acceptance gate.** A node now also rejects a model whose anomaly recall
   is below 0.5. On 11-15 the round was accepted on A and B and rejected on C
   (non-IID data).
10. **Class-weighted training.** The 11-15 round used a class-weighted loss in
    `src/federated/head.py`. It is an **uncommitted edit on the nodes**, not in
    git yet.
11. **Autostart.** C uses the systemd service. A and B use a user crontab
    `@reboot` line and `~/start-argus.sh`, because sudo and systemd aren't
    usable there without a password (B: not at all). Node B's autostart is
    unreliable (failing card).
12. **Storage.** Daily compaction (03:30 + at boot) deletes old clips, queue
    items and unlabelled snapshots after 2 days, and keeps disk near 40 to 50%.
    `RECORD_MAX_GB=1`. The `argus-retention.timer` (systemd) in the old
    "Node B clean shutdown" note is gone.
13. **Node B.** `sudo systemctl restart argus-node` from the old notes does
    not work on B (no sudo, no service). Use `~/start-argus.sh`.
14. **Cloud Connect.** New: nodes can upload event clips to
    `central_server/events_server.py` on :8095. Nodes currently point at the
    hotspot laptop (`172.20.10.6`).
15. **Threat stage.** `THREAT_ENABLED=true` on every node (weights
    `models/threat-yolo11s.pt`). It lowers FPS while there is motion.
16. **Enclosures.** V2 is the final enclosure. C is in V2; A and B move on
    11-16. B overheated in V01 (82.6 C).
17. **SSH.** Use `C:\Users\colab\.ssh\id_ed25519_argus` with its full path.
    Node C's user is `argus3`, not `viccia`.
