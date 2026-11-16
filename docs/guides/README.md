# ARGUS Quick Start (guides as of 2026-11-15)

These guides describe how ARGUS actually runs today: three Raspberry Pi 5
camera nodes (A, B, C), all on a Hailo-10H, all running branch
`deploy/demo-2026-11-13` (commit `9d3c92f`), plus one console (dashboard) on
Gio's PC at http://localhost:3004 that shows all three.

Anything marked **(verify)** was not checked against the code or the live
nodes when this was written. Everything else was checked on 2026-11-15/16,
read-only, against the code and the running nodes.

No passwords, tokens or keys are written in any guide. Guide 04 says where
each one lives.

## The guides

| # | Guide | Use it when |
|---|---|---|
| 01 | [Node setup from a fresh card](01-node-setup.md) | Building or rebuilding a node |
| 02 | [Wi-Fi, networks and finding a node's IP](02-wifi-and-network.md) | Moving a node to a new network, or you lost its address |
| 03 | [Connecting nodes to the dashboard](03-dashboard-and-nodes.md) | Running the console, adding a node, Cloud Connect |
| 04 | [Passwords, logins and tokens](04-passwords-and-tokens.md) | Setting or resetting any login |
| 05 | [Labeling (swipe, human vs auto)](05-labeling.md) | Producing training labels |
| 06 | [Running a federated round](06-federated-round.md) | Training all nodes together |
| 07 | [Daily ops and troubleshooting](07-daily-ops-and-troubleshooting.md) | Shutting down, restarting, logs, heat, Node B |
| | [What changed since the old guides](WHAT-CHANGED.md) | You used the October guides before |
| | [Node table template](NODES.example.md) | Recording each node's IP, user and hostname |

The October guides (what ARGUS is, what it detects, developer notes) are
kept in [`../archive/guides-2026-10/`](../archive/guides-2026-10/). Their
background chapters are still correct; their setup steps are not.

In the commands, `<A-ip>`, `<B-ip>`, `<C-ip>` and `<user>` stand for the
values in your node table ([NODES.example.md](NODES.example.md)). The filled
table is kept out of git because this repo is public.

## Five-minute start (everything already built)

1. **Power the nodes.** Plug in A, B and C. Wait about 2 minutes.
   - A and B start ARGUS from a crontab line about 30 s after boot.
   - C starts ARGUS from its systemd service.
   - Node B's autostart is unreliable. If B does not answer after 3
     minutes, see [guide 07, Node B](07-daily-ops-and-troubleshooting.md#5-node-b-workaround).
2. **Check each node answers.** On the PC, in Git Bash:
   ```bash
   for ip in <A-ip> <B-ip> <C-ip>; do echo "$ip $(curl -s -m 5 http://$ip:8000/api/status | head -c 120)"; done
   ```
   You should see `"accelerator":"Hailo-10H"` and `"node":"Node A"` (B, C) for each.
3. **Start the console** (PowerShell):
   ```powershell
   cd C:\Users\colab\Documents\argus-dashboard
   npx next dev -p 3004
   ```
   Leave that window open.
4. **Sign in** at http://localhost:3004 with the dashboard login
   ([guide 04](04-passwords-and-tokens.md#1-dashboard-login)).
5. **Click "All nodes".** You should see three cards (Camera 1, 2, 3), each
   online with a picture that refreshes every few seconds.

If a card is red ("Node offline"), go to [guide 02](02-wifi-and-network.md#3-find-a-nodes-ip)
to find its IP, then [guide 03](03-dashboard-and-nodes.md#4-add-or-change-a-node).

## The system on one page

```
  Node A (Pi 5 + Hailo-10H + USB C310 webcam)  :8000 ┐
  Node B (Pi 5 + Hailo-10H + Camera Module 3)  :8000 ├──> Console on Gio's PC :3004
  Node C (Pi 5 + Hailo-10H + Camera Module 3)  :8000 ┘    (Next.js, argus-dashboard)

  Federated round: run-round.sh on the PC starts the aggregator on Node C :8080,
  then asks A, B and C to join. The console's "Run federated round" button runs it.

  Cloud Connect (optional): nodes upload event clips to an events server on :8095.
```

| Thing | Where |
|---|---|
| Node code | GitHub `Gvictome/argus`, branch `deploy/demo-2026-11-13`, in `~/argus` on each Pi |
| Node settings | `~/argus/deploy/node.env` on each Pi (git-ignored) |
| Console code | `C:\Users\colab\Documents\argus-dashboard` (branch `master`, 2a1cbc0) |
| Console settings | `C:\Users\colab\Documents\argus-dashboard\.env.local` (git-ignored) |
| Round scripts | `C:\Users\colab\ARGUS\run-round.sh` and `run-round-console.sh` |
| Round logs | `C:\Users\colab\ARGUS\logs\` |
| SSH key for the nodes | `C:\Users\colab\.ssh\id_ed25519_argus` |

## Known gaps (read before relying on ARGUS)

- The class-weighted training fix used in the 11-15 round is an
  **uncommitted edit** to `src/federated/head.py` on all three nodes. It is
  not in git yet. A freshly built node will not have it ([guide 01, step 9](01-node-setup.md#9-copy-the-fl-training-fix-until-it-is-merged)).
- All three nodes run with `AUTH_REQUIRED=false` (open on the LAN). The Gate B
  security fixes (`fix/gate-b`) are not in `9d3c92f`. Do not expose a node
  beyond a private network until both are fixed ([guide 04](04-passwords-and-tokens.md)).
- Node B's SD card is failing. Replace it ([guide 07](07-daily-ops-and-troubleshooting.md#5-node-b-workaround)).
