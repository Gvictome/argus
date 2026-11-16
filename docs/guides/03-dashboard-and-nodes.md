# 03. Connecting nodes to the dashboard (console)

The console is a Next.js app that runs on Gio's PC and shows every node.
It signs in to the nodes itself; your browser only ever talks to the console.

| | |
|---|---|
| Code | `C:\Users\colab\Documents\argus-dashboard`, branch `master` (2a1cbc0). Also in PR `adam9798/argus-dashboard#2` |
| Settings | `.env.local` in that folder (git-ignored, holds secrets) |
| Address | http://localhost:3004 |
| Handover notes | `HANDOVER.md` in that folder |

Each node also serves its own simple page at `http://<node-ip>:8000/dashboard`.
The console is the one to use.

## 1. First-time install (once per PC)

Needs Node.js (installed on Gio's PC). In PowerShell:
```powershell
cd C:\Users\colab\Documents\argus-dashboard
npm ci
```

## 2. Start the console

```powershell
cd C:\Users\colab\Documents\argus-dashboard
npx next dev -p 3004
```
You should see `Ready` and `Local: http://localhost:3004`. Leave the window
open; closing it stops the console. To log to a file instead:
`npx next dev -p 3004 > $env:TEMP\argus-console-3004.log 2>&1`

Stop it: Ctrl+C in its window, or from any PowerShell:
```powershell
Get-NetTCPConnection -LocalPort 3004 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess }
```

## 3. Sign in and look around

1. Open http://localhost:3004 in Chrome.
2. Sign in with the **dashboard login** (one login for all nodes; not the Pi
   password). Where it lives: [guide 04](04-passwords-and-tokens.md#1-dashboard-login).
3. The tab bar picks the node (Camera 1 = Node A, Camera 2 = Node B, Camera 3 = Node C).

| Page | What it is |
|---|---|
| `/dashboard` | Side-by-side console, all nodes |
| **All nodes** (`/dashboard/nodes`) | One card per node: still picture (refreshes every few seconds), online/offline, FPS, Hailo or CPU, model version, sample count |
| **Live** (`/dashboard/live`) | Live video for the selected node, event list, event playback (`?event=<id>`) |
| Alerts, **Thermal** | Alerts; SoC temperature and throttling per node |
| **Label** (`/dashboard/label`) | Labeling screen and review queue ([guide 05](05-labeling.md)) |
| **Swipe** (`/dashboard/swipe`) | Swipe labeling game ([guide 05](05-labeling.md)) |
| **Federated** (`/dashboard/federated`) | Label counts, round results, Run round button ([guide 06](06-federated-round.md)) |

## 4. Add or change a node

1. Open `C:\Users\colab\Documents\argus-dashboard\.env.local` in VS Code.
2. Edit the `ARGUS_NODES` line. Format: `Label|Node name=http://ip:8000`,
   comma separated, one entry per node:
   ```
   ARGUS_NODES=Camera 1|Node A=http://<A-ip>:8000,Camera 2|Node B=http://<B-ip>:8000,Camera 3|Node C=http://<C-ip>:8000
   ```
   - The label before `|` is what the console shows.
   - The node id comes from the name after it (`Node A` becomes `node-a`).
     Keep names stable: saved console data (swipe ledger, test set) is keyed
     by that id.
3. If the node has `AUTH_REQUIRED=true` and a different login from the
   others, add it to `ARGUS_NODE_CREDS` ([guide 04](04-passwords-and-tokens.md#3-node-app-login-argus-admin)).
4. Save, then **restart the console** (section 2). It reads `.env.local`
   only at start.

## 5. Confirm all three appear and stream

1. Click **All nodes**. You should see three cards, all online, each with a
   picture that changes every few seconds, "Hailo" and an FPS above 0.
2. Each card says how the console is signed in to that node: "no sign-in
   needed" (auth off on the node, true for A, B and C today), "signed in", or
   "sign-in rejected" in red with the reason.
3. Click **Open this node** on each card. The Live page should play live
   video. The grid shows stills on purpose: a browser only allows about 6
   open connections per site, so 3+ live streams would freeze the page.
4. Optional check from Git Bash (does not need the console):
   ```bash
   for ip in <A-ip> <B-ip> <C-ip>; do curl -s -m 5 -o /dev/null -w "$ip snapshot %{http_code}\n" http://$ip:8000/api/camera/snapshot; done
   ```
   Want `200` for each.

Last checked 2026-11-16: A, B and C all answered `/api/status` with
`"accelerator":"Hailo-10H"`, and the console was listening on :3004.

## 6. Cloud Connect (optional)

Cloud Connect uploads short event clips (20 s, H.264) from the nodes to a
central **events server**, so they survive the node's own clean-up.

- Server: `central_server/events_server.py` in this repo, port **8095**.
  Clips are stored in `Dropbox\gio\Athena Files\03 ARGUS\events\<node>\<date>\`;
  ones you save go to `events-saved\`. Unsaved clips are deleted after 30 days.
- It ran on **the laptop** (hotspot address `172.20.10.6`). It is **not**
  running on the desktop PC, and the desktop console (master 2a1cbc0) has
  **no Events tab**; the Events tab is in the laptop's console branch. (verify on the laptop)

Start the server (on the machine that will receive clips):
```powershell
cd <argus repo>
.venv\Scripts\python.exe central_server\events_server.py
```
You should see Uvicorn running on `0.0.0.0:8095`. Its upload token is read
from `ARGUS_EVENTS_TOKEN` or the file `%USERPROFILE%\.argus\events_token`
([guide 04](04-passwords-and-tokens.md#5-cloud-connect-token)).

Point a node at it: in the node's `deploy/node.env`
```
CLOUD_URL=http://<server-ip>:8095
CLOUD_TOKEN=<same token as the server>
```
then restart ARGUS on the node ([guide 07](07-daily-ops-and-troubleshooting.md#3-restart-argus-on-a-node)).
Today all three nodes point at `http://172.20.10.6:8095` (the hotspot laptop),
so at home their clips wait in the node's queue (`media/cloud_queue`, capped
by `CLOUD_QUEUE_MAX_MB`) until that server is reachable, and daily compaction
deletes queued clips older than 2 days.

Which event types upload is set per node in the laptop console's Events tab
("Uploaded event types"). Vehicles are off by default. `CLOUD_EVENT_TYPES`
in node.env is only the fallback before the node first reaches the server.

Check a node's upload state (the `cloud` block):
```bash
curl -s http://<node-ip>:8000/api/clips | grep -o '"cloud":.*' | head -c 300
```

To turn Cloud Connect off on a node, delete the `CLOUD_URL` line and restart.

## 7. The central_server docker stack (not used for the current rounds)

`central_server/docker-compose.yml` runs a standalone FL aggregator
(`fl_aggregator.py`, ports 8080/8090), Prometheus (9090), Grafana (3000) and a
Cloudflare tunnel. **Today's federated rounds do not use it**: the round
script starts a one-off aggregator on Node C instead ([guide 06](06-federated-round.md)).
If you do start it (`docker compose up -d` in `central_server`), change the
Grafana default login listed at the top of that file, and set
`ARGUS_AUTH_TOKEN`. (verify; not run for these guides)

## If it breaks

| Symptom | Fix |
|---|---|
| Login page says sign-in is not set up | `DASHBOARD_PASSWORD` missing from `.env.local`; add it and restart |
| A card says "Node offline" | Check the node answers (`curl http://<ip>:8000/api/status`). If it does, its IP in `ARGUS_NODES` is wrong; fix and restart. If not, [guide 07](07-daily-ops-and-troubleshooting.md) |
| Only some nodes show | The console was started before `.env.local` was edited, or with `ARGUS_NODES` set in the shell environment. Close every console window and start it fresh |
| "sign-in rejected" in red | The node has auth on and the node login in `.env.local` is wrong ([guide 04](04-passwords-and-tokens.md#3-node-app-login-argus-admin)). It retries at most every 2 minutes |
| Picture but no live video | Too many live tabs open; close other Live tabs |
| Port 3004 already in use | A console is already running. Use it, or stop it (section 2) |
| Cloud clips never arrive | The server isn't running or `CLOUD_URL` points at an old IP; the clips wait in the node's queue meanwhile |
