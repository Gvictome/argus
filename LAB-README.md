# ARGUS Lab: what we're working on next

Branch `lab/identity-and-signup` (local only), worktree `argus-lab`. Two desktop prototypes that
run fully isolated from the live system. **Optional for Sunday's demo**: show them after the main
demo as "what's next", or skip them. Nothing here touches the Pi nodes, the live dashboard, or
any default port.

| | Prototype | One command | Shows |
|---|---|---|---|
| 1 | **Who is it?** Familiar vs unfamiliar person | `lab\run_identity_demo.ps1` | annotated video + screenshots, metrics |
| 2 | **Sign up and add a camera** | `lab\run_signup_demo.ps1` | browser console at http://127.0.0.1:8150 |

Run both from the worktree root (`C:\Users\colab\prometheus_workspace\argus-lab`) in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File lab\run_identity_demo.ps1      # ~10 s once cached
powershell -ExecutionPolicy Bypass -File lab\run_signup_demo.ps1        # opens the browser
powershell -ExecutionPolicy Bypass -File lab\stop_signup_demo.ps1       # when finished
```

Everything already ran on this PC, so `lab_data/` holds the models, footage, cache and outputs
(gitignored). On a fresh checkout the first identity run builds `.venv-lab`, downloads OSNet
(3 MB) and `vtest.avi` (8 MB), and runs one YOLO pass (minutes on CPU, cached after).

---

## 1. Who is it? (identity prototype)

**The pitch (30 s):** "Today ARGUS learns what is *normal behaviour* at each camera: where people
walk, how long they stay, what time it is. It doesn't know *who* someone is. Next, each node keeps
a small on-device gallery of the people who live there. Every person track gets a body-appearance
fingerprint, and the node checks it against that gallery. Strangers are flagged as unfamiliar,
and that gets combined with the behaviour score. A resident at 2 a.m. is a heads-up; a stranger
at 2 a.m. is an alert. The fingerprints never leave the camera. Federated learning still only
shares model weights."

**What to show:**

1. `lab_data\identity\run_0230\annotated.mp4` (the night run). Blue boxes are enrolled residents
   with a similarity score, red boxes are unfamiliar people with HIGH threat, and pink means
   enrolling. Banner: "embeddings stay on node".
2. The same clip at 14:00, `lab_data\identity\run_1400\annotated.mp4`: the same strangers are
   amber/MEDIUM and the residents are LOW. Only the time of day changed, so this is identity and
   behaviour working together.
   Stills, if video is awkward: `docs\lab\night_shot_*.jpg` and `docs\lab\day_shot_*.jpg`.
3. `docs\lab\identity_roc.png`: the learned model (OSNet) against a colour-histogram baseline.

**Numbers you can quote (with the caveat):**

* Same-vs-different person on the lab clip: **AUC 0.96, and 96% of same-person pairs accepted
  at a 5% false-accept rate** (OSNet + centring). The colour-histogram baseline gets AUC 0.85 and
  35%.
* Model: OSNet x0.25, 0.2 M parameters, 0.9 MB, **5 ms per person crop on this desktop CPU**
  (Pi 5 estimated at 15-25 ms, not measured yet).
* Demo run: 32 people tracks, 4 enrolled residents. Night: 19 HIGH (all strangers), 13 MEDIUM
  (residents). Day: 17 LOW, 14 MEDIUM, 1 HIGH.
* **Caveat to say out loud:** one public sample clip, same clothes, seconds apart. Real numbers
  need several days of footage of the same people; that is the next step.

Details: `docs\lab\identity_metrics.md`, design and privacy in `DESIGN-identity-and-signup.md`.

---

## 2. Sign up and add a camera (console prototype)

**The pitch (30 s):** "Right now the dashboard has one shared login. This is the multi-user
version: you create an account for your site, click Add node, and get a one-time code. The camera
redeems it for its own token, which you can revoke at any time. Then the Identity tab shows who
is enrolled and every unfamiliar alert, with names and scores only, never images or
fingerprints."

`run_signup_demo.ps1` starts the console on **127.0.0.1:8150** (own DB in `lab_data\console\`),
creates a demo account, mints a claim code, and starts a **simulated node** that claims it and
replays the identity prototype's night events.

**Sign in:** `demo@argus-lab.example` / `argus-lab-demo` (lab-only account in a throwaway DB).

**What to show (2 min):**

1. Sign-in page (or the *Create account* tab: org name, email, password).
2. **Nodes:** `lab-node-1` is ONLINE with its camera, "4 enrolled" and the model. Click
   **+ Add node** to show the one-time code and the command a new node would run. Optionally run
   that command in a second terminal and watch a second node appear.
3. **Identity (lab):** counters (32 events, 19 unfamiliar, 19 high), the enrolled-people list
   ("Names only. Appearance embeddings stay on each node"), and the event table with
   UNFAMILIAR / HIGH rows. Filter Level = high.
4. Optional: **Revoke** the node. Its token stops working immediately (the fake node exits on its
   next heartbeat).

Hands-on version instead of seeded: `lab\run_signup_demo.ps1 -Manual`. Sign up yourself, click
Add node, paste the shown `python -m lab.fake_node ...` command in a second terminal.

Optional Docker path (not needed, not run on this PC because the Docker engine was off):
`docker compose -p argus-lab -f central_server/docker-compose.lab.yml up -d --build` (lab ports
8150 / 8180 / 8190, lab container names and volumes).

---

## Isolation checklist (what this branch does not do)

* No SSH, API calls or file copies to any node (10.0.0.129, 10.0.0.139, node A).
* `argus` and `argus-swipe` untouched; no existing branch changed; nothing pushed.
* Ports: only 127.0.0.1:8150 (checked with netstat before binding; the script refuses a busy
  port). Docker option: 8150/8180/8190.
* Separate data: `lab_data\` (console DB, gallery DBs, caches, models) and a separate venv
  `.venv-lab`; both gitignored.

## Files

```
src/identity/            embedder (OSNet ONNX / torch / histogram), gallery, tracks, threat fusion, privacy guards
lab/identity_pipeline.py detect + track + embed + cache          lab/identity_demo.py    demo video/events
lab/identity_metrics.py  metrics + ROC                           lab/behaviour.py        existing head -> P(anomaly)
lab/console/             FastAPI console + SQLite + static page  lab/fake_node.py        simulated node
lab/run_*.ps1, stop_signup_demo.ps1, fetch_reid_weights.py, demo_seed.py, requirements-lab.txt
central_server/docker-compose.lab.yml, lab/console/Dockerfile
tests/lab/               78 tests (identity + console), no model weights needed
docs/lab/                metrics, ROC, demo stills, console screenshots, TEST_RESULTS.md
DESIGN-identity-and-signup.md
```
