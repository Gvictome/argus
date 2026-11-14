# DESIGN: identity (familiar vs unfamiliar) + dashboard sign-up

Branch `lab/identity-and-signup`, based on `deploy/cloud-swipe` @ f7d2079. Lab prototypes only:
nothing here is wired into the live node pipeline, the live dashboard or the real nodes.

---

## 1. Why

Today the federated head learns from 19 behaviour features per event (class, box geometry,
motion, dwell, time of day, weekday, confidence) and decides whether an event is *routine for
this camera*. It never knows **who** the person is. A resident taking the bins out at 23:00 and a
stranger doing the same thing look identical to it. Owners care about exactly that difference.

The prototypes add two things:

1. **Identity on the node**: an appearance embedding per person track, a per-site gallery of
   enrolled ("familiar") people, open-set matching so anyone else is "unfamiliar", and a threat
   score that fuses identity with the existing behaviour score.
2. **Accounts in the cloud console**: orgs, sign-up/login, adding a node with a claim code,
   per-node tokens, and a lab view that shows enrolled people and unfamiliar alerts.

---

## 2. Prototype 1: identity

### 2.1 Pipeline (per camera, on the node)

```
frame -> YOLOv8n person boxes -> tracker id (ByteTrack in the lab / existing tracker on node)
      -> crop (>= 48 px tall) -> OSNet x0.25 -> 512-d embedding (L2-normalised)
      -> per-track running mean (>= 3 good crops before deciding)
      -> Gallery.match(): centred cosine vs enrolled exemplars, open-set threshold + margin
      -> familiar(person_id) | unfamiliar
behaviour head (unchanged, 19 features) -> P(anomaly)
fuse(identity, behaviour) -> threat score + level (low / medium / high) + plain-English reason
event (scalars only) -> console
```

Code: `src/identity/` (`embedder.py`, `gallery.py`, `tracks.py`, `threat_fusion.py`,
`privacy.py`). The lab driver is `lab/identity_pipeline.py` + `lab/identity_demo.py`, and the
behaviour score comes from the existing `src/federated/head.py` via `lab/behaviour.py`.

### 2.2 Model choice: OSNet x0.25 (MSMT17), run with ONNX Runtime

| Option | Size | Desktop CPU, 1 thread | Notes |
|---|---|---|---|
| **OSNet x0.25, ONNX Runtime** (chosen) | 0.2 M params, 0.87 MB ONNX | **4.5 ms/crop** (5.2 ms incl. preprocessing, measured over 4,449 crops) | Trained for person re-ID (MSMT17). Same outputs as torch (max diff 8e-6) |
| OSNet x0.25, eager PyTorch | same | ~130 ms/crop | Depthwise convs are slow in eager mode; torch is only used to export |
| OSNet x1.0 | 2.2 M params | roughly 4x x0.25 | Better accuracy; the next step if x0.25 is too weak on real footage |
| HSV colour histogram (baseline) | 0 | 0.5 ms/crop | No learning. Kept to show what the model buys |
| ArcFace faces (`src/detection/face_recognition.py`, deprecated) | large | — | Needs a visible face; at yard distances faces are often 10-20 px. Body re-ID also works from behind |

**Pi 5 estimate, not measured** (this branch does not touch the nodes): a Cortex-A76 core is
typically 3-4x slower than this desktop core on small CNNs, which gives **about 15-25 ms per
crop, single thread**. With a decision after 3 crops and about one embed per track per 0.5 s,
that is a small fraction of one core at normal foot traffic. onnxruntime ships aarch64 wheels,
so the node needs no torch for this. A later option is compiling OSNet for the Hailo
accelerator, the same path the detector is taking.

### 2.3 Enrollment and the gallery

* One gallery per site, a node-local SQLite file (`people`, `exemplars`, `meta`). Up to 32
  exemplars per person, picked by farthest-point sampling so they stay diverse (front and back,
  coat and no coat). Re-enrolling adds to the same person.
* **Enrollment flow (proposed for production):** the owner picks a recent track in the node UI,
  or walks past the camera for about 10 s with "enroll" held, and names it. Crops are embedded
  on the node and discarded; only embeddings are kept.
* **Open-set rule:** familiar only if the best similarity is >= threshold **and** beats the
  runner-up person by >= margin (0.03). Ambiguity resolves to *unfamiliar*, because a wrong
  "familiar" suppresses an alert, which is the dangerous error. The lab threshold (0.475) is the
  5% false-accept point measured on the clip.
* **Centring:** OSNet features come out of a ReLU, so all crops share a big common component and
  raw cosines crowd near 0.8-0.95. The gallery subtracts a site mean (the average embedding of
  everyone the camera has seen) before the cosine. On the lab clip this lifts TAR at 5% FAR
  from 0.85 to 0.96. The mean averages over everyone, identifies nobody, and stays on the node.
* **Forget:** `Gallery.forget(person_id)` deletes the person and every exemplar (right to be
  forgotten). Track embeddings are dropped as soon as the track closes.

### 2.4 Threat fusion

`src/identity/threat_fusion.py`, a noisy-OR of behaviour b, unfamiliarity u and their interaction
b·u, damped by 0.55 for familiar people:

| | routine behaviour | unusual behaviour |
|---|---|---|
| **familiar** | low | low / medium |
| **unfamiliar** | medium at most | **high** |

It is a rule, not a learned model, on purpose. There are no labelled threat outcomes yet, and a
rule is explainable: every event carries `reason`, e.g. "unfamiliar person + unusual behaviour".
Once owners confirm or dismiss alerts in the dashboard, those labels can fit the weights. That
would be a 4-parameter logistic model, small enough to federate.

### 2.5 Results (lab footage)

The full table is in `docs/lab/identity_metrics.md`. On `vtest.avi` (OpenCV's public pedestrian
sample, 79 s, 26 tracks with enough crops), with negatives taken from people visible in the
same frame, so certainly different:

| Embedder | AUC | TAR @ FAR 5% |
|---|---|---|
| OSNet x0.25 + centring | 0.955 | **0.96** |
| OSNet x0.25 raw | 0.971 | 0.85 |
| colour histogram | 0.855 | 0.35 |

Demo run (4 residents enrolled, everyone else a stranger): 32 track events, 13 familiar and 19
unfamiliar. At a simulated 14:00 that gives 17 low, 14 medium and 1 high. At a simulated 02:30
it gives 0 low, 13 medium (all familiar) and 19 high (all unfamiliar). Same people and same
footage; only the time of day changed. That is the behaviour head and identity working together.

**Limits, stated plainly:** one clip, same clothes, seconds apart, and pseudo-identities from the
tracker. The secondary open-set numbers in the metrics doc are much lower because ByteTrack splits
walkers into several ids, so a resident's second fragment counts as a stranger. Of the 9
non-resident tracks matched to a resident in the demo, 3 sit on space-time fragment chains of
that resident; the other 6 cannot be verified without labels. **A real number needs multi-day
footage of the same enrolled people** (MEVA's recurring actors across days, or 2-3 days of node
recordings with consenting volunteers).

---

## 3. Privacy design

| Data | Where it lives | Leaves the node? |
|---|---|---|
| Video frames, person crops | node RAM only (crops discarded after embedding) | **No** |
| Appearance embeddings (track and gallery) | node RAM / node SQLite gallery | **No** |
| Site mean embedding | node SQLite gallery | **No** |
| Behaviour head weights | node | Yes: federated round (as today) |
| Identity event: display name, person_id, similarity, behaviour, threat, level, reason, timestamps | node -> console | Yes, scalars only |
| Roster: display name, person_id, exemplar count, enrolled_at | node -> console | Yes |

Enforced in code, not only by convention:

* `privacy.assert_weights_only(payload, head_shapes)` rejects any FL payload that is not exactly
  the head's tensors (an appended embedding matrix or a swapped array fails). At merge time it
  wraps `NodeHeadClient.get_parameters` (`src/federated/node_client.py`).
* `privacy.sanitize_console_event` is a typed allow-list. Scores must be finite numbers in range,
  `level` is an enum, `track_id` is an int, `ts` is ISO-8601, and every string matches a short,
  narrow pattern (no `/` or `=`, at most 64 characters; `reason` at most 120). That blocks
  vectors, blobs and base64 smuggled as text, and stops a non-finite value from poisoning the
  console. The fake node runs it before sending, **and** the console runs it again on receipt
  (HTTP 422). Heartbeat status is an allow-listed model too. Residual risk: a determined node
  could still leak a few bits per event through names; the real control is that the node
  software is ours.
* Federated rounds are unchanged: the identity layer adds no parameters to the head. Identity
  is deliberately **not** federated. Who lives at house A means nothing at house B, and sharing
  gallery-derived updates would leak it. If the embedder is ever fine-tuned federatedly, that
  needs its own threat model (gradient inversion) and secure aggregation first.
* Consent: enrolled people are named by the owner, and the UI should say that enrollment stores
  a body-appearance template on the device. Biometric-privacy rules (e.g. Illinois BIPA, GDPR
  art. 9) need a real legal check before any deployment beyond the lab.

---

## 4. Prototype 2: accounts, claim codes, per-node tokens

Code: `lab/console/` (FastAPI + SQLite + one static page), `lab/fake_node.py`.

```
owner browser --(sign up / log in, Bearer session)--> console (SQLite: orgs, users, sessions,
                                                        claim_codes, nodes, identity_events, roster)
owner clicks "Add node" -> one-time code XXXX-XXXX (15 min, single use, hashed at rest)
node: POST /api/node/claim {code} -> node_id + node token "argn_..." (shown once, hashed at rest)
node: X-Node-Token on heartbeat / identity-events / roster
owner: Revoke -> token dead immediately
```

* Passwords use PBKDF2-SHA256 with 200k iterations and a per-user salt. Session tokens are 32
  random bytes, stored as SHA-256, with a 12 h expiry. Login returns the same message and costs
  the same hashing work for an unknown email as for a wrong password.
* Claim codes use 8 characters from a 31-symbol alphabet (no 0/O/1/I/L). They are single use
  and expire in 15 minutes. Redemption is atomic (mark used + create node in one transaction).
* Rate limits: sign-up/login 10 per minute per IP, claim 10 per minute per IP (in-memory here;
  Redis or the DB in production).
* Tenancy: every tenant query filters on `org_id`. Revoke checks node and org together, so
  another org's node id returns 404. Covered by tests.
* The UI renders every server string via `textContent`, so a hostile node name cannot inject
  markup. The session token sits in `sessionStorage`; production should use an HttpOnly cookie
  plus CSRF protection.

**Lab runtime:** plain processes on 127.0.0.1:8150 with their own DB in `lab_data/console/`.
`central_server/docker-compose.lab.yml` is an optional Docker path. It reuses the existing
aggregator image on lab ports 8180/8190 with lab container names and volumes, next to the
console image. The compose file validates (`docker compose config`), but the images were **not
built or run** because the Docker engine was not running on the lab PC.

---

## 5. How this merges into main later

Small, reversible steps. Each is its own PR behind a flag, default off.

1. **`src/identity/` as-is**, not imported by the live pipeline; `tests/lab/test_identity.py`
   moves to `tests/`. Zero runtime change.
2. **Node integration** behind `IDENTITY_ENABLED=false`:
   * in `src/federated/collector.py` (`EventCollector.observe`), for each person detection with a
     track id: crop -> `OnnxOSNetEmbedder` (batched per frame) -> `TrackEmbeddings.add`; on track
     close (`_emit`), `Gallery.match` + `fuse`, and add `identity`, `similarity` and `threat` to
     the event row;
   * the gallery file sits next to the event DB; centring uses a running mean (EMA) over every
     person track, which stores no individual;
   * wrap `NodeHeadClient.get_parameters` with `assert_weights_only`.
3. **Node UI:** enroll-from-track and forget buttons; familiar name or UNFAMILIAR on the live
   stream overlay (`src/detection/annotate.py`).
4. **Cloud:** fold `lab/console` accounts into the events server / dashboard backend. Replace
   the single shared `ARGUS_EVENTS_TOKEN` with per-node tokens from claim codes (keep the old
   token as a fallback during migration), move sessions to HttpOnly cookies, and use Postgres if
   multi-instance.
5. **Dashboard:** the React dashboard (separate repo) gets Sign up, Add node and an Identity tab
   that mirrors `lab/console/static/index.html`.

Not merged: the `lab/` drivers, `.venv-lab`, the vtest footage, and the sim-trained behaviour
head (on a node the federated weights are used).

---

## 6. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Clothing changes day to day; body re-ID drifts | residents flagged unfamiliar (alert fatigue) | multi-day exemplars, auto-enroll suggestions ("seen 5 days running, is this someone you know?"), optional face embedding when the face is big enough |
| Wrong "familiar" on a stranger in similar clothes | missed alert | margin rule, ambiguity -> unfamiliar, threshold set from FAR, familiar damping still lets very odd behaviour reach medium |
| Numbers from one easy clip | over-claiming in a demo | metrics doc states the caveats; present as "what we're working on next", not a result |
| Biometric data regulation | legal | on-device only, consent at enrollment, forget button, legal check before deployment |
| Pi CPU budget with detector + embedder | dropped frames | ONNX x0.25 at ~15-25 ms est.; embed at most every few frames per track; Hailo later |
| Tracker id switches | identity flicker | decide on the track mean, not per frame; re-link fragments by appearance |
| Console auth is lab-grade | account takeover if exposed | stays on 127.0.0.1; before production: cookies + CSRF, email verification, password reset, shared rate limiter, audit log |

---

## 7. What is stubbed

* Footage: one public sample clip with no identity ground truth (pseudo-labels plus
  co-occurrence negatives). No MEVA video is on this PC, only annotations.
* The behaviour head is trained on the simulator's "yard" site (`sim/workload.py`), not on node
  weights.
* Enrollment is scripted: the 4 longest tracks become Residents A-D, enrolled from the first 40%
  of their own track. There is no enrollment UI.
* The fake node replays recorded events; it does not run the pipeline live.
* Console: no email verification, password reset, invites, multi-user orgs or cookie sessions.
* Docker path: config validated, not run.
* Pi 5 timing: estimated, not measured (no node access, by design).
