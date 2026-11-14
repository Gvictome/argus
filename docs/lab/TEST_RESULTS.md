# Lab branch test results (2026-11-14)

Worktree `argus-lab`, branch `lab/identity-and-signup`, base `deploy/cloud-swipe` @ f7d2079.

## New tests: `tests/lab/` — 78 passed

```
python -m pytest tests/lab -q
78 passed in 46.18s
```

* `test_identity.py` (37): gallery open-set matching, ambiguity -> unfamiliar, exemplar cap,
  re-enroll, forget, persistence and dimension guard, site-mean centring; track aggregation;
  threat-fusion quadrants and bounds; FL payload guard (appended / swapped arrays rejected);
  console-event allow-list (vectors, blobs, base64, non-finite, out-of-range, bad enum
  rejected); histogram embedder; crop clipping.
* `test_console.py` (41): sign-up/login/logout, validation, same response for unknown email
  and wrong password, rate limits, session expiry, secrets hashed at rest; claim flow,
  single-use and expired codes, forged and revoked tokens; cross-org isolation; event
  ingest/dedupe/counts/roster; privacy filter on ingest; malformed scalars (Infinity/NaN)
  rejected without breaking the view; heartbeat status allow-list; roster dedupe; security
  headers; static page uses textContent only.

No model weights are needed; they run under the repo's normal Python.

## Existing suite

| Run | Tree | Result |
|---|---|---|
| Baseline | f7d2079, before any lab file existed | **650 passed, 4 failed, 4 skipped** (29 min 30 s) |
| Final | f7d2079 + this branch | **not completed**: Claude Code stopped the run because the PC ran low on memory (not a test failure). Not restarted, to leave memory for other work on the PC |

The 4 baseline failures were present before this branch:

* `tests/test_clip_keeper.py::TestEndpoint::test_clip_is_served_with_range_and_listed_on_the_event`
* `tests/test_cloud_connect.py::test_queue_survives_server_down_and_keeper_delete`
* `tests/test_federated_infra.py::TestVideoIngest::test_an_unknown_label_is_rejected`
* `tests/test_router_auth.py::test_every_mounted_http_route_is_guarded_or_allowlisted`

Why the existing suite is unaffected: the branch changes no existing source file. It only adds
new files (`src/identity/`, `lab/`, `tests/lab/`, docs, compose file) and appends 4 lines to
`.gitignore`. Nothing existing imports the new modules. To confirm, rerun when the PC is idle:

```
python -m pytest -q
```

Expected: 728 passed (650 + 78), the same 4 failed, 4 skipped.

## End-to-end checks (run by hand)

* `lab\run_identity_demo.ps1`: completed; 32 events per clock; outputs written.
* `lab\run_signup_demo.ps1`: console up on 127.0.0.1:8150; fake node claimed with a fresh
  code, 32/32 events accepted, roster sent; API returned `{"total":32,"unfamiliar":19,
  "familiar":13,"high":19,"medium":13,"low":0}` and `lab-node-1 online`; browser screenshots in
  `docs/lab/console_*.png` (the only console error was a favicon 404, since fixed).
* `lab\stop_signup_demo.ps1`: stopped the console; refuses PIDs whose command line is not ours.
* `docker compose -f central_server/docker-compose.lab.yml config`: valid. Images not built
  (Docker engine not running).
* Independent security review of the new code: no critical findings; 2 high-severity (a
  non-finite score or an oversized heartbeat could break an org's views) and 4 medium findings
  fixed, each with a regression test above.
