"""
Endpoints for the live federated trial, plus the dashboard compatibility shim.

Two separate concerns in one module because they are wired into the app the
same way and are both scaffolding for the same demo.

1. Federated trial -- capture samples off the live camera, label them, train
   the head, run a Flower round, see the result.
The dashboard's own contract lives in src/api/dashboard_routes.py.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.auth import require_auth
from pydantic import BaseModel, Field

from src.config import settings
from src.federated import model_state
from src.federated.features import ANOMALY, LABEL_NAMES, N_CLASSES, N_FEATURES
from src.federated.store import ReviewedLabelConflict
from src.federated.active import auto_label, score_rows
from src.federated.suggest import SuggestionStore, generate_suggestions

logger = logging.getLogger(__name__)

# Every federated endpoint reads or mutates the model and sample store, so the
# whole router sits behind require_auth (a no-op while AUTH_REQUIRED is false).
router = APIRouter(dependencies=[Depends(require_auth)])
BASE_DIR = Path(__file__).resolve().parents[2]

# In-process state for the trial. Deliberately not in the database: this is
# demo scaffolding with a session lifetime, and putting it in SQLite would
# imply a durability guarantee it does not have.
_state = {
    "round_proc": None,
    "round_started": None,
    "round_log": [],
    "round_dir": None,
    "round_result": None,
    "round_human_only": False,
    "last_metrics": None,
}


def _store(request: Request):
    s = getattr(request.app.state, "fl_store", None)
    if s is None:
        raise HTTPException(503, "Sample store not initialised (FL_ENABLED?)")
    return s


def _head(request: Request):
    h = getattr(request.app.state, "fl_head", None)
    if h is None:
        raise HTTPException(503, "Federated head not initialised")
    return h


# ============================================================================
# Samples
# ============================================================================

@router.get("/api/federated/samples", tags=["Federated"])
async def list_samples(request: Request, limit: int = 50):
    st = _store(request)
    return {"stats": st.stats(), "samples": st.recent(limit)}


class LabelRequest(BaseModel):
    label: int


@router.post("/api/federated/samples/{sample_id}/label", tags=["Federated"])
async def label_sample(sample_id: str, body: LabelRequest, request: Request):
    st = _store(request)
    if not 0 <= body.label < N_CLASSES:
        raise HTTPException(422, f"label must be 0..{N_CLASSES - 1}")
    try:
        found = st.set_label(sample_id, body.label)
    except ReviewedLabelConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    if not found:
        raise HTTPException(404, f"sample {sample_id} not found")
    return {"id": sample_id, "label": LABEL_NAMES[body.label], "stats": st.stats()}


# ============================================================================
# Suggestions: machine proposals, kept apart from labels
# ============================================================================

class GenerateSuggestionsRequest(BaseModel):
    # Events the console holds for its test set, which must never be pre-filled.
    exclude: List[int] = []


def _suggestion_store(st) -> SuggestionStore:
    return SuggestionStore(st.path.parent / "suggestions.jsonl")


@router.get("/api/federated/suggestions", tags=["Federated"])
async def list_suggestions(request: Request):
    """Current machine suggestions for events no person has reviewed.

    Reading never changes a label. A suggestion for an event reviewed since
    it was generated is dropped here, so review state has one source: the
    row itself.
    """
    st = _store(request)
    return _suggestion_store(st).current(st)


@router.post("/api/federated/suggestions/generate", tags=["Federated"])
async def generate(body: GenerateSuggestionsRequest, request: Request):
    """Recompute suggestions for every unreviewed event.

    Writes only the suggestions file. Never touches a label.
    """
    st, head = _store(request), _head(request)
    version = model_state.model_version(request.app)
    return await asyncio.to_thread(
        generate_suggestions, st, _suggestion_store(st), head,
        None if version == "untrained" else version, set(body.exclude))


SWIPE_QUEUE_MAX = 200


def _swipe_order(s: dict) -> tuple:
    """Least sure first; rule-only suggestions (no uncertainty) after, newest first."""
    u = s.get("uncertainty")
    return (u is None, -(u or 0.0), -int(s.get("n") or 0))


def _parse_exclude(raw: str) -> set:
    try:
        return {int(p) for p in raw.split(",") if p.strip()}
    except ValueError as exc:
        raise HTTPException(422, "exclude must be comma-separated event numbers") from exc


@router.get("/api/federated/swipe/queue", tags=["Federated"])
async def swipe_queue(request: Request, limit: int = 20, exclude: str = ""):
    """The dashboard's swipe deck: current suggestions joined to their events.

    Read-only. One card per unreviewed event that has a suggestion, least
    sure first, carrying what the card shows (still, clip, class) so the
    page needs one request per refill instead of one per event. `exclude`
    holds events the page skipped or just decided, so they never take a
    card's place in the batch.
    """
    from src.api.dashboard_routes import _event_from_row

    st = _store(request)
    head = getattr(request.app.state, "fl_head", None)
    keeper = getattr(request.app.state, "clip_keeper", None)
    skip = _parse_exclude(exclude)
    current = _suggestion_store(st).current(st)
    rows = {r.get("n"): r for r in list(st._rows)}
    open_ = [s for s in current["suggestions"] if s["n"] in rows]
    ordered = sorted((s for s in open_ if s["n"] not in skip), key=_swipe_order)
    limit = max(1, min(int(limit), SWIPE_QUEUE_MAX))
    cards = []
    for s in ordered[:limit]:
        ev = _event_from_row(rows[s["n"]], head, keeper)
        cards.append({
            "n": s["n"], "cls": ev["cls"], "zone": ev["zone"], "node": ev["node"],
            "ts": ev["ts"], "snapshot": ev["snapshot"], "clip": ev["clip"],
            "suggestion": {k: s.get(k) for k in (
                "label", "source", "confidence", "uncertainty",
                "rule_label", "model_label", "disagree")},
        })
    return {"remaining": len(open_), "generated_at": current["generated_at"],
            "labels": list(LABEL_NAMES), "cards": cards}


# ============================================================================
# Swipe console: active learning scores and confident auto-labels
# ============================================================================

def _live_version(request: Request) -> Optional[str]:
    version = model_state.model_version(request.app)
    return None if version == "untrained" else version


@router.get("/api/federated/scores", tags=["Federated"])
async def scores(request: Request, since: Optional[float] = None,
                 until: Optional[float] = None):
    """The live head's probabilities and uncertainty for every real event.

    Read-only. `since`/`until` are epoch seconds on the node's clock.
    """
    st, head = _store(request), _head(request)
    return await asyncio.to_thread(
        score_rows, st, head, _live_version(request), since, until)


class AutoLabelRequest(BaseModel):
    threshold: float = 0.95
    # The console's test set, which must never be labelled by the machine.
    exclude: List[int] = []
    since: Optional[float] = None
    until: Optional[float] = None
    dry_run: bool = False


@router.post("/api/federated/autolabel", tags=["Federated"])
async def autolabel(body: AutoLabelRequest, request: Request):
    """Machine-label unlabelled events the head is very sure about.

    Labels are origin=machine, reviewed=False, so human_only training never
    sees them, and they never replace a person's label.
    """
    st, head = _store(request), _head(request)
    try:
        return await asyncio.to_thread(
            auto_label, st, head, _live_version(request), body.threshold,
            body.exclude, body.since, body.until, body.dry_run)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


# Upper bound on synthetic rows per call: enough to train on, small enough
# that one request cannot fill a node's SD card (Gate B F3).
BOOTSTRAP_MAX_N = 20000


class BootstrapRequest(BaseModel):
    site: str = "driveway"
    n: int = Field(5000, ge=1, le=BOOTSTRAP_MAX_N)
    seed: int = 0


@router.post("/api/federated/samples/bootstrap", tags=["Federated"])
async def bootstrap_samples(body: BootstrapRequest, request: Request):
    """Seed the store from the simulator's generator.

    A short capture cannot produce enough labelled events to train on. Rows
    added here are tagged synthetic so they stay distinguishable from
    anything the camera actually saw.
    """
    st = _store(request)
    try:
        # Synchronous and slow (minutes at the default n on a Pi): run it in a
        # worker thread so the stream and other routes keep serving.
        n = await asyncio.to_thread(
            st.bootstrap, body.site, int(body.n), int(body.seed)
        )
    except KeyError as exc:
        # An unknown site is the caller's typo, not a server fault, and a
        # bare 500 does not say which sites exist.
        raise HTTPException(400, str(exc).strip('"')) from exc
    return {"added": n, "synthetic": True, "stats": st.stats()}


# ============================================================================
# Head
# ============================================================================

@router.get("/api/federated/head", tags=["Federated"])
async def head_status(request: Request):
    h = _head(request)
    st = _store(request)
    return {
        "params": h.n_params,
        "features": N_FEATURES,
        "classes": list(LABEL_NAMES),
        "samples": st.stats(),
        "last_metrics": _state["last_metrics"],
        "model": model_state.summary(request.app),
    }


@router.get("/api/federated/head/versions", tags=["Federated"])
async def head_versions(request: Request):
    """Accepted versions archived on this node, newest first."""
    _head(request)
    return {"live": model_state.model_version(request.app),
            "versions": model_state.list_versions(request.app)}


class RollbackRequest(BaseModel):
    label: str


@router.post("/api/federated/head/rollback", tags=["Federated"])
async def rollback_head(body: RollbackRequest, request: Request):
    """Make an archived version live again. Recorded as a new version."""
    _head(request)
    proc = _state["round_proc"]
    if proc is not None and proc.poll() is None:
        # A round finishing mid-rollback would gate its candidate against
        # whichever head happened to be live; make the operator wait.
        raise HTTPException(409, "a round is running; roll back after it finishes")
    try:
        return await asyncio.to_thread(model_state.rollback, request.app, body.label)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip('"')) from exc


class TrainRequest(BaseModel):
    epochs: int = 8
    min_samples: int = 200
    tolerance: float = 0.01
    human_only: bool = False


def _train_local_candidate(app, epochs: int, human_only: bool = False):
    from src.federated.head import FederatedHead
    from src.federated.store import holdout_split

    X, y = app.state.fl_store.labelled(human_only=human_only)
    Xt, yt, _, _ = holdout_split(X, y, seed=0)
    candidate = FederatedHead(seed=0)
    candidate.set_weights(app.state.fl_head.get_weights())
    t0 = time.perf_counter()
    candidate.fit(Xt, yt, epochs=epochs)
    path = Path(settings.DATA_DIR) / "fl_local_candidate.npz"
    candidate.save(path)
    return path, round(time.perf_counter() - t0, 2), int(len(Xt))


@router.post("/api/federated/head/train", tags=["Federated"])
async def train_head(body: TrainRequest, request: Request):
    """Train a copy locally, then gate it into the live node.

    Trains a copy rather than the live head, so a bad run never reaches
    inference, and runs off the event loop so the API keeps serving.
    """
    _head(request)
    st = _store(request)
    X, _ = st.labelled(human_only=body.human_only)
    if len(X) < body.min_samples:
        kind = "human-reviewed labels" if body.human_only else "labelled samples"
        raise HTTPException(
            409,
            f"only {len(X)} {kind}, need {body.min_samples}. "
            f"Label more, or POST /api/federated/samples/bootstrap.",
        )
    path, secs, n_train = await asyncio.to_thread(
        _train_local_candidate, request.app, body.epochs, body.human_only)
    decision = await asyncio.to_thread(
        model_state.accept_candidate, request.app, path, "local-train",
        body.tolerance, {"seconds": secs, "train_samples": n_train},
        human_only=body.human_only)
    _state["last_metrics"] = decision
    return decision


@router.post("/api/federated/predict", tags=["Federated"])
async def predict(request: Request):
    """Run the head on a raw 19-dim feature vector."""
    body = await request.json()
    x = np.asarray(body.get("features", []), dtype=np.float32)
    if x.size != N_FEATURES:
        raise HTTPException(422, f"expected {N_FEATURES} features, got {x.size}")
    idx = _head(request).infer_one(x)
    return {"label": LABEL_NAMES[idx], "index": idx}


# ============================================================================
# Federated round
# ============================================================================

class RoundRequest(BaseModel):
    server: Optional[str] = None
    epochs: int = 6
    min_samples: int = 200
    tolerance: float = 0.01
    human_only: bool = False


def _pump(proc, sink: List[str]):
    for line in iter(proc.stdout.readline, ""):
        sink.append(line.rstrip())
        del sink[:-400]
    proc.stdout.close()


def _finish_round(app, proc, run_dir: Path, tolerance: float,
                  human_only: bool = False):
    """Wait for the client, then gate the returned global model into the node."""
    code = proc.wait()
    candidate = run_dir / "global.npz"
    rounds = 0
    events = run_dir / "events.jsonl"
    if events.exists():
        for line in events.read_text(encoding="utf-8").splitlines():
            try:
                if json.loads(line).get("kind") == "global":
                    rounds += 1
            except Exception:
                pass

    if code != 0 or not candidate.exists():
        _state["round_result"] = {
            "accepted": False,
            "exit_code": code,
            "rounds": rounds,
            "reason": "round did not complete" if code != 0
                      else "server never sent a global model",
        }
        return

    try:
        decision = model_state.accept_candidate(
            app, candidate, "federated", tolerance,
            {"rounds": rounds, "run_dir": str(run_dir)}, human_only=human_only)
    except Exception as exc:
        logger.exception("Validation gate failed")
        decision = {"accepted": False, "reason": f"gate failed: {exc}"}
    _state["round_result"] = decision


@router.post("/api/federated/round", tags=["Federated"])
async def start_round(body: RoundRequest, request: Request):
    """Join the aggregator, train on this node's samples, take the update back.

    The client runs as its own process, starting from the weights live now.
    When it exits, the final global model the server returned goes through
    the validation gate and, if it holds up, replaces the live head.
    """
    proc = _state["round_proc"]
    if proc is not None and proc.poll() is None:
        raise HTTPException(409, "a round is already running")

    st, head = _store(request), _head(request)
    X, _ = st.labelled(human_only=body.human_only)
    if len(X) < body.min_samples:
        kind = "human-reviewed labels" if body.human_only else "labelled samples"
        raise HTTPException(
            409, f"only {len(X)} {kind}, need {body.min_samples}")

    _, y_used = st.labelled(human_only=body.human_only)
    n_anomaly = int((y_used == ANOMALY).sum())
    logger.info("FL round: anomaly_human_only=%s human_only=%s samples=%d "
                "anomaly=%d routine=%d",
                settings.FL_ANOMALY_HUMAN_ONLY, body.human_only, len(y_used),
                n_anomaly, len(y_used) - n_anomaly)

    server = body.server or settings.FL_SERVER_URL
    run_dir = Path(settings.DATA_DIR) / "fl_rounds" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    head.save(run_dir / "init.npz")

    # Without --node-name the client calls itself "node"; without
    # --central-api it never POSTs /api/nodes/register, and the registry's
    # update_training() silently no-ops on an id it has never seen. The
    # result is a server that trains correctly and reports zero nodes.
    # rounds.py passes both -- this path had drifted from it, which is the
    # exact divergence that module exists to prevent.
    cmd = [sys.executable, "-m", "src.federated.node_client",
           "--store", str(st.path), "--init", str(run_dir / "init.npz"),
           "--out", str(run_dir), "--server", server,
           "--epochs", str(body.epochs),
           "--node-name", settings.NODE_NAME]
    if getattr(settings, "FL_CENTRAL_API", ""):
        cmd += ["--central-api", settings.FL_CENTRAL_API]
    if body.human_only:
        cmd.append("--human-only")

    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    _state.update(round_proc=proc, round_started=time.time(), round_log=[],
                  round_dir=str(run_dir), round_result=None,
                  round_human_only=body.human_only)
    threading.Thread(target=_pump, args=(proc, _state["round_log"]),
                     daemon=True).start()
    threading.Thread(target=_finish_round,
                     args=(request.app, proc, run_dir, body.tolerance,
                           body.human_only),
                     daemon=True).start()
    return {"started": True, "server": server, "human_only": body.human_only,
            "labelled_samples": int(len(X)), "run_dir": str(run_dir),
            "anomaly_human_only": settings.FL_ANOMALY_HUMAN_ONLY}


@router.get("/api/federated/round", tags=["Federated"])
async def round_status():
    proc = _state["round_proc"]
    running = proc is not None and proc.poll() is None
    return {
        "running": running,
        "exit_code": None if running or proc is None else proc.returncode,
        "started": _state["round_started"],
        "run_dir": _state["round_dir"],
        "human_only": _state["round_human_only"],
        "result": _state["round_result"],
        "log": _state["round_log"][-60:],
    }
