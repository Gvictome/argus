"""
ARGUS lab cloud console (prototype 2).

    user API   (Authorization: Bearer <session>)   sign-up, login, nodes,
                                                    claim codes, identity view
    node API   (X-Node-Token: argn_...)             claim, heartbeat,
                                                    identity events, roster

Run:  uvicorn --factory lab.console.app:create_app --port 8150
DB:   ARGUS_LAB_DB (default lab_data/console/console.db)

This is a lab service on a lab port with its own DB. It shares no state,
token or port with the live dashboard, events server or nodes.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from lab.console import security as sec
from lab.console.db import ConsoleDB, parse_iso, utcnow
from src.identity.privacy import PrivacyViolation, sanitize_console_event

logger = logging.getLogger("argus.lab.console")

SESSION_TTL = timedelta(hours=12)
CLAIM_TTL = timedelta(minutes=15)
ONLINE_WINDOW_S = 30
MAX_EVENTS_PER_POST = 200
MAX_ROSTER = 500
STATIC = Path(__file__).parent / "static"
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[A-Za-z]{2,24}$")
ID_PATTERN = r"^[\w:.@' -]{1,64}$"
# Hash of a random secret, verified against for unknown emails so the
# unknown-email path costs exactly one PBKDF2, like the known-email path.
DUMMY_HASH = sec.hash_password(sec.new_session_token())
SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                "frame-ancestors 'none'"),
}


# ---- request models ---------------------------------------------------------
class SignupIn(BaseModel):
    org_name: str = Field(min_length=2, max_length=64)
    email: str = Field(max_length=254)
    password: str = Field(min_length=10, max_length=128)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if not EMAIL_RE.match(v):
            raise ValueError("invalid email")
        return v

    @field_validator("org_name")
    @classmethod
    def _org(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("org name too short")
        return v


class LoginIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=128)


class ClaimCodeIn(BaseModel):
    label: str = Field(default="", max_length=64)


class ClaimIn(BaseModel):
    code: str = Field(max_length=32)
    node_name: str = Field(default="", max_length=64)
    hardware_id: str = Field(default="", max_length=128)


class NodeStatus(BaseModel):
    """Allow-listed node status: no free-form dicts, so nothing vector-shaped
    can ride along on the heartbeat."""
    model_config = ConfigDict(extra="forbid")
    camera: Optional[str] = Field(default=None, max_length=64, pattern=r"^[\w:.@ -]*$")
    enrolled: Optional[int] = Field(default=None, ge=0, le=10_000)
    embedder: Optional[str] = Field(default=None, max_length=64, pattern=r"^[\w:.() -]*$")
    lab: Optional[bool] = None


class HeartbeatIn(BaseModel):
    status: NodeStatus = Field(default_factory=NodeStatus)


class EventsIn(BaseModel):
    events: List[dict] = Field(max_length=MAX_EVENTS_PER_POST)


class Person(BaseModel):
    person_id: str = Field(min_length=1, max_length=64, pattern=ID_PATTERN)
    display_name: str = Field(min_length=1, max_length=64, pattern=ID_PATTERN)
    n_exemplars: Optional[int] = Field(default=None, ge=0, le=10_000)
    enrolled_at: Optional[str] = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class RosterIn(BaseModel):
    people: List[Person] = Field(max_length=MAX_ROSTER)


# ---- app factory ------------------------------------------------------------
def create_app(db_path: str | Path | None = None) -> FastAPI:
    db = ConsoleDB(db_path or os.getenv("ARGUS_LAB_DB", "lab_data/console/console.db"))
    auth_limit = sec.RateLimiter(max_hits=10, window_s=60)
    claim_limit = sec.RateLimiter(max_hits=10, window_s=60)
    app = FastAPI(title="ARGUS lab console", docs_url="/api/docs", redoc_url=None)
    app.state.db = db

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        return response

    def limited(limiter: sec.RateLimiter, request: Request, route: str) -> None:
        ip = request.client.host if request.client else "unknown"
        if not limiter.allow(f"{ip}:{route}"):
            raise HTTPException(429, "Too many attempts, wait a minute")

    def current_user(authorization: Optional[str] = Header(None)) -> dict:
        token = (authorization or "").removeprefix("Bearer ").strip()
        user = db.session_user(sec.token_hash(token)) if token else None
        if user is None:
            raise HTTPException(401, "Not signed in", headers={"WWW-Authenticate": "Bearer"})
        return {**user, "token": token}

    def current_node(x_node_token: Optional[str] = Header(None)) -> dict:
        token = (x_node_token or "").strip()
        node = (db.node_by_token(sec.token_hash(token))
                if token.startswith(sec.NODE_TOKEN_PREFIX) else None)
        if node is None:
            raise HTTPException(401, "Unknown or revoked node token")
        return node

    def issue_session(user_id: str) -> str:
        token = sec.new_session_token()
        db.create_session(sec.token_hash(token), user_id, SESSION_TTL)
        return token

    # ---- pages ----------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"ok": True, "service": "argus-lab-console"}

    # ---- accounts -------------------------------------------------------
    @app.post("/api/signup", status_code=201)
    def signup(body: SignupIn, request: Request):
        limited(auth_limit, request, "signup")
        conflict = HTTPException(409, "An account with that email already exists")
        if db.user_by_email(body.email):
            raise conflict
        try:
            ids = db.create_org_with_owner(body.org_name, body.email,
                                           sec.hash_password(body.password))
        except sqlite3.IntegrityError:  # lost a race with a concurrent sign-up
            raise conflict
        return {"token": issue_session(ids["user_id"]), "org_id": ids["org_id"]}

    @app.post("/api/login")
    def login(body: LoginIn, request: Request):
        limited(auth_limit, request, "login")
        user = db.user_by_email(body.email.strip().lower())
        # Same message and one PBKDF2 either way: unknown email vs bad password.
        stored = user["pw_hash"] if user else DUMMY_HASH
        if not sec.verify_password(body.password, stored) or user is None:
            raise HTTPException(401, "Wrong email or password")
        return {"token": issue_session(user["id"])}

    @app.post("/api/logout")
    def logout(user: dict = Depends(current_user)):
        db.delete_session(sec.token_hash(user["token"]))
        return {"ok": True}

    @app.get("/api/me")
    def me(user: dict = Depends(current_user)):
        return {k: user[k] for k in ("email", "role", "org_id", "org_name")}

    # ---- nodes (user side) ----------------------------------------------
    @app.post("/api/nodes/claim-codes", status_code=201)
    def make_claim_code(body: ClaimCodeIn, user: dict = Depends(current_user)):
        code = sec.new_claim_code()
        expires = db.create_claim_code(sec.token_hash(code), user["org_id"],
                                       user["user_id"], body.label.strip(), CLAIM_TTL)
        return {"code": code, "expires_at": expires,
                "hint": "Enter this on the node within 15 minutes. Single use."}

    @app.get("/api/nodes")
    def list_nodes(user: dict = Depends(current_user)):
        now = utcnow()
        nodes = []
        for n in db.list_nodes(user["org_id"]):
            seen = n["last_seen"]
            online = bool(seen) and (now - parse_iso(seen)).total_seconds() < ONLINE_WINDOW_S
            try:
                status = json.loads(n.pop("status_json") or "{}")
            except ValueError:
                status = {}
            state = "revoked" if n["revoked_at"] else ("online" if online else "offline")
            nodes.append({**n, "state": state, "status": status})
        return {"nodes": nodes, "pending_codes": db.pending_codes(user["org_id"])}

    @app.post("/api/nodes/{node_id}/revoke")
    def revoke(node_id: str, user: dict = Depends(current_user)):
        if not db.revoke_node(user["org_id"], node_id):
            raise HTTPException(404, "No such active node in your org")
        return {"ok": True}

    # ---- node API -------------------------------------------------------
    @app.post("/api/node/claim", status_code=201)
    def claim(body: ClaimIn, request: Request):
        limited(claim_limit, request, "claim")
        code = sec.normalize_claim_code(body.code)
        token = sec.new_node_token()
        node = (db.redeem_claim_code(sec.token_hash(code), body.node_name.strip(),
                                     body.hardware_id.strip(), sec.token_hash(token))
                if code else None)
        if node is None:
            raise HTTPException(400, "Claim code invalid, expired or already used")
        logger.info("node %s claimed into org %s", node["node_id"], node["org_id"])
        return {"node_id": node["node_id"], "name": node["name"], "node_token": token,
                "note": "Store node_token on the node; it is not shown again."}

    @app.post("/api/node/heartbeat")
    def heartbeat(body: HeartbeatIn, node: dict = Depends(current_node)):
        db.touch_node(node["id"], body.status.model_dump_json(exclude_none=True))
        return {"ok": True, "node_id": node["id"]}

    @app.post("/api/node/identity-events")
    def post_events(body: EventsIn, node: dict = Depends(current_node)):
        try:
            clean = [sanitize_console_event(e) for e in body.events]
        except PrivacyViolation as exc:
            raise HTTPException(422, f"Rejected by privacy filter: {exc}")
        if any(not e.get("event_id") for e in clean):
            raise HTTPException(422, "Every event needs an event_id")
        added = db.add_events(node["org_id"], node["id"], clean)
        db.touch_node(node["id"], None)
        return {"accepted": added, "duplicates": len(clean) - added}

    @app.put("/api/node/roster")
    def put_roster(body: RosterIn, node: dict = Depends(current_node)):
        people = {p.person_id: p.model_dump() for p in body.people}  # last one wins
        db.replace_roster(node["id"], list(people.values()))
        return {"ok": True, "people": len(people)}

    # ---- identity lab view (user side) ----------------------------------
    @app.get("/api/identity/events")
    def identity_events(user: dict = Depends(current_user),
                        limit: int = Query(100, ge=1, le=500),
                        level: Optional[str] = Query(None, pattern="^(low|medium|high)$")):
        return {"events": db.events(user["org_id"], limit, level),
                "counts": db.event_counts(user["org_id"])}

    @app.get("/api/identity/roster")
    def identity_roster(user: dict = Depends(current_user)):
        return {"people": db.roster_for_org(user["org_id"])}

    return app
