"""
SQLite repository for the lab console.

Every read that returns tenant data takes an org_id and filters on it;
there is no "list all" path that crosses orgs. Secrets (passwords,
session tokens, node tokens, claim codes) are stored hashed only.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS orgs (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs(id),
    email TEXT NOT NULL UNIQUE, pw_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'owner', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
    expires_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS claim_codes (
    code_hash TEXT PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs(id),
    created_by TEXT NOT NULL, label TEXT, expires_at TEXT NOT NULL,
    used_at TEXT, node_id TEXT);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs(id),
    name TEXT NOT NULL, token_hash TEXT NOT NULL UNIQUE, hardware_id TEXT,
    claimed_at TEXT NOT NULL, last_seen TEXT, revoked_at TEXT,
    status_json TEXT);
CREATE TABLE IF NOT EXISTS identity_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    org_id TEXT NOT NULL, node_id TEXT NOT NULL, event_id TEXT NOT NULL,
    ts TEXT, camera TEXT, track_id INTEGER, identity TEXT, display_name TEXT,
    person_id TEXT, similarity REAL, behaviour REAL, unfamiliarity REAL,
    threat REAL, level TEXT, reason TEXT, duration_s REAL,
    received_at TEXT NOT NULL, UNIQUE(node_id, event_id));
CREATE TABLE IF NOT EXISTS roster (
    node_id TEXT NOT NULL, person_id TEXT NOT NULL, display_name TEXT NOT NULL,
    n_exemplars INTEGER, enrolled_at TEXT, PRIMARY KEY (node_id, person_id));
CREATE INDEX IF NOT EXISTS ix_events_org ON identity_events(org_id, id);
"""

EVENT_COLUMNS = ("event_id", "ts", "camera", "track_id", "identity", "display_name",
                 "person_id", "similarity", "behaviour", "unfamiliarity", "threat",
                 "level", "reason", "duration_s")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ConsoleDB:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def one(self, sql: str, args: tuple = ()) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(sql, args).fetchone()
        return dict(row) if row else None

    def all(self, sql: str, args: tuple = ()) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    # ---- accounts ----------------------------------------------------------
    def create_org_with_owner(self, org_name: str, email: str, pw_hash: str) -> dict:
        org_id, user_id, now = new_id("org"), new_id("usr"), iso(utcnow())
        with self.tx() as c:
            c.execute("INSERT INTO orgs VALUES (?, ?, ?)", (org_id, org_name, now))
            c.execute("INSERT INTO users VALUES (?, ?, ?, ?, 'owner', ?)",
                      (user_id, org_id, email, pw_hash, now))
        return {"org_id": org_id, "user_id": user_id}

    def user_by_email(self, email: str) -> Optional[dict]:
        return self.one("SELECT * FROM users WHERE email = ?", (email,))

    def create_session(self, token_hash: str, user_id: str, ttl: timedelta) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                      (token_hash, user_id, iso(utcnow() + ttl)))

    def session_user(self, token_hash: str) -> Optional[dict]:
        row = self.one(
            "SELECT u.id AS user_id, u.email, u.role, u.org_id, o.name AS org_name, "
            "s.expires_at FROM sessions s JOIN users u ON u.id = s.user_id "
            "JOIN orgs o ON o.id = u.org_id WHERE s.token_hash = ?", (token_hash,))
        if row is None or parse_iso(row["expires_at"]) < utcnow():
            return None
        return row

    def delete_session(self, token_hash: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    # ---- claim codes & nodes ---------------------------------------------
    def create_claim_code(self, code_hash: str, org_id: str, user_id: str,
                          label: str, ttl: timedelta) -> str:
        expires = iso(utcnow() + ttl)
        with self.tx() as c:
            c.execute("INSERT INTO claim_codes (code_hash, org_id, created_by, label, "
                      "expires_at) VALUES (?, ?, ?, ?, ?)",
                      (code_hash, org_id, user_id, label, expires))
        return expires

    def redeem_claim_code(self, code_hash: str, node_name: str, hardware_id: str,
                          node_token_hash: str) -> Optional[dict]:
        """Atomically mark the code used and create the node. None if the
        code is unknown, expired or already used."""
        now, node_id = iso(utcnow()), new_id("node")
        with self.tx() as c:
            # Claim first, conditionally: only one redeemer can flip used_at,
            # even across processes sharing this DB file.
            cur = c.execute("UPDATE claim_codes SET used_at = ?, node_id = ? WHERE "
                            "code_hash = ? AND used_at IS NULL AND expires_at > ?",
                            (now, node_id, code_hash, now))
            if cur.rowcount != 1:
                return None
            row = c.execute("SELECT org_id, label FROM claim_codes WHERE code_hash = ?",
                            (code_hash,)).fetchone()
            name = node_name or row["label"] or node_id
            c.execute("INSERT INTO nodes (id, org_id, name, token_hash, hardware_id, "
                      "claimed_at) VALUES (?, ?, ?, ?, ?, ?)",
                      (node_id, row["org_id"], name, node_token_hash, hardware_id, now))
        return {"node_id": node_id, "org_id": row["org_id"], "name": name}

    def node_by_token(self, token_hash: str) -> Optional[dict]:
        return self.one("SELECT * FROM nodes WHERE token_hash = ? AND revoked_at IS NULL",
                        (token_hash,))

    def touch_node(self, node_id: str, status_json: Optional[str]) -> None:
        with self.tx() as c:
            c.execute("UPDATE nodes SET last_seen = ?, status_json = COALESCE(?, status_json) "
                      "WHERE id = ?", (iso(utcnow()), status_json, node_id))

    def list_nodes(self, org_id: str) -> List[dict]:
        return self.all("SELECT id, name, hardware_id, claimed_at, last_seen, revoked_at, "
                        "status_json FROM nodes WHERE org_id = ? ORDER BY claimed_at",
                        (org_id,))

    def pending_codes(self, org_id: str) -> List[dict]:
        return self.all("SELECT label, expires_at FROM claim_codes WHERE org_id = ? "
                        "AND used_at IS NULL AND expires_at > ? ORDER BY expires_at",
                        (org_id, iso(utcnow())))

    def revoke_node(self, org_id: str, node_id: str) -> bool:
        with self.tx() as c:
            cur = c.execute("UPDATE nodes SET revoked_at = ? WHERE id = ? AND org_id = ? "
                            "AND revoked_at IS NULL", (iso(utcnow()), node_id, org_id))
        return cur.rowcount > 0

    # ---- identity ----------------------------------------------------------
    def add_events(self, org_id: str, node_id: str, events: List[dict]) -> int:
        now = iso(utcnow())
        cols = ", ".join(EVENT_COLUMNS)
        marks = ", ".join("?" for _ in EVENT_COLUMNS)
        rows = [(org_id, node_id, *[e.get(k) for k in EVENT_COLUMNS], now) for e in events]
        with self.tx() as c:
            before = c.total_changes
            c.executemany(f"INSERT OR IGNORE INTO identity_events (org_id, node_id, {cols}, "
                          f"received_at) VALUES (?, ?, {marks}, ?)", rows)
            return c.total_changes - before

    def replace_roster(self, node_id: str, people: List[dict]) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM roster WHERE node_id = ?", (node_id,))
            c.executemany("INSERT INTO roster VALUES (?, ?, ?, ?, ?)",
                          [(node_id, p["person_id"], p["display_name"],
                            p.get("n_exemplars"), p.get("enrolled_at")) for p in people])

    def events(self, org_id: str, limit: int, level: Optional[str]) -> List[dict]:
        sql = ("SELECT e.*, n.name AS node_name FROM identity_events e "
               "JOIN nodes n ON n.id = e.node_id WHERE e.org_id = ?")
        args: tuple = (org_id,)
        if level:
            sql += " AND e.level = ?"
            args += (level,)
        return self.all(sql + " ORDER BY e.ts DESC, e.id DESC LIMIT ?", args + (limit,))

    def roster_for_org(self, org_id: str) -> List[dict]:
        return self.all("SELECT r.*, n.name AS node_name FROM roster r JOIN nodes n "
                        "ON n.id = r.node_id WHERE n.org_id = ? AND n.revoked_at IS NULL "
                        "ORDER BY n.name, r.display_name", (org_id,))

    def event_counts(self, org_id: str) -> dict:
        rows = self.all("SELECT level, identity LIKE 'familiar:%' AS fam, COUNT(*) AS n "
                        "FROM identity_events WHERE org_id = ? GROUP BY level, fam",
                        (org_id,))
        out = {"total": 0, "unfamiliar": 0, "familiar": 0, "high": 0, "medium": 0, "low": 0}
        for r in rows:
            out["total"] += r["n"]
            out["familiar" if r["fam"] else "unfamiliar"] += r["n"]
            if r["level"] in out:
                out[r["level"]] += r["n"]
        return out
