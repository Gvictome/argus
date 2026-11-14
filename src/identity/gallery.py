"""
Per-site gallery of enrolled ("familiar") people and open-set matching.

Storage is a node-local SQLite file. Each person keeps up to
MAX_EXEMPLARS embeddings (diverse poses / clothing days); a query matches
a person by the best cosine similarity over that person's exemplars.

Open-set rule: if the best similarity is below `threshold`, or the best
and second-best *people* are within `margin` of each other (ambiguous),
the result is UNFAMILIAR. A wrong "familiar" is the dangerous error for
a security camera (it would suppress an alert), so ambiguity resolves
towards unfamiliar.

The gallery file never leaves the node. There is deliberately no export
method; `roster()` returns names and counts only.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.identity.embedder import l2_normalize

DEFAULT_THRESHOLD = 0.60
DEFAULT_MARGIN = 0.03
MAX_EXEMPLARS = 32

_SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    person_id    TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    enrolled_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS exemplars (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL REFERENCES people(person_id) ON DELETE CASCADE,
    vec       BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class MatchResult:
    familiar: bool
    person_id: Optional[str]
    display_name: Optional[str]
    similarity: float
    runner_up: float

    @property
    def label(self) -> str:
        return f"familiar:{self.display_name}" if self.familiar else "unfamiliar"


def _subsample(vecs: np.ndarray, k: int) -> np.ndarray:
    """Greedy farthest-point pick of k exemplars, so they stay diverse."""
    if len(vecs) <= k:
        return vecs
    chosen = [0]
    best = 1.0 - vecs @ vecs[0]
    for _ in range(k - 1):
        nxt = int(best.argmax())
        chosen.append(nxt)
        best = np.minimum(best, 1.0 - vecs @ vecs[nxt])
    return vecs[chosen]


class Gallery:
    def __init__(self, path: Path | str = ":memory:", dim: int = 512,
                 threshold: float = DEFAULT_THRESHOLD,
                 margin: float = DEFAULT_MARGIN):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.threshold = threshold
        self.margin = margin
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._check_dim()
        self._cache: Optional[Tuple[np.ndarray, List[str]]] = None
        self._center_cache = None  # None = not loaded; False = no centre set

    def _check_dim(self) -> None:
        row = self._db.execute("SELECT value FROM meta WHERE key='dim'").fetchone()
        if row is None:
            self._db.execute("INSERT INTO meta VALUES ('dim', ?)", (str(self.dim),))
            self._db.commit()
        elif int(row[0]) != self.dim:
            raise ValueError(f"gallery {self.path} holds {row[0]}-d embeddings, "
                             f"embedder gives {self.dim}-d; use a new gallery file")

    def close(self) -> None:
        self._db.close()

    # ---- enrollment ------------------------------------------------------
    def enroll(self, display_name: str, embeddings: np.ndarray,
               person_id: Optional[str] = None) -> str:
        vecs = l2_normalize(np.atleast_2d(np.asarray(embeddings, np.float32)))
        if vecs.shape[1] != self.dim or len(vecs) == 0:
            raise ValueError(f"need (N, {self.dim}) embeddings, got {vecs.shape}")
        name = display_name.strip()
        if not name or len(name) > 64:
            raise ValueError("display_name must be 1-64 characters")
        pid = person_id or f"p-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        keep = _subsample(np.concatenate([self._vectors_of(pid), vecs]), MAX_EXEMPLARS)
        with self._db:  # one transaction: all of it lands or none of it does
            self._db.execute(
                "INSERT INTO people VALUES (?, ?, ?) ON CONFLICT(person_id) "
                "DO UPDATE SET display_name = excluded.display_name", (pid, name, now))
            self._db.execute("DELETE FROM exemplars WHERE person_id = ?", (pid,))
            self._db.executemany("INSERT INTO exemplars (person_id, vec) VALUES (?, ?)",
                                 [(pid, v.astype(np.float32).tobytes()) for v in keep])
        self._cache = None
        return pid

    def forget(self, person_id: str) -> bool:
        """Right-to-be-forgotten: drops the person and every exemplar."""
        cur = self._db.execute("DELETE FROM people WHERE person_id = ?", (person_id,))
        self._db.commit()
        self._cache = None
        return cur.rowcount > 0

    def _vectors_of(self, pid: str) -> np.ndarray:
        rows = self._db.execute("SELECT vec FROM exemplars WHERE person_id = ?",
                                (pid,)).fetchall()
        if not rows:
            return np.zeros((0, self.dim), np.float32)
        return np.stack([np.frombuffer(r[0], np.float32) for r in rows])

    # ---- matching --------------------------------------------------------
    def _matrix(self) -> Tuple[np.ndarray, List[str]]:
        if self._cache is None:
            rows = self._db.execute("SELECT person_id, vec FROM exemplars").fetchall()
            owners = [r[0] for r in rows]
            mat = (np.stack([np.frombuffer(r[1], np.float32) for r in rows])
                   if rows else np.zeros((0, self.dim), np.float32))
            self._cache = (self._apply_center(mat) if rows else mat, owners)
        return self._cache

    def _names(self) -> Dict[str, str]:
        return dict(self._db.execute("SELECT person_id, display_name FROM people"))

    # ---- site-mean centring ---------------------------------------------
    # OSNet features are post-ReLU, so every crop has a large shared
    # component and raw cosines bunch up near 0.8-0.95. Subtracting the
    # site's mean embedding (a running average over *all* people the
    # camera sees, computed on the node) spreads them out: on the lab clip
    # TAR @ 5% FAR goes 0.85 -> 0.96. The mean is not identifying -- it is
    # an average over everyone -- and it stays on the node like the rest.
    def set_center(self, center: Optional[np.ndarray]) -> None:
        if center is None:
            self._db.execute("DELETE FROM meta WHERE key = 'center'")
        else:
            vec = np.asarray(center, np.float32).ravel()
            if vec.shape[0] != self.dim:
                raise ValueError(f"center must be {self.dim}-d")
            self._db.execute("INSERT INTO meta VALUES ('center', ?) ON CONFLICT(key) "
                             "DO UPDATE SET value = excluded.value", (vec.tobytes().hex(),))
        self._db.commit()
        self._cache = None
        self._center_cache = None

    def center(self) -> Optional[np.ndarray]:
        if self._center_cache is None:
            row = self._db.execute("SELECT value FROM meta WHERE key='center'").fetchone()
            self._center_cache = (np.frombuffer(bytes.fromhex(row[0]), np.float32)
                                  if row else False)
        return None if self._center_cache is False else self._center_cache

    def _apply_center(self, x: np.ndarray) -> np.ndarray:
        c = self.center()
        return l2_normalize(x - c) if c is not None else x

    def scores(self, embedding: np.ndarray) -> Dict[str, float]:
        """Best similarity per enrolled person."""
        mat, owners = self._matrix()
        if len(owners) == 0:
            return {}
        q = l2_normalize(np.asarray(embedding, np.float32).ravel())
        sims = mat @ self._apply_center(q)
        best: Dict[str, float] = {}
        for pid, s in zip(owners, sims):
            best[pid] = max(best.get(pid, -1.0), float(s))
        return best

    def match(self, embedding: np.ndarray) -> MatchResult:
        ranked = sorted(self.scores(embedding).items(), key=lambda kv: -kv[1])
        if not ranked:
            return MatchResult(False, None, None, 0.0, 0.0)
        (pid, top), runner = ranked[0], (ranked[1][1] if len(ranked) > 1 else -1.0)
        ok = top >= self.threshold and (top - runner) >= self.margin
        name = self._names().get(pid) if ok else None
        return MatchResult(ok, pid if ok else None, name, top, max(runner, 0.0))

    def roster(self) -> List[dict]:
        """Names and exemplar counts only -- safe to show on the console."""
        rows = self._db.execute(
            "SELECT p.person_id, p.display_name, p.enrolled_at, COUNT(e.id) "
            "FROM people p LEFT JOIN exemplars e ON e.person_id = p.person_id "
            "GROUP BY p.person_id ORDER BY p.enrolled_at, p.display_name").fetchall()
        return [{"person_id": r[0], "display_name": r[1], "enrolled_at": r[2],
                 "n_exemplars": r[3]} for r in rows]

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM people").fetchone()[0]
