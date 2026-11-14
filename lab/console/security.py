"""
Credential primitives for the lab console. Standard library only.

    passwords   PBKDF2-HMAC-SHA256, 200k iterations, 16-byte salt
    sessions    32-byte urlsafe random bearer token; only its SHA-256 is stored
    node tokens "argn_" + 32-byte random; only its SHA-256 is stored, shown once
    claim codes 8 chars from a 31-symbol alphabet (no 0/O/1/I/L), XXXX-XXXX,
                single use, 15 min expiry, hashed at rest; the claim
                endpoint is rate limited, so 31^8 ~ 8.5e11 is ample
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict

PBKDF2_ITERATIONS = 200_000
CODE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
CODE_LEN = 8
NODE_TOKEN_PREFIX = "argn_"


def hash_password(password: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), iterations)
    return f"pbkdf2_sha256${iterations}${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt, want = stored.split("$")
    except ValueError:
        return False
    if algo != "pbkdf2_sha256":
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(iters))
    return hmac.compare_digest(dk.hex(), want)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def new_node_token() -> str:
    return NODE_TOKEN_PREFIX + secrets.token_urlsafe(32)


def new_claim_code() -> str:
    raw = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LEN))
    return f"{raw[:4]}-{raw[4:]}"


def normalize_claim_code(code: str) -> str:
    """Accept lowercase / missing dash / stray spaces from a human typist."""
    raw = "".join(ch for ch in code.upper() if ch.isalnum())
    return f"{raw[:4]}-{raw[4:]}" if len(raw) == CODE_LEN else ""


class RateLimiter:
    """Sliding-window limit per key (client IP + route). In-memory: fine for
    one lab process; production would use the shared DB or Redis."""

    def __init__(self, max_hits: int, window_s: float):
        self.max_hits = max_hits
        self.window_s = window_s
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= self.max_hits:
                return False
            q.append(now)
            return True
