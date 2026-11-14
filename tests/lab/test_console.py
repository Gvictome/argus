"""Lab console (prototype 2): sign-up, login, claim codes, node tokens,
org isolation, identity view, privacy filter on ingest."""

import json
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from lab.console import security as sec
from lab.console.app import create_app
from lab.console.db import iso, utcnow

PW = "correct-horse-battery"


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path / "console.db"))


def signup(client, email="owner@example.com", org="Maple St"):
    r = client.post("/api/signup", json={"org_name": org, "email": email, "password": PW})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def add_node(client, auth, name="cam-1"):
    code = client.post("/api/nodes/claim-codes", json={"label": name}, headers=auth).json()["code"]
    r = client.post("/api/node/claim", json={"code": code, "node_name": name})
    assert r.status_code == 201, r.text
    return {"X-Node-Token": r.json()["node_token"]}, r.json()["node_id"]


EVENT = {"event_id": "e1", "ts": "2026-11-14T07:30:00Z", "camera": "c1", "track_id": 3,
         "identity": "unfamiliar", "display_name": None, "person_id": None,
         "similarity": 0.31, "behaviour": 0.97, "unfamiliarity": 0.8, "threat": 0.93,
         "level": "high", "reason": "unfamiliar person + unusual behaviour"}


# ---- primitives ---------------------------------------------------------
class TestSecurity:
    def test_password_hash_roundtrip_and_salted(self):
        h1, h2 = sec.hash_password(PW, 1000), sec.hash_password(PW, 1000)
        assert h1 != h2 and PW not in h1
        assert sec.verify_password(PW, h1) and not sec.verify_password("nope", h1)
        assert not sec.verify_password(PW, "garbage")

    def test_claim_code_format_and_normalisation(self):
        code = sec.new_claim_code()
        assert len(code) == 9 and code[4] == "-"
        assert not set(code.replace("-", "")) & set("01OIL")
        assert sec.normalize_claim_code(code.lower().replace("-", " ")) == code
        assert sec.normalize_claim_code("ABC") == ""

    def test_rate_limiter(self):
        rl = sec.RateLimiter(max_hits=2, window_s=60)
        assert rl.allow("k") and rl.allow("k") and not rl.allow("k")
        assert rl.allow("other")


# ---- accounts -----------------------------------------------------------
class TestAccounts:
    def test_signup_login_me_logout(self, client):
        auth = signup(client)
        me = client.get("/api/me", headers=auth).json()
        assert me["email"] == "owner@example.com" and me["org_name"] == "Maple St"
        r = client.post("/api/login", json={"email": "OWNER@example.com", "password": PW})
        assert r.status_code == 200
        assert client.post("/api/logout", headers=auth).status_code == 200
        assert client.get("/api/me", headers=auth).status_code == 401

    def test_duplicate_email_rejected(self, client):
        signup(client)
        r = client.post("/api/signup", json={"org_name": "X Co", "email": "owner@example.com",
                                             "password": PW})
        assert r.status_code == 409

    @pytest.mark.parametrize("body", [
        {"org_name": "A", "email": "a@b.co", "password": PW},          # org too short
        {"org_name": "Org", "email": "not-an-email", "password": PW},  # bad email
        {"org_name": "Org", "email": "a@b.co", "password": "short"},   # weak password
    ])
    def test_signup_validation(self, client, body):
        assert client.post("/api/signup", json=body).status_code == 422

    def test_wrong_password_and_unknown_email_look_the_same(self, client):
        signup(client)
        a = client.post("/api/login", json={"email": "owner@example.com", "password": "x" * 12})
        b = client.post("/api/login", json={"email": "nobody@example.com", "password": "x" * 12})
        assert a.status_code == b.status_code == 401
        assert a.json() == b.json()

    def test_login_is_rate_limited(self, client):
        codes = [client.post("/api/login", json={"email": "a@b.co", "password": "x" * 12})
                 .status_code for _ in range(12)]
        assert 429 in codes

    def test_expired_session_rejected(self, client):
        auth = signup(client)
        token = auth["Authorization"].split()[1]
        with client.app.state.db.tx() as c:
            c.execute("UPDATE sessions SET expires_at = ? WHERE token_hash = ?",
                      (iso(utcnow() - timedelta(minutes=1)), sec.token_hash(token)))
        assert client.get("/api/me", headers=auth).status_code == 401

    def test_secrets_are_not_stored_in_clear(self, client):
        auth = signup(client)
        node_auth, _ = add_node(client, auth)
        dump = "\n".join(client.app.state.db._conn.iterdump())
        assert PW not in dump
        assert auth["Authorization"].split()[1] not in dump
        assert node_auth["X-Node-Token"] not in dump


# ---- nodes --------------------------------------------------------------
class TestNodes:
    def test_claim_flow_creates_online_node(self, client):
        auth = signup(client)
        node_auth, node_id = add_node(client, auth, "porch")
        assert client.post("/api/node/heartbeat", json={"status": {"camera": "c1"}},
                           headers=node_auth).status_code == 200
        nodes = client.get("/api/nodes", headers=auth).json()["nodes"]
        assert [(n["id"], n["name"], n["state"]) for n in nodes] == [(node_id, "porch", "online")]
        assert nodes[0]["status"]["camera"] == "c1"

    def test_claim_code_is_single_use(self, client):
        auth = signup(client)
        code = client.post("/api/nodes/claim-codes", json={}, headers=auth).json()["code"]
        assert client.post("/api/node/claim", json={"code": code}).status_code == 201
        assert client.post("/api/node/claim", json={"code": code}).status_code == 400

    def test_expired_claim_code_rejected(self, client):
        auth = signup(client)
        code = client.post("/api/nodes/claim-codes", json={}, headers=auth).json()["code"]
        with client.app.state.db.tx() as c:
            c.execute("UPDATE claim_codes SET expires_at = ?",
                      (iso(utcnow() - timedelta(days=1)),))
        assert client.post("/api/node/claim", json={"code": code}).status_code == 400

    def test_unknown_code_and_bad_token_rejected(self, client):
        assert client.post("/api/node/claim", json={"code": "ZZZZ-ZZZZ"}).status_code == 400
        for token in ("", "argn_forged", "not-a-node-token"):
            r = client.post("/api/node/heartbeat", json={}, headers={"X-Node-Token": token})
            assert r.status_code == 401

    def test_claim_code_needs_login(self, client):
        assert client.post("/api/nodes/claim-codes", json={}).status_code == 401

    def test_revoked_node_token_stops_working(self, client):
        auth = signup(client)
        node_auth, node_id = add_node(client, auth)
        assert client.post(f"/api/nodes/{node_id}/revoke", headers=auth).status_code == 200
        assert client.post("/api/node/heartbeat", json={}, headers=node_auth).status_code == 401
        states = [n["state"] for n in client.get("/api/nodes", headers=auth).json()["nodes"]]
        assert states == ["revoked"]

    def test_claim_endpoint_is_rate_limited(self, client):
        codes = [client.post("/api/node/claim", json={"code": "ZZZZ-ZZZZ"}).status_code
                 for _ in range(12)]
        assert 429 in codes


# ---- org isolation ------------------------------------------------------
class TestIsolation:
    def test_orgs_cannot_see_or_revoke_each_others_nodes_or_events(self, client):
        a = signup(client, "a@example.com", "Org A")
        b = signup(client, "b@example.com", "Org B")
        node_a, node_a_id = add_node(client, a, "a-cam")
        client.post("/api/node/identity-events", json={"events": [EVENT]}, headers=node_a)
        client.put("/api/node/roster", json={"people": [
            {"person_id": "p1", "display_name": "Alice"}]}, headers=node_a)
        assert client.get("/api/nodes", headers=b).json()["nodes"] == []
        assert client.get("/api/identity/events", headers=b).json()["events"] == []
        assert client.get("/api/identity/roster", headers=b).json()["people"] == []
        assert client.post(f"/api/nodes/{node_a_id}/revoke", headers=b).status_code == 404
        assert len(client.get("/api/identity/events", headers=a).json()["events"]) == 1


# ---- identity ingest ----------------------------------------------------
class TestIdentity:
    def test_events_roster_counts_and_dedupe(self, client):
        auth = signup(client)
        node, _ = add_node(client, auth, "yard")
        fam = {**EVENT, "event_id": "e2", "identity": "familiar:Alice",
               "display_name": "Alice", "person_id": "p1", "level": "low", "threat": 0.1}
        r = client.post("/api/node/identity-events", json={"events": [EVENT, fam]}, headers=node)
        assert r.json() == {"accepted": 2, "duplicates": 0}
        r = client.post("/api/node/identity-events", json={"events": [EVENT]}, headers=node)
        assert r.json() == {"accepted": 0, "duplicates": 1}
        client.put("/api/node/roster", json={"people": [
            {"person_id": "p1", "display_name": "Alice", "n_exemplars": 32}]}, headers=node)
        view = client.get("/api/identity/events", headers=auth).json()
        assert view["counts"] == {"total": 2, "unfamiliar": 1, "familiar": 1,
                                  "high": 1, "medium": 0, "low": 1}
        assert view["events"][0]["node_name"] == "yard"
        high = client.get("/api/identity/events?level=high", headers=auth).json()["events"]
        assert [e["event_id"] for e in high] == ["e1"]
        roster = client.get("/api/identity/roster", headers=auth).json()["people"]
        assert [(p["display_name"], p["n_exemplars"]) for p in roster] == [("Alice", 32)]

    @pytest.mark.parametrize("extra", [
        {"embedding": [0.1] * 512},
        {"crop_jpeg_b64": "QUJD"},
        {"similarity": [0.1, 0.2]},
    ])
    def test_ingest_rejects_embeddings_and_images(self, client, extra):
        auth = signup(client)
        node, _ = add_node(client, auth)
        r = client.post("/api/node/identity-events", json={"events": [{**EVENT, **extra}]},
                        headers=node)
        assert r.status_code == 422 and "privacy" in r.json()["detail"]
        assert client.get("/api/identity/events", headers=auth).json()["events"] == []

    def test_event_without_id_rejected(self, client):
        auth = signup(client)
        node, _ = add_node(client, auth)
        bad = {k: v for k, v in EVENT.items() if k != "event_id"}
        r = client.post("/api/node/identity-events", json={"events": [bad]}, headers=node)
        assert r.status_code == 422

    def test_event_batch_size_bounded(self, client):
        auth = signup(client)
        node, _ = add_node(client, auth)
        many = [{**EVENT, "event_id": f"e{i}"} for i in range(201)]
        r = client.post("/api/node/identity-events", json={"events": many}, headers=node)
        assert r.status_code == 422

    @pytest.mark.parametrize("bad", [
        {"threat": float("inf")}, {"threat": float("nan")}, {"threat": 7.0},
        {"similarity": "0.9"}, {"level": "critical"}, {"track_id": -1},
        {"reason": "QUJD/RA=="}, {"person_id": "x" * 65}, {"ts": "yesterday"},
    ])
    def test_ingest_rejects_malformed_scalars(self, client, bad):
        # A non-finite score would otherwise be stored and break every later
        # JSON read of the org's events (review finding, HIGH).
        auth = signup(client)
        node, _ = add_node(client, auth)
        # Raw body: httpx refuses to encode NaN/Infinity, a hostile node would not.
        body = json.dumps({"events": [{**EVENT, **bad}]}, allow_nan=True)
        r = client.post("/api/node/identity-events", content=body,
                        headers={**node, "Content-Type": "application/json"})
        assert r.status_code == 422
        assert client.get("/api/identity/events", headers=auth).status_code == 200

    @pytest.mark.parametrize("status", [
        {"camera": "c1", "embedding": [0.1] * 512},   # unknown key
        {"camera": "x" * 5000},                        # oversize
        {"enrolled": [1, 2, 3]},                       # wrong type
    ])
    def test_heartbeat_status_is_allow_listed(self, client, status):
        auth = signup(client)
        node, _ = add_node(client, auth)
        r = client.post("/api/node/heartbeat", json={"status": status}, headers=node)
        assert r.status_code == 422
        assert client.get("/api/nodes", headers=auth).status_code == 200

    def test_roster_deduplicates_person_ids(self, client):
        auth = signup(client)
        node, _ = add_node(client, auth)
        people = [{"person_id": "p1", "display_name": "Alice"},
                  {"person_id": "p1", "display_name": "Alice B"}]
        r = client.put("/api/node/roster", json={"people": people}, headers=node)
        assert r.status_code == 200 and r.json()["people"] == 1
        roster = client.get("/api/identity/roster", headers=auth).json()["people"]
        assert [p["display_name"] for p in roster] == ["Alice B"]

    def test_security_headers_present(self, client):
        h = client.get("/").headers
        assert h["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in h["content-security-policy"]

    def test_index_page_served(self, client):
        r = client.get("/")
        assert r.status_code == 200 and "ARGUS Lab Console" in r.text
        assert "innerHTML" not in r.text  # all rendering via textContent
