"""
Swipe console support: active learning scores, confident auto-labels,
swipe and staged provenance.
"""

import numpy as np
import pytest

from src.federated.active import auto_label, score_rows
from src.federated.features import ANOMALY, LABEL_NAMES, N_FEATURES
from src.federated.store import (
    ReviewedLabelConflict, SampleStore, human_prov, is_reviewed, machine_prov, provenance,
)


def vec(cls=0, dwell=0.1):
    x = np.zeros(N_FEATURES, dtype=np.float32)
    x[cls] = 1.0
    x[13] = dwell
    return x


class RowHead:
    """Returns one probability row per event, in store order."""

    def __init__(self, rows):
        self.rows = np.array(rows, dtype=np.float32)

    def predict_proba(self, X):
        return self.rows[: len(X)]


def store_with(tmp_path, n=3):
    store = SampleStore(tmp_path / "samples.jsonl")
    for _ in range(n):
        store.append(vec())
    return store


SURE = [0.97, 0.01, 0.01, 0.0, 0.01]
UNSURE = [0.5, 0.0, 0.0, 0.0, 0.5]
MID = [0.9, 0.02, 0.03, 0.0, 0.05]


def test_scores_report_entropy_and_margin(tmp_path):
    store = store_with(tmp_path)
    out = score_rows(store, RowHead([SURE, UNSURE, MID]), "fl-r1")
    by_n = {s["n"]: s for s in out["scores"]}
    assert by_n[2]["entropy"] > by_n[3]["entropy"] > by_n[1]["entropy"]
    assert by_n[2]["margin"] == pytest.approx(0.0)
    assert by_n[1]["model_label"] == "routine_person"
    assert by_n[2]["p_anomaly"] == pytest.approx(0.5)
    assert len(by_n[1]["x"]) == N_FEATURES


def test_scores_without_model_have_no_probabilities(tmp_path):
    store = store_with(tmp_path)
    out = score_rows(store, RowHead([SURE] * 3), None)
    assert out["count"] == 3
    assert "confidence" not in out["scores"][0]


def test_scores_filter_by_time(tmp_path):
    store = store_with(tmp_path)
    for i, r in enumerate(store._rows):
        r["t"] = 100.0 + i
    out = score_rows(store, RowHead([SURE] * 3), "fl-r1", since=101, until=102)
    assert [s["n"] for s in out["scores"]] == [2]


def test_auto_label_only_confident_unlabelled_and_marks_machine(tmp_path):
    store = store_with(tmp_path)
    out = auto_label(store, RowHead([SURE, UNSURE, MID]), "fl-r1", 0.95)
    assert out["labelled"] == 1
    row = store.by_n(1)
    assert row["y"] == 0
    prov = provenance(row)
    assert prov["origin"] == "machine" and prov["reviewed"] is False
    assert prov["source"] == "auto:model:fl-r1@0.95"
    assert store.by_n(2)["y"] is None and store.by_n(3)["y"] is None
    # Never counted as human.
    X, _ = store.labelled(human_only=True)
    assert len(X) == 0
    assert store.provenance_counts()["machine_auto"] == 1


def test_auto_label_skips_excluded_and_dry_run_writes_nothing(tmp_path):
    store = store_with(tmp_path, 2)
    out = auto_label(store, RowHead([SURE, SURE]), "fl-r1", 0.95, exclude=[1], dry_run=True)
    assert out["labelled"] == 1 and out["events"][0]["n"] == 2
    assert all(r["y"] is None for r in store._rows)


def test_auto_label_needs_a_model(tmp_path):
    store = store_with(tmp_path)
    assert auto_label(store, RowHead([SURE] * 3), None, 0.95)["labelled"] == 0


def test_auto_label_never_touches_reviewed_or_labelled(tmp_path):
    store = store_with(tmp_path, 2)
    store.set_label_by_n(1, ANOMALY, prov=human_prov(ANOMALY, "blind", source="swipe"))
    out = auto_label(store, RowHead([SURE]), "fl-r1", 0.95)
    assert out["considered"] == 1
    assert store.by_n(1)["y"] == ANOMALY


def test_machine_write_cannot_replace_reviewed(tmp_path):
    store = store_with(tmp_path, 1)
    store.set_label_by_n(1, 0, prov=human_prov(0, "blind", source="swipe"))
    with pytest.raises(ReviewedLabelConflict):
        store.set_label_by_n(1, ANOMALY, prov=machine_prov("auto:x"))


def test_swipe_replaces_auto_label(tmp_path):
    store = store_with(tmp_path, 1)
    auto_label(store, RowHead([SURE]), "fl-r1", 0.95)
    store.set_label_by_n(1, ANOMALY, prov=human_prov(ANOMALY, "blind", source="swipe",
                                                     reviewer="Gio", via="swipe:uncertain"))
    prov = provenance(store.by_n(1))
    assert prov["source"] == "swipe" and prov["reviewer"] == "Gio"
    assert prov["origin"] == "human" and is_reviewed(store.by_n(1))


def test_swipe_accept_keeps_machine_origin(tmp_path):
    prov = human_prov(0, "accept", 0, "model:fl-r1", via="swipe", reviewer="Gio", source="swipe")
    assert prov["origin"] == "machine" and prov["reviewed"] is True
    assert prov["source"] == "model:fl-r1" and prov["reviewer"] == "Gio"


def test_staged_is_anomaly_only():
    prov = human_prov(ANOMALY, "staged", via="staging:abc", reviewer="Gio")
    assert prov["source"] == "staged" and prov["review"] == "staged"
    with pytest.raises(ValueError):
        human_prov(0, "staged")


def test_unknown_source_rejected():
    with pytest.raises(ValueError):
        human_prov(0, "blind", source="script")


def test_staged_counted_separately(tmp_path):
    store = store_with(tmp_path, 1)
    store.set_label_by_n(1, ANOMALY, prov=human_prov(ANOMALY, "staged"))
    counts = store.provenance_counts()
    assert counts["reviewed_staged"] == 1 and counts["reviewed_anomalies"] == 1


def test_label_route_records_swipe_reviewer(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import dashboard_routes

    app = FastAPI()
    app.include_router(dashboard_routes.router)
    store = store_with(tmp_path, 1)
    app.state.fl_store = store
    app.state.fl_head = None
    monkeypatch.setattr(dashboard_routes, "_event_from_row",
                        lambda row, head: {"status": "member", "cls": "person"})
    client = TestClient(app)
    res = client.post("/api/events/1/label", json={
        "action": "correct", "label": "anomaly",
        "review": {"kind": "blind", "via": "swipe:uncertain", "reviewer": "Gio",
                   "source": "swipe"}})
    assert res.status_code == 200, res.text
    prov = res.json()["provenance"]
    assert prov["source"] == "swipe" and prov["reviewer"] == "Gio"
    res = client.post("/api/events/1/label", json={
        "action": "correct", "label": "anomaly",
        "review": {"kind": "staged", "via": "staging:s1"}})
    assert res.status_code == 200 and res.json()["provenance"]["source"] == "staged"


# --- anomaly class trains only from human labels ---------------------------

def mixed_store(tmp_path):
    """Machine routine, machine anomaly, human anomaly, human routine."""
    store = store_with(tmp_path, 4)
    store.set_label_by_n(1, 0, prov=machine_prov("auto:x"))
    store.set_label_by_n(2, ANOMALY, prov=machine_prov("auto:x"))
    store.set_label_by_n(3, ANOMALY, prov=human_prov(ANOMALY, "blind", source="swipe"))
    store.set_label_by_n(4, 1, prov=human_prov(1, "blind", source="swipe"))
    return store


def test_labelled_excludes_machine_anomaly_keeps_human_and_routine(tmp_path):
    _, y = mixed_store(tmp_path).labelled()
    assert sorted(y.tolist()) == [0, 1, ANOMALY]  # n=1, n=4, n=3; not n=2


def test_labelled_human_only_unchanged(tmp_path):
    _, y = mixed_store(tmp_path).labelled(human_only=True)
    assert sorted(y.tolist()) == [1, ANOMALY]


def test_labelled_setting_off_restores_machine_anomaly(tmp_path, monkeypatch):
    from src.config import settings
    monkeypatch.setattr(settings, "FL_ANOMALY_HUMAN_ONLY", False)
    _, y = mixed_store(tmp_path).labelled()
    assert sorted(y.tolist()) == [0, 1, ANOMALY, ANOMALY]


def test_auto_label_skips_anomaly_and_reports_it(tmp_path):
    store = store_with(tmp_path, 2)
    ANOM = [0.01, 0.0, 0.0, 0.0, 0.99]
    out = auto_label(store, RowHead([SURE, ANOM]), "fl-r1", 0.95)
    assert out["labelled"] == 1 and out["skipped_anomaly"] == 1
    assert sum(out["per_label"].values()) == 1
    assert store.by_n(2)["y"] is None


def test_auto_label_setting_off_labels_anomaly(tmp_path, monkeypatch):
    from src.config import settings
    monkeypatch.setattr(settings, "FL_ANOMALY_HUMAN_ONLY", False)
    store = store_with(tmp_path, 1)
    out = auto_label(store, RowHead([[0.01, 0.0, 0.0, 0.0, 0.99]]), "fl-r1", 0.95)
    assert out["labelled"] == 1 and out["skipped_anomaly"] == 0
    assert store.by_n(1)["y"] == ANOMALY


# --- dashboard swipe view: queue route and the review it posts ---------------

@pytest.fixture
def swipe_api(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api import dashboard_routes, trial_routes
    from src.federated import model_state
    from src.federated.head import FederatedHead

    monkeypatch.setattr(model_state.settings, "DATA_DIR", tmp_path)
    app = FastAPI()
    app.include_router(dashboard_routes.router)
    app.include_router(trial_routes.router)
    app.state.fl_store = SampleStore(tmp_path / "samples.jsonl")
    app.state.fl_head = FederatedHead(seed=0)
    app.state.fl_model_state = None
    store = app.state.fl_store
    store.append(vec(0, 1.0))                      # 1: rule says anomaly
    store.append(vec(1, 0.1))                      # 2: routine vehicle
    store.append(vec(0, 0.1))                      # 3: routine person
    store.append(vec(0, 0.1), meta={"synthetic": True})  # 4: never a card
    return TestClient(app), app


def _swipe_review(card, label, reviewer="Gio"):
    """The body the dashboard's swipe view posts for one decision."""
    s = card["suggestion"]
    return {"action": "correct", "label": label, "review": {
        "kind": "accept" if label == s["label"] else "correct",
        "suggested_label": s["label"], "suggested_source": s["source"],
        "via": "swipe:dashboard", "reviewer": reviewer, "source": "swipe"}}


def test_swipe_queue_is_empty_until_suggestions_are_generated(swipe_api):
    client, _ = swipe_api
    res = client.get("/api/federated/swipe/queue").json()
    assert res["remaining"] == 0 and res["cards"] == []
    assert res["labels"] == list(LABEL_NAMES)


def test_swipe_queue_joins_suggestions_to_events(swipe_api):
    client, _ = swipe_api
    client.post("/api/federated/suggestions/generate", json={})
    res = client.get("/api/federated/swipe/queue").json()
    assert res["remaining"] == 3
    by_n = {c["n"]: c for c in res["cards"]}
    assert set(by_n) == {1, 2, 3}                   # synthetic row 4 is not a card
    assert by_n[1]["suggestion"]["label"] == "anomaly"
    assert by_n[2]["cls"] == "vehicle"
    assert by_n[2]["suggestion"]["label"] == "routine_vehicle"
    assert {"snapshot", "clip", "ts", "zone"} <= set(by_n[3])


def test_swipe_queue_limit_and_order(swipe_api):
    client, _ = swipe_api
    client.post("/api/federated/suggestions/generate", json={})
    res = client.get("/api/federated/swipe/queue?limit=1").json()
    assert res["remaining"] == 3 and len(res["cards"]) == 1
    # Rule-only suggestions have no uncertainty: newest first.
    assert res["cards"][0]["n"] == 3


def test_swipe_order_puts_least_sure_first():
    from src.api.trial_routes import _swipe_order
    rows = [{"n": 1, "uncertainty": 0.1}, {"n": 2, "uncertainty": None},
            {"n": 3, "uncertainty": 0.9}, {"n": 4, "uncertainty": None}]
    assert [r["n"] for r in sorted(rows, key=_swipe_order)] == [3, 1, 4, 2]


def test_swipe_accept_and_flip_land_as_reviewed_swipe_labels(swipe_api):
    client, app = swipe_api
    client.post("/api/federated/suggestions/generate", json={})
    cards = {c["n"]: c for c in client.get("/api/federated/swipe/queue").json()["cards"]}

    # Right swipe: accept the suggestion as it is.
    res = client.post("/api/events/2/label", json=_swipe_review(cards[2], "routine_vehicle"))
    assert res.status_code == 200, res.text
    prov = res.json()["provenance"]
    assert prov["reviewed"] is True and prov["review"] == "accept"
    assert prov["origin"] == "machine" and prov["source"] == cards[2]["suggestion"]["source"]
    assert prov["via"] == "swipe:dashboard" and prov["reviewer"] == "Gio"

    # Left swipe: flip the anomaly suggestion to routine for its class.
    res = client.post("/api/events/1/label", json=_swipe_review(cards[1], "routine_person"))
    assert res.status_code == 200, res.text
    prov = res.json()["provenance"]
    assert prov["origin"] == "human" and prov["source"] == "swipe"
    assert prov["review"] == "correct" and prov["suggested_label"] == "anomaly"

    store = app.state.fl_store
    assert is_reviewed(store.by_n(1)) and is_reviewed(store.by_n(2))
    after = client.get("/api/federated/swipe/queue").json()
    assert after["remaining"] == 1 and [c["n"] for c in after["cards"]] == [3]


def test_swipe_queue_needs_a_store(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import trial_routes

    app = FastAPI()
    app.include_router(trial_routes.router)
    app.state.fl_store = None
    assert TestClient(app).get("/api/federated/swipe/queue").status_code == 503


def test_swipe_queue_exclude_keeps_skipped_out_of_the_batch(swipe_api):
    client, _ = swipe_api
    client.post("/api/federated/suggestions/generate", json={})
    res = client.get("/api/federated/swipe/queue?limit=1&exclude=3,2").json()
    assert [c["n"] for c in res["cards"]] == [1]
    assert res["remaining"] == 3          # skipping is not deciding


def test_swipe_queue_rejects_a_bad_exclude(swipe_api):
    client, _ = swipe_api
    assert client.get("/api/federated/swipe/queue?exclude=1,x").status_code == 422


def test_swipe_queue_ignores_suggestions_for_missing_rows(swipe_api):
    client, app = swipe_api
    client.post("/api/federated/suggestions/generate", json={})
    app.state.fl_store._rows = [r for r in app.state.fl_store._rows if r["n"] != 3]
    res = client.get("/api/federated/swipe/queue").json()
    assert res["remaining"] == 2 and 3 not in [c["n"] for c in res["cards"]]
