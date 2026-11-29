"""
The fine-tune gate's held-out set and tie-break (2026-11-29).

Every local fine-tune on Nodes A and B passed only because both models were
100% on labels the live model had made itself, and candidates were judged on
a positional split that reshuffled whenever a row was added. These pin the
fixes: a split decided by row id, judging on human labels when there are
enough, and a loss tie-break that is not decided by rounding.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def store(tmp_path):
    from src.federated.store import SampleStore

    s = SampleStore(tmp_path / "samples.jsonl")
    s.bootstrap("driveway", 600, seed=5)
    return s


@pytest.fixture
def node(tmp_path, monkeypatch, store):
    from src.federated import model_state
    from src.federated.head import FederatedHead

    monkeypatch.setattr(model_state.settings, "DATA_DIR", tmp_path)
    app = SimpleNamespace(state=SimpleNamespace(
        fl_head=FederatedHead(seed=0), fl_store=store, fl_model_state=None))
    return app, model_state


def _ids(split_rows):
    return {tuple(np.round(x, 5)) for x in split_rows}


def test_holdout_membership_is_decided_by_row_id():
    from src.federated.store import in_holdout

    ids = [f"abc-{i:05d}" for i in range(5000)]
    first = [in_holdout(i) for i in ids]

    assert first == [in_holdout(i) for i in ids]
    assert 0.17 < sum(first) / len(ids) < 0.23


def test_a_row_never_changes_side_as_the_store_grows(store):
    before = store.labelled_split()
    store.bootstrap("driveway", 300, seed=9)
    after = store.labelled_split()

    assert _ids(before["Xv"]) <= _ids(after["Xv"])
    assert not (_ids(before["Xt"]) & _ids(after["Xv"]))


def test_train_and_held_out_are_disjoint_and_cover_every_label(store):
    X, _ = store.labelled()
    split = store.labelled_split()

    assert len(split["Xt"]) + len(split["Xv"]) + len(split["Xtest"]) == len(X)
    assert not (_ids(split["Xt"]) & _ids(split["Xv"]))
    assert not (_ids(split["Xt"]) & _ids(split["Xtest"]))
    assert not (_ids(split["Xv"]) & _ids(split["Xtest"]))


def test_split_shares_are_about_64_16_20():
    from collections import Counter
    from src.federated.store import split_of

    c = Counter(split_of(f"id-{i}") for i in range(20000))

    assert abs(c["test"] / 20000 - 0.20) < 0.015
    assert abs(c["val"] / 20000 - 0.16) < 0.015


def test_gate_uses_machine_and_human_rows_until_enough_are_reviewed(node, store, tmp_path):
    from src.federated.head import FederatedHead

    app, ms = node
    h = FederatedHead(seed=0)
    h.save(tmp_path / "c.npz")

    decision = ms.accept_candidate(app, tmp_path / "c.npz", "local-train")

    assert decision["gate_set"] == "all"
    assert decision["val_human"] == 0


def test_gate_judges_on_human_rows_once_there_are_enough(node, store, tmp_path):
    from src.federated.head import FederatedHead
    from src.federated.store import human_prov, split_of

    app, ms = node
    held = [r for r in store._rows if r.get("y") is not None and split_of(r["id"]) == "val"]
    for r in held[:ms.MIN_HUMAN_VAL]:
        store.set_label(r["id"], r["y"], prov=human_prov(r["y"], "blind"))
    FederatedHead(seed=0).save(tmp_path / "c.npz")

    decision = ms.accept_candidate(app, tmp_path / "c.npz", "local-train")

    assert decision["gate_set"] == "human"
    assert decision["val_samples"] == ms.MIN_HUMAN_VAL


def test_loss_tie_break_margin_is_at_least_one_sample_turning_to_a_coin_flip(
        node, store, tmp_path):
    from src.federated.head import FederatedHead

    app, ms = node
    FederatedHead(seed=0).save(tmp_path / "c.npz")

    decision = ms.accept_candidate(app, tmp_path / "c.npz", "local-train")

    assert decision["loss_margin"] >= round(math.log(2) / decision["val_samples"], 4)


def test_rows_without_an_id_fall_back_to_their_sequence_number(store):
    for r in store._rows[:50]:
        r.pop("id", None)

    split = store.labelled_split()

    assert len(split["Xt"]) + len(split["Xv"]) + len(split["Xtest"]) == len(store.labelled()[0])


def test_local_train_refuses_an_empty_side_of_the_split(tmp_path, monkeypatch):
    from src.api.trial_routes import _train_local_candidate
    from src.federated.head import FederatedHead
    from src.federated.store import SampleStore, split_of

    s = SampleStore(tmp_path / "s.jsonl")
    s.bootstrap("driveway", 60, seed=1)
    # Keep only non-train rows labelled: nothing left to train on.
    for r in s._rows:
        if split_of(r["id"]) == "train":
            r["y"] = None
    app = SimpleNamespace(state=SimpleNamespace(fl_store=s, fl_head=FederatedHead(seed=0)))

    with pytest.raises(ValueError):
        _train_local_candidate(app, 1)


def test_routine_only_keeps_anomaly_out_of_training_and_the_gate(store, monkeypatch):
    from src.federated import store as store_mod
    from src.federated.features import ANOMALY
    from src.federated.store import human_prov

    for r in list(store._rows)[:40]:
        store.set_label(r["id"], ANOMALY, prov=human_prov(ANOMALY, "blind"))
    assert (store.labelled()[1] == ANOMALY).any()

    monkeypatch.setattr(store_mod.settings, "FL_ROUTINE_ONLY", True)
    split = store.labelled_split()

    assert not (store.labelled()[1] == ANOMALY).any()
    assert not (split["yt"] == ANOMALY).any() and not (split["yv"] == ANOMALY).any()
