"""Class-proportional caps on local training and the server-side COCO gate."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fl_own"))
from common import N_CLASSES, cap_indices, cap_split  # noqa: E402

live_runner = pytest.importorskip("live_runner")


# ---- caps -----------------------------------------------------------------

def _labels(counts):
    return np.concatenate([np.full(n, c) for c, n in enumerate(counts)]).astype(int)


def test_cap_counts_dominant_class_at_ratio_times_second():
    y = _labels([1000, 40, 10, 5])           # person swamps; 2nd = 40 -> cap 120
    keep = cap_indices(y, ratio=3)
    assert np.bincount(y[keep], minlength=N_CLASSES).tolist() == [120, 40, 10, 5]


def test_cap_floor_keeps_tiny_nodes_training():
    y = _labels([300, 4, 0, 1])               # 3 x 4 = 12 < floor 50
    keep = cap_indices(y, ratio=3)
    assert np.bincount(y[keep], minlength=N_CLASSES).tolist() == [50, 4, 0, 1]


def test_cap_keeps_every_minority_example():
    y = _labels([900, 60, 30, 7])
    rng = np.random.default_rng(1)
    y = y[rng.permutation(len(y))]
    keep = cap_indices(y, ratio=3)
    for c in (1, 2, 3):
        assert set(np.flatnonzero(y == c)) <= set(keep)


def test_cap_is_deterministic_and_sorted():
    y = _labels([800, 50, 20, 0])
    a, b = cap_indices(y, ratio=3), cap_indices(y, ratio=3)
    assert np.array_equal(a, b)
    assert np.all(np.diff(a) > 0)
    assert not np.array_equal(a, cap_indices(y, ratio=3, seed=7))  # the seed is what fixes it


def test_cap_ratio_zero_is_off():
    y = _labels([800, 50, 20, 3])
    assert np.array_equal(cap_indices(y, ratio=0), np.arange(len(y)))


def test_cap_leaves_balanced_split_alone_and_handles_empty():
    y = _labels([100, 90, 80, 70])
    assert len(cap_indices(y, ratio=3)) == len(y)
    assert len(cap_indices(np.array([], int), ratio=3)) == 0


def test_cap_split_reports_before_after_and_slices_x():
    y = _labels([500, 30, 0, 2])
    X = np.arange(len(y), dtype=np.float32)[:, None]
    Xc, yc, info = cap_split(X, y, 3)
    assert info["before"] == [500, 30, 0, 2] and info["after"] == [90, 30, 0, 2]
    assert len(Xc) == len(yc) == 122
    assert np.array_equal(Xc[:, 0].astype(int), cap_indices(y, 3))


# ---- COCO gate --------------------------------------------------------------

def _res(prev_key, prev, next_key, nxt):
    return {"base": {"coco": {"balanced_accuracy": 0.88}},
            prev_key: {"coco": {"balanced_accuracy": prev}}, next_key: {"coco": {"balanced_accuracy": nxt}}}


def test_gate_accepts_when_coco_does_not_drop():
    results = {n: _res("round1", 0.88, "round4", 0.88) for n in "ABC"}
    prev, new = live_runner.coco_score(results, "round1"), live_runner.coco_score(results, "round4")
    ok, why = live_runner.coco_gate(prev, new, 1, 4)
    assert ok and "accepted" in why


def test_gate_rejects_a_drop_and_reports_both_numbers():
    results = {n: _res("round2", 0.868, "round3", 0.848) for n in "ABC"}
    ok, why = live_runner.coco_gate(live_runner.coco_score(results, "round2"),
                                    live_runner.coco_score(results, "round3"), 2, 3)
    assert not ok
    assert "84.8%" in why and "86.8%" in why and "round 2" in why


def test_gate_rejects_missing_score():
    assert live_runner.coco_gate(0.88, None, 1, 4)[0] is False


def _model(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"npz")
    return path


def test_latest_global_skips_rejected_rounds(tmp_path):
    start = _model(tmp_path / "saved" / "global.npz")
    live = tmp_path / "live"
    r2, r3 = live / "run-2", live / "run-3"
    _model(r2 / "global-final.npz"); _model(r3 / "global-final.npz")
    live_runner.record_round(2, "2", r2, start, 1, False, "dropped", live=live)
    live_runner.record_round(3, "3", r3, r2 / "global-final.npz", 2, False, "dropped", live=live)
    rounds = json.loads((live / "rounds.json").read_text())
    rounds.insert(0, {"round": 1, "runId": "saved", "dir": str(start.parent), "startedFrom": "base"})
    (live / "rounds.json").write_text(json.dumps(rounds))
    assert live_runner.latest_global(live, start) == (1, start)
    assert live_runner.next_round_number(live, start) == 4


def test_latest_global_takes_newest_accepted(tmp_path):
    start = _model(tmp_path / "saved" / "global.npz")
    live = tmp_path / "live"
    r2, r3 = live / "run-2", live / "run-3"
    _model(r2 / "global-final.npz"); _model(r3 / "global-final.npz")
    live_runner.record_round(2, "2", r2, start, 1, True, "ok", live=live)
    live_runner.record_round(3, "3", r3, r2 / "global-final.npz", 2, False, "dropped", live=live)
    assert live_runner.latest_global(live, start) == (2, r2 / "global-final.npz")
    assert live_runner.next_round_number(live, start) == 4
    rec = json.loads((live / "rounds.json").read_text())[1]
    assert rec["accepted"] is False and rec["gate"] == "dropped" and rec["startRound"] == 2


def test_records_without_accepted_flag_count_as_accepted(tmp_path):
    start = _model(tmp_path / "saved" / "global.npz")
    live = tmp_path / "live"
    r2 = live / "run-2"
    _model(r2 / "global-final.npz")
    (live / "rounds.json").write_text(json.dumps([{"round": 2, "runId": "2", "dir": str(r2),
                                                   "startedFrom": str(start)}]))
    assert live_runner.latest_global(live, start) == (2, r2 / "global-final.npz")
