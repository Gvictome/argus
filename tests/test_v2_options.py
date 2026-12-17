"""V2 chain optional switches (sim-to-live amendment, 2026-12-06): defaults = original behaviour."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fl_own"))
O = pytest.importorskip("v2_options")


def test_no_file_means_original_behaviour(tmp_path):
    o = O.load(tmp_path / "absent.json")
    assert O.is_default(o) and o["_file"] is None
    assert o["gate"] == "coco_prev" and o["data"] == "chunk" and o["start_from_base_at_round"] is None
    assert o["refuse_stale_clients"] is False


@pytest.mark.parametrize("bad", [{"gaet": "truth_dev"}, {"gate": "coco"}, {"data": "all"},
                                 {"coco_floor": 88}, {"start_from_base_at_round": 0},
                                 {"start_from_base_at_round": True}, {"refuse_stale_clients": "yes"}])
def test_bad_options_fail_fast(tmp_path, bad):
    f = tmp_path / "v2_options.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        O.load(f)


def test_restart_from_base_is_one_shot():
    o = {**O.DEFAULTS, "start_from_base_at_round": 4}
    p4 = O.apply_start({"round": 4, "startRound": 1, "startName": "r1v2", "startModel": "r1.npz"}, o, base=Path("b.npz"))
    assert (p4["startRound"], p4["startName"], p4["startModel"], p4["restartFromBase"]) == (0, "base", "b.npz", True)
    p5 = O.apply_start({"round": 5, "startRound": 4, "startName": "r4v2", "startModel": "r4.npz"}, o, base=Path("b.npz"))
    assert p5["startName"] == "r4v2" and "restartFromBase" not in p5


def _npz(path, ids, split):
    n = len(ids)
    np.savez(path, emb=np.zeros((n, 576), np.float32), y=np.arange(n) % 4, split=np.array(split),
             id=np.array(ids), source=np.array(["coco"] * n))
    return path


def test_merge_keeps_splits_and_refuses_overlap(tmp_path):
    a = _npz(tmp_path / "a.npz", ["a1", "a2", "a3", "a4"], ["train", "train", "val", "test"])
    b = _npz(tmp_path / "b.npz", ["b1", "b2"], ["train", "val"])
    m = O.merge_full_chunk(a, b)
    assert len(m["y"]) == 6 and list(m["split"]).count("val") == 2 and set(m) == {"emb", "y", "split", "id", "source"}
    c = _npz(tmp_path / "c.npz", ["a2", "c9"], ["train", "val"])
    with pytest.raises(ValueError):
        O.merge_full_chunk(a, c)


def test_full_plus_chunk_checks_manifests_and_never_overwrites(tmp_path):
    full, chunks, out = tmp_path / "full", tmp_path / "chunks", tmp_path / "out"
    full.mkdir(); chunks.mkdir()
    fa = _npz(full / "slice_A.npz", ["a1", "a2"], ["train", "val"])
    ca = _npz(chunks / "chunk4_A.npz", ["c1", "c2"], ["train", "val"])
    import hashlib
    (full / "slices.manifest.json").write_text(json.dumps({"A": hashlib.sha256(fa.read_bytes()).hexdigest()}))
    (chunks / "chunks.manifest.json").write_text(json.dumps({"x": "not it"}))
    with pytest.raises(ValueError):                       # chunk sha not in its manifest
        O.full_plus_chunk(4, ["A"], out, chunks=chunks, full=full)
    (chunks / "chunks.manifest.json").write_text(json.dumps({"A": hashlib.sha256(ca.read_bytes()).hexdigest()}))
    assert O.full_plus_chunk(4, ["A"], None, chunks=chunks, full=full)["A"]["train"] == [2, 0, 0, 0]   # a1 and c1, both label 0
    assert not out.exists()                               # dry: nothing written
    res = O.full_plus_chunk(4, ["A"], out, chunks=chunks, full=full)
    assert res["A"].name == "full_plus_chunk4_A.npz" and len(np.load(res["A"])["y"]) == 4
    with pytest.raises(FileExistsError):
        O.full_plus_chunk(4, ["A"], out, chunks=chunks, full=full)


# The live r2v2 / r3v2 DEV numbers (results/truthslice/dev_V2 chain r{2,3}v2 ...json)
R2 = dict(rule={"1_coco": False, "2_truth_ba": True, "3_no_class_worse": True, "pass": False},
          truth={"ba_r1": 0.8466, "ba": 0.861, "delta": 0.0144, "p": 0.002}, coco=0.875,
          vs_base={"lost": 8, "gained": 5, "p": 0.581, "worse_classes": ["person"]})
R3 = dict(rule={"1_coco": False, "2_truth_ba": True, "3_no_class_worse": True, "pass": False},
          truth={"ba_r1": 0.8466, "ba": 0.8577, "delta": 0.0111, "p": 0.036}, coco=0.865,
          vs_base={"lost": 17, "gained": 8, "p": 0.108, "worse_classes": ["person"]})


@pytest.mark.parametrize("case,mode,expect", [(R2, "point", False), (R3, "point", False),
                                              (R2, "mcnemar", True), (R3, "mcnemar", True)])
def test_truth_dev_decision_on_live_rounds(case, mode, expect):
    o = {**O.DEFAULTS, "gate": "truth_dev", "coco_floor_mode": mode}
    ok, why = O.truth_dev_decision(case["rule"], case["truth"], case["coco"], case["vs_base"], o)
    assert ok is expect
    assert "person" in why                                # the COCO watch is always reported


def test_truth_dev_decision_needs_truth_and_floor():
    o = {**O.DEFAULTS, "gate": "truth_dev"}
    vs = {"lost": 0, "gained": 3, "p": 0.25, "worse_classes": []}
    t = {"ba_r1": 0.8466, "ba": 0.85, "delta": 0.003, "p": 0.2}
    assert O.truth_dev_decision({"2_truth_ba": False, "3_no_class_worse": True}, t, 0.885, vs, o)[0] is False
    assert O.truth_dev_decision({"2_truth_ba": True, "3_no_class_worse": False}, t, 0.885, vs, o)[0] is False
    assert O.truth_dev_decision({"2_truth_ba": True, "3_no_class_worse": True}, t, 0.885, vs, o)[0] is True
    assert O.truth_dev_decision({"2_truth_ba": True, "3_no_class_worse": True}, t, None, vs, o)[0] is False


def test_truth_dev_gate_fails_closed():
    def boom(_):
        raise RuntimeError("benchmarks missing")
    ok, why, extra = O.truth_dev_gate(Path("x.npz"), 0.9, {**O.DEFAULTS, "gate": "truth_dev"}, judge=boom)
    assert ok is False and "failed" in why and extra == {}


def test_stale_client_check():
    calls = []

    def ssh(node, cmd, timeout):
        calls.append(cmd)
        return "4242 .venv/bin/python /home/x/argus-fl/code/client.py own C ..." if node == "C" else ""
    msg = O.stale_clients(ssh, {"A": "a", "B": "b", "C": "c"})
    assert msg and "Node C" in msg and "Node A" not in msg
    assert all("[c]lient.py own" in c for c in calls)
    assert O.stale_clients(lambda n, c, t: "", {"A": "a"}) is None


# ---- completeness check (r4v2: Node A power-cycled; r3v2: stray client) ----

def _run(tmp_path, states, sizes, log):
    for n, size in sizes.items():
        if size is not None:
            (tmp_path / f"local-{n}.npz").write_bytes(b"x" * size)
    (tmp_path / "server.log").write_text(log)
    return O.completeness(states, tmp_path, ["A", "B", "C"])


OK_LOG = ("configure_fit: strategy sampled 3 clients (out of 3)\n"
          "configure_evaluate: strategy sampled 3 clients (out of 3)\n")
DONE = {"update_norm": 1.2, "kept_epoch": 4}


def test_complete_round_has_no_problems(tmp_path):
    assert _run(tmp_path, {"A": DONE, "B": DONE, "C": DONE}, {"A": 10, "B": 10, "C": 10}, OK_LOG) == []


def test_r4v2_like_round_is_flagged(tmp_path):
    probs = _run(tmp_path, {"A": {"status": "connecting"}, "B": DONE, "C": DONE}, {"A": 0, "B": None, "C": 10}, OK_LOG)
    text = " | ".join(probs)
    assert "Node A: no fit record" in text and "local-A.npz is 0 bytes" in text and "Node B: local model not pulled" in text
    assert not any("Node C" in p for p in probs)


def test_norm_zero_and_stray_client_are_flagged(tmp_path):
    log = OK_LOG.replace("evaluate: strategy sampled 3 clients (out of 3)", "evaluate: strategy sampled 4 clients (out of 4)")
    probs = _run(tmp_path, {"A": {"update_norm": 0.0, "kept_epoch": 0}, "B": DONE, "C": DONE}, {"A": 9, "B": 9, "C": 9}, log)
    assert any("update norm 0" in p for p in probs) and any("4 clients (out of 4)" in p for p in probs)


LIVE = Path(__file__).resolve().parents[3] / "09 Data" / "fl-own" / "live" / "V2 chain"


@pytest.mark.parametrize("run,clients,expect", [
    ("V2 chain r2v2 run-202612061927", "clients.json", []),
    ("V2 chain r1v2 run-202612061914", "clients.json", ["Node A: update norm 0"]),
    ("V2 chain r3v2 run-202612061959", "clients.json", ["Node C: no fit record", "Node C: local model not pulled", "4 clients (out of 4)"]),
    ("V2 chain r4v2 run-202612062058", "clients.orig-20261206.json", ["Node A: no fit record", "local-A.npz is 0 bytes"]),
])
def test_completeness_on_todays_live_runs(run, clients, expect):
    d = LIVE / run
    if not (d / clients).exists():
        pytest.skip("live run folder not on this machine")
    probs = O.completeness(json.loads((d / clients).read_text()), d, ["A", "B", "C"])
    text = " | ".join(probs)
    assert all(e in text for e in expect), probs
    if not expect:
        assert probs == []


# ---- retro_accept_rounds (amendment Sun 12-06 ~5 PM: r5v2 becomes the head for rounds 6-7) ----

def test_retro_accept_moves_start_and_leaves_record(tmp_path):
    for r in (4, 5):
        (tmp_path / f"r{r}").mkdir(); (tmp_path / f"r{r}" / "global-final.npz").write_bytes(b"x")
    rounds = [{"round": 4, "accepted": True, "dir": str(tmp_path / "r4")},
              {"round": 5, "accepted": False, "dir": str(tmp_path / "r5")}]
    mo, nm = (lambda r: Path(r["dir"]) / "global-final.npz"), (lambda n: f"r{n}v2")
    plan = lambda rnd: {"round": rnd, "startRound": 4, "startName": "r4v2", "startModel": "r4"}
    o = {**O.DEFAULTS, "retro_accept_rounds": [5]}
    p6 = O.apply_retro(plan(6), o, rounds, mo, nm)
    assert (p6["startRound"], p6["startName"], p6["retroAccepted"]) == (5, "r5v2", 5)
    assert rounds[1]["accepted"] is False                       # the record is not rewritten
    assert O.apply_retro(plan(6), O.DEFAULTS, rounds, mo, nm)["startRound"] == 4   # default: unchanged
    # round 7 after a rejected round 6: still r5v2; after an accepted round 6: r6v2
    rej = rounds + [{"round": 6, "accepted": False, "dir": str(tmp_path / "r5")}]
    assert O.apply_retro(plan(7), o, rej, mo, nm)["startRound"] == 5
    (tmp_path / "r6").mkdir(); (tmp_path / "r6" / "global-final.npz").write_bytes(b"x")
    acc = rounds + [{"round": 6, "accepted": True, "dir": str(tmp_path / "r6")}]
    assert O.apply_retro({"round": 7, "startRound": 6, "startName": "r6v2", "startModel": "r6"}, o, acc, mo, nm)["startRound"] == 6


@pytest.mark.parametrize("bad", [5, [0], ["5"], [True]])
def test_retro_accept_bad_values(tmp_path, bad):
    f = tmp_path / "v2_options.json"
    f.write_text(json.dumps({"retro_accept_rounds": bad}))
    with pytest.raises(SystemExit):
        O.load(f)
