"""V2 runner: the round always ends in done/error, never a stale active phase (console stuck, 12-06 r4v2)."""

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fl_own"))
R = pytest.importorskip("live_runner_v2")


def test_heartbeat_never_posts_after_end(monkeypatch):
    posts, in_disk = [], threading.Event()

    def slow_disk():                      # like an ssh to a node that just dropped
        in_disk.set()
        time.sleep(0.5)
        return {"A": {"used": "unreachable"}}

    monkeypatch.setattr(R.L, "post", lambda **kw: posts.append(kw))
    monkeypatch.setattr(R.L, "disk", slow_disk)
    monkeypatch.setattr(R.Beat, "loop", lambda self: _fast_loop(self))
    b = R.Beat(5)
    b.phase = "scoring"
    b.th.start()
    assert in_disk.wait(2)
    b.end(phase="done", message="finished")
    time.sleep(0.7)                        # give a late heartbeat every chance to land
    assert posts[-1]["phase"] == "done"
    assert not any(p.get("phase") == "scoring" for p in posts)


def _fast_loop(self):                      # Beat.loop with a 0.01 s period instead of 8 s
    orig = self.stop.wait
    self.stop.wait = lambda t: orig(0.01)
    try:
        R.Beat.__dict__["_orig_loop"](self)
    finally:
        self.stop.wait = orig


R.Beat._orig_loop = R.Beat.loop


@pytest.mark.parametrize("err,expect", [
    ("scoring failed on Node B: Node B: ssh: connect to host timed out", "V2 round r5v2: scoring incomplete: Node B (Node B: ssh"),
    ("scoring failed on Node C: Command '['ssh']' timed out after 900 seconds", "scoring incomplete: Node C (Command"),
    (None, "V2 round r5v2: scoring incomplete: no results"),
])
def test_scoring_error_names_the_node(err, expect):
    assert expect in R.scoring_error("r5v2", err)


def test_node_drop_in_scoring_ends_round_as_error(monkeypatch, tmp_path):
    posts = []
    monkeypatch.setattr(R.L, "post", lambda **kw: posts.append(kw))
    monkeypatch.setattr(R.L, "disk", lambda: {})
    monkeypatch.setattr(R.L, "client_state", lambda n, d: {"status": "done"})
    monkeypatch.setattr(R.O, "load", lambda *a: dict(R.O.DEFAULTS, _file=None))
    plan = {"round": 5, "startName": "r4v2", "name": "r5v2", "startRound": 4, "startModel": "r4.npz",
            "out": str(tmp_path / "run"), "nodeRundir": "~/x", "recipe": []}
    monkeypatch.setattr(R.V, "plan", lambda recipe, run_id: dict(plan))
    monkeypatch.setattr(R, "chunk_paths", lambda k: {"A": Path(__file__)})
    monkeypatch.setattr(R.V, "stage", lambda s, dry: 0)
    monkeypatch.setattr(R.hashlib, "sha256", lambda b: type("H", (), {"hexdigest": lambda self: R.V.BASE_SHA256})())
    monkeypatch.setattr(R.V, "BASE", Path(__file__))
    monkeypatch.setattr(R.V, "preflight", lambda sha: None)
    monkeypatch.setattr(R.V, "train", lambda p, out, run_id: (out / "server.log").write_text("ok") and None)
    monkeypatch.setattr(R.V, "score", lambda p, out: (None, "scoring failed on Node B: Node B: ssh: timed out"))
    monkeypatch.setattr(R.V, "record", lambda *a, **k: pytest.fail("a failed round must not be recorded"))
    R.run_v2_round("test")
    last = posts[-1]
    assert last["phase"] == "error" and "scoring incomplete: Node B" in last["error"]
