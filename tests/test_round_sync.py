"""round_sync: the 'too few to score' filter, FedAvg weights, and the runner hook."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fl_own"))
round_sync = pytest.importorskip("round_sync")
from common import metrics  # noqa: E402


def test_filtered_metrics_leaves_out_classes_below_min():
    # 20 person (all right), 12 vehicle (all wrong), 1 package (wrong): the single
    # package must not count in the headline balanced accuracy.
    y = np.array([0] * 20 + [1] * 12 + [3])
    pred = np.array([0] * 20 + [0] * 12 + [0])
    groups = np.arange(len(y))
    full = metrics(y, pred, groups=groups)
    scored, too_few = round_sync.filtered_metrics(y, pred, groups, metrics, 10)
    assert full["balanced_accuracy"] == pytest.approx(1 / 3, abs=1e-3)
    assert scored["balanced_accuracy"] == pytest.approx(0.5, abs=1e-3)
    assert too_few == [{"cls": 3, "n": 1}]
    assert scored["balanced_accuracy_95"] is not None


def test_filtered_metrics_returns_none_when_nothing_scorable():
    y = np.array([0, 0, 3])
    scored, too_few = round_sync.filtered_metrics(y, y, np.arange(3), metrics, 10)
    assert scored is None
    assert too_few == [{"cls": 0, "n": 2}, {"cls": 3, "n": 1}]


def test_fedavg_weights_are_examples_over_total():
    w = round_sync.fedavg_weights({"A": 259, "B": 332, "C": 514})
    assert w == {"A": 0.2344, "B": 0.3005, "C": 0.4652}
    assert round_sync.fedavg_weights({"A": None, "B": 10}) == {"A": None, "B": 1.0}


def test_node_script_embeds_the_filter():
    src = round_sync.node_script()
    assert "def filtered_metrics" in src
    assert "MIN_TEST = 10" in src
    assert '"human"' not in src


def test_runner_hook_never_raises(tmp_path, monkeypatch):
    import live_runner

    def boom(*a, **k):
        raise OSError("no python")

    monkeypatch.setattr(live_runner.subprocess, "Popen", boom)
    live_runner.start_round_sync(3, tmp_path)  # must not raise
