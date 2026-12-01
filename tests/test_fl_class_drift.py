"""Class-drift fixes (2026-12-01): fixed-object filter, own-data masks, output-layer-only
local training, FedProx term, balanced early stopping, optional COCO rehearsal."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fl_own"))
from common import (CONF_MIN, EMB_DIM, N_CLASSES, Head, balanced_loss,  # noqa: E402
                    train_early_stop)
from own_data import own_masks, static_mask  # noqa: E402


# ---- fixed-object (poster) filter --------------------------------------------

def _unit(rng, n):
    v = rng.normal(size=(n, EMB_DIM)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _scene(rng, poster_blocks=8, people=40):
    """A wall poster re-detected at the same box in `poster_blocks` blocks (2 each),
    plus `people` real people at random boxes with distinct looks."""
    look = _unit(rng, 1)[0]
    boxes, emb, blocks = [], [], []
    for b in range(poster_blocks):
        for _ in range(2):
            boxes.append([0.40, 0.10, 0.55, 0.45])
            # 0.005/dim over 576 dims = noise norm ~0.12 -> pairwise cosine ~0.985
            # (measured poster pairs on Node A: median ~0.95)
            e = look + 0.005 * rng.normal(size=EMB_DIM).astype(np.float32)
            emb.append(e / np.linalg.norm(e))
            blocks.append(f"A-{b}")
    for i in range(people):
        x, y = rng.uniform(0, 0.6, 2)
        boxes.append([x, y, x + 0.3, y + 0.4])
        emb.append(_unit(rng, 1)[0])
        blocks.append(f"A-{100 + i % 10}")
    return np.array(boxes), np.array(emb), np.array(blocks)


def test_static_mask_flags_poster_recurring_in_many_blocks():
    rng = np.random.default_rng(0)
    boxes, emb, blocks = _scene(rng)
    m = static_mask(boxes, emb, blocks, min_blocks=5)
    assert m[:16].all()          # every poster event
    assert not m[16:].any()      # no real person


def test_static_mask_needs_enough_distinct_blocks():
    rng = np.random.default_rng(1)
    boxes, emb, blocks = _scene(rng, poster_blocks=4)   # sees itself in only 3 other blocks
    assert not static_mask(boxes, emb, blocks, min_blocks=5).any()


def test_static_mask_ignores_same_place_different_look():
    """Same box, different appearance (people taking turns at one desk) is not static."""
    rng = np.random.default_rng(2)
    n = 12
    boxes = np.tile([0.3, 0.2, 0.6, 0.9], (n, 1))
    emb = _unit(rng, n)
    blocks = np.array([f"A-{i}" for i in range(n)])
    assert not static_mask(boxes, emb, blocks, min_blocks=5).any()


def test_static_mask_ignores_repeats_inside_one_block():
    rng = np.random.default_rng(3)
    look = _unit(rng, 1)
    boxes = np.tile([0.1, 0.1, 0.3, 0.5], (20, 1))
    emb = np.repeat(look, 20, axis=0)
    blocks = np.array(["A-7"] * 20)      # one 10-minute block: a person standing still
    assert not static_mask(boxes, emb, blocks, min_blocks=5).any()


def test_static_mask_empty_and_off():
    assert static_mask(np.zeros((0, 4)), np.zeros((0, EMB_DIM)), np.array([])).shape == (0,)
    rng = np.random.default_rng(0)
    boxes, emb, blocks = _scene(rng)
    assert not static_mask(boxes, emb, blocks, min_blocks=0).any()


# ---- own-data masks ----------------------------------------------------------------

def _own():
    return {"split": np.array(["train"] * 4 + ["val"] * 3 + ["test"] * 3),
            "conf": np.array([0.9, 0.5, 0.7, 0.8, 0.9, 0.4, 0.9, 0.9, 0.3, 0.8], np.float32)}


def test_own_masks_apply_conf_to_every_split_including_test():
    m = own_masks(_own(), static=None)
    assert m["train"].tolist() == [1, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert m["val"].tolist() == [0, 0, 0, 0, 1, 0, 1, 0, 0, 0]
    assert m["test"].tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 0, 1]   # conf 0.3 dropped from test too


def test_own_masks_drop_static_everywhere():
    static = np.zeros(10, bool); static[[0, 4, 9]] = True
    m = own_masks(_own(), static=static)
    assert not (m["train"] & static).any()
    assert not (m["val"] & static).any()
    assert not (m["test"] & static).any()
    assert m["test"].tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]


def test_own_masks_test_conf_switch_keeps_old_definition():
    m = own_masks(_own(), static=None, test_conf=False)
    assert m["test"].tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]


def test_conf_min_unchanged():
    assert CONF_MIN == 0.6


# ---- local training ---------------------------------------------------------------

def _toy(rng, counts):
    centers = rng.normal(0, 1, (N_CLASSES, EMB_DIM)).astype(np.float32)
    y = np.concatenate([np.full(n, c) for c, n in enumerate(counts)]).astype(int)
    X = centers[y] + 0.3 * rng.normal(size=(len(y), EMB_DIM)).astype(np.float32)
    return X.astype(np.float32), y


def test_output_only_training_leaves_hidden_layer_bit_identical():
    rng = np.random.default_rng(0)
    X, y = _toy(rng, [60, 20, 10, 15])
    h = Head(seed=0)
    w0 = h.get_weights()
    h.fit(X, y, epochs=5, train_layers="output")
    w1 = h.get_weights()
    assert np.array_equal(w0[0], w1[0]) and np.array_equal(w0[1], w1[1])
    assert not np.array_equal(w0[2], w1[2])


def test_train_layers_rejects_unknown_value():
    with pytest.raises(ValueError):
        Head(seed=0).fit(np.zeros((4, EMB_DIM), np.float32), np.zeros(4, int), train_layers="hidden")


def test_prox_term_shrinks_the_update():
    rng = np.random.default_rng(1)
    X, y = _toy(rng, [60, 20, 10, 15])
    start = Head(seed=0).get_weights()

    def moved(mu):
        h = Head(seed=0)
        h.fit(X, y, epochs=20, seed=3, prox_mu=mu, anchor=start)
        return float(np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(h.get_weights(), start))))
    assert moved(5.0) < moved(0.0)


def test_prox_without_anchor_is_an_error():
    with pytest.raises(ValueError):
        Head(seed=0).fit(np.zeros((4, EMB_DIM), np.float32), np.zeros(4, int), prox_mu=1.0)


def test_default_fit_is_unchanged_by_the_new_options():
    """Defaults must reproduce the round-4 training step exactly."""
    rng = np.random.default_rng(2)
    X, y = _toy(rng, [40, 10, 5, 8])
    a, b = Head(seed=0), Head(seed=0)
    a.fit(X, y, epochs=3, seed=5)
    b.fit(X, y, epochs=3, seed=5, train_layers="all", prox_mu=0.0, aux=None)
    assert all(np.array_equal(p, q) for p, q in zip(a.get_weights(), b.get_weights()))


def test_aux_rehearsal_changes_the_update_and_lambda_zero_does_not():
    rng = np.random.default_rng(3)
    X, y = _toy(rng, [40, 10, 0, 5])
    Xa, ya = _toy(rng, [20, 20, 20, 20])
    base = Head(seed=0); base.fit(X, y, epochs=2, seed=1)
    zero = Head(seed=0); zero.fit(X, y, epochs=2, seed=1, aux=(Xa, ya, 0.0))
    some = Head(seed=0); some.fit(X, y, epochs=2, seed=1, aux=(Xa, ya, 1.0))
    assert all(np.array_equal(p, q) for p, q in zip(base.get_weights(), zero.get_weights()))
    assert not all(np.array_equal(p, q) for p, q in zip(base.get_weights(), some.get_weights()))


# ---- balanced early stopping -------------------------------------------------------

def test_balanced_loss_weights_each_present_class_equally():
    h = Head(seed=0)
    rng = np.random.default_rng(4)
    X, y = _toy(rng, [90, 10, 0, 0])
    per = [h.loss(X[y == c], y[y == c]) for c in (0, 1)]
    assert balanced_loss(h, X, y) == pytest.approx(np.mean(per), rel=1e-5)
    assert balanced_loss(h, X[:0], y[:0]) == 0.0


def test_early_stop_uses_fixed_epochs_when_val_has_one_class():
    rng = np.random.default_rng(5)
    Xt, yt = _toy(rng, [50, 9, 0, 11])
    Xv, yv = _toy(rng, [50, 0, 0, 0])        # node B's validation split: all person
    h = Head(seed=0)
    kept = train_early_stop(h, Xt, yt, Xv, yv, epochs=30, seed=0, fallback_epochs=3)
    assert kept == 3


def test_early_stop_balanced_criterion_runs_and_returns_valid_epoch():
    rng = np.random.default_rng(6)
    Xt, yt = _toy(rng, [75, 18, 5, 25])
    Xv, yv = _toy(rng, [50, 9, 0, 10])
    h = Head(seed=0)
    kept = train_early_stop(h, Xt, yt, Xv, yv, epochs=10, seed=0)
    assert 0 <= kept <= 10
    assert balanced_loss(h, Xv, yv) <= balanced_loss(Head(seed=0), Xv, yv) + 1e-6


# ---- mark_static sidecar + load_own --------------------------------------------------

def test_mark_static_writes_sidecar_that_load_own_applies(tmp_path):
    import json as _json

    from mark_static import mark
    from own_data import load_own
    rng = np.random.default_rng(7)
    boxes, emb, blocks = _scene(rng)               # 16 poster rows, 40 people
    n = len(blocks)
    ids = np.array([f"e{i}" for i in range(n)])
    split = np.array(["train", "val", "test", "train"] * (n // 4))
    np.savez(tmp_path / "own.npz", emb=emb, yolo=np.zeros(n, np.int64), conf=np.full(n, 0.9, np.float32),
             split=split, block=blocks, id=ids, t=np.arange(n, dtype=float), track=np.array(["1"] * n))
    with open(tmp_path / "samples.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(_json.dumps({"id": ids[i], "meta": {"box": boxes[i].tolist()}}) + "\n")
        f.write("not json\n")
    out = mark(tmp_path, tmp_path / "samples.jsonl")
    assert out["static"] == 16 and out["with_box"] == n
    own, m, info = load_own(tmp_path)
    assert info["static_filter"] == "on" and info["static_dropped"] == 16
    assert not any(m[s][:16].any() for s in ("train", "val", "test"))


def test_load_own_without_boxes_reports_no_filter(tmp_path):
    from own_data import load_own
    n = 8
    np.savez(tmp_path / "own.npz", emb=np.zeros((n, EMB_DIM), np.float32), yolo=np.zeros(n, np.int64),
             conf=np.full(n, 0.9, np.float32), split=np.array(["train"] * n), block=np.array(["A-0"] * n),
             id=np.array([str(i) for i in range(n)]))
    _, m, info = load_own(tmp_path)
    assert info["static_filter"] == "no boxes" and m["train"].all()


def test_default_fit_matches_round4_code_bit_for_bit():
    """Regression guard: the shipped round-4 Head (commit ca0bb56, copied verbatim to
    tests/_common_round4_snapshot.py) and the new Head give identical weights."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "common_r4", Path(__file__).resolve().parent / "_common_round4_snapshot.py")
    r4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r4)
    rng = np.random.default_rng(11)
    X, y = _toy(rng, [75, 18, 5, 25])
    Xv, yv = _toy(rng, [50, 9, 0, 10])
    old, new = r4.Head(seed=0), Head(seed=0)
    teach_o, teach_n = r4.Head(seed=1), Head(seed=1)
    old.fit(X, y, epochs=4, seed=9, teacher=teach_o, beta=10.0)
    new.fit(X, y, epochs=4, seed=9, teacher=teach_n, beta=10.0)
    assert all(np.array_equal(p, q) for p, q in zip(old.get_weights(), new.get_weights()))


def test_all_nan_boxes_fall_back_and_report_no_boxes(tmp_path):
    from own_data import load_own
    n = 6
    np.savez(tmp_path / "own.npz", emb=np.zeros((n, EMB_DIM), np.float32), yolo=np.zeros(n, np.int64),
             conf=np.full(n, 0.9, np.float32), split=np.array(["train"] * n), block=np.array(["A-0"] * n),
             id=np.array([str(i) for i in range(n)]), box=np.full((n, 4), np.nan, np.float32))
    _, _, info = load_own(tmp_path)
    assert info["static_filter"] == "no boxes"


def test_stale_sidecar_reports_unmatched_rows(tmp_path):
    from own_data import SIDECAR, load_own
    n = 6
    np.savez(tmp_path / "own.npz", emb=np.zeros((n, EMB_DIM), np.float32), yolo=np.zeros(n, np.int64),
             conf=np.full(n, 0.9, np.float32), split=np.array(["train"] * n), block=np.array(["A-0"] * n),
             id=np.array([str(i) for i in range(n)]))
    np.savez(tmp_path / SIDECAR, id=np.array(["0", "1"]), static=np.array([True, False]),
             box=np.zeros((2, 4), np.float32))
    _, m, info = load_own(tmp_path)
    assert info["static_unflagged_rows"] == 4 and info["static_dropped"] == 1 and not m["train"][0]
