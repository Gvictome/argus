"""judge_round: round resolution, noise-aware verdicts, McNemar, rendering (synthetic data)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fl_own"))
import judge_round as jr  # noqa: E402
from common import CLASSES, Head, metrics  # noqa: E402


def _block(correct_per_class, n=150, bleed_to=0):
    """COCO metrics where class c gets correct_per_class[c] of n right and the
    misses go to class `bleed_to` (0 = person: the drift pattern)."""
    y, p = [], []
    for c, k in enumerate(correct_per_class):
        y += [c] * n
        wrong = bleed_to if c != bleed_to else (c + 1) % 4
        p += [c] * k + [wrong] * (n - k)
    return metrics(np.array(y), np.array(p), boot=20)


def _write_run(tmp, rnd, results, accepted=False, start_round=1, evals=None):
    run = tmp / f"run-{rnd}"
    run.mkdir()
    for n, r in results.items():
        (run / f"results-{n}.json").write_text(json.dumps(r))
    for n, e in (evals or {}).items():
        (run / f"eval-{n}.json").write_text(json.dumps(e))
    rec = {"round": rnd, "dir": str(run), "startRound": start_round, "accepted": accepted, "gate": "g"}
    f = tmp / "rounds.json"
    rounds = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps(rounds + [rec]))
    return run


def _own(per_class_right, per_class_n):
    y, p = [], []
    for c, (k, n) in enumerate(zip(per_class_right, per_class_n)):
        y += [c] * n
        p += [c] * k + [0 if c else 1] * (n - k)
    return metrics(np.array(y), np.array(p), boot=20)


def _results(r1, new, rnd):
    own = _own([70, 0, 5, 5], [80, 0, 9, 12])
    return {"round1": {"coco": _block(r1), "own": own}, f"round{rnd}": {"coco": _block(new), "own": own}}


def test_compare_calls_small_changes_noise_and_large_ones_real():
    assert jr.compare(0.833, 0.767, 150).verdict == "same"      # round 4 package: inside +/-6.7
    assert jr.compare(0.833, 0.693, 150).verdict == "down"      # round 3 package: real drop
    assert jr.compare(0.70, 0.90, 150).verdict == "up"
    assert jr.compare(0.5, 1.0, 3).verdict == "n/a"             # too few examples


def test_mcnemar_exact_matches_known_values():
    assert jr.mcnemar_exact(13, 5) == pytest.approx(0.0963, abs=1e-4)   # round 4 vs round 1
    assert jr.mcnemar_exact(0, 0) == 1.0
    assert jr.mcnemar_exact(5, 5) == 1.0


def test_resolve_latest_number_and_dir(tmp_path):
    run4 = _write_run(tmp_path, 4, _results([131, 129, 143, 125], [134, 130, 141, 115], 4))
    run5 = _write_run(tmp_path, 5, _results([131, 129, 143, 125], [131, 129, 143, 125], 5))
    assert jr.resolve(None, tmp_path)[1] == run5
    assert jr.resolve("4", tmp_path)[1] == run4
    assert jr.resolve(str(run4), tmp_path)[0]["round"] == 4
    with pytest.raises(SystemExit):
        jr.resolve("9", tmp_path)


def test_judge_flags_package_drop_and_person_drift(tmp_path):
    run = _write_run(tmp_path, 4, {n: _results([131, 129, 143, 125], [134, 130, 141, 104], 4) for n in "ABC"})
    rec, _ = jr.resolve("4", tmp_path)
    j = jr.judge(rec, jr.load_results(run))
    assert j["baseline"] == "round1"
    assert j["coco_per_class"]["package"]["verdict"] == "down"
    assert j["package_held"] is False
    assert j["predicted"]["new"][0] > j["predicted"]["old"][0]
    text = jr.render(j, color=False)
    assert text.splitlines()[1].startswith("PACKAGE recall: 83.3% -> 69.3%")
    assert "drifting toward person" in text and "gate rejected" in text
    assert "AGREEMENT WITH YOLO" in text


def test_judge_package_held_and_filter_shown(tmp_path):
    evals = {"A": {"own_filter": {"static_filter": True, "static_source": "sidecar", "static_dropped": 352}}}
    run = _write_run(tmp_path, 6, {n: _results([131, 129, 143, 125], [131, 129, 143, 127], 6) for n in "ABC"},
                     accepted=True, evals=evals)
    rec, _ = jr.resolve("6", tmp_path)
    j = jr.judge(rec, jr.load_results(run), evals=jr._load_per_node(run, "eval"))
    assert j["package_held"] is True
    text = jr.render(j, color=False)
    assert "dropped 352 fixed-object events" in text and "gate accepted" in text


def test_missing_filter_info_is_reported_not_guessed(tmp_path):
    run = _write_run(tmp_path, 5, {"A": _results([131] * 4, [131] * 4, 5)})
    j = jr.judge(jr.resolve("5", tmp_path)[0], jr.load_results(run))
    assert "filter state is unknown" in jr.render(j, color=False)


def test_baseline_falls_back_to_start_round(tmp_path):
    own = _own([1, 0, 0, 0], [1, 0, 0, 0])
    res = {"round6": {"coco": _block([131] * 4), "own": own}, "round7": {"coco": _block([132] * 4), "own": own}}
    run = _write_run(tmp_path, 7, {"A": res}, start_round=6)
    j = jr.judge(jr.resolve("7", tmp_path)[0], jr.load_results(run))
    assert j["baseline"] == "round6"


def test_mcnemar_from_models_on_saved_heads(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 576)).astype(np.float32)
    h1, h2 = Head(seed=1), Head(seed=2)
    y = h1.predict(X)                                   # model 1 is right on every crop
    np.savez(tmp_path / "coco.npz", emb=X, y=y, split=np.array(["test"] * 40), group=np.arange(40))
    h1.save(tmp_path / "m1.npz")
    h2.save(tmp_path / "m2.npz")
    m = jr.mcnemar_from_models(tmp_path / "coco.npz", tmp_path / "m1.npz", tmp_path / "m2.npz")
    assert m["gained"] == 0 and m["lost"] == int((h2.predict(X) != y).sum())
    pk = y == CLASSES.index("package")
    assert m["package"]["n"] == int(pk.sum())
    assert m["package"]["lost"] == int((h2.predict(X)[pk] != y[pk]).sum())


def test_compare_uses_difference_band_not_single_interval():
    # Each Wilson half-width ~5 points at n=300 near 0.75; a 6-point change is inside the
    # difference band (~7 points) and must not get an arrow.
    assert jr.compare(0.75, 0.81, 300).verdict == "same"
    assert jr.compare(0.75, 0.85, 300).verdict == "up"


def test_baseline_model_follows_the_comparison():
    rec = {"startedFrom": "/x/start.npz"}
    assert jr.baseline_model({"baseline": "round1"}, rec, Path("/r1.npz")) == Path("/r1.npz")
    assert jr.baseline_model({"baseline": "round6"}, rec, Path("/r1.npz")) == Path("/x/start.npz")


def test_cli_runs_end_to_end(tmp_path, capsys):
    _write_run(tmp_path, 4, {n: _results([131, 129, 143, 125], [134, 130, 141, 115], 4) for n in "AB"})
    out = tmp_path / "j.json"
    assert jr.main(["--live", str(tmp_path), "--no-color", "--json", str(out)]) == 0
    assert "Round 4 vs round1" in capsys.readouterr().out
    saved = json.loads(out.read_text())
    assert saved["round"] == 4 and set(saved["coco_per_class"]) == set(CLASSES)
