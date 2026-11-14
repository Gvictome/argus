"""
Open-set familiar-vs-unfamiliar metrics on recorded footage.

Ground truth: there are no identity labels for the lab footage, so the
tracker's ids stand in for identities (pseudo-labels). Each track with
enough crops is split in time:

    |-- first 40% : enrollment --|-- 20% gap --|-- last 40% : query --|

For each of N random splits, half the eligible tracks are enrolled (from
their first 40%) and every eligible track is queried (with its last 40%).
An enrolled track should come back familiar *as itself*; a non-enrolled
track should come back unfamiliar.

Caveats, stated in the report:
  * same clip, same clothes, seconds apart: easier than a resident coming
    home on a different day in a different coat (optimistic);
  * a tracker id switch can make one person two "identities", which
    shows up as a false accept (pessimistic);
  * small n (tens of tracks), so splits are repeated and mean +- sd given.

Usage: python -m lab.identity_metrics [--video lab_data/media/vtest.avi]
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from lab import identity_pipeline as P
from src.identity.embedder import ColorHistogramEmbedder, build_embedder, l2_normalize

logger = logging.getLogger("argus.lab.metrics")

MIN_CROPS = 40
ENROLL_FRAC, QUERY_FRAC = 0.4, 0.4
N_SPLITS = 30
FAR_TARGETS = (0.01, 0.05, 0.10)
REPORT_MD = Path("docs/lab/identity_metrics.md")
ROC_PNG = Path("docs/lab/identity_roc.png")


@dataclass(frozen=True)
class TrackSplit:
    track_id: int
    enroll: np.ndarray   # (k, D)
    query: np.ndarray    # (D,) mean of query crops


def split_tracks(det: P.Detections, min_crops: int = MIN_CROPS) -> List[TrackSplit]:
    out = []
    for tid in det.track_ids(min_embedded=min_crops):
        rows = det.rows_of(tid)
        rows = rows[det.has_emb[rows]]
        rows = rows[np.argsort(det.frame[rows], kind="stable")]
        n = len(rows)
        e_end, q_start = int(n * ENROLL_FRAC), int(n * (1 - QUERY_FRAC))
        out.append(TrackSplit(tid, det.emb[rows[:e_end]],
                              l2_normalize(det.emb[rows[q_start:]].mean(axis=0))))
    return out


def _gallery_scores(enrolled: List[TrackSplit], q: np.ndarray) -> Dict[int, float]:
    # Same rule as src.identity.gallery: best cosine over a person's exemplars.
    return {t.track_id: float((t.enroll @ q).max()) for t in enrolled}


def one_split(tracks: List[TrackSplit], rng: np.random.Generator):
    idx = rng.permutation(len(tracks))
    enrolled = [tracks[i] for i in idx[: len(tracks) // 2]]
    enrolled_ids = {t.track_id for t in enrolled}
    pos, neg = [], []
    for t in tracks:
        scores = _gallery_scores(enrolled, t.query)
        best_id = max(scores, key=scores.get)
        if t.track_id in enrolled_ids:
            pos.append((scores[best_id], best_id == t.track_id))
        else:
            neg.append(scores[best_id])
    return pos, neg


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg), ties half -- Mann-Whitney form."""
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def threshold_at_far(neg: np.ndarray, far: float) -> float:
    return float(np.quantile(neg, 1 - far)) if len(neg) else 1.0


def dir_at(pos_scores: np.ndarray, pos_correct: np.ndarray, thr: float) -> float:
    """Detection-and-identification rate: accepted AND identified as self."""
    return float(((pos_scores >= thr) & pos_correct).mean())


def evaluate(det: P.Detections, n_splits: int = N_SPLITS, seed: int = 0,
             min_crops: int = MIN_CROPS) -> dict:
    tracks = split_tracks(det, min_crops)
    if len(tracks) < 4:
        raise ValueError(f"only {len(tracks)} tracks with >= {min_crops} crops; need 4+")
    rng = np.random.default_rng(seed)
    aucs, r1s, per_far = [], [], {f: [] for f in FAR_TARGETS}
    all_pos, all_neg = [], []
    for _ in range(n_splits):
        pos, neg = one_split(tracks, rng)
        ps = np.array([p[0] for p in pos])
        pc = np.array([p[1] for p in pos])
        ns = np.array(neg)
        aucs.append(auc(ps, ns))
        r1s.append(float(pc.mean()))
        for f in FAR_TARGETS:
            per_far[f].append(dir_at(ps, pc, threshold_at_far(ns, f)))
        all_pos.extend(ps.tolist())
        all_neg.extend(ns.tolist())
    pooled_neg = np.array(all_neg)
    return {
        "embedder": det.meta["embedder"], "n_tracks": len(tracks), "n_splits": n_splits,
        "auc_mean": round(float(np.mean(aucs)), 3), "auc_sd": round(float(np.std(aucs)), 3),
        "rank1_mean": round(float(np.mean(r1s)), 3), "rank1_sd": round(float(np.std(r1s)), 3),
        "dir_at_far": {str(f): round(float(np.mean(v)), 3) for f, v in per_far.items()},
        "threshold_at_far": {str(f): round(threshold_at_far(pooled_neg, f), 3)
                             for f in FAR_TARGETS},
        "pos_scores": all_pos, "neg_scores": all_neg,
        "embed_ms_per_crop": det.meta.get("embed_ms_per_crop"),
    }


def centered(det: P.Detections) -> P.Detections:
    """Subtract the clip-wide mean embedding (what the node's site mean does)."""
    mu = det.emb[det.has_emb].mean(axis=0)
    emb = np.where(det.has_emb[:, None], l2_normalize(det.emb - mu), 0.0).astype(np.float32)
    meta = {**det.meta, "embedder": det.meta["embedder"] + " +centred"}
    return P.Detections(det.frame, det.track, det.box, det.conf, emb, det.has_emb, meta)


def verification(det: P.Detections, min_crops: int = MIN_CROPS) -> dict:
    """Clean-ground-truth metric.

    positive pair: a track's own enrollment part vs its own query part
    negative pair: track A's enrollment vs track B's query, ONLY when A and
                   B are visible in the same frame -- then they are
                   certainly different people, whatever the tracker did.
    """
    tracks = {t.track_id: t for t in split_tracks(det, min_crops)}
    frames = {tid: set(det.frame[det.rows_of(tid)].tolist()) for tid in tracks}
    pos = np.array([float((t.enroll @ t.query).max()) for t in tracks.values()])
    neg = np.array([float((tracks[a].enroll @ tracks[b].query).max())
                    for a in tracks for b in tracks
                    if a != b and frames[a] & frames[b]])
    thr = {str(f): round(threshold_at_far(neg, f), 3) for f in FAR_TARGETS}
    return {
        "embedder": det.meta["embedder"], "n_pos": len(pos), "n_neg": len(neg),
        "auc": round(auc(pos, neg), 3),
        "tar_at_far": {k: round(float((pos >= v).mean()), 3) for k, v in thr.items()},
        "threshold_at_far": thr,
        "pos_scores": pos.tolist(), "neg_scores": neg.tolist(),
        "embed_ms_per_crop": det.meta.get("embed_ms_per_crop"),
    }


def roc_points(pos: List[float], neg: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    thr = np.unique(np.concatenate([pos, neg]))[::-1]
    p, n = np.asarray(pos), np.asarray(neg)
    tar = np.array([(p >= t).mean() for t in thr])
    far = np.array([(n >= t).mean() for t in thr])
    return np.concatenate([[0], far, [1]]), np.concatenate([[0], tar, [1]])


def plot_roc(results: List[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = [("#1f5fbf", "-"), ("#6fa0e8", "--"), ("#7a828c", "-"), ("#b4bac2", "--")]
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=130)
    for res, (col, ls) in zip(results, styles):
        far, tar = roc_points(res["pos_scores"], res["neg_scores"])
        ax.plot(far, tar, color=col, lw=2, ls=ls,
                label=f"{res['embedder']}  AUC {res['auc']:.2f}")
    ax.plot([0, 1], [0, 1], color="#d8dde3", lw=1, ls=":")
    ax.set_xlabel("False accept rate (different person accepted)")
    ax.set_ylabel("True accept rate (same person accepted)")
    ax.set_title("Same-vs-different person, vtest.avi (co-occurrence negatives)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _verif_rows(results: List[dict]) -> List[str]:
    rows = ["| Embedder | pos / neg pairs | AUC | TAR @ FAR 1% | TAR @ FAR 5% | TAR @ FAR 10% "
            "| threshold @ FAR 5% | ms / crop (desktop) |",
            "|---|---|---|---|---|---|---|---|"]
    for r in results:
        t, th = r["tar_at_far"], r["threshold_at_far"]
        rows.append(f"| {r['embedder']} | {r['n_pos']} / {r['n_neg']} | {r['auc']:.3f} "
                    f"| {t['0.01']:.2f} | {t['0.05']:.2f} | {t['0.1']:.2f} | {th['0.05']:.3f} "
                    f"| {r['embed_ms_per_crop']} |")
    return rows


def _openset_rows(results: List[dict]) -> List[str]:
    rows = ["| Embedder | tracks | AUC (mean +- sd) | rank-1 | DIR @ FAR 5% | DIR @ FAR 10% |",
            "|---|---|---|---|---|---|"]
    for r in results:
        d = r["dir_at_far"]
        rows.append(f"| {r['embedder']} | {r['n_tracks']} | {r['auc_mean']:.3f} +- "
                    f"{r['auc_sd']:.3f} | {r['rank1_mean']:.3f} | {d['0.05']:.3f} "
                    f"| {d['0.1']:.3f} |")
    return rows


def write_report(verif: List[dict], openset: List[dict], video: Path) -> None:
    lines = [
        "# Identity prototype: metrics", "",
        f"Footage: `{video.name}`, the OpenCV sample pedestrian clip (768x576, 10 fps, 79 s, "
        "a few dozen walkers). YOLOv8n + ByteTrack give the person tracks; each track is split "
        "in time into an enrollment part (first 40%), a gap (20%) and a query part (last 40%). "
        "Generated by `python -m lab.identity_metrics`.", "",
        "## 1. Same person vs different person (headline)", "",
        "Positive pair = a track's enrollment part vs its own query part. Negative pair = two "
        "tracks **visible in the same frame**, so certainly different people. This ground truth "
        "does not depend on the tracker being right.", "",
        *_verif_rows(verif), "",
        "![ROC](identity_roc.png)", "",
        "## 2. Open-set familiar / unfamiliar with pseudo-identities (secondary)", "",
        f"Half the tracks enrolled, all queried, {N_SPLITS} random splits. Here every "
        "non-enrolled track counts as a stranger, but ByteTrack fragments walkers into several "
        "ids (about 30 plausible fragment links among 38 ids on this clip). A fragment of an "
        "enrolled person correctly matching that person is scored as a false accept, so these "
        "numbers are a **pessimistic lower bound** and are shown only for completeness.", "",
        *_openset_rows(openset), "",
        "DIR = detection-and-identification rate (accepted and matched to the right name).", "",
        "## Read this before quoting the numbers", "",
        "* Same clip, same clothes, seconds apart. A resident on another day in other clothes "
        "is much harder; expect lower numbers until tested on multi-day footage.",
        "* 26-27 tracks, a few hundred negative pairs: indicative, not a benchmark.",
        "* Centring subtracts the mean embedding of everyone the camera saw; on a node that "
        "mean is accumulated locally and never leaves.",
        "* Footage needed for a real number: multi-day clips of the same enrolled people at one "
        "camera (MEVA's recurring actors across days, or 2-3 days of node recordings with "
        "consenting volunteers), or a labelled re-ID set such as Market-1501 for the model "
        "alone.",
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Open-set identity metrics on recorded footage")
    ap.add_argument("--video", type=Path, default=Path("lab_data/media/vtest.avi"))
    ap.add_argument("--refresh", action="store_true", help="redo detection, ignore cache")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    osnet = build_embedder("osnet")
    det = P.get_detections(args.video, osnet, refresh=args.refresh)
    det_h = P.get_detections(args.video, ColorHistogramEmbedder(), refresh=args.refresh,
                             reuse_boxes_from=det)
    variants = [centered(det), det, centered(det_h), det_h]
    verif = [verification(v) for v in variants]
    openset = [evaluate(v) for v in variants]
    plot_roc(verif, ROC_PNG)
    write_report(verif, openset, args.video)

    def slim(rows: List[dict]) -> List[dict]:
        return [{k: v for k, v in r.items() if not k.endswith("_scores")} for r in rows]

    out = P.DATA_DIR / "metrics.json"
    out.write_text(json.dumps({"verification": slim(verif), "openset": slim(openset)},
                              indent=2))
    for r in slim(verif):
        logger.info(json.dumps(r))
    logger.info("wrote %s, %s, %s", REPORT_MD, ROC_PNG, out)


if __name__ == "__main__":
    main()
