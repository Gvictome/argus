"""
Identity prototype demo on recorded footage (desktop only).

    1. one detection pass (cached) -> person tracks + OSNet embeddings
    2. enroll the 4 longest-visible people as "Resident A-D" from the
       first 40% of their own track (stand-in for an enrollment session)
    3. replay the clip as if live: every other track is matched open-set
       against that gallery; the existing behaviour head scores each
       track at a simulated time of day; the two are fused into a threat
    4. write annotated video, screenshots, events.jsonl, roster.json

Run twice to show the fusion: --clock 14:00 (daytime, strangers are
medium at most) and --clock 02:30 (night, strangers go high).

Usage: python -m lab.identity_demo --clock 02:30
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from lab import identity_pipeline as P
from lab.behaviour import behaviour_head, behaviour_score
from src.federated.features import Track
from src.identity.embedder import build_embedder
from src.identity.gallery import Gallery, MatchResult
from src.identity.privacy import assert_weights_only, sanitize_console_event
from src.identity.threat_fusion import ThreatScore, fuse
from src.identity.tracks import TrackEmbeddings

logger = logging.getLogger("argus.lab.demo")

N_RESIDENTS = 4
ENROLL_FRAC = 0.4
THRESHOLD = 0.475       # FAR 5% on the lab clip, centred OSNet (docs/lab/identity_metrics.md)
CLOSE_AFTER_FRAMES = 15
CAMERA = "lab-cam-vtest"
COLORS = {"familiar": (255, 160, 60), "enrolling": (255, 120, 200), "pending": (160, 160, 160),
          "low": (90, 200, 90), "medium": (0, 176, 255), "high": (60, 60, 255)}


@dataclass
class LiveTrack:
    tid: int
    feat: Track
    first_frame: int
    last_frame: int
    match: Optional[MatchResult] = None
    threat: Optional[ThreatScore] = None
    peak_behaviour: float = 0.0


def pick_residents(det: P.Detections) -> List[int]:
    ranked = sorted(det.track_ids(min_embedded=40),
                    key=lambda t: -int(det.has_emb[det.rows_of(t)].sum()))
    return ranked[:N_RESIDENTS]


def enroll_residents(det: P.Detections, gallery: Gallery) -> Dict[int, int]:
    """Returns {track_id: last_enrollment_frame} for the residents."""
    cutoffs = {}
    for i, tid in enumerate(pick_residents(det)):
        rows = det.rows_of(tid)
        rows = rows[det.has_emb[rows]]
        rows = rows[np.argsort(det.frame[rows], kind="stable")]
        n_enroll = max(3, int(len(rows) * ENROLL_FRAC))
        gallery.enroll(f"Resident {chr(65 + i)}", det.emb[rows[:n_enroll]],
                       person_id=f"res-{chr(97 + i)}")
        cutoffs[tid] = int(det.frame[rows[n_enroll - 1]])
    return cutoffs


def _norm_box(box, size) -> tuple:
    w, h = size
    return (box[0] / w, box[1] / h, box[2] / w, box[3] / h)


class Replay:
    def __init__(self, det: P.Detections, gallery: Gallery, cutoffs: Dict[int, int],
                 clock: datetime):
        self.det, self.gallery, self.cutoffs, self.clock = det, gallery, cutoffs, clock
        self.fps = float(det.meta["fps"])
        self.size = tuple(det.meta["size"])
        self.head = behaviour_head()
        self.embs = TrackEmbeddings()
        self.live: Dict[int, LiveTrack] = {}
        self.events: List[dict] = []

    def state_of(self, lt: LiveTrack, frame: int) -> str:
        if lt.tid in self.cutoffs and frame <= self.cutoffs[lt.tid]:
            return "enrolling"
        if lt.match is None:
            return "pending"
        return "familiar" if lt.match.familiar else lt.threat.level

    def step(self, frame: int) -> List[tuple]:
        """Process one frame; returns [(box, state, label)] to draw."""
        rows = np.flatnonzero(self.det.frame == frame)
        now = frame / self.fps
        drawn = []
        for r in rows:
            tid = int(self.det.track[r])
            if tid < 0:
                continue
            lt = self.live.get(tid) or LiveTrack(tid, Track(tid, 0, now, now), frame, frame)
            self.live[tid] = lt
            lt.last_frame = frame
            lt.feat.update(_norm_box(self.det.box[r], self.size), float(self.det.conf[r]), now)
            enrolling = tid in self.cutoffs and frame <= self.cutoffs[tid]
            if self.det.has_emb[r] and not enrolling:
                self.embs.add(tid, self.det.emb[r])
            if self.embs.ready(tid):
                self._decide(lt)
            state = self.state_of(lt, frame)
            drawn.append((self.det.box[r], state, self._label(lt, state)))
        self._close_stale(frame)
        return drawn

    def _decide(self, lt: LiveTrack) -> None:
        lt.match = self.gallery.match(self.embs.mean(lt.tid))
        b = behaviour_score(self.head, lt.feat, self.clock)
        lt.peak_behaviour = max(lt.peak_behaviour, b)
        lt.threat = fuse(b, lt.match, self.gallery.threshold)

    @staticmethod
    def _label(lt: LiveTrack, state: str) -> str:
        if state == "enrolling":
            return f"#{lt.tid} enrolling"
        if state == "pending":
            return f"#{lt.tid} ..."
        if state == "familiar":
            return f"{lt.match.display_name} {lt.match.similarity:.2f}"
        return f"UNFAMILIAR {lt.threat.level.upper()} {lt.threat.score:.2f}"

    def _close_stale(self, frame: int, force: bool = False) -> None:
        for tid in [t for t, lt in self.live.items()
                    if force or frame - lt.last_frame > CLOSE_AFTER_FRAMES]:
            lt = self.live.pop(tid)
            if lt.match is not None:
                self.events.append(self._event(lt))
            self.embs.drop(tid)  # embeddings do not outlive the track

    def finish(self, frame: int) -> None:
        self._close_stale(frame, force=True)

    def _event(self, lt: LiveTrack) -> dict:
        # Final identity decision (most samples) with the worst behaviour
        # seen on the track, so the two halves of the event agree.
        t = fuse(lt.peak_behaviour, lt.match, self.gallery.threshold)
        ts = self.clock + timedelta(seconds=lt.first_frame / self.fps)
        return sanitize_console_event({
            "event_id": f"{CAMERA}-{self.clock:%H%M}-{lt.tid}", "camera": CAMERA,
            "ts": ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "track_id": lt.tid, "identity": lt.match.label,
            "display_name": lt.match.display_name, "person_id": lt.match.person_id,
            "similarity": round(lt.match.similarity, 3), "behaviour": t.behaviour,
            "unfamiliarity": t.unfamiliarity, "threat": t.score, "level": t.level,
            "reason": t.reason,
            "duration_s": round((lt.last_frame - lt.first_frame) / self.fps, 1),
        })


def draw(frame, drawn: List[tuple], clock: datetime, video_s: float, n_enrolled: int):
    import cv2

    for box, state, label in drawn:
        x1, y1, x2, y2 = (int(v) for v in box)
        col = COLORS[state]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)
    when = (clock + timedelta(seconds=video_s)).strftime("%H:%M:%S")
    banner = (f"ARGUS LAB  identity prototype  |  sim clock {when}  |  {n_enrolled} enrolled"
              f"  |  embeddings stay on node")
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 24), (20, 20, 20), -1)
    cv2.putText(frame, banner, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1,
                cv2.LINE_AA)
    return frame


def _interest(drawn: List[tuple]) -> float:
    states = [s for _, s, _ in drawn]
    return (2 * min(states.count("familiar"), 2)
            + 3 * min(states.count("medium") + states.count("high"), 2) + 0.01 * len(drawn))


def run(video: Path, clock_hhmm: str, out_root: Path, shots: int = 3) -> dict:
    import cv2

    det = P.get_detections(video, build_embedder("osnet"))
    run_dir = out_root / f"run_{clock_hhmm.replace(':', '')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    gallery_path = run_dir / "gallery.db"
    gallery_path.unlink(missing_ok=True)
    gallery = Gallery(gallery_path, dim=det.emb.shape[1], threshold=THRESHOLD)
    gallery.set_center(det.emb[det.has_emb].mean(axis=0))
    cutoffs = enroll_residents(det, gallery)

    hh, mm = (int(x) for x in clock_hhmm.split(":"))
    clock = datetime.now().astimezone().replace(hour=hh, minute=mm, second=0, microsecond=0)
    replay = Replay(det, gallery, cutoffs, clock)

    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(run_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             replay.fps, replay.size)
    scores: List[tuple] = []
    fi = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            drawn = replay.step(fi)
            writer.write(draw(frame, drawn, clock, fi / replay.fps, len(gallery)))
            scores.append((_interest(drawn), fi))
            fi += 1
    finally:
        cap.release()
        writer.release()
    replay.finish(fi)

    shot_paths = _save_shots(scores, run_dir, shots)
    summary = _summarise(replay, gallery, det, clock_hhmm, run_dir, shot_paths)
    gallery.close()
    return summary


def _save_shots(scores: List[tuple], run_dir: Path, shots: int) -> List[str]:
    """Pick the most informative frames, spread >= 6 s apart, and pull them
    back out of the annotated video (so nothing big is held in memory)."""
    import cv2

    chosen: List[int] = []
    for _, fi in sorted(scores, key=lambda s: -s[0]):
        if all(abs(fi - c) > 60 for c in chosen):
            chosen.append(fi)
        if len(chosen) >= shots:
            break
    for old in run_dir.glob("shot_*.jpg"):
        old.unlink()
    paths = []
    cap = cv2.VideoCapture(str(run_dir / "annotated.mp4"))
    try:
        for i, fi in enumerate(sorted(chosen), start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if ok:
                p = run_dir / f"shot_{i}_f{fi}.jpg"
                cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                paths.append(str(p))
    finally:
        cap.release()
    return paths


def _summarise(replay: Replay, gallery: Gallery, det: P.Detections, clock: str,
               run_dir: Path, shots: List[str]) -> dict:
    weights = replay.head.get_weights()
    assert_weights_only(weights, [w.shape for w in weights])
    ev = replay.events
    with open(run_dir / "events.jsonl", "w", encoding="utf-8") as f:
        for e in ev:
            f.write(json.dumps(e) + "\n")
    roster = gallery.roster()
    (run_dir / "roster.json").write_text(json.dumps(roster, indent=2))
    summary = {
        "clock": clock, "camera": CAMERA, "embedder": det.meta["embedder"],
        "threshold": gallery.threshold, "enrolled": [p["display_name"] for p in roster],
        "events": len(ev), "familiar": sum(e["identity"].startswith("familiar") for e in ev),
        "unfamiliar": sum(e["identity"] == "unfamiliar" for e in ev),
        "levels": {lvl: sum(e["level"] == lvl for e in ev) for lvl in ("low", "medium", "high")},
        "embed_ms_per_crop": det.meta.get("embed_ms_per_crop"),
        "fl_payload": {"arrays": len(weights), "params": int(sum(w.size for w in weights)),
                       "contains_embeddings_or_images": False},
        "outputs": {"video": str(run_dir / "annotated.mp4"), "shots": shots,
                    "events": str(run_dir / "events.jsonl"),
                    "roster": str(run_dir / "roster.json")},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="ARGUS identity prototype demo (desktop)")
    ap.add_argument("--video", type=Path, default=Path("lab_data/media/vtest.avi"))
    ap.add_argument("--clock", default="02:30", help="simulated wall-clock HH:MM")
    ap.add_argument("--out", type=Path, default=P.DATA_DIR)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary = run(args.video, args.clock, args.out)
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
