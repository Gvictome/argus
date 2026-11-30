#!/usr/bin/env python3
"""ARGUS node retention (A, B and C; run daily by ~/bin/argus-compact.sh via cron).

Deletes recorded footage so the SD card never fills. Updated 2026-11-14.

What it may delete, in this order:
  1. Age pass (always): cloud-queue items and event clips older than KEEP_DAYS,
     unlabelled snapshots/crops older than KEEP_DAYS.
  2. Pressure pass (only when disk >= START_PCT): oldest cloud-queue items and
     event clips first, then old unlabelled snapshots, until disk <= TARGET_PCT.
     Files younger than MIN_AGE_H are never touched (clips still being written).
     Snapshots younger than KEEP_DAYS are never touched (the labelling queue).

Never deletes:
  - data/training (the training store) or any database row
  - any snapshot/crop/clip referenced by a labelled or operator-labelled sample
  - any snapshot/crop of an event listed in ~/argus-fl/keep_ids.txt (training set)
  - any file whose mtime falls on 2026-11-09 (local time), or referenced by a 2026-11-09 sample
  - anything outside media/events, media/cloud_queue and data/snapshots

Usage: argus-retention.py [--dry-run]   (prints one summary line)
"""
import json, os, shutil, sys, time, syslog
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("ARGUS_ROOT") or (Path.home() / "argus"))
DATA = ROOT / "data"
SNAP = DATA / "snapshots"
SAMPLES = DATA / "training" / "samples.jsonl"
CLIPS = ROOT / "media" / "events"
QUEUE = ROOT / "media" / "cloud_queue"
TARGET_PCT, START_PCT = 40.0, 50.0
KEEP_DAYS = float(os.environ.get("ARGUS_KEEP_DAYS", 2))
MIN_AGE_H = 2.0
PROTECTED_DAY = "2026-11-09"
# Events used for federated training (2026-11-29): their frames and crops are
# kept until Gio says otherwise. One event id per line, written by fl_own.
KEEP_LIST = Path.home() / "argus-fl" / "keep_ids.txt"
DRY = "--dry-run" in sys.argv


def log(msg):
    print(msg)
    try:
        syslog.syslog(syslog.LOG_INFO, "argus-retention: " + msg)
    except Exception:
        pass


def used_pct():
    u = shutil.disk_usage("/")
    return 100.0 * u.used / u.total


def protected_names():
    keep = set()
    ids = set(KEEP_LIST.read_text().split()) if KEEP_LIST.exists() else set()
    if not SAMPLES.exists():
        return keep
    for line in SAMPLES.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        meta = r.get("meta") or {}
        day = datetime.fromtimestamp(r.get("t", 0)).strftime("%Y-%m-%d")
        if (r.get("y") is not None or r.get("label") or day == PROTECTED_DAY or meta.get("operator_label")
                or r.get("id") in ids):
            for k in ("snapshot", "crop", "clip"):
                if meta.get(k):
                    keep.add(os.path.basename(str(meta[k])))
    return keep


def size_of(p):
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def candidates(folder, keep, dirs):
    """(mtime, size, path, kind) for deletable entries in folder."""
    out = []
    if not folder.is_dir():
        return out
    for p in folder.iterdir():
        if p.name in keep or p.name == "cloud_config.json":
            continue
        if (dirs and not p.is_dir()) or (not dirs and not p.is_file()):
            continue
        mtime = p.stat().st_mtime
        if datetime.fromtimestamp(mtime).strftime("%Y-%m-%d") == PROTECTED_DAY:
            continue
        out.append((mtime, size_of(p), p, folder.name))
    return out


def remove(p):
    if DRY:
        return True
    try:
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        return True
    except OSError as e:
        log(f"could not delete {p}: {e}")
        return False


def main():
    start = used_pct()
    keep = protected_names()
    now = time.time()
    footage = candidates(QUEUE, keep, True) + candidates(CLIPS, keep, False)
    snaps = candidates(SNAP, keep, False)
    counts, gone = {}, set()
    freed = 0

    def drop(item):
        nonlocal freed
        _, size, p, kind = item
        if p in gone or not remove(p):
            return
        gone.add(p)
        freed += size
        counts[kind] = counts.get(kind, 0) + 1

    old = now - KEEP_DAYS * 86400
    for item in footage + snaps:
        if item[0] < old:
            drop(item)

    total = shutil.disk_usage("/").total

    def pct():
        return (start - 100.0 * freed / total) if DRY else used_pct()

    if pct() >= START_PCT:
        young = now - MIN_AGE_H * 3600
        ordered = sorted((i for i in footage if i[0] < young), key=lambda i: i[0])
        ordered += sorted((i for i in snaps if i[0] < old), key=lambda i: i[0])
        for item in ordered:
            if pct() <= TARGET_PCT:
                break
            drop(item)

    after = pct()
    what = ", ".join(f"{n} {k}" for k, n in counts.items()) or "nothing"
    log(f"{'DRY RUN would delete' if DRY else 'deleted'} {what} ({freed/1e6:.0f} MB); "
        f"disk {start:.1f}% -> {after:.1f}%; protected {len(keep)} labelled/11-09 files")
    if after > START_PCT:
        log(f"WARNING disk still {after:.1f}% after retention; check by hand")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
