"""
Event-triggered recording.

Cameras run 24/7, disk does not. These lock in that footage is kept only
around real detections, and that the clip contains the part worth seeing.
"""

import numpy as np
import pytest

from src.detection import Detection, DetectionType
from src.detection.event_recorder import EventRecorder, RecorderConfig


def _frame(v=0):
    return np.full((48, 64, 3), v, dtype=np.uint8)


def _det(t=DetectionType.HUMAN, conf=0.9):
    return Detection(type=t, confidence=conf, bbox=(1, 1, 10, 10))


@pytest.fixture
def recorder(tmp_path):
    return EventRecorder(
        RecorderConfig(
            pre_roll_s=1.0, post_roll_s=2.0, fps=10,
            output_dir=tmp_path, min_confidence=0.5,
        ),
        camera_name="front",
    )


class TestTriggering:
    def test_idle_frames_are_not_recorded(self, recorder, tmp_path):
        """The whole point: 24/7 cameras must not mean 24/7 disk."""
        for i in range(50):
            recorder.process(_frame(i), [], now=i * 0.1)

        assert not recorder.is_recording
        assert list(tmp_path.glob("*.mp4")) == []

    def test_a_person_starts_a_clip(self, recorder):
        recorder.process(_frame(), [], now=0.0)
        recorder.process(_frame(), [_det()], now=0.1)

        assert recorder.is_recording

    def test_motion_alone_does_not_record(self, recorder):
        """
        Motion fires on a cloud or a branch. Recording on it is 24/7
        recording with extra steps.
        """
        for i in range(20):
            recorder.process(_frame(i), [_det(DetectionType.MOTION, 0.99)], now=i * 0.1)

        assert not recorder.is_recording

    def test_low_confidence_does_not_record(self, recorder):
        recorder.process(_frame(), [_det(conf=0.2)], now=0.1)

        assert not recorder.is_recording

    def test_a_threat_starts_a_clip(self, recorder):
        recorder.process(_frame(), [_det(DetectionType.DANGEROUS_PERSON, 0.8)], now=0.1)

        assert recorder.is_recording

    def test_clip_is_labelled_by_the_most_confident_trigger(self, recorder, tmp_path):
        recorder.process(_frame(), [
            _det(DetectionType.VEHICLE, 0.6),
            _det(DetectionType.DANGEROUS_PERSON, 0.95),
        ], now=0.1)
        recorder.close()

        assert any("dangerous_person" in p.name for p in tmp_path.glob("*.mp4"))


class TestPreRoll:
    def test_clip_includes_frames_from_before_the_trigger(self, recorder):
        """
        A clip starting at the trigger has already missed the approach --
        usually the most useful part of the footage.
        """
        for i in range(10):
            recorder.process(_frame(i), [], now=i * 0.1)
        recorder.process(_frame(99), [_det()], now=1.0)
        recorder.close()

        clip = recorder.recent_clips()[0]
        assert clip["frames"] > 1, "clip began at the trigger; pre-roll was lost"

    def test_pre_roll_is_bounded(self, recorder):
        """The buffer must not grow without limit while idle."""
        for i in range(500):
            recorder.process(_frame(i % 255), [], now=i * 0.1)

        assert len(recorder._pre_roll) <= recorder._pre_roll.maxlen


class TestPostRollAndCooldown:
    def test_recording_continues_briefly_after_the_last_detection(self, recorder):
        recorder.process(_frame(), [_det()], now=0.0)
        recorder.process(_frame(), [], now=1.0)          # inside post-roll

        assert recorder.is_recording

    def test_recording_stops_after_post_roll(self, recorder):
        recorder.process(_frame(), [_det()], now=0.0)
        recorder.process(_frame(), [], now=3.0)          # past 2s post-roll

        assert not recorder.is_recording

    def test_continued_presence_extends_one_clip(self, recorder):
        """
        Someone loitering must not produce hundreds of near-identical
        clips.
        """
        for i in range(30):
            recorder.process(_frame(i), [_det()], now=i * 0.5)
        recorder.close()

        assert len(recorder.recent_clips()) == 1

    def test_separate_events_make_separate_clips(self, recorder):
        recorder.process(_frame(), [_det()], now=0.0)
        recorder.process(_frame(), [], now=5.0)      # clip 1 closes
        recorder.process(_frame(), [_det()], now=6.0)
        recorder.close()

        assert len(recorder.recent_clips()) == 2

    def test_max_clip_length_is_enforced(self, tmp_path):
        """A stuck trigger must not record until the disk fills."""
        rec = EventRecorder(
            RecorderConfig(pre_roll_s=0.1, post_roll_s=10, max_clip_s=2.0,
                           fps=10, output_dir=tmp_path),
            camera_name="front",
        )
        for i in range(40):
            rec.process(_frame(i), [_det()], now=i * 0.2)

        assert len(rec.recent_clips()) >= 1, "max_clip_s never closed the clip"


class TestOutput:
    def test_clip_is_written_to_disk(self, recorder, tmp_path):
        for i in range(5):
            recorder.process(_frame(i), [_det()], now=i * 0.1)
        recorder.close()

        clips = list(tmp_path.glob("*.mp4"))
        assert len(clips) == 1
        assert clips[0].stat().st_size > 0

    def test_clip_metadata_is_recorded(self, recorder):
        recorder.process(_frame(), [_det(conf=0.87)], now=0.0)
        recorder.process(_frame(), [], now=5.0)

        clip = recorder.recent_clips()[0]
        assert clip["trigger"] == "human"
        assert clip["peak_confidence"] == pytest.approx(0.87)
        assert clip["duration_s"] > 0

    def test_close_finalizes_an_open_clip(self, recorder, tmp_path):
        """Shutdown mid-event must not leave a truncated file."""
        recorder.process(_frame(), [_det()], now=0.0)
        assert recorder.is_recording

        recorder.close()

        assert not recorder.is_recording
        assert len(list(tmp_path.glob("*.mp4"))) == 1

    def test_status_is_serializable(self, recorder):
        import json
        json.loads(json.dumps(recorder.status()))

    def test_unwritable_output_dir_does_not_raise(self, tmp_path):
        """A full or read-only disk must not take down the detection loop."""
        blocker = tmp_path / "events"
        blocker.write_text("not a directory")
        rec = EventRecorder(RecorderConfig(output_dir=blocker), camera_name="front")

        rec.process(_frame(), [_det()], now=0.0)   # must not raise

        assert not rec.is_recording


class TestCameraStall:
    """
    Node B, 2026-12-01: primary_human_20261201_235255.mp4 reported
    duration_s 3708 with 77 frames. The camera stopped delivering frames
    mid-clip; every stop check ran inside process(), which only runs on a
    frame, so the clip stayed open for the whole stall and was closed by
    max_clip_s when frames came back an hour later.
    """

    @pytest.fixture
    def rec(self, tmp_path):
        return EventRecorder(
            RecorderConfig(pre_roll_s=1.0, post_roll_s=2.0, max_clip_s=120.0,
                           max_gap_s=3.0, fps=10, output_dir=tmp_path),
            camera_name="front",
        )

    def _record_one_second(self, rec):
        for i in range(11):                      # t = 0.0 .. 1.0, triggering
            rec.process(_frame(i), [_det()], now=i * 0.1)

    def test_frames_resuming_after_a_stall_close_the_clip_at_the_last_frame(self, rec):
        self._record_one_second(rec)

        rec.process(_frame(), [], now=3708.0)    # camera comes back an hour later

        assert not rec.is_recording
        clip = rec.recent_clips()[0]
        assert clip["duration_s"] == pytest.approx(1.0)
        assert clip["frames"] == 11

    def test_a_trigger_after_a_stall_starts_a_new_clip(self, rec):
        self._record_one_second(rec)

        rec.process(_frame(), [_det()], now=3708.0)

        assert rec.is_recording                  # the new event is recorded
        assert len(rec.recent_clips()) == 1      # the stalled clip was closed
        assert rec.recent_clips()[0]["duration_s"] == pytest.approx(1.0)

    def test_tick_closes_a_clip_when_no_frames_arrive_at_all(self, rec):
        """A camera that never comes back must not hold the clip open."""
        self._record_one_second(rec)

        rec.tick(now=5.0)                        # 4 s since the last frame

        assert not rec.is_recording
        assert rec.recent_clips()[0]["duration_s"] == pytest.approx(1.0)

    def test_tick_leaves_a_live_clip_alone(self, rec):
        self._record_one_second(rec)

        rec.tick(now=2.5)                        # 1.5 s gap, under max_gap_s

        assert rec.is_recording

    def test_tick_closes_a_clip_past_post_roll(self, rec):
        """Detections stop while frames also stop: post-roll still applies."""
        self._record_one_second(rec)
        rec.process(_frame(), [], now=1.5)

        rec.tick(now=3.2)                        # 2.2 s after last trigger

        assert not rec.is_recording

    def test_tick_when_idle_is_a_no_op(self, rec):
        rec.tick(now=100.0)

        assert not rec.is_recording
        assert rec.recent_clips() == []

    def test_max_clip_length_still_splits_a_long_event(self, rec):
        for i in range(1250):                    # 125 s at 10 fps, always triggering
            rec.process(_frame(), [_det()], now=i * 0.1)

        first = rec.recent_clips()[-1]
        assert first["duration_s"] == pytest.approx(120.0, abs=0.2)


class TestWorkerClosesStalledClips:
    """End to end through the real capture loop with a camera that stalls."""

    def test_clip_closes_while_the_camera_is_still_stalled(self, tmp_path):
        import time as _time

        from src.detection.worker import DetectionWorker

        class _StallingCamera:
            """Delivers frames for 0.3 s, then returns None forever."""
            is_initialized = False

            def initialize(self):
                self.is_initialized = True
                self.t0 = _time.time()
                return True

            def get_frame_array(self):
                _time.sleep(0.01)
                return _frame() if _time.time() - self.t0 < 0.3 else None

        class _AlwaysHuman:
            def process_frame(self, frame):
                return [_det()]

        rec = EventRecorder(
            RecorderConfig(pre_roll_s=0.1, post_roll_s=5.0, max_gap_s=0.5,
                           fps=10, output_dir=tmp_path),
            camera_name="front",
        )
        worker = DetectionWorker(_StallingCamera(), _AlwaysHuman(), recorder=rec)
        worker.start()
        try:
            deadline = _time.time() + 3.0
            while _time.time() < deadline and not rec.recent_clips():
                _time.sleep(0.05)
        finally:
            worker.stop()

        clips = rec.recent_clips()
        assert clips, "stalled clip was never closed"
        assert clips[0]["duration_s"] < 0.5      # ends at the last real frame
