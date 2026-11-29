"""
Streaming on/off switch for the node.

"Off" means the camera device is released and the capture/detect threads are
stopped, so a node can be parked (privacy, bandwidth, a shared camera) while
the API, labelling and federated routes keep serving. The flag survives a
restart through DATA_DIR/streaming_state.json; a missing file means on.

Reuses the existing shutdown path (DetectionWorker.stop, EventRecorder.close,
CameraService.shutdown, registry shutdown_all) rather than adding new ones.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

STATE_FILENAME = "streaming_state.json"
STOP_JOIN_TIMEOUT_S = 5.0


class StreamingController:
    """Owns the streaming flag and the stop/start sequence. Thread-safe."""

    def __init__(self, app: Any, state_path: Path):
        self._app = app
        self._path = Path(state_path)
        self._lock = threading.RLock()
        self._enabled, self._since = self._load()

    # -- persistence ----------------------------------------------------
    def _load(self) -> tuple:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return bool(data["enabled"]), float(data.get("since", time.time()))
        except FileNotFoundError:
            return True, time.time()
        except (ValueError, KeyError, TypeError, OSError) as exc:
            logger.warning("Ignoring unreadable %s: %s", self._path.name, exc)
            return True, time.time()

    def _save(self) -> None:
        tmp = self._path.with_suffix(".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(
                json.dumps({"enabled": self._enabled, "since": self._since}),
                encoding="utf-8",
            )
            os.replace(tmp, self._path)
        except OSError as exc:
            logger.warning("Could not persist streaming state: %s", exc)

    # -- state ----------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    def camera_name(self) -> Optional[str]:
        import src.camera as camera_module
        backend = getattr(camera_module.camera_service, "backend", None)
        return getattr(backend, "name", None) if backend is not None else None

    def status(self) -> dict:
        with self._lock:
            return {
                "enabled": self._enabled,
                "since": self._since,
                "camera": self.camera_name() if self._enabled else None,
            }

    # -- transitions ----------------------------------------------------
    def set_enabled(self, enabled: bool) -> dict:
        """Idempotent: setting the current state again changes nothing."""
        with self._lock:
            if enabled != self._enabled:
                if enabled:
                    self._start_pipeline()
                else:
                    self._stop_pipeline()
                self._enabled = enabled
                self._since = time.time()
                self._save()
            return self.status()

    def apply_at_startup(self) -> None:
        """Start the pipeline unless the persisted state is off."""
        with self._lock:
            if self._enabled:
                self._start_pipeline()
            else:
                logger.info("Streaming is off (persisted); camera left closed")

    def _start_pipeline(self) -> None:
        from src.config import settings
        app_state = self._app.state
        worker = getattr(app_state, "detection_worker", None)
        if worker is None and settings.DETECTION_AUTOSTART:
            import src.camera as camera_module
            from src.detection import detection_service
            from src.detection.worker import DetectionWorker
            worker = DetectionWorker(
                camera=camera_module.camera_service,
                detector=detection_service,
                recorder=getattr(app_state, "event_recorder", None),
            )
            app_state.detection_worker = worker
        if worker is not None:
            worker.start()
        logger.info("Streaming on: capture and detection started")

    def _stop_pipeline(self) -> None:
        app_state = self._app.state
        worker = getattr(app_state, "detection_worker", None)
        if worker is not None:
            worker.stop(timeout=STOP_JOIN_TIMEOUT_S)
        # Finalize any clip in progress, or it is left truncated.
        recorder = getattr(app_state, "event_recorder", None)
        if recorder is not None:
            recorder.close()
        import src.camera as camera_module
        camera_module.camera_service.shutdown()
        registry = getattr(app_state, "camera_registry", None)
        if registry is not None:
            registry.shutdown_all()
        logger.info("Streaming off: camera released, pipeline stopped")
