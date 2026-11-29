"""
FastAPI application factory
"""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.config import settings, BASE_DIR
from src.api.routes import router as api_router
from src.api.trial_routes import router as trial_router
from src.api.dashboard_routes import router as dashboard_router
from src.api.node_routes import router as node_router
from src.detection.models import ModelManager
from src.training import LocalTrainer
from src.federated.client import ArgusFlowerClient
from src.federated.scheduler import FLScheduler

logger = logging.getLogger(__name__)

# Module-level reference for route access
_face_recognizer = None


def get_face_recognizer():
    """Get the initialized FaceRecognitionService (or None)."""
    return _face_recognizer


def create_app() -> FastAPI:
    """Create and configure the FastAPI application"""
    global _face_recognizer

    app = FastAPI(
        title="THE EYE",
        description="Offline-First Smart Home Security & Automation System",
        version="0.1.0",
        docs_url="/docs" if settings.DEBUG else None,
        redoc_url="/redoc" if settings.DEBUG else None,
    )

    # CORS middleware for local network access
    # allow_origins=["*"] with allow_credentials=True is rejected by every
    # browser, and would be unsafe if it were not. The dashboard is served
    # from this same origin, so it needs no CORS grant at all; CORS_ORIGINS
    # exists for a separately-hosted frontend (the Next.js dashboard).
    origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    # Static files
    static_dir = BASE_DIR / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Include API routes
    app.include_router(api_router)
    # Federated-trial endpoints and the dashboard compatibility aliases.
    app.include_router(trial_router)
    # adam9798/argus-dashboard backend contract.
    app.include_router(dashboard_router)
    # Node controls: streaming on/off and the Wi-Fi switch.
    app.include_router(node_router)

    @app.on_event("startup")
    async def startup_event():
        """Initialize services on startup"""
        global _face_recognizer

        # Initialize database
        from src.database import Database
        db = Database(settings.DB_PATH)
        db.initialize()
        app.state.db = db

        # Authentication. Must come before anything serves a route, and
        # it bootstraps the admin account on a fresh install.
        from src.api.auth import initialize_auth
        initialize_auth(db)

        # Cameras. The registry holds every configured sensor; on the
        # Orin that is both CSI connectors. Devices are not opened here --
        # startup must not block on hardware, and a camera that is absent
        # should not stop the API from serving.
        import src.camera as camera_module
        from src.camera import build_registry_from_settings
        camera_module.camera_registry = build_registry_from_settings(settings)
        app.state.camera_registry = camera_module.camera_registry
        logger.info(
            "Camera registry: %s on %s",
            camera_module.camera_registry.names() or "none configured",
            camera_module.BOARD.value,
        )

        # camera_service backs the single-camera endpoints and the detection
        # worker. Give it the configured source, not dataclass defaults, so
        # CAMERA_SOURCE and CAMERA_FPS actually reach the camera.
        from src.camera import CameraConfig
        camera_module.camera_service.config = CameraConfig(
            resolution=settings.CAMERA_RESOLUTION,
            framerate=settings.CAMERA_FPS,
            rotation=settings.CAMERA_ROTATION,
            sensor_id=settings.CAMERA_INDEX,
            name="primary",
            swap_rb=settings.CAMERA_SWAP_RB,
            source=settings.CAMERA_SOURCE,
            realtime=settings.CAMERA_SOURCE_REALTIME,
        )

        # Initialize detection service (motion -> YOLO -> threat)
        from src.detection import detection_service, DetectionConfig
        # Without this the env vars in Settings never reach the pipeline:
        # DetectionConfig's dataclass defaults silently won every time.
        detection_service.config = DetectionConfig(
            motion_threshold=settings.MOTION_SENSITIVITY,
            detection_threshold=settings.DETECTION_THRESHOLD,
            face_recognition_threshold=settings.FACE_RECOGNITION_THRESHOLD,
            faces_enabled=settings.FACE_RECOGNITION_ENABLED,
            object_imgsz=settings.OBJECT_IMGSZ,
            motion_width=settings.MOTION_WIDTH,
            motion_gate=settings.MOTION_GATE,
            cpu_export=settings.OBJECT_BACKEND,
            model_name=settings.OBJECT_MODEL,
            hailo=settings.HAILO_ENABLED,
        )
        detection_service.initialize()
        app.state.detection_service = detection_service

        # Face recognition: DEPRECATED 2026-09-14, off unless explicitly
        # enabled. It cost more per frame than YOLO on CPU, and importing
        # insightface alone added seconds and hundreds of MB to startup.
        _face_recognizer = None
        app.state.face_recognizer = None
        if settings.FACE_RECOGNITION_ENABLED:
            try:
                from src.detection.face_recognition import FaceRecognitionService
                _face_recognizer = FaceRecognitionService(
                    db=db,
                    similarity_threshold=settings.FACE_SIMILARITY_THRESHOLD,
                )
                app.state.face_recognizer = _face_recognizer
                detection_service.attach_face_recognizer(_face_recognizer)
            except Exception as exc:
                _face_recognizer = None
                app.state.face_recognizer = None
                logger.warning("Face recognition unavailable: %s", exc)
        else:
            logger.info("Face recognition disabled (deprecated)")

        # Initialize threat classification (dangerous-person stage)
        app.state.threat_classifier = None
        if settings.THREAT_ENABLED:
            try:
                from src.detection.threat import ThreatClassifier
                _threat = ThreatClassifier(
                    model_path=settings.THREAT_MODEL_PATH,
                    confidence=settings.THREAT_CONFIDENCE,
                    imgsz=settings.THREAT_IMGSZ,
                )
                app.state.threat_classifier = _threat
                detection_service.attach_threat_classifier(_threat)
            except Exception as exc:
                # Weights not fetched, or ultralytics missing. Object
                # detection and face recognition carry the demo unchanged.
                logger.warning("Threat detection unavailable: %s", exc)
        else:
            logger.info("Threat detection disabled via THREAT_ENABLED")

        # Event-triggered recording. Cameras run 24/7; footage is kept
        # only around detections.
        app.state.event_recorder = None
        if settings.RECORD_EVENTS:
            try:
                from src.detection.event_recorder import EventRecorder, RecorderConfig
                from src.detection import DetectionType
                def _log_clip(record, _db=db):
                    """Put every finished clip in the events table."""
                    import json as _json
                    import uuid as _uuid

                    try:
                        _db.log_event(
                            event_id=str(_uuid.uuid4()),
                            event_type="clip",
                            source="primary",
                            data=_json.dumps(record.as_dict()),
                            media_path=record.path,
                        )
                    except Exception as exc:
                        logger.warning("Could not log clip: %s", exc)
                    # Cloud Connect links the clip into its queue before
                    # the keeper can delete it.
                    uploader = getattr(app.state, "cloud_uploader", None)
                    if uploader is not None:
                        try:
                            uploader.enqueue(record)
                        except Exception as exc:
                            logger.warning("Could not queue clip for upload: %s", exc)
                    # The keeper is built after the sample store, below.
                    keeper = getattr(app.state, "clip_keeper", None)
                    if keeper is not None:
                        keeper.on_clip(record)

                def _can_record():
                    keeper = getattr(app.state, "clip_keeper", None)
                    return keeper.can_record() if keeper is not None else True

                config = RecorderConfig(
                    pre_roll_s=settings.RECORD_PRE_ROLL_S,
                    post_roll_s=settings.RECORD_POST_ROLL_S,
                    max_clip_s=settings.RECORD_MAX_CLIP_S,
                )
                if settings.RECORD_P1_ONLY:
                    # An anomaly can be any class, and clips nothing claims
                    # are deleted anyway, so animals record too.
                    config.triggers.add(DetectionType.ANIMAL)
                app.state.event_recorder = EventRecorder(
                    config, camera_name="primary",
                    on_clip=_log_clip, can_record=_can_record,
                )
                logger.info(
                    "Event recording on — %.0fs pre-roll, %.0fs post-roll",
                    settings.RECORD_PRE_ROLL_S, settings.RECORD_POST_ROLL_S,
                )
            except Exception as exc:
                logger.warning("Event recording unavailable: %s", exc)
        else:
            logger.info("Event recording disabled via RECORD_EVENTS")

        # Federated head, sample store, and the collector that feeds them.
        # These come up regardless of FL_ENABLED: capturing and labelling
        # samples is useful long before any round is scheduled, and the
        # trial endpoints 503 without them.
        try:
            from src.federated.head import FederatedHead
            from src.federated.store import SampleStore
            from src.federated.collector import EventCollector

            app.state.fl_head = FederatedHead(seed=0)
            app.state.fl_store = SampleStore(
                Path(settings.FL_TRAINING_DIR) / "samples.jsonl"
            )
            app.state.fl_collector = EventCollector(
                store=app.state.fl_store, db=db,
                snapshot_dir=Path(settings.DATA_DIR) / "snapshots",
                stationary_classes=(
                    [c.strip() for c in settings.STATIONARY_CLASSES.split(",") if c.strip()]
                    if settings.STATIONARY_SUPPRESS else ()),
                stationary_keep_s=settings.STATIONARY_KEEP_S,
            )
            detection_service.attach_collector(app.state.fl_collector)
            logger.info(
                "Federated head ready: %d params, %d samples on disk",
                app.state.fl_head.n_params,
                app.state.fl_store.stats()["total"],
            )
        except Exception as exc:
            # The detection pipeline must still run if this fails.
            logger.warning("Federated head/collector unavailable: %s", exc)
            app.state.fl_head = None
            app.state.fl_store = None
            app.state.fl_collector = None

        # Clip keeper: keeps footage only around priority-1 events and holds
        # the clip folder under RECORD_MAX_GB.
        app.state.clip_keeper = None
        if (app.state.event_recorder is not None and settings.RECORD_P1_ONLY
                and getattr(app.state, "fl_store", None) is not None):
            from src.detection.clip_keeper import ClipKeeper
            app.state.clip_keeper = ClipKeeper(
                clip_dir=Path(settings.MEDIA_DIR) / "events",
                store=app.state.fl_store,
                head_source=lambda: getattr(app.state, "fl_head", None),
                max_bytes=int(settings.RECORD_MAX_GB * 1e9),
                min_free_bytes=int(settings.RECORD_MIN_FREE_GB * 1e9),
                grace_s=settings.RECORD_GRACE_S,
            )
            app.state.clip_keeper.start()
            logger.info("Clip keeper on: P1 clips only, cap %.1f GB", settings.RECORD_MAX_GB)

        # Cloud Connect: event clips (by trigger type, plus anomaly clips the
        # keeper keeps) go to the central server.
        app.state.cloud_uploader = None
        if app.state.event_recorder is not None and settings.CLOUD_URL:
            try:
                from src.cloud.uploader import CloudUploader
                app.state.cloud_uploader = CloudUploader(
                    server_url=settings.CLOUD_URL,
                    node_name=settings.NODE_NAME,
                    queue_dir=Path(settings.MEDIA_DIR) / "cloud_queue",
                    token=settings.CLOUD_TOKEN,
                    clip_max_s=settings.CLOUD_CLIP_MAX_S,
                    queue_max_bytes=settings.CLOUD_QUEUE_MAX_MB * 1_000_000,
                    min_free_bytes=int(settings.RECORD_MIN_FREE_GB * 1e9),
                    pre_roll_s=settings.RECORD_PRE_ROLL_S,
                    event_types=settings.CLOUD_EVENT_TYPES.split(","),
                    known_types=[t.value for t in app.state.event_recorder.config.triggers],
                )
                if app.state.clip_keeper is not None:
                    app.state.clip_keeper.on_keep = app.state.cloud_uploader.enqueue_anomaly
                app.state.cloud_uploader.start()
                logger.info("Cloud Connect on: uploading clips to %s", settings.CLOUD_URL)
            except Exception as exc:
                logger.warning("Cloud Connect unavailable: %s", exc)

        # Restore the last accepted federated model, so an update survives a
        # restart instead of reverting to random weights.
        if getattr(app.state, "fl_head", None) is not None:
            from src.federated.model_state import load_model_state
            load_model_state(app)

        # Continuous detection (FR-19). Without this the pipeline ran only
        # while a client held the video stream open, so an unwatched node
        # recorded nothing. The worker opens the camera on its own thread,
        # so startup never blocks on hardware.
        app.state.detection_worker = None
        from src.system.streaming import StreamingController, STATE_FILENAME
        app.state.streaming = StreamingController(
            app, Path(settings.DATA_DIR) / STATE_FILENAME)
        # Builds and starts the worker, unless the last saved state is off.
        app.state.streaming.apply_at_startup()

        # Thermal monitor. Samples the SoC temperature, throttle flags and
        # fan next to the detection rate, so an enclosure soak test is a
        # record rather than a spot check. Harmless off a Pi: every reading
        # is None.
        app.state.thermal_monitor = None
        if settings.THERMAL_ENABLED:
            from src.system.thermal import ThermalMonitor

            def _detect_fps():
                worker = getattr(app.state, "detection_worker", None)
                return worker.detect_rate.value() if worker is not None and worker.running else None

            app.state.thermal_monitor = ThermalMonitor(
                node=settings.NODE_NAME,
                enclosure=settings.THERMAL_ENCLOSURE,
                interval_s=settings.THERMAL_SAMPLE_S,
                log_dir=settings.DATA_DIR / "thermal",
                fps_source=_detect_fps,
            )
            app.state.thermal_monitor.start()

        # The federated cron. It runs exactly the round the manual trigger
        # runs: train the head on this node's labelled events in a separate
        # process, then gate the averaged model before it goes live.
        if settings.FL_ENABLED:
            from src.federated.rounds import run_round_blocking

            app.state.fl_scheduler = FLScheduler(
                client=None,
                config=settings,
                runner=lambda: run_round_blocking(app),
            )
            # start() is synchronous: it creates the polling task on the
            # running loop and returns. Awaiting it awaits None and takes
            # the whole node down on startup, so FL_ENABLED=true never
            # booted. stop() is sync for the same reason.
            app.state.fl_scheduler.start()
            # Feed the idle gate: without this notify_motion() had no
            # caller, is_idle() was always True, and a round could train
            # while the camera was busy.
            detection_service.attach_motion_listener(
                app.state.fl_scheduler.notify_motion
            )
            logger.info("Federated cron on: every %d days at %02d:00, server %s",
                        settings.FL_ROUND_INTERVAL_DAYS, settings.FL_ROUND_HOUR,
                        settings.FL_SERVER_URL)

    @app.on_event("shutdown")
    async def shutdown_event():
        """Cleanup on shutdown"""
        # Stop the worker before the models and camera it uses go away.
        worker = getattr(app.state, "detection_worker", None)
        if worker is not None:
            worker.stop()
        thermal = getattr(app.state, "thermal_monitor", None)
        if thermal is not None:
            thermal.stop()
        collector = getattr(app.state, "fl_collector", None)
        if collector is not None:
            collector.flush()

        # Shut down detection service
        if hasattr(app.state, "detection_service"):
            app.state.detection_service.shutdown()

        # Finalize any clip in progress, or it is left truncated.
        recorder = getattr(app.state, "event_recorder", None)
        if recorder is not None:
            recorder.close()
        keeper = getattr(app.state, "clip_keeper", None)
        if keeper is not None:
            keeper.stop()
        uploader = getattr(app.state, "cloud_uploader", None)
        if uploader is not None:
            uploader.stop()

        # Release every camera. A CSI sensor left open blocks the next
        # process from acquiring it, which turns one crash into a reboot.
        if hasattr(app.state, "camera_registry"):
            app.state.camera_registry.shutdown_all()

        # Close database
        if hasattr(app.state, "db"):
            app.state.db.shutdown()

        # Stop FL scheduler if running. Synchronous, like start() -- it
        # cancels the polling task rather than awaiting it.
        scheduler = getattr(app.state, "fl_scheduler", None)
        if scheduler is not None:
            if hasattr(app.state, "detection_service"):
                app.state.detection_service.attach_motion_listener(None)
            scheduler.stop()

    return app
