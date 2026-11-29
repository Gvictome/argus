"""
API Routes for THE EYE
"""

import logging
import re
from datetime import datetime
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from typing import Optional, List

from src.api.auth import optional_auth, require_auth

logger = logging.getLogger(__name__)

router = APIRouter()

# Applied to everything that reads the camera or mutates state. A no-op
# while AUTH_REQUIRED is false, so the LAN demo flow is unchanged.
_PROTECTED = [Depends(require_auth)]


def _require_streaming_on(request: Request) -> None:
    """503 on every camera-reading route while the node's streaming is off."""
    ctl = getattr(request.app.state, "streaming", None)
    if ctl is not None and not ctl.enabled:
        raise HTTPException(status_code=503, detail="streaming is off")


# ============================================================================
# Models
# ============================================================================

class StatusResponse(BaseModel):
    status: str
    version: str
    uptime: Optional[str] = None
    services: dict


class DeviceState(BaseModel):
    id: str
    name: str
    type: str
    state: dict
    online: bool


class EventResponse(BaseModel):
    id: str
    type: str
    timestamp: datetime
    source: str
    data: dict


# ============================================================================
# Health & Status
# ============================================================================

def _dashboard_path():
    from src.config import BASE_DIR
    return BASE_DIR / "static" / "index.html"


@router.get("/", tags=["Health"])
async def root(request: Request):
    """
    The dashboard for a browser, the health payload for anything else.

    Content-negotiated rather than split across two paths: at a booth the
    useful behavior is that typing the Pi's address shows the demo, not
    raw JSON. API clients and the existing health checks send `*/*` or
    `application/json` and are unaffected.
    """
    from fastapi.responses import FileResponse

    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        page = _dashboard_path()
        if page.exists():
            return FileResponse(page, media_type="text/html")

    return {"status": "online", "service": "THE EYE"}


@router.get("/dashboard", tags=["Health"], include_in_schema=False)
async def dashboard():
    """The dashboard at a stable path, regardless of Accept headers."""
    from fastapi.responses import FileResponse

    page = _dashboard_path()
    if not page.exists():
        raise HTTPException(status_code=404, detail="Dashboard not installed")
    return FileResponse(page, media_type="text/html")


@router.get("/api/status", tags=["Health"])
async def get_status(request: Request):
    """System status in the dashboard contract shape.

    Was a hardcoded stub reporting every service as "stopped" regardless of
    what was running. Now reports real FPS and the accelerator actually in
    use, which is what the dashboard status strip renders.
    """
    from src.api.dashboard_routes import build_status
    return build_status(request)


# ============================================================================
# Camera
# ============================================================================

@router.get("/api/camera/status", tags=["Camera"], dependencies=_PROTECTED)
async def camera_status():
    """Get camera status"""
    from src.camera import camera_service
    return camera_service.get_status()


@router.post("/api/camera/init", tags=["Camera"], dependencies=_PROTECTED)
async def camera_init(request: Request):
    """Initialize the camera"""
    _require_streaming_on(request)
    from src.camera import camera_service
    success = camera_service.initialize()
    if success:
        return {"message": "Camera initialized", "status": camera_service.get_status()}
    raise HTTPException(status_code=503, detail="Camera initialization failed")


@router.get("/api/camera/snapshot", tags=["Camera"], dependencies=_PROTECTED)
async def camera_snapshot(request: Request, annotated: bool = False):
    """One frame as JPEG.

    When the background worker is running it owns the camera, and a second
    read from another thread comes back empty -- so this endpoint returned
    nothing while the worker was healthy and the stream was fine. Serve the
    worker's current frame instead, with `annotated=1` to burn its boxes in.
    """
    import cv2
    from fastapi.responses import Response
    from src.camera import camera_service

    _require_streaming_on(request)
    worker = getattr(request.app.state, "detection_worker", None)
    if worker is not None and worker.running:
        frame, detections, _ = worker.latest()
        if frame is None:
            raise HTTPException(status_code=503, detail="No frame captured yet")
        if annotated:
            from src.detection.annotate import draw_detections
            frame = draw_detections(frame, detections)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode frame")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    if not camera_service.is_initialized:
        raise HTTPException(status_code=503, detail="Camera not initialized. Call /api/camera/init first")

    frame = camera_service.get_frame()
    if frame:
        return Response(content=frame, media_type="image/jpeg")
    raise HTTPException(status_code=500, detail="Failed to capture frame")


@router.get("/api/camera/stream", tags=["Camera"], dependencies=_PROTECTED)
async def camera_stream(request: Request, detect_every: int = 3, quality: int = 80):
    """
    Live MJPEG video stream with detection overlays burned in.

    Args:
        detect_every: Run the detection cascade every Nth frame. Raise this
            if the frame rate sags at the booth; boxes persist between runs.
        quality: JPEG quality, 0-100.
    """
    from fastapi.responses import StreamingResponse
    from src.camera import camera_service
    from src.detection import detection_service
    from src.detection.stream import stream_annotated_mjpeg

    _require_streaming_on(request)
    # With the background worker running, the stream only draws and encodes
    # what the worker already detected. It never runs the model itself, so
    # a viewer costs no detection time and detection does not need one.
    worker = getattr(request.app.state, "detection_worker", None)
    if worker is not None and worker.running:
        from src.config import settings
        from src.detection.worker import stream_from_worker
        return StreamingResponse(
            stream_from_worker(
                worker,
                jpeg_quality=quality,
                max_fps=settings.STREAM_MAX_FPS,
                stream_width=settings.STREAM_WIDTH,
            ),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    if not camera_service.is_initialized:
        raise HTTPException(status_code=503, detail="Camera not initialized. Call /api/camera/init first")

    return StreamingResponse(
        stream_annotated_mjpeg(
            camera_service,
            detection_service,
            detect_every=detect_every,
            jpeg_quality=quality,
            recorder=getattr(request.app.state, "event_recorder", None),
        ),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


_RECORDING_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\.mp4", re.IGNORECASE)


def _is_safe_recording_name(filename: str) -> bool:
    """True for a bare `name.mp4`; rejects paths, traversal and other extensions."""
    return (
        _RECORDING_NAME.fullmatch(filename) is not None
        and Path(filename).name == filename
    )


@router.post("/api/camera/record", tags=["Camera"], dependencies=_PROTECTED)
async def camera_record(start: bool = True, filename: Optional[str] = None):
    """Start or stop recording"""
    from pathlib import Path
    from datetime import datetime
    from src.camera import camera_service
    from src.config import settings

    # Basename only, ".mp4", no path separators: the name is joined onto
    # MEDIA_DIR, so "../" or an absolute path would write anywhere (Gate B F2).
    if start and filename is not None and not _is_safe_recording_name(filename):
        raise HTTPException(
            status_code=400,
            detail="filename must be a plain name like clip.mp4 "
                   "(letters, digits, _ or -, up to 64 characters, .mp4)",
        )

    if not camera_service.is_initialized:
        raise HTTPException(status_code=503, detail="Camera not initialized")

    if start:
        if not filename:
            filename = f"recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        output_path = settings.MEDIA_DIR / filename
        success = camera_service.start_recording(output_path)
        if success:
            return {"recording": True, "file": str(output_path)}
        raise HTTPException(status_code=500, detail="Failed to start recording")
    else:
        camera_service.stop_recording()
        return {"recording": False, "message": "Recording stopped"}


@router.post("/api/camera/shutdown", tags=["Camera"], dependencies=_PROTECTED)
async def camera_shutdown():
    """Shutdown the camera"""
    from src.camera import camera_service
    camera_service.shutdown()
    return {"message": "Camera shutdown complete"}


# ============================================================================
# Cameras (multi-sensor)
# ============================================================================
#
# The single-camera endpoints above act on the primary sensor and are
# unchanged. These address a specific camera by name, which is what the
# Orin's two CSI connectors need.

def _registry():
    import src.camera as camera_module
    return camera_module.camera_registry


def _require_camera(name: str):
    cam = _registry().get(name)
    if cam is None:
        known = _registry().names()
        raise HTTPException(
            status_code=404,
            detail=f"No camera {name!r}. Configured: {known or 'none'}",
        )
    return cam


@router.get("/api/cameras", tags=["Camera"], dependencies=_PROTECTED)
async def list_cameras():
    """Every configured camera, and what board we are on."""
    return _registry().status()


@router.post("/api/cameras/init", tags=["Camera"], dependencies=_PROTECTED)
async def init_all_cameras(request: Request):
    """
    Open every configured camera.

    Reports per-camera success: with two sensors, "one failed" is the
    interesting outcome and a single boolean would hide which.
    """
    results = _registry().initialize_all()
    return {
        "results": results,
        "ok": all(results.values()) if results else False,
        "cameras": _registry().status()["cameras"],
    }


@router.get("/api/cameras/{name}/status", tags=["Camera"], dependencies=_PROTECTED)
async def camera_status_by_name(name: str):
    return _require_camera(name).get_status()


@router.post("/api/cameras/{name}/init", tags=["Camera"], dependencies=_PROTECTED)
async def init_camera(request: Request, name: str):
    _require_streaming_on(request)
    cam = _require_camera(name)
    if cam.initialize():
        return {"message": f"Camera {name!r} initialized", "status": cam.get_status()}
    raise HTTPException(status_code=503, detail=f"Camera {name!r} failed to initialize")


@router.get("/api/cameras/{name}/snapshot", tags=["Camera"], dependencies=_PROTECTED)
async def camera_snapshot_by_name(request: Request, name: str):
    from fastapi.responses import Response

    _require_streaming_on(request)
    cam = _require_camera(name)
    if not cam.is_initialized:
        raise HTTPException(status_code=503, detail=f"Camera {name!r} not initialized")
    frame = cam.get_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="Failed to capture frame")
    return Response(content=frame, media_type="image/jpeg")


@router.get("/api/cameras/{name}/stream", tags=["Camera"], dependencies=_PROTECTED)
async def camera_stream_by_name(request: Request, name: str, detect_every: int = 3, quality: int = 80):
    """
    Annotated MJPEG for one named camera.

    All cameras share the one DetectionService, so its motion history and
    FPS window are shared too. That is correct for the demo -- one
    pipeline, several views -- but it does mean two simultaneous streams
    interleave their motion state. Run one at a time for a clean reading.
    """
    from fastapi.responses import StreamingResponse
    from src.detection import detection_service
    from src.detection.stream import stream_annotated_mjpeg

    _require_streaming_on(request)
    cam = _require_camera(name)
    if not cam.is_initialized:
        raise HTTPException(status_code=503, detail=f"Camera {name!r} not initialized")

    return StreamingResponse(
        stream_annotated_mjpeg(cam, detection_service,
                               detect_every=detect_every, jpeg_quality=quality,
                               recorder=getattr(request.app.state, "event_recorder", None)),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/api/cameras/{name}/shutdown", tags=["Camera"], dependencies=_PROTECTED)
async def shutdown_camera(name: str):
    _require_camera(name).shutdown()
    return {"message": f"Camera {name!r} shut down"}


# ============================================================================
# Federated Learning
# ============================================================================

@router.get("/api/recordings", tags=["Camera"], dependencies=_PROTECTED)
async def list_recordings(request: Request, limit: int = 20):
    """
    Event clips saved so far.

    Cameras run continuously; footage is written only around detections,
    so this is the list of things that actually happened rather than a
    directory of hours nobody will watch.
    """
    recorder = getattr(request.app.state, "event_recorder", None)
    if recorder is None:
        from src.config import settings
        return {
            "enabled": settings.RECORD_EVENTS,
            "clips": [],
            "detail": "Event recording is not active",
        }
    return {
        "enabled": True,
        "status": recorder.status(),
        "clips": recorder.recent_clips(limit),
    }


@router.get("/api/federated/status", tags=["Federated"], dependencies=_PROTECTED)
async def federated_status(request: Request):
    """
    FL schedule state: when the last round ran and when the next is due.

    Backs the poster claim that rounds happen on a cadence. Without a
    visible next-due time, "it runs every two weeks" is unfalsifiable.
    """
    scheduler = getattr(request.app.state, "fl_scheduler", None)
    if scheduler is None:
        from src.config import settings
        return {
            "enabled": settings.FL_ENABLED,
            "running": False,
            "interval_days": settings.FL_ROUND_INTERVAL_DAYS,
            "detail": "Scheduler not started (FL_ENABLED is false)",
        }
    return scheduler.status()


# ============================================================================
# Detection
# ============================================================================

@router.get("/api/detection/status", tags=["Detection"], dependencies=_PROTECTED)
async def detection_status(request: Request):
    """Detection status: backend, which stages are live, and real throughput."""
    from src.detection import detection_service
    status = detection_service.status()
    worker = getattr(request.app.state, "detection_worker", None)
    if worker is not None:
        status["worker"] = worker.status()
    collector = getattr(request.app.state, "fl_collector", None)
    if collector is not None:
        status["collector"] = collector.status()
    return status


# ============================================================================
# System health
# ============================================================================

def _thermal(request: Request):
    monitor = getattr(request.app.state, "thermal_monitor", None)
    if monitor is None:
        raise HTTPException(status_code=503, detail="Thermal monitor is off (THERMAL_ENABLED=false)")
    return monitor


@router.get("/api/system/thermal", tags=["System"], dependencies=_PROTECTED)
async def thermal_status(request: Request):
    """Current SoC temperature, throttle flags, fan and a 2 h summary."""
    return _thermal(request).status()


@router.get("/api/system/thermal/history", tags=["System"], dependencies=_PROTECTED)
async def thermal_history(request: Request, minutes: float = 120.0):
    """Samples from the last `minutes` (up to 24 h), oldest first."""
    monitor = _thermal(request)
    minutes = max(1.0, min(minutes, 24 * 60.0))
    return {"interval_s": monitor.interval_s, "summary": monitor.summary(minutes),
            "samples": monitor.history(minutes)}


@router.get("/api/system/thermal.csv", tags=["System"], dependencies=_PROTECTED)
async def thermal_csv(request: Request, minutes: float = 120.0):
    """The same window as CSV, for soak-test records and the poster."""
    monitor = _thermal(request)
    minutes = max(1.0, min(minutes, 24 * 60.0))
    name = f"thermal-{monitor.node.replace(' ', '-').lower()}-{int(minutes)}min.csv"
    return Response(content=monitor.csv_text(minutes), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/api/faces", tags=["Detection"], dependencies=_PROTECTED)
async def list_faces():
    """List all known faces"""
    try:
        from src.api.app import get_face_recognizer
        recognizer = get_face_recognizer()
        if recognizer is None:
            return {"faces": [], "count": 0, "error": "Face recognition not initialized"}
        faces = recognizer.list_known_faces()
        return {"faces": faces, "count": len(faces)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/faces", tags=["Detection"], dependencies=_PROTECTED)
async def add_face(name: str):
    """Enroll a new face by capturing a frame from the camera"""
    try:
        from src.camera import camera_service
        from src.api.app import get_face_recognizer

        recognizer = get_face_recognizer()
        if recognizer is None:
            raise HTTPException(status_code=503, detail="Face recognition not initialized")

        if not camera_service.is_initialized:
            raise HTTPException(status_code=503, detail="Camera not initialized")

        import numpy as np
        frame_bytes = camera_service.get_frame()
        if frame_bytes is None:
            raise HTTPException(status_code=500, detail="Failed to capture frame")

        # Decode JPEG bytes to numpy array
        frame = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = __import__("cv2").imdecode(frame, __import__("cv2").IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=500, detail="Failed to decode frame")

        face_id = recognizer.enroll_face(frame, name)
        if face_id is None:
            raise HTTPException(status_code=400, detail="No face detected in frame")

        return {"message": f"Face enrolled for {name}", "face_id": face_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/faces/reset", tags=["Detection"], dependencies=_PROTECTED)
async def reset_faces():
    """
    Clear every enrolled face (showcase P1-6).

    Declared ahead of the /api/faces/{face_id} route so "reset" is never
    read as a face id.
    """
    try:
        from src.api.app import get_face_recognizer
        recognizer = get_face_recognizer()
        if recognizer is None:
            raise HTTPException(status_code=503, detail="Face recognition not initialized")
        removed = recognizer.reset()
        return {"message": f"Cleared {removed} enrolled face(s)", "removed": removed}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/api/faces/{face_id}", tags=["Detection"], dependencies=_PROTECTED)
async def remove_face(face_id: str):
    """Remove a face from the database"""
    try:
        from src.api.app import get_face_recognizer
        recognizer = get_face_recognizer()
        if recognizer is None:
            raise HTTPException(status_code=503, detail="Face recognition not initialized")
        removed = recognizer.remove_face(face_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Face {face_id} not found")
        return {"message": f"Face {face_id} removed"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Automation
# ============================================================================

@router.get("/api/devices", response_model=List[DeviceState], tags=["Automation"], dependencies=_PROTECTED)
async def list_devices():
    """List all connected devices"""
    # TODO: Query device registry
    return []


@router.get("/api/devices/{device_id}", tags=["Automation"], dependencies=_PROTECTED)
async def get_device(device_id: str):
    """Get device details"""
    # TODO: Query device by ID
    raise HTTPException(status_code=404, detail=f"Device {device_id} not found")


@router.post("/api/devices/{device_id}", tags=["Automation"], dependencies=_PROTECTED)
async def control_device(device_id: str, action: str, value: Optional[str] = None):
    """Control a device"""
    # TODO: Implement device control
    return {"device_id": device_id, "action": action, "value": value, "success": False}


@router.get("/api/automations", tags=["Automation"], dependencies=_PROTECTED)
async def list_automations():
    """List all automation rules"""
    return {"automations": [], "count": 0}


@router.post("/api/automations", tags=["Automation"], dependencies=_PROTECTED)
async def create_automation(name: str, trigger: dict, action: dict):
    """Create a new automation rule"""
    # TODO: Implement automation creation
    return {"message": f"Automation '{name}' created", "id": "auto-001"}


# ============================================================================
# Events
# ============================================================================

@router.get("/api/events", tags=["Events"], dependencies=_PROTECTED)
async def list_events(request: Request, limit: int = 50):
    """Detection events, newest first.

    Returns a bare array, not an envelope: lib/api.ts types this as
    DetectionEvent[] and indexes it directly. Synthetic bootstrap rows are
    excluded -- the dashboard should only ever show what a camera saw.
    """
    from src.api.dashboard_routes import build_events
    return build_events(request, limit)


@router.get("/api/events/{event_id}", tags=["Events"], dependencies=_PROTECTED)
async def get_event(event_id: int, request: Request):
    """One event, in the same shape as the list."""
    from src.api.dashboard_routes import _event_from_row

    store = getattr(request.app.state, "fl_store", None)
    row = store.by_n(event_id) if store is not None else None
    if row is None:
        raise HTTPException(status_code=404, detail=f"Event {event_id} not found")
    return _event_from_row(row, getattr(request.app.state, "fl_head", None),
                           getattr(request.app.state, "clip_keeper", None))


@router.get("/api/events/{event_id}/clip", tags=["Events"], dependencies=_PROTECTED)
async def event_clip(event_id: int, request: Request):
    """The H.264 clip kept for a priority-1 event.

    Looked up through the clip index by event id, never a filename from
    the URL. FileResponse answers Range requests, which is what lets the
    browser's <video> seek.
    """
    from fastapi.responses import FileResponse

    keeper = getattr(request.app.state, "clip_keeper", None)
    path = keeper.clip_for(event_id) if keeper is not None else None
    if path is None:
        raise HTTPException(status_code=404, detail="No clip for this event")
    return FileResponse(path, media_type="video/mp4")


@router.get("/api/events/{event_id}/snapshot", tags=["Events"], dependencies=_PROTECTED)
async def event_snapshot(event_id: int, request: Request, overlay: bool = True):
    """The still saved for this event, with the subject boxed and labelled.

    Resolved through the event's own record rather than from a filename in
    the URL, so no request can reach outside the snapshot directory. The
    box is drawn here, not into the file, which stays clean training data;
    ?overlay=0 returns it untouched.
    """
    from fastapi.responses import FileResponse

    store = getattr(request.app.state, "fl_store", None)
    row = store.by_n(event_id) if store is not None else None
    if row is None:
        raise HTTPException(status_code=404, detail=f"Event {event_id} not found")

    name = (row.get("meta") or {}).get("snapshot")
    collector = getattr(request.app.state, "fl_collector", None)
    base = getattr(collector, "snapshot_dir", None)
    if not name or base is None:
        raise HTTPException(status_code=404, detail="No snapshot for this event")

    path = (Path(base) / name).resolve()
    if not str(path).startswith(str(Path(base).resolve())) or not path.exists():
        raise HTTPException(status_code=404, detail="Snapshot missing")

    if overlay:
        from src.api.dashboard_routes import _event_from_row
        from src.detection.snapshot_overlay import draw_overlay, event_box
        try:
            box = event_box(row.get("meta") or {}, Path(base))
            if box is not None:
                ev = _event_from_row(row, getattr(request.app.state, "fl_head", None))
                label = f"{ev['label']} {ev['confidence']}%"
                return Response(content=draw_overlay(path.read_bytes(), box, label, ev["status"] == "stranger"),
                                media_type="image/jpeg")
        except Exception as exc:  # a bad overlay must never cost the photo itself
            logger.warning("snapshot overlay failed for event %s: %s", event_id, exc)
    return FileResponse(path, media_type="image/jpeg")


@router.get("/api/clips", tags=["Camera"], dependencies=_PROTECTED)
async def list_clips(request: Request, limit: int = 20):
    """Recorded clips, newest first."""
    recorder = getattr(request.app.state, "event_recorder", None)
    keeper = getattr(request.app.state, "clip_keeper", None)
    uploader = getattr(request.app.state, "cloud_uploader", None)
    if recorder is None:
        return {"recording": False, "clips": []}
    return {"recording": recorder.is_recording,
            "clips": recorder.recent_clips(limit),
            "keeper": keeper.status() if keeper is not None else None,
            "cloud": uploader.status() if uploader is not None else None}


# ============================================================================
# Security
# ============================================================================

class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/api/auth/login", tags=["Security"])
async def login(body: LoginRequest, request: Request):
    """
    Exchange credentials for a bearer token.

    Credentials come in a JSON body, not query parameters: query strings
    land in server logs, browser history, and proxy logs, and this one
    would carry the password in plain text.
    """
    from src.api.auth import get_security

    security = get_security()
    if security is None:
        raise HTTPException(status_code=503, detail="Authentication is not initialized")

    db = getattr(request.app.state, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    client = request.client.host if request.client else None

    from src.api.rate_limit import login_limiter
    from src.config import settings as _s
    retry_after = login_limiter.check(
        client or "", body.username, _s.LOGIN_MAX_ATTEMPTS, _s.LOGIN_WINDOW_SECONDS)
    if retry_after:
        try:
            db.log_audit(body.username, "login_throttled", "rate limited", client)
        except Exception:
            pass
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    user = db.get_user_by_username(body.username)

    # One message and one code for "no such user" and "wrong password".
    # Distinguishing them tells an attacker which usernames are real.
    if user is None or not security.verify_password(body.password, user["password_hash"]):
        login_limiter.record_failure(client or "", body.username)
        try:
            db.log_audit(body.username, "login_failed", "bad credentials", client)
        except Exception:
            pass
        raise HTTPException(status_code=401, detail="Invalid username or password")

    login_limiter.record_success(client or "", body.username)
    from src.config import settings
    token = security.generate_token(
        user_id=user["id"],
        expiry_hours=max(1, settings.TOKEN_EXPIRY // 3600),
    )
    try:
        db.log_audit(body.username, "login", "success", client)
    except Exception:
        pass

    return {
        "token": token,
        "token_type": "bearer",
        "username": user["username"],
        "role": user.get("role", "user"),
        "expires_in": settings.TOKEN_EXPIRY,
    }


@router.post("/api/auth/logout", tags=["Security"])
async def logout(request: Request):
    """Revoke the presented token."""
    from src.api.auth import get_security

    security = get_security()
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else None
    token = token or request.query_params.get("token")

    if security is not None and token:
        security.revoke_token(token)

    return {"message": "Logged out"}


@router.get("/api/auth/me", tags=["Security"])
async def whoami(user_id: Optional[str] = Depends(optional_auth)):
    """
    Whether auth is enforced, and whether the caller is authenticated.

    Deliberately never returns 401. This endpoint's whole job is to let a
    caller discover the auth state, and guarding it would make "auth is
    off" indistinguishable from "your token expired" -- which is exactly
    the confusion the dashboard and the tunnel preflight need to resolve.
    """
    from src.config import settings

    return {
        "auth_required": settings.AUTH_REQUIRED,
        "authenticated": user_id is not None,
        "user_id": user_id,
    }


@router.get("/api/logs", tags=["Security"], dependencies=_PROTECTED)
async def get_audit_logs(limit: int = 100):
    """Get audit logs"""
    # TODO: Query audit log
    return {"logs": [], "count": 0}


# ============================================================================
# Error Router (Agent System)
# ============================================================================

class ErrorRequest(BaseModel):
    error_message: str
    auto_fix: bool = False  # ignored; kept so old clients still validate


class ErrorAnalysis(BaseModel):
    category: str
    subcategory: Optional[str]
    file_path: Optional[str]
    line_number: Optional[int]
    suggested_fix: Optional[str]
    auto_fixable: bool


@router.post("/api/errors/analyze", response_model=ErrorAnalysis, tags=["Error Agents"], dependencies=_PROTECTED)
async def analyze_error(request: ErrorRequest):
    """
    Analyze an error message and get fix suggestions

    The error router identifies the error type and delegates
    to specialized agents for targeted solutions.
    """
    try:
        from src.agents.error_router import error_router
        report = error_router.analyze(request.error_message)
        return ErrorAnalysis(
            category=report.category.value,
            subcategory=report.subcategory,
            file_path=report.file_path,
            line_number=report.line_number,
            suggested_fix=report.suggested_fix,
            auto_fixable=report.auto_fixable
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# POST /api/errors/fix was removed for the Gate B review (fix F1): it ran
# commands built from posted error text. /api/errors/analyze only suggests.


@router.get("/api/errors/history", tags=["Error Agents"], dependencies=_PROTECTED)
async def get_error_history(limit: int = 10):
    """Get recent error analysis history"""
    try:
        from src.agents.error_router import error_router
        history = error_router.get_history(limit)
        return {
            "errors": [
                {
                    "category": e.category.value,
                    "subcategory": e.subcategory,
                    "suggested_fix": e.suggested_fix,
                    "auto_fixable": e.auto_fixable,
                    "timestamp": e.timestamp.isoformat()
                }
                for e in history
            ],
            "count": len(history)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/agents/status", tags=["Error Agents"], dependencies=_PROTECTED)
async def get_agents_status():
    """Get status of all error-solving agents"""
    return {
        "agents": [
            {"name": "DependencyAgent", "category": "dependency", "status": "active"},
            {"name": "NetworkAgent", "category": "network", "status": "active"},
            {"name": "SyntaxAgent", "category": "syntax", "status": "active"},
            {"name": "HardwareAgent", "category": "hardware", "status": "active"},
        ],
        "router": "active"
    }
