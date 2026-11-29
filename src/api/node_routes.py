"""
Node controls: streaming on/off and the Wi-Fi switch.

The streaming routes follow normal `require_auth`. The Wi-Fi routes demand a
signed-in admin token even with AUTH_REQUIRED=false, because an open Wi-Fi
switch would let anyone on the LAN strand a node.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from src.api.auth import require_admin_token, require_auth
from src.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


class StreamingBody(BaseModel):
    enabled: bool


class WifiBody(BaseModel):
    ssid: str
    password: str = ""


def _controller(request: Request):
    ctl = getattr(request.app.state, "streaming", None)
    if ctl is None:
        raise HTTPException(status_code=503, detail="Node not ready")
    return ctl


@router.get("/api/node/streaming", tags=["Node"], dependencies=[Depends(require_auth)])
async def get_streaming(request: Request):
    return _controller(request).status()


@router.post("/api/node/streaming", tags=["Node"], dependencies=[Depends(require_auth)])
async def set_streaming(body: StreamingBody, request: Request):
    # Stopping joins threads and closes the camera: keep it off the loop.
    return await run_in_threadpool(_controller(request).set_enabled, body.enabled)


@router.get("/api/node/wifi", tags=["Node"], dependencies=[Depends(require_admin_token)])
async def get_wifi():
    from src.system.wifi import wifi_status
    return await run_in_threadpool(wifi_status)


@router.post("/api/node/wifi", tags=["Node"], status_code=202,
             dependencies=[Depends(require_admin_token)])
async def switch_wifi(body: WifiBody):
    from src.system import wifi

    # Checked by hand so the 422 body never echoes the password back.
    problem = wifi.validate_credentials(body.ssid, body.password)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    try:
        return await run_in_threadpool(
            wifi.start_switch, settings.DATA_DIR, body.ssid, body.password)
    except OSError:
        raise HTTPException(status_code=503, detail="Wi-Fi helper could not be started")
