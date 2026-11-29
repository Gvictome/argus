"""
Node controls: streaming on/off and the Wi-Fi switch request path.

Camera and pipeline objects are stubs; nothing here touches hardware, NetworkManager or sudo.
"""

import json
import logging
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import settings
from src.system import wifi
from src.system.streaming import StreamingController

PASSWORD = "s3cret-pass-phrase"


class StubWorker:
    def __init__(self):
        self.running = False
        self.calls = []

    def start(self):
        self.running = True
        self.calls.append("start")

    def stop(self, timeout=3.0):
        self.running = False
        self.calls.append("stop")


class StubRecorder:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


class StubCamera:
    backend = None

    def __init__(self):
        self.shutdowns = 0

    def shutdown(self):
        self.shutdowns += 1


class StubRegistry:
    def __init__(self):
        self.shutdowns = 0

    def shutdown_all(self):
        self.shutdowns += 1


@pytest.fixture
def node(monkeypatch, tmp_path):
    """App with stubbed pipeline objects and a private DATA_DIR."""
    import src.camera as camera_mod

    monkeypatch.setattr(settings, "AUTH_REQUIRED", False)
    monkeypatch.setattr(settings, "DB_PATH", tmp_path / "n.db")
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setenv("ARGUS_ADMIN_PASSWORD", "correct-horse-battery")
    cam = StubCamera()
    monkeypatch.setattr(camera_mod, "camera_service", cam)
    with TestClient(create_app()) as client:
        app = client.app
        app.state.detection_worker = StubWorker()
        app.state.event_recorder = StubRecorder()
        app.state.camera_registry = StubRegistry()
        app.state.stub_camera = cam
        yield client


def _admin_headers(client):
    r = client.post("/api/auth/login",
                    json={"username": "admin", "password": "correct-horse-battery"})
    return {"Authorization": f"Bearer {r.json()['token']}"}


# ---------------------------------------------------------------- streaming

class TestStreaming:
    def test_get_defaults_to_enabled(self, node):
        body = node.get("/api/node/streaming").json()
        assert body["enabled"] is True
        assert isinstance(body["since"], float)
        assert body["camera"] is None

    def test_off_stops_worker_recorder_and_releases_camera(self, node):
        app = node.app
        r = node.post("/api/node/streaming", json={"enabled": False})
        assert r.status_code == 200 and r.json()["enabled"] is False
        assert app.state.detection_worker.calls == ["stop"]
        assert app.state.event_recorder.closed == 1
        assert app.state.stub_camera.shutdowns == 1
        assert app.state.camera_registry.shutdowns == 1

    def test_on_again_restarts_worker(self, node):
        node.post("/api/node/streaming", json={"enabled": False})
        r = node.post("/api/node/streaming", json={"enabled": True})
        assert r.json()["enabled"] is True
        assert node.app.state.detection_worker.calls == ["stop", "start"]

    def test_toggle_is_idempotent(self, node):
        node.post("/api/node/streaming", json={"enabled": False})
        first = node.post("/api/node/streaming", json={"enabled": False}).json()
        second = node.post("/api/node/streaming", json={"enabled": False}).json()
        assert first == second
        assert node.app.state.detection_worker.calls == ["stop"]

    def test_state_persists_to_file(self, node, tmp_path):
        node.post("/api/node/streaming", json={"enabled": False})
        saved = json.loads((tmp_path / "streaming_state.json").read_text())
        assert saved["enabled"] is False
        ctl = StreamingController(node.app, tmp_path / "streaming_state.json")
        assert ctl.enabled is False

    def test_missing_state_file_means_enabled(self, node, tmp_path):
        ctl = StreamingController(node.app, tmp_path / "absent.json")
        assert ctl.enabled is True

    def test_corrupt_state_file_means_enabled(self, node, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{nope")
        assert StreamingController(node.app, bad).enabled is True

    def test_status_includes_streaming_flag(self, node):
        assert node.get("/api/status").json()["streaming"] is True
        node.post("/api/node/streaming", json={"enabled": False})
        assert node.get("/api/status").json()["streaming"] is False

    def test_other_routes_stay_up_while_off(self, node):
        node.post("/api/node/streaming", json={"enabled": False})
        assert node.get("/api/status").status_code == 200
        assert node.get("/api/federated/status").status_code != 500

    @pytest.mark.parametrize("path", ["/api/camera/stream", "/api/camera/snapshot"])
    def test_camera_routes_503_while_off(self, node, path):
        node.post("/api/node/streaming", json={"enabled": False})
        r = node.get(path)
        assert r.status_code == 503
        assert r.json() == {"detail": "streaming is off"}

    def test_streaming_routes_follow_require_auth(self, monkeypatch, tmp_path):
        monkeypatch.setattr(settings, "AUTH_REQUIRED", True)
        monkeypatch.setattr(settings, "DB_PATH", tmp_path / "a.db")
        monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
        with TestClient(create_app()) as client:
            assert client.get("/api/node/streaming").status_code == 401


# --------------------------------------------------------------------- wifi

class TestWifiAuth:
    def test_get_requires_token_with_auth_off(self, node):
        assert settings.AUTH_REQUIRED is False
        assert node.get("/api/node/wifi").status_code == 401

    def test_post_requires_token_with_auth_off(self, node):
        r = node.post("/api/node/wifi", json={"ssid": "Net", "password": PASSWORD})
        assert r.status_code == 401

    def test_invalid_body_without_token_is_still_401(self, node):
        assert node.post("/api/node/wifi", json={"ssid": ""}).status_code == 401

    def test_garbage_token_is_401(self, node):
        r = node.get("/api/node/wifi", headers={"Authorization": "Bearer nope"})
        assert r.status_code == 401

    def test_admin_token_can_read_status(self, node, monkeypatch):
        monkeypatch.setattr(wifi, "current_ssid", lambda: "Home")
        monkeypatch.setattr(wifi, "current_ip", lambda: "10.0.0.5")
        monkeypatch.setattr(wifi, "STATUS_FILE", Path("/nonexistent/x.json"))
        r = node.get("/api/node/wifi", headers=_admin_headers(node))
        assert r.status_code == 200
        assert r.json() == {"current_ssid": "Home", "ip": "10.0.0.5",
                            "state": "idle", "last_result": None}


class TestWifiValidation:
    @pytest.mark.parametrize("ssid,password", [
        ("", PASSWORD),
        ("x" * 33, PASSWORD),
        ("bad\nssid", PASSWORD),
        ("bad\x00ssid", PASSWORD),
        ("ok", "short"),
        ("ok", "p" * 64),
        ("ok", "good-password\nnewline"),
        ("ok", "good-password\x00nul"),
    ])
    def test_rejects_bad_input(self, node, monkeypatch, ssid, password):
        launched = []
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: launched.append(a))
        r = node.post("/api/node/wifi", json={"ssid": ssid, "password": password},
                      headers=_admin_headers(node))
        assert r.status_code == 422
        # Only the sudo helper matters; background threads (thermal monitor
        # running vcgencmd) may launch their own processes during the test.
        assert [a for a in launched if a and a[0] and a[0][0] == "sudo"] == []
        if len(password) >= 8:
            assert password not in r.text

    def test_open_network_allowed(self):
        assert wifi.validate_credentials("Cafe", "") is None


class _FakeProc:
    def wait(self):
        return 0


class TestWifiSwitch:
    @pytest.fixture
    def launched(self, monkeypatch):
        calls = []
        real_popen = subprocess.Popen

        def fake_popen(args, **kwargs):
            # Other threads (thermal monitor) also spawn processes.
            if not (isinstance(args, list) and args and args[0] == "sudo"):
                return real_popen(args, **kwargs)
            calls.append((args, kwargs))
            return _FakeProc()

        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        monkeypatch.setattr(wifi, "current_ssid", lambda: "HomeNet")
        return calls

    def test_202_body_matches_contract(self, node, launched):
        r = node.post("/api/node/wifi", json={"ssid": "NewNet", "password": PASSWORD},
                      headers=_admin_headers(node))
        assert r.status_code == 202
        body = r.json()
        assert body["accepted"] is True and body["timeout_s"] == 90
        assert body["fallback_ssid"] == "HomeNet" and body["job"]
        assert PASSWORD not in r.text

    def test_sudo_called_with_arg_list_and_no_shell(self, node, launched):
        node.post("/api/node/wifi", json={"ssid": "NewNet", "password": PASSWORD},
                  headers=_admin_headers(node))
        args, kwargs = launched[0]
        assert isinstance(args, list)
        assert args[:3] == ["sudo", "-n", "/usr/local/sbin/argus-wifi-switch"]
        assert os.path.isabs(args[3]) and len(args) == 4
        assert not kwargs.get("shell")
        assert kwargs["start_new_session"] is True
        assert PASSWORD not in " ".join(args)

    def test_request_file_is_600_and_in_private_dir(self, node, launched, tmp_path, monkeypatch):
        # Keep the file: the watcher thread deletes it when the fake proc exits.
        monkeypatch.setattr(wifi, "_watch", lambda proc, path: None)
        node.post("/api/node/wifi", json={"ssid": "NewNet", "password": PASSWORD},
                  headers=_admin_headers(node))
        req = Path(launched[0][0][3])
        assert req.parent == (tmp_path / "wifi").resolve()
        if sys.platform != "win32":
            assert stat.S_IMODE(req.stat().st_mode) == 0o600
            assert stat.S_IMODE(req.parent.stat().st_mode) == 0o700
        data = json.loads(req.read_text())
        assert data["ssid"] == "NewNet" and data["password"] == PASSWORD

    def test_no_secret_in_logs_or_status(self, node, launched, caplog):
        caplog.set_level(logging.DEBUG)
        r = node.post("/api/node/wifi", json={"ssid": "NewNet", "password": PASSWORD},
                      headers=_admin_headers(node))
        assert PASSWORD not in caplog.text
        assert PASSWORD not in r.text

    def test_request_removed_if_launch_fails(self, node, monkeypatch, tmp_path):
        def boom(*a, **k):
            raise FileNotFoundError("sudo")

        monkeypatch.setattr(subprocess, "Popen", boom)
        monkeypatch.setattr(wifi, "current_ssid", lambda: None)
        r = node.post("/api/node/wifi", json={"ssid": "NewNet", "password": PASSWORD},
                      headers=_admin_headers(node))
        assert r.status_code == 503
        assert list((tmp_path / "wifi").glob("req-*.json")) == []

    def test_status_file_is_filtered_to_known_keys(self, node, monkeypatch, tmp_path):
        f = tmp_path / "wifi-status.json"
        f.write_text(json.dumps({"state": "fell-back", "job": "abc", "ssid": "New",
                                 "reason": "no internet", "password": "leak"}))
        monkeypatch.setattr(wifi, "STATUS_FILE", f)
        monkeypatch.setattr(wifi, "current_ssid", lambda: "Home")
        monkeypatch.setattr(wifi, "current_ip", lambda: None)
        r = node.get("/api/node/wifi", headers=_admin_headers(node))
        assert r.json()["state"] == "fell-back"
        assert r.json()["last_result"]["reason"] == "no internet"
        assert "leak" not in r.text


# ------------------------------------------------------------ shell scripts

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", ["argus-wifi-switch", "install.sh"])
def test_shell_scripts_parse(name):
    import shutil
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    r = subprocess.run([bash, "-n", str(REPO / "deploy" / "wifi" / name)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
