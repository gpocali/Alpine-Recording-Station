"""Pure-stdlib unit and live HTTP integration tests for outgoing HTTP webhooks."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from app.config_manager import ConfigManager
from app.webhook_manager import (
    WEBHOOK_EVENT_RECORD_PAUSE,
    WEBHOOK_EVENT_RECORD_RESUME,
    WEBHOOK_EVENT_RECORD_START,
    WEBHOOK_EVENT_RECORD_STOP,
    WebhookConfig,
    WebhookManager,
    build_webhook_payload,
    parse_custom_headers,
    redact_webhook_url,
    validate_webhook_url,
)


class _RecordingWebhookHandler(BaseHTTPRequestHandler):
    """Test HTTP handler capturing incoming webhook method, path, headers, and body."""

    def do_POST(self) -> None:  # noqa: N802
        self._handle()

    def do_PUT(self) -> None:  # noqa: N802
        self._handle()

    def do_GET(self) -> None:  # noqa: N802
        self._handle()

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        payload: Any = None
        if raw:
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                payload = raw.decode("utf-8", errors="replace")

        srv = self.server
        assert isinstance(srv, _CaptureHTTPServer)
        with srv.records_lock:
            srv.records.append(
                {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "raw_body": raw,
                    "json": payload,
                }
            )
            status = srv.next_status_code
            if srv.reset_status_after_one:
                srv.next_status_code = 200
                srv.reset_status_after_one = False

        body = b'{"ok":true}' if 200 <= status < 300 else b'{"ok":false}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _CaptureHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int]) -> None:
        super().__init__(server_address, _RecordingWebhookHandler)
        self.records_lock = threading.Lock()
        self.records: List[Dict[str, Any]] = []
        self.next_status_code: int = 200
        self.reset_status_after_one: bool = False

    def clear(self) -> None:
        with self.records_lock:
            self.records.clear()

    def get_records(self) -> List[Dict[str, Any]]:
        with self.records_lock:
            return list(self.records)

    def wait_for_count(self, expected: int, timeout: float = 3.0) -> List[Dict[str, Any]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            recs = self.get_records()
            if len(recs) >= expected:
                return recs
            time.sleep(0.02)
        return self.get_records()


def _get_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestWebhookValidationAndHelpers(unittest.TestCase):
    def test_url_validation(self) -> None:
        self.assertEqual(validate_webhook_url(""), (True, ""))
        self.assertEqual(
            validate_webhook_url("http://homeassistant.local:8123/api/webhook/alpine_studio"),
            (True, ""),
        )
        self.assertEqual(
            validate_webhook_url("https://192.168.1.50:8123/api/webhook/abc?foo=bar"),
            (True, ""),
        )

        for bad in (
            "file:///etc/passwd",
            "ftp://example.com/hook",
            "homeassistant.local:8123/api/webhook/x",
            "http:///missing-host",
            "http://example.com/has space",
            "http://example.com/crlf\r\ninjection",
            "http://example.com:notaport/hook",
        ):
            ok, err = validate_webhook_url(bad)
            self.assertFalse(ok, f"Expected URL to fail validation: {bad!r}")
            self.assertTrue(bool(err))

    def test_custom_headers_validation(self) -> None:
        ok, hdrs, err = parse_custom_headers("X-Studio: Alpine\r\n\r\nX-Room: Booth-1")
        self.assertTrue(ok, err)
        self.assertEqual(hdrs, {"X-Studio": "Alpine", "X-Room": "Booth-1"})

        ok2, _h2, _e2 = parse_custom_headers("NoColonHere")
        self.assertFalse(ok2)

        ok3, _h3, _e3 = parse_custom_headers("Bad Header Name: value")
        self.assertFalse(ok3)

        ok4, _h4, _e4 = parse_custom_headers("X-Test: val\x00Injected")
        self.assertFalse(ok4)

        ok5, _h5, _e5 = parse_custom_headers("X-Test: val\tmore")
        self.assertFalse(ok5)

    def test_redact_webhook_url(self) -> None:
        self.assertEqual(
            redact_webhook_url("http://ha.local:8123/api/webhook/my_secret_id"),
            "http://ha.local:8123/api/webhook/****",
        )
        self.assertEqual(
            redact_webhook_url("https://ha.local/api/webhook/secret123?token=xyz"),
            "https://ha.local/api/webhook/****?****",
        )
        self.assertEqual(redact_webhook_url(""), "")

    def test_payload_states(self) -> None:
        p_start = build_webhook_payload(
            WEBHOOK_EVENT_RECORD_START,
            project="Demo",
            filename="Demo_Take001.wav",
            studio_mode=True,
            hostname="studio-box",
        )
        self.assertEqual(p_start["event"], "recording_started")
        self.assertEqual(p_start["state"], "recording")
        self.assertTrue(p_start["on_air"])
        self.assertTrue(p_start["recording_active"])
        self.assertFalse(p_start["paused"])
        self.assertEqual(p_start["project"], "Demo")
        self.assertEqual(p_start["filename"], "Demo_Take001.wav")
        self.assertTrue(p_start["studio_mode"])
        self.assertEqual(p_start["hostname"], "studio-box")
        self.assertFalse(p_start["test"])
        self.assertTrue(bool(p_start["timestamp"]))

        p_pause = build_webhook_payload(WEBHOOK_EVENT_RECORD_PAUSE, auto_paused=True)
        self.assertEqual(p_pause["state"], "paused")
        self.assertTrue(p_pause["on_air"])
        self.assertFalse(p_pause["recording_active"])
        self.assertTrue(p_pause["paused"])
        self.assertTrue(p_pause["auto_paused"])

        p_stop = build_webhook_payload(WEBHOOK_EVENT_RECORD_STOP, is_test=True)
        self.assertEqual(p_stop["state"], "idle")
        self.assertFalse(p_stop["on_air"])
        self.assertFalse(p_stop["recording_active"])
        self.assertFalse(p_stop["paused"])
        self.assertTrue(p_stop["test"])

    def test_config_validate_requires_url_when_enabled(self) -> None:
        cfg_disabled = WebhookConfig(enabled=False, url="")
        self.assertEqual(cfg_disabled.validate(require_url_if_enabled=True), (True, ""))

        cfg_enabled_empty = WebhookConfig(enabled=True, url="")
        ok, err = cfg_enabled_empty.validate(require_url_if_enabled=True)
        self.assertFalse(ok)
        self.assertIn("URL", err)

        cfg_enabled_override = WebhookConfig(
            enabled=True, on_record_start_url="http://127.0.0.1:8123/api/webhook/start"
        )
        self.assertEqual(cfg_enabled_override.validate(require_url_if_enabled=True), (True, ""))

        cfg_bad_crlf_auth = WebhookConfig(
            enabled=True,
            url="http://127.0.0.1:8123/hook",
            auth_header="Bearer abc\r\nX-Evil: 1",
        )
        self.assertFalse(cfg_bad_crlf_auth.validate(require_url_if_enabled=True)[0])


class TestWebhookManagerIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_proxy_env = {
            k: os.environ.get(k)
            for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY")
        }
        os.environ["no_proxy"] = "127.0.0.1,localhost"
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.cm = ConfigManager(
            storage_dir=str(self.base / "storage"),
            etc_config_dir=str(self.base / "etc"),
        )
        self.server = _CaptureHTTPServer(("127.0.0.1", 0))
        self.port = int(self.server.server_address[1])
        self.server_thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.server_thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.wm = WebhookManager(config_manager=self.cm)

    def tearDown(self) -> None:
        self.wm.shutdown(wait_timeout_sec=2.0)
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=2.0)
        self.tmpdir.cleanup()
        for k, v in self._saved_proxy_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_single_url_start_stop_and_edge_dedup(self) -> None:
        self.cm.settings.webhook_enabled = True
        self.cm.settings.webhook_url = f"{self.base_url}/api/webhook/alpine_studio"
        self.cm.settings.webhook_send_pause_events = False
        self.wm.reload_from_settings()

        # Idle repeated calls fire nothing
        self.assertIsNone(self.wm.update_recording_state(is_recording=False))

        # Start recording -> fires once; repeated calls deduplicated
        evt1 = self.wm.update_recording_state(
            is_recording=True,
            project_name="PodcastEp1",
            filename="PodcastEp1_Take001.wav",
            studio_mode=True,
        )
        self.assertEqual(evt1, WEBHOOK_EVENT_RECORD_START)
        self.assertIsNone(
            self.wm.update_recording_state(
                is_recording=True,
                project_name="PodcastEp1",
                filename="PodcastEp1_Take001.wav",
                studio_mode=True,
            )
        )

        # Pause/Resume suppressed when webhook_send_pause_events=False
        self.wm.update_recording_state(is_recording=True, is_paused=True)
        self.wm.update_recording_state(is_recording=True, is_paused=False)

        # Stop recording (empty filename should retain cached active filename)
        evt_stop = self.wm.update_recording_state(is_recording=False, filename="")
        self.assertEqual(evt_stop, WEBHOOK_EVENT_RECORD_STOP)

        recs = self.server.wait_for_count(2)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["method"], "POST")
        self.assertEqual(recs[0]["path"], "/api/webhook/alpine_studio")
        self.assertEqual(recs[0]["json"]["event"], "recording_started")
        self.assertTrue(recs[0]["json"]["on_air"])
        self.assertTrue(recs[0]["json"]["recording_active"])
        self.assertEqual(recs[0]["json"]["project"], "PodcastEp1")
        self.assertEqual(recs[0]["json"]["filename"], "PodcastEp1_Take001.wav")
        self.assertTrue(recs[0]["json"]["studio_mode"])

        self.assertEqual(recs[1]["json"]["event"], "recording_stopped")
        self.assertFalse(recs[1]["json"]["on_air"])
        self.assertEqual(recs[1]["json"]["state"], "idle")
        self.assertEqual(recs[1]["json"]["project"], "PodcastEp1")
        self.assertEqual(recs[1]["json"]["filename"], "PodcastEp1_Take001.wav")

    def test_per_event_overrides_and_pause_resume_enabled(self) -> None:
        self.cm.settings.webhook_enabled = True
        self.cm.settings.webhook_url = f"{self.base_url}/default"
        self.cm.settings.webhook_on_record_start_url = f"{self.base_url}/start"
        self.cm.settings.webhook_on_record_pause_url = f"{self.base_url}/pause"
        self.cm.settings.webhook_on_record_resume_url = f"{self.base_url}/resume"
        self.cm.settings.webhook_on_record_stop_url = f"{self.base_url}/stop"
        self.cm.settings.webhook_send_pause_events = True
        self.wm.reload_from_settings()

        self.wm.update_recording_state(is_recording=True, project_name="P", filename="f.wav")
        self.wm.update_recording_state(is_recording=True, is_paused=True, is_auto_paused=True)
        self.wm.update_recording_state(is_recording=True, is_paused=False)
        self.wm.update_recording_state(is_recording=False)

        recs = self.server.wait_for_count(4)
        self.assertEqual(
            [(r["path"], r["json"]["event"]) for r in recs],
            [
                ("/start", WEBHOOK_EVENT_RECORD_START),
                ("/pause", WEBHOOK_EVENT_RECORD_PAUSE),
                ("/resume", WEBHOOK_EVENT_RECORD_RESUME),
                ("/stop", WEBHOOK_EVENT_RECORD_STOP),
            ],
        )
        self.assertTrue(recs[1]["json"]["paused"])
        self.assertTrue(recs[1]["json"]["auto_paused"])
        self.assertTrue(recs[1]["json"]["on_air"])
        self.assertFalse(recs[1]["json"]["recording_active"])

    def test_stop_delay_cancellation_and_expiry(self) -> None:
        self.cm.settings.webhook_enabled = True
        self.cm.settings.webhook_url = f"{self.base_url}/hook"
        self.cm.settings.webhook_stop_delay_sec = 0.25
        self.wm.reload_from_settings()

        # Start -> Stop -> Restart before 0.25s delay cancels the stop webhook
        self.wm.update_recording_state(is_recording=True, project_name="Take", filename="a.wav")
        self.wm.update_recording_state(is_recording=False)
        time.sleep(0.08)
        self.wm.update_recording_state(is_recording=True, project_name="Take", filename="b.wav")
        time.sleep(0.32)

        recs = self.server.wait_for_count(2)
        events = [r["json"]["event"] for r in recs]
        self.assertEqual(events, ["recording_started", "recording_started"])

        # Stop and let delay expire -> delivers recording_stopped
        self.wm.update_recording_state(is_recording=False)
        recs = self.server.wait_for_count(3, timeout=2.0)
        self.assertEqual(len(recs), 3)
        self.assertEqual(recs[2]["json"]["event"], "recording_stopped")
        self.assertEqual(recs[2]["json"]["filename"], "b.wav")

    def test_shutdown_flushes_active_and_pending_stop(self) -> None:
        self.cm.settings.webhook_enabled = True
        self.cm.settings.webhook_url = f"{self.base_url}/hook"
        self.cm.settings.webhook_stop_delay_sec = 10.0
        self.wm.reload_from_settings()

        self.wm.update_recording_state(is_recording=True, project_name="Live", filename="live.wav")
        self.server.wait_for_count(1)
        # Stop schedules a 10s delayed stop; shutdown must flush immediately
        self.wm.update_recording_state(is_recording=False)
        self.wm.shutdown(wait_timeout_sec=2.0)

        recs = self.server.wait_for_count(2, timeout=1.5)
        self.assertEqual([r["json"]["event"] for r in recs], ["recording_started", "recording_stopped"])

        # Also test shutdown directly while still recording
        wm2 = WebhookManager(config_manager=self.cm)
        self.server.clear()
        wm2.update_recording_state(is_recording=True, project_name="Mid", filename="mid.wav")
        self.server.wait_for_count(1)
        wm2.shutdown(wait_timeout_sec=2.0)
        recs2 = self.server.wait_for_count(2, timeout=1.5)
        self.assertEqual([r["json"]["event"] for r in recs2], ["recording_started", "recording_stopped"])

    def test_get_put_and_headers(self) -> None:
        cfg_get = WebhookConfig(
            enabled=True,
            url=f"{self.base_url}/api/relay?turn=on",
            method="GET",
            auth_header="Bearer secret-token",
            custom_headers="X-Studio: Alpine\nX-Zone: Booth",
        )
        res_get = self.wm.test_webhook(event=WEBHOOK_EVENT_RECORD_START, config_override=cfg_get)
        self.assertTrue(res_get.ok, res_get.error)
        recs = self.server.get_records()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["method"], "GET")
        self.assertEqual(recs[0]["path"], "/api/relay?turn=on")
        self.assertEqual(recs[0]["raw_body"], b"")
        self.assertEqual(recs[0]["headers"]["authorization"], "Bearer secret-token")
        self.assertEqual(recs[0]["headers"]["x-studio"], "Alpine")
        self.assertEqual(recs[0]["headers"]["x-zone"], "Booth")

        self.server.clear()
        cfg_put = WebhookConfig(
            enabled=True,
            url=f"{self.base_url}/api/webhook/put_test",
            method="PUT",
        )
        res_put = self.wm.test_webhook(event=WEBHOOK_EVENT_RECORD_STOP, config_override=cfg_put)
        self.assertTrue(res_put.ok, res_put.error)
        recs_put = self.server.get_records()
        self.assertEqual(recs_put[0]["method"], "PUT")
        self.assertTrue(recs_put[0]["json"]["test"])
        self.assertEqual(recs_put[0]["json"]["event"], "recording_stopped")

    def test_failure_resilience_http_500_and_unreachable_port(self) -> None:
        self.server.next_status_code = 500
        self.server.reset_status_after_one = True

        self.cm.settings.webhook_enabled = True
        self.cm.settings.webhook_url = f"{self.base_url}/hook"
        self.wm.reload_from_settings()

        # First call returns HTTP 500 -> recorded as failed, worker stays alive
        self.wm.update_recording_state(is_recording=True, project_name="P", filename="1.wav")
        self.server.wait_for_count(1)
        # Wait briefly for worker to record _last_delivery
        deadline = time.monotonic() + 2.0
        last = None
        while time.monotonic() < deadline:
            last = self.wm.get_last_delivery_dict()
            if last is not None:
                break
            time.sleep(0.02)
        self.assertIsNotNone(last)
        assert last is not None
        self.assertFalse(last["ok"])
        self.assertEqual(last["status_code"], 500)

        # Second call succeeds -> HTTP 200
        self.wm.update_recording_state(is_recording=False)
        self.server.wait_for_count(2)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            last = self.wm.get_last_delivery_dict()
            if last is not None and last["event"] == "recording_stopped":
                break
            time.sleep(0.02)
        assert last is not None
        self.assertTrue(last["ok"])
        self.assertEqual(last["status_code"], 200)

        # Unreachable port does not raise
        closed_port = _get_unused_port()
        cfg_bad = WebhookConfig(
            enabled=True,
            url=f"http://127.0.0.1:{closed_port}/unreachable",
            timeout_sec=1.0,
        )
        res_bad = self.wm.test_webhook(event=WEBHOOK_EVENT_RECORD_START, config_override=cfg_bad)
        self.assertFalse(res_bad.ok)
        self.assertTrue(bool(res_bad.error))

    def test_config_manager_roundtrip_persistence(self) -> None:
        cfg = WebhookConfig(
            enabled=True,
            url="http://ha.local:8123/api/webhook/default_id",
            on_record_start_url="http://ha.local:8123/api/webhook/start_id",
            on_record_pause_url="http://ha.local:8123/api/webhook/pause_id",
            on_record_resume_url="http://ha.local:8123/api/webhook/resume_id",
            on_record_stop_url="http://ha.local:8123/api/webhook/stop_id",
            send_pause_events=True,
            method="PUT",
            auth_header="Bearer test123",
            custom_headers="X-Env: Studio",
            timeout_sec=8.5,
            verify_ssl=False,
            stop_delay_sec=3.0,
        )
        cfg.apply_to_settings(self.cm.settings)
        self.cm.save(commit_lbu=False)

        cm2 = ConfigManager(
            storage_dir=str(self.base / "storage"),
            etc_config_dir=str(self.base / "etc"),
        )
        loaded = WebhookConfig.from_settings(cm2.settings)
        self.assertEqual(loaded, cfg)


class TestRemoteProducerWebhookTemplate(unittest.TestCase):
    def test_remote_producer_contains_webhook_ui_and_escaped_jinja(self) -> None:
        src_path = Path(__file__).resolve().parent.parent / "app" / "remote_producer.py"
        text = src_path.read_text(encoding="utf-8")
        for needle in (
            "/api/admin/settings/webhooks",
            "/api/admin/settings/webhooks/test",
            'id="subtab-webhooks"',
            'id="settings-pane-webhooks"',
            'id="set-webhook-enabled"',
            'id="set-webhook-url"',
            'id="btn-test-webhook"',
            'id="btn-save-webhooks"',
            "{{{{ trigger.json.on_air == true }}}}",
            "{{{{ trigger.json.on_air == false }}}}",
        ):
            self.assertIn(needle, text, f"Missing expected marker in remote_producer.py: {needle}")


if __name__ == "__main__":
    unittest.main()
