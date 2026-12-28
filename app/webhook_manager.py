"""Outgoing HTTP Webhook automations for Home Assistant and smart home scenes.

Pure Python standard-library implementation so zero extra Alpine packages are required.
Triggers non-blocking HTTP requests on recording lifecycle transitions:
  - recording_started
  - recording_paused
  - recording_resumed
  - recording_stopped
"""

from __future__ import annotations

import datetime
import json
import logging
import queue
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

WEBHOOK_EVENT_RECORD_START = "recording_started"
WEBHOOK_EVENT_RECORD_PAUSE = "recording_paused"
WEBHOOK_EVENT_RECORD_RESUME = "recording_resumed"
WEBHOOK_EVENT_RECORD_STOP = "recording_stopped"

VALID_WEBHOOK_EVENTS: tuple[str, ...] = (
    WEBHOOK_EVENT_RECORD_START,
    WEBHOOK_EVENT_RECORD_PAUSE,
    WEBHOOK_EVENT_RECORD_RESUME,
    WEBHOOK_EVENT_RECORD_STOP,
)

VALID_WEBHOOK_METHODS: tuple[str, ...] = ("POST", "PUT", "GET")

MIN_WEBHOOK_TIMEOUT_SEC: float = 1.0
MAX_WEBHOOK_TIMEOUT_SEC: float = 30.0
MIN_WEBHOOK_STOP_DELAY_SEC: float = 0.0
MAX_WEBHOOK_STOP_DELAY_SEC: float = 60.0

_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def validate_webhook_url(url: str) -> Tuple[bool, str]:
    """Validate an HTTP/HTTPS webhook URL. Empty string is allowed."""
    raw = str(url or "").strip()
    if not raw:
        return (True, "")
    if _CONTROL_CHAR_RE.search(raw):
        return (False, "Webhook URL cannot contain control characters or newlines.")
    if any(ch.isspace() for ch in raw):
        return (False, "Webhook URL cannot contain spaces.")
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError as exc:
        return (False, f"Invalid webhook URL: {exc}")
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return (False, "Webhook URL must start with http:// or https://.")
    if not parsed.hostname:
        return (False, "Webhook URL must include a valid hostname or IP address.")
    try:
        _ = parsed.port
    except ValueError:
        return (False, "Webhook URL contains an invalid port number.")
    return (True, "")


def parse_custom_headers(raw: str) -> Tuple[bool, Dict[str, str], str]:
    """Parse newline-separated 'Header-Name: value' entries into a dictionary."""
    headers: Dict[str, str] = {}
    text = str(raw or "")
    if not text.strip():
        return (True, headers, "")
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if ":" not in stripped:
            return (False, {}, f"Custom header line {idx} must be in 'Name: Value' format.")
        name, val = stripped.split(":", 1)
        name = name.strip()
        val = val.strip()
        if not name or not _HEADER_NAME_RE.match(name):
            return (False, {}, f"Invalid custom header name on line {idx}: '{name}'.")
        if _CONTROL_CHAR_RE.search(val):
            return (False, {}, f"Invalid control character in header '{name}' on line {idx}.")
        headers[name] = val
    return (True, headers, "")


def redact_webhook_url(url: str) -> str:
    """Redact secret webhook path tokens and query strings for safe logging."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urllib.parse.urlsplit(raw)
        if not parsed.scheme or not parsed.netloc:
            return "****"
        path = parsed.path or ""
        if path and path != "/":
            parts = path.split("/")
            # Mask the last non-empty path segment (typically a Home Assistant webhook ID)
            for i in range(len(parts) - 1, -1, -1):
                if parts[i]:
                    parts[i] = "****"
                    break
            redacted_path = "/".join(parts)
        else:
            redacted_path = path
        suffix = "?****" if parsed.query else ""
        return f"{parsed.scheme}://{parsed.netloc}{redacted_path}{suffix}"
    except Exception:
        return "****"


def build_webhook_payload(
    event: str,
    *,
    project: str = "",
    filename: str = "",
    studio_mode: bool = False,
    auto_paused: bool = False,
    is_test: bool = False,
    hostname: Optional[str] = None,
    dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """Build the standardized JSON payload sent to Home Assistant / webhook endpoints."""
    evt = str(event or WEBHOOK_EVENT_RECORD_START).strip()
    if evt in (WEBHOOK_EVENT_RECORD_START, WEBHOOK_EVENT_RECORD_RESUME):
        state = "recording"
    elif evt == WEBHOOK_EVENT_RECORD_PAUSE:
        state = "paused"
    else:
        state = "idle"

    if dt is None:
        dt = datetime.datetime.now().astimezone()
    elif dt.tzinfo is None:
        dt = dt.astimezone()

    host_val = hostname
    if host_val is None:
        try:
            host_val = socket.gethostname()
        except Exception:
            host_val = ""

    return {
        "event": evt,
        "state": state,
        "on_air": state in ("recording", "paused"),
        "recording_active": state == "recording",
        "paused": state == "paused",
        "auto_paused": bool(auto_paused),
        "project": str(project or ""),
        "filename": str(filename or ""),
        "studio_mode": bool(studio_mode),
        "hostname": str(host_val or ""),
        "timestamp": dt.isoformat(timespec="seconds"),
        "test": bool(is_test),
    }


@dataclass
class WebhookConfig:
    """Normalized configuration for outgoing HTTP webhook automations."""

    enabled: bool = False
    url: str = ""
    on_record_start_url: str = ""
    on_record_pause_url: str = ""
    on_record_resume_url: str = ""
    on_record_stop_url: str = ""
    send_pause_events: bool = False
    method: str = "POST"
    auth_header: str = ""
    custom_headers: str = ""
    timeout_sec: float = 5.0
    verify_ssl: bool = True
    stop_delay_sec: float = 0.0

    @classmethod
    def from_settings(cls, settings: Any) -> "WebhookConfig":
        method = str(getattr(settings, "webhook_method", "POST") or "POST").strip().upper()
        try:
            timeout_val = float(getattr(settings, "webhook_timeout_sec", 5.0))
        except (TypeError, ValueError):
            timeout_val = 5.0
        try:
            delay_val = float(getattr(settings, "webhook_stop_delay_sec", 0.0))
        except (TypeError, ValueError):
            delay_val = 0.0
        return cls(
            enabled=bool(getattr(settings, "webhook_enabled", False)),
            url=str(getattr(settings, "webhook_url", "") or "").strip(),
            on_record_start_url=str(getattr(settings, "webhook_on_record_start_url", "") or "").strip(),
            on_record_pause_url=str(getattr(settings, "webhook_on_record_pause_url", "") or "").strip(),
            on_record_resume_url=str(getattr(settings, "webhook_on_record_resume_url", "") or "").strip(),
            on_record_stop_url=str(getattr(settings, "webhook_on_record_stop_url", "") or "").strip(),
            send_pause_events=bool(getattr(settings, "webhook_send_pause_events", False)),
            method=method or "POST",
            auth_header=str(getattr(settings, "webhook_auth_header", "") or "").strip(),
            custom_headers=str(getattr(settings, "webhook_custom_headers", "") or ""),
            timeout_sec=timeout_val,
            verify_ssl=bool(getattr(settings, "webhook_verify_ssl", True)),
            stop_delay_sec=delay_val,
        )

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        base: Optional["WebhookConfig"] = None,
    ) -> "WebhookConfig":
        ref = base if base is not None else cls()

        def _get(key_prefixed: str, key_short: str, default: Any) -> Any:
            if key_prefixed in data:
                return data[key_prefixed]
            if key_short in data:
                return data[key_short]
            return default

        raw_timeout = _get("webhook_timeout_sec", "timeout_sec", ref.timeout_sec)
        try:
            timeout_val = float(raw_timeout)
        except (TypeError, ValueError):
            timeout_val = -1.0

        raw_delay = _get("webhook_stop_delay_sec", "stop_delay_sec", ref.stop_delay_sec)
        try:
            delay_val = float(raw_delay)
        except (TypeError, ValueError):
            delay_val = -1.0

        method_val = str(_get("webhook_method", "method", ref.method) or "POST").strip().upper()
        return cls(
            enabled=bool(_get("webhook_enabled", "enabled", ref.enabled)),
            url=str(_get("webhook_url", "url", ref.url) or "").strip(),
            on_record_start_url=str(
                _get("webhook_on_record_start_url", "on_record_start_url", ref.on_record_start_url) or ""
            ).strip(),
            on_record_pause_url=str(
                _get("webhook_on_record_pause_url", "on_record_pause_url", ref.on_record_pause_url) or ""
            ).strip(),
            on_record_resume_url=str(
                _get("webhook_on_record_resume_url", "on_record_resume_url", ref.on_record_resume_url) or ""
            ).strip(),
            on_record_stop_url=str(
                _get("webhook_on_record_stop_url", "on_record_stop_url", ref.on_record_stop_url) or ""
            ).strip(),
            send_pause_events=bool(
                _get("webhook_send_pause_events", "send_pause_events", ref.send_pause_events)
            ),
            method=method_val,
            auth_header=str(_get("webhook_auth_header", "auth_header", ref.auth_header) or "").strip(),
            custom_headers=str(
                _get("webhook_custom_headers", "custom_headers", ref.custom_headers) or ""
            ),
            timeout_sec=timeout_val,
            verify_ssl=bool(_get("webhook_verify_ssl", "verify_ssl", ref.verify_ssl)),
            stop_delay_sec=delay_val,
        )

    def apply_to_settings(self, settings: Any) -> None:
        settings.webhook_enabled = bool(self.enabled)
        settings.webhook_url = str(self.url or "").strip()
        settings.webhook_on_record_start_url = str(self.on_record_start_url or "").strip()
        settings.webhook_on_record_pause_url = str(self.on_record_pause_url or "").strip()
        settings.webhook_on_record_resume_url = str(self.on_record_resume_url or "").strip()
        settings.webhook_on_record_stop_url = str(self.on_record_stop_url or "").strip()
        settings.webhook_send_pause_events = bool(self.send_pause_events)
        settings.webhook_method = str(self.method or "POST").strip().upper()
        settings.webhook_auth_header = str(self.auth_header or "").strip()
        settings.webhook_custom_headers = str(self.custom_headers or "")
        settings.webhook_timeout_sec = float(self.timeout_sec)
        settings.webhook_verify_ssl = bool(self.verify_ssl)
        settings.webhook_stop_delay_sec = float(self.stop_delay_sec)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "webhook_enabled": bool(self.enabled),
            "webhook_url": str(self.url or ""),
            "webhook_on_record_start_url": str(self.on_record_start_url or ""),
            "webhook_on_record_pause_url": str(self.on_record_pause_url or ""),
            "webhook_on_record_resume_url": str(self.on_record_resume_url or ""),
            "webhook_on_record_stop_url": str(self.on_record_stop_url or ""),
            "webhook_send_pause_events": bool(self.send_pause_events),
            "webhook_method": str(self.method or "POST").upper(),
            "webhook_auth_header": str(self.auth_header or ""),
            "webhook_custom_headers": str(self.custom_headers or ""),
            "webhook_timeout_sec": float(self.timeout_sec),
            "webhook_verify_ssl": bool(self.verify_ssl),
            "webhook_stop_delay_sec": float(self.stop_delay_sec),
        }

    def resolve_url_for_event(self, event: str, *, ignore_pause_toggle: bool = False) -> str:
        """Resolve the destination URL for the given recording lifecycle event."""
        evt = str(event or "").strip()
        if evt in (WEBHOOK_EVENT_RECORD_PAUSE, WEBHOOK_EVENT_RECORD_RESUME):
            if not self.send_pause_events and not ignore_pause_toggle:
                return ""
        overrides = {
            WEBHOOK_EVENT_RECORD_START: self.on_record_start_url,
            WEBHOOK_EVENT_RECORD_PAUSE: self.on_record_pause_url,
            WEBHOOK_EVENT_RECORD_RESUME: self.on_record_resume_url,
            WEBHOOK_EVENT_RECORD_STOP: self.on_record_stop_url,
        }
        specific = str(overrides.get(evt, "") or "").strip()
        if specific:
            return specific
        return str(self.url or "").strip()

    def validate(self, *, require_url_if_enabled: bool = True) -> Tuple[bool, str]:
        """Validate all webhook fields. Returns (True, '') or (False, error_message)."""
        url_fields = (
            ("Default Webhook URL", self.url),
            ("Recording Started URL", self.on_record_start_url),
            ("Recording Paused URL", self.on_record_pause_url),
            ("Recording Resumed URL", self.on_record_resume_url),
            ("Recording Stopped URL", self.on_record_stop_url),
        )
        for label, value in url_fields:
            ok, err = validate_webhook_url(value)
            if not ok:
                return (False, f"{label}: {err}")

        method = str(self.method or "").strip().upper()
        if method not in VALID_WEBHOOK_METHODS:
            return (
                False,
                f"HTTP method must be one of {', '.join(VALID_WEBHOOK_METHODS)}.",
            )

        if not (MIN_WEBHOOK_TIMEOUT_SEC <= float(self.timeout_sec) <= MAX_WEBHOOK_TIMEOUT_SEC):
            return (
                False,
                f"Webhook timeout must be between {MIN_WEBHOOK_TIMEOUT_SEC:g} and {MAX_WEBHOOK_TIMEOUT_SEC:g} seconds.",
            )

        if not (MIN_WEBHOOK_STOP_DELAY_SEC <= float(self.stop_delay_sec) <= MAX_WEBHOOK_STOP_DELAY_SEC):
            return (
                False,
                f"Stop delay must be between {MIN_WEBHOOK_STOP_DELAY_SEC:g} and {MAX_WEBHOOK_STOP_DELAY_SEC:g} seconds.",
            )

        if "\r" in self.auth_header or "\n" in self.auth_header or "\x00" in self.auth_header:
            return (False, "Authorization header cannot contain newlines or control characters.")

        ok_hdr, _hdrs, hdr_err = parse_custom_headers(self.custom_headers)
        if not ok_hdr:
            return (False, hdr_err)

        if require_url_if_enabled and self.enabled:
            has_any_url = any(str(v or "").strip() for _lbl, v in url_fields)
            if not has_any_url:
                return (
                    False,
                    "Enter a Default Webhook URL or at least one per-event URL before enabling webhooks.",
                )

        return (True, "")


@dataclass
class WebhookDeliveryResult:
    """Outcome metadata for a single webhook delivery attempt."""

    event: str
    url_redacted: str
    method: str
    ok: bool
    status_code: Optional[int] = None
    error: str = ""
    duration_ms: int = 0
    timestamp: str = ""
    is_test: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event,
            "url_redacted": self.url_redacted,
            "method": self.method,
            "ok": bool(self.ok),
            "status_code": self.status_code,
            "error": self.error,
            "duration_ms": int(self.duration_ms),
            "timestamp": self.timestamp,
            "is_test": bool(self.is_test),
            "summary": self.format_summary(),
        }

    def format_summary(self) -> str:
        prefix = "[TEST] " if self.is_test else ""
        if self.ok:
            code_txt = f"HTTP {self.status_code}" if self.status_code is not None else "OK"
            return f"{prefix}{self.event} → {code_txt} ({self.duration_ms} ms) @ {self.timestamp}"
        detail = self.error or (
            f"HTTP {self.status_code}" if self.status_code is not None else "Failed"
        )
        return f"{prefix}{self.event} failed: {detail} ({self.duration_ms} ms) @ {self.timestamp}"


@dataclass
class _QueuedWebhookJob:
    config: WebhookConfig
    event: str
    project: str
    filename: str
    studio_mode: bool
    auto_paused: bool
    is_test: bool = False


class WebhookManager:
    """Thread-safe, non-blocking outgoing HTTP webhook dispatcher with edge-triggered state tracking."""

    def __init__(self, config_manager: Any) -> None:
        self.config_manager = config_manager
        self._lock = threading.RLock()
        self._config: WebhookConfig = WebhookConfig.from_settings(config_manager.settings)
        self._last_state: str = "idle"  # 'idle', 'recording', 'paused'
        self._active_project: str = ""
        self._active_filename: str = ""
        self._active_studio_mode: bool = False
        self._stop_timer: Optional[threading.Timer] = None
        self._stop_timer_gen: int = 0
        self._pending_stop_args: Optional[Dict[str, Any]] = None
        self._queue: "queue.Queue[Optional[_QueuedWebhookJob]]" = queue.Queue(maxsize=64)
        self._worker_thread: Optional[threading.Thread] = None
        self._last_delivery: Optional[WebhookDeliveryResult] = None
        self._shutting_down: bool = False

    def reload_from_settings(self) -> None:
        """Reload webhook settings from ConfigManager."""
        with self._lock:
            self._config = WebhookConfig.from_settings(self.config_manager.settings)

    def get_config(self) -> WebhookConfig:
        """Return a copy of the currently loaded WebhookConfig."""
        with self._lock:
            return WebhookConfig(**self._config.__dict__)

    def get_last_delivery_dict(self) -> Optional[Dict[str, Any]]:
        """Return serialized metadata for the most recent webhook delivery attempt, if any."""
        with self._lock:
            return self._last_delivery.to_dict() if self._last_delivery is not None else None

    def _ensure_worker_started_locked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="WebhookWorker",
        )
        self._worker_thread.start()

    def _enqueue_job_locked(self, job: _QueuedWebhookJob) -> None:
        self._ensure_worker_started_locked()
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            # Drop oldest pending job so latest state transition is always delivered
            try:
                _ = self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                pass

    def _cancel_stop_timer_locked(self) -> Optional[Dict[str, Any]]:
        timer = self._stop_timer
        pending = self._pending_stop_args
        self._stop_timer = None
        self._pending_stop_args = None
        self._stop_timer_gen += 1
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass
        return pending

    def _on_delayed_stop_timer(self, gen: int) -> None:
        with self._lock:
            if self._shutting_down or gen != self._stop_timer_gen:
                return
            pending = self._pending_stop_args
            self._stop_timer = None
            self._pending_stop_args = None
            if pending is None:
                return
            cfg = WebhookConfig(**self._config.__dict__)
            if not cfg.enabled:
                return
            if not cfg.resolve_url_for_event(WEBHOOK_EVENT_RECORD_STOP):
                return
            job = _QueuedWebhookJob(
                config=cfg,
                event=WEBHOOK_EVENT_RECORD_STOP,
                project=pending["project"],
                filename=pending["filename"],
                studio_mode=pending["studio_mode"],
                auto_paused=pending["auto_paused"],
                is_test=False,
            )
            self._enqueue_job_locked(job)

    def update_recording_state(
        self,
        *,
        is_recording: bool,
        is_paused: bool = False,
        is_auto_paused: bool = False,
        project_name: str = "",
        filename: str = "",
        studio_mode: bool = False,
    ) -> Optional[str]:
        """Update live recording state and fire an edge-triggered webhook on transitions."""
        new_state = "idle" if not is_recording else ("paused" if is_paused else "recording")

        with self._lock:
            if self._shutting_down:
                return None

            if is_recording:
                if project_name:
                    self._active_project = str(project_name)
                if filename:
                    self._active_filename = str(filename)
                self._active_studio_mode = bool(studio_mode)

            if new_state == self._last_state:
                return None

            prev_state = self._last_state
            self._last_state = new_state

            eff_project = str(project_name or self._active_project or "")
            eff_filename = str(filename or self._active_filename or "")
            eff_studio = bool(studio_mode if is_recording else self._active_studio_mode)

            event: Optional[str] = None
            if prev_state == "idle" and new_state == "recording":
                self._cancel_stop_timer_locked()
                event = WEBHOOK_EVENT_RECORD_START
            elif prev_state == "idle" and new_state == "paused":
                self._cancel_stop_timer_locked()
                event = WEBHOOK_EVENT_RECORD_PAUSE
            elif prev_state == "recording" and new_state == "paused":
                event = WEBHOOK_EVENT_RECORD_PAUSE
            elif prev_state == "paused" and new_state == "recording":
                event = WEBHOOK_EVENT_RECORD_RESUME
            elif prev_state in ("recording", "paused") and new_state == "idle":
                event = WEBHOOK_EVENT_RECORD_STOP
                self._active_filename = ""

            if event is None:
                return None

            cfg = WebhookConfig(**self._config.__dict__)
            if cfg.enabled and cfg.resolve_url_for_event(event):
                if event == WEBHOOK_EVENT_RECORD_STOP and cfg.stop_delay_sec > 0.0:
                    self._cancel_stop_timer_locked()
                    gen = self._stop_timer_gen
                    self._pending_stop_args = {
                        "project": eff_project,
                        "filename": eff_filename,
                        "studio_mode": eff_studio,
                        "auto_paused": bool(is_auto_paused),
                    }
                    timer = threading.Timer(
                        float(cfg.stop_delay_sec),
                        self._on_delayed_stop_timer,
                        args=(gen,),
                    )
                    timer.daemon = True
                    self._stop_timer = timer
                    timer.start()
                else:
                    job = _QueuedWebhookJob(
                        config=cfg,
                        event=event,
                        project=eff_project,
                        filename=eff_filename,
                        studio_mode=eff_studio,
                        auto_paused=bool(is_auto_paused),
                        is_test=False,
                    )
                    self._enqueue_job_locked(job)

            return event

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                break
            try:
                self.send_webhook_now(
                    job.config,
                    job.event,
                    project=job.project,
                    filename=job.filename,
                    studio_mode=job.studio_mode,
                    auto_paused=job.auto_paused,
                    is_test=job.is_test,
                )
            except Exception as exc:
                logger.warning("Webhook worker error for %s: %s", job.event, exc)
            finally:
                self._queue.task_done()

    def send_webhook_now(
        self,
        config: WebhookConfig,
        event: str,
        *,
        project: str = "",
        filename: str = "",
        studio_mode: bool = False,
        auto_paused: bool = False,
        is_test: bool = False,
        ignore_pause_toggle: bool = False,
    ) -> WebhookDeliveryResult:
        """Synchronously send a single HTTP webhook request and record the delivery result."""
        now_dt = datetime.datetime.now().astimezone()
        ts_short = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        method = str(config.method or "POST").strip().upper()
        if method not in VALID_WEBHOOK_METHODS:
            method = "POST"

        target_url = config.resolve_url_for_event(
            event, ignore_pause_toggle=ignore_pause_toggle
        )
        redacted = redact_webhook_url(target_url)

        if not target_url:
            result = WebhookDeliveryResult(
                event=event,
                url_redacted="",
                method=method,
                ok=False,
                error="No webhook URL configured for this event.",
                timestamp=ts_short,
                is_test=is_test,
            )
            with self._lock:
                self._last_delivery = result
            return result

        url_ok, url_err = validate_webhook_url(target_url)
        if not url_ok:
            result = WebhookDeliveryResult(
                event=event,
                url_redacted=redacted,
                method=method,
                ok=False,
                error=url_err,
                timestamp=ts_short,
                is_test=is_test,
            )
            with self._lock:
                self._last_delivery = result
            return result

        hdr_ok, extra_headers, hdr_err = parse_custom_headers(config.custom_headers)
        if not hdr_ok:
            result = WebhookDeliveryResult(
                event=event,
                url_redacted=redacted,
                method=method,
                ok=False,
                error=hdr_err,
                timestamp=ts_short,
                is_test=is_test,
            )
            with self._lock:
                self._last_delivery = result
            return result

        headers: Dict[str, str] = {"User-Agent": "Alpine-Recording-Station/1.0"}
        headers.update(extra_headers)
        auth_val = str(config.auth_header or "").strip()
        if auth_val:
            if "\r" in auth_val or "\n" in auth_val or "\x00" in auth_val:
                result = WebhookDeliveryResult(
                    event=event,
                    url_redacted=redacted,
                    method=method,
                    ok=False,
                    error="Authorization header cannot contain newlines or control characters.",
                    timestamp=ts_short,
                    is_test=is_test,
                )
                with self._lock:
                    self._last_delivery = result
                return result
            headers["Authorization"] = auth_val

        body_bytes: Optional[bytes] = None
        if method in ("POST", "PUT"):
            payload = build_webhook_payload(
                event,
                project=project,
                filename=filename,
                studio_mode=studio_mode,
                auto_paused=auto_paused,
                is_test=is_test,
                dt=now_dt,
            )
            body_bytes = json.dumps(payload).encode("utf-8")
            if not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json; charset=utf-8"

        ssl_ctx: Optional[ssl.SSLContext] = None
        if target_url.lower().startswith("https://"):
            if config.verify_ssl:
                ssl_ctx = ssl.create_default_context()
            else:
                ssl_ctx = ssl.create_default_context()
                ssl_ctx.check_hostname = False
                ssl_ctx.verify_mode = ssl.CERT_NONE

        timeout_sec = max(
            MIN_WEBHOOK_TIMEOUT_SEC,
            min(MAX_WEBHOOK_TIMEOUT_SEC, float(config.timeout_sec or 5.0)),
        )

        req = urllib.request.Request(
            target_url,
            data=body_bytes,
            headers=headers,
            method=method,
        )

        t0 = time.monotonic()
        status_code: Optional[int] = None
        ok = False
        err_msg = ""

        try:
            with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_ctx) as resp:
                status_code = int(getattr(resp, "status", 200))
                try:
                    resp.read(4096)
                except Exception:
                    pass
                ok = 200 <= status_code < 300
                if not ok:
                    err_msg = f"Unexpected HTTP status {status_code}."
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            ok = 200 <= status_code < 300
            if not ok:
                err_msg = f"HTTP {status_code}: {exc.reason}"
            try:
                exc.read(4096)
                exc.close()
            except Exception:
                pass
        except urllib.error.URLError as exc:
            err_msg = f"Connection failed: {exc.reason}"
        except TimeoutError:
            err_msg = f"Request timed out after {timeout_sec:g}s."
        except (OSError, ValueError) as exc:
            err_msg = str(exc)

        duration_ms = max(0, int(round((time.monotonic() - t0) * 1000.0)))
        result = WebhookDeliveryResult(
            event=event,
            url_redacted=redacted,
            method=method,
            ok=ok,
            status_code=status_code,
            error=err_msg,
            duration_ms=duration_ms,
            timestamp=ts_short,
            is_test=is_test,
        )
        with self._lock:
            self._last_delivery = result

        if ok:
            logger.info(
                "Webhook %s (%s %s) delivered: HTTP %s (%d ms)",
                event,
                method,
                redacted,
                status_code,
                duration_ms,
            )
        else:
            logger.warning(
                "Webhook %s (%s %s) failed: %s (%d ms)",
                event,
                method,
                redacted,
                err_msg,
                duration_ms,
            )
        return result

    def test_webhook(
        self,
        event: str = WEBHOOK_EVENT_RECORD_START,
        config_override: Optional[WebhookConfig] = None,
        project_name: str = "",
    ) -> WebhookDeliveryResult:
        """Synchronously send a test webhook payload (test: true) for verification."""
        evt = str(event or WEBHOOK_EVENT_RECORD_START).strip()
        ts_short = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        cfg = config_override if config_override is not None else self.get_config()

        if evt not in VALID_WEBHOOK_EVENTS:
            return WebhookDeliveryResult(
                event=evt,
                url_redacted="",
                method=str(cfg.method or "POST").upper(),
                ok=False,
                error=f"Unsupported webhook event '{evt}'.",
                timestamp=ts_short,
                is_test=True,
            )

        ok_cfg, cfg_err = cfg.validate(require_url_if_enabled=False)
        if not ok_cfg:
            return WebhookDeliveryResult(
                event=evt,
                url_redacted=redact_webhook_url(cfg.resolve_url_for_event(evt, ignore_pause_toggle=True)),
                method=str(cfg.method or "POST").upper(),
                ok=False,
                error=cfg_err,
                timestamp=ts_short,
                is_test=True,
            )

        target_url = cfg.resolve_url_for_event(evt, ignore_pause_toggle=True)
        if not target_url:
            return WebhookDeliveryResult(
                event=evt,
                url_redacted="",
                method=str(cfg.method or "POST").upper(),
                ok=False,
                error="No webhook URL configured for this event.",
                timestamp=ts_short,
                is_test=True,
            )

        return self.send_webhook_now(
            cfg,
            evt,
            project=project_name or str(getattr(self.config_manager.settings, "project_name", "Session") or "Session"),
            filename="test_recording.wav",
            studio_mode=bool(getattr(self.config_manager.settings, "studio_mode", False)),
            auto_paused=False,
            is_test=True,
            ignore_pause_toggle=True,
        )

    def shutdown(self, wait_timeout_sec: float = 2.5) -> None:
        """Flush any active/pending recording_stopped webhook and cleanly stop the worker thread."""
        worker: Optional[threading.Thread] = None
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            pending_stop = self._cancel_stop_timer_locked()
            need_stop_flush = (self._last_state in ("recording", "paused")) or (pending_stop is not None)
            if need_stop_flush:
                cfg = WebhookConfig(**self._config.__dict__)
                if cfg.enabled and cfg.resolve_url_for_event(WEBHOOK_EVENT_RECORD_STOP):
                    if pending_stop is not None:
                        proj = pending_stop["project"]
                        fname = pending_stop["filename"]
                        smode = pending_stop["studio_mode"]
                        ap = pending_stop["auto_paused"]
                    else:
                        proj = self._active_project
                        fname = self._active_filename
                        smode = self._active_studio_mode
                        ap = False
                    job = _QueuedWebhookJob(
                        config=cfg,
                        event=WEBHOOK_EVENT_RECORD_STOP,
                        project=proj,
                        filename=fname,
                        studio_mode=smode,
                        auto_paused=ap,
                        is_test=False,
                    )
                    self._enqueue_job_locked(job)
                self._last_state = "idle"
                self._active_filename = ""

            worker = self._worker_thread
            if worker is not None and worker.is_alive():
                try:
                    self._queue.put(None, timeout=0.5)
                except queue.Full:
                    pass

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=max(0.1, float(wait_timeout_sec)))
