"""Settings and Samba Share Administration dialog."""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.audio_engine import AudioDeviceCapabilities, AudioEngine
from app.config_manager import (
    AUTO_PAUSE_SESSION_TIMEOUT_OPTIONS,
    CLOCK_DATE_FORMAT_OPTIONS,
    CLOCK_TIME_FORMAT_OPTIONS,
    MUTE_AUTO_PAUSE_TIMEOUT_OPTIONS,
    TALKBACK_TONE_DURATION_OPTIONS,
    TALKBACK_TONE_FREQ_OPTIONS,
    ConfigManager,
)
from app.network_info import get_primary_ip_display
from app.prompter_engine import (
    DEFAULT_AUTOSCROLL_SPEED,
    DEFAULT_PROMPTER_FONT_SIZE,
    MAX_AUTOSCROLL_SPEED,
    MAX_PROMPTER_FONT_SIZE,
    MIN_AUTOSCROLL_SPEED,
    MIN_PROMPTER_FONT_SIZE,
)
from app.samba_manager import SambaManager
from app.system_updater import SystemUpdater
from app.webhook_manager import (
    VALID_WEBHOOK_EVENTS,
    VALID_WEBHOOK_METHODS,
    WebhookConfig,
    WebhookDeliveryResult,
    WebhookManager,
)
from app.ui.on_screen_keyboard import OnScreenKeyboardController
from app.ui.styles import (
    build_main_stylesheet,
    compute_scale_factor,
    configure_combo_box_popup,
)


class SettingsDialog(QDialog):
    """Modal settings pane for Audio Hardware, Recording Mode, Prompter, and Samba User Administration."""

    def __init__(
        self,
        config_manager: ConfigManager,
        audio_engine: AudioEngine,
        samba_manager: SambaManager,
        system_updater: Optional[SystemUpdater] = None,
        webhook_manager: Optional[WebhookManager] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.config_manager = config_manager
        self.audio_engine = audio_engine
        self.samba_manager = samba_manager
        self.system_updater = (
            system_updater
            if system_updater is not None
            else SystemUpdater(config_manager=config_manager)
        )
        self.webhook_manager = (
            webhook_manager
            if webhook_manager is not None
            else WebhookManager(config_manager=config_manager)
        )

        self.setWindowTitle("Settings & Samba Share Administration")
        self.setModal(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        if parent is not None and parent.width() >= 480:
            pw, ph = parent.width(), parent.height()
            self._scale = compute_scale_factor(pw, ph)
            self.resize(
                max(640, int(pw * 0.78)),
                max(440, int(ph * 0.82)),
            )
        else:
            self._scale = 1.0
            self.resize(780, 540)

        self._capture_devices: List[AudioDeviceCapabilities] = []
        self._playback_devices: List[AudioDeviceCapabilities] = []
        self._device_map: Dict[str, AudioDeviceCapabilities] = {}
        self._initializing = True
        self.exit_to_console_requested = False
        self._update_check_busy = False
        self._pending_check_result: Optional[Dict[str, Any]] = None
        self._last_update_job_state = "idle"
        self._webhook_test_busy = False
        self._pending_webhook_test_result: Optional[WebhookDeliveryResult] = None
        self._webhook_osk_buttons: List[QPushButton] = []

        self.osk_controller = OnScreenKeyboardController(
            is_enabled=self._is_osk_enabled,
            parent=self,
        )

        self._build_ui()
        self._apply_styles()
        self._register_osk_fields()
        self._populate_devices_and_settings()
        self._refresh_samba_users()
        self._refresh_system_update_ui()
        self._update_poll_timer = QTimer(self)
        self._update_poll_timer.setInterval(1000)
        self._update_poll_timer.timeout.connect(self._on_update_poll_tick)
        if self._last_update_job_state == "running":
            self._update_poll_timer.start()
        self._webhook_test_timer = QTimer(self)
        self._webhook_test_timer.setInterval(200)
        self._webhook_test_timer.timeout.connect(self._on_webhook_test_poll_tick)
        self._initializing = False

    def _apply_styles(self) -> None:
        self.setStyleSheet(build_main_stylesheet(self._scale))
        for combo in self.findChildren(QComboBox):
            configure_combo_box_popup(combo, self._scale)

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(12)

        self.tabs = QTabWidget()
        root_layout.addWidget(self.tabs, stretch=1)

        # Tab 1: Audio & Recording Settings
        self.audio_tab = QWidget()
        self._build_audio_tab(self.audio_tab)
        self.tabs.addTab(self.audio_tab, "Audio && Recording Settings")

        # Tab 2: Prompter Settings
        self.prompter_tab = QWidget()
        self._build_prompter_tab(self.prompter_tab)
        self.tabs.addTab(self.prompter_tab, "Prompter Settings")

        # Tab 3: Automations & Webhooks (Home Assistant)
        self.webhooks_tab = QWidget()
        self._build_webhooks_tab(self.webhooks_tab)
        self.tabs.addTab(self.webhooks_tab, "Automations && Webhooks")

        # Tab 4: Samba Share Access
        self.samba_tab = QWidget()
        self._build_samba_tab(self.samba_tab)
        self.tabs.addTab(self.samba_tab, "Samba Share Administration")

        # Tab 5: System & Software Updates
        self.system_tab = QWidget()
        self._build_system_tab(self.system_tab)
        self.tabs.addTab(self.system_tab, "System && Updates")

        # Bottom action buttons
        bottom_bar = QHBoxLayout()
        self.ip_info_label = QLabel(get_primary_ip_display())
        self.ip_info_label.setStyleSheet("color: #8B949E;")
        bottom_bar.addWidget(self.ip_info_label)
        bottom_bar.addStretch(1)

        self.exit_kiosk_btn = QPushButton("Exit to Console")
        self.exit_kiosk_btn.setToolTip(
            "Close the recorder UI and return to the Linux console (tty1) for troubleshooting [Hotkey: Ctrl+Q]"
        )
        self.exit_kiosk_btn.setStyleSheet(
            "background-color: #21262D; color: #F85149; border: 1px solid #8E1523;"
        )
        self.exit_kiosk_btn.clicked.connect(self._on_exit_to_console)
        bottom_bar.addWidget(self.exit_kiosk_btn)

        self.rescan_btn = QPushButton("Rescan Audio Hardware")
        self.rescan_btn.setToolTip(
            "Rescan connected USB/ALSA audio interfaces [Hotkey: F5]"
        )
        self.rescan_btn.setShortcut("F5")
        self.rescan_btn.clicked.connect(self._on_rescan_devices)
        bottom_bar.addWidget(self.rescan_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Discard audio setting changes and close [Hotkey: Esc]")
        self.cancel_btn.clicked.connect(self.reject)
        bottom_bar.addWidget(self.cancel_btn)

        self.save_btn = QPushButton("Save && Apply Settings")
        self.save_btn.setToolTip(
            "Save settings persistently to /storage and LBU [Hotkey: Ctrl+S or Enter]"
        )
        self.save_btn.setShortcut("Ctrl+S")
        self.save_btn.setDefault(True)
        self.save_btn.setStyleSheet(
            "background-color: #1F6FEB; color: #FFFFFF; font-weight: bold;"
        )
        self.save_btn.clicked.connect(self._on_save_settings)
        bottom_bar.addWidget(self.save_btn)

        root_layout.addLayout(bottom_bar)

    def _build_audio_tab(self, container: QWidget) -> None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.input_device_combo = QComboBox()
        self.input_device_combo.setToolTip(
            "Select USB audio interface for microphone capture"
        )
        self.input_device_combo.currentIndexChanged.connect(
            self._on_input_device_changed
        )
        form.addRow("Input Audio Interface:", self.input_device_combo)

        self.output_device_combo = QComboBox()
        self.output_device_combo.setToolTip(
            "Select audio interface used for reference playback of recorded takes"
        )
        form.addRow("Playback Output Device:", self.output_device_combo)

        self.bit_depth_combo = QComboBox()
        self.bit_depth_combo.setToolTip(
            "Hardware-supported bit depth (defaults to maximum supported by interface)"
        )
        self.bit_depth_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Bit Depth:", self.bit_depth_combo)

        self.sample_rate_combo = QComboBox()
        self.sample_rate_combo.setToolTip(
            "Hardware-supported sample rate (defaults to maximum supported by interface)"
        )
        self.sample_rate_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Sample Rate:", self.sample_rate_combo)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem(
            "Normal Mode (Standard Mono / Stereo Recording)", False
        )
        self.mode_combo.addItem(
            "Studio Split Mode (Stereo: Left = Mic, Right = Tone + Talkback)", True
        )
        self.mode_combo.setToolTip(
            "Choose between Normal Mode (Talkback on main channels) or Studio Split Mode (Talkback on Right channel)"
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Recording Mode:", self.mode_combo)

        self.channels_combo = QComboBox()
        self.channels_combo.addItem("Mono (1 Channel)", 1)
        self.channels_combo.addItem("Stereo (2 Channels)", 2)
        self.channels_combo.setToolTip(
            "Select Mono or Stereo output file (Studio Split Mode automatically uses Stereo)"
        )
        self.channels_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Recording Channels:", self.channels_combo)

        self.input_channel_combo = QComboBox()
        self.input_channel_combo.setToolTip(
            "Which hardware microphone input channel to capture for Mono / Studio Split Mode Left track"
        )
        form.addRow("Mic Input Channel:", self.input_channel_combo)

        self.tone_freq_combo = QComboBox()
        for freq_hz, freq_label in TALKBACK_TONE_FREQ_OPTIONS:
            self.tone_freq_combo.addItem(freq_label, float(freq_hz))
        self.tone_freq_combo.setToolTip(
            "Select frequency for Talkback press and release marker tones "
            "(lower tones like 330 Hz or 440 Hz are warmer and easier on the ear)"
        )
        self.tone_freq_combo.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Talkback Tone Frequency:", self.tone_freq_combo)

        tone_dur_row = QHBoxLayout()
        tone_dur_row.setContentsMargins(0, 0, 0, 0)
        tone_dur_row.setSpacing(10)

        press_lbl = QLabel("Press:")
        tone_dur_row.addWidget(press_lbl)

        self.press_tone_duration_combo = QComboBox()
        for dur in TALKBACK_TONE_DURATION_OPTIONS:
            self.press_tone_duration_combo.addItem(
                self._format_duration_option(dur, default_sec=1.0), float(dur)
            )
        self.press_tone_duration_combo.setToolTip(
            "Duration of the marker tone on the Right channel when the Talkback button is pressed (Default: 1.0s)"
        )
        self.press_tone_duration_combo.currentIndexChanged.connect(self._on_mode_changed)
        tone_dur_row.addWidget(self.press_tone_duration_combo, stretch=1)

        release_lbl = QLabel("Release:")
        tone_dur_row.addWidget(release_lbl)

        self.release_tone_duration_combo = QComboBox()
        for dur in TALKBACK_TONE_DURATION_OPTIONS:
            self.release_tone_duration_combo.addItem(
                self._format_duration_option(dur, default_sec=0.5), float(dur)
            )
        self.release_tone_duration_combo.setToolTip(
            "Duration of the marker tone on the Right channel when Talkback mode is concluded/released (Default: 0.5s)"
        )
        self.release_tone_duration_combo.currentIndexChanged.connect(self._on_mode_changed)
        tone_dur_row.addWidget(self.release_tone_duration_combo, stretch=1)

        form.addRow("Talkback Tone Duration:", tone_dur_row)

        mute_timeout_row = QHBoxLayout()
        mute_timeout_row.setContentsMargins(0, 0, 0, 0)
        mute_timeout_row.setSpacing(10)

        pause_after_lbl = QLabel("Pause After:")
        mute_timeout_row.addWidget(pause_after_lbl)

        self.mute_auto_pause_combo = QComboBox()
        for sec_val, sec_label in MUTE_AUTO_PAUSE_TIMEOUT_OPTIONS:
            self.mute_auto_pause_combo.addItem(sec_label, float(sec_val))
        self.mute_auto_pause_combo.setToolTip(
            "Automatically pause recording if the microphone remains muted for this duration "
            "(Default: 30s). Automatically resumes when unmuted or during Talkback."
        )
        mute_timeout_row.addWidget(self.mute_auto_pause_combo, stretch=1)

        session_stop_lbl = QLabel("Session Stop:")
        mute_timeout_row.addWidget(session_stop_lbl)

        self.auto_pause_session_timeout_combo = QComboBox()
        for sec_val, sec_label in AUTO_PAUSE_SESSION_TIMEOUT_OPTIONS:
            self.auto_pause_session_timeout_combo.addItem(sec_label, float(sec_val))
        self.auto_pause_session_timeout_combo.setToolTip(
            "If left in the auto-paused state for this extended duration, automatically stop "
            "and finalize the recording session (Default: 30 minutes)."
        )
        mute_timeout_row.addWidget(self.auto_pause_session_timeout_combo, stretch=1)

        form.addRow("Muted Mic Auto-Pause:", mute_timeout_row)

        self.osk_combo = QComboBox()
        self.osk_combo.addItem(
            "Enabled (Touchscreen Mode — Show on-screen keyboard for text fields)",
            True,
        )
        self.osk_combo.addItem(
            "Disabled (Hardware Keyboard Mode)",
            False,
        )
        self.osk_combo.setToolTip(
            "Enable or disable the On-Screen Touch Keyboard when editing the Project Prefix, "
            "Samba user credentials, or any other text input field"
        )
        self.osk_combo.currentIndexChanged.connect(self._on_osk_setting_changed)
        form.addRow("On-Screen Keyboard:", self.osk_combo)

        clock_row = QHBoxLayout()
        clock_row.setContentsMargins(0, 0, 0, 0)
        clock_row.setSpacing(10)

        time_fmt_lbl = QLabel("Time:")
        clock_row.addWidget(time_fmt_lbl)

        self.clock_time_format_combo = QComboBox()
        for fmt_key, fmt_label in CLOCK_TIME_FORMAT_OPTIONS:
            self.clock_time_format_combo.addItem(fmt_label, fmt_key)
        self.clock_time_format_combo.setToolTip(
            "Select 12-hour (AM/PM, Default) or 24-hour clock format for the Studio UI"
        )
        clock_row.addWidget(self.clock_time_format_combo, stretch=1)

        date_fmt_lbl = QLabel("Date:")
        clock_row.addWidget(date_fmt_lbl)

        self.clock_date_format_combo = QComboBox()
        for dfmt_key, dfmt_label in CLOCK_DATE_FORMAT_OPTIONS:
            self.clock_date_format_combo.addItem(dfmt_label, dfmt_key)
        self.clock_date_format_combo.setToolTip(
            "Select regional date format shown next to the Studio Clock (or hide date)"
        )
        clock_row.addWidget(self.clock_date_format_combo, stretch=1)

        form.addRow("Studio Clock Display:", clock_row)

        layout.addLayout(form)

        self.mode_hint_label = QLabel()
        self.mode_hint_label.setWordWrap(True)
        self.mode_hint_label.setStyleSheet(
            "background-color: #0D1014; color: #8B949E; padding: 10px; border-radius: 6px; border: 1px solid #21262D;"
        )
        layout.addWidget(self.mode_hint_label)

        self.storage_info_label = QLabel()
        self.storage_info_label.setWordWrap(True)
        layout.addWidget(self.storage_info_label)
        layout.addStretch(1)

    def _build_prompter_tab(self, container: QWidget) -> None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        intro = QLabel(
            "Configure the Talent Teleprompter display, text size, and Direct / Autoscroll behavior. "
            "Script directions enclosed in (parentheses), [brackets], or {curly brackets} are styled "
            "as non-spoken cues."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #8B949E;")
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        s = self.config_manager.settings

        self.prompter_font_spin = QSpinBox()
        self.prompter_font_spin.setRange(MIN_PROMPTER_FONT_SIZE, MAX_PROMPTER_FONT_SIZE)
        self.prompter_font_spin.setValue(
            max(
                MIN_PROMPTER_FONT_SIZE,
                min(
                    MAX_PROMPTER_FONT_SIZE,
                    int(getattr(s, "prompter_font_size", DEFAULT_PROMPTER_FONT_SIZE) or DEFAULT_PROMPTER_FONT_SIZE),
                ),
            )
        )
        self.prompter_font_spin.setSuffix(" pt")
        form.addRow("Default Prompter Text Size:", self.prompter_font_spin)

        self.prompter_scroll_mode_combo = QComboBox()
        self.prompter_scroll_mode_combo.addItem(
            "Smooth Direct Navigation (Mouse Wheel & Up/Down glide smoothly)", "direct"
        )
        self.prompter_scroll_mode_combo.addItem(
            "Smooth Wheel Speed Control (Mouse Wheel & Up/Down control live +/− speed)", "autoscroll"
        )
        saved_mode = str(getattr(s, "prompter_scroll_mode", "direct") or "direct").lower()
        self.prompter_scroll_mode_combo.setCurrentIndex(1 if saved_mode == "autoscroll" else 0)
        form.addRow("Default Scroll Mode:", self.prompter_scroll_mode_combo)

        self.prompter_speed_spin = QDoubleSpinBox()
        self.prompter_speed_spin.setRange(MIN_AUTOSCROLL_SPEED, MAX_AUTOSCROLL_SPEED)
        self.prompter_speed_spin.setSingleStep(5.0)
        self.prompter_speed_spin.setDecimals(0)
        self.prompter_speed_spin.setValue(
            max(
                MIN_AUTOSCROLL_SPEED,
                min(
                    MAX_AUTOSCROLL_SPEED,
                    float(getattr(s, "prompter_autoscroll_speed", DEFAULT_AUTOSCROLL_SPEED) or DEFAULT_AUTOSCROLL_SPEED),
                ),
            )
        )
        self.prompter_speed_spin.setSuffix(" px/sec")
        form.addRow("Default Autoscroll Speed:", self.prompter_speed_spin)

        layout.addLayout(form)
        layout.addStretch(1)

    def _build_webhooks_tab(self, container: QWidget) -> None:
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background-color: transparent; border: none; }")
        outer.addWidget(scroll)

        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(
            "Send non-blocking HTTP webhooks to Home Assistant (or any local automation server) when "
            "recording starts, stops, pauses, or resumes. Use a single Default Webhook URL or optional "
            "per-event override URLs to control On-Air lights, smart plugs, fans, and lighting scenes."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #8B949E;")
        layout.addWidget(intro)

        cfg = WebhookConfig.from_settings(self.config_manager.settings)
        self._webhook_osk_buttons = []

        self.webhook_enabled_chk = QCheckBox(
            "Enable HTTP Webhooks (Home Assistant / Smart Home Automations)"
        )
        self.webhook_enabled_chk.setChecked(cfg.enabled)
        self.webhook_enabled_chk.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.webhook_enabled_chk)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def _make_url_row(initial: str, placeholder: str) -> tuple[QWidget, QLineEdit, QPushButton]:
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(6)
            edit = QLineEdit(initial)
            edit.setPlaceholderText(placeholder)
            osk_btn = QPushButton("⌨")
            osk_btn.setToolTip("Open On-Screen Touch Keyboard")
            osk_btn.clicked.connect(lambda _c=False, le=edit: self.osk_controller.open_for_line_edit(le))
            self._webhook_osk_buttons.append(osk_btn)
            row_l.addWidget(edit, stretch=1)
            row_l.addWidget(osk_btn)
            return row_w, edit, osk_btn

        url_w, self.webhook_url_edit, _ = _make_url_row(
            cfg.url, "e.g. http://homeassistant.local:8123/api/webhook/alpine_studio"
        )
        form.addRow("Default Webhook URL:", url_w)

        start_w, self.webhook_start_url_edit, _ = _make_url_row(
            cfg.on_record_start_url, "Optional override URL for recording_started"
        )
        form.addRow("Recording Started URL:", start_w)

        stop_w, self.webhook_stop_url_edit, _ = _make_url_row(
            cfg.on_record_stop_url, "Optional override URL for recording_stopped"
        )
        form.addRow("Recording Stopped URL:", stop_w)

        self.webhook_send_pause_chk = QCheckBox(
            "Send Pause & Resume Webhook Events (leave off to keep fans off during brief pauses)"
        )
        self.webhook_send_pause_chk.setChecked(cfg.send_pause_events)
        self.webhook_send_pause_chk.toggled.connect(self._on_webhook_pause_toggle_changed)
        form.addRow("", self.webhook_send_pause_chk)

        pause_w, self.webhook_pause_url_edit, self._webhook_pause_osk_btn = _make_url_row(
            cfg.on_record_pause_url, "Optional override URL for recording_paused"
        )
        form.addRow("Recording Paused URL:", pause_w)

        resume_w, self.webhook_resume_url_edit, self._webhook_resume_osk_btn = _make_url_row(
            cfg.on_record_resume_url, "Optional override URL for recording_resumed"
        )
        form.addRow("Recording Resumed URL:", resume_w)

        self._on_webhook_pause_toggle_changed(cfg.send_pause_events)

        opts_row = QHBoxLayout()
        opts_row.setContentsMargins(0, 0, 0, 0)
        opts_row.setSpacing(10)

        self.webhook_method_combo = QComboBox()
        for method in VALID_WEBHOOK_METHODS:
            self.webhook_method_combo.addItem(method, method)
        m_idx = self.webhook_method_combo.findData(cfg.method)
        self.webhook_method_combo.setCurrentIndex(m_idx if m_idx >= 0 else 0)
        opts_row.addWidget(QLabel("Method:"))
        opts_row.addWidget(self.webhook_method_combo)

        self.webhook_stop_delay_spin = QDoubleSpinBox()
        self.webhook_stop_delay_spin.setRange(0.0, 60.0)
        self.webhook_stop_delay_spin.setSingleStep(1.0)
        self.webhook_stop_delay_spin.setDecimals(1)
        self.webhook_stop_delay_spin.setSuffix(" s")
        self.webhook_stop_delay_spin.setValue(max(0.0, min(60.0, cfg.stop_delay_sec)))
        self.webhook_stop_delay_spin.setToolTip(
            "Delay before sending recording_stopped (cancelled if recording restarts before timer expires)"
        )
        opts_row.addWidget(QLabel("Stop Delay:"))
        opts_row.addWidget(self.webhook_stop_delay_spin)

        self.webhook_timeout_spin = QDoubleSpinBox()
        self.webhook_timeout_spin.setRange(1.0, 30.0)
        self.webhook_timeout_spin.setSingleStep(1.0)
        self.webhook_timeout_spin.setDecimals(1)
        self.webhook_timeout_spin.setSuffix(" s")
        self.webhook_timeout_spin.setValue(max(1.0, min(30.0, cfg.timeout_sec)))
        self.webhook_timeout_spin.setToolTip("HTTP request timeout in seconds (1–30s)")
        opts_row.addWidget(QLabel("Timeout:"))
        opts_row.addWidget(self.webhook_timeout_spin)
        opts_row.addStretch(1)
        form.addRow("Request Options:", opts_row)

        self.webhook_verify_ssl_chk = QCheckBox(
            "Verify HTTPS SSL Certificates (uncheck for self-signed local Home Assistant)"
        )
        self.webhook_verify_ssl_chk.setChecked(cfg.verify_ssl)
        form.addRow("", self.webhook_verify_ssl_chk)

        auth_w = QWidget()
        auth_l = QHBoxLayout(auth_w)
        auth_l.setContentsMargins(0, 0, 0, 0)
        auth_l.setSpacing(6)
        self.webhook_auth_edit = QLineEdit(cfg.auth_header)
        self.webhook_auth_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.webhook_auth_edit.setPlaceholderText("Optional, e.g. Bearer <token>")
        self.webhook_auth_toggle_btn = QPushButton("Show")
        self.webhook_auth_toggle_btn.setCheckable(True)
        self.webhook_auth_toggle_btn.toggled.connect(self._on_webhook_auth_visibility_toggled)
        auth_osk_btn = QPushButton("⌨")
        auth_osk_btn.setToolTip("Open On-Screen Touch Keyboard")
        auth_osk_btn.clicked.connect(
            lambda: self.osk_controller.open_for_line_edit(self.webhook_auth_edit)
        )
        self._webhook_osk_buttons.append(auth_osk_btn)
        auth_l.addWidget(self.webhook_auth_edit, stretch=1)
        auth_l.addWidget(self.webhook_auth_toggle_btn)
        auth_l.addWidget(auth_osk_btn)
        form.addRow("Authorization Header:", auth_w)

        self.webhook_headers_edit = QPlainTextEdit(cfg.custom_headers)
        self.webhook_headers_edit.setPlaceholderText("Optional extra headers, one per line:\nX-Custom-Header: value")
        self.webhook_headers_edit.setMaximumHeight(72)
        self.webhook_headers_edit.setStyleSheet(
            "QPlainTextEdit { background-color: #090C10; color: #C9D1D9; "
            "border: 1px solid #262C36; border-radius: 6px; "
            "font-family: monospace; font-size: 12px; padding: 6px; }"
        )
        form.addRow("Custom Headers:", self.webhook_headers_edit)

        layout.addLayout(form)

        # Test controls
        test_box = QGroupBox("Test Webhook")
        test_row = QHBoxLayout(test_box)
        test_row.setContentsMargins(12, 8, 12, 8)
        test_row.setSpacing(10)

        self.webhook_test_event_combo = QComboBox()
        for evt in VALID_WEBHOOK_EVENTS:
            self.webhook_test_event_combo.addItem(evt, evt)
        test_row.addWidget(QLabel("Event:"))
        test_row.addWidget(self.webhook_test_event_combo)

        self.webhook_test_btn = QPushButton("⚡ Test Webhook Now")
        self.webhook_test_btn.setToolTip(
            "Send a test webhook request immediately using the current form values (even before saving)"
        )
        self.webhook_test_btn.clicked.connect(self._on_test_webhook_clicked)
        test_row.addWidget(self.webhook_test_btn)
        test_row.addStretch(1)
        layout.addWidget(test_box)

        self.webhook_status_label = QLabel("")
        self.webhook_status_label.setWordWrap(True)
        self.webhook_status_label.setStyleSheet("color: #58A6FF;")
        layout.addWidget(self.webhook_status_label)

        payload_box = QLabel(
            "Home Assistant UI Setup (Built-in — No Plugin or Auth Token Needed):\n"
            "  1. In Home Assistant, go to Settings → Automations & Scenes → Create Automation.\n"
            "  2. Click Add Trigger → Other triggers → Webhook and enter a Webhook ID (e.g. alpine_studio).\n"
            "  3. Click the gear icon next to the Webhook ID and ensure POST is allowed (check Local only on LAN).\n"
            "  4. Paste http://<HA-IP>:8123/api/webhook/alpine_studio into Default Webhook URL above and click Test Webhook Now.\n"
            "  5. Add actions for your On-Air light/fan (or check '{{ trigger.json.on_air }}' in YAML).\n\n"
            "JSON Payload Fields (POST/PUT): event, state ('recording' | 'paused' | 'idle'), "
            "on_air (true/false), recording_active (true/false), paused (true/false), "
            "auto_paused, project, filename, studio_mode, hostname, timestamp, test."
        )
        payload_box.setWordWrap(True)
        payload_box.setStyleSheet(
            "background-color: #0D1014; color: #8B949E; padding: 8px 10px; "
            "border-radius: 6px; border: 1px solid #21262D; font-family: monospace; font-size: 11px;"
        )
        layout.addWidget(payload_box)

        last_info = self.webhook_manager.get_last_delivery_dict()
        self.webhook_last_delivery_label = QLabel(
            f"Last Delivery: {last_info['summary']}" if last_info else "Last Delivery: None yet."
        )
        self.webhook_last_delivery_label.setWordWrap(True)
        self.webhook_last_delivery_label.setStyleSheet("color: #8B949E; font-family: monospace;")
        layout.addWidget(self.webhook_last_delivery_label)

        layout.addStretch(1)

    def _build_samba_tab(self, container: QWidget) -> None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        info = QLabel(
            "Manage authenticated users for the /storage Samba network share.\n"
            "All files in /storage are masked (rw-rw-rw-) so all authorized users have "
            "full read, write, and delete access for file retrieval and cleanup."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #8B949E;")
        layout.addWidget(info)

        content_row = QHBoxLayout()
        content_row.setSpacing(16)

        # Left column: Existing users list
        left_box = QGroupBox("Authorized Samba Users")
        left_layout = QVBoxLayout(left_box)
        self.samba_users_list = QListWidget()
        self.samba_users_list.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.samba_users_list.setHorizontalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.samba_users_list.currentTextChanged.connect(self._on_samba_user_selected)
        left_layout.addWidget(self.samba_users_list, stretch=1)

        self.remove_user_btn = QPushButton("Remove Selected User")
        self.remove_user_btn.setToolTip(
            "Revoke Samba share access for the selected user [Hotkey: Del]"
        )
        self.remove_user_btn.setShortcut("Delete")
        self.remove_user_btn.setStyleSheet(
            "background-color: #8E1523; color: #FFFFFF;"
        )
        self.remove_user_btn.clicked.connect(self._on_remove_samba_user)
        left_layout.addWidget(self.remove_user_btn)
        content_row.addWidget(left_box, stretch=1)

        # Right column: Add / Change password form
        right_box = QGroupBox("Add User / Change Password")
        right_layout = QVBoxLayout(right_box)
        form = QFormLayout()
        form.setSpacing(10)

        self.samba_username_edit = QLineEdit()
        self.samba_username_edit.setPlaceholderText("e.g. studio_engineer")
        form.addRow("Username:", self.samba_username_edit)

        self.samba_password_edit = QLineEdit()
        self.samba_password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.samba_password_edit.setPlaceholderText("Minimum 4 characters")
        form.addRow("Password:", self.samba_password_edit)

        self.samba_password_confirm_edit = QLineEdit()
        self.samba_password_confirm_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.samba_password_confirm_edit.setPlaceholderText("Confirm password")
        form.addRow("Confirm:", self.samba_password_confirm_edit)

        right_layout.addLayout(form)

        self.samba_osk_btn = QPushButton("⌨ Open Touch Keyboard")
        self.samba_osk_btn.setToolTip(
            "Open the On-Screen Touch Keyboard to enter Samba Username and Password"
        )
        self.samba_osk_btn.clicked.connect(self._on_open_samba_osk)
        right_layout.addWidget(self.samba_osk_btn)

        btn_row = QHBoxLayout()
        self.add_user_btn = QPushButton("Add New User")
        self.add_user_btn.setToolTip(
            "Create a new Samba user with the entered username and password [Hotkey: Alt+A]"
        )
        self.add_user_btn.setShortcut("Alt+A")
        self.add_user_btn.setStyleSheet(
            "background-color: #1F883D; color: #FFFFFF; font-weight: bold;"
        )
        self.add_user_btn.clicked.connect(self._on_add_samba_user)
        btn_row.addWidget(self.add_user_btn)

        self.change_pw_btn = QPushButton("Update Password")
        self.change_pw_btn.setToolTip(
            "Change password for the entered or selected Samba user [Hotkey: Alt+P]"
        )
        self.change_pw_btn.setShortcut("Alt+P")
        self.change_pw_btn.clicked.connect(self._on_change_samba_password)
        btn_row.addWidget(self.change_pw_btn)

        right_layout.addLayout(btn_row)

        self.samba_status_label = QLabel("")
        self.samba_status_label.setWordWrap(True)
        self.samba_status_label.setStyleSheet("color: #58A6FF; margin-top: 8px;")
        right_layout.addWidget(self.samba_status_label)
        right_layout.addStretch(1)

        content_row.addWidget(right_box, stretch=1)
        layout.addLayout(content_row, stretch=1)

    def _build_system_tab(self, container: QWidget) -> None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(
            "Pull the latest commits from the configured Git repository (git pull --ff-only) "
            "and run install.sh in a detached background process. The kiosk UI and Web UI "
            "will briefly restart when install.sh completes."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #8B949E;")
        layout.addWidget(intro)

        repo_box = QGroupBox("Git Repository Path")
        repo_row = QHBoxLayout(repo_box)
        repo_row.setContentsMargins(12, 10, 12, 10)
        repo_row.setSpacing(8)

        self.repo_path_edit = QLineEdit()
        self.repo_path_edit.setPlaceholderText(
            "Auto-detected (leave blank, or enter path containing .git and install.sh)"
        )
        self.repo_path_edit.setText(
            str(getattr(self.config_manager.settings, "git_repo_path", "") or "")
        )
        repo_row.addWidget(self.repo_path_edit, stretch=1)

        self.repo_path_osk_btn = QPushButton("⌨")
        self.repo_path_osk_btn.setToolTip(
            "Open On-Screen Touch Keyboard to edit repository path"
        )
        self.repo_path_osk_btn.clicked.connect(
            lambda: self.osk_controller.open_for_line_edit(self.repo_path_edit)
        )
        repo_row.addWidget(self.repo_path_osk_btn)

        self.save_repo_path_btn = QPushButton("Save Path")
        self.save_repo_path_btn.setToolTip(
            "Validate and persist the Git repository directory"
        )
        self.save_repo_path_btn.clicked.connect(self._on_save_repo_path)
        repo_row.addWidget(self.save_repo_path_btn)

        self.reset_repo_path_btn = QPushButton("Auto-Detect")
        self.reset_repo_path_btn.setToolTip(
            "Clear custom path and automatically detect the repository"
        )
        self.reset_repo_path_btn.clicked.connect(self._on_reset_repo_path)
        repo_row.addWidget(self.reset_repo_path_btn)

        layout.addWidget(repo_box)

        self.update_info_label = QLabel("Loading repository status...")
        self.update_info_label.setWordWrap(True)
        self.update_info_label.setStyleSheet(
            "background-color: #0D1014; color: #C9D1D9; padding: 10px 12px; "
            "border-radius: 6px; border: 1px solid #30363D; font-family: monospace;"
        )
        layout.addWidget(self.update_info_label)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)

        self.check_updates_btn = QPushButton("↻ Check for Updates")
        self.check_updates_btn.setToolTip(
            "Run git fetch and check if newer commits are available from the remote"
        )
        self.check_updates_btn.clicked.connect(self._on_check_updates_clicked)
        action_row.addWidget(self.check_updates_btn)

        self.run_update_btn = QPushButton("↓ Update Repo && Run install.sh")
        self.run_update_btn.setToolTip(
            "Run git pull --ff-only and execute install.sh in the background"
        )
        self.run_update_btn.setStyleSheet(
            "background-color: #1F883D; color: #FFFFFF; font-weight: bold;"
        )
        self.run_update_btn.clicked.connect(self._on_run_update_clicked)
        action_row.addWidget(self.run_update_btn)

        action_row.addStretch(1)
        layout.addLayout(action_row)

        self.update_status_label = QLabel("")
        self.update_status_label.setWordWrap(True)
        self.update_status_label.setStyleSheet("color: #58A6FF;")
        layout.addWidget(self.update_status_label)

        log_label = QLabel("Live Update Log:")
        log_label.setStyleSheet("color: #8B949E; font-weight: bold;")
        layout.addWidget(log_label)

        self.update_log_view = QPlainTextEdit()
        self.update_log_view.setReadOnly(True)
        self.update_log_view.setPlaceholderText("No update log yet.")
        self.update_log_view.setStyleSheet(
            "QPlainTextEdit { background-color: #090C10; color: #C9D1D9; "
            "border: 1px solid #262C36; border-radius: 6px; "
            "font-family: monospace; font-size: 12px; padding: 6px; }"
        )
        layout.addWidget(self.update_log_view, stretch=1)

    # -------------------------------------------------------------------------
    # Audio Hardware & Settings Logic
    # -------------------------------------------------------------------------
    def _populate_devices_and_settings(self, force_probe: bool = False) -> None:
        settings = self.config_manager.settings
        self._capture_devices = self.audio_engine.get_capture_devices(force_probe=force_probe)
        self._playback_devices = self.audio_engine.get_playback_devices(force_probe=False)
        self._device_map = {d.device_id: d for d in self._capture_devices}

        self.input_device_combo.blockSignals(True)
        self.input_device_combo.clear()

        if not self._capture_devices:
            self.input_device_combo.addItem(
                "No Audio Capture Interface Detected", ""
            )
        else:
            for dev in self._capture_devices:
                self.input_device_combo.addItem(dev.display_name, dev.device_id)

        # Select saved input device or default to first USB capture device
        selected_idx = 0
        if settings.input_device:
            idx = self.input_device_combo.findData(settings.input_device)
            if idx >= 0:
                selected_idx = idx
            else:
                # Saved device is disconnected; show it as unavailable so user sees why
                self.input_device_combo.addItem(
                    f"[Disconnected] {settings.input_device}", settings.input_device
                )
                selected_idx = self.input_device_combo.count() - 1
        self.input_device_combo.setCurrentIndex(selected_idx)
        self.input_device_combo.blockSignals(False)

        # Output playback devices
        self.output_device_combo.clear()
        self.output_device_combo.addItem(
            "Same as Input USB Audio Interface (Default)", "same"
        )
        for pdev in self._playback_devices:
            self.output_device_combo.addItem(pdev.display_name, pdev.device_id)
        out_idx = self.output_device_combo.findData(settings.output_device)
        self.output_device_combo.setCurrentIndex(out_idx if out_idx >= 0 else 0)

        # Mode & Channels
        mode_idx = self.mode_combo.findData(bool(settings.studio_mode))
        self.mode_combo.setCurrentIndex(mode_idx if mode_idx >= 0 else 0)

        ch_idx = self.channels_combo.findData(settings.channels)
        self.channels_combo.setCurrentIndex(ch_idx if ch_idx >= 0 else 0)

        self._select_or_add_float_combo(
            self.tone_freq_combo,
            float(settings.talkback_tone_hz),
            lambda v: f"{v:g} Hz (Custom)",
        )
        self._select_or_add_float_combo(
            self.press_tone_duration_combo,
            float(settings.talkback_tone_duration_sec),
            lambda v: self._format_duration_option(v, default_sec=1.0),
        )
        self._select_or_add_float_combo(
            self.release_tone_duration_combo,
            float(settings.talkback_release_tone_duration_sec),
            lambda v: self._format_duration_option(v, default_sec=0.5),
        )
        self._select_or_add_float_combo(
            self.mute_auto_pause_combo,
            float(getattr(settings, "mute_auto_pause_timeout_sec", 30.0)),
            lambda v: self._format_duration_option(v, default_sec=30.0),
        )
        self._select_or_add_float_combo(
            self.auto_pause_session_timeout_combo,
            float(getattr(settings, "auto_pause_session_timeout_sec", 1800.0)),
            lambda v: f"{v:g} seconds (Custom)",
        )

        osk_idx = self.osk_combo.findData(bool(settings.on_screen_keyboard))
        self.osk_combo.setCurrentIndex(osk_idx if osk_idx >= 0 else 0)
        osk_enabled = self._is_osk_enabled()
        self.samba_osk_btn.setVisible(osk_enabled)
        if hasattr(self, "repo_path_osk_btn"):
            self.repo_path_osk_btn.setVisible(osk_enabled)
        for btn in getattr(self, "_webhook_osk_buttons", []):
            btn.setVisible(osk_enabled)

        tf_idx = self.clock_time_format_combo.findData(
            str(getattr(settings, "clock_time_format", "12h") or "12h")
        )
        self.clock_time_format_combo.setCurrentIndex(tf_idx if tf_idx >= 0 else 0)

        df_idx = self.clock_date_format_combo.findData(
            str(getattr(settings, "clock_date_format", "YYYY-MM-DD") or "YYYY-MM-DD")
        )
        self.clock_date_format_combo.setCurrentIndex(df_idx if df_idx >= 0 else 0)

        # Populate bit depth & sample rate for active input device
        self._update_capabilities_for_current_device(use_saved_values=True)
        self._update_mode_ui_state()

    @staticmethod
    def _format_duration_option(sec: float, default_sec: float) -> str:
        val = max(0.0, float(sec))
        if val <= 0.0:
            return "Off (0.0s — Disabled)"
        num_str = f"{val:.1f}" if val == round(val) else f"{val:g}"
        unit = "second" if abs(val - 1.0) < 1e-6 else "seconds"
        suffix = " (Default)" if abs(val - default_sec) < 1e-6 else ""
        return f"{num_str} {unit}{suffix}"

    @staticmethod
    def _select_or_add_float_combo(
        combo: QComboBox, target_val: float, label_fn
    ) -> None:
        combo.blockSignals(True)
        try:
            for idx in range(combo.count()):
                data = combo.itemData(idx)
                if data is not None and abs(float(data) - float(target_val)) < 1e-3:
                    combo.setCurrentIndex(idx)
                    return
            combo.addItem(label_fn(float(target_val)), float(target_val))
            combo.setCurrentIndex(combo.count() - 1)
        finally:
            combo.blockSignals(False)

    def _register_osk_fields(self) -> None:
        self.osk_controller.register_line_edit(
            self.samba_username_edit,
            title="Samba Username",
            hint="Letters, numbers, underscores, or hyphens (max 31 chars)",
            group="samba_credentials",
        )
        self.osk_controller.register_line_edit(
            self.samba_password_edit,
            title="Samba Password",
            hint="Minimum 4 characters",
            group="samba_credentials",
        )
        self.osk_controller.register_line_edit(
            self.samba_password_confirm_edit,
            title="Confirm Samba Password",
            hint="Re-enter password to confirm",
            group="samba_credentials",
        )
        if hasattr(self, "repo_path_edit"):
            self.osk_controller.register_line_edit(
                self.repo_path_edit,
                title="Git Repository Path",
                hint="Directory containing .git and install.sh (blank for auto-detect)",
            )
        if hasattr(self, "webhook_url_edit"):
            self.osk_controller.register_line_edit(
                self.webhook_url_edit,
                title="Default Webhook URL",
                hint="e.g. http://homeassistant.local:8123/api/webhook/alpine_studio",
            )
            self.osk_controller.register_line_edit(
                self.webhook_start_url_edit,
                title="Recording Started Webhook URL",
                hint="Optional override URL for recording_started",
            )
            self.osk_controller.register_line_edit(
                self.webhook_stop_url_edit,
                title="Recording Stopped Webhook URL",
                hint="Optional override URL for recording_stopped",
            )
            self.osk_controller.register_line_edit(
                self.webhook_pause_url_edit,
                title="Recording Paused Webhook URL",
                hint="Optional override URL for recording_paused",
            )
            self.osk_controller.register_line_edit(
                self.webhook_resume_url_edit,
                title="Recording Resumed Webhook URL",
                hint="Optional override URL for recording_resumed",
            )
            self.osk_controller.register_line_edit(
                self.webhook_auth_edit,
                title="Webhook Authorization Header",
                hint="Optional header value, e.g. Bearer <token>",
            )
        self.osk_controller.attach_to_container(self)

    def _is_osk_enabled(self) -> bool:
        if hasattr(self, "osk_combo") and self.osk_combo.count() > 0:
            return bool(self.osk_combo.currentData())
        return bool(self.config_manager.settings.on_screen_keyboard)

    def _on_osk_setting_changed(self, _index: int) -> None:
        enabled = self._is_osk_enabled()
        if hasattr(self, "samba_osk_btn"):
            self.samba_osk_btn.setVisible(enabled)
        if hasattr(self, "repo_path_osk_btn"):
            self.repo_path_osk_btn.setVisible(enabled)
        for btn in getattr(self, "_webhook_osk_buttons", []):
            btn.setVisible(enabled)

    def _on_open_samba_osk(self) -> None:
        if not self.samba_username_edit.text().strip():
            target = self.samba_username_edit
        elif not self.samba_password_edit.text():
            target = self.samba_password_edit
        else:
            target = self.samba_password_confirm_edit
        self.osk_controller.open_for_line_edit(target)

    def _on_rescan_devices(self) -> None:
        self._populate_devices_and_settings(force_probe=True)

    def _on_exit_to_console(self) -> None:
        reply = QMessageBox.question(
            self,
            "Exit to Linux Console",
            "Close Alpine Recording Station and return to the Linux console (tty1) for troubleshooting?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.exit_to_console_requested = True
            self.reject()

    def _on_input_device_changed(self, _index: int) -> None:
        if self._initializing:
            return
        # When user selects a hardware interface, default to its maximum bit depth & sample rate
        # unless previously saved in known_device_defaults
        self._update_capabilities_for_current_device(use_saved_values=False)

    def _update_capabilities_for_current_device(self, use_saved_values: bool) -> None:
        settings = self.config_manager.settings
        dev_id = str(self.input_device_combo.currentData() or "")
        dev = self._device_map.get(dev_id)

        self.bit_depth_combo.blockSignals(True)
        self.sample_rate_combo.blockSignals(True)
        try:
            self.bit_depth_combo.clear()
            self.sample_rate_combo.clear()
            self.input_channel_combo.clear()

            if dev is None:
                # Disconnected or no hardware available
                for bd in (16, 24, 32):
                    self.bit_depth_combo.addItem(f"{bd}-bit PCM", bd)
                for sr in (44100, 48000, 96000):
                    self.sample_rate_combo.addItem(f"{sr:,} Hz", sr)
                self.input_channel_combo.addItem("Channel 1 (Default)", 0)
                return

            # Populate all standard WAV PCM bit depths (16, 24, 32-bit), marking native hardware format when subset
            native_bds = set(dev.supported_bit_depths)
            standard_bds = (16, 24, 32)
            mark_native = 0 < len(native_bds) < len(standard_bds)
            for bd in standard_bds:
                suffix = " (Hardware Native)" if (mark_native and bd in native_bds) else ""
                self.bit_depth_combo.addItem(f"{bd}-bit PCM{suffix}", bd)

            # Populate supported sample rates (ascending order, defaulting to maximum)
            for sr in sorted(dev.supported_sample_rates):
                self.sample_rate_combo.addItem(f"{sr:,} Hz", sr)

            # Populate input channels
            max_in_ch = max(1, dev.max_channels)
            for ch_i in range(max_in_ch):
                label = f"Input Channel {ch_i + 1}" + (" (Default)" if ch_i == 0 else "")
                self.input_channel_combo.addItem(label, ch_i)

            # Determine target bit depth & sample rate (default to hardware MAX)
            target_bd = dev.max_bit_depth
            target_sr = dev.max_sample_rate
            target_in_ch = settings.input_channel

            saved_per_dev = settings.known_device_defaults.get(dev_id, {})
            if use_saved_values and settings.bit_depth in standard_bds:
                target_bd = settings.bit_depth
            elif saved_per_dev.get("bit_depth") in standard_bds:
                target_bd = int(saved_per_dev["bit_depth"])

            if use_saved_values and settings.sample_rate in dev.supported_sample_rates:
                target_sr = settings.sample_rate
            elif saved_per_dev.get("sample_rate") in dev.supported_sample_rates:
                target_sr = int(saved_per_dev["sample_rate"])

            bd_idx = self.bit_depth_combo.findData(target_bd)
            self.bit_depth_combo.setCurrentIndex(
                bd_idx if bd_idx >= 0 else self.bit_depth_combo.count() - 1
            )

            sr_idx = self.sample_rate_combo.findData(target_sr)
            self.sample_rate_combo.setCurrentIndex(
                sr_idx if sr_idx >= 0 else self.sample_rate_combo.count() - 1
            )

            in_ch_idx = self.input_channel_combo.findData(target_in_ch)
            self.input_channel_combo.setCurrentIndex(in_ch_idx if in_ch_idx >= 0 else 0)
        finally:
            self.bit_depth_combo.blockSignals(False)
            self.sample_rate_combo.blockSignals(False)

        self._update_storage_preview()

    def _on_mode_changed(self, _index: int) -> None:
        self._update_mode_ui_state()

    def _update_mode_ui_state(self) -> None:
        studio = bool(self.mode_combo.currentData())
        freq_val = float(self.tone_freq_combo.currentData() or 1000.0)
        press_val = float(
            self.press_tone_duration_combo.currentData()
            if self.press_tone_duration_combo.currentData() is not None
            else 1.0
        )
        rel_val = float(
            self.release_tone_duration_combo.currentData()
            if self.release_tone_duration_combo.currentData() is not None
            else 0.5
        )
        freq_str = f"{freq_val:g} Hz"
        press_str = f"{press_val:g}-second" if press_val > 0 else "disabled (0s)"
        rel_str = (
            f"emits a {rel_val:g}-second release tone ({freq_str}) on the Right channel when concluded"
            if rel_val > 0
            else "concludes without a release tone (0s)"
        )

        if studio:
            # Studio Split Mode defaults to and enforces Stereo (Left=Mic, Right=Talkback+Tone)
            stereo_idx = self.channels_combo.findData(2)
            if stereo_idx >= 0:
                self.channels_combo.setCurrentIndex(stereo_idx)
            self.channels_combo.setEnabled(False)
            self.mode_hint_label.setText(
                "Studio Split Mode Active: Output WAV is Stereo (2-channel). "
                "Microphone is recorded to the Left channel while the Right channel remains silent. "
                f"Holding the Talkback button mutes the Left channel, plays a {press_str} marker tone ({freq_str}) "
                f"into the headset and on the Right channel, records spoken notes on the Right channel while held, and {rel_str} (and into the headset)."
            )
        else:
            self.channels_combo.setEnabled(True)
            self.mode_hint_label.setText(
                "Normal Mode Active: Records microphone directly in either Mono (1-channel) "
                "or Stereo (2-channel) at the selected bit depth and sample rate. "
                "Holding Talkback mixes the marker tones and spoken notes directly onto the main recording channel(s)."
            )

        self._update_storage_preview()

    def _update_storage_preview(self) -> None:
        if not hasattr(self, "storage_info_label"):
            return
        bd = int(self.bit_depth_combo.currentData() or 24)
        sr = int(self.sample_rate_combo.currentData() or 48000)
        studio = bool(self.mode_combo.currentData())
        ch = 2 if studio else int(self.channels_combo.currentData() or 1)

        st = self.config_manager.get_storage_status(
            sample_rate=sr,
            bit_depth=bd,
            channels=ch,
            studio_mode=studio,
        )
        ch_str = "Studio Split Stereo (2ch)" if studio else ("Stereo (2ch)" if ch >= 2 else "Mono (1ch)")
        if not st.available:
            self.storage_info_label.setText(
                f"Storage ({st.storage_path}): Unavailable"
            )
            self.storage_info_label.setStyleSheet(
                "background-color: #0D1014; color: #6E7681; padding: 8px 10px; "
                "border-radius: 6px; border: 1px solid #21262D; font-family: monospace;"
            )
            return

        prefix_badge = ""
        if st.level == "full":
            fg, bg, border = "#FF6B7A", "#240D11", "#F85149"
            prefix_badge = "⚠ DRIVE FULL — "
        elif st.level == "critical":
            fg, bg, border = "#FF6B7A", "#200E12", "#F85149"
            prefix_badge = "⚠ CRITICAL LOW SPACE — "
        elif st.level == "warning":
            fg, bg, border = "#FFDF5D", "#19150B", "#D29922"
            prefix_badge = "⚠ LOW DISK SPACE — "
        else:
            fg, bg, border = "#58A6FF", "#0D1014", "#1F6FEB"

        self.storage_info_label.setText(
            f"{prefix_badge}/storage Utilization: {st.used_percent:.1f}% used "
            f"({st.formatted_free} free of {st.formatted_total})  •  "
            f"Rate: {st.mb_per_minute:.1f} MB/min ({bd}-bit / {sr:,} Hz / {ch_str})  •  "
            f"Time Remaining: {st.formatted_remaining}"
        )
        self.storage_info_label.setStyleSheet(
            f"background-color: {bg}; color: {fg}; padding: 8px 10px; "
            f"border-radius: 6px; border: 1px solid {border}; font-family: monospace; font-weight: bold;"
        )

    def _on_webhook_pause_toggle_changed(self, checked: bool) -> None:
        self.webhook_pause_url_edit.setEnabled(bool(checked))
        self.webhook_resume_url_edit.setEnabled(bool(checked))
        self._webhook_pause_osk_btn.setEnabled(bool(checked))
        self._webhook_resume_osk_btn.setEnabled(bool(checked))

    def _on_webhook_auth_visibility_toggled(self, visible: bool) -> None:
        self.webhook_auth_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        )
        self.webhook_auth_toggle_btn.setText("Hide" if visible else "Show")

    def _collect_webhook_config_from_ui(self) -> WebhookConfig:
        return WebhookConfig(
            enabled=bool(self.webhook_enabled_chk.isChecked()),
            url=self.webhook_url_edit.text().strip(),
            on_record_start_url=self.webhook_start_url_edit.text().strip(),
            on_record_pause_url=self.webhook_pause_url_edit.text().strip(),
            on_record_resume_url=self.webhook_resume_url_edit.text().strip(),
            on_record_stop_url=self.webhook_stop_url_edit.text().strip(),
            send_pause_events=bool(self.webhook_send_pause_chk.isChecked()),
            method=str(self.webhook_method_combo.currentData() or "POST").upper(),
            auth_header=self.webhook_auth_edit.text().strip(),
            custom_headers=self.webhook_headers_edit.toPlainText(),
            timeout_sec=float(self.webhook_timeout_spin.value()),
            verify_ssl=bool(self.webhook_verify_ssl_chk.isChecked()),
            stop_delay_sec=float(self.webhook_stop_delay_spin.value()),
        )

    def _on_test_webhook_clicked(self) -> None:
        if self._webhook_test_busy:
            return
        cfg = self._collect_webhook_config_from_ui()
        event = str(self.webhook_test_event_combo.currentData() or "recording_started")
        ok_cfg, cfg_err = cfg.validate(require_url_if_enabled=False)
        if not ok_cfg:
            self.webhook_status_label.setStyleSheet("color: #F85149; font-weight: bold;")
            self.webhook_status_label.setText(cfg_err)
            return

        self._webhook_test_busy = True
        self._pending_webhook_test_result = None
        self.webhook_test_btn.setEnabled(False)
        self.webhook_status_label.setStyleSheet("color: #58A6FF; font-weight: bold;")
        self.webhook_status_label.setText(f"Sending test '{event}' webhook...")
        if not self._webhook_test_timer.isActive():
            self._webhook_test_timer.start()

        project_name = str(self.config_manager.settings.project_name or "Session")

        def _worker() -> None:
            res = self.webhook_manager.test_webhook(
                event=event,
                config_override=cfg,
                project_name=project_name,
            )
            self._pending_webhook_test_result = res

        threading.Thread(target=_worker, daemon=True, name="WebhookTestWorker").start()

    def _on_webhook_test_poll_tick(self) -> None:
        if self._pending_webhook_test_result is None:
            return
        res = self._pending_webhook_test_result
        self._pending_webhook_test_result = None
        self._webhook_test_busy = False
        self.webhook_test_btn.setEnabled(True)
        self._webhook_test_timer.stop()
        if res.ok:
            self.webhook_status_label.setStyleSheet("color: #3FB950; font-weight: bold;")
            self.webhook_status_label.setText(f"✓ {res.format_summary()}")
        else:
            self.webhook_status_label.setStyleSheet("color: #F85149; font-weight: bold;")
            self.webhook_status_label.setText(f"⚠ {res.format_summary()}")
        self.webhook_last_delivery_label.setText(f"Last Delivery: {res.format_summary()}")

    def _on_save_settings(self) -> None:
        wh_cfg = self._collect_webhook_config_from_ui()
        wh_ok, wh_err = wh_cfg.validate(require_url_if_enabled=True)
        if not wh_ok:
            self.tabs.setCurrentWidget(self.webhooks_tab)
            QMessageBox.warning(self, "Invalid Webhook Settings", wh_err)
            return

        s = self.config_manager.settings
        wh_cfg.apply_to_settings(s)
        dev_id = str(self.input_device_combo.currentData() or "")
        s.input_device = dev_id
        s.output_device = str(self.output_device_combo.currentData() or "same")
        s.bit_depth = int(self.bit_depth_combo.currentData() or 16)
        s.sample_rate = int(self.sample_rate_combo.currentData() or 48000)
        s.studio_mode = bool(self.mode_combo.currentData())
        s.channels = 2 if s.studio_mode else int(self.channels_combo.currentData() or 1)
        s.input_channel = int(self.input_channel_combo.currentData() or 0)
        s.talkback_tone_hz = float(
            self.tone_freq_combo.currentData()
            if self.tone_freq_combo.currentData() is not None
            else 1000.0
        )
        s.talkback_tone_duration_sec = float(
            self.press_tone_duration_combo.currentData()
            if self.press_tone_duration_combo.currentData() is not None
            else 1.0
        )
        s.talkback_release_tone_duration_sec = float(
            self.release_tone_duration_combo.currentData()
            if self.release_tone_duration_combo.currentData() is not None
            else 0.5
        )
        s.mute_auto_pause_timeout_sec = float(
            self.mute_auto_pause_combo.currentData()
            if self.mute_auto_pause_combo.currentData() is not None
            else 30.0
        )
        s.auto_pause_session_timeout_sec = float(
            self.auto_pause_session_timeout_combo.currentData()
            if self.auto_pause_session_timeout_combo.currentData() is not None
            else 1800.0
        )
        s.on_screen_keyboard = self._is_osk_enabled()
        s.clock_time_format = str(self.clock_time_format_combo.currentData() or "12h")
        s.clock_date_format = str(
            self.clock_date_format_combo.currentData() or "YYYY-MM-DD"
        )
        s.prompter_font_size = int(self.prompter_font_spin.value())
        s.prompter_scroll_mode = str(self.prompter_scroll_mode_combo.currentData() or "direct")
        s.prompter_autoscroll_speed = float(self.prompter_speed_spin.value())

        if dev_id:
            s.known_device_defaults[dev_id] = {
                "bit_depth": s.bit_depth,
                "sample_rate": s.sample_rate,
            }

        self.config_manager.save(commit_lbu=True)
        self.accept()

    # -------------------------------------------------------------------------
    # Samba User Administration Logic
    # -------------------------------------------------------------------------
    def _refresh_samba_users(self) -> None:
        self.samba_users_list.clear()
        for user in self.samba_manager.list_users():
            self.samba_users_list.addItem(user)

    def _on_samba_user_selected(self, username: str) -> None:
        if username:
            self.samba_username_edit.setText(username)

    def _on_add_samba_user(self) -> None:
        uname = self.samba_username_edit.text().strip()
        pw = self.samba_password_edit.text()
        pw2 = self.samba_password_confirm_edit.text()

        if pw != pw2:
            self._set_samba_status("Passwords do not match.", error=True)
            return

        ok, msg = self.samba_manager.add_user(uname, pw)
        self._set_samba_status(msg, error=not ok)
        if ok:
            self.samba_password_edit.clear()
            self.samba_password_confirm_edit.clear()
            self._refresh_samba_users()

    def _on_change_samba_password(self) -> None:
        uname = self.samba_username_edit.text().strip()
        pw = self.samba_password_edit.text()
        pw2 = self.samba_password_confirm_edit.text()

        if pw != pw2:
            self._set_samba_status("Passwords do not match.", error=True)
            return

        ok, msg = self.samba_manager.change_password(uname, pw)
        self._set_samba_status(msg, error=not ok)
        if ok:
            self.samba_password_edit.clear()
            self.samba_password_confirm_edit.clear()

    def _on_remove_samba_user(self) -> None:
        item = self.samba_users_list.currentItem()
        uname = item.text() if item else self.samba_username_edit.text().strip()
        if not uname:
            self._set_samba_status("Select a user to remove first.", error=True)
            return

        reply = QMessageBox.question(
            self,
            "Confirm Remove Samba User",
            f"Remove Samba share access for user '{uname}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        ok, msg = self.samba_manager.remove_user(uname)
        self._set_samba_status(msg, error=not ok)
        if ok:
            self.samba_username_edit.clear()
            self._refresh_samba_users()

    def _set_samba_status(self, message: str, error: bool = False) -> None:
        color = "#F85149" if error else "#3FB950"
        self.samba_status_label.setStyleSheet(
            f"color: {color}; font-weight: bold; margin-top: 8px;"
        )
        self.samba_status_label.setText(message)

    # -------------------------------------------------------------------------
    # System & Software Updates Logic
    # -------------------------------------------------------------------------
    def _set_update_status(self, message: str, error: bool = False) -> None:
        color = "#F85149" if error else "#3FB950"
        self.update_status_label.setStyleSheet(
            f"color: {color}; font-weight: bold;"
        )
        self.update_status_label.setText(message)

    def _refresh_system_update_ui(self, status_data: Optional[Dict[str, Any]] = None) -> None:
        data = status_data if status_data is not None else self.system_updater.get_status()
        repo = data.get("repo") or {}
        job = data.get("job") or {}
        job_state = str(job.get("state") or "idle")
        self._last_update_job_state = job_state

        lines: List[str] = []
        if not repo.get("git_available"):
            lines.append("Status: ⚠ git binary not found on this system")
        elif not repo.get("repo_valid"):
            lines.append("Status: ⚠ Repository not configured / invalid")
            if repo.get("repo_error"):
                lines.append(f"Details: {repo['repo_error']}")
        else:
            dirty_files = list(repo.get("dirty_files") or [])
            dirty_note = (
                f"  |  ⚠ Uncommitted changes: {', '.join(dirty_files)}"
                if dirty_files
                else "  |  Working tree clean"
            )
            lines.append(f"Repository: {repo.get('repo_path') or '--'}")
            lines.append(
                f"Branch: {repo.get('branch') or 'unknown'}  |  "
                f"Commit: {repo.get('commit_hash') or 'unknown'}{dirty_note}"
            )
            if repo.get("commit_subject"):
                lines.append(f"Latest: {repo['commit_subject']}")
            if repo.get("remote_url"):
                lines.append(f"Remote: {repo['remote_url']}")
            chk = repo.get("last_check")
            if isinstance(chk, dict):
                if chk.get("ok"):
                    lines.append(f"Remote Check: {chk.get('message') or 'Checked'}")
                    incoming = list(chk.get("incoming_commits") or [])
                    if incoming:
                        lines.append("Incoming:")
                        for inc in incoming[:5]:
                            lines.append(f"  {inc}")
                else:
                    lines.append(f"Remote Check: ⚠ {chk.get('error') or 'Check failed'}")

        if job_state != "idle":
            label_map = {
                "running": f"↻ Updating ({job.get('step') or 'running'})",
                "succeeded": "✓ Update Succeeded",
                "failed": "⚠ Update Failed",
            }
            msg = str(job.get("message") or "")
            suffix = f" - {msg}" if msg else ""
            lines.append(f"Last Update: {label_map.get(job_state, job_state)}{suffix}")

        self.update_info_label.setText("\n".join(lines))

        if job_state == "failed" or not repo.get("git_available") or not repo.get("repo_valid"):
            fg, bg, border = "#FF6B7A", "#240D11", "#F85149"
        elif repo.get("dirty"):
            fg, bg, border = "#FFDF5D", "#19150B", "#D29922"
        elif job_state == "running":
            fg, bg, border = "#79C0FF", "#0E1B2B", "#388BFD"
        elif job_state == "succeeded":
            fg, bg, border = "#7EE787", "#0F2D1E", "#2EA043"
        else:
            fg, bg, border = "#C9D1D9", "#0D1014", "#30363D"

        self.update_info_label.setStyleSheet(
            f"background-color: {bg}; color: {fg}; padding: 10px 12px; "
            f"border-radius: 6px; border: 1px solid {border}; font-family: monospace;"
        )

        is_rec = bool(self.audio_engine.is_recording or self.audio_engine.is_record_paused)
        can_check = bool(
            not self._update_check_busy
            and job_state != "running"
            and repo.get("git_available")
            and repo.get("repo_valid")
        )
        can_run = bool(
            not is_rec
            and job_state != "running"
            and repo.get("git_available")
            and repo.get("repo_valid")
            and repo.get("sh_available")
            and not repo.get("dirty")
        )
        self.check_updates_btn.setEnabled(can_check)
        self.run_update_btn.setEnabled(can_run)

        log_text = str(job.get("log_tail") or "").strip()
        if self.update_log_view.toPlainText() != log_text:
            self.update_log_view.setPlainText(log_text)
            sb = self.update_log_view.verticalScrollBar()
            if sb is not None:
                sb.setValue(sb.maximum())

    def _on_save_repo_path(self) -> None:
        ok, msg, _resolved = self.system_updater.set_repo_path(self.repo_path_edit.text())
        self._set_update_status(msg, error=not ok)
        self._refresh_system_update_ui()

    def _on_reset_repo_path(self) -> None:
        self.repo_path_edit.clear()
        ok, msg, _resolved = self.system_updater.set_repo_path("")
        self._set_update_status(msg, error=not ok)
        self._refresh_system_update_ui()

    def _on_check_updates_clicked(self) -> None:
        if self._update_check_busy or self._last_update_job_state == "running":
            return
        self._update_check_busy = True
        self._pending_check_result = None
        self.check_updates_btn.setEnabled(False)
        self._set_update_status("↻ Checking remote Git repository for updates...", error=False)
        if not self._update_poll_timer.isActive():
            self._update_poll_timer.start()

        def _worker() -> None:
            result = self.system_updater.check_for_updates()
            self._pending_check_result = result

        threading.Thread(target=_worker, daemon=True, name="UpdateCheckWorker").start()

    def _on_run_update_clicked(self) -> None:
        reply = QMessageBox.question(
            self,
            "Update Repository & Run install.sh",
            "Pull the latest Git changes (git pull --ff-only) and run install.sh in the background?\n\n"
            "The studio kiosk UI and Web UI will briefly restart when install.sh finishes.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        is_rec = bool(self.audio_engine.is_recording or self.audio_engine.is_record_paused)
        ok, msg, _code, data = self.system_updater.start_update(is_recording=is_rec)
        self._set_update_status(msg, error=not ok)
        self._refresh_system_update_ui(data)
        if ok and not self._update_poll_timer.isActive():
            self._update_poll_timer.start()

    def _on_update_poll_tick(self) -> None:
        if self._pending_check_result is not None:
            res = self._pending_check_result
            self._pending_check_result = None
            self._update_check_busy = False
            chk = (res.get("repo") or {}).get("last_check") or {}
            if chk.get("ok"):
                self._set_update_status(f"✓ {chk.get('message') or 'Update check complete.'}", error=False)
            else:
                self._set_update_status(str(chk.get("error") or "Update check failed."), error=True)
            self._refresh_system_update_ui(res)
            if self._last_update_job_state != "running":
                self._update_poll_timer.stop()
            return

        if self._update_check_busy:
            return

        was_running = self._last_update_job_state == "running"
        data = self.system_updater.get_status()
        self._refresh_system_update_ui(data)
        job = data.get("job") or {}
        state = str(job.get("state") or "idle")
        if was_running and state != "running":
            self._update_poll_timer.stop()
            if state == "succeeded":
                self._set_update_status(f"✓ {job.get('message') or 'Update succeeded.'}", error=False)
            elif state == "failed":
                self._set_update_status(f"⚠ {job.get('message') or 'Update failed.'}", error=True)
        elif state != "running":
            self._update_poll_timer.stop()

    def done(self, result: int) -> None:
        if hasattr(self, "_update_poll_timer") and self._update_poll_timer.isActive():
            self._update_poll_timer.stop()
        if hasattr(self, "_webhook_test_timer") and self._webhook_test_timer.isActive():
            self._webhook_test_timer.stop()
        super().done(result)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if hasattr(self, "_update_poll_timer") and self._update_poll_timer.isActive():
            self._update_poll_timer.stop()
        if hasattr(self, "_webhook_test_timer") and self._webhook_test_timer.isActive():
            self._webhook_test_timer.stop()
        super().closeEvent(event)
