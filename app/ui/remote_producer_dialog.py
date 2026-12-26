"""
Remote Producer (Guided VO) Setup, QR Code & SSL Dialog
=======================================================
Provides the local studio talent with:
  - A scannable QR code and copyable HTTPS link for the active session
  - Session ID & 6-digit Session Passcode (PIN) display
  - One-click Session Rotation (revokes prior tokens/cookies immediately)
  - Talent Mic Send (Privacy / Cough) control
  - SSL Certificate status, easy replacement from /storage/ssl or custom
    paths, and self-signed certificate regeneration
"""

from pathlib import Path
from typing import List, Optional

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QColor, QGuiApplication, QPainter, QPalette
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.audio_engine import AudioEngine
from app.config_manager import ConfigManager
from app.network_info import get_lan_ip_addresses
from app.qr_code import encode_qr_matrix
from app.remote_producer import RemoteProducerServer
from app.ui.on_screen_keyboard import OnScreenKeyboardController
from app.ui.styles import (
    build_main_stylesheet,
    compute_scale_factor,
    configure_combo_box_popup,
)


class QrCodeWidget(QWidget):
    """Renders a crisp ISO/IEC 18004 QR code matrix using QPainter."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._matrix: List[List[bool]] = []
        self.setMinimumSize(200, 200)
        self.setMaximumSize(240, 240)

    def set_url(self, url: str) -> None:
        if not url:
            self._matrix = []
        else:
            try:
                self._matrix = encode_qr_matrix(url)
            except Exception:
                self._matrix = []
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        w = self.width()
        h = self.height()
        painter.fillRect(0, 0, w, h, QColor("#FFFFFF"))

        if not self._matrix:
            painter.setPen(QColor("#111418"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "QR Offline")
            painter.end()
            return

        size = len(self._matrix)
        border = 4
        total_modules = size + border * 2
        side = min(w, h)
        scale = max(1, side // total_modules)
        qr_px = total_modules * scale
        ox = (w - qr_px) // 2
        oy = (h - qr_px) // 2

        dark = QColor("#000000")
        for r, row in enumerate(self._matrix):
            for c, val in enumerate(row):
                if val:
                    painter.fillRect(
                        ox + (c + border) * scale,
                        oy + (r + border) * scale,
                        scale,
                        scale,
                        dark,
                    )
        painter.end()


class RemoteProducerDialog(QDialog):
    """
    Modal dialog for managing the Guided VO Remote Producer session,
    QR code / invite link, talent mic privacy, and SSL certificates.
    """

    def __init__(
        self,
        remote_server: RemoteProducerServer,
        audio_engine: AudioEngine,
        config_manager: ConfigManager,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.remote_server = remote_server
        self.audio_engine = audio_engine
        self.config_manager = config_manager

        self.setWindowTitle("Remote Producer — Guided VO Session & SSL Setup")
        self.setModal(True)
        self.setMinimumSize(860, 560)
        if parent is not None and parent.width() >= 480:
            pw, ph = parent.width(), parent.height()
            self._scale = compute_scale_factor(pw, ph)
            self.resize(max(860, int(pw * 0.82)), max(560, int(ph * 0.84)))
        else:
            self._scale = 1.0
            self.resize(900, 620)

        self.osk_controller = OnScreenKeyboardController(
            is_enabled=lambda: bool(self.config_manager.settings.on_screen_keyboard),
            parent=self,
        )
        self._build_ui()
        self.setStyleSheet(build_main_stylesheet(self._scale))
        for combo in self.findChildren(QComboBox):
            configure_combo_box_popup(combo, self._scale)
        chk_fg = QColor("#F0F6FC")
        for chk in self.findChildren(QCheckBox):
            pal = chk.palette()
            for grp in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
                pal.setColor(grp, QPalette.ColorRole.WindowText, chk_fg)
                pal.setColor(grp, QPalette.ColorRole.Text, chk_fg)
                pal.setColor(grp, QPalette.ColorRole.ButtonText, chk_fg)
            chk.setPalette(pal)
            chk.setStyleSheet("color: #F0F6FC; font-weight: 600;")
        self.osk_controller.attach_to_container(self)
        self._displayed_session_id: str = ""
        self._displayed_running: bool = bool(self.remote_server.is_running)
        self._displayed_port: int = int(self.remote_server.port)
        self._refresh_all()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(500)
        self._poll_timer.timeout.connect(self._refresh_live_status)
        self._poll_timer.start()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header Row
        hdr_row = QHBoxLayout()
        title = QLabel("◎ Remote Producer (Guided VO) Session Setup")
        title.setStyleSheet("font-size: 17px; font-weight: 700; color: #F0F6FC;")
        hdr_row.addWidget(title)
        hdr_row.addStretch(1)

        self.status_badge = QLabel("● Server Offline")
        self.status_badge.setStyleSheet(
            "background-color: #21262D; color: #C9D1D9; border: 1px solid #30363D; "
            "border-radius: 6px; padding: 5px 12px; font-size: 12px; font-weight: 700;"
        )
        hdr_row.addWidget(self.status_badge)
        root.addLayout(hdr_row)

        # Tabbed Container: Session/SSL + Standing Local Web UI Logins
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, stretch=1)

        session_tab = QWidget()
        # Main Two-Column Grid
        grid = QGridLayout(session_tab)
        grid.setContentsMargins(6, 8, 6, 6)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)

        # LEFT CARD: QR Code, Session Link & Session Credentials
        session_card = QFrame()
        session_card.setObjectName("CardFrame")
        s_layout = QVBoxLayout(session_card)
        s_layout.setContentsMargins(14, 12, 14, 12)
        s_layout.setSpacing(8)

        s_hdr = QLabel("1. SESSION ACCESS, QR CODE && AUTHENTICATION")
        s_hdr.setObjectName("SectionHeader")
        s_layout.addWidget(s_hdr)

        # Server toggle + Host IP + Port row
        srv_row = QHBoxLayout()
        self.chk_enable_server = QCheckBox("Enable Remote Producer HTTPS Server")
        self.chk_enable_server.setChecked(
            bool(self.remote_server.is_running or self.config_manager.settings.remote_producer_enabled)
        )
        self.chk_enable_server.toggled.connect(self._on_toggle_server)
        srv_row.addWidget(self.chk_enable_server)

        srv_row.addStretch(1)
        srv_row.addWidget(QLabel("Port:"))
        self.spin_port = QSpinBox()
        self.spin_port.setRange(1024, 65535)
        self.spin_port.setValue(int(self.config_manager.settings.remote_producer_port or 8443))
        self.spin_port.valueChanged.connect(self._on_port_changed)
        srv_row.addWidget(self.spin_port)
        s_layout.addLayout(srv_row)

        # QR + Credentials side-by-side
        qr_row = QHBoxLayout()
        qr_row.setSpacing(14)

        self.qr_widget = QrCodeWidget(self)
        qr_row.addWidget(self.qr_widget, stretch=0)

        cred_col = QVBoxLayout()
        cred_col.setSpacing(6)

        host_row = QHBoxLayout()
        host_row.addWidget(QLabel("Host IP:"))
        self.host_combo = QComboBox()
        ips = get_lan_ip_addresses()
        for ip in ips:
            self.host_combo.addItem(ip, ip)
        if "127.0.0.1" not in ips:
            self.host_combo.addItem("127.0.0.1 (Local)", "127.0.0.1")
        self.host_combo.currentIndexChanged.connect(self._refresh_qr_and_link)
        host_row.addWidget(self.host_combo, stretch=1)
        cred_col.addLayout(host_row)

        self.lbl_session_id = QLabel("Session ID: --")
        self.lbl_session_id.setStyleSheet(
            "font-family: 'DejaVu Sans Mono', monospace; font-size: 14px; font-weight: 700; color: #79C0FF;"
        )
        cred_col.addWidget(self.lbl_session_id)

        self.lbl_passcode = QLabel("Session Passcode (PIN): ------")
        self.lbl_passcode.setStyleSheet(
            "font-family: 'DejaVu Sans Mono', monospace; font-size: 16px; font-weight: 700; "
            "color: #7EE787; background-color: #0D1014; border: 1px solid #2EA043; "
            "border-radius: 6px; padding: 6px 10px;"
        )
        cred_col.addWidget(self.lbl_passcode)

        self.chk_embed_token = QCheckBox("Include one-step invite token in QR && Link")
        self.chk_embed_token.setChecked(True)
        self.chk_embed_token.toggled.connect(self._refresh_qr_and_link)
        cred_col.addWidget(self.chk_embed_token)

        self.btn_rotate_session = QPushButton("↻ New Session && Rotate Passcode")
        self.btn_rotate_session.setMinimumHeight(36)
        self.btn_rotate_session.clicked.connect(self._on_rotate_session)
        cred_col.addWidget(self.btn_rotate_session)

        cred_col.addStretch(1)
        qr_row.addLayout(cred_col, stretch=1)
        s_layout.addLayout(qr_row)

        # Session URL + Copy Button
        link_lbl = QLabel("Producer Session URL (HTTPS):")
        link_lbl.setStyleSheet("font-size: 12px; color: #8B949E; font-weight: 600;")
        s_layout.addWidget(link_lbl)

        link_row = QHBoxLayout()
        self.link_edit = QLineEdit()
        self.link_edit.setReadOnly(True)
        self.link_edit.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 12px;")
        link_row.addWidget(self.link_edit, stretch=1)

        self.btn_copy_link = QPushButton("Copy Link")
        self.btn_copy_link.setMinimumHeight(34)
        self.btn_copy_link.clicked.connect(self._on_copy_link)
        link_row.addWidget(self.btn_copy_link)
        s_layout.addLayout(link_row)

        grid.addWidget(session_card, 0, 0)

        # RIGHT COLUMN: Talent Privacy / Cough + SSL Certificates
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # Privacy & Cough Card
        privacy_card = QFrame()
        privacy_card.setObjectName("CardFrame")
        p_layout = QVBoxLayout(privacy_card)
        p_layout.setContentsMargins(14, 12, 14, 12)
        p_layout.setSpacing(8)

        p_hdr = QLabel("2. TALENT MIC PRIVACY && PRODUCER PERMISSIONS")
        p_hdr.setObjectName("SectionHeader")
        p_layout.addWidget(p_hdr)

        self.chk_send_talent_mic = QCheckBox(
            "Send Talent Microphone Live to Remote Producer"
        )
        self.chk_send_talent_mic.setChecked(bool(self.audio_engine.talent_mic_send_enabled))
        self.chk_send_talent_mic.toggled.connect(self._on_toggle_talent_mic_send)
        p_layout.addWidget(self.chk_send_talent_mic)

        self.chk_allow_project_rename = QCheckBox(
            "Allow Remote Producer to Update Project Name"
        )
        self.chk_allow_project_rename.setChecked(
            bool(getattr(self.config_manager.settings, "remote_producer_allow_project_rename", False))
        )
        self.chk_allow_project_rename.setToolTip(
            "When enabled, authenticated remote producers can change or switch the active "
            "Project Name from the web console (when not recording)."
        )
        self.chk_allow_project_rename.toggled.connect(self._on_toggle_allow_project_rename)
        p_layout.addWidget(self.chk_allow_project_rename)

        self.chk_allow_guest_downloads = QCheckBox(
            "Allow Session Guests to Download Active Project Files"
        )
        self.chk_allow_guest_downloads.setChecked(
            bool(getattr(self.config_manager.settings, "remote_producer_allow_guest_downloads", False))
        )
        self.chk_allow_guest_downloads.setToolTip(
            "When enabled, temporary Session ID/PIN guests can browse and download files "
            "inside the currently active project folder only."
        )
        self.chk_allow_guest_downloads.toggled.connect(self._on_toggle_allow_guest_downloads)
        p_layout.addWidget(self.chk_allow_guest_downloads)

        self.lbl_privacy_status = QLabel("")
        self.lbl_privacy_status.setWordWrap(True)
        self.lbl_privacy_status.setStyleSheet("font-size: 12px; color: #8B949E;")
        p_layout.addWidget(self.lbl_privacy_status)

        sec_hdr = QLabel("Fail2Ban Login Lockout && HAProxy Trust:")
        sec_hdr.setStyleSheet(
            "font-size: 12px; color: #79C0FF; font-weight: 700; margin-top: 4px;"
        )
        p_layout.addWidget(sec_hdr)

        sec_row = QHBoxLayout()
        sec_row.setSpacing(6)
        sec_row.addWidget(QLabel("Max Fails:"))
        self.spin_max_attempts = QSpinBox()
        self.spin_max_attempts.setRange(1, 20)
        self.spin_max_attempts.setValue(
            max(1, min(20, int(getattr(self.config_manager.settings, "remote_producer_max_login_attempts", 5) or 5)))
        )
        self.spin_max_attempts.setToolTip(
            "Maximum consecutive failed logins per IP within the rolling window before temporary ban."
        )
        self.spin_max_attempts.valueChanged.connect(self._on_security_settings_changed)
        sec_row.addWidget(self.spin_max_attempts)

        sec_row.addWidget(QLabel("Ban (min):"))
        self.spin_ban_minutes = QSpinBox()
        self.spin_ban_minutes.setRange(1, 1440)
        ban_sec = int(getattr(self.config_manager.settings, "remote_producer_ban_duration_sec", 900) or 900)
        self.spin_ban_minutes.setValue(max(1, min(1440, round(ban_sec / 60))))
        self.spin_ban_minutes.setToolTip(
            "Initial temporary ban duration in minutes (doubles on repeat lockouts, up to 120 min)."
        )
        self.spin_ban_minutes.valueChanged.connect(self._on_security_settings_changed)
        sec_row.addWidget(self.spin_ban_minutes)

        sec_row.addStretch(1)
        self.btn_clear_bans = QPushButton("Unlock IPs (0)")
        self.btn_clear_bans.setMinimumHeight(30)
        self.btn_clear_bans.setEnabled(False)
        self.btn_clear_bans.setToolTip(
            "Immediately clear all temporary Fail2Ban IP lockouts."
        )
        self.btn_clear_bans.clicked.connect(self._on_clear_bans)
        sec_row.addWidget(self.btn_clear_bans)
        p_layout.addLayout(sec_row)

        proxy_row = QHBoxLayout()
        proxy_row.setSpacing(6)
        proxy_row.addWidget(QLabel("Trusted Proxies:"))
        self.trusted_proxies_edit = QLineEdit(
            str(getattr(self.config_manager.settings, "remote_producer_trusted_proxies", "127.0.0.1,::1") or "")
        )
        self.trusted_proxies_edit.setPlaceholderText("127.0.0.1, ::1, 10.0.0.0/8")
        self.trusted_proxies_edit.setToolTip(
            "Comma-separated reverse proxy IPs/CIDRs (e.g. HAProxy host/subnet). "
            "X-Forwarded-For / X-Real-IP headers are trusted ONLY when the direct peer matches."
        )
        self.osk_controller.register_line_edit(
            self.trusted_proxies_edit, title="Trusted Reverse Proxy IPs / CIDRs"
        )
        self.trusted_proxies_edit.editingFinished.connect(self._on_security_settings_changed)
        proxy_row.addWidget(self.trusted_proxies_edit, stretch=1)
        p_layout.addLayout(proxy_row)

        right_col.addWidget(privacy_card)

        # SSL Certificate Management Card
        ssl_card = QFrame()
        ssl_card.setObjectName("CardFrame")
        ssl_layout = QVBoxLayout(ssl_card)
        ssl_layout.setContentsMargins(14, 12, 14, 12)
        ssl_layout.setSpacing(8)

        ssl_hdr = QLabel("3. SSL / TLS CERTIFICATE MANAGEMENT")
        ssl_hdr.setObjectName("SectionHeader")
        ssl_layout.addWidget(ssl_hdr)

        self.lbl_cert_summary = QLabel("Checking SSL certificate...")
        self.lbl_cert_summary.setWordWrap(True)
        self.lbl_cert_summary.setStyleSheet(
            "background-color: #0D1014; border: 1px solid #262C36; border-radius: 6px; "
            "padding: 8px 10px; font-family: 'DejaVu Sans Mono', monospace; font-size: 11px; color: #C9D1D9;"
        )
        ssl_layout.addWidget(self.lbl_cert_summary)

        ssl_btn_row = QHBoxLayout()
        self.btn_import_drop = QPushButton("Import Issued Cert (/storage/ssl)")
        self.btn_import_drop.setMinimumHeight(34)
        self.btn_import_drop.clicked.connect(self._on_import_drop_ssl)
        ssl_btn_row.addWidget(self.btn_import_drop)

        self.btn_regen_self_signed = QPushButton("↺ Regenerate Self-Signed Cert")
        self.btn_regen_self_signed.setMinimumHeight(34)
        self.btn_regen_self_signed.clicked.connect(self._on_regenerate_self_signed)
        ssl_btn_row.addWidget(self.btn_regen_self_signed)
        ssl_layout.addLayout(ssl_btn_row)

        cert_form = QFormLayout()
        cert_form.setSpacing(6)
        self.cert_path_edit = QLineEdit(self.config_manager.settings.ssl_cert_path or "")
        self.cert_path_edit.setPlaceholderText("Optional custom fullchain/cert.pem path")
        self.osk_controller.register_line_edit(
            self.cert_path_edit, title="Custom SSL Certificate Path (.pem / .crt)"
        )
        cert_form.addRow("Cert Path:", self.cert_path_edit)

        self.key_path_edit = QLineEdit(self.config_manager.settings.ssl_key_path or "")
        self.key_path_edit.setPlaceholderText("Optional custom privkey/key.pem path")
        self.osk_controller.register_line_edit(
            self.key_path_edit, title="Custom SSL Private Key Path (.key / .pem)"
        )
        cert_form.addRow("Key Path:", self.key_path_edit)
        ssl_layout.addLayout(cert_form)

        self.btn_apply_custom_ssl = QPushButton("Install && Apply Custom Cert Paths")
        self.btn_apply_custom_ssl.setMinimumHeight(34)
        self.btn_apply_custom_ssl.clicked.connect(self._on_apply_custom_ssl)
        ssl_layout.addWidget(self.btn_apply_custom_ssl)

        right_col.addWidget(ssl_card)
        grid.addLayout(right_col, 0, 1)
        grid.setColumnStretch(0, 11)
        grid.setColumnStretch(1, 10)
        self.tabs.addTab(session_tab, "Session, QR && SSL Setup")

        # Tab 2: Defined Local Web UI Logins (Standing Access)
        self.local_users_tab = QWidget()
        self._build_local_users_tab(self.local_users_tab)
        self.tabs.addTab(self.local_users_tab, "Web UI Local Logins")

        # Feedback Banner + Close Button
        self.feedback_label = QLabel(
            "Tip: Drop issued server.crt && server.key into the Samba share folder 'ssl/' (/storage/ssl) "
            "and click 'Import Issued Cert' to replace the default self-signed certificate."
        )
        self.feedback_label.setWordWrap(True)
        self.feedback_label.setStyleSheet("font-size: 12px; color: #58A6FF;")
        root.addWidget(self.feedback_label)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)
        close_btn = QPushButton("Done && Close")
        close_btn.setObjectName("PrimaryDialogButton")
        close_btn.setMinimumHeight(40)
        close_btn.setMinimumWidth(160)
        close_btn.clicked.connect(self.accept)
        bottom_row.addWidget(close_btn)
        root.addLayout(bottom_row)

    # ------------------------------------------------------------------
    # Refresh & Actions
    # ------------------------------------------------------------------
    def _refresh_all(self) -> None:
        self._refresh_qr_and_link()
        self._refresh_ssl_info()
        self._refresh_live_status()
        self._refresh_local_users()

    def _build_local_users_tab(self, container: QWidget) -> None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        desc = QLabel(
            "Define local Web UI accounts for standing access without needing the temporary Session ID "
            "and 6-digit PIN. Standing accounts can view all projects in /storage, create/rename/switch "
            "projects, and update teleprompter scripts live."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8B949E; font-size: 12px;")
        layout.addWidget(desc)

        row = QHBoxLayout()
        row.setSpacing(14)

        left_box = QGroupBox("Defined Local Web UI Accounts")
        left_layout = QVBoxLayout(left_box)
        self.web_users_list = QListWidget()
        self.web_users_list.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.web_users_list.setHorizontalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.web_users_list.currentItemChanged.connect(self._on_web_user_selected)
        left_layout.addWidget(self.web_users_list, stretch=1)

        self.btn_remove_web_user = QPushButton("✕ Remove Selected Account")
        self.btn_remove_web_user.setMinimumHeight(34)
        self.btn_remove_web_user.clicked.connect(self._on_remove_web_user)
        left_layout.addWidget(self.btn_remove_web_user)
        row.addWidget(left_box, stretch=1)

        right_box = QGroupBox("Add Account / Permissions / Password")
        right_layout = QVBoxLayout(right_box)
        form = QFormLayout()
        form.setSpacing(8)

        self.web_username_edit = QLineEdit()
        self.web_username_edit.setPlaceholderText("e.g. producer")
        self.osk_controller.register_line_edit(
            self.web_username_edit,
            title="Web UI Local Login Username",
            group="web_users",
        )
        form.addRow("Username:", self.web_username_edit)

        self.web_role_combo = QComboBox()
        self.web_role_combo.addItem("Admin (Full Access)", "admin")
        self.web_role_combo.addItem("Producer (Projects & Scripts)", "producer")
        self.web_role_combo.currentIndexChanged.connect(self._sync_web_role_permissions_ui)
        form.addRow("Role:", self.web_role_combo)

        self.chk_web_allow_downloads = QCheckBox("Allow File Explorer && Downloads")
        self.chk_web_allow_downloads.setChecked(True)
        self.chk_web_allow_downloads.setEnabled(False)
        form.addRow("File Access:", self.chk_web_allow_downloads)

        self.web_password_edit = QLineEdit()
        self.web_password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.web_password_edit.setPlaceholderText("Minimum 6 characters")
        self.osk_controller.register_line_edit(
            self.web_password_edit,
            title="Web UI Local Login Password",
            group="web_users",
        )
        form.addRow("Password:", self.web_password_edit)

        self.web_password_confirm_edit = QLineEdit()
        self.web_password_confirm_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.web_password_confirm_edit.setPlaceholderText("Confirm password")
        self.osk_controller.register_line_edit(
            self.web_password_confirm_edit,
            title="Confirm Web UI Password",
            group="web_users",
        )
        form.addRow("Confirm Password:", self.web_password_confirm_edit)
        right_layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.btn_add_web_user = QPushButton("+ Add Local Login")
        self.btn_add_web_user.setMinimumHeight(36)
        self.btn_add_web_user.setStyleSheet(
            "background-color: #238636; color: #FFFFFF; font-weight: bold;"
        )
        self.btn_add_web_user.clicked.connect(self._on_add_web_user)
        btn_row.addWidget(self.btn_add_web_user)

        self.btn_save_web_perms = QPushButton("Save Role && Permissions")
        self.btn_save_web_perms.setMinimumHeight(36)
        self.btn_save_web_perms.clicked.connect(self._on_save_web_permissions)
        btn_row.addWidget(self.btn_save_web_perms)

        self.btn_change_web_pw = QPushButton("Update Password")
        self.btn_change_web_pw.setMinimumHeight(36)
        self.btn_change_web_pw.clicked.connect(self._on_change_web_password)
        btn_row.addWidget(self.btn_change_web_pw)
        right_layout.addLayout(btn_row)

        self.web_users_status_label = QLabel("")
        self.web_users_status_label.setWordWrap(True)
        right_layout.addWidget(self.web_users_status_label)
        right_layout.addStretch(1)
        row.addWidget(right_box, stretch=1)

        layout.addLayout(row, stretch=1)

    def _sync_web_role_permissions_ui(self) -> None:
        if not hasattr(self, "web_role_combo") or not hasattr(self, "chk_web_allow_downloads"):
            return
        role = str(self.web_role_combo.currentData() or "admin")
        if role == "admin":
            self.chk_web_allow_downloads.setChecked(True)
            self.chk_web_allow_downloads.setEnabled(False)
        else:
            self.chk_web_allow_downloads.setEnabled(True)

    def _refresh_local_users(self) -> None:
        if not hasattr(self, "web_users_list"):
            return
        self.web_users_list.clear()
        for entry in self.remote_server.web_user_manager.list_users():
            uname = str(entry.get("username") or "")
            role = str(entry.get("role") or "admin").upper()
            can_dl = role == "ADMIN" or bool(entry.get("can_download_files"))
            label = f"{uname}  [{role} • Files: {'ON' if can_dl else 'OFF'}]"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, uname)
            self.web_users_list.addItem(item)

    def _on_web_user_selected(
        self, current: Optional[QListWidgetItem], _previous: Optional[QListWidgetItem] = None
    ) -> None:
        if current is None:
            return
        uname = str(current.data(Qt.ItemDataRole.UserRole) or current.text()).strip()
        if not uname:
            return
        self.web_username_edit.setText(uname)
        acct = self.remote_server.web_user_manager.get_user(uname)
        if acct is not None:
            role_idx = self.web_role_combo.findData(acct.role)
            if role_idx >= 0:
                self.web_role_combo.setCurrentIndex(role_idx)
            self.chk_web_allow_downloads.setChecked(acct.effective_can_download_files)
            self._sync_web_role_permissions_ui()

    def _set_web_users_status(self, msg: str, error: bool = False) -> None:
        color = "#F85149" if error else "#3FB950"
        self.web_users_status_label.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.web_users_status_label.setText(msg)

    def _on_add_web_user(self) -> None:
        uname = self.web_username_edit.text().strip()
        pw = self.web_password_edit.text()
        pw2 = self.web_password_confirm_edit.text()
        if pw != pw2:
            self._set_web_users_status("Passwords do not match.", error=True)
            return
        role = str(self.web_role_combo.currentData() or "admin")
        can_dl = True if role == "admin" else bool(self.chk_web_allow_downloads.isChecked())
        ok, msg = self.remote_server.web_user_manager.add_user(
            uname, pw, role=role, can_download_files=can_dl
        )
        self._set_web_users_status(msg, error=not ok)
        if ok:
            self.web_password_edit.clear()
            self.web_password_confirm_edit.clear()
            self._refresh_local_users()

    def _on_save_web_permissions(self) -> None:
        item = self.web_users_list.currentItem()
        uname = self.web_username_edit.text().strip()
        if not uname and item is not None:
            uname = str(item.data(Qt.ItemDataRole.UserRole) or item.text()).strip()
        if not uname:
            self._set_web_users_status("Select a local account first.", error=True)
            return
        next_role = str(self.web_role_combo.currentData() or "admin")
        next_dl = True if next_role == "admin" else bool(self.chk_web_allow_downloads.isChecked())

        existing = self.remote_server.web_user_manager.get_user(uname)
        if existing is not None and existing.role == "admin" and next_role == "producer":
            admin_count = sum(
                1
                for u in self.remote_server.web_user_manager.list_users()
                if u.get("role") == "admin"
            )
            if admin_count <= 1:
                self._set_web_users_status(
                    "Cannot demote the last remaining administrator account.",
                    error=True,
                )
                return

        ok, msg = self.remote_server.web_user_manager.update_user_permissions(
            uname, role=next_role, can_download_files=next_dl
        )
        self._set_web_users_status(msg, error=not ok)
        if ok:
            self._refresh_local_users()

    def _on_change_web_password(self) -> None:
        uname = self.web_username_edit.text().strip()
        pw = self.web_password_edit.text()
        pw2 = self.web_password_confirm_edit.text()
        if pw != pw2:
            self._set_web_users_status("Passwords do not match.", error=True)
            return
        ok, msg = self.remote_server.web_user_manager.change_password(uname, pw)
        self._set_web_users_status(msg, error=not ok)
        if ok:
            self.web_password_edit.clear()
            self.web_password_confirm_edit.clear()

    def _on_remove_web_user(self) -> None:
        item = self.web_users_list.currentItem()
        if item is not None:
            uname = str(item.data(Qt.ItemDataRole.UserRole) or item.text()).strip()
        else:
            uname = self.web_username_edit.text().strip()
        if not uname:
            self._set_web_users_status("Select a local account to remove first.", error=True)
            return
        reply = QMessageBox.question(
            self,
            "Confirm Remove Local Login",
            f"Remove standing Web UI access for '{uname}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        ok, msg = self.remote_server.web_user_manager.remove_user(uname)
        self._set_web_users_status(msg, error=not ok)
        if ok:
            self.web_username_edit.clear()
            self._refresh_local_users()

    def _refresh_qr_and_link(self) -> None:
        host = self.host_combo.currentData() or self.remote_server.get_primary_host()
        include_token = self.chk_embed_token.isChecked()
        url = self.remote_server.get_session_url(
            include_invite_token=include_token, host_override=str(host)
        )
        self.link_edit.setText(url)
        self.qr_widget.set_url(url)
        self._displayed_session_id = self.remote_server.session.session_id
        self.lbl_session_id.setText(f"Session ID: {self.remote_server.session.session_id}")
        self.lbl_passcode.setText(
            f"Session Passcode (PIN): {self.remote_server.session.session_passcode}"
        )

    def _refresh_ssl_info(self) -> None:
        info = self.remote_server.certificate_info
        mode_label = "Self-Signed (Default)" if info.mode == "self-signed" else "Issued / Custom Certificate"
        valid_str = "✓ Valid" if info.valid else f"⚠ {info.error or 'Invalid'}"
        sans = ", ".join(info.san_entries[:4]) if info.san_entries else "localhost"
        lines = [
            f"Status: {valid_str}  |  Mode: {mode_label}",
            f"Subject: {info.subject or 'CN=Alpine-Recording-Station'}",
            f"SANs: {sans}",
            f"Expires: {info.not_after or 'N/A'}",
            f"SHA-256: {info.fingerprint_sha256[:35]}..." if info.fingerprint_sha256 else "SHA-256: --",
        ]
        self.lbl_cert_summary.setText("\n".join(lines))

    def _refresh_live_status(self) -> None:
        running_now = bool(self.remote_server.is_running)
        port_now = int(self.remote_server.port)
        sid_now = self.remote_server.session.session_id
        if (
            sid_now != self._displayed_session_id
            or running_now != self._displayed_running
            or port_now != self._displayed_port
        ):
            with QSignalBlocker(self.chk_enable_server):
                self.chk_enable_server.setChecked(running_now)
            if not self.spin_port.hasFocus():
                with QSignalBlocker(self.spin_port):
                    self.spin_port.setValue(port_now)
            self._displayed_running = running_now
            self._displayed_port = port_now
            self._refresh_qr_and_link()

        if self.remote_server.is_running:
            count = self.remote_server.connected_client_count
            if self.audio_engine.remote_talkback_active:
                self.status_badge.setText(
                    f"⚡ Producer Talkback ON AIR ({count} Connected)"
                )
                self.status_badge.setStyleSheet(
                    "background-color: #3B2300; color: #FFDF5D; border: 1px solid #F0883E; "
                    "border-radius: 6px; padding: 5px 12px; font-size: 12px; font-weight: 700;"
                )
            elif count > 0:
                self.status_badge.setText(
                    f"● HTTPS Active (:{self.remote_server.port}) — {count} Producer(s) Connected"
                )
                self.status_badge.setStyleSheet(
                    "background-color: #0F2D1E; color: #7EE787; border: 1px solid #2EA043; "
                    "border-radius: 6px; padding: 5px 12px; font-size: 12px; font-weight: 700;"
                )
            else:
                self.status_badge.setText(
                    f"◎ HTTPS Ready on Port {self.remote_server.port} — Waiting for Producer"
                )
                self.status_badge.setStyleSheet(
                    "background-color: #161F2C; color: #79C0FF; border: 1px solid #388BFD; "
                    "border-radius: 6px; padding: 5px 12px; font-size: 12px; font-weight: 700;"
                )
        else:
            self.status_badge.setText("○ Server Disabled (Independent Studio Mode)")
            self.status_badge.setStyleSheet(
                "background-color: #21262D; color: #8B949E; border: 1px solid #30363D; "
                "border-radius: 6px; padding: 5px 12px; font-size: 12px; font-weight: 700;"
            )

        if self.audio_engine.is_talent_mic_live_to_producer:
            self.lbl_privacy_status.setText(
                "◉ Status: Talent Mic is LIVE to connected remote producers. "
                "You can also mute or hold-to-cough anytime from the main Studio Deck [B]."
            )
            self.lbl_privacy_status.setStyleSheet("font-size: 12px; color: #7EE787;")
        else:
            self.lbl_privacy_status.setText(
                "○ Status: Talent Mic is MUTED for privacy / cough. Remote producers receive "
                "silence while your local recording continues uninterrupted."
            )
            self.lbl_privacy_status.setStyleSheet("font-size: 12px; color: #FFA198;")

        banned_ips = self.remote_server.rate_limiter.get_banned_summary()
        ban_count = len(banned_ips)
        label = f"Unlock IPs ({ban_count})"
        if self.btn_clear_bans.text() != label:
            self.btn_clear_bans.setText(label)
        self.btn_clear_bans.setEnabled(ban_count > 0)
        if ban_count > 0:
            self.btn_clear_bans.setStyleSheet(
                "background-color: #3D1A1A; color: #FFA198; border: 1px solid #F85149; "
                "border-radius: 6px; padding: 4px 10px; font-weight: 700;"
            )
        else:
            self.btn_clear_bans.setStyleSheet("")

    def _on_toggle_server(self, checked: bool) -> None:
        port = int(self.spin_port.value())
        self.config_manager.settings.remote_producer_enabled = bool(checked)
        self.config_manager.settings.remote_producer_port = port
        self.config_manager.save(commit_lbu=True)
        if checked:
            ok = self.remote_server.start(port=port)
            if ok:
                self.feedback_label.setText(
                    f"✓ Remote Producer HTTPS server started on port {self.remote_server.port}."
                )
            else:
                self.feedback_label.setText(
                    "⚠ Could not bind HTTPS server port. Check if another process is using that port."
                )
        else:
            self.remote_server.stop()
            self.feedback_label.setText(
                "Remote Producer server stopped. Station is operating independently."
            )
        self._refresh_all()

    def _on_port_changed(self, value: int) -> None:
        self.config_manager.settings.remote_producer_port = int(value)
        self.config_manager.save(commit_lbu=True)
        if self.remote_server.is_running:
            self.remote_server.stop()
            self.remote_server.start(port=int(value))
        self._refresh_all()

    def _on_rotate_session(self) -> None:
        self.remote_server.rotate_session()
        self._refresh_qr_and_link()
        self.feedback_label.setText(
            f"✓ Session rotated to {self.remote_server.session.session_id}. "
            "Previous QR codes, links, and connected sessions have been revoked."
        )

    def _on_copy_link(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.link_edit.text())
            self.feedback_label.setText("✓ Session HTTPS link copied to clipboard.")

    def _on_toggle_talent_mic_send(self, checked: bool) -> None:
        self.audio_engine.set_talent_mic_send_enabled(bool(checked))
        self.config_manager.settings.remote_producer_send_talent_mic = bool(checked)
        self.config_manager.save(commit_lbu=True)
        self._refresh_live_status()

    def _on_toggle_allow_project_rename(self, checked: bool) -> None:
        self.config_manager.settings.remote_producer_allow_project_rename = bool(checked)
        self.config_manager.save(commit_lbu=True)
        self.remote_server.broadcast_state_snapshot()
        if checked:
            self.feedback_label.setText(
                "✓ Remote Producer can now update the active Project Name when idle."
            )
        else:
            self.feedback_label.setText(
                "Remote Producer Project Name editing disabled."
            )

    def _on_toggle_allow_guest_downloads(self, checked: bool) -> None:
        self.config_manager.settings.remote_producer_allow_guest_downloads = bool(checked)
        self.config_manager.save(commit_lbu=True)
        self.remote_server.broadcast_state_snapshot()
        if checked:
            self.feedback_label.setText(
                "✓ Session guests can now browse and download files from the active project folder."
            )
        else:
            self.feedback_label.setText(
                "Session guest file downloads disabled."
            )

    def _on_security_settings_changed(self, *_args) -> None:
        max_attempts = max(1, min(20, int(self.spin_max_attempts.value())))
        ban_minutes = max(1, min(1440, int(self.spin_ban_minutes.value())))
        trusted_proxies = self.trusted_proxies_edit.text().strip()

        self.config_manager.settings.remote_producer_max_login_attempts = max_attempts
        self.config_manager.settings.remote_producer_ban_duration_sec = ban_minutes * 60
        self.config_manager.settings.remote_producer_trusted_proxies = trusted_proxies
        self.config_manager.save(commit_lbu=True)
        self.remote_server.reload_security_settings()
        self.feedback_label.setText(
            f"✓ Security updated: Fail2Ban max {max_attempts} attempt(s), "
            f"{ban_minutes} min base ban."
        )

    def _on_clear_bans(self) -> None:
        cleared = self.remote_server.clear_login_bans()
        self._refresh_live_status()
        if cleared:
            self.feedback_label.setText(
                f"✓ Cleared {cleared} active Fail2Ban IP lockout(s) / failure counter(s)."
            )
        else:
            self.feedback_label.setText("No active Fail2Ban IP lockouts to clear.")

    def _on_import_drop_ssl(self) -> None:
        ok, msg = self.remote_server.ssl_manager.import_from_drop_dir()
        if ok:
            self.config_manager.settings.ssl_cert_path = ""
            self.config_manager.settings.ssl_key_path = ""
            self.config_manager.save(commit_lbu=True)
            self.cert_path_edit.setText("")
            self.key_path_edit.setText("")
            self.remote_server.reload_ssl_certificates()
            self.feedback_label.setText(f"✓ {msg}")
        else:
            self.feedback_label.setText(f"⚠ {msg}")
        self._refresh_ssl_info()

    def _on_regenerate_self_signed(self) -> None:
        ok, msg = self.remote_server.ssl_manager.ensure_certificates(force_regenerate=True)
        if ok:
            self.config_manager.settings.ssl_cert_path = ""
            self.config_manager.settings.ssl_key_path = ""
            self.config_manager.save(commit_lbu=True)
            self.cert_path_edit.setText("")
            self.key_path_edit.setText("")
            self.remote_server.reload_ssl_certificates()
            self.feedback_label.setText(f"✓ {msg}")
        else:
            self.feedback_label.setText(f"⚠ {msg}")
        self._refresh_ssl_info()

    def _on_apply_custom_ssl(self) -> None:
        cpath = self.cert_path_edit.text().strip()
        kpath = self.key_path_edit.text().strip()
        if not cpath or not kpath:
            self.feedback_label.setText(
                "⚠ Enter both a certificate path and private key path, or use Import (/storage/ssl)."
            )
            return
        ok, msg = self.remote_server.ssl_manager.install_custom_certificate(
            Path(cpath), Path(kpath)
        )
        if ok:
            self.config_manager.settings.ssl_cert_path = ""
            self.config_manager.settings.ssl_key_path = ""
            self.config_manager.save(commit_lbu=True)
            self.remote_server.reload_ssl_certificates()
            self.feedback_label.setText(f"✓ {msg}")
        else:
            self.feedback_label.setText(f"⚠ {msg}")
        self._refresh_ssl_info()
