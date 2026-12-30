"""Talent Teleprompter popup window with compact studio controls, rich text, and direct/autoscroll modes."""

from __future__ import annotations

import logging
import math
import time
from typing import Callable, Optional

from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAbstractTextDocumentLayout,
    QColor,
    QFont,
    QFontMetricsF,
    QKeyEvent,
    QPainter,
    QPalette,
    QPen,
    QPolygonF,
    QResizeEvent,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QAbstractScrollArea,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.audio_engine import AudioEngine
from app.config_manager import ConfigManager, sanitize_project_name
from app.prompter_engine import (
    BLANK_LINE_PLACEHOLDER,
    DEFAULT_AUTOSCROLL_SPEED,
    DEFAULT_PROMPTER_FONT_SIZE,
    MAX_AUTOSCROLL_SPEED,
    MAX_PROMPTER_FONT_SIZE,
    MIN_AUTOSCROLL_SPEED,
    MIN_PROMPTER_FONT_SIZE,
    PROMPTER_GUIDE_RATIO,
    WHEEL_SPEED_STEP,
    PaperRollMetrics,
    PrompterScrollController,
    PrompterTracker,
    ScriptAnchor,
    compute_paper_roll_metrics,
    sanitize_script_html,
)
from app.ui.styles import (
    build_main_stylesheet,
    build_pause_record_button_style,
    build_record_button_style,
    build_scrollbar_stylesheet,
    build_talkback_button_style,
    compute_scale_factor,
)

logger = logging.getLogger("AlpineRecorder.PrompterDialog")


class _MiniVuBar(QWidget):
    """Compact horizontal level indicator for the Prompter status bar."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._peak_db: float = -60.0
        self._rms_db: float = -60.0
        self._muted: bool = False
        self.setFixedSize(110, 18)

    def set_levels(self, peak_db: float, rms_db: float, muted: bool = False) -> None:
        self._peak_db = max(-60.0, min(0.0, float(peak_db)))
        self._rms_db = max(-60.0, min(0.0, float(rms_db)))
        self._muted = bool(muted)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        r = self.rect().adjusted(0, 2, 0, -2)
        p.fillRect(r, QColor("#0D1014"))
        p.setPen(QPen(QColor("#30363D"), 1))
        p.drawRect(r.adjusted(0, 0, -1, -1))

        if not self._muted:
            norm = (self._peak_db + 60.0) / 60.0
            fill_w = max(0, int(round((r.width() - 2) * norm)))
            if fill_w > 0:
                if self._peak_db >= -6.0:
                    col = QColor("#F85149")
                elif self._peak_db >= -18.0:
                    col = QColor("#F0B72F")
                else:
                    col = QColor("#3FB950")
                p.fillRect(r.left() + 1, r.top() + 1, fill_w, r.height() - 2, col)
        else:
            p.setPen(QColor("#FFA198"))
            f = p.font()
            f.setPointSize(8)
            f.setBold(True)
            p.setFont(f)
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "MUTED")
        p.end()


class _PrompterTextView(QAbstractScrollArea):
    """Sub-pixel paper-roll teleprompter canvas with virtual ~ lead-in/lead-out and speed HUD."""

    wheel_delta = pyqtSignal(int, bool)              # (angle_y, ctrl_held)
    word_clicked = pyqtSignal(int)                   # char_offset
    middle_clicked = pyqtSignal()                    # quick stop / zero velocity
    manual_scroll_changed = pyqtSignal(float)        # scroll_y after scrollbar drag or touch pan
    layout_metrics_changed = pyqtSignal(float, float)  # (max_scroll_y, lead_in_shift)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._doc = QTextDocument(self)
        self._doc.setDocumentMargin(4.0)
        self._pad_left = 36
        self._pad_right = 18
        self._guide_ratio = PROMPTER_GUIDE_RATIO
        self._metrics: PaperRollMetrics = compute_paper_roll_metrics(
            500.0, 0.0, 48.0, guide_ratio=self._guide_ratio
        )
        self._scroll_y: float = 0.0
        self._syncing_scrollbar: bool = False
        self._extra_selections: list[QAbstractTextDocumentLayout.Selection] = []

        self._hud_text: str = ""
        self._hud_color: str = "#79C0FF"
        self._hud_visible: bool = False

        self._drag_active: bool = False
        self._drag_start_pos: QPoint = QPoint()
        self._drag_start_scroll_y: float = 0.0
        self._drag_moved: bool = False

        vp = self.viewport()
        if vp is not None:
            vp.setAutoFillBackground(False)
            vp.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    @property
    def scroll_y(self) -> float:
        return self._scroll_y

    @property
    def metrics(self) -> PaperRollMetrics:
        return self._metrics

    @property
    def read_line_start_scroll_y(self) -> float:
        return self._metrics.read_line_start_scroll_y

    def document(self) -> QTextDocument:
        return self._doc

    def setHtml(self, html_str: str) -> None:
        self._doc.setHtml(str(html_str or ""))
        self._recompute_layout()

    def toPlainText(self) -> str:
        return self._doc.toPlainText()

    def toHtml(self) -> str:
        return self._doc.toHtml()

    def setFont(self, font: QFont) -> None:
        smooth_font = QFont(font)
        smooth_font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        smooth_font.setStyleStrategy(
            QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.PreferQuality
        )
        super().setFont(smooth_font)
        self._doc.setDefaultFont(smooth_font)
        self._recompute_layout()

    def setExtraSelections(self, selections) -> None:
        converted: list[QAbstractTextDocumentLayout.Selection] = []
        for item in selections or ():
            if isinstance(item, QAbstractTextDocumentLayout.Selection):
                converted.append(item)
            else:
                sel = QAbstractTextDocumentLayout.Selection()
                sel.cursor = item.cursor
                sel.format = item.format
                converted.append(sel)
        self._extra_selections = converted
        vp = self.viewport()
        if vp is not None:
            vp.update()

    def set_speed_hud(self, text: str, color: str, visible: bool) -> None:
        t = str(text or "")
        c = str(color or "#79C0FF")
        v = bool(visible)
        if t == self._hud_text and c == self._hud_color and v == self._hud_visible:
            return
        self._hud_text = t
        self._hud_color = c
        self._hud_visible = v
        vp = self.viewport()
        if vp is not None:
            vp.update()

    def set_scroll_y(self, y: float) -> None:
        clamped = max(0.0, min(self._metrics.max_scroll_y, float(y)))
        self._scroll_y = clamped
        sb = self.verticalScrollBar()
        if sb is not None:
            target_int = int(round(clamped))
            if sb.value() != target_int:
                self._syncing_scrollbar = True
                try:
                    sb.setValue(target_int)
                finally:
                    self._syncing_scrollbar = False
        vp = self.viewport()
        if vp is not None:
            vp.update()

    def _content_width(self) -> float:
        vp = self.viewport()
        vp_w = float(vp.width()) if vp is not None else float(self.width())
        return max(120.0, vp_w - self._pad_left - self._pad_right)

    def _first_content_y(self) -> float:
        first_block = self._doc.firstBlock()
        if not first_block.isValid():
            return 0.0
        doc_layout = self._doc.documentLayout()
        if doc_layout is None:
            return 0.0
        rect = doc_layout.blockBoundingRect(first_block)
        return max(0.0, float(rect.top()))

    def _recompute_layout(self) -> float:
        vp = self.viewport()
        vp_h = float(vp.height()) if (vp is not None and vp.height() > 0) else max(120.0, float(self.height()))
        content_w = self._content_width()
        self._doc.setTextWidth(content_w)

        doc_h = max(0.0, float(self._doc.size().height()))
        fm = QFontMetricsF(self._doc.defaultFont())
        line_h = max(18.0, float(fm.lineSpacing()))
        first_y = self._first_content_y()

        old_top_lead = self._metrics.top_lead_in_px
        self._metrics = compute_paper_roll_metrics(
            viewport_height=vp_h,
            document_height=doc_h,
            line_height=line_h,
            guide_ratio=self._guide_ratio,
            first_content_y=first_y,
        )
        lead_in_shift = self._metrics.top_lead_in_px - old_top_lead

        sb = self.verticalScrollBar()
        if sb is not None:
            sb_max = int(math.ceil(self._metrics.max_scroll_y))
            self._syncing_scrollbar = True
            try:
                sb.setRange(0, sb_max)
                sb.setPageStep(max(1, int(round(vp_h * 0.85))))
                sb.setSingleStep(max(12, int(round(line_h))))
            finally:
                self._syncing_scrollbar = False

        self.layout_metrics_changed.emit(self._metrics.max_scroll_y, lead_in_shift)
        if vp is not None:
            vp.update()
        return lead_in_shift

    def document_y_for_char_offset(self, char_offset: int) -> float:
        doc_chars = max(1, self._doc.characterCount())
        pos = max(0, min(int(char_offset), doc_chars - 1))
        block = self._doc.findBlock(pos)
        if not block.isValid():
            return self._first_content_y()
        doc_layout = self._doc.documentLayout()
        if doc_layout is None:
            return self._first_content_y()
        block_rect = doc_layout.blockBoundingRect(block)
        layout = block.layout()
        if layout is not None:
            line = layout.lineForTextPosition(max(0, pos - block.position()))
            if line.isValid():
                return float(block_rect.top() + line.y())
        return float(block_rect.top())

    def char_offset_for_viewport_point(self, pt: QPoint) -> Optional[int]:
        doc_x = max(0.0, float(pt.x()) - self._pad_left)
        doc_y = self._metrics.viewport_y_to_doc_y(float(pt.y()), self._scroll_y)
        if doc_y < self._metrics.first_content_y:
            return None
        doc_layout = self._doc.documentLayout()
        if doc_layout is None:
            return 0
        hit = doc_layout.hitTest(QPointF(doc_x, doc_y), Qt.HitTestAccuracy.FuzzyHit)
        if hit < 0:
            return 0
        return int(hit)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._recompute_layout()

    def scrollContentsBy(self, _dx: int, _dy: int) -> None:
        if self._syncing_scrollbar:
            return
        sb = self.verticalScrollBar()
        if sb is None:
            return
        self._scroll_y = max(0.0, min(self._metrics.max_scroll_y, float(sb.value())))
        self.manual_scroll_changed.emit(self._scroll_y)
        vp = self.viewport()
        if vp is not None:
            vp.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta_y = int(event.angleDelta().y())
        if delta_y == 0:
            pixel_y = int(event.pixelDelta().y())
            if pixel_y != 0:
                delta_y = pixel_y * 3
        ctrl_held = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if delta_y != 0:
            self.wheel_delta.emit(delta_y, ctrl_held)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self.middle_clicked.emit()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_active = True
            self._drag_moved = False
            self._drag_start_pos = event.position().toPoint()
            self._drag_start_scroll_y = self._scroll_y
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_active and (event.buttons() & Qt.MouseButton.LeftButton):
            pt = event.position().toPoint()
            dy = pt.y() - self._drag_start_pos.y()
            if not self._drag_moved and abs(dy) >= 8:
                self._drag_moved = True
            if self._drag_moved:
                new_y = max(
                    0.0,
                    min(self._metrics.max_scroll_y, self._drag_start_scroll_y - float(dy)),
                )
                self.set_scroll_y(new_y)
                self.manual_scroll_changed.emit(self._scroll_y)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_active:
            was_drag = self._drag_moved
            self._drag_active = False
            self._drag_moved = False
            if not was_drag:
                char_pos = self.char_offset_for_viewport_point(event.position().toPoint())
                self.word_clicked.emit(0 if char_pos is None else char_pos)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        vp = self.viewport()
        if vp is None:
            return
        vp_w = float(vp.width())
        vp_h = float(vp.height())
        content_w = self._content_width()
        line_h = self._metrics.line_height
        guide_y = self._metrics.guide_y

        p = QPainter(vp)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # 1. Background
        p.fillRect(vp.rect(), QColor("#090C10"))

        # 2. Subtle reading-zone highlight band
        p.fillRect(QRectF(0.0, guide_y, vp_w, line_h), QColor(88, 166, 255, 16))

        # 3. Virtual blank-line (~) lead-in and lead-out placeholders
        top_ys, bottom_ys = self._metrics.compute_placeholder_line_ys(self._scroll_y)
        p.setFont(self._doc.defaultFont())
        if top_ys:
            p.setPen(QColor(121, 192, 255, 115))
            for y in top_ys:
                p.drawText(
                    QRectF(float(self._pad_left), y, content_w, line_h),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    BLANK_LINE_PLACEHOLDER,
                )
        if bottom_ys:
            p.setPen(QColor(110, 118, 129, 95))
            for y in bottom_ys:
                p.drawText(
                    QRectF(float(self._pad_left), y, content_w, line_h),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    BLANK_LINE_PLACEHOLDER,
                )

        # 4. Rich-text script document at exact floating-point offset
        doc_top_y = self._metrics.doc_top_y(self._scroll_y)
        p.save()
        p.translate(float(self._pad_left), doc_top_y)
        ctx = QAbstractTextDocumentLayout.PaintContext()
        pal = QPalette()
        pal.setColor(QPalette.ColorRole.Text, QColor("#F0F6FC"))
        ctx.palette = pal
        ctx.clip = QRectF(
            -4.0,
            self._metrics.viewport_y_to_doc_y(0.0, self._scroll_y) - 4.0,
            content_w + 8.0,
            vp_h + 8.0,
        )
        if self._extra_selections:
            ctx.selections = self._extra_selections
        doc_layout = self._doc.documentLayout()
        if doc_layout is not None:
            doc_layout.draw(p, ctx)
        p.restore()

        # 5. Reading guide line & inward edge pointers
        p.setPen(QPen(QColor(88, 166, 255, 85), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(0.0, guide_y), QPointF(vp_w, guide_y))

        center_y = guide_y + line_h * 0.5
        p.setBrush(QColor("#58A6FF"))
        p.setPen(Qt.PenStyle.NoPen)
        left_tri = QPolygonF(
            [
                QPointF(0.0, center_y - 9.0),
                QPointF(10.0, center_y),
                QPointF(0.0, center_y + 9.0),
            ]
        )
        right_tri = QPolygonF(
            [
                QPointF(vp_w, center_y - 9.0),
                QPointF(vp_w - 10.0, center_y),
                QPointF(vp_w, center_y + 9.0),
            ]
        )
        p.drawPolygon(left_tri)
        p.drawPolygon(right_tri)

        # 6. Optional translucent top-right live speed HUD pill
        if self._hud_visible and self._hud_text:
            hud_font = QFont("DejaVu Sans Mono", 11)
            hud_font.setBold(True)
            p.setFont(hud_font)
            fm = QFontMetricsF(hud_font)
            pad_x = 12.0
            pad_y = 6.0
            tw = fm.horizontalAdvance(self._hud_text)
            th = fm.height()
            pill_w = tw + pad_x * 2.0
            pill_h = th + pad_y * 2.0
            pill_rect = QRectF(vp_w - pill_w - 14.0, 12.0, pill_w, pill_h)
            accent = QColor(self._hud_color)
            p.setBrush(QColor(13, 16, 20, 215))
            p.setPen(QPen(accent, 1.25))
            p.drawRoundedRect(pill_rect, 7.0, 7.0)
            p.setPen(accent)
            p.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, self._hud_text)

        p.end()


class PrompterDialog(QDialog):
    """Full-featured talent Teleprompter popup window tied to the Studio Deck & Remote Producer."""

    _external_script_signal = pyqtSignal(str, str)  # (project_name, html_content)

    def __init__(
        self,
        config_manager: ConfigManager,
        audio_engine: AudioEngine,
        on_record_clicked: Callable[[], None],
        on_pause_clicked: Callable[[], None],
        on_talkback_pressed: Callable[[], None],
        on_talkback_released: Callable[[], None],
        on_cough_pressed: Callable[[], None],
        on_cough_released: Callable[[], None],
        on_script_saved_locally: Optional[Callable[[str, str], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.config_manager = config_manager
        self.audio_engine = audio_engine
        self._on_record_clicked = on_record_clicked
        self._on_pause_clicked = on_pause_clicked
        self._on_talkback_pressed = on_talkback_pressed
        self._on_talkback_released = on_talkback_released
        self._on_cough_pressed = on_cough_pressed
        self._on_cough_released = on_cough_released
        self._on_script_saved_locally = on_script_saved_locally

        self.setWindowTitle("Studio Script Prompter")
        self.setModal(False)
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        if parent is not None and parent.width() >= 640:
            pw, ph = parent.width(), parent.height()
            self._scale = compute_scale_factor(pw, ph)
            self.resize(max(780, int(pw * 0.96)), max(500, int(ph * 0.94)))
        else:
            self._scale = 1.0
            self.resize(1100, 720)

        s = self.config_manager.settings
        self._font_size: int = max(
            MIN_PROMPTER_FONT_SIZE,
            min(MAX_PROMPTER_FONT_SIZE, int(getattr(s, "prompter_font_size", DEFAULT_PROMPTER_FONT_SIZE) or DEFAULT_PROMPTER_FONT_SIZE)),
        )
        self._scroll_mode: str = (
            "autoscroll"
            if str(getattr(s, "prompter_scroll_mode", "direct") or "direct").lower() == "autoscroll"
            else "direct"
        )
        self._default_cruise_speed: float = max(
            MIN_AUTOSCROLL_SPEED,
            min(MAX_AUTOSCROLL_SPEED, float(getattr(s, "prompter_autoscroll_speed", DEFAULT_AUTOSCROLL_SPEED) or DEFAULT_AUTOSCROLL_SPEED)),
        )
        self._autoscroll_speed: float = self._default_cruise_speed
        self._autoscroll_running: bool = False
        self._scroll_ctrl = PrompterScrollController()
        self._active_project: str = sanitize_project_name(s.project_name)
        self._current_html: str = ""
        self._has_script_content: bool = False
        self._is_editing_local: bool = False
        self._pre_edit_anchor: Optional[ScriptAnchor] = None
        self._talkback_key_held: bool = False
        self._cough_key_held: bool = False
        self._last_scroll_tick_mono: float = time.monotonic()
        self._last_tracker_sync_mono: float = 0.0

        self.tracker = PrompterTracker()

        self._external_script_signal.connect(self._apply_external_script_update)

        self._ui_built = False
        self._build_ui()
        self._ui_built = True
        self.setStyleSheet(build_main_stylesheet(self._scale))
        self._apply_script_view_style()
        self._apply_font_size()
        self._update_mode_controls()

        self.load_script_for_project(self._active_project, preserve_position=False)

        # 50ms UI sync timer (status badges, buttons, VU) + 16ms smooth 60 FPS scroll timer
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(50)
        self._status_timer.timeout.connect(self._sync_studio_status)
        self._status_timer.start()

        self._scroll_timer = QTimer(self)
        self._scroll_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._scroll_timer.setInterval(16)
        self._scroll_timer.timeout.connect(self._on_autoscroll_tick)
        self._scroll_timer.start()

        self._sync_studio_status()

    # ------------------------------------------------------------------
    # UI Construction (Compact Status & Controls + Maximum Script Area)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # 1. Compact Critical Studio Status & Transport Bar
        top_bar = QFrame()
        top_bar.setStyleSheet(
            "QFrame { background-color: #161B22; border: 1px solid #30363D; border-radius: 8px; }"
        )
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(10, 6, 10, 6)
        top_layout.setSpacing(8)

        self.state_pill = QLabel("● STANDBY")
        self.state_pill.setStyleSheet(
            "border: 1px solid #30363D; border-radius: 5px; padding: 4px 10px; "
            "background-color: #0D1014; color: #8B949E; font-weight: 700; font-size: 12px;"
        )
        top_layout.addWidget(self.state_pill)

        self.timer_label = QLabel("00:00:00.0")
        self.timer_label.setStyleSheet(
            "border: none; font-family: 'DejaVu Sans Mono', monospace; "
            "font-size: 16px; font-weight: 700; color: #F0F6FC; padding: 0 4px;"
        )
        top_layout.addWidget(self.timer_label)

        self.mini_vu = _MiniVuBar(top_bar)
        top_layout.addWidget(self.mini_vu)

        self.project_badge = QLabel(f"Project: {self._active_project}")
        self.project_badge.setStyleSheet(
            "border: 1px solid #262C36; border-radius: 5px; padding: 3px 8px; "
            "background-color: #0D1014; color: #79C0FF; font-size: 11px; font-weight: 600;"
        )
        top_layout.addWidget(self.project_badge)

        top_layout.addStretch(1)

        # Smaller versions of critical studio transport buttons
        btn_h = max(34, int(round(38 * self._scale)))

        self.record_btn = QPushButton("● Record")
        self.record_btn.setFixedHeight(btn_h)
        self.record_btn.setMinimumWidth(max(96, int(round(104 * self._scale))))
        self.record_btn.setToolTip("Start / Stop Recording [R]")
        self.record_btn.clicked.connect(self._on_record_clicked)
        top_layout.addWidget(self.record_btn)

        self.pause_btn = QPushButton("❚❚ Pause")
        self.pause_btn.setFixedHeight(btn_h)
        self.pause_btn.setMinimumWidth(max(88, int(round(94 * self._scale))))
        self.pause_btn.setToolTip("Pause / Resume Recording [P]")
        self.pause_btn.clicked.connect(self._on_pause_clicked)
        top_layout.addWidget(self.pause_btn)

        self.talkback_btn = QPushButton("◉ Talkback")
        self.talkback_btn.setFixedHeight(btn_h)
        self.talkback_btn.setMinimumWidth(max(102, int(round(110 * self._scale))))
        self.talkback_btn.setToolTip("Talkback: Click/Latch when idle, Hold PTT when recording [T]")
        self.talkback_btn.pressed.connect(self._on_talkback_pressed)
        self.talkback_btn.released.connect(self._on_talkback_released)
        top_layout.addWidget(self.talkback_btn)

        self.cough_btn = QPushButton("◉ Cough")
        self.cough_btn.setFixedHeight(btn_h)
        self.cough_btn.setMinimumWidth(max(90, int(round(96 * self._scale))))
        self.cough_btn.setToolTip("Hold [B] for Cough Mute, or click to toggle Mute")
        self.cough_btn.pressed.connect(self._on_cough_pressed)
        self.cough_btn.released.connect(self._on_cough_released)
        top_layout.addWidget(self.cough_btn)

        self.close_btn = QPushButton("✕ Close")
        self.close_btn.setFixedHeight(btn_h)
        self.close_btn.setStyleSheet(self._ribbon_btn_style("default"))
        self.close_btn.setToolTip("Close Prompter and return to Studio Deck [Esc]")
        self.close_btn.clicked.connect(self.close)
        top_layout.addWidget(self.close_btn)

        root.addWidget(top_bar, stretch=0)

        # 2. Main Rich-Text Script Display (Stacked: Smooth Paper-Roll Canvas + Local Editor)
        self.script_stack = QStackedWidget(self)
        self.script_stack.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        self.script_view = _PrompterTextView(self)
        self.script_view.setObjectName("PrompterScriptView")
        self.script_view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.script_view.wheel_delta.connect(self._on_script_wheel)
        self.script_view.word_clicked.connect(self._on_script_word_clicked)
        self.script_view.middle_clicked.connect(self.stop_scroll_smooth)
        self.script_view.manual_scroll_changed.connect(self._on_scrollbar_manual_move)
        self.script_view.layout_metrics_changed.connect(self._on_script_layout_changed)
        script_sb = self.script_view.verticalScrollBar()
        if script_sb is not None:
            script_sb.sliderMoved.connect(
                lambda v: self._on_scrollbar_manual_move(float(v))
            )
            script_sb.actionTriggered.connect(
                lambda _a: QTimer.singleShot(
                    0, lambda: self._on_scrollbar_manual_move(float(script_sb.value()))
                )
            )
        self.script_stack.addWidget(self.script_view)

        self.script_editor = QTextEdit(self)
        self.script_editor.setObjectName("PrompterScriptEditor")
        self.script_editor.setFrameShape(QFrame.Shape.NoFrame)
        self.script_editor.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.script_editor.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.script_editor.document().setDocumentMargin(12)
        self.script_editor.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.script_stack.addWidget(self.script_editor)

        self._apply_script_view_style()
        root.addWidget(self.script_stack, stretch=1)

        # 3. Slim Prompter Controls Ribbon (Text Size, Direct/Autoscroll, Speed, Edit)
        ribbon = QFrame()
        ribbon.setStyleSheet(
            "QFrame { background-color: #161B22; border: 1px solid #30363D; border-radius: 8px; }"
        )
        rib_layout = QHBoxLayout(ribbon)
        rib_layout.setContentsMargins(10, 5, 10, 5)
        rib_layout.setSpacing(8)

        rib_h = max(32, int(round(34 * self._scale)))
        icon_btn_style = self._ribbon_btn_style("default", icon_only=True)
        text_btn_style = self._ribbon_btn_style("default", icon_only=False)

        # Font Size Controls
        self.btn_font_down = QPushButton("A−")
        self.btn_font_down.setFixedHeight(rib_h)
        self.btn_font_down.setMinimumWidth(max(44, int(round(46 * self._scale))))
        self.btn_font_down.setStyleSheet(icon_btn_style)
        self.btn_font_down.setToolTip("Decrease text size [-]")
        self.btn_font_down.clicked.connect(lambda: self.adjust_font_size(-3))
        rib_layout.addWidget(self.btn_font_down)

        self.lbl_font_size = QLabel(f"{self._font_size}pt")
        self.lbl_font_size.setStyleSheet(
            "border: none; color: #C9D1D9; font-family: monospace; font-weight: 700; min-width: 38px;"
        )
        self.lbl_font_size.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rib_layout.addWidget(self.lbl_font_size)

        self.btn_font_up = QPushButton("A+")
        self.btn_font_up.setFixedHeight(rib_h)
        self.btn_font_up.setMinimumWidth(max(44, int(round(46 * self._scale))))
        self.btn_font_up.setStyleSheet(icon_btn_style)
        self.btn_font_up.setToolTip("Increase text size [+]")
        self.btn_font_up.clicked.connect(lambda: self.adjust_font_size(3))
        rib_layout.addWidget(self.btn_font_up)

        # Mode Switch: Smooth Direct Navigation vs Live Wheel Speed Control
        self.btn_scroll_mode = QPushButton("Mode: Direct")
        self.btn_scroll_mode.setFixedHeight(rib_h)
        self.btn_scroll_mode.setStyleSheet(text_btn_style)
        self.btn_scroll_mode.setToolTip(
            "Switch between Smooth Direct Navigation (keys/wheel glide smoothly) and Wheel Speed Control (wheel/keys control live +/− speed) [A]"
        )
        self.btn_scroll_mode.clicked.connect(self._toggle_scroll_mode)
        rib_layout.addWidget(self.btn_scroll_mode)

        self.btn_autoscroll_play = QPushButton("▶ Cruise")
        self.btn_autoscroll_play.setFixedHeight(rib_h)
        self.btn_autoscroll_play.setStyleSheet(text_btn_style)
        self.btn_autoscroll_play.setToolTip("Start Cruise / Smooth Stop [G]")
        self.btn_autoscroll_play.clicked.connect(self._toggle_autoscroll_running)
        rib_layout.addWidget(self.btn_autoscroll_play)

        self.btn_speed_down = QPushButton("−")
        self.btn_speed_down.setFixedHeight(rib_h)
        self.btn_speed_down.setMinimumWidth(max(34, int(round(36 * self._scale))))
        self.btn_speed_down.setStyleSheet(icon_btn_style)
        self.btn_speed_down.setToolTip("Slower / Reverse scroll speed [Up in Wheel Speed mode]")
        self.btn_speed_down.clicked.connect(
            lambda: self.adjust_autoscroll_speed(-WHEEL_SPEED_STEP, from_live_control=True)
        )
        rib_layout.addWidget(self.btn_speed_down)

        self.lbl_speed = QLabel("■ 0 px/s")
        self.lbl_speed.setStyleSheet(
            "border: none; color: #8B949E; font-family: monospace; font-weight: 700; min-width: 86px;"
        )
        self.lbl_speed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rib_layout.addWidget(self.lbl_speed)

        self.btn_speed_up = QPushButton("+")
        self.btn_speed_up.setFixedHeight(rib_h)
        self.btn_speed_up.setMinimumWidth(max(34, int(round(36 * self._scale))))
        self.btn_speed_up.setStyleSheet(icon_btn_style)
        self.btn_speed_up.setToolTip("Faster forward scroll speed [Down in Wheel Speed mode]")
        self.btn_speed_up.clicked.connect(
            lambda: self.adjust_autoscroll_speed(WHEEL_SPEED_STEP, from_live_control=True)
        )
        rib_layout.addWidget(self.btn_speed_up)

        self.btn_top = QPushButton("↺ Top")
        self.btn_top.setFixedHeight(rib_h)
        self.btn_top.setStyleSheet(text_btn_style)
        self.btn_top.setToolTip("Align Line 1 to the read line (scroll up for ~ lead-in) [Home]")
        self.btn_top.clicked.connect(self.scroll_to_top)
        rib_layout.addWidget(self.btn_top)

        rib_layout.addStretch(1)

        # Local Edit / Save
        self.btn_edit_local = QPushButton("✎ Edit")
        self.btn_edit_local.setFixedHeight(rib_h)
        self.btn_edit_local.setStyleSheet(text_btn_style)
        self.btn_edit_local.setToolTip("Edit script locally without losing reading position")
        self.btn_edit_local.clicked.connect(self._toggle_local_edit)
        rib_layout.addWidget(self.btn_edit_local)

        self.btn_cancel_edit = QPushButton("Cancel")
        self.btn_cancel_edit.setFixedHeight(rib_h)
        self.btn_cancel_edit.setStyleSheet(text_btn_style)
        self.btn_cancel_edit.setVisible(False)
        self.btn_cancel_edit.clicked.connect(self._cancel_local_edit)
        rib_layout.addWidget(self.btn_cancel_edit)

        root.addWidget(ribbon, stretch=0)

    def _apply_script_view_style(self) -> None:
        """Apply Prompter display & editor styles with extra-wide prominent touchscreen scrollbars."""
        sb_qss = build_scrollbar_stylesheet(self._scale, prominent=True)
        view_qss = (
            "QAbstractScrollArea#PrompterScriptView { background-color: #090C10; "
            "border: 1px solid #262C36; border-radius: 10px; }\n"
        )
        editor_qss = (
            "QTextEdit#PrompterScriptEditor { background-color: #090C10; color: #F0F6FC; "
            "border: 1px solid #388BFD; border-radius: 10px; padding: 20px 14px 20px 36px; "
            "selection-background-color: #1F6FEB; selection-color: #FFFFFF; }\n"
        )
        self.script_view.setStyleSheet(view_qss + sb_qss)
        self.script_editor.setStyleSheet(editor_qss + sb_qss)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if not getattr(self, "_ui_built", False):
            return
        self._scale = compute_scale_factor(
            max(640, self.width()), max(420, self.height())
        )
        self.setStyleSheet(build_main_stylesheet(self._scale))
        self._apply_script_view_style()

    def _ribbon_btn_style(self, variant: str = "default", icon_only: bool = False) -> str:
        """Compact button stylesheet so ribbon labels & glyphs are never clipped by global QPushButton padding."""
        font_px = max(12, int(round(13 * self._scale)))
        pad_v = max(2, int(round(4 * self._scale)))
        pad_h = max(4, int(round(6 * self._scale))) if icon_only else max(8, int(round(10 * self._scale)))
        radius = max(5, int(round(6 * self._scale)))
        if variant == "blue":
            bg, fg, border, hover_bg = "#162436", "#79C0FF", "#388BFD", "#1E314A"
            weight = "700"
        elif variant == "green":
            bg, fg, border, hover_bg = "#0F2D1E", "#7EE787", "#2EA043", "#163D29"
            weight = "700"
        elif variant == "primary":
            bg, fg, border, hover_bg = "#1F6FEB", "#FFFFFF", "#388BFD", "#388BFD"
            weight = "700"
        else:
            bg, fg, border, hover_bg = "#21262D", "#F0F6FC", "#30363D", "#30363D"
            weight = "600"
        return (
            f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: {radius}px; padding: {pad_v}px {pad_h}px; "
            f"font-size: {font_px}px; font-weight: {weight}; }} "
            f"QPushButton:hover {{ background-color: {hover_bg}; border-color: #8B949E; }} "
            f"QPushButton:pressed {{ background-color: #161B22; }} "
            f"QPushButton:disabled {{ background-color: #1A1E24; color: #6E7681; border-color: #21262D; }}"
        )

    # ------------------------------------------------------------------
    # Script Loading, Position-Preserving Live Updates & Styling
    # ------------------------------------------------------------------
    def _current_scroll_ratio(self) -> float:
        max_y = self.script_view.metrics.max_scroll_y
        if max_y <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self._scroll_ctrl.scroll_y / max_y))

    def _on_script_layout_changed(self, max_scroll_y: float, lead_in_shift: float) -> None:
        self._scroll_ctrl.set_bounds(max_scroll_y, shift_y=lead_in_shift)
        self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)

    def _on_scrollbar_manual_move(self, scroll_y: float) -> None:
        was_moving = self._autoscroll_running or self._scroll_ctrl.velocity_mode_active
        self._scroll_ctrl.stop_immediate()
        self._scroll_ctrl.jump_to(scroll_y)
        self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)
        if was_moving:
            self._autoscroll_running = False
            self._autoscroll_speed = 0.0
            self._update_mode_controls()
        self._sync_tracker_to_reading_guide()

    def load_script_for_project(
        self, project_name: str, preserve_position: bool = False
    ) -> None:
        clean_proj = sanitize_project_name(project_name)
        self._active_project = clean_proj
        self.project_badge.setText(f"Project: {clean_proj}")
        html_content, _mtime = self.config_manager.load_project_script(clean_proj)
        self.apply_script_html(html_content, preserve_position=preserve_position)

    def notify_external_script_update_threadsafe(
        self, project_name: str, html_content: str
    ) -> None:
        """Called from RemoteProducerServer thread when producer saves a script."""
        self._external_script_signal.emit(str(project_name or ""), str(html_content or ""))

    def _apply_external_script_update(
        self, project_name: str, html_content: str
    ) -> None:
        clean_proj = sanitize_project_name(project_name)
        if clean_proj != self._active_project:
            return
        if self._is_editing_local:
            return
        self.apply_script_html(html_content, preserve_position=True)

    def apply_script_html(
        self, html_content: str, preserve_position: bool = True
    ) -> None:
        """Render rich-text script HTML while preserving reading & scroll position if requested."""
        sanitized = sanitize_script_html(html_content)
        self._current_html = sanitized
        self._has_script_content = bool(sanitized.strip())
        anchor = (
            self.tracker.capture_anchor(scroll_ratio=self._current_scroll_ratio())
            if preserve_position
            else None
        )

        old_scroll_y = self._scroll_ctrl.scroll_y

        if self._has_script_content:
            self.script_view.setHtml(sanitized)
        else:
            self.script_view.setHtml(
                "<p style='color:#6E7681; font-style:italic;'>"
                "No script loaded for this project yet. Click '✎ Edit' below or update the script "
                "from the Remote Producer Web UI (saved to /storage/"
                f"{self._active_project}/script.html).</p>"
            )

        self._apply_font_size()
        plain = self.script_view.toPlainText()

        if preserve_position and anchor is not None:
            new_idx, fallback_ratio = self.tracker.update_text_preserving_position(
                plain, anchor=anchor
            )
            self._apply_script_decorations()
            if self.tracker.total_tokens > 0:
                self._scroll_to_token(new_idx, instant=True)
            elif self.script_view.metrics.max_scroll_y > 0.0:
                target = fallback_ratio * self.script_view.metrics.max_scroll_y
                self._scroll_ctrl.jump_to(target)
                self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)
            else:
                self._scroll_ctrl.jump_to(old_scroll_y)
                self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)
        else:
            self.tracker.set_text(plain, reset_cursor=True)
            self._apply_script_decorations()
            self._scroll_ctrl.stop_immediate()
            self._autoscroll_running = False
            start_y = self.script_view.read_line_start_scroll_y
            self._scroll_ctrl.jump_to(start_y)
            self.script_view.set_scroll_y(start_y)
            self._update_mode_controls()

    def _apply_font_size(self) -> None:
        font = QFont("DejaVu Sans", self._font_size)
        self.script_view.setFont(font)
        self.script_editor.setFont(font)
        self.script_editor.document().setDefaultFont(font)
        self.lbl_font_size.setText(f"{self._font_size}pt")

    def _apply_script_decorations(self) -> None:
        """Highlight non-spoken (...), [...], {...} cues in muted italic."""
        if self._is_editing_local:
            self.script_view.setExtraSelections([])
            return

        selections = []
        doc = self.script_view.document()

        # Style non-spoken script instructions in muted cyan-grey italic
        cue_fmt = QTextCharFormat()
        cue_fmt.setForeground(QColor("#79C0FF"))
        cue_fmt.setFontItalic(True)
        cue_fmt.setBackground(QColor("#111B27"))

        max_pos = max(0, doc.characterCount() - 1)
        for start, end in self.tracker.non_spoken_spans:
            sel = QAbstractTextDocumentLayout.Selection()
            cur = QTextCursor(doc)
            cur.setPosition(max(0, min(start, max_pos)))
            cur.setPosition(max(0, min(end, max_pos)), QTextCursor.MoveMode.KeepAnchor)
            sel.cursor = cur
            sel.format = cue_fmt
            selections.append(sel)

        self.script_view.setExtraSelections(selections)

    def _scroll_to_token(self, token_index: int, instant: bool = False) -> None:
        tok = self.tracker.get_current_token()
        if tok is None or tok.index != token_index:
            tokens = self.tracker.tokens
            if not tokens or token_index >= len(tokens):
                return
            tok = tokens[max(0, token_index)]

        doc_y = self.script_view.document_y_for_char_offset(tok.char_start)
        target = self.script_view.metrics.scroll_y_for_doc_y_at_guide(doc_y)
        if instant or abs(target - self._scroll_ctrl.scroll_y) > max(
            600.0, self.script_view.metrics.viewport_height * 1.5
        ):
            self._scroll_ctrl.jump_to(target)
            self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)
        else:
            self._scroll_ctrl.glide_to(target)
            self._autoscroll_running = False
            self._last_scroll_tick_mono = time.monotonic()
            self._update_mode_controls()

    # ------------------------------------------------------------------
    # Font Size, Smooth Direct Navigation & Bidirectional Wheel Speed Controls
    # ------------------------------------------------------------------
    def adjust_font_size(self, delta: int) -> None:
        anchor = self.tracker.capture_anchor(scroll_ratio=self._current_scroll_ratio())
        self._font_size = max(
            MIN_PROMPTER_FONT_SIZE,
            min(MAX_PROMPTER_FONT_SIZE, self._font_size + int(delta)),
        )
        self.config_manager.settings.prompter_font_size = self._font_size
        self.config_manager.save(commit_lbu=False)
        self._apply_font_size()
        self._scroll_to_token(anchor.token_index, instant=True)

    def adjust_autoscroll_speed(
        self, delta: float, *, from_live_control: bool = False
    ) -> None:
        if from_live_control:
            new_speed = self._scroll_ctrl.adjust_velocity(
                float(delta), from_zero_if_stopped=True
            )
            self._autoscroll_speed = new_speed
            self._autoscroll_running = self._scroll_ctrl.velocity_mode_active
            self._last_scroll_tick_mono = time.monotonic()
            if new_speed >= MIN_AUTOSCROLL_SPEED:
                self._default_cruise_speed = max(
                    MIN_AUTOSCROLL_SPEED, min(MAX_AUTOSCROLL_SPEED, new_speed)
                )
                self.config_manager.settings.prompter_autoscroll_speed = float(
                    self._default_cruise_speed
                )
                self.config_manager.save(commit_lbu=False)
        else:
            if self._scroll_ctrl.velocity_mode_active:
                new_speed = self._scroll_ctrl.adjust_velocity(
                    float(delta), from_zero_if_stopped=False
                )
            else:
                new_speed = max(
                    -MAX_AUTOSCROLL_SPEED,
                    min(MAX_AUTOSCROLL_SPEED, self._autoscroll_speed + float(delta)),
                )
            self._autoscroll_speed = new_speed
            if new_speed >= MIN_AUTOSCROLL_SPEED:
                self._default_cruise_speed = max(
                    MIN_AUTOSCROLL_SPEED, min(MAX_AUTOSCROLL_SPEED, new_speed)
                )
                self.config_manager.settings.prompter_autoscroll_speed = float(
                    self._default_cruise_speed
                )
                self.config_manager.save(commit_lbu=False)
            self._autoscroll_running = self._scroll_ctrl.velocity_mode_active
        self._update_mode_controls()

    def stop_scroll_smooth(self) -> None:
        self._scroll_ctrl.stop_smooth()
        self._autoscroll_running = False
        self._autoscroll_speed = 0.0
        self._update_mode_controls()

    def _toggle_scroll_mode(self) -> None:
        if self._scroll_mode == "direct":
            self._scroll_mode = "autoscroll"
        else:
            self._scroll_mode = "direct"
            self._scroll_ctrl.stop_smooth()
            self._autoscroll_running = False
            self._autoscroll_speed = 0.0
        self.config_manager.settings.prompter_scroll_mode = self._scroll_mode
        self.config_manager.save(commit_lbu=False)
        self._update_mode_controls()

    def _toggle_autoscroll_running(self) -> None:
        if self._scroll_mode != "autoscroll":
            self._scroll_mode = "autoscroll"
            self.config_manager.settings.prompter_scroll_mode = "autoscroll"
            self.config_manager.save(commit_lbu=False)
        if self._autoscroll_running or self._scroll_ctrl.velocity_mode_active:
            self.stop_scroll_smooth()
        else:
            cruise = max(
                MIN_AUTOSCROLL_SPEED,
                min(MAX_AUTOSCROLL_SPEED, self._default_cruise_speed),
            )
            self._autoscroll_speed = cruise
            self._scroll_ctrl.set_target_velocity(cruise)
            self._autoscroll_running = True
            self._last_scroll_tick_mono = time.monotonic()
            self._update_mode_controls()

    def _update_mode_controls(self) -> None:
        is_auto = self._scroll_mode == "autoscroll"
        self.btn_scroll_mode.setText("Mode: Wheel Speed" if is_auto else "Mode: Direct")
        self.btn_scroll_mode.setStyleSheet(
            self._ribbon_btn_style("blue" if is_auto else "default")
        )

        self.btn_autoscroll_play.setVisible(is_auto)
        self.btn_speed_down.setVisible(is_auto)
        self.lbl_speed.setVisible(is_auto)
        self.btn_speed_up.setVisible(is_auto)

        active_vel = self._scroll_ctrl.velocity_mode_active
        spd = self._scroll_ctrl.target_velocity if active_vel else 0.0
        spd_int = int(round(spd))

        if active_vel and spd > 0.0:
            lbl_text = f"▼ +{spd_int} px/s"
            lbl_color = "#7EE787"
            hud_text = f"▼ +{spd_int} px/s"
            self.btn_autoscroll_play.setText("❚❚ Stop")
            self.btn_autoscroll_play.setStyleSheet(self._ribbon_btn_style("green"))
        elif active_vel and spd < 0.0:
            lbl_text = f"▲ {spd_int} px/s"
            lbl_color = "#F2CC60"
            hud_text = f"▲ {spd_int} px/s"
            self.btn_autoscroll_play.setText("❚❚ Stop")
            self.btn_autoscroll_play.setStyleSheet(self._ribbon_btn_style("blue"))
        else:
            lbl_text = "■ 0 px/s"
            lbl_color = "#8B949E"
            hud_text = "■ 0 px/s"
            self.btn_autoscroll_play.setText("▶ Cruise")
            self.btn_autoscroll_play.setStyleSheet(self._ribbon_btn_style("default"))

        self.lbl_speed.setText(lbl_text)
        self.lbl_speed.setStyleSheet(
            f"border: none; color: {lbl_color}; font-family: monospace; font-weight: 700; min-width: 86px;"
        )
        self.lbl_speed.setToolTip(
            f"Live scroll velocity (Wheel Down = forward +, Wheel Up = reverse −, [0]/Middle-Click = stop). "
            f"Default cruise speed: {int(round(self._default_cruise_speed))} px/s"
        )
        self.script_view.set_speed_hud(hud_text, lbl_color, is_auto)

    def _sync_tracker_to_reading_guide(self) -> None:
        """Keep reading anchor synced to the visible reading guide after manual scrolling."""
        if self._is_editing_local or self.tracker.total_tokens <= 0:
            return
        vp = self.script_view.viewport()
        if vp is None or vp.height() <= 0:
            return
        guide_y = max(4, int(self.script_view.metrics.guide_y))
        guide_x = min(48, max(8, vp.width() // 8))
        char_pos = self.script_view.char_offset_for_viewport_point(QPoint(guide_x, guide_y))
        if char_pos is None:
            self.tracker.set_cursor(0)
        else:
            self.tracker.set_cursor_by_char_offset(char_pos)

    def scroll_direct_by(self, pixels: float, *, smooth: bool = True) -> None:
        if smooth:
            self._scroll_ctrl.glide_by(float(pixels))
            self._autoscroll_running = False
            self._last_scroll_tick_mono = time.monotonic()
            self._update_mode_controls()
        else:
            self._scroll_ctrl.stop_immediate()
            self._scroll_ctrl.jump_to(self._scroll_ctrl.scroll_y + float(pixels))
            self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)
            self._autoscroll_running = False
            self._sync_tracker_to_reading_guide()
            self._update_mode_controls()

    def scroll_to_top(self) -> None:
        self._scroll_ctrl.stop_immediate()
        self._autoscroll_running = False
        self._autoscroll_speed = 0.0
        self.tracker.set_cursor(0)
        start_y = self.script_view.read_line_start_scroll_y
        self._scroll_ctrl.jump_to(start_y)
        self.script_view.set_scroll_y(start_y)
        self._apply_script_decorations()
        self._update_mode_controls()

    def _on_autoscroll_tick(self) -> None:
        now = time.monotonic()
        dt = max(0.0, min(0.05, now - self._last_scroll_tick_mono))
        self._last_scroll_tick_mono = now
        if self._is_editing_local:
            return
        if not self._scroll_ctrl.is_animating:
            if self._autoscroll_running:
                self._autoscroll_running = False
                self._autoscroll_speed = 0.0
                self._update_mode_controls()
            return

        moved, hit_boundary = self._scroll_ctrl.tick(dt)
        if moved:
            self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)
            if now - self._last_tracker_sync_mono >= 0.15:
                self._last_tracker_sync_mono = now
                self._sync_tracker_to_reading_guide()
        if hit_boundary:
            self._autoscroll_running = False
            self._autoscroll_speed = 0.0
            self._sync_tracker_to_reading_guide()
            self._update_mode_controls()

    def _on_script_wheel(self, delta_y: int, ctrl_held: bool) -> None:
        if ctrl_held:
            self.adjust_font_size(2 if delta_y > 0 else -2)
            return
        if self._scroll_mode == "autoscroll":
            # Bidirectional live wheel speed control (down = forward +, up = reverse −, zero detent)
            new_speed = self._scroll_ctrl.apply_wheel_speed_delta(delta_y, WHEEL_SPEED_STEP)
            self._autoscroll_speed = new_speed
            self._autoscroll_running = self._scroll_ctrl.velocity_mode_active
            self._last_scroll_tick_mono = time.monotonic()
            self._update_mode_controls()
        else:
            # Smooth damped direct navigation
            notches = -float(delta_y) / 120.0
            step_px = notches * max(36.0, float(self._font_size) * 1.5)
            self.scroll_direct_by(step_px, smooth=True)

    def _on_script_word_clicked(self, char_offset: int) -> None:
        idx = self.tracker.set_cursor_by_char_offset(char_offset)
        self._apply_script_decorations()
        self._scroll_to_token(idx, instant=False)

    # ------------------------------------------------------------------
    # Settings Reload
    # ------------------------------------------------------------------
    def reload_prompter_settings(self) -> None:
        s = self.config_manager.settings
        self._font_size = max(
            MIN_PROMPTER_FONT_SIZE,
            min(
                MAX_PROMPTER_FONT_SIZE,
                int(getattr(s, "prompter_font_size", DEFAULT_PROMPTER_FONT_SIZE) or DEFAULT_PROMPTER_FONT_SIZE),
            ),
        )
        new_mode = (
            "autoscroll"
            if str(getattr(s, "prompter_scroll_mode", "direct") or "direct").lower() == "autoscroll"
            else "direct"
        )
        if new_mode != self._scroll_mode:
            self._scroll_mode = new_mode
            if self._scroll_mode != "autoscroll":
                self._scroll_ctrl.stop_smooth()
                self._autoscroll_running = False
        self._default_cruise_speed = max(
            MIN_AUTOSCROLL_SPEED,
            min(
                MAX_AUTOSCROLL_SPEED,
                float(getattr(s, "prompter_autoscroll_speed", DEFAULT_AUTOSCROLL_SPEED) or DEFAULT_AUTOSCROLL_SPEED),
            ),
        )
        if not self._scroll_ctrl.velocity_mode_active:
            self._autoscroll_speed = self._default_cruise_speed
        self._apply_font_size()
        self._apply_script_decorations()
        self._update_mode_controls()

    # ------------------------------------------------------------------
    # Local Rich-Text Edit Without Losing Position
    # ------------------------------------------------------------------
    def _toggle_local_edit(self) -> None:
        if not self._is_editing_local:
            self._pre_edit_anchor = self.tracker.capture_anchor(
                scroll_ratio=self._current_scroll_ratio()
            )
            self._scroll_ctrl.stop_immediate()
            self._autoscroll_running = False
            self._is_editing_local = True
            self.script_editor.setHtml(self._current_html if self._has_script_content else "")
            editor_font = QFont("DejaVu Sans", self._font_size)
            self.script_editor.setFont(editor_font)
            self.script_editor.document().setDefaultFont(editor_font)
            self.script_stack.setCurrentWidget(self.script_editor)
            self.btn_edit_local.setText("✓ Save Script")
            self.btn_edit_local.setStyleSheet(self._ribbon_btn_style("primary"))
            self.btn_cancel_edit.setVisible(True)
            self.script_editor.setFocus()
            self._update_mode_controls()
        else:
            raw_html = self.script_editor.toHtml()
            sanitized = sanitize_script_html(raw_html)
            self._is_editing_local = False
            self.script_stack.setCurrentWidget(self.script_view)
            self.btn_edit_local.setText("✎ Edit")
            self.btn_edit_local.setStyleSheet(self._ribbon_btn_style("default"))
            self.btn_cancel_edit.setVisible(False)
            ok, _msg, _path, _mtime = self.config_manager.save_project_script(
                sanitized, project_name=self._active_project
            )
            # Re-anchor cleanly to pre-edit reading position
            self._current_html = sanitized
            self._has_script_content = bool(sanitized.strip())
            if self._has_script_content:
                self.script_view.setHtml(sanitized)
            else:
                self.script_view.setHtml(
                    "<p style='color:#6E7681; font-style:italic;'>"
                    "No script loaded for this project yet. Click '✎ Edit' below or update the script "
                    "from the Remote Producer Web UI (saved to /storage/"
                    f"{self._active_project}/script.html).</p>"
                )
            self._apply_font_size()
            plain = self.script_view.toPlainText()
            new_idx, fallback_ratio = self.tracker.update_text_preserving_position(
                plain, anchor=self._pre_edit_anchor
            )
            self._apply_script_decorations()
            if self.tracker.total_tokens > 0:
                self._scroll_to_token(new_idx, instant=True)
            elif self.script_view.metrics.max_scroll_y > 0.0:
                target = fallback_ratio * self.script_view.metrics.max_scroll_y
                self._scroll_ctrl.jump_to(target)
                self.script_view.set_scroll_y(self._scroll_ctrl.scroll_y)
            self._update_mode_controls()
            if ok and self._on_script_saved_locally is not None:
                try:
                    self._on_script_saved_locally(self._active_project, sanitized)
                except Exception:
                    pass

    def _cancel_local_edit(self) -> None:
        if not self._is_editing_local:
            return
        self._is_editing_local = False
        self.script_stack.setCurrentWidget(self.script_view)
        self.btn_edit_local.setText("✎ Edit")
        self.btn_edit_local.setStyleSheet(self._ribbon_btn_style("default"))
        self.btn_cancel_edit.setVisible(False)
        self.apply_script_html(self._current_html, preserve_position=True)
        self._update_mode_controls()

    # ------------------------------------------------------------------
    # Live Studio Status Sync (Record, Pause, Mute, Talkback, VU, Timer)
    # ------------------------------------------------------------------
    def _sync_studio_status(self) -> None:
        # Check if active project changed externally
        current_proj = sanitize_project_name(self.config_manager.settings.project_name)
        if current_proj != self._active_project and not self._is_editing_local:
            self.load_script_for_project(current_proj, preserve_position=False)

        is_rec = bool(self.audio_engine.is_recording)
        is_paused = bool(self.audio_engine.is_record_paused)
        tb_active = bool(self.audio_engine.talkback_active)
        mic_live = bool(self.audio_engine.is_talent_mic_live_to_producer)
        is_muted = not mic_live

        # Elapsed timer
        elapsed = max(0.0, float(self.audio_engine.elapsed_seconds))
        hrs = int(elapsed // 3600)
        mins = int((elapsed % 3600) // 60)
        secs = elapsed % 60.0
        self.timer_label.setText(f"{hrs:02d}:{mins:02d}:{secs:04.1f}")

        # VU meter
        vu = self.audio_engine.get_vu_readings()
        self.mini_vu.set_levels(vu.peak_db, vu.rms_db, muted=is_muted)

        # State pill
        if tb_active:
            self.state_pill.setText("⚡ TALKBACK ON AIR")
            self.state_pill.setStyleSheet(
                "border: 1px solid #F0883E; border-radius: 5px; padding: 4px 10px; "
                "background-color: #3B2300; color: #FFDF5D; font-weight: 700; font-size: 12px;"
            )
        elif is_rec and is_paused:
            self.state_pill.setText("❚❚ PAUSED")
            self.state_pill.setStyleSheet(
                "border: 1px solid #D29922; border-radius: 5px; padding: 4px 10px; "
                "background-color: #341A04; color: #F2CC60; font-weight: 700; font-size: 12px;"
            )
        elif is_rec:
            self.state_pill.setText("● RECORDING")
            self.state_pill.setStyleSheet(
                "border: 1px solid #F85149; border-radius: 5px; padding: 4px 10px; "
                "background-color: #3D1114; color: #FFA198; font-weight: 700; font-size: 12px;"
            )
        elif is_muted:
            self.state_pill.setText("✕ MIC MUTED")
            self.state_pill.setStyleSheet(
                "border: 1px solid #F85149; border-radius: 5px; padding: 4px 10px; "
                "background-color: #490B11; color: #FFFFFF; font-weight: 700; font-size: 12px;"
            )
        else:
            self.state_pill.setText("● READY")
            self.state_pill.setStyleSheet(
                "border: 1px solid #2EA043; border-radius: 5px; padding: 4px 10px; "
                "background-color: #0F2D1E; color: #7EE787; font-weight: 700; font-size: 12px;"
            )

        # Compact transport buttons
        compact_scale = max(0.55, self._scale * 0.62)
        if is_rec:
            self.record_btn.setText("■ Stop")
            self.record_btn.setStyleSheet(build_record_button_style("recording", compact_scale))
        else:
            self.record_btn.setText("● Record")
            self.record_btn.setStyleSheet(build_record_button_style("ready", compact_scale))

        self.pause_btn.setEnabled(is_rec)
        if is_rec and is_paused:
            self.pause_btn.setText("▶ Resume")
            self.pause_btn.setStyleSheet(
                build_pause_record_button_style("paused", compact_scale)
            )
        elif is_rec:
            self.pause_btn.setText("❚❚ Pause")
            self.pause_btn.setStyleSheet(
                build_pause_record_button_style("active", compact_scale)
            )
        else:
            self.pause_btn.setText("❚❚ Pause")
            self.pause_btn.setStyleSheet(
                build_pause_record_button_style("disabled", compact_scale)
            )

        if tb_active:
            self.talkback_btn.setText("⚡ Talkback")
            self.talkback_btn.setStyleSheet(
                build_talkback_button_style(True, True, compact_scale)
            )
        else:
            self.talkback_btn.setText("◉ Talkback")
            self.talkback_btn.setStyleSheet(
                build_talkback_button_style(False, True, compact_scale)
            )

        cough_font_px = max(12, int(round(13 * self._scale)))
        cough_pad_v = max(2, int(round(4 * self._scale)))
        cough_pad_h = max(8, int(round(10 * self._scale)))
        if is_muted:
            self.cough_btn.setText("✕ Muted")
            self.cough_btn.setStyleSheet(
                f"QPushButton {{ background-color: #D72638; color: #FFFFFF; border: 1px solid #FF7B72; "
                f"border-radius: 6px; padding: {cough_pad_v}px {cough_pad_h}px; "
                f"font-size: {cough_font_px}px; font-weight: 700; }}"
            )
        else:
            self.cough_btn.setText("◉ Cough")
            self.cough_btn.setStyleSheet(
                f"QPushButton {{ background-color: #161B22; color: #7EE787; border: 1px solid #2EA043; "
                f"border-radius: 6px; padding: {cough_pad_v}px {cough_pad_h}px; "
                f"font-size: {cough_font_px}px; font-weight: 700; }}"
            )

    # ------------------------------------------------------------------
    # Hotkeys (Studio Transport + Prompter Navigation / Autoscroll Speed)
    # ------------------------------------------------------------------
    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if self._is_editing_local:
            if key == Qt.Key.Key_Escape:
                self._cancel_local_edit()
                return
            super().keyPressEvent(event)
            return

        # Studio Transport Hotkeys (matching MainWindow & SayoDevice 1x4P)
        if key == Qt.Key.Key_T:
            if not event.isAutoRepeat() and not self._talkback_key_held:
                self._talkback_key_held = True
                self._on_talkback_pressed()
            return
        if key == Qt.Key.Key_B:
            if not event.isAutoRepeat() and not self._cough_key_held:
                self._cough_key_held = True
                self._on_cough_pressed()
            return

        if not event.isAutoRepeat():
            if key == Qt.Key.Key_R:
                self._on_record_clicked()
                return
            if key in (Qt.Key.Key_P, Qt.Key.Key_Pause):
                if self.audio_engine.is_recording:
                    self._on_pause_clicked()
                return
            if key == Qt.Key.Key_A:
                self._toggle_scroll_mode()
                return
            if key in (Qt.Key.Key_G, Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._toggle_autoscroll_running()
                return
            if key == Qt.Key.Key_Home:
                self.scroll_to_top()
                return
            if key == Qt.Key.Key_Escape:
                self.close()
                return

        # Navigation & Speed keys (allow key repeat for smooth adjustment)
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.adjust_font_size(2)
            return
        if key == Qt.Key.Key_Minus:
            self.adjust_font_size(-2)
            return
        if key == Qt.Key.Key_0:
            self.stop_scroll_smooth()
            return
        if key == Qt.Key.Key_Up:
            if self._scroll_mode == "autoscroll":
                self.adjust_autoscroll_speed(-WHEEL_SPEED_STEP, from_live_control=True)
            else:
                self.scroll_direct_by(-max(36, int(self._font_size * 1.6)), smooth=True)
            return
        if key == Qt.Key.Key_Down:
            if self._scroll_mode == "autoscroll":
                self.adjust_autoscroll_speed(WHEEL_SPEED_STEP, from_live_control=True)
            else:
                self.scroll_direct_by(max(36, int(self._font_size * 1.6)), smooth=True)
            return
        if key == Qt.Key.Key_PageUp:
            self.scroll_direct_by(
                -max(160.0, self.script_view.metrics.viewport_height * 0.75), smooth=True
            )
            return
        if key == Qt.Key.Key_PageDown:
            self.scroll_direct_by(
                max(160.0, self.script_view.metrics.viewport_height * 0.75), smooth=True
            )
            return

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_T and not event.isAutoRepeat():
            if self._talkback_key_held:
                self._talkback_key_held = False
                self._on_talkback_released()
            return
        if event.key() == Qt.Key.Key_B and not event.isAutoRepeat():
            if self._cough_key_held:
                self._cough_key_held = False
                self._on_cough_released()
            return
        super().keyReleaseEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._scroll_ctrl.stop_immediate()
        self._autoscroll_running = False
        self._status_timer.stop()
        self._scroll_timer.stop()
        super().closeEvent(event)
