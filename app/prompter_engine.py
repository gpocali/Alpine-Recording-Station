"""Teleprompter script engine, rich-text sanitizer, bracketed-cue parser, and edit re-anchoring tracker."""

from __future__ import annotations

import html
import logging
import math
import re
import threading
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import List, Optional, Tuple

logger = logging.getLogger("AlpineRecorder.PrompterEngine")

SCRIPT_FILENAME = "script.html"
MIN_PROMPTER_FONT_SIZE = 16
MAX_PROMPTER_FONT_SIZE = 96
DEFAULT_PROMPTER_FONT_SIZE = 36

MIN_AUTOSCROLL_SPEED = 5.0
MAX_AUTOSCROLL_SPEED = 300.0
DEFAULT_AUTOSCROLL_SPEED = 45.0

WHEEL_SPEED_STEP = 10.0
PROMPTER_GUIDE_RATIO = 0.28
BLANK_LINE_PLACEHOLDER = "~"
SPEED_SMOOTHING_TAU_SEC = 0.085
SPEED_BRAKE_TAU_SEC = 0.055
DIRECT_SCROLL_TAU_SEC = 0.065
POSITION_SNAP_EPSILON = 0.15
VELOCITY_SNAP_EPSILON = 0.25

# ---------------------------------------------------------------------------
# Rich-Text HTML Sanitizer (Zero External Dependencies)
# ---------------------------------------------------------------------------

_ALLOWED_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "br",
        "div",
        "span",
        "b",
        "strong",
        "i",
        "em",
        "u",
        "s",
        "strike",
        "del",
        "ins",
        "sub",
        "sup",
        "h1",
        "h2",
        "h3",
        "h4",
        "ul",
        "ol",
        "li",
        "blockquote",
        "hr",
        "mark",
        "font",
    }
)

_VOID_TAGS: frozenset[str] = frozenset({"br", "hr"})
_SKIP_CONTENT_TAGS: frozenset[str] = frozenset(
    {"script", "style", "iframe", "object", "embed", "noscript", "template"}
)

_SAFE_COLOR_RE = re.compile(
    r"^(?:#[0-9a-fA-F]{3,8}|rgb\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)|"
    r"rgba\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*(?:0|1|0?\.\d+)\s*\)|"
    r"[a-zA-Z]{3,20})$"
)
_SAFE_ALIGN_RE = re.compile(r"^(?:left|right|center|justify|start|end)$", re.IGNORECASE)
_SAFE_WEIGHT_RE = re.compile(r"^(?:normal|bold|bolder|lighter|[1-9]00)$", re.IGNORECASE)
_SAFE_STYLE_VAL_RE = re.compile(r"^(?:normal|italic|oblique)$", re.IGNORECASE)
_SAFE_DECO_RE = re.compile(
    r"^(?:none|underline|line-through|overline)(?:\s+(?:underline|line-through|overline))*$",
    re.IGNORECASE,
)


def _sanitize_style_attr(raw_style: str) -> str:
    """Allow only safe inline typography/color CSS properties."""
    if not raw_style:
        return ""
    cleaned_parts: List[str] = []
    for decl in raw_style.split(";"):
        if ":" not in decl:
            continue
        prop, val = decl.split(":", 1)
        prop_l = prop.strip().lower()
        val_s = val.strip()
        if not val_s or "url(" in val_s.lower() or "expression(" in val_s.lower():
            continue
        if prop_l in ("color", "background-color"):
            if _SAFE_COLOR_RE.match(val_s):
                cleaned_parts.append(f"{prop_l}: {val_s}")
        elif prop_l == "text-align":
            if _SAFE_ALIGN_RE.match(val_s):
                cleaned_parts.append(f"text-align: {val_s.lower()}")
        elif prop_l == "font-weight":
            if _SAFE_WEIGHT_RE.match(val_s):
                cleaned_parts.append(f"font-weight: {val_s.lower()}")
        elif prop_l == "font-style":
            if _SAFE_STYLE_VAL_RE.match(val_s):
                cleaned_parts.append(f"font-style: {val_s.lower()}")
        elif prop_l == "text-decoration":
            if _SAFE_DECO_RE.match(val_s):
                cleaned_parts.append(f"text-decoration: {val_s.lower()}")
    return "; ".join(cleaned_parts)


class _ScriptHtmlSanitizer(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out: List[str] = []
        self._skip_depth: int = 0
        self._open_stack: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = (tag or "").lower()
        if t in _SKIP_CONTENT_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t not in _ALLOWED_TAGS:
            return

        safe_attrs: List[str] = []
        for k, v in attrs:
            kl = (k or "").lower()
            if v is None:
                continue
            if kl == "style":
                sanitized_style = _sanitize_style_attr(v)
                if sanitized_style:
                    safe_attrs.append(f'style="{html.escape(sanitized_style, quote=True)}"')
            elif t == "font" and kl == "color" and _SAFE_COLOR_RE.match(v.strip()):
                safe_attrs.append(f'color="{html.escape(v.strip(), quote=True)}"')

        attr_str = (" " + " ".join(safe_attrs)) if safe_attrs else ""
        if t in _VOID_TAGS:
            self._out.append(f"<{t}{attr_str}>")
        else:
            self._open_stack.append(t)
            self._out.append(f"<{t}{attr_str}>")

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = (tag or "").lower()
        if self._skip_depth > 0 or t not in _ALLOWED_TAGS:
            return
        if t in _VOID_TAGS:
            self._out.append(f"<{t}>")
        else:
            self.handle_starttag(tag, attrs)
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        t = (tag or "").lower()
        if t in _SKIP_CONTENT_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0 or t not in _ALLOWED_TAGS or t in _VOID_TAGS:
            return
        if t in self._open_stack:
            while self._open_stack:
                top = self._open_stack.pop()
                self._out.append(f"</{top}>")
                if top == t:
                    break

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if data:
            self._out.append(html.escape(data, quote=False))

    def get_html(self) -> str:
        while self._open_stack:
            self._out.append(f"</{self._open_stack.pop()}>")
        return "".join(self._out)


def sanitize_script_html(raw_html: str) -> str:
    """Sanitize rich-text script HTML to an allowlist of safe formatting tags and styles."""
    if not raw_html:
        return ""
    parser = _ScriptHtmlSanitizer()
    try:
        parser.feed(str(raw_html))
        parser.close()
    except Exception:
        return f"<p>{html.escape(str(raw_html))}</p>"
    return parser.get_html()


class _HtmlToTextParser(HTMLParser):
    _BLOCK_TAGS: frozenset[str] = frozenset(
        {"p", "div", "h1", "h2", "h3", "h4", "li", "blockquote", "hr", "br"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: List[str] = []
        self._skip_depth: int = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = (tag or "").lower()
        if t in _SKIP_CONTENT_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("br", "hr"):
            self._parts.append("\n")
        elif t in self._BLOCK_TAGS and self._parts and not self._parts[-1].endswith("\n"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = (tag or "").lower()
        if t in _SKIP_CONTENT_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in self._BLOCK_TAGS and self._parts and not self._parts[-1].endswith("\n"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if data:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def html_to_plain_text(html_content: str) -> str:
    """Convert rich script HTML to plain text preserving paragraph/line breaks."""
    if not html_content:
        return ""
    parser = _HtmlToTextParser()
    try:
        parser.feed(str(html_content))
        parser.close()
    except Exception:
        return str(html_content)
    return parser.get_text()


# ---------------------------------------------------------------------------
# Spoken-Word Tokenizer (Excludes (...), [...], {...}) & Position Tracker
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSE_BRACKETS = frozenset(_OPEN_TO_CLOSE.values())


def normalize_word(word: str) -> str:
    """Normalize a word for anchor matching across live script edits."""
    cleaned = (word or "").lower().replace("’", "'")
    cleaned = re.sub(r"[^a-z0-9']", "", cleaned)
    return cleaned.replace("'", "")


@dataclass(frozen=True)
class SpokenToken:
    """A single spoken word in the script with exact character offsets in plain text."""

    index: int
    raw: str
    normalized: str
    char_start: int
    char_end: int


def extract_spoken_tokens(plain_text: str) -> Tuple[List[SpokenToken], List[Tuple[int, int]]]:
    """Extract spoken word tokens while identifying any text inside (...), [...], or {...}.

    Returns:
        (spoken_tokens, non_spoken_spans) where ``non_spoken_spans`` is a list of
        ``(start, end)`` character offsets for bracketed script directions.
    """
    text = str(plain_text or "")
    n = len(text)
    if n == 0:
        return ([], [])

    non_spoken_spans: List[Tuple[int, int]] = []
    bracket_stack: List[str] = []
    span_start: Optional[int] = None

    for idx, ch in enumerate(text):
        if ch in _OPEN_TO_CLOSE:
            if not bracket_stack:
                span_start = idx
            bracket_stack.append(_OPEN_TO_CLOSE[ch])
        elif ch in _CLOSE_BRACKETS and bracket_stack:
            if ch == bracket_stack[-1]:
                bracket_stack.pop()
            elif ch in bracket_stack:
                # Recover gracefully from mismatched nested brackets
                while bracket_stack and bracket_stack[-1] != ch:
                    bracket_stack.pop()
                if bracket_stack:
                    bracket_stack.pop()
            if not bracket_stack and span_start is not None:
                non_spoken_spans.append((span_start, idx + 1))
                span_start = None

    # Unclosed trailing bracket still counts as non-spoken instruction
    if bracket_stack and span_start is not None:
        non_spoken_spans.append((span_start, n))

    # Build spoken segments outside non_spoken_spans
    spoken_tokens: List[SpokenToken] = []
    seg_start = 0
    for b_start, b_end in non_spoken_spans:
        if b_start > seg_start:
            _append_words_from_segment(text, seg_start, b_start, spoken_tokens)
        seg_start = max(seg_start, b_end)
    if seg_start < n:
        _append_words_from_segment(text, seg_start, n, spoken_tokens)

    return (spoken_tokens, non_spoken_spans)


def _append_words_from_segment(
    text: str, seg_start: int, seg_end: int, out: List[SpokenToken]
) -> None:
    segment = text[seg_start:seg_end]
    for match in _WORD_RE.finditer(segment):
        raw = match.group(0)
        norm = normalize_word(raw)
        if not norm:
            continue
        out.append(
            SpokenToken(
                index=len(out),
                raw=raw,
                normalized=norm,
                char_start=seg_start + match.start(),
                char_end=seg_start + match.end(),
            )
        )


@dataclass
class ScriptAnchor:
    """Captures the talent's reading position before a live script edit."""

    token_index: int = 0
    before_words: Tuple[str, ...] = ()
    at_words: Tuple[str, ...] = ()
    scroll_ratio: float = 0.0
    total_tokens: int = 0


class PrompterTracker:
    """Tracks spoken script position, bracketed cue spans, and edit re-anchoring."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plain_text: str = ""
        self._tokens: List[SpokenToken] = []
        self._non_spoken_spans: List[Tuple[int, int]] = []
        self._current_index: int = 0

    @property
    def current_index(self) -> int:
        with self._lock:
            return self._current_index

    @property
    def tokens(self) -> List[SpokenToken]:
        with self._lock:
            return list(self._tokens)

    @property
    def non_spoken_spans(self) -> List[Tuple[int, int]]:
        with self._lock:
            return list(self._non_spoken_spans)

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return len(self._tokens)

    def set_text(self, plain_text: str, reset_cursor: bool = False) -> None:
        with self._lock:
            self._plain_text = str(plain_text or "")
            self._tokens, self._non_spoken_spans = extract_spoken_tokens(self._plain_text)
            if reset_cursor:
                self._current_index = 0
            elif self._tokens:
                self._current_index = max(0, min(self._current_index, len(self._tokens) - 1))
            else:
                self._current_index = 0

    def set_cursor(self, token_index: int) -> int:
        with self._lock:
            if not self._tokens:
                self._current_index = 0
                return 0
            self._current_index = max(0, min(int(token_index), len(self._tokens) - 1))
            return self._current_index

    def set_cursor_by_char_offset(self, char_offset: int) -> int:
        """Jump cursor to the spoken token at or immediately after ``char_offset``."""
        with self._lock:
            if not self._tokens:
                self._current_index = 0
                return 0
            pos = max(0, int(char_offset))
            for tok in self._tokens:
                if tok.char_end >= pos:
                    self._current_index = tok.index
                    return self._current_index
            self._current_index = len(self._tokens) - 1
            return self._current_index

    def get_current_token(self) -> Optional[SpokenToken]:
        with self._lock:
            if not self._tokens:
                return None
            idx = max(0, min(self._current_index, len(self._tokens) - 1))
            return self._tokens[idx]

    def capture_anchor(self, scroll_ratio: float = 0.0) -> ScriptAnchor:
        """Snapshot current reading position and surrounding spoken words before an edit."""
        with self._lock:
            idx = self._current_index
            before_start = max(0, idx - 3)
            after_end = min(len(self._tokens), idx + 5)
            before = tuple(t.normalized for t in self._tokens[before_start:idx])
            at = tuple(t.normalized for t in self._tokens[idx:after_end])
            return ScriptAnchor(
                token_index=idx,
                before_words=before,
                at_words=at,
                scroll_ratio=max(0.0, min(1.0, float(scroll_ratio))),
                total_tokens=len(self._tokens),
            )

    def update_text_preserving_position(
        self, new_plain_text: str, anchor: Optional[ScriptAnchor] = None
    ) -> Tuple[int, float]:
        """Replace script text and re-anchor cursor so edits never lose the talent's position.

        Returns ``(new_token_index, fallback_scroll_ratio)``.
        """
        with self._lock:
            snap = anchor if anchor is not None else self.capture_anchor()
            self._plain_text = str(new_plain_text or "")
            self._tokens, self._non_spoken_spans = extract_spoken_tokens(self._plain_text)

            if not self._tokens:
                self._current_index = 0
                return (0, snap.scroll_ratio)

            new_norms = [t.normalized for t in self._tokens]
            best_idx: Optional[int] = None
            best_key: Tuple[int, int] = (-1, 10**9)  # (match_length, -distance)

            # Try matching the exact phrase starting at the old cursor (3..5 words, then 2 words)
            for phrase_len in (
                min(5, len(snap.at_words)),
                min(3, len(snap.at_words)),
                min(2, len(snap.at_words)),
            ):
                if phrase_len < 2:
                    continue
                target = list(snap.at_words[:phrase_len])
                for i in range(0, len(new_norms) - phrase_len + 1):
                    if new_norms[i : i + phrase_len] == target:
                        dist = abs(i - snap.token_index)
                        cand_key = (phrase_len, -dist)
                        if cand_key > best_key:
                            best_key = cand_key
                            best_idx = i
                if best_idx is not None:
                    break

            # Fallback: match the words immediately preceding the old cursor
            if best_idx is None and len(snap.before_words) >= 2:
                target = list(snap.before_words[-2:])
                for i in range(0, len(new_norms) - 2 + 1):
                    if new_norms[i : i + 2] == target:
                        cand_pos = min(len(self._tokens) - 1, i + 2)
                        dist = abs(cand_pos - snap.token_index)
                        cand_key = (2, -dist)
                        if cand_key > best_key:
                            best_key = cand_key
                            best_idx = cand_pos

            # Fallback: proportional position by token count / scroll ratio
            if best_idx is None:
                if snap.total_tokens > 0:
                    ratio = snap.token_index / float(max(1, snap.total_tokens))
                else:
                    ratio = snap.scroll_ratio
                best_idx = int(round(ratio * max(0, len(self._tokens) - 1)))

            self._current_index = max(0, min(best_idx, len(self._tokens) - 1))
            return (self._current_index, snap.scroll_ratio)


# ---------------------------------------------------------------------------
# Smooth Paper-Roll Geometry & Sub-Pixel Scroll Physics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperRollMetrics:
    """Layout metrics for a virtual continuous paper-roll teleprompter canvas."""

    viewport_height: float
    document_height: float
    line_height: float
    guide_ratio: float
    guide_y: float
    top_lead_in_px: float
    bottom_lead_out_px: float
    max_scroll_y: float
    first_content_y: float = 0.0

    @property
    def read_line_start_scroll_y(self) -> float:
        """Scroll offset that aligns Line 1's visual top exactly with the read line."""
        raw = self.top_lead_in_px + self.first_content_y - self.guide_y
        return max(0.0, min(self.max_scroll_y, raw))

    def doc_top_y(self, scroll_y: float) -> float:
        """Viewport Y coordinate of document origin (y=0) at ``scroll_y``."""
        return self.top_lead_in_px - float(scroll_y)

    def doc_y_to_viewport_y(self, doc_y: float, scroll_y: float) -> float:
        """Convert a document-space Y coordinate to viewport-space Y."""
        return self.top_lead_in_px + float(doc_y) - float(scroll_y)

    def viewport_y_to_doc_y(self, viewport_y: float, scroll_y: float) -> float:
        """Convert a viewport-space Y coordinate to document-space Y."""
        return float(viewport_y) - self.top_lead_in_px + float(scroll_y)

    def scroll_y_for_doc_y_at_guide(self, doc_y: float) -> float:
        """Scroll offset that places ``doc_y`` directly on the reading guide line."""
        raw = self.top_lead_in_px + float(doc_y) - self.guide_y
        return max(0.0, min(self.max_scroll_y, raw))

    def compute_placeholder_line_ys(self, scroll_y: float) -> Tuple[List[float], List[float]]:
        """Return visible viewport Y positions for virtual top & bottom blank-line markers."""
        sy = float(scroll_y)
        line_h = self.line_height
        vp_h = self.viewport_height

        # Top lead-in lines above Line 1 (sorted top-to-bottom)
        first_line_y = self.top_lead_in_px + self.first_content_y - sy
        top_limit = self.top_lead_in_px + self.first_content_y + line_h
        top_ys: List[float] = []
        k = 1
        while k * line_h <= top_limit:
            y = first_line_y - k * line_h
            if y + line_h < 0.0:
                break
            if y < vp_h:
                top_ys.append(y)
            k += 1
        top_ys.reverse()

        # Bottom lead-out lines below the last line of the document
        doc_bottom_y = self.top_lead_in_px + self.document_height - sy
        bottom_ys: List[float] = []
        k = 0
        while k * line_h <= self.bottom_lead_out_px:
            y = doc_bottom_y + k * line_h
            if y > vp_h:
                break
            if y + line_h > 0.0:
                bottom_ys.append(y)
            k += 1

        return (top_ys, bottom_ys)


def compute_paper_roll_metrics(
    viewport_height: float,
    document_height: float,
    line_height: float,
    guide_ratio: float = PROMPTER_GUIDE_RATIO,
    first_content_y: float = 0.0,
) -> PaperRollMetrics:
    """Compute virtual paper-roll bounds with lead-in and lead-out blank-line runway."""
    vp_h = max(1.0, float(viewport_height))
    doc_h = max(0.0, float(document_height))
    line_h = max(12.0, float(line_height))
    g_ratio = max(0.05, min(0.85, float(guide_ratio)))
    guide_y = vp_h * g_ratio
    first_y = max(0.0, float(first_content_y))

    extra_runway = min(line_h * 2.0, vp_h * 0.28)
    top_lead_in_px = max(guide_y, min(vp_h * 0.65, guide_y + extra_runway))
    bottom_lead_out_px = max(line_h * 2.0, vp_h - guide_y)

    total_h = top_lead_in_px + doc_h + bottom_lead_out_px
    max_scroll_y = max(0.0, total_h - vp_h)

    return PaperRollMetrics(
        viewport_height=vp_h,
        document_height=doc_h,
        line_height=line_h,
        guide_ratio=g_ratio,
        guide_y=guide_y,
        top_lead_in_px=top_lead_in_px,
        bottom_lead_out_px=bottom_lead_out_px,
        max_scroll_y=max_scroll_y,
        first_content_y=first_y,
    )


def apply_zero_detent(
    prev_speed: float,
    delta: float,
    max_speed: float = MAX_AUTOSCROLL_SPEED,
) -> float:
    """Adjust speed with a clean zero-crossing stop detent clamped to ``[-max_speed, +max_speed]``."""
    prev = float(prev_speed)
    d = float(delta)
    limit = max(0.0, float(max_speed))
    candidate = prev + d
    if (prev > 0.0 and candidate <= 0.0) or (prev < 0.0 and candidate >= 0.0):
        return 0.0
    return max(-limit, min(limit, candidate))


class PrompterScrollController:
    """Sub-pixel smooth scroll controller supporting bidirectional velocity & damped position glides."""

    def __init__(self, max_scroll_y: float = 0.0) -> None:
        self.scroll_y: float = 0.0
        self.target_scroll_y: float = 0.0
        self.target_velocity: float = 0.0
        self.current_velocity: float = 0.0
        self.velocity_mode_active: bool = False
        self.max_scroll_y: float = max(0.0, float(max_scroll_y))

    def set_bounds(self, max_scroll_y: float, shift_y: float = 0.0) -> None:
        self.max_scroll_y = max(0.0, float(max_scroll_y))
        if shift_y != 0.0:
            self.scroll_y += float(shift_y)
            self.target_scroll_y += float(shift_y)
        self.scroll_y = max(0.0, min(self.max_scroll_y, self.scroll_y))
        self.target_scroll_y = max(0.0, min(self.max_scroll_y, self.target_scroll_y))

    def jump_to(self, y: float) -> None:
        clamped = max(0.0, min(self.max_scroll_y, float(y)))
        self.scroll_y = clamped
        self.target_scroll_y = clamped

    def glide_to(self, target_y: float) -> None:
        self.velocity_mode_active = False
        self.target_velocity = 0.0
        self.current_velocity = 0.0
        self.target_scroll_y = max(0.0, min(self.max_scroll_y, float(target_y)))

    def glide_by(self, delta_px: float) -> None:
        self.velocity_mode_active = False
        self.target_velocity = 0.0
        self.current_velocity = 0.0
        d = float(delta_px)
        remaining = self.target_scroll_y - self.scroll_y
        if remaining * d < 0.0:
            base = self.scroll_y
        else:
            base = self.target_scroll_y
        self.target_scroll_y = max(0.0, min(self.max_scroll_y, base + d))

    def set_target_velocity(self, speed_px_per_sec: float) -> float:
        clamped = max(-MAX_AUTOSCROLL_SPEED, min(MAX_AUTOSCROLL_SPEED, float(speed_px_per_sec)))
        self.target_velocity = clamped
        self.velocity_mode_active = abs(clamped) > 1e-6
        return self.target_velocity

    def adjust_velocity(
        self,
        delta_px_per_sec: float,
        *,
        from_zero_if_stopped: bool = True,
    ) -> float:
        if self.velocity_mode_active:
            prev = self.target_velocity
        elif from_zero_if_stopped:
            prev = 0.0
        else:
            prev = self.target_velocity
        next_speed = apply_zero_detent(prev, delta_px_per_sec, max_speed=MAX_AUTOSCROLL_SPEED)
        return self.set_target_velocity(next_speed)

    def apply_wheel_speed_delta(
        self,
        angle_delta_y: int,
        step_per_notch: float = WHEEL_SPEED_STEP,
    ) -> float:
        notches = -float(angle_delta_y) / 120.0
        return self.adjust_velocity(notches * float(step_per_notch), from_zero_if_stopped=True)

    def stop_immediate(self) -> None:
        self.target_velocity = 0.0
        self.current_velocity = 0.0
        self.velocity_mode_active = False
        self.target_scroll_y = self.scroll_y

    def stop_smooth(self) -> None:
        self.target_velocity = 0.0
        self.velocity_mode_active = False

    @property
    def is_animating(self) -> bool:
        return (
            self.velocity_mode_active
            or abs(self.current_velocity) > 0.0
            or abs(self.target_scroll_y - self.scroll_y) > POSITION_SNAP_EPSILON
        )

    def tick(self, dt_sec: float) -> Tuple[bool, bool]:
        """Advance smooth physics by ``dt_sec``.

        Returns ``(moved_or_active, hit_boundary)``.
        """
        dt = max(0.0, min(0.05, float(dt_sec)))
        if dt == 0.0:
            return (False, False)

        if self.velocity_mode_active or abs(self.current_velocity) > 0.0:
            tau = SPEED_SMOOTHING_TAU_SEC if self.velocity_mode_active else SPEED_BRAKE_TAU_SEC
            alpha = 1.0 - math.exp(-dt / tau)
            self.current_velocity += (self.target_velocity - self.current_velocity) * alpha
            if not self.velocity_mode_active and abs(self.current_velocity) < VELOCITY_SNAP_EPSILON:
                self.current_velocity = 0.0

            prev_y = self.scroll_y
            new_y = prev_y + self.current_velocity * dt

            if new_y <= 0.0 and (self.current_velocity < 0.0 or self.target_velocity < 0.0):
                self.scroll_y = 0.0
                self.target_scroll_y = 0.0
                self.current_velocity = 0.0
                self.target_velocity = 0.0
                self.velocity_mode_active = False
                return (abs(prev_y) > 1e-6, True)

            if new_y >= self.max_scroll_y and (
                self.current_velocity > 0.0 or self.target_velocity > 0.0
            ):
                self.scroll_y = self.max_scroll_y
                self.target_scroll_y = self.max_scroll_y
                self.current_velocity = 0.0
                self.target_velocity = 0.0
                self.velocity_mode_active = False
                return (abs(self.max_scroll_y - prev_y) > 1e-6, True)

            self.scroll_y = max(0.0, min(self.max_scroll_y, new_y))
            self.target_scroll_y = self.scroll_y
            return (
                abs(self.scroll_y - prev_y) > 1e-6 or abs(self.current_velocity) > 0.0,
                False,
            )

        diff = self.target_scroll_y - self.scroll_y
        if abs(diff) <= POSITION_SNAP_EPSILON:
            if diff != 0.0:
                self.scroll_y = self.target_scroll_y
                return (True, False)
            return (False, False)

        alpha = 1.0 - math.exp(-dt / DIRECT_SCROLL_TAU_SEC)
        self.scroll_y = max(0.0, min(self.max_scroll_y, self.scroll_y + diff * alpha))
        return (True, False)
