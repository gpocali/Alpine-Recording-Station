"""Teleprompter script engine, rich-text sanitizer, bracket-excluding lookahead tracker, and Whisper AI STT worker."""

from __future__ import annotations

import html
import http.client
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.audio_engine import resample_mono_signal

logger = logging.getLogger("AlpineRecorder.PrompterEngine")

SCRIPT_FILENAME = "script.html"
MIN_PROMPTER_FONT_SIZE = 16
MAX_PROMPTER_FONT_SIZE = 96
DEFAULT_PROMPTER_FONT_SIZE = 36

MIN_LOOKAHEAD_WORDS = 3
MAX_LOOKAHEAD_WORDS = 50
DEFAULT_LOOKAHEAD_WORDS = 12

MIN_AUTOSCROLL_SPEED = 5.0
MAX_AUTOSCROLL_SPEED = 300.0
DEFAULT_AUTOSCROLL_SPEED = 45.0

WHISPER_SAMPLE_RATE = 16000
WHISPER_AUDIO_CTX_SHORT = 384  # ~7.5s encoder context (4x less work than default 30s/1500)

WHISPER_MODEL_OPTIONS: tuple[tuple[str, str], ...] = (
    ("tiny.en-q5_1", "tiny.en-q5_1 — Fastest Quantized English (~31 MB, Recommended for Fanless / Low-Power)"),
    ("tiny.en-q8_0", "tiny.en-q8_0 — Fast Quantized English (~42 MB, High Fidelity)"),
    ("tiny.en", "tiny.en — Standard English FP16 (~75 MB)"),
    ("base.en-q5_1", "base.en-q5_1 — Balanced Quantized English (~57 MB, Recommended Accuracy)"),
    ("base.en", "base.en — Balanced English FP16 (~142 MB)"),
    ("small.en-q5_1", "small.en-q5_1 — High-Accuracy Quantized English (~182 MB)"),
    ("small.en", "small.en — Higher English Accuracy FP16 (~466 MB, Heavier CPU)"),
    ("tiny-q5_1", "tiny-q5_1 — Fastest Quantized Multilingual (~31 MB)"),
    ("tiny", "tiny — Fastest Multilingual FP16 (~75 MB)"),
    ("base-q5_1", "base-q5_1 — Balanced Quantized Multilingual (~57 MB)"),
    ("base", "base — Balanced Multilingual FP16 (~142 MB)"),
)

WHISPER_MODEL_URLS: Dict[str, str] = {
    "tiny.en-q5_1": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin",
    "tiny.en-q8_0": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q8_0.bin",
    "tiny.en": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin",
    "base.en-q5_1": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin",
    "base.en": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
    "small.en-q5_1": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q5_1.bin",
    "small.en": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin",
    "tiny-q5_1": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin",
    "tiny": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    "base-q5_1": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin",
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
}

WHISPER_CPP_REPO_URL = "https://github.com/ggml-org/whisper.cpp.git"

# Common short function words that should not trigger a distant jump on a lone single-word match
_COMMON_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "is",
        "it",
        "be",
        "as",
        "by",
        "for",
        "if",
        "so",
        "no",
        "we",
        "he",
        "me",
        "my",
        "up",
        "do",
        "i",
    }
)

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
_SAFE_DECO_RE = re.compile(r"^(?:none|underline|line-through|overline)(?:\s+(?:underline|line-through|overline))*$", re.IGNORECASE)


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
# Spoken-Word Tokenizer (Excludes (...), [...], {...}) & Lookahead Tracker
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSE_BRACKETS = frozenset(_OPEN_TO_CLOSE.values())


def normalize_word(word: str) -> str:
    """Normalize a word for speech-to-text comparison."""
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
    """Extract spoken word tokens while excluding any text inside (...), [...], or {...}.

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


def _words_similar(a: str, b: str) -> bool:
    """Return True if two normalized words match exactly or closely (for Whisper STT)."""
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4:
        if a.startswith(b) or b.startswith(a):
            if abs(len(a) - len(b)) <= 2:
                return True
        if SequenceMatcher(None, a, b).ratio() >= 0.80:
            return True
    return False


@dataclass
class ScriptAnchor:
    """Captures the talent's reading position before a live script edit."""

    token_index: int = 0
    before_words: Tuple[str, ...] = ()
    at_words: Tuple[str, ...] = ()
    scroll_ratio: float = 0.0
    total_tokens: int = 0


class PrompterTracker:
    """Tracks spoken script position, bracket-excluded lookahead, STT matching, and edit re-anchoring."""

    def __init__(self, lookahead_words: int = DEFAULT_LOOKAHEAD_WORDS) -> None:
        self._lock = threading.RLock()
        self._lookahead_words: int = max(
            MIN_LOOKAHEAD_WORDS, min(MAX_LOOKAHEAD_WORDS, int(lookahead_words))
        )
        self._plain_text: str = ""
        self._tokens: List[SpokenToken] = []
        self._non_spoken_spans: List[Tuple[int, int]] = []
        self._current_index: int = 0

    @property
    def lookahead_words(self) -> int:
        with self._lock:
            return self._lookahead_words

    @lookahead_words.setter
    def lookahead_words(self, value: int) -> None:
        with self._lock:
            self._lookahead_words = max(
                MIN_LOOKAHEAD_WORDS, min(MAX_LOOKAHEAD_WORDS, int(value))
            )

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

    def get_lookahead_tokens(self) -> List[SpokenToken]:
        """Return only the next ``lookahead_words`` spoken tokens (excluding (...), [...], {...})."""
        with self._lock:
            if not self._tokens:
                return []
            start = max(0, min(self._current_index, len(self._tokens)))
            end = min(len(self._tokens), start + self._lookahead_words)
            return list(self._tokens[start:end])

    def get_lookahead_prompt(self) -> str:
        """Build a clean Whisper initial_prompt string containing only spoken lookahead words."""
        return " ".join(tok.raw for tok in self.get_lookahead_tokens())

    def match_transcript(self, transcript: str) -> Optional[int]:
        """Match recognized speech against the spoken lookahead window.

        Returns the new ``current_index`` if the cursor advanced, or ``None`` if no match.
        """
        # Strip Whisper non-speech annotations such as [BLANK_AUDIO], (music), [inaudible]
        cleaned_transcript = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", transcript or "")
        raw_words = [normalize_word(m.group(0)) for m in _WORD_RE.finditer(cleaned_transcript)]
        heard = [w for w in raw_words if w]
        if not heard:
            return None

        with self._lock:
            if not self._tokens or self._current_index >= len(self._tokens):
                return None

            win_start = self._current_index
            win_end = min(len(self._tokens), win_start + self._lookahead_words)
            window = self._tokens[win_start:win_end]
            if not window:
                return None

            # Use the tail of the recognized chunk (most recently spoken words)
            tail = heard[-10:]
            best_advance_idx: Optional[int] = None
            best_score: float = 0.0

            # 1. Prefer multi-word phrase matches (2+ consecutive words in lookahead)
            if len(tail) >= 2:
                for w_off in range(len(window)):
                    for h_idx in range(len(tail)):
                        if not _words_similar(tail[h_idx], window[w_off].normalized):
                            continue
                        run_len = 1
                        while (
                            h_idx + run_len < len(tail)
                            and w_off + run_len < len(window)
                            and _words_similar(
                                tail[h_idx + run_len],
                                window[w_off + run_len].normalized,
                            )
                        ):
                            run_len += 1
                        if run_len >= 2:
                            matched_end = win_start + w_off + run_len - 1
                            # Favor longer runs and matches closer to the end of heard speech
                            recency_bonus = (h_idx + run_len) / float(len(tail))
                            distance_penalty = w_off * 0.05
                            score = (run_len * 2.0) + recency_bonus - distance_penalty
                            if score > best_score:
                                best_score = score
                                best_advance_idx = min(len(self._tokens) - 1, matched_end + 1)

            # 2. Single-word match fallback (allow immediate next words or distinctive content words)
            if best_advance_idx is None:
                for h_word in reversed(tail[-4:]):
                    for w_off, tok in enumerate(window):
                        if not _words_similar(h_word, tok.normalized):
                            continue
                        # Avoid jumping far ahead on tiny stop-words like "the", "a", "to"
                        if (
                            tok.normalized in _COMMON_STOP_WORDS
                            or len(tok.normalized) <= 2
                        ) and w_off > 1:
                            continue
                        best_advance_idx = min(len(self._tokens) - 1, win_start + w_off + 1)
                        break
                    if best_advance_idx is not None:
                        break

            if best_advance_idx is not None and best_advance_idx > self._current_index:
                self._current_index = best_advance_idx
                return self._current_index
            return None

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
            for phrase_len in (min(5, len(snap.at_words)), min(3, len(snap.at_words)), min(2, len(snap.at_words))):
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
# Pluggable Whisper AI Speech-to-Text Backend & Background Worker
# ---------------------------------------------------------------------------

def get_whisper_dir(storage_dir: Optional[Path] = None) -> Path:
    """Return the persistent directory on /storage for Whisper models and binaries."""
    base = Path(storage_dir) if storage_dir is not None else Path("/storage")
    return base / ".alpine-recorder" / "whisper"


def _is_english_model(model_name: str) -> bool:
    """Return True if the model name refers to an English-only Whisper model."""
    low = (model_name or "").strip().lower()
    return ".en" in low and (low.endswith(".en") or ".en-" in low or ".en." in low)


def _compute_whisper_threads(use_gpu: bool = False) -> int:
    """Choose a thread count that keeps fanless CPUs responsive for ALSA audio & UI."""
    cpus = max(1, int(os.cpu_count() or 2))
    if use_gpu:
        # Let the iGPU do the heavy lifting while keeping CPU cool and unpinned
        return max(1, min(2, cpus // 2))
    if cpus <= 1:
        return 1
    if cpus == 2:
        return 1
    # Leave at least 1 core free for real-time ALSA capture/playback and PyQt6 UI
    return max(2, min(4, cpus - 1))


def _low_priority_preexec() -> Optional[Callable[[], None]]:
    """Return a POSIX preexec_fn that lowers Whisper process priority (nice +10)."""
    if os.name != "posix":
        return None

    def _renice() -> None:
        try:
            os.nice(10)
        except OSError:
            pass

    return _renice


def detect_vulkan_gpu(
    dri_root: Optional[Path] = None,
    sys_drm_root: Optional[Path] = None,
    icd_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Detect integrated/discrete GPU render nodes and Vulkan ICD readiness on Linux."""
    if os.name != "posix" and dri_root is None and sys_drm_root is None:
        return {
            "available": False,
            "has_render_node": False,
            "vendor": "none",
            "icd_package": "",
            "detail": "Vulkan auto-detection is only active on Linux",
        }

    dri_path = dri_root if dri_root is not None else Path("/dev/dri")
    drm_path = sys_drm_root if sys_drm_root is not None else Path("/sys/class/drm")
    icd_path = icd_dir if icd_dir is not None else Path("/usr/share/vulkan/icd.d")

    render_nodes: List[Path] = []
    try:
        if dri_path.is_dir():
            render_nodes = sorted(dri_path.glob("renderD*"))
    except OSError:
        render_nodes = []

    vendor = "unknown"
    icd_package = ""
    try:
        if drm_path.is_dir():
            for card in sorted(drm_path.glob("card*")):
                vfile = card / "device" / "vendor"
                if vfile.is_file():
                    raw_vid = vfile.read_text(encoding="utf-8", errors="ignore").strip().lower()
                    if raw_vid == "0x8086":
                        vendor = "intel"
                        icd_package = "mesa-vulkan-intel"
                        break
                    if raw_vid == "0x1002":
                        vendor = "amd"
                        icd_package = "mesa-vulkan-ati"
                        break
                    if raw_vid == "0x14e4":
                        vendor = "broadcom"
                        icd_package = "mesa-vulkan-broadcom"
                        break
                compat = card / "device" / "of_node" / "compatible"
                if compat.is_file():
                    c_txt = compat.read_bytes().decode("utf-8", errors="ignore").lower()
                    if "brcm" in c_txt or "v3d" in c_txt:
                        vendor = "broadcom"
                        icd_package = "mesa-vulkan-broadcom"
                        break
                    if "mali" in c_txt or "panfrost" in c_txt:
                        vendor = "panfrost"
                        icd_package = "mesa-vulkan-panfrost"
                        break
    except OSError:
        pass

    icd_files: List[Path] = []
    try:
        if icd_path.is_dir():
            icd_files = sorted(icd_path.glob("*.json"))
    except OSError:
        icd_files = []

    has_render = len(render_nodes) > 0
    has_icd = len(icd_files) > 0
    available = has_render and has_icd

    if available:
        detail = f"Vulkan iGPU ready ({vendor}, {len(icd_files)} ICD)"
    elif has_render:
        detail = (
            f"GPU render node detected ({vendor}), Vulkan ICD not installed yet"
            + (f" (install {icd_package})" if icd_package else "")
        )
    else:
        detail = "No DRM render node (/dev/dri/renderD*) detected (CPU-only mode)"

    return {
        "available": available,
        "has_render_node": has_render,
        "vendor": vendor,
        "icd_package": icd_package,
        "icd_count": len(icd_files),
        "detail": detail,
    }


def _find_whisper_server_binary(
    custom_binary: str = "", storage_dir: Optional[Path] = None
) -> Optional[str]:
    candidates: List[str] = []
    if custom_binary and str(custom_binary).strip():
        cb = Path(str(custom_binary).strip())
        if cb.name.lower() in ("whisper-server", "whisper-server.exe"):
            candidates.append(str(cb))
        elif cb.parent and str(cb.parent) not in ("", "."):
            candidates.append(str(cb.parent / "whisper-server"))
    if storage_dir is not None:
        candidates.append(str(get_whisper_dir(storage_dir) / "bin" / "whisper-server"))
    candidates.extend(
        [
            "/storage/.alpine-recorder/whisper/bin/whisper-server",
            "/opt/alpine-recorder/bin/whisper-server",
            "whisper-server",
            "/usr/local/bin/whisper-server",
            "/usr/bin/whisper-server",
        ]
    )
    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    return None


def _probe_binary_flags(binary_path: str) -> Dict[str, bool]:
    """Probe a whisper.cpp binary's --help output to safely enable optimization flags."""
    flags: Dict[str, bool] = {
        "ok": False,
        "audio_ctx": False,
        "flash_attn": False,
        "no_timestamps": False,
        "no_prints": False,
        "beam_size": False,
        "best_of": False,
        "no_fallback": False,
        "no_gpu": False,
        "language": False,
        "vulkan_linked": False,
    }
    try:
        proc = subprocess.run(
            [str(binary_path), "-h"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        help_text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        if proc.returncode in (0, 1) or bool(help_text.strip()):
            flags["ok"] = True
        low = help_text.lower()
        flags["audio_ctx"] = ("--audio-ctx" in low) or (" -ac " in low) or ("-ac," in low)
        flags["flash_attn"] = ("--flash-attn" in low) or (" -fa " in low) or ("-fa," in low)
        flags["no_timestamps"] = ("--no-timestamps" in low) or (" -nt " in low) or ("-nt," in low)
        flags["no_prints"] = ("--no-prints" in low) or (" -np " in low) or ("-np," in low)
        flags["beam_size"] = ("--beam-size" in low) or (" -bs " in low) or ("-bs," in low)
        flags["best_of"] = ("--best-of" in low) or (" -bo " in low) or ("-bo," in low)
        flags["no_fallback"] = ("--no-fallback" in low) or (" -nf " in low) or ("-nf," in low)
        flags["no_gpu"] = ("--no-gpu" in low) or (" -ng " in low) or ("-ng," in low)
        flags["language"] = ("--language" in low) or (" -l " in low) or ("-l," in low)
        flags["vulkan_linked"] = "vulkan" in low
    except Exception:
        return flags

    # On Linux, also check if libvulkan is linked into the binary
    if os.name == "posix" and not flags["vulkan_linked"]:
        ldd_bin = shutil.which("ldd")
        if ldd_bin:
            try:
                ldd_proc = subprocess.run(
                    [ldd_bin, str(binary_path)],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if "libvulkan" in (ldd_proc.stdout or "").lower():
                    flags["vulkan_linked"] = True
            except Exception:
                pass
    return flags


def _encode_pcm16_wav_bytes(audio_16k: np.ndarray) -> bytes:
    """Encode a 16 kHz mono float32 numpy array into in-memory 16-bit PCM WAV bytes."""
    pcm16 = (np.clip(audio_16k, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(WHISPER_SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _build_multipart_form_data(
    fields: Dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str = "audio/wav",
) -> Tuple[bytes, str]:
    """Build an RFC 7578 multipart/form-data payload with zero external dependencies."""
    boundary = f"----AlpineRecorderWhisper{uuid.uuid4().hex}"
    parts: List[bytes] = []
    for key, val in fields.items():
        if val is None:
            continue
        parts.append(f"--{boundary}\r\n".encode("ascii"))
        parts.append(
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8")
        )
        parts.append(f"{val}\r\n".encode("utf-8"))
    parts.append(f"--{boundary}\r\n".encode("ascii"))
    parts.append(
        (
            f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return (b"".join(parts), f"multipart/form-data; boundary={boundary}")


def _parse_whisper_server_response(raw_body: bytes) -> str:
    """Extract transcribed text from a whisper-server JSON or plain-text HTTP response."""
    text = (raw_body or b"").decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    if text.startswith("{"):
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                if isinstance(payload.get("text"), str):
                    return payload["text"].strip()
                if isinstance(payload.get("segments"), list):
                    return " ".join(
                        str(seg.get("text", "")).strip()
                        for seg in payload["segments"]
                        if isinstance(seg, dict)
                    ).strip()
        except Exception:
            pass
    return text


def _find_whisper_cli_binary(
    custom_binary: str = "", storage_dir: Optional[Path] = None
) -> Optional[str]:
    candidates: List[str] = []
    if custom_binary and str(custom_binary).strip():
        candidates.append(str(custom_binary).strip())
    if storage_dir is not None:
        candidates.append(str(get_whisper_dir(storage_dir) / "bin" / "whisper-cli"))
    candidates.extend(
        [
            "/storage/.alpine-recorder/whisper/bin/whisper-cli",
            "/opt/alpine-recorder/bin/whisper-cli",
            "whisper-cli",
            "whisper-cpp",
            "/usr/local/bin/whisper-cli",
            "/usr/bin/whisper-cli",
        ]
    )
    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    return None


def _find_ggml_model_file(model_name: str, storage_dir: Optional[Path] = None) -> Optional[Path]:
    raw = (model_name or "tiny.en").strip()
    if raw:
        direct = Path(raw)
        if direct.is_file():
            return direct
    fname = raw if raw.endswith(".bin") else f"ggml-{raw}.bin"
    search_dirs: List[Path] = []
    if storage_dir is not None:
        search_dirs.append(Path(storage_dir) / ".alpine-recorder" / "whisper")
        search_dirs.append(Path(storage_dir) / "whisper")
    search_dirs.extend(
        [
            Path("/storage/.alpine-recorder/whisper"),
            Path("/opt/alpine-recorder/whisper"),
            Path("/usr/share/whisper"),
            Path.home() / ".cache" / "whisper",
        ]
    )
    for d in search_dirs:
        cand = d / fname
        if cand.is_file():
            return cand
    return None


def detect_whisper_backend(
    model_name: str = "tiny.en",
    custom_binary: str = "",
    storage_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Probe available local Whisper AI backends without blocking or crashing."""
    try:
        import faster_whisper  # type: ignore[import-not-found]  # noqa: F401

        return {
            "available": True,
            "backend": "faster-whisper",
            "detail": f"faster-whisper (Python CTranslate2, model: {model_name})",
        }
    except Exception:
        pass

    try:
        import pywhispercpp  # type: ignore[import-not-found]  # noqa: F401

        return {
            "available": True,
            "backend": "pywhispercpp",
            "detail": f"pywhispercpp (whisper.cpp Python bindings, model: {model_name})",
        }
    except Exception:
        pass

    server_bin = _find_whisper_server_binary(custom_binary, storage_dir=storage_dir)
    cli_bin = _find_whisper_cli_binary(custom_binary, storage_dir=storage_dir)
    ggml = _find_ggml_model_file(model_name, storage_dir=storage_dir)
    vk_info = detect_vulkan_gpu()

    # Prefer persistent whisper-server over per-chunk whisper-cli to eliminate model reload overhead
    if server_bin:
        if ggml is not None:
            accel_hint = "Vulkan iGPU" if vk_info.get("available") else "Native CPU"
            return {
                "available": True,
                "backend": "whisper-server",
                "binary": server_bin,
                "cli_binary": cli_bin or "",
                "model_path": str(ggml),
                "vulkan_available": bool(vk_info.get("available")),
                "detail": f"whisper.cpp Persistent Server ({Path(server_bin).name}, {ggml.name}, {accel_hint})",
            }
        return {
            "available": False,
            "backend": "whisper-server",
            "binary": server_bin,
            "cli_binary": cli_bin or "",
            "vulkan_available": bool(vk_info.get("available")),
            "detail": (
                f"whisper-server found ({server_bin}), but GGML model 'ggml-{model_name}.bin' "
                "was not found in /storage/.alpine-recorder/whisper/"
            ),
        }

    if cli_bin:
        if ggml is not None:
            return {
                "available": True,
                "backend": "whisper-cli",
                "binary": cli_bin,
                "model_path": str(ggml),
                "vulkan_available": bool(vk_info.get("available")),
                "detail": f"whisper.cpp CLI ({Path(cli_bin).name}, {ggml.name} — rebuild for faster whisper-server)",
            }
        return {
            "available": False,
            "backend": "whisper-cli",
            "binary": cli_bin,
            "vulkan_available": bool(vk_info.get("available")),
            "detail": (
                f"whisper-cli found ({cli_bin}), but GGML model 'ggml-{model_name}.bin' "
                "was not found in /storage/.alpine-recorder/whisper/"
            ),
        }

    try:
        import whisper  # type: ignore[import-not-found]  # noqa: F401

        return {
            "available": True,
            "backend": "openai-whisper",
            "detail": f"openai-whisper (Python, model: {model_name})",
        }
    except Exception:
        pass

    return {
        "available": False,
        "backend": "none",
        "detail": (
            "No local Whisper backend detected. Install 'faster-whisper', 'pywhispercpp', "
            "or place 'whisper-cli' + 'ggml-tiny.en.bin' in /storage/.alpine-recorder/whisper/."
        ),
    }


class WhisperSpeechWorker:
    """Background low-latency Whisper STT worker gated by mic mute and Talkback state."""

    def __init__(
        self,
        tracker: PrompterTracker,
        on_advance: Optional[Callable[[int, str], None]] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
        model_name: str = "tiny.en",
        custom_binary: str = "",
        storage_dir: Optional[Path] = None,
        transcribe_fn: Optional[Callable[[np.ndarray, str], str]] = None,
    ) -> None:
        self.tracker = tracker
        self.on_advance = on_advance
        self.on_status = on_status
        self.model_name = (model_name or "tiny.en").strip() or "tiny.en"
        self.custom_binary = (custom_binary or "").strip()
        self.storage_dir = storage_dir
        self._custom_transcribe_fn = transcribe_fn

        self._lock = threading.Lock()
        self._running = threading.Event()
        self._enabled = False
        self._talkback_active = False
        self._thread: Optional[threading.Thread] = None

        # Rolling 2.0-second 16 kHz mono buffer
        self._max_buf_samples = int(WHISPER_SAMPLE_RATE * 2.0)
        self._audio_chunks: List[np.ndarray] = []
        self._buffered_samples: int = 0
        self._new_samples_since_infer: int = 0

        self._backend_name: str = "none"
        self._model_obj: Any = None
        self._cli_binary: Optional[str] = None
        self._server_binary: Optional[str] = None
        self._cli_model_path: Optional[Path] = None
        self._cli_timeout_sec: float = 12.0
        self._cli_use_minimal_flags: bool = False
        self._binary_flags: Dict[str, bool] = {}
        self._use_vulkan_gpu: bool = False
        self._server_proc: Optional[subprocess.Popen[str]] = None
        self._server_port: int = 0
        self._server_conn: Optional[http.client.HTTPConnection] = None
        self._last_infer_ms: float = 0.0
        self._consecutive_errors: int = 0
        self._status_code: str = "idle"
        self._status_message: str = "AI Follow Off"

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def last_infer_ms(self) -> float:
        return self._last_infer_ms

    @property
    def status(self) -> Tuple[str, str]:
        return (self._status_code, self._status_message)

    def _emit_status(self, code: str, message: str) -> None:
        self._status_code = code
        self._status_message = message
        if self.on_status is not None:
            try:
                self.on_status(code, message)
            except Exception:
                pass

    def set_talkback_active(self, active: bool) -> None:
        with self._lock:
            self._talkback_active = bool(active)
            if self._talkback_active:
                self._audio_chunks.clear()
                self._buffered_samples = 0
                self._new_samples_since_infer = 0

    def push_audio(
        self, mono_samples: np.ndarray, sample_rate: int, is_muted: bool
    ) -> None:
        """Feed live microphone audio from AudioEngine (non-blocking)."""
        if not self._running.is_set() or is_muted:
            return
        if mono_samples is None or mono_samples.size == 0:
            return
        with self._lock:
            if self._talkback_active:
                return
        resampled = resample_mono_signal(
            mono_samples.astype(np.float32, copy=False),
            int(sample_rate),
            WHISPER_SAMPLE_RATE,
        ).astype(np.float32, copy=False)
        if resampled.size == 0:
            return
        with self._lock:
            self._audio_chunks.append(resampled)
            self._buffered_samples += int(resampled.size)
            self._new_samples_since_infer += int(resampled.size)
            while self._buffered_samples > self._max_buf_samples and len(self._audio_chunks) > 1:
                dropped = self._audio_chunks.pop(0)
                self._buffered_samples -= int(dropped.size)

    def start(self) -> bool:
        if self._running.is_set():
            return True
        if self._custom_transcribe_fn is None:
            info = detect_whisper_backend(
                model_name=self.model_name,
                custom_binary=self.custom_binary,
                storage_dir=self.storage_dir,
            )
            if not info.get("available"):
                self._emit_status("unavailable", str(info.get("detail") or "Whisper unavailable"))
                return False
            self._backend_name = str(info["backend"])
            if self._backend_name == "whisper-server":
                self._server_binary = info.get("binary")
                self._cli_binary = info.get("cli_binary") or None
            else:
                self._server_binary = None
                self._cli_binary = info.get("binary")
            self._cli_model_path = Path(info["model_path"]) if info.get("model_path") else None
            self._use_vulkan_gpu = bool(info.get("vulkan_available", False))
        else:
            self._backend_name = "custom"

        self._running.set()
        self._emit_status("loading", f"Loading Whisper ({self._backend_name})...")
        self._thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="PrompterWhisperSTT"
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running.clear()
        self._stop_whisper_server()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._stop_whisper_server()
        with self._lock:
            self._audio_chunks.clear()
            self._buffered_samples = 0
            self._new_samples_since_infer = 0
        self._emit_status("idle", "AI Follow Off")

    @staticmethod
    def _allocate_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _build_server_command(self, port: int, flags: Optional[Dict[str, bool]] = None) -> List[str]:
        fl = flags if flags is not None else self._binary_flags
        gpu_active = bool(self._use_vulkan_gpu and fl.get("vulkan_linked", False))
        threads = str(_compute_whisper_threads(use_gpu=gpu_active))
        cmd = [
            str(self._server_binary),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-m",
            str(self._cli_model_path),
            "-t",
            threads,
        ]
        if fl.get("beam_size", True):
            cmd.extend(["-bs", "1"])
        if fl.get("best_of", True):
            cmd.extend(["-bo", "1"])
        if fl.get("no_fallback", True):
            cmd.append("-nf")
        if fl.get("audio_ctx", False):
            cmd.extend(["-ac", str(WHISPER_AUDIO_CTX_SHORT)])
        if fl.get("flash_attn", False):
            cmd.append("-fa")
        if fl.get("language", True) and _is_english_model(self.model_name):
            cmd.extend(["-l", "en"])
        return cmd

    def _stop_whisper_server(self) -> None:
        conn = self._server_conn
        self._server_conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        proc = self._server_proc
        self._server_proc = None
        self._server_port = 0
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass

    def _start_whisper_server(self) -> bool:
        if not (self._server_binary and self._cli_model_path and self._cli_model_path.is_file()):
            return False
        self._stop_whisper_server()
        self._binary_flags = _probe_binary_flags(str(self._server_binary))
        if not self._binary_flags.get("ok"):
            return False

        port = self._allocate_loopback_port()
        cmd = self._build_server_command(port, self._binary_flags)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=_low_priority_preexec(),
            )
        except Exception as exc:
            logger.warning("Failed to launch whisper-server: %s", exc)
            return False

        self._server_proc = proc
        self._server_port = port

        # Wait for whisper-server HTTP endpoint to finish loading the model
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline and self._running.is_set():
            if proc.poll() is not None:
                logger.warning("whisper-server exited during startup (code %s)", proc.returncode)
                self._stop_whisper_server()
                return False
            try:
                probe_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
                try:
                    probe_conn.request("GET", "/health")
                    resp = probe_conn.getresponse()
                    resp.read()
                    if resp.status < 500:
                        return True
                finally:
                    probe_conn.close()
            except Exception:
                pass
            time.sleep(0.1)

        self._stop_whisper_server()
        return False

    def _load_backend_model(self) -> bool:
        if self._custom_transcribe_fn is not None:
            return True
        self._cli_use_minimal_flags = False
        self._consecutive_errors = 0
        try:
            if self._backend_name == "faster-whisper":
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]

                self._model_obj = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=_compute_whisper_threads(use_gpu=False),
                )
                return True
            if self._backend_name == "pywhispercpp":
                from pywhispercpp.model import Model  # type: ignore[import-not-found]

                local_ggml = _find_ggml_model_file(self.model_name, storage_dir=self.storage_dir)
                model_arg = str(local_ggml) if local_ggml is not None else self.model_name
                self._model_obj = Model(
                    model_arg,
                    n_threads=_compute_whisper_threads(use_gpu=False),
                    print_realtime=False,
                    print_progress=False,
                )
                return True
            if self._backend_name == "whisper-server":
                if self._start_whisper_server():
                    return True
                # Graceful fallback to whisper-cli if persistent server failed to start
                if self._cli_binary and self._cli_model_path and self._cli_model_path.is_file():
                    logger.warning("whisper-server unavailable; falling back to whisper-cli.")
                    self._backend_name = "whisper-cli"
                else:
                    self._emit_status("error", "whisper-server failed to start.")
                    return False
            if self._backend_name == "whisper-cli":
                if not (self._cli_binary and self._cli_model_path and self._cli_model_path.is_file()):
                    self._emit_status("error", "whisper-cli binary or GGML model file is missing.")
                    return False
                self._binary_flags = _probe_binary_flags(str(self._cli_binary))
                if not self._binary_flags.get("ok"):
                    self._emit_status("error", "whisper-cli failed health check.")
                    return False
                return True
            if self._backend_name == "openai-whisper":
                import whisper  # type: ignore[import-not-found]

                self._model_obj = whisper.load_model(self.model_name)
                return True
        except Exception as exc:
            logger.warning("Failed to initialize Whisper backend %s: %s", self._backend_name, exc)
            self._emit_status("error", f"Whisper load failed: {exc}")
            return False
        return False

    def _transcribe_buffer(self, audio_16k: np.ndarray, prompt: str) -> str:
        audio_f32 = np.ascontiguousarray(audio_16k, dtype=np.float32)
        if self._custom_transcribe_fn is not None:
            return str(self._custom_transcribe_fn(audio_f32, prompt) or "")

        if self._backend_name == "faster-whisper" and self._model_obj is not None:
            segments, _info = self._model_obj.transcribe(
                audio_f32,
                language="en" if _is_english_model(self.model_name) else None,
                initial_prompt=prompt or None,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            return " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", ""))

        if self._backend_name == "pywhispercpp" and self._model_obj is not None:
            segments = self._model_obj.transcribe(audio_f32, initial_prompt=prompt or "")
            return " ".join(getattr(seg, "text", "").strip() for seg in segments)

        if self._backend_name == "whisper-server" and self._server_port > 0:
            return self._transcribe_via_server(audio_f32, prompt)

        if self._backend_name == "whisper-cli" and self._cli_binary and self._cli_model_path:
            return self._transcribe_via_cli(audio_f32, prompt)

        if self._backend_name == "openai-whisper" and self._model_obj is not None:
            res = self._model_obj.transcribe(
                audio_f32,
                fp16=False,
                initial_prompt=prompt or None,
                condition_on_previous_text=False,
            )
            return str(res.get("text") or "")

        return ""

    def _transcribe_via_server(self, audio_16k: np.ndarray, prompt: str) -> str:
        if self._server_proc is None or self._server_proc.poll() is not None:
            if not self._start_whisper_server():
                raise RuntimeError("whisper-server process is not running")

        wav_bytes = _encode_pcm16_wav_bytes(audio_16k)
        fields: Dict[str, str] = {
            "temperature": "0.0",
            "temperature_inc": "0.0",
            "response_format": "json",
            "no_timestamps": "true",
        }
        if _is_english_model(self.model_name):
            fields["language"] = "en"
        if prompt:
            fields["prompt"] = prompt[:240]

        body, content_type = _build_multipart_form_data(
            fields=fields,
            file_field="file",
            filename="chunk.wav",
            file_bytes=wav_bytes,
        )
        headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                if self._server_conn is None:
                    self._server_conn = http.client.HTTPConnection(
                        "127.0.0.1", self._server_port, timeout=self._cli_timeout_sec
                    )
                self._server_conn.request("POST", "/inference", body=body, headers=headers)
                resp = self._server_conn.getresponse()
                resp_body = resp.read()
                if resp.status != 200:
                    raise RuntimeError(
                        f"whisper-server HTTP {resp.status}: "
                        f"{resp_body.decode('utf-8', errors='ignore').strip()[:160]}"
                    )
                return _parse_whisper_server_response(resp_body)
            except Exception as exc:
                last_exc = exc
                if self._server_conn is not None:
                    try:
                        self._server_conn.close()
                    except Exception:
                        pass
                    self._server_conn = None
                if attempt == 0 and (self._server_proc is None or self._server_proc.poll() is not None):
                    if not self._start_whisper_server():
                        break
        raise RuntimeError(f"whisper-server request failed: {last_exc}")

    def _build_cli_command(
        self, wav_path: str, prompt: str, minimal: bool = False
    ) -> List[str]:
        gpu_active = bool(self._use_vulkan_gpu and self._binary_flags.get("vulkan_linked", False))
        threads = str(_compute_whisper_threads(use_gpu=gpu_active))
        cmd = [
            str(self._cli_binary),
            "-m",
            str(self._cli_model_path),
            "-f",
            wav_path,
            "-nt",
            "-np",
            "-t",
            threads,
        ]
        if not minimal:
            # Fast single-pass greedy decoding (avoids 5x best-of + 6x temperature fallback timeouts on CPU)
            cmd.extend(["-bs", "1", "-bo", "1", "-nf"])
            if self._binary_flags.get("audio_ctx", False):
                cmd.extend(["-ac", str(WHISPER_AUDIO_CTX_SHORT)])
            if self._binary_flags.get("flash_attn", False):
                cmd.append("-fa")
            if _is_english_model(self.model_name):
                cmd.extend(["-l", "en"])
        if prompt:
            cmd.extend(["--prompt", prompt[:240]])
        return cmd

    def _transcribe_via_cli(self, audio_16k: np.ndarray, prompt: str) -> str:
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            with open(tmp_path, "wb") as wf:
                wf.write(_encode_pcm16_wav_bytes(audio_16k))

            cmd = self._build_cli_command(
                tmp_path, prompt, minimal=self._cli_use_minimal_flags
            )
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._cli_timeout_sec,
                check=False,
                preexec_fn=_low_priority_preexec(),
            )
            if proc.returncode != 0 and not self._cli_use_minimal_flags:
                err_l = (proc.stderr or "").lower()
                if any(tok in err_l for tok in ("unknown", "invalid", "unrecognized", "option", "argument")):
                    self._cli_use_minimal_flags = True
                    cmd = self._build_cli_command(tmp_path, prompt, minimal=True)
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=self._cli_timeout_sec,
                        check=False,
                        preexec_fn=_low_priority_preexec(),
                    )
            if proc.returncode != 0:
                err_excerpt = (proc.stderr or proc.stdout or "").strip().splitlines()
                detail = err_excerpt[-1][:180] if err_excerpt else f"exit code {proc.returncode}"
                raise RuntimeError(f"whisper-cli failed ({proc.returncode}): {detail}")
            return (proc.stdout or "").strip()
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _worker_loop(self) -> None:
        if not self._load_backend_model():
            self._running.clear()
            return
        accel_tag = (
            "Vulkan iGPU"
            if (self._use_vulkan_gpu and self._binary_flags.get("vulkan_linked", False))
            else self._backend_name
        )
        self._emit_status("listening", f"AI Listening ({accel_tag})")

        min_new_samples = int(WHISPER_SAMPLE_RATE * 0.45)
        min_window_samples = int(WHISPER_SAMPLE_RATE * 0.50)

        try:
            while self._running.is_set():
                time.sleep(0.12)
                with self._lock:
                    if (
                        self._talkback_active
                        or self._new_samples_since_infer < min_new_samples
                        or self._buffered_samples < min_window_samples
                    ):
                        continue
                    audio_window = np.concatenate(self._audio_chunks)
                    if audio_window.size > self._max_buf_samples:
                        audio_window = audio_window[-self._max_buf_samples :]
                    self._new_samples_since_infer = 0

                # Studio-friendly energy VAD (~-52 dBFS RMS / -36 dBFS peak)
                rms = float(np.sqrt(np.mean(audio_window * audio_window)))
                peak = float(np.max(np.abs(audio_window)))
                if rms < 0.0025 and peak < 0.015:
                    continue

                # Auto-gain normalize the STT copy only so quiet studio mics with 24-bit headroom
                # are clearly transcribed by Whisper without triggering [BLANK_AUDIO]
                if 0.0 < peak < 0.5:
                    gain = min(12.0, 0.7 / peak)
                    audio_stt = np.clip(audio_window * gain, -1.0, 1.0).astype(
                        np.float32, copy=False
                    )
                else:
                    audio_stt = np.ascontiguousarray(audio_window, dtype=np.float32)

                prompt = self.tracker.get_lookahead_prompt()
                if not prompt:
                    continue

                t0 = time.monotonic()
                try:
                    transcript = self._transcribe_buffer(audio_stt, prompt)
                except Exception as exc:
                    self._consecutive_errors += 1
                    logger.warning("Whisper transcription error (%s): %s", self._backend_name, exc)
                    if self._consecutive_errors >= 2:
                        self._emit_status("error", f"Whisper STT error: {exc}")
                    continue
                self._last_infer_ms = (time.monotonic() - t0) * 1000.0

                if self._consecutive_errors > 0 or self._status_code == "error":
                    self._consecutive_errors = 0
                self._emit_status(
                    "listening",
                    f"AI Listening ({accel_tag} • {int(round(self._last_infer_ms))} ms)",
                )

                if not transcript:
                    continue

                new_idx = self.tracker.match_transcript(transcript)
                if new_idx is not None and self.on_advance is not None:
                    try:
                        self.on_advance(new_idx, transcript)
                    except Exception:
                        pass
        finally:
            self._stop_whisper_server()


# ---------------------------------------------------------------------------
# Whisper AI Model & Engine Installer (For Settings UI, install.sh & CLI)
# ---------------------------------------------------------------------------

def download_whisper_model(
    model_name: str = "tiny.en",
    storage_dir: Optional[Path] = None,
    on_progress: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    url_override: Optional[str] = None,
) -> Tuple[bool, str, Optional[Path]]:
    """Download a GGML Whisper model into persistent /storage/.alpine-recorder/whisper/."""
    import urllib.request

    clean_model = (model_name or "tiny.en").strip() or "tiny.en"
    url = url_override or WHISPER_MODEL_URLS.get(clean_model)
    if not url:
        return (False, f"Unknown Whisper model '{clean_model}'.", None)

    whisper_dir = get_whisper_dir(storage_dir)
    try:
        whisper_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return (False, f"Could not create whisper directory {whisper_dir}: {exc}", None)

    fname = clean_model if clean_model.endswith(".bin") else f"ggml-{clean_model}.bin"
    dest_path = whisper_dir / fname
    if dest_path.is_file() and dest_path.stat().st_size > 1024 * 1024:
        if on_progress:
            on_progress(100, f"Model '{fname}' is already installed.")
        return (True, f"Model '{fname}' already installed at {dest_path}.", dest_path)

    tmp_path = whisper_dir / f".{fname}.part"
    if on_progress:
        on_progress(5, f"Downloading {fname}...")

    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "Alpine-Recording-Station/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            total_hdr = resp.headers.get("Content-Length")
            total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
            downloaded = 0
            with tmp_path.open("wb") as out_f:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        tmp_path.unlink(missing_ok=True)
                        return (False, "Download cancelled.", None)
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if on_progress:
                        if total_bytes > 0:
                            pct = min(99, max(5, int(round((downloaded / total_bytes) * 100))))
                            dl_mb = downloaded / (1024.0 * 1024.0)
                            tot_mb = total_bytes / (1024.0 * 1024.0)
                            on_progress(pct, f"Downloading {fname}: {dl_mb:.1f} / {tot_mb:.1f} MB ({pct}%)")
                        else:
                            dl_mb = downloaded / (1024.0 * 1024.0)
                            on_progress(50, f"Downloading {fname}: {dl_mb:.1f} MB...")
                out_f.flush()
                if hasattr(os, "fsync"):
                    try:
                        os.fsync(out_f.fileno())
                    except OSError:
                        pass
        tmp_path.replace(dest_path)
        if on_progress:
            on_progress(100, f"Downloaded {fname} successfully.")
        return (True, f"Downloaded {fname} to {dest_path}.", dest_path)
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return (False, f"Failed to download {fname}: {exc}", None)


def install_whisper_cli_binary(
    storage_dir: Optional[Path] = None,
    custom_binary: str = "",
    on_progress: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    enable_vulkan: Optional[bool] = None,
    force_rebuild: bool = False,
) -> Tuple[bool, str, Optional[Path]]:
    """Ensure optimized whisper-server & whisper-cli binaries are installed on /storage.

    Compiles with native host SIMD (``-DGGML_NATIVE=ON``) and optional Vulkan iGPU
    offload (``-DGGML_VULKAN=ON`` when a DRM render node is present), falling back
    cleanly to native CPU if Vulkan build dependencies are unavailable.
    """
    existing_server = _find_whisper_server_binary(custom_binary, storage_dir=storage_dir)
    existing_cli = _find_whisper_cli_binary(custom_binary, storage_dir=storage_dir)
    if not force_rebuild and existing_server:
        if on_progress:
            on_progress(100, f"Found existing whisper-server at {existing_server}.")
        return (True, f"Found whisper-server at {existing_server}.", Path(existing_server))
    if not force_rebuild and custom_binary and existing_cli:
        if on_progress:
            on_progress(100, f"Found custom whisper-cli at {existing_cli}.")
        return (True, f"Found whisper-cli at {existing_cli}.", Path(existing_cli))

    if os.name != "posix":
        if existing_cli:
            if on_progress:
                on_progress(100, f"Found existing whisper-cli at {existing_cli}.")
            return (True, f"Found whisper-cli at {existing_cli}.", Path(existing_cli))
        return (
            False,
            "Automatic whisper.cpp compilation is supported on Alpine Linux. "
            "On Windows/macOS, install 'faster-whisper' via pip or place whisper-server / whisper-cli on PATH.",
            None,
        )

    whisper_bin_dir = get_whisper_dir(storage_dir) / "bin"
    whisper_bin_dir.mkdir(parents=True, exist_ok=True)
    dest_server = whisper_bin_dir / "whisper-server"
    dest_cli = whisper_bin_dir / "whisper-cli"

    vk_probe = detect_vulkan_gpu()
    want_vulkan = bool(vk_probe.get("has_render_node")) if enable_vulkan is None else bool(enable_vulkan)
    vulkan_ready = False

    apk_bin = shutil.which("apk")
    if apk_bin:
        if on_progress:
            on_progress(15, "Installing Alpine C++ build tools (git, cmake, make, g++, pkgconf)...")
        subprocess.run(
            [apk_bin, "add", "git", "cmake", "make", "g++", "linux-headers", "pkgconf"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if want_vulkan:
            vk_runtime_pkgs = ["vulkan-loader"]
            icd_pkg = str(vk_probe.get("icd_package") or "")
            if icd_pkg:
                vk_runtime_pkgs.append(icd_pkg)
            vk_build_pkgs = [
                "vulkan-headers",
                "vulkan-loader-dev",
                "shaderc",
                "spirv-headers",
                "glslang",
            ]
            if on_progress:
                on_progress(
                    22,
                    f"Installing Vulkan iGPU packages ({', '.join(vk_runtime_pkgs + vk_build_pkgs)})...",
                )
            vk_res = subprocess.run(
                [apk_bin, "add", *vk_runtime_pkgs, *vk_build_pkgs],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if vk_res.returncode != 0:
                # Retry without optional glslang if not present in this Alpine release
                vk_build_pkgs = ["vulkan-headers", "vulkan-loader-dev", "shaderc", "spirv-headers"]
                vk_res = subprocess.run(
                    [apk_bin, "add", *vk_runtime_pkgs, *vk_build_pkgs],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            if vk_res.returncode == 0 and shutil.which("glslc"):
                vulkan_ready = True
                # Cache Vulkan runtime packages for diskless Alpine reboot persistence
                apk_cache_dir = (
                    (Path(storage_dir) if storage_dir is not None else Path("/storage"))
                    / ".alpine-recorder"
                    / "apk-cache"
                )
                if apk_cache_dir.is_dir():
                    subprocess.run(
                        [apk_bin, "fetch", "--recursive", "-o", str(apk_cache_dir), *vk_runtime_pkgs],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
            else:
                logger.info("Vulkan build packages unavailable; building native CPU whisper.cpp.")
    elif want_vulkan and shutil.which("glslc"):
        vulkan_ready = True

    git_bin = shutil.which("git")
    cmake_bin = shutil.which("cmake")
    if not git_bin or not cmake_bin:
        return (
            False,
            "Missing git or cmake to build whisper.cpp. Run 'apk add git cmake make g++' and retry.",
            None,
        )

    tmp_build = Path(tempfile.mkdtemp(prefix="whisper_build_"))
    try:
        if cancel_event is not None and cancel_event.is_set():
            return (False, "Installation cancelled.", None)
        if on_progress:
            on_progress(30, "Cloning whisper.cpp source...")
        src_dir = tmp_build / "whisper.cpp"
        clone_proc = subprocess.run(
            [git_bin, "clone", "--depth", "1", WHISPER_CPP_REPO_URL, str(src_dir)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if clone_proc.returncode != 0:
            return (
                False,
                f"git clone whisper.cpp failed: {(clone_proc.stderr or '').strip()[:200]}",
                None,
            )

        if cancel_event is not None and cancel_event.is_set():
            return (False, "Installation cancelled.", None)

        def _extract_error_tail(stderr_text: str, stdout_text: str = "") -> str:
            combined = (stderr_text or "").strip() or (stdout_text or "").strip()
            if not combined:
                return "no output"
            # Jump straight to the first CMake Error / error: line so deprecation warnings don't hide it
            for marker in ("CMake Error", "Could NOT find", "error:", "fatal error:"):
                pos = combined.find(marker)
                if pos >= 0:
                    return combined[pos : pos + 500].strip()
            return combined[-500:].strip()

        def _configure_and_build(use_vk: bool) -> Tuple[bool, str, Path]:
            bdir = src_dir / ("build_vk" if use_vk else "build_cpu")
            mode_label = "Native SIMD + Vulkan iGPU" if use_vk else "Native CPU SIMD"
            if on_progress:
                on_progress(48, f"Configuring whisper.cpp ({mode_label})...")
            cfg_cmd = [
                cmake_bin,
                "-Wno-dev",
                "-B",
                str(bdir),
                "-S",
                str(src_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_SHARED_LIBS=OFF",
                "-DWHISPER_BUILD_TESTS=OFF",
                "-DWHISPER_BUILD_EXAMPLES=ON",
                "-DWHISPER_BUILD_SERVER=ON",
                "-DGGML_NATIVE=ON",
                f"-DGGML_VULKAN={'ON' if use_vk else 'OFF'}",
            ]
            if use_vk:
                glslc_path = shutil.which("glslc")
                if glslc_path:
                    cfg_cmd.append(f"-DVulkan_GLSLC_EXECUTABLE={glslc_path}")
            cfg_proc = subprocess.run(
                cfg_cmd,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if cfg_proc.returncode != 0:
                return (
                    False,
                    f"CMake configure ({mode_label}) failed: {_extract_error_tail(cfg_proc.stderr, cfg_proc.stdout)}",
                    bdir,
                )
            if cancel_event is not None and cancel_event.is_set():
                return (False, "Installation cancelled.", bdir)

            # Vulkan builds compile hundreds of SPIR-V shaders + large C++ templates;
            # cap parallelism to 2 jobs to avoid RAM exhaustion & thermal throttling on fanless CPUs.
            jobs = str(max(1, min(2 if use_vk else 4, os.cpu_count() or 2)))
            build_timeout_sec = 2400 if use_vk else 1200
            est_label = "~5–15 min on low-power CPUs — compiling Vulkan shaders" if use_vk else "~1–3 min"
            if on_progress:
                on_progress(68, f"Compiling whisper-server & whisper-cli ({mode_label}, {est_label})...")

            cmake_pct_re = re.compile(r"\[\s*(\d{1,3})%\]\s*(.*)")

            def _run_build_cmd(targets: List[str]) -> Tuple[int, str]:
                cmd = [cmake_bin, "--build", str(bdir), "--target", *targets, "-j", jobs]
                tail_lines: List[str] = []
                deadline = time.monotonic() + build_timeout_sec
                last_emit = 0.0
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                try:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if line:
                            tail_lines.append(line)
                            if len(tail_lines) > 40:
                                tail_lines.pop(0)
                        if cancel_event is not None and cancel_event.is_set():
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            return (-1, "Installation cancelled.")
                        if time.monotonic() > deadline:
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            return (-2, f"Build timed out after {build_timeout_sec}s.")
                        if on_progress and line:
                            now = time.monotonic()
                            m = cmake_pct_re.match(line)
                            if m and (now - last_emit >= 1.5 or int(m.group(1)) == 100):
                                sub_pct = max(0, min(100, int(m.group(1))))
                                mapped_pct = 68 + int(sub_pct * 0.28)
                                detail = m.group(2)[:72]
                                on_progress(mapped_pct, f"Compiling ({mode_label}) [{sub_pct}%]: {detail}")
                                last_emit = now
                    rc = proc.wait(timeout=10.0)
                    return (rc, "\n".join(tail_lines))
                except Exception as exc:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    return (-3, str(exc))

            rc_bld, out_bld = _run_build_cmd(["whisper-server", "whisper-cli"])
            if rc_bld != 0:
                if cancel_event is not None and cancel_event.is_set():
                    return (False, "Installation cancelled.", bdir)
                if rc_bld == -2:
                    return (False, f"whisper.cpp build ({mode_label}): {out_bld}", bdir)
                # Retry building just whisper-cli if whisper-server target name differs
                rc_cli, out_cli = _run_build_cmd(["whisper-cli"])
                if rc_cli != 0:
                    return (
                        False,
                        f"whisper.cpp build ({mode_label}) failed: {_extract_error_tail(out_bld, out_cli)}",
                        bdir,
                    )
            return (True, mode_label, bdir)

        built_with_vulkan = False
        if vulkan_ready:
            ok_vk, msg_vk, build_dir = _configure_and_build(use_vk=True)
            if ok_vk:
                built_with_vulkan = True
            else:
                if cancel_event is not None and cancel_event.is_set():
                    return (False, "Installation cancelled.", None)
                logger.warning("Vulkan build failed (%s); falling back to Native CPU SIMD.", msg_vk)
                ok_cpu, msg_cpu, build_dir = _configure_and_build(use_vk=False)
                if not ok_cpu:
                    return (False, msg_cpu, None)
        else:
            ok_cpu, msg_cpu, build_dir = _configure_and_build(use_vk=False)
            if not ok_cpu:
                return (False, msg_cpu, None)

        built_server = next(
            (p for p in (build_dir / "bin" / "whisper-server", build_dir / "whisper-server") if p.is_file()),
            None,
        )
        built_cli = next(
            (p for p in (build_dir / "bin" / "whisper-cli", build_dir / "whisper-cli") if p.is_file()),
            None,
        )
        if built_server is None and built_cli is None:
            return (False, "Build succeeded but neither whisper-server nor whisper-cli was found.", None)

        installed_names: List[str] = []
        primary_dest: Optional[Path] = None
        if built_server is not None:
            shutil.copy2(str(built_server), str(dest_server))
            os.chmod(dest_server, 0o755)
            installed_names.append("whisper-server")
            primary_dest = dest_server
        if built_cli is not None:
            shutil.copy2(str(built_cli), str(dest_cli))
            os.chmod(dest_cli, 0o755)
            installed_names.append("whisper-cli")
            if primary_dest is None:
                primary_dest = dest_cli

        accel_desc = "Native SIMD + Vulkan iGPU" if built_with_vulkan else "Native CPU SIMD"
        summary = f"Installed {' & '.join(installed_names)} ({accel_desc}) to {whisper_bin_dir}."
        if on_progress:
            on_progress(100, summary)
        return (True, summary, primary_dest)
    except Exception as exc:
        return (False, f"whisper.cpp installation error: {exc}", None)
    finally:
        shutil.rmtree(tmp_build, ignore_errors=True)


def install_whisper_all(
    model_name: str = "tiny.en-q5_1",
    storage_dir: Optional[Path] = None,
    custom_binary: str = "",
    on_progress: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    enable_vulkan: Optional[bool] = None,
    force_rebuild: bool = False,
) -> Tuple[bool, str]:
    """Install/verify both the optimized Whisper engine and the selected GGML model."""
    info = detect_whisper_backend(
        model_name=model_name,
        custom_binary=custom_binary,
        storage_dir=storage_dir,
    )
    if (
        not force_rebuild
        and info.get("available")
        and info.get("backend") in ("whisper-server", "faster-whisper", "pywhispercpp")
    ):
        if on_progress:
            on_progress(100, f"Whisper AI already ready: {info.get('detail')}")
        return (True, f"Whisper AI ready: {info.get('detail')}")

    # Step 1: Download the GGML model first (works cross-platform and fast to verify network)
    def _dl_prog(pct: int, text: str) -> None:
        if on_progress:
            on_progress(int(pct * 0.5), text)

    ok_model, msg_model, _model_path = download_whisper_model(
        model_name=model_name,
        storage_dir=storage_dir,
        on_progress=_dl_prog,
        cancel_event=cancel_event,
    )
    if not ok_model:
        return (False, msg_model)

    # Step 2: Ensure optimized whisper-server / whisper-cli is installed (unless Python backend exists)
    info_after_dl = detect_whisper_backend(
        model_name=model_name,
        custom_binary=custom_binary,
        storage_dir=storage_dir,
    )
    if (
        not force_rebuild
        and info_after_dl.get("available")
        and info_after_dl.get("backend") in ("whisper-server", "faster-whisper", "pywhispercpp")
    ):
        if on_progress:
            on_progress(100, f"Whisper AI ready: {info_after_dl.get('detail')}")
        return (True, f"Whisper AI ready: {info_after_dl.get('detail')}")

    def _bin_prog(pct: int, text: str) -> None:
        if on_progress:
            on_progress(50 + int(pct * 0.5), text)

    ok_bin, msg_bin, _bin_path = install_whisper_cli_binary(
        storage_dir=storage_dir,
        custom_binary=custom_binary,
        on_progress=_bin_prog,
        cancel_event=cancel_event,
        enable_vulkan=enable_vulkan,
        force_rebuild=force_rebuild,
    )
    if not ok_bin:
        return (False, f"Model downloaded, but engine setup incomplete: {msg_bin}")

    if on_progress:
        on_progress(100, f"Whisper AI ({model_name}) installed and ready: {msg_bin}")
    return (True, f"Installed Whisper AI ({model_name}) — {msg_bin}")


def format_whisper_doctor_report(
    storage_dir: Optional[Path] = None,
    etc_config_dir: Optional[Path] = None,
    ai_enabled: Optional[bool] = None,
    model_name: Optional[str] = None,
    custom_binary: Optional[str] = None,
    backend_info: Optional[Dict[str, Any]] = None,
    vulkan_info: Optional[Dict[str, Any]] = None,
    binary_flags: Optional[Dict[str, bool]] = None,
) -> Tuple[str, List[str]]:
    """Build a diagnostic report for ``alpine-recorder doctor``.

    Returns ``(level, lines)`` where ``level`` is one of:
    - ``"skip"``: Whisper AI is neither installed nor enabled.
    - ``"ok"``: Whisper AI is installed/ready with optimal settings.
    - ``"warn"``: Whisper AI is installed, with an optimization suggestion.
    - ``"error"``: Whisper AI is enabled in settings but unavailable/broken.
    """
    if ai_enabled is None or model_name is None or custom_binary is None:
        try:
            from app.config_manager import ConfigManager

            cm = ConfigManager(
                storage_dir=str(storage_dir) if storage_dir is not None else "/storage",
                etc_config_dir=str(etc_config_dir) if etc_config_dir is not None else "/etc/alpine-recorder",
            )
            s = cm.settings
            if ai_enabled is None:
                ai_enabled = bool(getattr(s, "prompter_ai_enabled", False))
            if model_name is None:
                model_name = str(getattr(s, "prompter_whisper_model", "tiny.en") or "tiny.en")
            if custom_binary is None:
                custom_binary = str(getattr(s, "prompter_whisper_binary", "") or "")
        except Exception:
            if ai_enabled is None:
                ai_enabled = False
            if model_name is None:
                model_name = "tiny.en"
            if custom_binary is None:
                custom_binary = ""

    info = (
        backend_info
        if backend_info is not None
        else detect_whisper_backend(
            model_name=model_name,
            custom_binary=custom_binary,
            storage_dir=storage_dir,
        )
    )
    vk = vulkan_info if vulkan_info is not None else detect_vulkan_gpu()

    backend = str(info.get("backend") or "none")
    available = bool(info.get("available"))
    installed = backend != "none"

    if not ai_enabled and not installed:
        return (
            "skip",
            [
                "Optional Prompter Whisper AI is not installed or enabled "
                "(run 'alpine-recorder install-whisper' to set up)."
            ],
        )

    lines: List[str] = []
    state_str = "Enabled" if ai_enabled else "Installed (currently disabled in settings)"
    lines.append(f"State:   {state_str} | Model: {model_name}")
    lines.append(f"Backend: {info.get('detail', backend)}")

    if not available:
        level = "error" if ai_enabled else "warn"
        lines.append(
            "Action:  Run 'alpine-recorder install-whisper --model "
            f"{model_name}' to install the missing engine or model."
        )
        return (level, lines)

    level = "ok"
    if backend in ("whisper-server", "whisper-cli"):
        bin_path = str(info.get("binary") or "")
        flags = (
            binary_flags
            if binary_flags is not None
            else (_probe_binary_flags(bin_path) if bin_path else {})
        )
        vk_ready = bool(vk.get("available"))
        vk_linked = bool(flags.get("vulkan_linked"))
        gpu_active = vk_ready and vk_linked
        threads = _compute_whisper_threads(use_gpu=gpu_active)

        opt_features: List[str] = [f"{threads} CPU thread(s)", "nice +10"]
        if flags.get("audio_ctx"):
            opt_features.append(f"-ac {WHISPER_AUDIO_CTX_SHORT}")
        if flags.get("flash_attn"):
            opt_features.append("FlashAttn")

        if gpu_active:
            lines.append(
                f"Accel:   Vulkan iGPU offload ACTIVE ({vk.get('vendor', 'gpu')}) | {', '.join(opt_features)}"
            )
        elif vk.get("has_render_node"):
            if not vk_ready:
                lines.append(
                    f"Accel:   CPU-only ({', '.join(opt_features)}) | {vk.get('detail', 'Vulkan ICD not installed')}"
                )
            else:
                lines.append(
                    f"Accel:   CPU-only ({', '.join(opt_features)}) | Vulkan iGPU present ({vk.get('vendor', 'gpu')}), "
                    "binary not built with Vulkan (run 'alpine-recorder install-whisper --rebuild' to enable)"
                )
        else:
            lines.append(f"Accel:   Native CPU ({', '.join(opt_features)}) | {vk.get('detail', 'no iGPU render node')}")

        if backend == "whisper-cli":
            level = "warn"
            lines.append(
                "Tip:     Using legacy per-chunk whisper-cli; run 'alpine-recorder install-whisper --rebuild' "
                "for persistent whisper-server (eliminates per-chunk model reloads)."
            )
        if "-q" not in model_name.lower() and model_name in ("tiny.en", "base.en", "small.en", "tiny", "base"):
            lines.append(
                f"Tip:     For fanless/low-power CPUs, quantized '{model_name}-q5_1' cuts RAM bandwidth in half."
            )
    else:
        lines.append(f"Accel:   {vk.get('detail', 'Python Whisper backend')}")

    return (level, lines)


def _format_cli_progress_bar(
    pct: int,
    elapsed_sec: float,
    spinner_char: str,
    msg: str,
    term_width: int = 100,
) -> str:
    """Format a single-line terminal status bar with percentage, elapsed time, and spinner."""
    clamped = max(0, min(100, int(pct)))
    bar_width = 24
    filled = int(round((clamped / 100.0) * bar_width))
    bar = ("#" * filled) + ("-" * (bar_width - filled))
    mins, secs = divmod(max(0, int(elapsed_sec)), 60)
    prefix = f"[{bar}] {clamped:3d}% | {mins:02d}:{secs:02d} | {spinner_char} "
    max_msg_len = max(12, int(term_width) - len(prefix) - 1)
    clean_msg = " ".join((msg or "").split())
    if len(clean_msg) > max_msg_len:
        clean_msg = clean_msg[: max_msg_len - 3] + "..."
    return f"{prefix}{clean_msg}"


def run_whisper_installer_cli(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint: python3 -m app.prompter_engine install-whisper|status|doctor."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="alpine-recorder install-whisper",
        description="Install optimized whisper-server/whisper-cli (Native SIMD + optional Vulkan iGPU) and GGML model onto /storage.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="install-whisper",
        choices=["install-whisper", "status", "doctor"],
    )
    parser.add_argument(
        "--model",
        default="tiny.en-q5_1",
        help="Whisper model to download (e.g. tiny.en-q5_1, tiny.en-q8_0, tiny.en, base.en-q5_1, base.en, small.en-q5_1).",
    )
    parser.add_argument(
        "--storage-dir",
        default=os.environ.get("ALPINE_RECORDER_STORAGE", "/storage"),
        help="Persistent storage directory (default: /storage).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding whisper-server & whisper-cli with Native SIMD / Vulkan optimizations.",
    )
    vk_group = parser.add_mutually_exclusive_group()
    vk_group.add_argument(
        "--vulkan",
        dest="enable_vulkan",
        action="store_true",
        default=None,
        help="Enable Vulkan iGPU offload during whisper.cpp build.",
    )
    vk_group.add_argument(
        "--no-vulkan",
        dest="enable_vulkan",
        action="store_false",
        default=None,
        help="Build CPU-only (Native SIMD) without Vulkan iGPU packages.",
    )
    args = parser.parse_args(argv)
    storage_p = Path(args.storage_dir)

    if args.command == "doctor":
        level, lines = format_whisper_doctor_report(storage_dir=storage_p)
        print(f"LEVEL={level}")
        for line in lines:
            print(line)
        return 1 if level == "error" else 0

    if args.command == "status":
        info = detect_whisper_backend(model_name=args.model, storage_dir=storage_p)
        vk = detect_vulkan_gpu()
        print(f"Available: {info.get('available')}")
        print(f"Backend:   {info.get('backend')}")
        print(f"Detail:    {info.get('detail')}")
        print(f"Vulkan:    {vk.get('detail')}")
        return 0 if info.get("available") else 1

    is_tty = bool(hasattr(sys.stdout, "isatty") and sys.stdout.isatty())
    start_mono = time.monotonic()
    state_lock = threading.Lock()
    state: Dict[str, Any] = {"pct": 0, "msg": "Starting Whisper AI setup...", "last_plain": ""}
    stop_spinner = threading.Event()
    spinner_frames = "|/-\\"

    def _render_tty(frame_idx: int) -> None:
        with state_lock:
            pct = int(state["pct"])
            msg = str(state["msg"])
        cols = shutil.get_terminal_size((100, 24)).columns
        line = _format_cli_progress_bar(
            pct=pct,
            elapsed_sec=time.monotonic() - start_mono,
            spinner_char=spinner_frames[frame_idx % len(spinner_frames)],
            msg=msg,
            term_width=cols,
        )
        sys.stdout.write(f"\r\033[K{line}")
        sys.stdout.flush()

    def _spinner_loop() -> None:
        idx = 0
        while not stop_spinner.wait(0.4):
            _render_tty(idx)
            idx += 1

    def _cb(pct: int, msg: str) -> None:
        with state_lock:
            state["pct"] = max(0, min(100, int(pct)))
            state["msg"] = str(msg)
            changed = msg != state["last_plain"]
            if changed:
                state["last_plain"] = msg
        if is_tty:
            _render_tty(0)
        elif changed:
            mins, secs = divmod(int(time.monotonic() - start_mono), 60)
            print(f"[{int(pct):3d}%] ({mins:02d}:{secs:02d}) {msg}", flush=True)

    spinner_thread: Optional[threading.Thread] = None
    if is_tty:
        _render_tty(0)
        spinner_thread = threading.Thread(
            target=_spinner_loop, daemon=True, name="WhisperCliStatusBar"
        )
        spinner_thread.start()

    try:
        ok, detail = install_whisper_all(
            model_name=args.model,
            storage_dir=storage_p,
            on_progress=_cb,
            enable_vulkan=args.enable_vulkan,
            force_rebuild=bool(args.rebuild),
        )
    finally:
        stop_spinner.set()
        if spinner_thread is not None:
            spinner_thread.join(timeout=1.0)
        if is_tty:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()

    mins, secs = divmod(int(time.monotonic() - start_mono), 60)
    if ok:
        print(f"[OK] ({mins:02d}:{secs:02d}) {detail}")
        return 0
    print(f"[FAIL] ({mins:02d}:{secs:02d}) {detail}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(run_whisper_installer_cli())
