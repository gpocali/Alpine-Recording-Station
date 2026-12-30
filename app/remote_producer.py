"""
Remote Producer (Guided VO) HTTPS & Low-Latency WebSocket Server
================================================================
Provides a stripped-down, dark-studio-themed web console for a remote
producer to:
  1. Authenticate against a session-bound credential (via scannable QR code
     link or Session ID + 6-digit Session Passcode).
  2. Listen live with low latency to the talent's microphone performance
     (respecting the talent's Mic Send / Cough privacy control).
  3. Control their own Mic Send (Privacy / Cough switch + momentary Cough
     mute) so the producer's microphone is never unexpectedly hot.
  4. Use the momentary Talkback button (or hold [T] / [Space]) to prompt
     the talent in real time; when the talent is recording in Studio Mode,
     the remote producer's voice is recorded onto the Right (Talkback)
     channel between the configured press/release marker tones.

Served over HTTPS/WSS by default using SslCertificateManager (auto-generated
self-signed X.509 v3 certificate out-of-the-box, easily replaceable via
/storage/ssl or custom certificate paths).
"""

import base64
import hashlib
import hmac
import http.cookies
import ipaddress
import json
import logging
import math
import mimetypes
import os
import re
import secrets
import socket
import ssl
import struct
import threading
import time
import urllib.parse
import zlib
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

import numpy as np

from app.audio_engine import AudioEngine, linear_to_dbfs, resample_mono_signal
from app.config_manager import (
    AUTO_PAUSE_SESSION_TIMEOUT_OPTIONS,
    CLOCK_DATE_FORMAT_OPTIONS,
    CLOCK_TIME_FORMAT_OPTIONS,
    MAX_PROJECT_NAME_LENGTH,
    MUTE_AUTO_PAUSE_TIMEOUT_OPTIONS,
    TALKBACK_TONE_DURATION_OPTIONS,
    TALKBACK_TONE_FREQ_OPTIONS,
    ConfigManager,
    sanitize_project_name,
)
from app.network_info import get_lan_ip_addresses, get_primary_ip_display
from app.prompter_engine import (
    DEFAULT_AUTOSCROLL_SPEED,
    DEFAULT_PROMPTER_FONT_SIZE,
    MAX_AUTOSCROLL_SPEED,
    MAX_PROMPTER_FONT_SIZE,
    MIN_AUTOSCROLL_SPEED,
    MIN_PROMPTER_FONT_SIZE,
    sanitize_script_html,
)
from app.qr_code import encode_qr_matrix, qr_matrix_to_svg
from app.samba_manager import SambaManager
from app.session_cli import SessionControlServer, build_session_urls, resolve_runtime_dir
from app.ssl_manager import CertificateInfo, SslCertificateManager
from app.system_updater import SystemUpdater
from app.web_auth import WebUserAccount, WebUserManager
from app.webhook_manager import (
    VALID_WEBHOOK_EVENTS,
    VALID_WEBHOOK_METHODS,
    WebhookConfig,
    WebhookManager,
)

logger = logging.getLogger("AlpineRecorder.RemoteProducer")

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
STREAM_SAMPLE_RATE = 24000  # 24 kHz low-latency wideband voice stream
MAX_HTTP_CONNECTIONS = 32
MAX_WS_CLIENTS = 10
MAX_HTTP_POST_BYTES = 16384
MAX_SCRIPT_POST_BYTES = 524288
HTTP_SOCKET_TIMEOUT_SEC = 10.0
FILE_STREAM_SOCKET_TIMEOUT_SEC = 60.0
WS_IDLE_TIMEOUT_SEC = 35.0
STREAM_CHUNK_BYTES = 65536

_SAFE_INLINE_AUDIO_MIMES: Dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" role="img" aria-label="Alpine Recording Station">
  <defs>
    <linearGradient id="ars-bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1C232D"/>
      <stop offset="100%" stop-color="#0D1014"/>
    </linearGradient>
    <radialGradient id="ars-rec" cx="40%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#FF7B72"/>
      <stop offset="100%" stop-color="#DA3633"/>
    </radialGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="14" fill="url(#ars-bg)" stroke="#30363D" stroke-width="2"/>
  <polygon points="33,52 44,34 55,52" fill="#1F6FEB"/>
  <polygon points="9,52 27,20 27,52" fill="#58A6FF"/>
  <polygon points="27,20 45,52 27,52" fill="#388BFD"/>
  <polygon points="27,20 20.8,31 24.5,29 27,32 29.5,29 33.2,31" fill="#F0F6FC"/>
  <circle cx="46" cy="18" r="10" fill="#DA3633" fill-opacity="0.28"/>
  <circle cx="46" cy="18" r="8.5" fill="none" stroke="#F85149" stroke-opacity="0.65" stroke-width="1.5"/>
  <circle cx="46" cy="18" r="5.5" fill="url(#ars-rec)"/>
</svg>
"""
FAVICON_SVG_BYTES = FAVICON_SVG.encode("utf-8")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _encode_rgba_png(rgba: np.ndarray) -> bytes:
    height, width, channels = rgba.shape
    if channels != 4 or rgba.dtype != np.uint8:
        raise ValueError("Expected (H, W, 4) uint8 RGBA array")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    filter_col = np.zeros((height, 1), dtype=np.uint8)
    raw_rows = np.concatenate((filter_col, rgba.reshape(height, width * 4)), axis=1).tobytes()
    idat = zlib.compress(raw_rows, level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _polygon_mask(
    xx: np.ndarray, yy: np.ndarray, vertices: List[Tuple[float, float]]
) -> np.ndarray:
    inside = np.zeros(xx.shape, dtype=bool)
    count = len(vertices)
    for i in range(count):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % count]
        cond_y = (y1 > yy) != (y2 > yy)
        if not np.any(cond_y):
            continue
        x_intersect = x1 + (yy[cond_y] - y1) * (x2 - x1) / (y2 - y1)
        inside[cond_y] ^= xx[cond_y] < x_intersect
    return inside


def _composite_premul(
    canvas: np.ndarray,
    mask: np.ndarray,
    rgb: Any,
    alpha: float,
) -> None:
    if not np.any(mask):
        return
    a = float(alpha)
    inv_a = 1.0 - a
    if isinstance(rgb, np.ndarray) and rgb.ndim == 3:
        src_rgb = rgb[mask]
    else:
        src_rgb = np.asarray(rgb, dtype=np.float32)
    dst = canvas[mask]
    dst[:, :3] = src_rgb * a + dst[:, :3] * inv_a
    dst[:, 3] = a + dst[:, 3] * inv_a
    canvas[mask] = dst


@lru_cache(maxsize=4)
def _build_favicon_png(size: int, full_bleed: bool = False) -> bytes:
    """Render the Alpine Recording Station favicon to a supersampled RGBA PNG."""
    ss = 4 if size <= 64 else 2
    n = size * ss
    coords = (np.arange(n, dtype=np.float32) + 0.5) * (64.0 / float(n))
    xx, yy = np.meshgrid(coords, coords)
    canvas = np.zeros((n, n, 4), dtype=np.float32)

    # Vertical studio dark background gradient (#1C232D -> #0D1014)
    t_bg = np.clip((yy - 2.0) / 60.0, 0.0, 1.0)[..., None]
    bg_top = np.array([0x1C, 0x23, 0x2D], dtype=np.float32)
    bg_bot = np.array([0x0D, 0x10, 0x14], dtype=np.float32)
    bg_rgb = bg_top * (1.0 - t_bg) + bg_bot * t_bg

    if full_bleed:
        canvas[:, :, :3] = bg_rgb
        canvas[:, :, 3] = 1.0
    else:
        dx = np.maximum(np.abs(xx - 32.0) - 16.0, 0.0)
        dy = np.maximum(np.abs(yy - 32.0) - 16.0, 0.0)
        dist = np.hypot(dx, dy) - 14.0
        _composite_premul(canvas, dist <= 0.0, bg_rgb, 1.0)
        _composite_premul(canvas, np.abs(dist) <= 1.0, (0x30, 0x36, 0x3D), 1.0)

    # Secondary peak (#1F6FEB)
    _composite_premul(
        canvas,
        _polygon_mask(xx, yy, [(33.0, 52.0), (44.0, 34.0), (55.0, 52.0)]),
        (0x1F, 0x6F, 0xEB),
        1.0,
    )
    # Primary peak lit left face (#58A6FF) and shaded right face (#388BFD)
    _composite_premul(
        canvas,
        _polygon_mask(xx, yy, [(9.0, 52.0), (27.0, 20.0), (27.0, 52.0)]),
        (0x58, 0xA6, 0xFF),
        1.0,
    )
    _composite_premul(
        canvas,
        _polygon_mask(xx, yy, [(27.0, 20.0), (45.0, 52.0), (27.0, 52.0)]),
        (0x38, 0x8B, 0xFD),
        1.0,
    )
    # Snow cap (#F0F6FC)
    _composite_premul(
        canvas,
        _polygon_mask(
            xx,
            yy,
            [
                (27.0, 20.0),
                (20.8, 31.0),
                (24.5, 29.0),
                (27.0, 32.0),
                (29.5, 29.0),
                (33.2, 31.0),
            ],
        ),
        (0xF0, 0xF6, 0xFC),
        1.0,
    )

    # Crimson Studio Record beacon halo, ring, and radial core
    r_rec = np.hypot(xx - 46.0, yy - 18.0)
    _composite_premul(canvas, r_rec <= 10.0, (0xDA, 0x36, 0x33), 0.28)
    _composite_premul(canvas, np.abs(r_rec - 8.5) <= 0.75, (0xF8, 0x51, 0x49), 0.65)
    t_rec = np.clip(np.hypot(xx - 44.9, yy - 16.35) / 7.15, 0.0, 1.0)[..., None]
    rec_hi = np.array([0xFF, 0x7B, 0x72], dtype=np.float32)
    rec_lo = np.array([0xDA, 0x36, 0x33], dtype=np.float32)
    rec_rgb = rec_hi * (1.0 - t_rec) + rec_lo * t_rec
    _composite_premul(canvas, r_rec <= 5.5, rec_rgb, 1.0)

    # Downsample premultiplied canvas and convert to straight RGBA uint8
    down = canvas.reshape(size, ss, size, ss, 4).mean(axis=(1, 3))
    alpha_ch = down[:, :, 3:4]
    rgb_out = np.zeros_like(down[:, :, :3])
    np.divide(down[:, :, :3], alpha_ch, out=rgb_out, where=alpha_ch > 1e-6)
    rgba_f = np.concatenate((rgb_out, alpha_ch * 255.0), axis=2)
    rgba = np.clip(np.rint(rgba_f), 0.0, 255.0).astype(np.uint8)
    return _encode_rgba_png(rgba)


@lru_cache(maxsize=1)
def _build_favicon_ico() -> bytes:
    """Build a multi-resolution ICO embedding 16x16 and 32x32 RGBA PNG icons."""
    sizes = (16, 32)
    pngs = [_build_favicon_png(sz, full_bleed=False) for sz in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = []
    for sz, png_data in zip(sizes, pngs):
        entries.append(struct.pack("<BBBBHHII", sz, sz, 0, 0, 1, 32, len(png_data), offset))
        offset += len(png_data)
    return header + b"".join(entries) + b"".join(pngs)

_ZIP_UINT32_MAX = 0xFFFFFFFF
_ZIP_UINT16_MAX = 0xFFFF


def _dos_datetime(mtime: float) -> Tuple[int, int]:
    """Convert a POSIX timestamp to DOS (time, date) 16-bit integers."""
    try:
        tm = time.localtime(mtime)
        year = tm.tm_year
        if year < 1980:
            return (0, (1 << 5) | 1)
        if year > 2107:
            year = 2107
        dos_time = (tm.tm_hour << 11) | (tm.tm_min << 5) | (tm.tm_sec // 2)
        dos_date = ((year - 1980) << 9) | (tm.tm_mon << 5) | tm.tm_mday
        return (dos_time & 0xFFFF, dos_date & 0xFFFF)
    except Exception:
        return (0, (1 << 5) | 1)


def _iter_streaming_zip_chunks(
    files: List[Tuple[Path, str]], chunk_size: int = STREAM_CHUNK_BYTES
) -> Iterator[bytes]:
    """Yield a valid ZIP_STORED archive in O(1) RAM with zero temp files.

    Supports UTF-8 filenames, data descriptors (bit 3), and ZIP64 extensions
    when individual files, offsets, or entry counts exceed 32-bit limits.
    """
    cd_entries: List[Tuple[bytes, int, int, int, int, int, bool]] = []
    offset = 0

    for file_path, arcname in files:
        try:
            st = file_path.stat()
            if not file_path.is_file() or file_path.is_symlink():
                continue
        except OSError:
            continue

        arc_bytes = arcname.encode("utf-8", errors="replace")
        dos_time, dos_date = _dos_datetime(st.st_mtime)
        use_zip64 = int(st.st_size) >= _ZIP_UINT32_MAX
        ver_needed = 45 if use_zip64 else 20
        flags = 0x0808  # bit 3: data descriptor, bit 11: UTF-8 filename

        local_header_offset = offset
        extra_local = b""
        if use_zip64:
            # ZIP64 extra field with zero placeholder sizes (actual sizes in data descriptor)
            extra_local = struct.pack("<HHQQ", 0x0001, 16, 0, 0)

        lfh = (
            struct.pack(
                "<IHHHHHIIIHH",
                0x04034B50,
                ver_needed,
                flags,
                0,  # method: ZIP_STORED
                dos_time,
                dos_date,
                0,  # crc32 in data descriptor
                0,  # comp_size in data descriptor
                0,  # uncomp_size in data descriptor
                len(arc_bytes),
                len(extra_local),
            )
            + arc_bytes
            + extra_local
        )
        yield lfh
        offset += len(lfh)

        crc = 0
        size = 0
        try:
            with file_path.open("rb") as fh:
                while True:
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        break
                    crc = zlib.crc32(chunk, crc) & 0xFFFFFFFF
                    size += len(chunk)
                    offset += len(chunk)
                    yield chunk
        except OSError:
            # File disappeared mid-stream; finish descriptor with bytes already emitted
            pass

        entry_zip64 = use_zip64 or size >= _ZIP_UINT32_MAX
        if entry_zip64:
            dd = struct.pack("<IIQQ", 0x08074B50, crc, size, size)
        else:
            dd = struct.pack("<IIII", 0x08074B50, crc, size, size)
        yield dd
        offset += len(dd)

        cd_entries.append(
            (arc_bytes, dos_time, dos_date, crc, size, local_header_offset, entry_zip64)
        )

    cd_offset = offset
    cd_size = 0
    for arc_bytes, dos_time, dos_date, crc, size, lfh_offset, entry_zip64 in cd_entries:
        need_size_64 = entry_zip64 or size >= _ZIP_UINT32_MAX
        need_off_64 = lfh_offset >= _ZIP_UINT32_MAX
        ver_needed = 45 if (need_size_64 or need_off_64) else 20

        extra_parts: List[bytes] = []
        if need_size_64:
            extra_parts.append(struct.pack("<QQ", size, size))
        if need_off_64:
            extra_parts.append(struct.pack("<Q", lfh_offset))
        extra_data = b"".join(extra_parts)
        extra_cd = struct.pack("<HH", 0x0001, len(extra_data)) + extra_data if extra_data else b""

        cdh = (
            struct.pack(
                "<IHHHHHHIIIHHHHHII",
                0x02014B50,
                45 if (need_size_64 or need_off_64) else 20,  # version made by
                ver_needed,
                0x0808,
                0,  # method: ZIP_STORED
                dos_time,
                dos_date,
                crc,
                _ZIP_UINT32_MAX if need_size_64 else size,
                _ZIP_UINT32_MAX if need_size_64 else size,
                len(arc_bytes),
                len(extra_cd),
                0,  # file comment length
                0,  # disk number start
                0,  # internal file attrs
                0,  # external file attrs
                _ZIP_UINT32_MAX if need_off_64 else lfh_offset,
            )
            + arc_bytes
            + extra_cd
        )
        yield cdh
        cd_size += len(cdh)

    num_entries = len(cd_entries)
    need_eocd_64 = (
        num_entries >= _ZIP_UINT16_MAX
        or cd_offset >= _ZIP_UINT32_MAX
        or cd_size >= _ZIP_UINT32_MAX
    )
    if need_eocd_64:
        eocd64_offset = cd_offset + cd_size
        eocd64 = struct.pack(
            "<IQHHIIQQQQ",
            0x06064B50,
            44,
            45,
            45,
            0,
            0,
            num_entries,
            num_entries,
            cd_size,
            cd_offset,
        )
        locator64 = struct.pack("<IIQI", 0x07064B50, 0, eocd64_offset, 1)
        yield eocd64
        yield locator64

    eocd = struct.pack(
        "<IHHHHIIH",
        0x06054B50,
        0,
        0,
        min(num_entries, _ZIP_UINT16_MAX),
        min(num_entries, _ZIP_UINT16_MAX),
        min(cd_size, _ZIP_UINT32_MAX),
        min(cd_offset, _ZIP_UINT32_MAX),
        0,
    )
    yield eocd


def _make_content_disposition(disposition: str, filename: str) -> str:
    """Build an RFC 6266 Content-Disposition header safe against header injection."""
    clean = re.sub(r"[\r\n\x00-\x1f]+", "_", str(filename or "download")).strip() or "download"
    ascii_fallback = (
        clean.replace("\\", "_").replace('"', "_")
        .encode("ascii", errors="replace")
        .decode("ascii")
        .replace("?", "_")
    )
    if not ascii_fallback:
        ascii_fallback = "download"
    utf8_quoted = urllib.parse.quote(clean, safe="!#$&+-.^_`|~")
    return f"{disposition}; filename=\"{ascii_fallback}\"; filename*=UTF-8''{utf8_quoted}"


def _parse_single_byte_range(
    range_header: str, file_size: int
) -> Tuple[str, int, int]:
    """Parse an HTTP Range header for a single byte range.

    Returns ``(status, start, end)`` where ``status`` is one of:
    ``"none"``, ``"ok"``, or ``"unsatisfiable"``.
    """
    raw = (range_header or "").strip()
    if not raw:
        return ("none", 0, max(0, file_size - 1))
    if not raw.lower().startswith("bytes="):
        return ("none", 0, max(0, file_size - 1))
    spec = raw[6:].strip()
    if "," in spec:
        spec = spec.split(",", 1)[0].strip()
    m = re.match(r"^(\d*)-(\d*)$", spec)
    if not m:
        return ("unsatisfiable", 0, 0)
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        return ("unsatisfiable", 0, 0)
    if file_size <= 0:
        return ("unsatisfiable", 0, 0)

    if start_s:
        start = int(start_s)
        if start >= file_size:
            return ("unsatisfiable", 0, 0)
        end = int(end_s) if end_s else file_size - 1
        if end < start:
            return ("unsatisfiable", 0, 0)
        end = min(end, file_size - 1)
    else:
        suffix = int(end_s)
        if suffix <= 0:
            return ("unsatisfiable", 0, 0)
        start = max(0, file_size - suffix)
        end = file_size - 1

    return ("ok", start, end)

# Binary WebSocket frame headers
FRAME_TALENT_AUDIO = 0x01     # Server -> Producer: [0x01, flags, sample_rate_div100_le16, int16_pcm...]
FRAME_PRODUCER_AUDIO = 0x02   # Producer -> Server: [0x02, flags, sample_rate_div100_le16, int16_pcm...]


def normalize_ip_str(raw: str) -> str:
    """Normalize an IPv4/IPv6 address string (unwrapping IPv4-mapped IPv6), or return ''."""
    candidate = (raw or "").strip()
    if not candidate:
        return ""
    if candidate.startswith("["):
        end_bracket = candidate.find("]")
        if end_bracket == -1:
            return ""
        candidate = candidate[1:end_bracket]
    if "%" in candidate:
        candidate = candidate.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(candidate)
    except ValueError:
        if candidate.count(":") == 1 and "." in candidate:
            host_part = candidate.split(":", 1)[0]
            try:
                addr = ipaddress.ip_address(host_part)
            except ValueError:
                return ""
        else:
            return ""
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.compressed


def parse_trusted_proxies(spec: str) -> Tuple[ipaddress._BaseNetwork, ...]:
    """Parse a comma/whitespace-separated list of trusted proxy IPs or CIDR subnets."""
    networks: List[ipaddress._BaseNetwork] = []
    for token in re.split(r"[\s,]+", (spec or "").strip()):
        tok = token.strip()
        if not tok:
            continue
        if tok.startswith("[") and tok.endswith("]"):
            tok = tok[1:-1]
        if "%" in tok and "/" not in tok:
            tok = tok.split("%", 1)[0]
        try:
            net = ipaddress.ip_network(tok, strict=False)
            if (
                isinstance(net, ipaddress.IPv6Network)
                and net.prefixlen == 128
                and net.network_address.ipv4_mapped is not None
            ):
                net = ipaddress.ip_network(net.network_address.ipv4_mapped)
            networks.append(net)
        except ValueError:
            logger.warning("Ignoring invalid trusted proxy entry %r", tok)
    return tuple(networks)


def is_ip_trusted(ip_str: str, trusted_networks: Tuple[ipaddress._BaseNetwork, ...]) -> bool:
    """Return True if ``ip_str`` belongs to any network in ``trusted_networks``."""
    if not trusted_networks:
        return False
    norm = normalize_ip_str(ip_str)
    if not norm:
        return False
    try:
        addr = ipaddress.ip_address(norm)
    except ValueError:
        return False
    return any(addr.version == net.version and addr in net for net in trusted_networks)


def resolve_client_ip(
    peer_ip: str,
    x_forwarded_for: str = "",
    x_real_ip: str = "",
    trusted_networks: Tuple[ipaddress._BaseNetwork, ...] = (),
) -> str:
    """Resolve the effective client IP for rate limiting, honoring forwarding headers only from trusted proxies."""
    peer = normalize_ip_str(peer_ip) or (peer_ip or "unknown").strip() or "unknown"
    if not is_ip_trusted(peer, trusted_networks):
        return peer

    if x_forwarded_for:
        chain: List[str] = []
        for part in x_forwarded_for.split(","):
            norm = normalize_ip_str(part)
            if norm:
                chain.append(norm)
        if chain:
            for candidate in reversed(chain):
                if not is_ip_trusted(candidate, trusted_networks):
                    return candidate
            return chain[0]

    if x_real_ip:
        real = normalize_ip_str(x_real_ip)
        if real:
            return real

    return peer


@dataclass
class _IpAttemptRecord:
    failures: Deque[float] = field(default_factory=deque)
    banned_until: float = 0.0
    ban_count: int = 0
    last_seen: float = 0.0


class LoginRateLimiter:
    """Fail2Ban-style thread-safe sliding-window login attempt limiter with escalating IP bans."""

    def __init__(
        self,
        max_attempts: int = 5,
        window_seconds: float = 300.0,
        ban_seconds: float = 900.0,
        max_ban_seconds: Optional[float] = None,
        max_tracked_ips: int = 4096,
        global_max_failures: int = 40,
        global_window_seconds: float = 60.0,
        global_cooldown_seconds: float = 60.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock_fn
        self._records: Dict[str, _IpAttemptRecord] = {}
        self._global_failures: Deque[float] = deque()
        self._global_cooldown_until: float = 0.0

        self.max_attempts = max(1, int(max_attempts))
        self.window_seconds = max(10.0, float(window_seconds))
        self.ban_seconds = max(10.0, float(ban_seconds))
        cap = 7200.0 if max_ban_seconds is None else float(max_ban_seconds)
        self.max_ban_seconds = max(self.ban_seconds, cap)
        self.max_tracked_ips = max(16, int(max_tracked_ips))
        self.global_max_failures = max(5, int(global_max_failures))
        self.global_window_seconds = max(5.0, float(global_window_seconds))
        self.global_cooldown_seconds = max(5.0, float(global_cooldown_seconds))

    def configure(
        self,
        max_attempts: Optional[int] = None,
        window_seconds: Optional[float] = None,
        ban_seconds: Optional[float] = None,
        max_ban_seconds: Optional[float] = None,
    ) -> None:
        """Update rate-limiter thresholds in place while preserving active bans."""
        with self._lock:
            if max_attempts is not None:
                self.max_attempts = max(1, int(max_attempts))
            if window_seconds is not None:
                self.window_seconds = max(10.0, float(window_seconds))
            if ban_seconds is not None:
                self.ban_seconds = max(10.0, float(ban_seconds))
            if max_ban_seconds is not None:
                self.max_ban_seconds = max(self.ban_seconds, float(max_ban_seconds))
            else:
                self.max_ban_seconds = max(self.ban_seconds, self.max_ban_seconds)

    def _prune_stale_locked(self, now: float) -> None:
        g_cutoff = now - self.global_window_seconds
        while self._global_failures and self._global_failures[0] < g_cutoff:
            self._global_failures.popleft()

        w_cutoff = now - self.window_seconds
        escalation_ttl = max(self.ban_seconds * 4.0, 3600.0)
        stale_ips: List[str] = []
        for ip, rec in self._records.items():
            while rec.failures and rec.failures[0] < w_cutoff:
                rec.failures.popleft()
            if rec.banned_until <= now:
                if not rec.failures and (
                    rec.ban_count <= 0 or (now - rec.last_seen) > escalation_ttl
                ):
                    stale_ips.append(ip)
        for ip in stale_ips:
            self._records.pop(ip, None)

    def check_allowed(self, ip: str) -> Tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)`` for ``ip``."""
        ip_key = (ip or "unknown").strip() or "unknown"
        with self._lock:
            now = self._clock()
            rec = self._records.get(ip_key)
            ip_rem = max(0.0, rec.banned_until - now) if rec is not None else 0.0
            global_rem = max(0.0, self._global_cooldown_until - now)
            wait_sec = max(ip_rem, global_rem)
            if wait_sec > 0.0:
                return (False, max(1, int(math.ceil(wait_sec))))
            return (True, 0)

    def record_failure(self, ip: str) -> Tuple[bool, int, int]:
        """Record a failed login attempt for ``ip``.

        Returns ``(is_banned, retry_after_seconds, attempts_remaining)``.
        """
        ip_key = (ip or "unknown").strip() or "unknown"
        with self._lock:
            now = self._clock()
            self._prune_stale_locked(now)

            self._global_failures.append(now)
            if len(self._global_failures) >= self.global_max_failures:
                self._global_cooldown_until = max(
                    self._global_cooldown_until, now + self.global_cooldown_seconds
                )
                self._global_failures.clear()
                logger.warning(
                    "Global login failure threshold reached (%d failures); activating %ds cooldown",
                    self.global_max_failures,
                    int(self.global_cooldown_seconds),
                )

            rec = self._records.get(ip_key)
            if rec is not None and rec.banned_until > now:
                rec.last_seen = now
                rem = max(
                    rec.banned_until - now,
                    max(0.0, self._global_cooldown_until - now),
                )
                return (True, max(1, int(math.ceil(rem))), 0)

            if rec is None:
                if len(self._records) >= self.max_tracked_ips:
                    unbanned = [k for k, v in self._records.items() if v.banned_until <= now]
                    if unbanned:
                        victim = min(unbanned, key=lambda k: self._records[k].last_seen)
                    else:
                        victim = min(self._records.keys(), key=lambda k: self._records[k].banned_until)
                    self._records.pop(victim, None)
                rec = _IpAttemptRecord()
                self._records[ip_key] = rec

            escalation_ttl = max(self.ban_seconds * 4.0, 3600.0)
            if rec.last_seen > 0.0 and (now - rec.last_seen) > escalation_ttl and rec.banned_until <= now:
                rec.ban_count = 0

            rec.failures.append(now)
            rec.last_seen = now

            if len(rec.failures) >= self.max_attempts:
                rec.ban_count += 1
                duration = min(
                    self.max_ban_seconds,
                    self.ban_seconds * (2 ** (rec.ban_count - 1)),
                )
                rec.banned_until = now + duration
                rec.failures.clear()
                logger.warning(
                    "Fail2Ban lockout triggered for IP %s for %ds (repeat ban #%d)",
                    ip_key,
                    int(math.ceil(duration)),
                    rec.ban_count,
                )
                rem = max(duration, max(0.0, self._global_cooldown_until - now))
                return (True, max(1, int(math.ceil(rem))), 0)

            if self._global_cooldown_until > now:
                g_rem = self._global_cooldown_until - now
                return (True, max(1, int(math.ceil(g_rem))), 0)

            remaining = max(0, self.max_attempts - len(rec.failures))
            return (False, 0, remaining)

    def record_success(self, ip: str) -> None:
        """Clear prior failed-attempt history for ``ip`` after successful authentication."""
        ip_key = (ip or "unknown").strip() or "unknown"
        with self._lock:
            now = self._clock()
            rec = self._records.get(ip_key)
            if rec is not None and rec.banned_until <= now:
                self._records.pop(ip_key, None)

    def clear_all(self) -> int:
        """Clear all tracked failures, active IP bans, and global cooldown. Return active bans cleared."""
        with self._lock:
            now = self._clock()
            active = sum(1 for rec in self._records.values() if rec.banned_until > now)
            if self._global_cooldown_until > now and active == 0:
                active = 1
            self._records.clear()
            self._global_failures.clear()
            self._global_cooldown_until = 0.0
            return active

    def unban_ip(self, ip: str) -> bool:
        """Remove a specific IP from the lockout/tracking table. Return True if it was actively banned."""
        ip_key = normalize_ip_str(ip) or (ip or "").strip()
        if not ip_key:
            return False
        with self._lock:
            now = self._clock()
            rec = self._records.pop(ip_key, None)
            return bool(rec is not None and rec.banned_until > now)

    def get_banned_summary(self) -> List[Dict[str, Any]]:
        """Return active IP bans sorted by longest remaining lockout."""
        with self._lock:
            now = self._clock()
            self._prune_stale_locked(now)
            out: List[Dict[str, Any]] = []
            for ip, rec in self._records.items():
                if rec.banned_until > now:
                    out.append({
                        "ip": ip,
                        "remaining_seconds": max(1, int(math.ceil(rec.banned_until - now))),
                        "ban_count": int(rec.ban_count),
                    })
            out.sort(key=lambda item: (-int(item["remaining_seconds"]), str(item["ip"])))
            return out


@dataclass
class ProducerSession:
    """
    Session-tied authentication state. Rotating the session generates a new
    session_id, passcode, invite_token, and HMAC secret, immediately
    invalidating any previous cookies, QR codes, or active WebSocket streams.
    """
    session_id: str = field(default_factory=lambda: f"ARS-{secrets.token_hex(2).upper()}")
    session_passcode: str = field(default_factory=lambda: f"{secrets.randbelow(900000) + 100000:06d}")
    invite_token: str = field(default_factory=lambda: secrets.token_urlsafe(18))
    hmac_secret: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    created_at: float = field(default_factory=time.time)

    def rotate(self) -> None:
        self.session_id = f"ARS-{secrets.token_hex(2).upper()}"
        self.session_passcode = f"{secrets.randbelow(900000) + 100000:06d}"
        self.invite_token = secrets.token_urlsafe(18)
        self.hmac_secret = secrets.token_bytes(32)
        self.created_at = time.time()

    def create_auth_token(self, ttl_seconds: int = 43200) -> str:
        exp = int(time.time()) + ttl_seconds
        nonce = secrets.token_hex(8)
        payload = f"{self.session_id}:{exp}:{nonce}"
        sig = hmac.new(self.hmac_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}:{sig}"

    def verify_auth_token(self, token: str) -> bool:
        if not token or ":" not in token:
            return False
        parts = token.split(":")
        if len(parts) != 4:
            return False
        sid, exp_str, nonce, provided_sig = parts
        if not hmac.compare_digest(sid, self.session_id):
            return False
        try:
            exp = int(exp_str)
        except ValueError:
            return False
        if time.time() > exp:
            return False
        payload = f"{sid}:{exp_str}:{nonce}"
        expected_sig = hmac.new(self.hmac_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(provided_sig, expected_sig)

    def verify_credentials(self, passcode: str = "", invite_token: str = "") -> bool:
        clean_passcode = (passcode or "").strip().replace(" ", "").replace("-", "")
        clean_invite = (invite_token or "").strip()
        if clean_invite and hmac.compare_digest(clean_invite, self.invite_token):
            return True
        if clean_passcode and hmac.compare_digest(clean_passcode, self.session_passcode):
            return True
        return False


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated Web UI caller identity (temporary session guest or standing local login)."""

    kind: str  # "session" or "local"
    username: str
    role: str  # "guest" or "admin"/"producer"
    session_id: str
    can_download_files: bool = False

    @property
    def is_local(self) -> bool:
        return self.kind == "local"

    @property
    def is_admin(self) -> bool:
        return self.kind == "local" and self.role == "admin"


class WebSocketConnection:
    """Minimal, thread-safe RFC 6455 WebSocket connection wrapper."""

    def __init__(
        self,
        sock: socket.socket,
        client_address: Tuple[str, int],
        session_id: str,
        auth_kind: str = "session",
        username: str = "",
    ):
        self.sock = sock
        self.client_address = client_address
        self.session_id = session_id
        self.auth_kind = auth_kind
        self.username = username
        self.client_id = secrets.token_hex(4)
        self.connected_at = time.time()
        self.send_lock = threading.Lock()
        self.closed = False
        # Producer client talkback & monitor state (latched when idle, push-to-talk when recording)
        self.mic_send_enabled = True
        self.cough_muted = False
        self.talkback_active = False
        self.talkback_latched = False
        self.listen_enabled = True

    def send_text(self, text: str) -> bool:
        data = text.encode("utf-8")
        return self._send_frame(0x1, data)

    def send_binary(self, payload: bytes) -> bool:
        return self._send_frame(0x2, payload)

    def send_pong(self, payload: bytes = b"") -> bool:
        return self._send_frame(0xA, payload[:125])

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass

    def _send_frame(self, opcode: int, payload: bytes) -> bool:
        if self.closed:
            return False
        length = len(payload)
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", length))

        with self.send_lock:
            try:
                self.sock.sendall(bytes(header) + payload)
                return True
            except Exception:
                self.closed = True
                return False


def _read_exact(
    sock: socket.socket, n: int, max_idle_seconds: Optional[float] = None
) -> Optional[bytes]:
    buf = bytearray()
    deadline = (
        (time.monotonic() + float(max_idle_seconds))
        if max_idle_seconds is not None and max_idle_seconds > 0
        else None
    )
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except (socket.timeout, TimeoutError):
            if deadline is not None and time.monotonic() >= deadline:
                return None
            continue
        except ssl.SSLError as exc:
            if "timed out" in str(exc).lower():
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                continue
            return None
        except Exception:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
        if deadline is not None:
            deadline = time.monotonic() + float(max_idle_seconds)  # type: ignore[arg-type]
    return bytes(buf)


def read_ws_frame(
    sock: socket.socket,
    max_payload: int = 262144,
    *,
    require_mask: bool = False,
    max_idle_seconds: Optional[float] = None,
) -> Optional[Tuple[int, bytes]]:
    """Read a single RFC 6455 WebSocket frame."""
    hdr = _read_exact(sock, 2, max_idle_seconds=max_idle_seconds)
    if not hdr:
        return None
    b1, b2 = hdr[0], hdr[1]
    if (b1 & 0x70) != 0:
        # No RSV extensions are negotiated
        return None
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F

    if require_mask and not masked:
        return None

    if length == 126:
        ext = _read_exact(sock, 2, max_idle_seconds=max_idle_seconds)
        if not ext:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = _read_exact(sock, 8, max_idle_seconds=max_idle_seconds)
        if not ext:
            return None
        length = struct.unpack("!Q", ext)[0]

    if opcode >= 0x8 and (length > 125 or not fin):
        return None

    if length > max_payload:
        return None

    mask_key = b""
    if masked:
        mask_key = _read_exact(sock, 4, max_idle_seconds=max_idle_seconds)
        if not mask_key:
            return None

    payload = (
        _read_exact(sock, length, max_idle_seconds=max_idle_seconds)
        if length > 0
        else b""
    )
    if payload is None:
        return None

    if masked and payload:
        unmasked = bytearray(length)
        for i in range(length):
            unmasked[i] = payload[i] ^ mask_key[i & 3]
        payload = bytes(unmasked)

    return opcode, payload


class _SecureProducerHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, *args: Any, max_connections: int = MAX_HTTP_CONNECTIONS, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conn_sem = threading.BoundedSemaphore(max(4, int(max_connections)))

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()

    def finish_request(self, request: Any, client_address: Any) -> None:
        try:
            request.settimeout(HTTP_SOCKET_TIMEOUT_SEC)
        except OSError:
            pass
        if hasattr(request, "do_handshake"):
            try:
                request.do_handshake()
            except (OSError, ValueError):
                return
        super().finish_request(request, client_address)

    def handle_error(self, request: Any, client_address: Any) -> None:
        logger.debug("RemoteProducerHTTPS request error from %s", client_address, exc_info=True)


class RemoteProducerServer:
    """
    HTTPS + WebSocket Server for Guided VO Remote Producer sessions.
    """

    def __init__(
        self,
        audio_engine: AudioEngine,
        config_manager: ConfigManager,
        ssl_manager: Optional[SslCertificateManager] = None,
        status_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        on_project_name_changed: Optional[Callable[[str], None]] = None,
        on_script_updated: Optional[Callable[[str, str], None]] = None,
        on_settings_changed: Optional[Callable[[], None]] = None,
        samba_manager: Optional[SambaManager] = None,
        web_user_manager: Optional[WebUserManager] = None,
        system_updater: Optional[SystemUpdater] = None,
        webhook_manager: Optional[WebhookManager] = None,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        runtime_dir: Optional[Path | str] = None,
    ):
        self.audio_engine = audio_engine
        self.config_manager = config_manager
        self.ssl_manager = ssl_manager or SslCertificateManager(
            config_manager=config_manager,
            cert_dir=Path(config_manager.etc_config_dir) / "ssl",
            drop_dir=Path(config_manager.storage_dir) / "ssl",
        )
        self.status_provider = status_provider
        self.on_project_name_changed = on_project_name_changed
        self.on_script_updated = on_script_updated
        self.on_settings_changed = on_settings_changed
        self.samba_manager = samba_manager or SambaManager(config_manager=config_manager)
        self.web_user_manager = web_user_manager or WebUserManager(
            etc_config_dir=config_manager.etc_config_dir,
            storage_dir=config_manager.storage_dir,
            on_persist_lbu=config_manager.trigger_lbu_commit_async,
        )
        self.system_updater = system_updater or SystemUpdater(
            config_manager=config_manager,
        )
        self.webhook_manager = webhook_manager or WebhookManager(
            config_manager=config_manager,
        )
        self.host = host
        self._configured_port = (
            port if port is not None else int(getattr(config_manager.settings, "remote_producer_port", 8443))
        )

        self._session_lock = threading.RLock()
        self.session = ProducerSession()
        self._httpd: Optional[_SecureProducerHTTPServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._broadcast_thread: Optional[threading.Thread] = None
        self._running = threading.Event()

        s = self.config_manager.settings
        self.rate_limiter = LoginRateLimiter(
            max_attempts=int(getattr(s, "remote_producer_max_login_attempts", 5) or 5),
            window_seconds=float(getattr(s, "remote_producer_lockout_window_sec", 300) or 300),
            ban_seconds=float(getattr(s, "remote_producer_ban_duration_sec", 900) or 900),
        )
        self._trusted_networks: Tuple[ipaddress._BaseNetwork, ...] = parse_trusted_proxies(
            str(getattr(s, "remote_producer_trusted_proxies", "127.0.0.1,::1") or "127.0.0.1,::1")
        )

        self._clients_lock = threading.Lock()
        self._clients: Dict[str, WebSocketConnection] = {}
        self._cert_info: Optional[CertificateInfo] = None
        self._tb_peak_hold_db: float = -60.0
        resolved_rt_dir = resolve_runtime_dir(
            etc_config_dir=self.config_manager.etc_config_dir,
            runtime_dir=runtime_dir,
        )
        self._control_server = SessionControlServer(
            runtime_dir=resolved_rt_dir,
            state_provider=self.get_session_info,
            action_handler=self._handle_control_action,
        )
        self.audio_engine.register_talkback_unlatch_listener(self._on_engine_talkback_unlatched)
        self.audio_engine.register_talkback_state_listener(self._on_engine_talkback_state_changed)

    @property
    def is_running(self) -> bool:
        return self._running.is_set() and self._httpd is not None

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_port)
        return int(self._configured_port)

    @property
    def connected_client_count(self) -> int:
        with self._clients_lock:
            return sum(1 for c in self._clients.values() if not c.closed)

    @property
    def certificate_info(self) -> CertificateInfo:
        if self._cert_info is None:
            custom_cert = getattr(self.config_manager.settings, "ssl_cert_path", "") or None
            custom_key = getattr(self.config_manager.settings, "ssl_key_path", "") or None
            self._cert_info = self.ssl_manager.get_certificate_info(custom_cert, custom_key)
        return self._cert_info

    def get_primary_host(self) -> str:
        ips = get_lan_ip_addresses()
        return ips[0] if ips else "127.0.0.1"

    def get_session_url(self, include_invite_token: bool = True, host_override: Optional[str] = None) -> str:
        host = host_override or self.get_primary_host()
        base = f"https://{host}:{self.port}/"
        if include_invite_token:
            query = urllib.parse.urlencode({
                "session": self.session.session_id,
                "token": self.session.invite_token,
            })
            return f"{base}?{query}"
        return base

    def get_qr_svg(self, include_invite_token: bool = True, host_override: Optional[str] = None) -> str:
        url = self.get_session_url(include_invite_token=include_invite_token, host_override=host_override)
        matrix = encode_qr_matrix(url)
        return qr_matrix_to_svg(matrix, border=4, dark_color="#000000")

    def get_qr_matrix(self, include_invite_token: bool = True, host_override: Optional[str] = None) -> List[List[bool]]:
        url = self.get_session_url(include_invite_token=include_invite_token, host_override=host_override)
        return encode_qr_matrix(url)

    def get_session_info(self, host_override: Optional[str] = None) -> Dict[str, Any]:
        """Build a live metadata & credential snapshot for the CLI control plane."""
        with self._session_lock:
            lan_ips = get_lan_ip_addresses()
            hosts = list(lan_ips) if lan_ips else ["127.0.0.1"]
            primary = str(host_override).strip() if host_override else (lan_ips[0] if lan_ips else "127.0.0.1")
            active_port = int(self.port)
            sid = self.session.session_id
            pin = self.session.session_passcode
            token = self.session.invite_token
            created_at = float(self.session.created_at)
            session_url, login_url = build_session_urls(primary, active_port, sid, token)
            cert_info = self._cert_info
            banned_summary = self.rate_limiter.get_banned_summary()
            return {
                "pid": os.getpid(),
                "updated_at": time.time(),
                "session_created_at": created_at,
                "server_running": bool(self.is_running),
                "remote_producer_enabled": bool(
                    getattr(self.config_manager.settings, "remote_producer_enabled", False)
                ),
                "port": active_port,
                "hosts": hosts,
                "primary_host": primary,
                "session_id": sid,
                "session_passcode": pin,
                "invite_token": token,
                "session_url": session_url,
                "login_url": login_url,
                "project_name": str(self.config_manager.settings.project_name or "Session"),
                "connected_clients": int(self.connected_client_count),
                "talent_mic_live": bool(self.audio_engine.is_talent_mic_live_to_producer),
                "ssl_mode": cert_info.mode if cert_info is not None else "",
                "ssl_fingerprint_sha256": cert_info.fingerprint_sha256 if cert_info is not None else "",
                "banned_ip_count": len(banned_summary),
                "banned_ips": banned_summary,
                "max_login_attempts": int(self.rate_limiter.max_attempts),
                "ban_duration_sec": int(self.rate_limiter.ban_seconds),
                "trusted_proxies": str(
                    getattr(self.config_manager.settings, "remote_producer_trusted_proxies", "127.0.0.1,::1")
                ),
            }

    def reload_security_settings(self) -> None:
        """Reload Fail2Ban rate-limiter thresholds and trusted proxy CIDR networks from ConfigManager."""
        s = self.config_manager.settings
        self.rate_limiter.configure(
            max_attempts=int(getattr(s, "remote_producer_max_login_attempts", 5) or 5),
            window_seconds=float(getattr(s, "remote_producer_lockout_window_sec", 300) or 300),
            ban_seconds=float(getattr(s, "remote_producer_ban_duration_sec", 900) or 900),
        )
        self._trusted_networks = parse_trusted_proxies(
            str(getattr(s, "remote_producer_trusted_proxies", "127.0.0.1,::1") or "127.0.0.1,::1")
        )
        self._control_server.sync_state()

    def clear_login_bans(self, ip: Optional[str] = None) -> int:
        """Clear all active login bans (or a single IP if provided)."""
        if ip and str(ip).strip():
            cleared = 1 if self.rate_limiter.unban_ip(str(ip)) else 0
        else:
            cleared = self.rate_limiter.clear_all()
        self._control_server.sync_state()
        return cleared

    def _resolve_client_ip(self, handler: BaseHTTPRequestHandler) -> str:
        peer = str(handler.client_address[0]) if handler.client_address else ""
        xff = handler.headers.get("X-Forwarded-For", "")
        xri = handler.headers.get("X-Real-IP", "")
        return resolve_client_ip(peer, xff, xri, self._trusted_networks)

    @staticmethod
    def _normalize_host_port(netloc: str, default_scheme: str = "https") -> Tuple[str, Optional[int]]:
        clean = (netloc or "").strip()
        if not clean:
            return ("", None)
        try:
            parsed = urllib.parse.urlsplit(f"{default_scheme}://{clean}")
            host = (parsed.hostname or "").strip().lower()
            port = parsed.port
            if port is None:
                port = 443 if default_scheme.lower() == "https" else 80
            return (host, port)
        except Exception:
            return (clean.lower(), None)

    def _is_same_origin_request(
        self, handler: BaseHTTPRequestHandler, *, is_navigation: bool = False
    ) -> bool:
        """Validate Origin and Fetch Metadata headers to block CSWSH and cross-site CSRF."""
        if not is_navigation:
            sec_site = (handler.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site and sec_site not in ("same-origin", "none"):
                return False

        origin = (handler.headers.get("Origin") or "").strip()
        if not origin:
            return True
        if origin.lower() == "null":
            return False

        try:
            parsed_origin = urllib.parse.urlsplit(origin)
        except Exception:
            return False

        orig_scheme = (parsed_origin.scheme or "").lower()
        if orig_scheme not in ("https", "http") or not parsed_origin.netloc:
            return False

        peer_ip = str(handler.client_address[0]) if handler.client_address else ""
        peer_trusted = is_ip_trusted(peer_ip, self._trusted_networks)

        expected_scheme = "https"
        if peer_trusted:
            xf_proto = (handler.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
            if xf_proto in ("http", "https"):
                expected_scheme = xf_proto
        if orig_scheme != expected_scheme:
            return False

        orig_hp = self._normalize_host_port(parsed_origin.netloc, default_scheme=orig_scheme)
        if not orig_hp[0]:
            return False

        candidate_hosts: List[str] = []
        host_hdr = (handler.headers.get("Host") or "").strip()
        if host_hdr:
            candidate_hosts.append(host_hdr)
        if peer_trusted:
            xf_host = (handler.headers.get("X-Forwarded-Host") or "").strip()
            for item in xf_host.split(","):
                item_clean = item.strip()
                if item_clean:
                    candidate_hosts.append(item_clean)

        if not candidate_hosts:
            return False

        for cand in candidate_hosts:
            cand_hp = self._normalize_host_port(cand, default_scheme=expected_scheme)
            if not cand_hp[0]:
                continue
            if orig_hp == cand_hp:
                return True
            if peer_trusted and orig_hp[0] == cand_hp[0]:
                return True

        return False

    def start_control_server(self, persistent: bool = True) -> bool:
        """Start the local loopback control server and sync ``web_session.json``."""
        return self._control_server.start(persistent=persistent)

    def stop_control_server(self) -> None:
        """Stop the local loopback control server and clean up ``web_session.json``."""
        self._control_server.persistent = False
        self._control_server.stop()

    def shutdown(self) -> None:
        """Fully shut down both the HTTPS server and the CLI control server."""
        self._control_server.persistent = False
        self.stop()
        self._control_server.stop()

    def _handle_control_action(
        self, action: str, req: Dict[str, Any]
    ) -> Tuple[bool, str, Dict[str, Any]]:
        if action == "status":
            return (True, "Active studio session retrieved.", self.get_session_info())

        if action == "rotate":
            self.rotate_session()
            return (True, f"Session rotated to {self.session.session_id}.", self.get_session_info())

        if action == "enable":
            req_port = req.get("port")
            if req_port is not None:
                try:
                    target_port = int(req_port)
                except (TypeError, ValueError):
                    return (False, "Invalid port number.", self.get_session_info())
                if not (1024 <= target_port <= 65535):
                    return (False, "Port must be between 1024 and 65535.", self.get_session_info())
            else:
                if self._configured_port == 0:
                    target_port = 0
                else:
                    target_port = int(
                        getattr(self.config_manager.settings, "remote_producer_port", self._configured_port)
                        or 8443
                    )

            if bool(req.get("rotate", False)):
                self.rotate_session()

            if self.is_running and self.port != target_port:
                self.stop()

            ok = self.start(port=target_port)
            if ok:
                self.config_manager.settings.remote_producer_enabled = True
                self.config_manager.settings.remote_producer_port = int(self.port)
                self.config_manager.save(commit_lbu=True)
                return (
                    True,
                    f"Remote Producer HTTPS server active on port {self.port}.",
                    self.get_session_info(),
                )
            return (
                False,
                f"Could not start Remote Producer HTTPS server on port {target_port}.",
                self.get_session_info(),
            )

        if action == "disable":
            self.config_manager.settings.remote_producer_enabled = False
            self.config_manager.save(commit_lbu=True)
            self.stop()
            return (True, "Remote Producer HTTPS server stopped.", self.get_session_info())

        if action == "unban":
            cleared = self.clear_login_bans(req.get("ip"))
            return (
                True,
                f"Cleared {cleared} active login lockout(s).",
                self.get_session_info(),
            )

        if action == "reload_users":
            self.web_user_manager.load()
            # Disconnect any local WebSocket clients whose user was removed
            with self._clients_lock:
                to_drop = [
                    c
                    for c in self._clients.values()
                    if c.auth_kind == "local"
                    and self.web_user_manager.get_user(c.username) is None
                ]
                for c in to_drop:
                    self._clients.pop(c.client_id, None)
            for client in to_drop:
                client.close()
            if to_drop:
                self._recompute_remote_talkback_state()
            return (True, "Reloaded local Web UI accounts.", self.get_session_info())

        return (False, f"Unsupported action: {action}", self.get_session_info())

    def rotate_session(self) -> ProducerSession:
        """
        Rotate session ID, passcode, and invite token, disconnecting any
        temporary session-based clients while keeping standing local logins active.
        """
        with self._session_lock:
            self.session.rotate()
            sid = self.session.session_id
        self._disconnect_session_clients()
        self._recompute_remote_talkback_state()
        self.broadcast_state_snapshot()
        self._control_server.sync_state()
        logger.info("Rotated remote producer session -> %s", sid)
        return self.session

    def _disconnect_session_clients(self) -> None:
        with self._clients_lock:
            to_close = [c for c in self._clients.values() if c.auth_kind != "local"]
            for c in to_close:
                self._clients.pop(c.client_id, None)
        for client in to_close:
            client.close()

    def reload_ssl_certificates(self) -> CertificateInfo:
        """Reload SSL certificates (and restart listener if running)."""
        custom_cert = getattr(self.config_manager.settings, "ssl_cert_path", "") or None
        custom_key = getattr(self.config_manager.settings, "ssl_key_path", "") or None
        self._cert_info = self.ssl_manager.get_certificate_info(custom_cert, custom_key)
        if self.is_running:
            port = self._configured_port
            self.stop()
            self.start(port=port)
        else:
            self._control_server.sync_state()
        return self._cert_info

    def start(self, port: Optional[int] = None) -> bool:
        if port is not None:
            self._configured_port = int(port)
        if self.is_running:
            self._control_server.start(persistent=self._control_server.persistent)
            self._control_server.sync_state()
            return True

        try:
            custom_cert = getattr(self.config_manager.settings, "ssl_cert_path", "") or None
            custom_key = getattr(self.config_manager.settings, "ssl_key_path", "") or None
            ssl_ctx = self.ssl_manager.create_ssl_context(custom_cert, custom_key)
            self._cert_info = self.ssl_manager.get_certificate_info(custom_cert, custom_key)

            server_ref = self

            class Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"
                timeout = HTTP_SOCKET_TIMEOUT_SEC

                def log_message(self, fmt: str, *args: Any) -> None:
                    logger.debug("RemoteProducerHTTP: " + fmt, *args)

                def do_GET(self) -> None:
                    server_ref._handle_http_get(self)

                def do_HEAD(self) -> None:
                    server_ref._handle_http_head(self)

                def do_POST(self) -> None:
                    server_ref._handle_http_post(self)

            httpd = _SecureProducerHTTPServer((self.host, self._configured_port), Handler)
            httpd.socket = ssl_ctx.wrap_socket(
                httpd.socket,
                server_side=True,
                do_handshake_on_connect=False,
            )
            self._httpd = httpd
            self._running.set()

            self.audio_engine.register_live_audio_listener(self._on_live_talent_audio)
            self.audio_engine.register_talkback_unlatch_listener(self._on_engine_talkback_unlatched)
            self.audio_engine.register_talkback_state_listener(self._on_engine_talkback_state_changed)

            self._server_thread = threading.Thread(
                target=self._serve_forever, daemon=True, name="RemoteProducerHTTPS"
            )
            self._server_thread.start()

            self._broadcast_thread = threading.Thread(
                target=self._state_broadcast_loop, daemon=True, name="RemoteProducerStateBroadcast"
            )
            self._broadcast_thread.start()

            self._control_server.start(persistent=self._control_server.persistent)
            self._control_server.sync_state()

            logger.info(
                "Remote Producer HTTPS server started on https://%s:%d (session %s)",
                self.get_primary_host(),
                self.port,
                self.session.session_id,
            )
            return True
        except Exception as exc:
            logger.error("Failed to start Remote Producer HTTPS server: %s", exc)
            self._running.clear()
            self._httpd = None
            return False

    def stop(self) -> None:
        self._running.clear()
        self.audio_engine.unregister_live_audio_listener(self._on_live_talent_audio)
        self.audio_engine.set_remote_talkback(False, latched=False)
        self._disconnect_all_clients()

        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass

        if self._server_thread and self._server_thread.is_alive():
            self._server_thread.join(timeout=1.5)
        self._server_thread = None

        if self._broadcast_thread and self._broadcast_thread.is_alive():
            self._broadcast_thread.join(timeout=0.5)
        self._broadcast_thread = None

        if self._control_server.persistent:
            self._control_server.sync_state()
        else:
            self._control_server.stop()

    def _serve_forever(self) -> None:
        httpd = self._httpd
        if httpd is None:
            return
        try:
            httpd.serve_forever(poll_interval=0.2)
        except Exception as exc:
            if self._running.is_set():
                logger.debug("HTTPS server loop exited: %s", exc)

    def _disconnect_all_clients(self) -> None:
        with self._clients_lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.close()

    # ------------------------------------------------------------------
    # Audio & State Streaming
    # ------------------------------------------------------------------
    def _on_live_talent_audio(self, mono_samples: np.ndarray, sample_rate: int, is_muted: bool) -> None:
        """
        Receive live talent input block from AudioEngine, downsample to
        24 kHz Int16LE, and broadcast to listening remote producer clients.
        """
        if not self._running.is_set():
            return
        with self._clients_lock:
            listeners = [
                c for c in self._clients.values()
                if not c.closed and c.listen_enabled
            ]
        if not listeners:
            return

        if is_muted or mono_samples.size == 0:
            n_target = max(1, int(round(len(mono_samples) * STREAM_SAMPLE_RATE / max(1, sample_rate))))
            pcm_int16 = np.zeros(n_target, dtype="<i2")
        else:
            resampled = resample_mono_signal(mono_samples, sample_rate, STREAM_SAMPLE_RATE)
            clipped = np.clip(resampled, -1.0, 1.0)
            pcm_int16 = (clipped * 32767.0).astype("<i2")

        flags = 0x01 if is_muted else 0x00
        if self.audio_engine.talkback_active:
            flags |= 0x02
        if self.audio_engine.is_playing:
            flags |= 0x04
        header = struct.pack("<BBH", FRAME_TALENT_AUDIO, flags, STREAM_SAMPLE_RATE // 100)
        packet = header + pcm_int16.tobytes()

        for client in listeners:
            client.send_binary(packet)

    def build_status_snapshot(self) -> Dict[str, Any]:
        """Build the stripped-down status snapshot sent to the remote producer UI."""
        vu = self.audio_engine.get_vu_readings()
        settings = self.config_manager.settings

        extra: Dict[str, Any] = {}
        if self.status_provider is not None:
            try:
                extra = self.status_provider() or {}
            except Exception:
                extra = {}

        if self.audio_engine.is_recording:
            if self.audio_engine.is_record_paused:
                state_code = "PAUSED"
            else:
                state_code = "RECORDING"
        elif self.audio_engine.is_playing:
            state_code = "PLAYBACK_PAUSED" if self.audio_engine.is_paused else "PLAYING"
        elif self.audio_engine.is_monitoring:
            state_code = "MONITORING"
        else:
            state_code = "STOPPED"

        rec_path = self.audio_engine.current_recording_path
        active_take = extra.get("active_take_name", rec_path.name if rec_path else "")

        play_path = self.audio_engine.playing_filepath
        playing_take_name = str(extra.get("playing_take_name", play_path.name if play_path else ""))
        is_playing = bool(self.audio_engine.is_playing)
        is_play_paused = bool(self.audio_engine.is_paused)
        play_position_sec = round(float(self.audio_engine.play_position_sec), 2)
        play_duration_sec = round(float(self.audio_engine.play_duration_sec), 2)

        if "storage_remaining" not in extra:
            try:
                st = self.config_manager.get_storage_status()
                storage_rem = st.formatted_remaining
                storage_lvl = st.level
            except Exception:
                storage_rem = "--"
                storage_lvl = "ok"
        else:
            storage_rem = str(extra.get("storage_remaining", "--"))
            storage_lvl = str(extra.get("storage_level", "ok"))

        talent_live = bool(self.audio_engine.is_talent_mic_live_to_producer)
        tb_active = bool(self.audio_engine.talkback_active)
        local_tb = bool(self.audio_engine.local_talkback_active)

        if not vu.active or vu.peak_hold_level <= 1e-5:
            self._tb_peak_hold_db = -60.0

        if is_playing:
            eff_ch = 2 if settings.studio_mode else max(1, min(2, int(settings.effective_channels)))
            raw_peaks = list(vu.channel_peaks[:eff_ch]) if vu.channel_peaks else [vu.peak_level]
            raw_rms = list(vu.channel_rms[:eff_ch]) if vu.channel_rms else [vu.rms_level]
            raw_holds = list(vu.channel_peak_holds[:eff_ch]) if vu.channel_peak_holds else [vu.peak_hold_level]
            while len(raw_peaks) < eff_ch:
                raw_peaks.append(raw_peaks[0] if raw_peaks else 0.0)
            while len(raw_rms) < eff_ch:
                raw_rms.append(raw_rms[0] if raw_rms else 0.0)
            while len(raw_holds) < eff_ch:
                raw_holds.append(raw_holds[0] if raw_holds else 0.0)
            ch_peaks_db = [round(float(linear_to_dbfs(x)), 1) for x in raw_peaks]
            ch_rms_db = [round(float(linear_to_dbfs(x)), 1) for x in raw_rms]
            ch_holds_db = [round(float(linear_to_dbfs(x)), 1) for x in raw_holds]
            overall_peak_db = round(float(vu.peak_db), 1)
            overall_rms_db = round(float(vu.rms_db), 1)
            overall_hold_db = round(float(vu.peak_hold_db), 1)
        elif settings.studio_mode:
            # Channel 0: VO (L) — Talent VO Track (muted during Talkback or when Talent Mic is muted/cough-muted)
            if not tb_active and talent_live:
                vo_peak_db = round(float(linear_to_dbfs(vu.peak_level)), 1)
                vo_rms_db = round(float(linear_to_dbfs(vu.rms_level)), 1)
            else:
                vo_peak_db = -60.0
                vo_rms_db = -60.0
            vo_hold_db = (
                round(float(linear_to_dbfs(vu.peak_hold_level)), 1)
                if talent_live
                else -60.0
            )

            # Channel 1: TB (R) — Talkback Track (only active while Talkback is engaged)
            if tb_active:
                rem_peak, rem_rms = self.audio_engine.get_remote_talkback_levels()
                loc_peak = vu.peak_level if (local_tb or talent_live) else 0.0
                loc_rms = vu.rms_level if (local_tb or talent_live) else 0.0
                tb_peak_lin = min(1.0, loc_peak + rem_peak)
                tb_rms_lin = min(1.0, math.sqrt(loc_rms * loc_rms + rem_rms * rem_rms))
                tb_peak_db = round(float(linear_to_dbfs(tb_peak_lin)), 1)
                tb_rms_db = round(float(linear_to_dbfs(tb_rms_lin)), 1)
                if tb_peak_db > self._tb_peak_hold_db:
                    self._tb_peak_hold_db = tb_peak_db
            else:
                tb_peak_db = -60.0
                tb_rms_db = -60.0
            tb_hold_db = round(float(self._tb_peak_hold_db), 1)

            ch_peaks_db = [vo_peak_db, tb_peak_db]
            ch_rms_db = [vo_rms_db, tb_rms_db]
            ch_holds_db = [vo_hold_db, tb_hold_db]
            overall_peak_db = tb_peak_db if tb_active else vo_peak_db
            overall_rms_db = tb_rms_db if tb_active else vo_rms_db
            overall_hold_db = max(vo_hold_db, tb_hold_db)
        else:
            eff_ch = max(1, min(2, int(settings.effective_channels)))
            rem_peak, rem_rms = (
                self.audio_engine.get_remote_talkback_levels()
                if tb_active
                else (0.0, 0.0)
            )
            if talent_live or local_tb:
                raw_peaks = list(vu.channel_peaks[:eff_ch]) if vu.channel_peaks else [vu.peak_level]
                raw_rms = list(vu.channel_rms[:eff_ch]) if vu.channel_rms else [vu.rms_level]
                raw_holds = list(vu.channel_peak_holds[:eff_ch]) if vu.channel_peak_holds else [vu.peak_hold_level]
                while len(raw_peaks) < eff_ch:
                    raw_peaks.append(raw_peaks[0] if raw_peaks else 0.0)
                while len(raw_rms) < eff_ch:
                    raw_rms.append(raw_rms[0] if raw_rms else 0.0)
                while len(raw_holds) < eff_ch:
                    raw_holds.append(raw_holds[0] if raw_holds else 0.0)
            else:
                raw_peaks = [0.0] * eff_ch
                raw_rms = [0.0] * eff_ch
                raw_holds = [0.0] * eff_ch

            if tb_active:
                raw_peaks = [min(1.0, p + rem_peak) for p in raw_peaks]
                raw_rms = [
                    min(1.0, math.sqrt(r * r + rem_rms * rem_rms)) for r in raw_rms
                ]
                raw_holds = [max(h, p) for h, p in zip(raw_holds, raw_peaks)]

            if talent_live or tb_active:
                ch_peaks_db = [round(float(linear_to_dbfs(x)), 1) for x in raw_peaks]
                ch_rms_db = [round(float(linear_to_dbfs(x)), 1) for x in raw_rms]
                ch_holds_db = [round(float(linear_to_dbfs(x)), 1) for x in raw_holds]
                overall_peak_db = max(ch_peaks_db) if ch_peaks_db else -60.0
                overall_rms_db = max(ch_rms_db) if ch_rms_db else -60.0
                overall_hold_db = max(ch_holds_db) if ch_holds_db else -60.0
                if tb_active and overall_peak_db > self._tb_peak_hold_db:
                    self._tb_peak_hold_db = overall_peak_db
                    tb_hold_val = round(float(self._tb_peak_hold_db), 1)
                    overall_hold_db = max(overall_hold_db, tb_hold_val)
                    ch_holds_db = [max(h, tb_hold_val) for h in ch_holds_db]
            else:
                ch_peaks_db = [-60.0] * eff_ch
                ch_rms_db = [-60.0] * eff_ch
                ch_holds_db = [-60.0] * eff_ch
                overall_peak_db = -60.0
                overall_rms_db = -60.0
                overall_hold_db = -60.0

        raw_project_name = str(extra.get("project_name", settings.project_name or "Session") or "Session")

        return {
            "type": "state",
            "session_id": self.session.session_id,
            "project_name": raw_project_name,
            "active_project_folder": sanitize_project_name(raw_project_name),
            "state": state_code,
            "is_recording": bool(self.audio_engine.is_recording),
            "is_record_paused": bool(self.audio_engine.is_record_paused),
            "is_auto_paused": bool(self.audio_engine.is_auto_paused),
            "mute_auto_pause_timeout_sec": float(
                getattr(settings, "mute_auto_pause_timeout_sec", 30.0)
            ),
            "auto_pause_session_timeout_sec": float(
                getattr(settings, "auto_pause_session_timeout_sec", 1800.0)
            ),
            "is_playing": is_playing,
            "is_play_paused": is_play_paused,
            "play_position_sec": play_position_sec,
            "play_duration_sec": play_duration_sec,
            "playing_take_name": playing_take_name,
            "elapsed_seconds": round(float(self.audio_engine.elapsed_seconds), 2),
            "studio_mode": bool(settings.studio_mode),
            "sample_rate": int(settings.sample_rate),
            "bit_depth": int(settings.bit_depth),
            "channels": int(settings.effective_channels),
            "talkback_tone_hz": float(settings.talkback_tone_hz),
            "talkback_tone_duration_sec": float(settings.talkback_tone_duration_sec),
            "talkback_release_tone_duration_sec": float(settings.talkback_release_tone_duration_sec),
            "talkback_active": tb_active,
            "talkback_latched": bool(self.audio_engine.talkback_latched),
            "remote_talkback_active": bool(self.audio_engine.remote_talkback_active),
            "remote_talkback_latched": bool(self.audio_engine.remote_talkback_latched),
            "local_talkback_active": local_tb,
            "local_talkback_latched": bool(self.audio_engine.local_talkback_latched),
            "talent_mic_live": talent_live,
            "talent_mic_send_enabled": bool(self.audio_engine.talent_mic_send_enabled),
            "talent_cough_muted": bool(self.audio_engine.talent_cough_muted),
            "allow_project_rename": bool(
                getattr(settings, "remote_producer_allow_project_rename", False)
            ),
            "allow_guest_downloads": bool(
                getattr(settings, "remote_producer_allow_guest_downloads", False)
            ),
            "connected_producers": int(self.connected_client_count),
            "take_count": int(extra.get("take_count", 0)),
            "active_take_name": str(active_take),
            "storage_remaining": storage_rem,
            "storage_level": storage_lvl,
            "vu": {
                "rms_db": overall_rms_db,
                "peak_db": overall_peak_db,
                "peak_hold_db": overall_hold_db,
                "clipped": bool(vu.clipped and (talent_live or is_playing)),
                "channel_peaks": ch_peaks_db,
                "channel_rms": ch_rms_db,
                "channel_peak_holds": ch_holds_db,
            },
        }

    def _state_broadcast_loop(self) -> None:
        while self._running.is_set():
            time.sleep(0.08)  # ~12.5 Hz telemetry update for smooth VU & timer
            with self._clients_lock:
                clients = [c for c in self._clients.values() if not c.closed]
            if not clients:
                continue
            try:
                payload = json.dumps(self.build_status_snapshot())
            except Exception:
                continue
            dead: List[str] = []
            for client in clients:
                if not client.send_text(payload):
                    dead.append(client.client_id)
            if dead:
                self._cleanup_dead_clients(dead)

    def _cleanup_dead_clients(self, client_ids: List[str]) -> None:
        with self._clients_lock:
            for cid in client_ids:
                client = self._clients.pop(cid, None)
                if client:
                    client.close()
        self._recompute_remote_talkback_state()
        self._control_server.sync_state()

    def _recompute_remote_talkback_state(self) -> None:
        with self._clients_lock:
            any_active = any(
                (not c.closed) and c.talkback_active and c.mic_send_enabled and (not c.cough_muted)
                for c in self._clients.values()
            )
            any_latched = any(
                (not c.closed)
                and c.talkback_active
                and c.talkback_latched
                and c.mic_send_enabled
                and (not c.cough_muted)
                for c in self._clients.values()
            )
        self.audio_engine.set_remote_talkback(any_active, latched=any_latched)

    def _on_engine_talkback_unlatched(self) -> None:
        """
        Called by AudioEngine when recording starts so any latched/active
        remote producer talkback is immediately unlatched and switched to PTT.
        """
        with self._clients_lock:
            clients = [c for c in self._clients.values() if not c.closed]
            for c in self._clients.values():
                c.talkback_active = False
                c.talkback_latched = False
        if not clients:
            return
        try:
            unlatch_msg = json.dumps({"type": "talkback_unlatched", "reason": "recording_started"})
            snap_msg = json.dumps(self.build_status_snapshot())
        except Exception:
            return
        for client in clients:
            try:
                client.send_text(unlatch_msg)
                client.send_text(snap_msg)
            except Exception:
                pass

    def broadcast_state_snapshot(self) -> None:
        """Immediately push an updated status snapshot to all connected producers."""
        with self._clients_lock:
            clients = [c for c in self._clients.values() if not c.closed]
        if not clients:
            return
        try:
            snap_msg = json.dumps(self.build_status_snapshot())
        except Exception:
            return
        for client in clients:
            try:
                client.send_text(snap_msg)
            except Exception:
                pass

    def broadcast_script_update(
        self, project_name: str, html_content: str, mtime: float = 0.0
    ) -> None:
        """Push a live script update to all connected WebSocket clients."""
        with self._clients_lock:
            clients = [c for c in self._clients.values() if not c.closed]
        if not clients:
            return
        try:
            msg = json.dumps(
                {
                    "type": "script_updated",
                    "project_name": sanitize_project_name(project_name),
                    "html": str(html_content or ""),
                    "mtime": float(mtime or time.time()),
                }
            )
        except Exception:
            return
        for client in clients:
            try:
                client.send_text(msg)
            except Exception:
                pass

    def switch_active_project(self, new_name: str, *, require_permission_setting: bool = False) -> Tuple[bool, str]:
        """Switch the active project folder (when idle) and notify the local UI."""
        if require_permission_setting and not bool(
            getattr(self.config_manager.settings, "remote_producer_allow_project_rename", False)
        ):
            return (False, "Project name editing is disabled in studio settings.")
        if self.audio_engine.is_recording or self.audio_engine.is_record_paused:
            return (False, "Cannot change project name while recording is in progress.")
        ok_name, cleaned_or_err = self.config_manager.validate_new_project_name(new_name)
        if not ok_name:
            return (False, cleaned_or_err)

        self.config_manager.settings.project_name = cleaned_or_err
        self.config_manager.save(commit_lbu=True)
        self.config_manager.ensure_project_dir(cleaned_or_err)
        if self.on_project_name_changed is not None:
            try:
                self.on_project_name_changed(cleaned_or_err)
            except Exception as exc:
                logger.warning("on_project_name_changed callback failed: %s", exc)
        self.broadcast_state_snapshot()
        self._control_server.sync_state()
        return (True, cleaned_or_err)

    def update_project_name(self, new_name: str) -> Tuple[bool, str]:
        """Update the active project name on behalf of an authenticated remote producer."""
        return self.switch_active_project(new_name, require_permission_setting=True)

    def _on_engine_talkback_state_changed(self) -> None:
        """Immediately push updated status snapshot to connected producers when Talkback state changes."""
        self.broadcast_state_snapshot()

    # ------------------------------------------------------------------
    # HTTP & Authentication Handlers
    # ------------------------------------------------------------------
    def _set_security_headers(
        self,
        handler: BaseHTTPRequestHandler,
        content_type: str,
        csp_nonce: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        cache_control: str = "no-store, max-age=0",
    ) -> None:
        handler.send_header("Content-Type", content_type)
        handler.send_header("Strict-Transport-Security", "max-age=31536000")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("X-Frame-Options", "DENY")
        handler.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        handler.send_header("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
        handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
        handler.send_header("Permissions-Policy", "camera=(), geolocation=(), microphone=(self)")
        handler.send_header("Vary", "Origin, Sec-Fetch-Dest, Sec-Fetch-Mode, Sec-Fetch-Site")
        handler.send_header("Cache-Control", cache_control)
        if csp_nonce:
            csp = (
                "default-src 'self'; "
                f"script-src 'nonce-{csp_nonce}' 'strict-dynamic'; "
                "style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; "
                "connect-src 'self' wss:; "
                "media-src 'self' blob:; "
                "object-src 'none'; "
                "base-uri 'none'; "
                "form-action 'self'; "
                "frame-ancestors 'none'"
            )
            handler.send_header("Content-Security-Policy", csp)
        if extra_headers:
            for k, v in extra_headers.items():
                handler.send_header(k, v)

    @staticmethod
    def _format_duration_human(seconds: int) -> str:
        secs = max(1, int(seconds))
        mins, rem = divmod(secs, 60)
        hrs, mins = divmod(mins, 60)
        if hrs > 0:
            return f"{hrs}h {mins}m {rem}s"
        if mins > 0:
            return f"{mins}m {rem}s"
        return f"{rem}s"

    def _send_rate_limited(
        self,
        handler: BaseHTTPRequestHandler,
        retry_after: int,
        as_html: bool = False,
        prefill_session: str = "",
        message: Optional[str] = None,
    ) -> None:
        wait_sec = max(1, int(retry_after))
        msg = message or (
            f"Too many failed login attempts. Try again in {self._format_duration_human(wait_sec)}."
        )
        if as_html:
            nonce = secrets.token_urlsafe(16)
            html = self._render_producer_html(
                csp_nonce=nonce,
                authenticated=False,
                prefill_session=prefill_session,
                prefill_token="",
                initial_error=msg,
                initial_retry_after=wait_sec,
            )
            body = html.encode("utf-8")
            handler.send_response(HTTPStatus.TOO_MANY_REQUESTS)
            self._set_security_headers(
                handler,
                "text/html; charset=utf-8",
                csp_nonce=nonce,
                extra_headers={"Retry-After": str(wait_sec)},
            )
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return

        self._send_json(
            handler,
            HTTPStatus.TOO_MANY_REQUESTS,
            {"ok": False, "error": msg, "retry_after": wait_sec},
            extra_headers={"Retry-After": str(wait_sec)},
        )

    def _extract_auth_token(self, handler: BaseHTTPRequestHandler, query_params: Dict[str, List[str]]) -> str:
        cookie_hdr = handler.headers.get("Cookie", "")
        if cookie_hdr:
            jar = http.cookies.SimpleCookie()
            try:
                jar.load(cookie_hdr)
                for name in ("__Host-ars_session", "ars_session"):
                    if name in jar:
                        val = jar[name].value
                        if val:
                            return val
            except Exception:
                pass
        auth_hdr = handler.headers.get("Authorization", "")
        if auth_hdr.startswith("Bearer "):
            return auth_hdr[7:].strip()
        if "auth" in query_params and query_params["auth"]:
            return query_params["auth"][0]
        return ""

    def _authenticate_request(
        self, handler: BaseHTTPRequestHandler, query_params: Dict[str, List[str]]
    ) -> Optional[AuthPrincipal]:
        token = self._extract_auth_token(handler, query_params)
        if not token:
            return None
        if self.session.verify_auth_token(token):
            return AuthPrincipal(
                kind="session",
                username=self.session.session_id,
                role="guest",
                session_id=self.session.session_id,
                can_download_files=bool(
                    getattr(self.config_manager.settings, "remote_producer_allow_guest_downloads", False)
                ),
            )
        local_user = self.web_user_manager.verify_auth_token(token)
        if local_user is not None:
            return AuthPrincipal(
                kind="local",
                username=local_user.username,
                role=local_user.role,
                session_id=self.session.session_id,
                can_download_files=local_user.effective_can_download_files,
            )
        return None

    def _is_request_authenticated(
        self, handler: BaseHTTPRequestHandler, query_params: Dict[str, List[str]]
    ) -> bool:
        return self._authenticate_request(handler, query_params) is not None

    def _require_admin(
        self, handler: BaseHTTPRequestHandler, query_params: Dict[str, List[str]]
    ) -> Optional[AuthPrincipal]:
        principal = self._authenticate_request(handler, query_params)
        if principal is None:
            self._send_json(
                handler,
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "error": "Authentication required"},
            )
            return None
        if not principal.is_admin:
            self._send_json(
                handler,
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "Administrator local account login required."},
            )
            return None
        return principal

    def _require_file_access(
        self, handler: BaseHTTPRequestHandler, query_params: Dict[str, List[str]]
    ) -> Optional[AuthPrincipal]:
        principal = self._authenticate_request(handler, query_params)
        if principal is None:
            self._send_json(
                handler,
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "error": "Authentication required"},
            )
            return None
        if not principal.can_download_files:
            self._send_json(
                handler,
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "File Explorer and download permission is not enabled for this session/account."},
            )
            return None
        return principal

    def _resolve_authorized_storage_path(
        self,
        handler: BaseHTTPRequestHandler,
        principal: AuthPrincipal,
        raw_rel_path: str,
        *,
        allow_root_dir: bool,
    ) -> Optional[Tuple[Path, str]]:
        active_clean = sanitize_project_name(self.config_manager.settings.project_name)
        raw = str(raw_rel_path or "")

        if principal.is_local:
            target, norm_rel, err = self.config_manager.resolve_safe_storage_path(raw)
            if target is None:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": err})
                return None
            if not allow_root_dir and not norm_rel:
                self._send_json(
                    handler,
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "A specific file or project folder path is required."},
                )
                return None
            return (target, norm_rel)

        # Session guests are strictly restricted to the active project folder
        if raw.strip("/") == "":
            if not allow_root_dir:
                self._send_json(
                    handler,
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "A specific file path is required."},
                )
                return None
            target, norm_rel, err = self.config_manager.resolve_safe_storage_path(active_clean)
            if target is None:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": err})
                return None
            return (target, norm_rel)

        target, norm_rel, err = self.config_manager.resolve_safe_storage_path(raw)
        if target is None:
            self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": err})
            return None
        first_seg = norm_rel.split("/", 1)[0]
        if first_seg != active_clean:
            self._send_json(
                handler,
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "Session guests can only access files in the active project."},
            )
            return None
        return (target, norm_rel)

    def _notify_settings_changed(self) -> None:
        if self.on_settings_changed is not None:
            try:
                self.on_settings_changed()
            except Exception as exc:
                logger.warning("on_settings_changed callback failed: %s", exc)
        self.broadcast_state_snapshot()
        self._control_server.sync_state()

    def _disconnect_local_user_clients(self, username: str) -> None:
        key = (username or "").strip().lower()
        if not key:
            return
        with self._clients_lock:
            to_drop = [
                c
                for c in self._clients.values()
                if c.auth_kind == "local" and (c.username or "").strip().lower() == key
            ]
            for c in to_drop:
                self._clients.pop(c.client_id, None)
        for client in to_drop:
            client.close()
        if to_drop:
            self._recompute_remote_talkback_state()

    def _schedule_ssl_reload(self) -> None:
        def _do_reload() -> None:
            try:
                self.reload_ssl_certificates()
            except Exception as exc:
                logger.warning("Deferred SSL reload failed: %s", exc)

        timer = threading.Timer(0.25, _do_reload)
        timer.daemon = True
        timer.start()

    def _schedule_port_restart(self, new_port: int) -> None:
        def _do_restart() -> None:
            try:
                if self.is_running:
                    self.stop()
                    self.start(port=int(new_port))
            except Exception as exc:
                logger.warning("Deferred port restart failed: %s", exc)

        timer = threading.Timer(0.25, _do_restart)
        timer.daemon = True
        timer.start()

    def _build_ssl_summary_dict(self) -> Dict[str, Any]:
        info = self.certificate_info
        s = self.config_manager.settings
        return {
            "valid": bool(info.valid),
            "mode": str(info.mode or "self-signed"),
            "subject": str(info.subject or "CN=Alpine-Recording-Station"),
            "san_entries": list(info.san_entries or []),
            "not_after": str(info.not_after or ""),
            "fingerprint_sha256": str(info.fingerprint_sha256 or ""),
            "error": str(info.error or ""),
            "ssl_cert_path": str(getattr(s, "ssl_cert_path", "") or ""),
            "ssl_key_path": str(getattr(s, "ssl_key_path", "") or ""),
        }

    def _build_webhooks_summary_dict(self) -> Dict[str, Any]:
        payload = WebhookConfig.from_settings(self.config_manager.settings).to_dict()
        payload["last_delivery"] = self.webhook_manager.get_last_delivery_dict()
        return payload

    def _build_storage_dict(
        self,
        sample_rate: Optional[int] = None,
        bit_depth: Optional[int] = None,
        channels: Optional[int] = None,
        studio_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        s = self.config_manager.settings
        sr = int(sample_rate if sample_rate is not None else (s.sample_rate or 48000))
        bd = int(bit_depth if bit_depth is not None else (s.bit_depth or 24))
        sm = bool(studio_mode if studio_mode is not None else s.studio_mode)
        ch = 2 if sm else int(channels if channels is not None else (s.channels or 1))
        st = self.config_manager.get_storage_status(
            sample_rate=sr,
            bit_depth=bd,
            channels=ch,
            studio_mode=sm,
        )
        return {
            "available": bool(st.available),
            "storage_path": str(st.storage_path),
            "used_percent": round(float(st.used_percent), 1),
            "free_bytes": int(st.free_bytes),
            "total_bytes": int(st.total_bytes),
            "formatted_free": str(st.formatted_free),
            "formatted_total": str(st.formatted_total),
            "mb_per_minute": round(float(st.mb_per_minute), 1),
            "formatted_remaining": str(st.formatted_remaining),
            "level": str(st.level),
        }

    def _build_admin_settings_payload(self, force_probe: bool = False) -> Dict[str, Any]:
        s = self.config_manager.settings
        capture_devs = self.audio_engine.get_capture_devices(force_probe=force_probe)
        playback_devs = self.audio_engine.get_playback_devices(force_probe=False)

        def _dev_to_dict(d: Any) -> Dict[str, Any]:
            return {
                "device_id": str(d.device_id),
                "display_name": str(d.display_name),
                "supported_bit_depths": [int(x) for x in sorted(d.supported_bit_depths)],
                "supported_sample_rates": [int(x) for x in sorted(d.supported_sample_rates)],
                "max_bit_depth": int(d.max_bit_depth),
                "max_sample_rate": int(d.max_sample_rate),
                "max_channels": int(max(1, d.max_channels)),
            }

        sess_info = self.get_session_info()
        return {
            "ok": True,
            "is_recording": bool(self.audio_engine.is_recording or self.audio_engine.is_record_paused),
            "network": {
                "primary_ip_display": get_primary_ip_display(),
            },
            "audio_settings": {
                "input_device": str(s.input_device or ""),
                "output_device": str(s.output_device or "same"),
                "sample_rate": int(s.sample_rate or 0),
                "bit_depth": int(s.bit_depth or 0),
                "channels": int(s.channels or 1),
                "input_channel": int(s.input_channel or 0),
                "studio_mode": bool(s.studio_mode),
                "talkback_tone_hz": float(s.talkback_tone_hz),
                "talkback_tone_duration_sec": float(s.talkback_tone_duration_sec),
                "talkback_release_tone_duration_sec": float(s.talkback_release_tone_duration_sec),
                "mute_auto_pause_timeout_sec": float(getattr(s, "mute_auto_pause_timeout_sec", 30.0)),
                "auto_pause_session_timeout_sec": float(getattr(s, "auto_pause_session_timeout_sec", 1800.0)),
                "on_screen_keyboard": bool(s.on_screen_keyboard),
                "clock_time_format": str(getattr(s, "clock_time_format", "12h") or "12h"),
                "clock_date_format": str(getattr(s, "clock_date_format", "YYYY-MM-DD") or "YYYY-MM-DD"),
                "known_device_defaults": dict(s.known_device_defaults or {}),
            },
            "devices": {
                "capture": [_dev_to_dict(d) for d in capture_devs],
                "playback": [_dev_to_dict(d) for d in playback_devs],
            },
            "options": {
                "talkback_tone_freqs": [[float(v), lbl] for v, lbl in TALKBACK_TONE_FREQ_OPTIONS],
                "talkback_tone_durations": [float(v) for v in TALKBACK_TONE_DURATION_OPTIONS],
                "mute_auto_pause_timeouts": [[float(v), lbl] for v, lbl in MUTE_AUTO_PAUSE_TIMEOUT_OPTIONS],
                "auto_pause_session_timeouts": [[float(v), lbl] for v, lbl in AUTO_PAUSE_SESSION_TIMEOUT_OPTIONS],
                "clock_time_formats": [[k, lbl] for k, lbl in CLOCK_TIME_FORMAT_OPTIONS],
                "clock_date_formats": [[k, lbl] for k, lbl in CLOCK_DATE_FORMAT_OPTIONS],
            },
            "storage": self._build_storage_dict(),
            "prompter_settings": {
                "prompter_font_size": int(getattr(s, "prompter_font_size", DEFAULT_PROMPTER_FONT_SIZE) or DEFAULT_PROMPTER_FONT_SIZE),
                "prompter_scroll_mode": str(getattr(s, "prompter_scroll_mode", "direct") or "direct"),
                "prompter_autoscroll_speed": float(getattr(s, "prompter_autoscroll_speed", DEFAULT_AUTOSCROLL_SPEED) or DEFAULT_AUTOSCROLL_SPEED),
                "limits": {
                    "min_font": int(MIN_PROMPTER_FONT_SIZE),
                    "max_font": int(MAX_PROMPTER_FONT_SIZE),
                    "min_speed": float(MIN_AUTOSCROLL_SPEED),
                    "max_speed": float(MAX_AUTOSCROLL_SPEED),
                },
            },
            "samba": {
                "users": self.samba_manager.list_users(),
                "system_available": bool(self.samba_manager.is_system_samba_available),
            },
            "remote_producer": {
                "port": int(self.port),
                "configured_port": int(getattr(s, "remote_producer_port", 8443) or 8443),
                "session_id": sess_info["session_id"],
                "session_passcode": sess_info["session_passcode"],
                "session_url": sess_info["session_url"],
                "login_url": sess_info["login_url"],
                "hosts": sess_info["hosts"],
                "primary_host": sess_info["primary_host"],
                "connected_clients": sess_info["connected_clients"],
                "send_talent_mic": bool(self.audio_engine.talent_mic_send_enabled),
                "allow_project_rename": bool(getattr(s, "remote_producer_allow_project_rename", False)),
                "allow_guest_downloads": bool(getattr(s, "remote_producer_allow_guest_downloads", False)),
                "max_login_attempts": int(getattr(s, "remote_producer_max_login_attempts", 5) or 5),
                "lockout_window_sec": int(getattr(s, "remote_producer_lockout_window_sec", 300) or 300),
                "ban_duration_sec": int(getattr(s, "remote_producer_ban_duration_sec", 900) or 900),
                "trusted_proxies": str(getattr(s, "remote_producer_trusted_proxies", "127.0.0.1,::1") or ""),
                "banned_ips": sess_info["banned_ips"],
            },
            "ssl": self._build_ssl_summary_dict(),
            "web_users": self.web_user_manager.list_users(),
            "system_update": self.system_updater.get_status(),
            "webhooks": self._build_webhooks_summary_dict(),
        }

    def _serve_favicon(
        self,
        handler: BaseHTTPRequestHandler,
        path: str,
        *,
        send_body: bool = True,
    ) -> bool:
        if path == "/favicon.svg":
            payload = FAVICON_SVG_BYTES
            content_type = "image/svg+xml; charset=utf-8"
            extra: Optional[Dict[str, str]] = {"Content-Security-Policy": "default-src 'none'"}
        elif path == "/favicon.ico":
            payload = _build_favicon_ico()
            content_type = "image/x-icon"
            extra = None
        elif path == "/apple-touch-icon.png":
            payload = _build_favicon_png(180, full_bleed=True)
            content_type = "image/png"
            extra = None
        else:
            return False
        handler.send_response(HTTPStatus.OK)
        self._set_security_headers(
            handler,
            content_type,
            extra_headers=extra,
            cache_control="public, max-age=86400",
        )
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        if send_body:
            handler.wfile.write(payload)
        return True

    def _handle_http_head(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urllib.parse.urlsplit(handler.path)
        path = parsed.path or "/"
        query = urllib.parse.parse_qs(parsed.query)
        if self._serve_favicon(handler, path, send_body=False):
            return
        if path == "/api/files/download":
            self._handle_file_download(handler, query, send_body=False)
            return
        handler.send_response(HTTPStatus.NOT_FOUND)
        self._set_security_headers(handler, "application/json; charset=utf-8")
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    def _handle_file_download(
        self,
        handler: BaseHTTPRequestHandler,
        query: Dict[str, List[str]],
        *,
        send_body: bool = True,
    ) -> None:
        if not self._is_same_origin_request(handler):
            self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected"})
            return
        principal = self._require_file_access(handler, query)
        if principal is None:
            return

        raw_path = (query.get("path") or [""])[0]
        resolved = self._resolve_authorized_storage_path(
            handler, principal, raw_path, allow_root_dir=False
        )
        if resolved is None:
            return
        target_path, _norm_rel = resolved
        try:
            if target_path.is_symlink() or not target_path.is_file():
                self._send_json(handler, HTTPStatus.NOT_FOUND, {"ok": False, "error": "File not found."})
                return
            file_size = max(0, int(target_path.stat().st_size))
        except OSError:
            self._send_json(handler, HTTPStatus.NOT_FOUND, {"ok": False, "error": "File not found."})
            return

        ext = target_path.suffix.lower()
        want_inline = (query.get("inline") or ["0"])[0].strip().lower() in ("1", "true", "yes")
        if ext in _SAFE_INLINE_AUDIO_MIMES:
            content_type = _SAFE_INLINE_AUDIO_MIMES[ext]
            disposition = "inline" if want_inline else "attachment"
        else:
            # Never serve arbitrary files (e.g. .html/.svg/.js) inline to prevent stored XSS
            guessed, _enc = mimetypes.guess_type(target_path.name)
            content_type = guessed if (guessed and not guessed.startswith("text/html") and guessed != "image/svg+xml") else "application/octet-stream"
            disposition = "attachment"

        cd_header = _make_content_disposition(disposition, target_path.name)
        range_hdr = handler.headers.get("Range", "")
        r_status, start, end = _parse_single_byte_range(range_hdr, file_size)

        if r_status == "unsatisfiable":
            handler.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self._set_security_headers(
                handler,
                "text/plain; charset=utf-8",
                extra_headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes */{file_size}",
                },
            )
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return

        if r_status == "ok":
            status_code = HTTPStatus.PARTIAL_CONTENT
            content_len = (end - start) + 1
            extra = {
                "Content-Disposition": cd_header,
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{file_size}",
            }
        else:
            status_code = HTTPStatus.OK
            start = 0
            end = max(0, file_size - 1)
            content_len = file_size
            extra = {
                "Content-Disposition": cd_header,
                "Accept-Ranges": "bytes",
            }

        handler.send_response(status_code)
        self._set_security_headers(handler, content_type, extra_headers=extra)
        handler.send_header("Content-Length", str(content_len))
        handler.end_headers()

        if not send_body or content_len <= 0:
            return

        try:
            handler.connection.settimeout(FILE_STREAM_SOCKET_TIMEOUT_SEC)
        except OSError:
            pass

        remaining = content_len
        try:
            with target_path.open("rb") as fh:
                if start > 0:
                    fh.seek(start)
                while remaining > 0:
                    chunk = fh.read(min(STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    remaining -= len(chunk)
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            handler.close_connection = True

    def _handle_folder_zip_download(
        self, handler: BaseHTTPRequestHandler, query: Dict[str, List[str]]
    ) -> None:
        if not self._is_same_origin_request(handler):
            self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected"})
            return
        principal = self._require_file_access(handler, query)
        if principal is None:
            return

        raw_path = (query.get("path") or [""])[0]
        resolved = self._resolve_authorized_storage_path(
            handler, principal, raw_path, allow_root_dir=(not principal.is_local)
        )
        if resolved is None:
            return
        _target_path, norm_rel = resolved
        if not norm_rel:
            self._send_json(
                handler,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Select a specific project folder to download as ZIP."},
            )
            return

        ok, err, folder_dir, files = self.config_manager.collect_safe_files_for_zip(norm_rel)
        if not ok or folder_dir is None:
            self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": err or "Folder not found."})
            return
        if not files:
            self._send_json(
                handler,
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Folder is empty; nothing to download."},
            )
            return

        zip_filename = f"{folder_dir.name}.zip"
        cd_header = _make_content_disposition("attachment", zip_filename)
        handler.close_connection = True
        handler.send_response(HTTPStatus.OK)
        self._set_security_headers(
            handler,
            "application/zip",
            extra_headers={
                "Content-Disposition": cd_header,
                "Transfer-Encoding": "chunked",
                "Connection": "close",
            },
        )
        handler.end_headers()

        try:
            handler.connection.settimeout(FILE_STREAM_SOCKET_TIMEOUT_SEC)
        except OSError:
            pass

        try:
            for chunk in _iter_streaming_zip_chunks(files):
                if not chunk:
                    continue
                handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                handler.wfile.write(chunk)
                handler.wfile.write(b"\r\n")
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass

    def _handle_http_get(self, handler: BaseHTTPRequestHandler) -> None:
        parsed = urllib.parse.urlsplit(handler.path)
        path = parsed.path or "/"
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/ws/producer":
            self._handle_websocket_upgrade(handler, query)
            return

        if self._serve_favicon(handler, path, send_body=True):
            return

        if path == "/api/status":
            if not self._is_same_origin_request(handler):
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"error": "Cross-origin request rejected"})
                return
            principal = self._authenticate_request(handler, query)
            if principal is None:
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"authenticated": False})
                return
            snap = self.build_status_snapshot()
            snap["authenticated"] = True
            snap["auth_kind"] = principal.kind
            snap["auth_user"] = principal.username
            snap["auth_role"] = principal.role
            snap["can_download_files"] = bool(principal.can_download_files)
            snap["file_scope"] = "all" if principal.is_local else "active_project"
            self._send_json(handler, HTTPStatus.OK, snap)
            return

        if path == "/api/files":
            if not self._is_same_origin_request(handler):
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected"})
                return
            principal = self._require_file_access(handler, query)
            if principal is None:
                return
            raw_path = (query.get("path") or [""])[0]
            resolved = self._resolve_authorized_storage_path(
                handler, principal, raw_path, allow_root_dir=True
            )
            if resolved is None:
                return
            _target_dir, norm_rel = resolved
            active_clean = sanitize_project_name(self.config_manager.settings.project_name)
            ok, err, entries = self.config_manager.list_storage_directory(
                norm_rel,
                active_recording_path=self.audio_engine.current_recording_path,
                allow_missing_active_project=True,
            )
            if not ok:
                code = HTTPStatus.NOT_FOUND if "not found" in err.lower() else HTTPStatus.BAD_REQUEST
                self._send_json(handler, code, {"ok": False, "error": err})
                return

            if principal.is_local:
                root_path = ""
                breadcrumbs: List[Dict[str, str]] = [{"label": "/storage", "path": ""}]
                if norm_rel:
                    acc: List[str] = []
                    for seg in norm_rel.split("/"):
                        acc.append(seg)
                        breadcrumbs.append({"label": seg, "path": "/".join(acc)})
            else:
                root_path = active_clean
                breadcrumbs = []
                if norm_rel:
                    acc = []
                    for seg in norm_rel.split("/"):
                        acc.append(seg)
                        breadcrumbs.append({"label": seg, "path": "/".join(acc)})

            if norm_rel == root_path:
                parent_path: Optional[str] = None
            elif "/" in norm_rel:
                parent_path = norm_rel.rsplit("/", 1)[0]
            else:
                parent_path = root_path

            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "scope": "all" if principal.is_local else "active_project",
                    "root_path": root_path,
                    "current_path": norm_rel,
                    "parent_path": parent_path,
                    "active_project": active_clean,
                    "breadcrumbs": breadcrumbs,
                    "storage": self._build_storage_dict(),
                    "entries": entries,
                },
            )
            return

        if path == "/api/files/download":
            self._handle_file_download(handler, query, send_body=True)
            return

        if path == "/api/files/zip":
            self._handle_folder_zip_download(handler, query)
            return

        if path == "/api/projects":
            if not self._is_same_origin_request(handler):
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"error": "Cross-origin request rejected"})
                return
            principal = self._authenticate_request(handler, query)
            if principal is None:
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Authentication required"})
                return
            if not principal.is_local:
                self._send_json(
                    handler,
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": "Standing local account login required to browse all projects."},
                )
                return
            active_clean = sanitize_project_name(self.config_manager.settings.project_name)
            folders = self.config_manager.list_project_folders()
            items = []
            seen_active = False
            for f in folders:
                if f.project_name == active_clean:
                    seen_active = True
                items.append(
                    {
                        "project_name": f.project_name,
                        "recording_count": int(f.recording_count),
                        "other_file_count": int(f.other_file_count),
                        "total_size_bytes": int(f.total_size_bytes),
                        "formatted_size": f.formatted_size,
                        "is_active_project": bool(f.is_active_project),
                        "has_script": bool(self.config_manager.has_project_script(f.project_name)),
                    }
                )
            if not seen_active:
                items.insert(
                    0,
                    {
                        "project_name": active_clean,
                        "recording_count": 0,
                        "other_file_count": 0,
                        "total_size_bytes": 0,
                        "formatted_size": "0 B",
                        "is_active_project": True,
                        "has_script": bool(self.config_manager.has_project_script(active_clean)),
                    },
                )
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "active_project": active_clean,
                    "is_recording": bool(self.audio_engine.is_recording or self.audio_engine.is_record_paused),
                    "projects": items,
                },
            )
            return

        if path == "/api/script":
            if not self._is_same_origin_request(handler):
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"error": "Cross-origin request rejected"})
                return
            principal = self._authenticate_request(handler, query)
            if principal is None:
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Authentication required"})
                return
            active_clean = sanitize_project_name(self.config_manager.settings.project_name)
            requested_proj = (query.get("project") or [""])[0].strip()
            if requested_proj:
                if not principal.is_local and sanitize_project_name(requested_proj) != active_clean:
                    self._send_json(
                        handler,
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": "Session guests can only access the active project script."},
                    )
                    return
                ok_name, target_proj = self.config_manager.validate_new_project_name(requested_proj)
                if not ok_name:
                    self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": target_proj})
                    return
            else:
                target_proj = active_clean
            html_content, mtime = self.config_manager.load_project_script(target_proj)
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "project_name": target_proj,
                    "html": sanitize_script_html(html_content),
                    "mtime": mtime,
                },
            )
            return

        if path == "/api/admin/settings":
            if not self._is_same_origin_request(handler):
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected"})
                return
            if self._require_admin(handler, query) is None:
                return
            force_probe = (query.get("rescan") or ["0"])[0].strip().lower() in ("1", "true", "yes")
            self._send_json(handler, HTTPStatus.OK, self._build_admin_settings_payload(force_probe=force_probe))
            return

        if path == "/api/admin/system/update/status":
            if not self._is_same_origin_request(handler):
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected"})
                return
            if self._require_admin(handler, query) is None:
                return
            payload = self.system_updater.get_status()
            payload["is_recording"] = bool(
                self.audio_engine.is_recording or self.audio_engine.is_record_paused
            )
            self._send_json(handler, HTTPStatus.OK, payload)
            return

        if path == "/api/qr.svg":
            if not self._is_same_origin_request(handler):
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"error": "Cross-origin request rejected"})
                return
            client_ip = self._resolve_client_ip(handler)
            allowed, retry_after = self.rate_limiter.check_allowed(client_ip)
            if not allowed:
                self._send_rate_limited(handler, retry_after)
                return
            if not self._is_request_authenticated(handler, query):
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                return
            svg_bytes = self.get_qr_svg(include_invite_token=True).encode("utf-8")
            handler.send_response(HTTPStatus.OK)
            self._set_security_headers(handler, "image/svg+xml; charset=utf-8")
            handler.send_header("Content-Length", str(len(svg_bytes)))
            handler.end_headers()
            handler.wfile.write(svg_bytes)
            return

        if path == "/" or path == "/index.html":
            invite = (query.get("token") or [""])[0]
            prefill_session = (query.get("session") or [""])[0].strip()[:32]
            set_cookie_header: Optional[str] = None
            principal = self._authenticate_request(handler, query)
            authenticated = principal is not None
            client_ip = self._resolve_client_ip(handler)
            allowed, retry_after = self.rate_limiter.check_allowed(client_ip)

            initial_error = ""
            initial_retry_after = 0
            clean_prefill_token = ""

            if not authenticated and invite:
                if not allowed:
                    self._send_rate_limited(
                        handler,
                        retry_after,
                        as_html=True,
                        prefill_session=prefill_session,
                    )
                    return
                if self.session.verify_credentials(invite_token=invite):
                    auth_token = self.session.create_auth_token()
                    set_cookie_header = (
                        f"__Host-ars_session={auth_token}; SameSite=Lax; HttpOnly; Secure; Path=/; Max-Age=43200"
                    )
                    self.rate_limiter.record_success(client_ip)
                    authenticated = True
                    principal = AuthPrincipal(
                        kind="session",
                        username=self.session.session_id,
                        role="guest",
                        session_id=self.session.session_id,
                        can_download_files=bool(
                            getattr(self.config_manager.settings, "remote_producer_allow_guest_downloads", False)
                        ),
                    )
                else:
                    banned, ban_retry, _rem = self.rate_limiter.record_failure(client_ip)
                    if banned:
                        self._send_rate_limited(
                            handler,
                            ban_retry,
                            as_html=True,
                            prefill_session=prefill_session,
                        )
                        return
                    initial_error = "Invalid Session ID, passcode, or invite token."
            elif not authenticated and not allowed:
                initial_retry_after = retry_after
                initial_error = (
                    f"Too many failed login attempts. Try again in "
                    f"{self._format_duration_human(retry_after)}."
                )

            nonce = secrets.token_urlsafe(16)
            html = self._render_producer_html(
                csp_nonce=nonce,
                authenticated=authenticated,
                auth_kind=principal.kind if principal is not None else "",
                auth_user=principal.username if principal is not None else "",
                auth_role=principal.role if principal is not None else "",
                can_download_files=bool(principal.can_download_files) if principal is not None else False,
                prefill_session=prefill_session if not authenticated else "",
                prefill_token=clean_prefill_token,
                initial_error=initial_error,
                initial_retry_after=initial_retry_after,
            )
            body = html.encode("utf-8")
            handler.send_response(HTTPStatus.OK)
            extra = {"Set-Cookie": set_cookie_header} if set_cookie_header else None
            self._set_security_headers(handler, "text/html; charset=utf-8", csp_nonce=nonce, extra_headers=extra)
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return

        self._send_json(handler, HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def _parse_post_json(self, handler: BaseHTTPRequestHandler, raw_body: bytes) -> Dict[str, Any]:
        ctype = handler.headers.get("Content-Type", "")
        if "application/json" in ctype:
            try:
                parsed_json = json.loads(raw_body.decode("utf-8"))
                if isinstance(parsed_json, dict):
                    return parsed_json
            except Exception:
                return {}
            return {}
        form = urllib.parse.parse_qs(raw_body.decode("utf-8", errors="ignore"))
        return {k: v[0] for k, v in form.items() if v}

    def _handle_http_post(self, handler: BaseHTTPRequestHandler) -> None:
        if not self._is_same_origin_request(handler):
            self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected"})
            return

        parsed = urllib.parse.urlsplit(handler.path)
        path = parsed.path or "/"
        query = urllib.parse.parse_qs(parsed.query)

        raw_cl = (handler.headers.get("Content-Length") or "0").strip()
        try:
            content_len = int(raw_cl) if raw_cl else 0
        except ValueError:
            self._send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            return
        if content_len < 0:
            self._send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            return
        max_bytes = MAX_SCRIPT_POST_BYTES if path == "/api/script" else MAX_HTTP_POST_BYTES
        if content_len > max_bytes:
            self._send_json(handler, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request payload too large"})
            return

        raw_body = handler.rfile.read(content_len) if content_len > 0 else b""

        if path == "/api/login":
            client_ip = self._resolve_client_ip(handler)
            allowed, retry_after = self.rate_limiter.check_allowed(client_ip)
            if not allowed:
                self._send_rate_limited(handler, retry_after)
                return

            data = self._parse_post_json(handler, raw_body)
            login_mode = str(data.get("login_mode") or "").strip().lower()
            passcode = str(data.get("password") or data.get("passcode") or "")
            invite_token = str(data.get("invite_token") or data.get("token") or "")
            submitted_id = str(data.get("session_id") or data.get("username") or "").strip()

            # 1. Check defined local account login (explicit local mode or non-session username)
            local_user: Optional[WebUserAccount] = None
            if login_mode == "local" or (
                submitted_id
                and passcode
                and not invite_token.strip()
                and not submitted_id.upper().startswith("ARS-")
            ):
                local_user = self.web_user_manager.verify_credentials(submitted_id, passcode)

            if local_user is not None:
                self.rate_limiter.record_success(client_ip)
                auth_token = self.web_user_manager.create_auth_token(local_user)
                cookie_val = (
                    f"__Host-ars_session={auth_token}; SameSite=Lax; HttpOnly; Secure; Path=/; Max-Age=604800"
                )
                self._send_json(
                    handler,
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "auth_kind": "local",
                        "username": local_user.username,
                        "role": local_user.role,
                        "can_download_files": local_user.effective_can_download_files,
                        "session_id": self.session.session_id,
                        "auth_token": auth_token,
                    },
                    extra_headers={"Set-Cookie": cookie_val},
                )
                return

            # 2. Check temporary session login (Session ID + 6-digit PIN or invite token)
            if login_mode != "local":
                expected_sid = self.session.session_id.upper().encode("utf-8")
                provided_sid = submitted_id.upper().encode("utf-8")
                sid_matches = bool(submitted_id) and hmac.compare_digest(provided_sid, expected_sid)
                sid_conflict = bool(submitted_id) and not sid_matches

                invite_clean = invite_token.strip()
                pass_clean = passcode.strip()
                invite_ok = bool(invite_clean) and self.session.verify_credentials(invite_token=invite_clean) and not sid_conflict
                pin_ok = bool(pass_clean) and self.session.verify_credentials(passcode=pass_clean) and sid_matches

                if pin_ok or invite_ok:
                    self.rate_limiter.record_success(client_ip)
                    auth_token = self.session.create_auth_token()
                    cookie_val = (
                        f"__Host-ars_session={auth_token}; SameSite=Lax; HttpOnly; Secure; Path=/; Max-Age=43200"
                    )
                    self._send_json(
                        handler,
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "auth_kind": "session",
                            "username": self.session.session_id,
                            "role": "guest",
                            "can_download_files": bool(
                                getattr(self.config_manager.settings, "remote_producer_allow_guest_downloads", False)
                            ),
                            "session_id": self.session.session_id,
                            "auth_token": auth_token,
                        },
                        extra_headers={"Set-Cookie": cookie_val},
                    )
                    return

            banned, ban_retry, remaining = self.rate_limiter.record_failure(client_ip)
            if banned:
                self._send_rate_limited(handler, ban_retry)
            else:
                err_msg = (
                    "Invalid username or password."
                    if login_mode == "local"
                    else "Invalid Session ID, passcode, or invite token."
                )
                self._send_json(
                    handler,
                    HTTPStatus.UNAUTHORIZED,
                    {
                        "ok": False,
                        "error": err_msg,
                        "attempts_remaining": remaining,
                    },
                )
            return

        if path == "/api/logout":
            expired_cookie = (
                "__Host-ars_session=; SameSite=Lax; HttpOnly; Secure; Path=/; Max-Age=0"
            )
            self._send_json(
                handler,
                HTTPStatus.OK,
                {"ok": True},
                extra_headers={
                    "Set-Cookie": expired_cookie,
                    "Clear-Site-Data": '"cookies", "storage", "cache"',
                },
            )
            return

        if path == "/api/projects":
            principal = self._authenticate_request(handler, query)
            if principal is None:
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Authentication required"})
                return
            if not principal.is_local:
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Local account login required."})
                return
            data = self._parse_post_json(handler, raw_body)
            proj_name = str(data.get("project_name") or "").strip()
            set_active = bool(data.get("set_active", False))
            ok, detail = self.config_manager.create_project_folder(proj_name)
            if not ok:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": detail})
                return
            if set_active and not (self.audio_engine.is_recording or self.audio_engine.is_record_paused):
                self.switch_active_project(detail, require_permission_setting=False)
            self._send_json(
                handler,
                HTTPStatus.OK,
                {"ok": True, "project_name": detail, "active_project": sanitize_project_name(self.config_manager.settings.project_name)},
            )
            return

        if path == "/api/projects/select":
            principal = self._authenticate_request(handler, query)
            if principal is None:
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Authentication required"})
                return
            if not principal.is_local:
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Local account login required."})
                return
            data = self._parse_post_json(handler, raw_body)
            proj_name = str(data.get("project_name") or "").strip()
            ok, detail = self.switch_active_project(proj_name, require_permission_setting=False)
            if not ok:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": detail})
                return
            self._send_json(handler, HTTPStatus.OK, {"ok": True, "project_name": detail})
            return

        if path == "/api/projects/rename":
            principal = self._authenticate_request(handler, query)
            if principal is None:
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Authentication required"})
                return
            if not principal.is_local:
                self._send_json(handler, HTTPStatus.FORBIDDEN, {"ok": False, "error": "Local account login required."})
                return
            if self.audio_engine.is_recording or self.audio_engine.is_record_paused:
                self._send_json(
                    handler,
                    HTTPStatus.CONFLICT,
                    {"ok": False, "error": "Cannot rename projects while recording is in progress."},
                )
                return
            data = self._parse_post_json(handler, raw_body)
            old_name = str(data.get("old_name") or "").strip()
            new_name = str(data.get("new_name") or "").strip()
            was_active = sanitize_project_name(self.config_manager.settings.project_name) == old_name
            ok, detail = self.config_manager.rename_project_folder(old_name, new_name)
            if not ok:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": detail})
                return
            if was_active and self.on_project_name_changed is not None:
                try:
                    self.on_project_name_changed(detail)
                except Exception as exc:
                    logger.warning("on_project_name_changed callback failed: %s", exc)
            self.broadcast_state_snapshot()
            self._control_server.sync_state()
            self._send_json(handler, HTTPStatus.OK, {"ok": True, "project_name": detail})
            return

        if path == "/api/script":
            principal = self._authenticate_request(handler, query)
            if principal is None:
                self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Authentication required"})
                return
            data = self._parse_post_json(handler, raw_body)
            active_clean = sanitize_project_name(self.config_manager.settings.project_name)
            requested_proj = str(data.get("project_name") or "").strip()
            if requested_proj:
                if not principal.is_local and sanitize_project_name(requested_proj) != active_clean:
                    self._send_json(
                        handler,
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": "Session guests can only edit the active project script."},
                    )
                    return
                ok_name, target_proj = self.config_manager.validate_new_project_name(requested_proj)
                if not ok_name:
                    self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": target_proj})
                    return
            else:
                target_proj = active_clean

            raw_html = str(data.get("html") or "")
            sanitized = sanitize_script_html(raw_html)
            ok, msg, _saved_path, mtime = self.config_manager.save_project_script(
                sanitized, project_name=target_proj
            )
            if not ok:
                self._send_json(handler, HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": msg})
                return
            if self.on_script_updated is not None:
                try:
                    self.on_script_updated(target_proj, sanitized)
                except Exception as exc:
                    logger.warning("on_script_updated callback failed: %s", exc)
            self.broadcast_script_update(target_proj, sanitized, mtime=mtime)
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "project_name": target_proj,
                    "html": sanitized,
                    "mtime": mtime,
                    "message": msg,
                },
            )
            return

        if path == "/api/admin/settings/audio":
            if self._require_admin(handler, query) is None:
                return
            if self.audio_engine.is_recording or self.audio_engine.is_record_paused:
                self._send_json(
                    handler,
                    HTTPStatus.CONFLICT,
                    {"ok": False, "error": "Cannot change audio or recording settings while recording is in progress."},
                )
                return
            data = self._parse_post_json(handler, raw_body)
            s = self.config_manager.settings
            try:
                if "input_device" in data:
                    s.input_device = str(data.get("input_device") or "").strip()
                if "output_device" in data:
                    out_dev = str(data.get("output_device") or "same").strip()
                    s.output_device = out_dev or "same"
                if "bit_depth" in data:
                    bd = int(data["bit_depth"])
                    if bd not in (16, 24, 32):
                        raise ValueError("Bit depth must be 16, 24, or 32.")
                    s.bit_depth = bd
                if "sample_rate" in data:
                    sr = int(data["sample_rate"])
                    if not (8000 <= sr <= 384000):
                        raise ValueError("Sample rate must be between 8000 and 384000 Hz.")
                    s.sample_rate = sr
                if "studio_mode" in data:
                    s.studio_mode = bool(data["studio_mode"])
                if s.studio_mode:
                    s.channels = 2
                elif "channels" in data:
                    ch = int(data["channels"])
                    s.channels = 2 if ch >= 2 else 1
                if "input_channel" in data:
                    in_ch = int(data["input_channel"])
                    if not (0 <= in_ch <= 63):
                        raise ValueError("Input channel out of range.")
                    s.input_channel = in_ch
                if "talkback_tone_hz" in data:
                    hz = float(data["talkback_tone_hz"])
                    if not (100.0 <= hz <= 4000.0):
                        raise ValueError("Talkback tone frequency must be between 100 and 4000 Hz.")
                    s.talkback_tone_hz = hz
                if "talkback_tone_duration_sec" in data:
                    pdur = float(data["talkback_tone_duration_sec"])
                    if not (0.0 <= pdur <= 5.0):
                        raise ValueError("Press tone duration must be between 0 and 5 seconds.")
                    s.talkback_tone_duration_sec = pdur
                if "talkback_release_tone_duration_sec" in data:
                    rdur = float(data["talkback_release_tone_duration_sec"])
                    if not (0.0 <= rdur <= 5.0):
                        raise ValueError("Release tone duration must be between 0 and 5 seconds.")
                    s.talkback_release_tone_duration_sec = rdur
                if "mute_auto_pause_timeout_sec" in data:
                    mp = float(data["mute_auto_pause_timeout_sec"])
                    if not (0.0 <= mp <= 3600.0):
                        raise ValueError("Muted mic auto-pause timeout must be between 0 and 3600 seconds.")
                    s.mute_auto_pause_timeout_sec = mp
                if "auto_pause_session_timeout_sec" in data:
                    ap = float(data["auto_pause_session_timeout_sec"])
                    if not (0.0 <= ap <= 86400.0):
                        raise ValueError("Session auto-stop timeout must be between 0 and 86400 seconds.")
                    s.auto_pause_session_timeout_sec = ap
                if "on_screen_keyboard" in data:
                    s.on_screen_keyboard = bool(data["on_screen_keyboard"])
                if "clock_time_format" in data:
                    ctf = str(data["clock_time_format"] or "12h").strip().lower()
                    if ctf not in ("12h", "24h"):
                        raise ValueError("Clock time format must be '12h' or '24h'.")
                    s.clock_time_format = ctf
                if "clock_date_format" in data:
                    cdf = str(data["clock_date_format"] or "YYYY-MM-DD").strip()
                    valid_dfmts = {k for k, _ in CLOCK_DATE_FORMAT_OPTIONS}
                    if cdf not in valid_dfmts:
                        raise ValueError("Unsupported clock date format.")
                    s.clock_date_format = cdf
            except (TypeError, ValueError) as exc:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if s.input_device:
                s.known_device_defaults[s.input_device] = {
                    "bit_depth": int(s.bit_depth),
                    "sample_rate": int(s.sample_rate),
                }
            self.config_manager.save(commit_lbu=True)
            self._notify_settings_changed()
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "message": "Audio and recording settings saved and applied.",
                    "storage": self._build_storage_dict(),
                },
            )
            return

        if path == "/api/admin/settings/prompter":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            s = self.config_manager.settings
            try:
                if "prompter_font_size" in data:
                    fs = int(data["prompter_font_size"])
                    s.prompter_font_size = max(MIN_PROMPTER_FONT_SIZE, min(MAX_PROMPTER_FONT_SIZE, fs))
                if "prompter_scroll_mode" in data:
                    sm = str(data["prompter_scroll_mode"] or "direct").strip().lower()
                    if sm not in ("direct", "autoscroll"):
                        raise ValueError("Scroll mode must be 'direct' or 'autoscroll'.")
                    s.prompter_scroll_mode = sm
                if "prompter_autoscroll_speed" in data:
                    spd = float(data["prompter_autoscroll_speed"])
                    s.prompter_autoscroll_speed = max(
                        float(MIN_AUTOSCROLL_SPEED),
                        min(float(MAX_AUTOSCROLL_SPEED), spd),
                    )
            except (TypeError, ValueError) as exc:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            self.config_manager.save(commit_lbu=True)
            self._notify_settings_changed()
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "message": "Prompter settings saved.",
                },
            )
            return

        if path == "/api/admin/settings/webhooks":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            base_cfg = WebhookConfig.from_settings(self.config_manager.settings)
            cfg = WebhookConfig.from_dict(data, base=base_cfg)
            ok, err = cfg.validate(require_url_if_enabled=True)
            if not ok:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": err})
                return
            cfg.apply_to_settings(self.config_manager.settings)
            self.config_manager.save(commit_lbu=True)
            self.webhook_manager.reload_from_settings()
            self._notify_settings_changed()
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "message": "Webhook automation settings saved.",
                    "webhooks": self._build_webhooks_summary_dict(),
                },
            )
            return

        if path == "/api/admin/settings/webhooks/test":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            event = str(data.get("event") or "recording_started").strip()
            if event not in VALID_WEBHOOK_EVENTS:
                self._send_json(
                    handler,
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": f"Unsupported webhook event '{event}'."},
                )
                return
            base_cfg = WebhookConfig.from_settings(self.config_manager.settings)
            cfg = WebhookConfig.from_dict(data, base=base_cfg)
            ok_cfg, cfg_err = cfg.validate(require_url_if_enabled=False)
            if not ok_cfg:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": cfg_err})
                return
            # Cap interactive web test timeout so requests never stall
            cfg.timeout_sec = max(1.0, min(10.0, float(cfg.timeout_sec or 5.0)))
            result = self.webhook_manager.test_webhook(
                event=event,
                config_override=cfg,
                project_name=str(self.config_manager.settings.project_name or "Session"),
            )
            self._send_json(
                handler,
                HTTPStatus.OK if result.ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": bool(result.ok),
                    "message": result.format_summary() if result.ok else "",
                    "error": "" if result.ok else result.format_summary(),
                    "delivery": result.to_dict(),
                },
            )
            return

        if path == "/api/admin/samba/add":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            uname = str(data.get("username") or "").strip()
            pw = str(data.get("password") or "")
            ok, msg = self.samba_manager.add_user(uname, pw)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "users": self.samba_manager.list_users(),
                },
            )
            return

        if path == "/api/admin/samba/password":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            uname = str(data.get("username") or "").strip()
            pw = str(data.get("password") or "")
            ok, msg = self.samba_manager.change_password(uname, pw)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "users": self.samba_manager.list_users(),
                },
            )
            return

        if path == "/api/admin/samba/remove":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            uname = str(data.get("username") or "").strip()
            ok, msg = self.samba_manager.remove_user(uname)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "users": self.samba_manager.list_users(),
                },
            )
            return

        if path == "/api/admin/remote/settings":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            s = self.config_manager.settings
            port_changed = False
            new_port = int(self.port)
            try:
                if "send_talent_mic" in data:
                    val = bool(data["send_talent_mic"])
                    self.audio_engine.set_talent_mic_send_enabled(val)
                    s.remote_producer_send_talent_mic = val
                if "allow_project_rename" in data:
                    s.remote_producer_allow_project_rename = bool(data["allow_project_rename"])
                if "allow_guest_downloads" in data:
                    s.remote_producer_allow_guest_downloads = bool(data["allow_guest_downloads"])
                if "max_login_attempts" in data:
                    ma = int(data["max_login_attempts"])
                    if not (1 <= ma <= 20):
                        raise ValueError("Max login attempts must be between 1 and 20.")
                    s.remote_producer_max_login_attempts = ma
                if "ban_minutes" in data:
                    bm = int(data["ban_minutes"])
                    if not (1 <= bm <= 1440):
                        raise ValueError("Ban duration must be between 1 and 1440 minutes.")
                    s.remote_producer_ban_duration_sec = bm * 60
                elif "ban_duration_sec" in data:
                    bs = int(data["ban_duration_sec"])
                    if not (60 <= bs <= 86400):
                        raise ValueError("Ban duration must be between 60 and 86400 seconds.")
                    s.remote_producer_ban_duration_sec = bs
                if "trusted_proxies" in data:
                    s.remote_producer_trusted_proxies = str(data["trusted_proxies"] or "").strip()
                if "port" in data:
                    req_port = int(data["port"])
                    if not (1024 <= req_port <= 65535):
                        raise ValueError("Server port must be between 1024 and 65535.")
                    if req_port != int(s.remote_producer_port or 8443):
                        s.remote_producer_port = req_port
                        port_changed = True
                        new_port = req_port
            except (TypeError, ValueError) as exc:
                self._send_json(handler, HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            self.config_manager.save(commit_lbu=True)
            self.reload_security_settings()
            self._notify_settings_changed()
            msg = "Remote Producer privacy and security settings saved."
            if port_changed:
                msg = f"Settings saved. HTTPS server restarting on port {new_port}..."
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "message": msg,
                    "port_changed": port_changed,
                    "port": new_port,
                },
            )
            if port_changed:
                self._schedule_port_restart(new_port)
            return

        if path == "/api/admin/remote/rotate":
            if self._require_admin(handler, query) is None:
                return
            self.rotate_session()
            info = self.get_session_info()
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "message": f"Session rotated to {info['session_id']}. Prior guest tokens revoked.",
                    "session_id": info["session_id"],
                    "session_passcode": info["session_passcode"],
                    "session_url": info["session_url"],
                    "login_url": info["login_url"],
                },
            )
            return

        if path == "/api/admin/remote/unban":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            target_ip = str(data.get("ip") or "").strip() or None
            cleared = self.clear_login_bans(target_ip)
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": True,
                    "cleared": int(cleared),
                    "message": f"Cleared {cleared} active Fail2Ban IP lockout(s)." if cleared else "No active IP lockouts to clear.",
                    "banned_ips": self.rate_limiter.get_banned_summary(),
                },
            )
            return

        if path == "/api/admin/ssl/import":
            if self._require_admin(handler, query) is None:
                return
            ok, msg = self.ssl_manager.import_from_drop_dir()
            if ok:
                self.config_manager.settings.ssl_cert_path = ""
                self.config_manager.settings.ssl_key_path = ""
                self.config_manager.save(commit_lbu=True)
                self._cert_info = self.ssl_manager.get_certificate_info(None, None)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "ssl": self._build_ssl_summary_dict(),
                },
            )
            if ok:
                self._schedule_ssl_reload()
            return

        if path == "/api/admin/ssl/regenerate":
            if self._require_admin(handler, query) is None:
                return
            ok, msg = self.ssl_manager.ensure_certificates(force_regenerate=True)
            if ok:
                self.config_manager.settings.ssl_cert_path = ""
                self.config_manager.settings.ssl_key_path = ""
                self.config_manager.save(commit_lbu=True)
                self._cert_info = self.ssl_manager.get_certificate_info(None, None)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "ssl": self._build_ssl_summary_dict(),
                },
            )
            if ok:
                self._schedule_ssl_reload()
            return

        if path == "/api/admin/ssl/custom":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            cpath = str(data.get("cert_path") or "").strip()
            kpath = str(data.get("key_path") or "").strip()
            if not cpath or not kpath:
                self._send_json(
                    handler,
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Enter both a certificate path and private key path."},
                )
                return
            ok, msg = self.ssl_manager.install_custom_certificate(Path(cpath), Path(kpath))
            if ok:
                self.config_manager.settings.ssl_cert_path = ""
                self.config_manager.settings.ssl_key_path = ""
                self.config_manager.save(commit_lbu=True)
                self._cert_info = self.ssl_manager.get_certificate_info(None, None)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "ssl": self._build_ssl_summary_dict(),
                },
            )
            if ok:
                self._schedule_ssl_reload()
            return

        if path == "/api/admin/web-users/add":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            uname = str(data.get("username") or "").strip()
            pw = str(data.get("password") or "")
            role = str(data.get("role") or "admin").strip().lower()
            can_dl_raw = data.get("can_download_files")
            can_dl = None if can_dl_raw is None else bool(can_dl_raw)
            ok, msg = self.web_user_manager.add_user(
                uname, pw, role=role, can_download_files=can_dl
            )
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "users": self.web_user_manager.list_users(),
                },
            )
            return

        if path == "/api/admin/web-users/permissions":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            uname = str(data.get("username") or "").strip()
            role_raw = data.get("role")
            new_role: Optional[str] = None
            if role_raw is not None and str(role_raw).strip() != "":
                new_role = "admin" if str(role_raw).strip().lower() != "producer" else "producer"
            can_dl_raw = data.get("can_download_files")
            can_dl = None if can_dl_raw is None else bool(can_dl_raw)

            existing = self.web_user_manager.get_user(uname)
            if (
                existing is not None
                and existing.role == "admin"
                and new_role == "producer"
            ):
                admin_count = sum(
                    1 for u in self.web_user_manager.list_users() if u.get("role") == "admin"
                )
                if admin_count <= 1:
                    self._send_json(
                        handler,
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "Cannot demote the last remaining administrator account."},
                    )
                    return

            ok, msg = self.web_user_manager.update_user_permissions(
                uname,
                role=new_role,
                can_download_files=can_dl,
            )
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "users": self.web_user_manager.list_users(),
                },
            )
            return

        if path == "/api/admin/web-users/password":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            uname = str(data.get("username") or "").strip()
            pw = str(data.get("password") or "")
            ok, msg = self.web_user_manager.change_password(uname, pw)
            if ok:
                self._disconnect_local_user_clients(uname)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "users": self.web_user_manager.list_users(),
                },
            )
            return

        if path == "/api/admin/web-users/remove":
            principal = self._require_admin(handler, query)
            if principal is None:
                return
            data = self._parse_post_json(handler, raw_body)
            uname = str(data.get("username") or "").strip()
            existing = self.web_user_manager.get_user(uname)
            if existing is not None and existing.role == "admin":
                admin_count = sum(1 for u in self.web_user_manager.list_users() if u.get("role") == "admin")
                if admin_count <= 1:
                    self._send_json(
                        handler,
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "Cannot remove the last remaining administrator account."},
                    )
                    return
            ok, msg = self.web_user_manager.remove_user(uname)
            if ok:
                self._disconnect_local_user_clients(uname)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "users": self.web_user_manager.list_users(),
                },
            )
            return

        if path == "/api/admin/system/update/config":
            if self._require_admin(handler, query) is None:
                return
            data = self._parse_post_json(handler, raw_body)
            repo_path = str(data.get("repo_path") or "")
            ok, msg, _resolved = self.system_updater.set_repo_path(repo_path)
            self._send_json(
                handler,
                HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "system_update": self.system_updater.get_status(),
                },
            )
            return

        if path == "/api/admin/system/update/check":
            if self._require_admin(handler, query) is None:
                return
            su = self.system_updater.check_for_updates()
            chk = (su.get("repo") or {}).get("last_check") or {}
            self._send_json(
                handler,
                HTTPStatus.OK,
                {
                    "ok": bool(chk.get("ok", False)),
                    "message": str(chk.get("message") or ""),
                    "error": str(chk.get("error") or ""),
                    "system_update": su,
                },
            )
            return

        if path == "/api/admin/system/update/run":
            if self._require_admin(handler, query) is None:
                return
            is_rec = bool(self.audio_engine.is_recording or self.audio_engine.is_record_paused)
            ok, msg, code, su = self.system_updater.start_update(is_recording=is_rec)
            self._send_json(
                handler,
                HTTPStatus(code),
                {
                    "ok": ok,
                    "message": msg if ok else "",
                    "error": "" if ok else msg,
                    "system_update": su,
                },
            )
            return

        self._send_json(handler, HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def _send_json(
        self,
        handler: BaseHTTPRequestHandler,
        status: HTTPStatus,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        raw = json.dumps(payload).encode("utf-8")
        handler.send_response(status)
        self._set_security_headers(handler, "application/json; charset=utf-8", extra_headers=extra_headers)
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)

    # ------------------------------------------------------------------
    # RFC 6455 WebSocket Upgrade & Full-Duplex Session Loop
    # ------------------------------------------------------------------
    def _handle_websocket_upgrade(
        self, handler: BaseHTTPRequestHandler, query: Dict[str, List[str]]
    ) -> None:
        if not self._is_same_origin_request(handler):
            self._send_json(handler, HTTPStatus.FORBIDDEN, {"error": "Cross-origin WebSocket connection rejected"})
            return

        client_ip = self._resolve_client_ip(handler)
        allowed, retry_after = self.rate_limiter.check_allowed(client_ip)
        if not allowed:
            self._send_rate_limited(handler, retry_after)
            return

        principal = self._authenticate_request(handler, query)
        if principal is None:
            self._send_json(handler, HTTPStatus.UNAUTHORIZED, {"error": "Session authentication required"})
            return

        if self.connected_client_count >= MAX_WS_CLIENTS:
            self._send_json(handler, HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Maximum concurrent producer connections reached"})
            return

        ws_key = handler.headers.get("Sec-WebSocket-Key", "").strip()
        upgrade = handler.headers.get("Upgrade", "").lower()
        if not ws_key or "websocket" not in upgrade:
            self._send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "Expected WebSocket upgrade"})
            return

        accept_raw = hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()
        accept_key = base64.b64encode(accept_raw).decode("ascii")

        handler.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
        handler.send_header("Upgrade", "websocket")
        handler.send_header("Connection", "Upgrade")
        handler.send_header("Sec-WebSocket-Accept", accept_key)
        handler.end_headers()

        sock = handler.connection
        sock.settimeout(1.0)
        ws_conn = WebSocketConnection(
            sock,
            handler.client_address,
            self.session.session_id,
            auth_kind=principal.kind,
            username=principal.username,
        )

        with self._clients_lock:
            self._clients[ws_conn.client_id] = ws_conn

        self._control_server.sync_state()
        logger.info(
            "Remote producer connected (%s, client=%s, auth=%s)",
            client_ip,
            ws_conn.client_id,
            principal.kind,
        )

        try:
            # Send initial state snapshot immediately
            ws_conn.send_text(json.dumps(self.build_status_snapshot()))

            while self._running.is_set() and not ws_conn.closed:
                # Verify temporary session was not rotated (standing local accounts persist)
                if ws_conn.auth_kind != "local" and ws_conn.session_id != self.session.session_id:
                    ws_conn.send_text(json.dumps({"type": "session_revoked"}))
                    break

                frame = read_ws_frame(
                    sock,
                    max_payload=131072,
                    require_mask=True,
                    max_idle_seconds=WS_IDLE_TIMEOUT_SEC,
                )
                if frame is None:
                    break
                opcode, payload = frame

                if opcode == 0x8:  # Close
                    break
                elif opcode == 0x9:  # Ping
                    ws_conn.send_pong(payload)
                elif opcode == 0x1:  # Text JSON message
                    self._handle_ws_json(ws_conn, payload)
                elif opcode == 0x2:  # Binary audio frame from producer
                    self._handle_ws_binary(ws_conn, payload)
        except Exception as exc:
            logger.debug("WebSocket session ended (%s): %s", ws_conn.client_id, exc)
        finally:
            with self._clients_lock:
                self._clients.pop(ws_conn.client_id, None)
            ws_conn.close()
            self._recompute_remote_talkback_state()
            self._control_server.sync_state()
            logger.info("Remote producer disconnected (client=%s)", ws_conn.client_id)

    def _handle_ws_json(self, ws_conn: WebSocketConnection, payload: bytes) -> None:
        try:
            msg = json.loads(payload.decode("utf-8"))
        except Exception:
            return
        mtype = msg.get("type")

        if mtype == "mic_state":
            ws_conn.mic_send_enabled = bool(msg.get("send_enabled", False))
            ws_conn.cough_muted = bool(msg.get("cough_muted", False))
            if not ws_conn.mic_send_enabled or ws_conn.cough_muted:
                ws_conn.talkback_active = False
                ws_conn.talkback_latched = False
            self._recompute_remote_talkback_state()
            ws_conn.send_text(json.dumps(self.build_status_snapshot()))

        elif mtype == "talkback":
            requested = bool(msg.get("active", False))
            # Only allow talkback when the producer's Mic Send switch is armed and not cough-muted
            if requested and ws_conn.mic_send_enabled and not ws_conn.cough_muted:
                ws_conn.talkback_active = True
                if self.audio_engine.is_recording:
                    ws_conn.talkback_latched = False
                else:
                    ws_conn.talkback_latched = bool(msg.get("latched", True))
            else:
                ws_conn.talkback_active = False
                ws_conn.talkback_latched = False
            self._recompute_remote_talkback_state()
            ws_conn.send_text(json.dumps(self.build_status_snapshot()))

        elif mtype == "listen_state":
            ws_conn.listen_enabled = bool(msg.get("enabled", True))

        elif mtype == "set_project_name":
            ok, detail = self.update_project_name(str(msg.get("project_name", "")))
            ws_conn.send_text(
                json.dumps(
                    {
                        "type": "project_rename_result",
                        "ok": ok,
                        "project_name": detail if ok else (self.config_manager.settings.project_name or "Session"),
                        "error": "" if ok else detail,
                    }
                )
            )

        elif mtype == "ping":
            ws_conn.send_text(json.dumps({"type": "pong", "ts": msg.get("ts", 0)}))

    def _handle_ws_binary(self, ws_conn: WebSocketConnection, payload: bytes) -> None:
        """
        Handle incoming binary PCM frame from remote producer mic:
        Header: [0x02, flags, sample_rate_div100_le16] + Int16LE mono samples.
        """
        if len(payload) <= 4:
            return
        if not (ws_conn.mic_send_enabled and not ws_conn.cough_muted and ws_conn.talkback_active):
            return
        frame_type, _flags, sr_div100 = struct.unpack("<BBH", payload[:4])
        if frame_type != FRAME_PRODUCER_AUDIO:
            return
        in_sr = max(8000, min(96000, int(sr_div100) * 100))
        pcm_bytes = payload[4:]
        n_samples = len(pcm_bytes) // 2
        if n_samples <= 0:
            return
        pcm_int16 = np.frombuffer(pcm_bytes[: n_samples * 2], dtype="<i2")
        float_samples = pcm_int16.astype(np.float32) / 32768.0
        self.audio_engine.push_remote_talkback_audio(float_samples, in_sr)

    # ------------------------------------------------------------------
    # Stripped-Down Producer Console Single-Page HTML
    # ------------------------------------------------------------------
    def _render_producer_html(
        self,
        csp_nonce: str,
        authenticated: bool,
        auth_kind: str = "",
        auth_user: str = "",
        auth_role: str = "",
        can_download_files: bool = False,
        prefill_session: str = "",
        prefill_token: str = "",
        initial_error: str = "",
        initial_retry_after: int = 0,
    ) -> str:
        session_id = self.session.session_id
        project_name = self.config_manager.settings.project_name or "Session"
        active_project_folder = sanitize_project_name(project_name)
        auth_str = "true" if authenticated else "false"
        can_download_str = "true" if (authenticated and can_download_files) else "false"
        has_local_users_str = "true" if self.web_user_manager.has_users() else "false"
        safe_prefill = html_escape(prefill_token)
        safe_prefill_session = html_escape(prefill_session) if (not authenticated and prefill_session) else ""
        safe_hdr_session = html_escape(session_id) if authenticated else "Auth Required"
        safe_hdr_project = html_escape(project_name) if authenticated else "--"
        safe_js_project = json.dumps(project_name if authenticated else "").replace("</", "<\\/")
        safe_js_active_project_folder = json.dumps(active_project_folder if authenticated else "").replace("</", "<\\/")
        safe_js_auth_kind = json.dumps(auth_kind if authenticated else "").replace("</", "<\\/")
        safe_js_auth_user = json.dumps(auth_user if authenticated else "").replace("</", "<\\/")
        safe_js_auth_role = json.dumps(auth_role if authenticated else "").replace("</", "<\\/")
        safe_js_initial_error = json.dumps(initial_error or "").replace("</", "<\\/")
        safe_js_retry_after = max(0, int(initial_retry_after or 0))

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#111418">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="icon" href="/favicon.ico" sizes="32x32">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<title>Alpine Recording Station — Remote Producer Console</title>
<style>
:root {{
  color-scheme: dark;
  --brand-color: #58A6FF;
  --accent-rec: #DA3633;
  --accent-pause: #D29922;
  --accent-talkback: #D29922;
  --accent-ok: #2EA043;
  --bg-main: #111418;
  --bg-card: #161B22;
  --bg-deck: #0D1014;
  --border-subtle: #262C36;
  --text-primary: #E6EDF3;
  --text-secondary: #8B949E;
  --text-muted: #6E7681;
  --scrollbar-thumb: #6E7B8B;
  --scrollbar-track: #0D1014;
  accent-color: var(--brand-color);
  scrollbar-width: auto;
  scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
}}
.rte-editor,
.table-wrapper.files-table-wrapper,
.user-list,
.update-log-box {{
  scrollbar-width: auto;
  scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  scrollbar-gutter: stable;
}}
@media (prefers-contrast: more) {{
  :root,
  .rte-editor,
  .table-wrapper.files-table-wrapper,
  .user-list,
  .update-log-box {{
    --scrollbar-thumb: #F0F6FC;
    --scrollbar-track: #090C10;
  }}
}}
@supports not (scrollbar-color: auto) {{
  :root,
  .rte-editor,
  .table-wrapper.files-table-wrapper,
  .user-list,
  .update-log-box {{
    scrollbar-width: auto;
  }}
  :root::-webkit-scrollbar,
  .rte-editor::-webkit-scrollbar,
  .table-wrapper.files-table-wrapper::-webkit-scrollbar,
  .user-list::-webkit-scrollbar,
  .update-log-box::-webkit-scrollbar {{
    width: 22px;
    height: 22px;
  }}
  @media (pointer: coarse) {{
    :root::-webkit-scrollbar,
    .rte-editor::-webkit-scrollbar,
    .table-wrapper.files-table-wrapper::-webkit-scrollbar,
    .user-list::-webkit-scrollbar,
    .update-log-box::-webkit-scrollbar {{
      width: 28px;
      height: 28px;
    }}
  }}
  :root::-webkit-scrollbar-track,
  .rte-editor::-webkit-scrollbar-track,
  .table-wrapper.files-table-wrapper::-webkit-scrollbar-track,
  .user-list::-webkit-scrollbar-track,
  .update-log-box::-webkit-scrollbar-track {{
    background: var(--scrollbar-track);
  }}
  :root::-webkit-scrollbar-thumb,
  .rte-editor::-webkit-scrollbar-thumb,
  .table-wrapper.files-table-wrapper::-webkit-scrollbar-thumb,
  .user-list::-webkit-scrollbar-thumb,
  .update-log-box::-webkit-scrollbar-thumb {{
    background: var(--scrollbar-thumb);
    border-radius: 10px;
    border: 3px solid var(--scrollbar-track);
    min-height: 48px;
  }}
  :root::-webkit-scrollbar-thumb:hover,
  .rte-editor::-webkit-scrollbar-thumb:hover,
  .table-wrapper.files-table-wrapper::-webkit-scrollbar-thumb:hover,
  .user-list::-webkit-scrollbar-thumb:hover,
  .update-log-box::-webkit-scrollbar-thumb:hover {{
    background: #8B9BB0;
  }}
  :root::-webkit-scrollbar-thumb:active,
  .rte-editor::-webkit-scrollbar-thumb:active,
  .table-wrapper.files-table-wrapper::-webkit-scrollbar-thumb:active,
  .user-list::-webkit-scrollbar-thumb:active,
  .update-log-box::-webkit-scrollbar-thumb:active {{
    background: var(--brand-color);
  }}
}}
* {{
  box-sizing: border-box;
}}
body {{
  margin: 0;
  padding: 0;
  background-color: var(--bg-main);
  color: var(--text-primary);
  font-family: "DejaVu Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}}
.visually-hidden {{
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
  border: 0;
}}
/* Top Header Bar */
.top-bar {{
  background: var(--bg-card);
  border-bottom: 1px solid var(--border-subtle);
  padding: 12px 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}}
.brand-group {{
  display: flex;
  align-items: center;
  gap: 12px;
}}
.brand-title {{
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.4px;
  color: #F0F6FC;
}}
.role-pill {{
  background: #1B2738;
  border: 1px solid #388BFD;
  color: #79C0FF;
  font-size: 11px;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 999px;
  letter-spacing: 0.6px;
}}
.header-meta {{
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}}
.badge {{
  background: #21262D;
  border: 1px solid #30363D;
  color: #C9D1D9;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 11px;
  border-radius: 6px;
}}
.badge-conn-ok {{
  background: #0F2D1E;
  border-color: #2EA043;
  color: #7EE787;
}}
.badge-conn-warn {{
  background: #341A04;
  border-color: #D29922;
  color: #F2CC60;
}}
.btn-subtle {{
  background: #21262D;
  border: 1px solid #30363D;
  color: #C9D1D9;
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}}
.btn-subtle:hover {{
  background: #292E36;
  border-color: #58A6FF;
}}
.btn-subtle:disabled {{
  opacity: 0.45;
  cursor: not-allowed;
}}
.project-edit-bar {{
  background: var(--bg-card);
  border: 1px solid #388BFD;
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 14px;
  display: none;
  flex-direction: column;
  gap: 8px;
}}
.project-edit-row {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}}
.project-edit-row label {{
  font-size: 12px;
  font-weight: 700;
  color: #C9D1D9;
  letter-spacing: 0.4px;
}}
.project-edit-row .text-input {{
  flex: 1 1 220px;
  padding: 8px 10px;
  font-size: 14px;
}}
.btn-save-inline {{
  background: #1F6FEB;
  border: 1px solid #388BFD;
  color: #FFFFFF;
  border-radius: 6px;
  padding: 8px 14px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
}}
.btn-save-inline:disabled {{
  opacity: 0.45;
  cursor: not-allowed;
}}
.project-edit-feedback {{
  font-size: 12px;
  color: #FFA198;
  display: none;
}}
/* Main Container */
.main-wrap {{
  max-width: 980px;
  width: 100%;
  margin: 0 auto;
  padding: 18px 20px 28px;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 16px;
}}
/* Login View */
.login-card {{
  max-width: 440px;
  width: 100%;
  margin: 48px auto;
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 26px 28px;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}}
.login-card h1 {{
  margin: 0 0 6px;
  font-size: 19px;
  color: #F0F6FC;
}}
.login-card p {{
  margin: 0 0 18px;
  font-size: 13px;
  color: var(--text-secondary);
  line-height: 1.45;
}}
.form-field {{
  margin-bottom: 16px;
}}
.form-field label {{
  display: block;
  font-size: 12px;
  font-weight: 700;
  color: #C9D1D9;
  margin-bottom: 6px;
  letter-spacing: 0.4px;
}}
.input-row {{
  display: flex;
  gap: 8px;
}}
.text-input {{
  width: 100%;
  background: var(--bg-deck);
  border: 1px solid #30363D;
  border-radius: 8px;
  padding: 10px 12px;
  color: var(--text-primary);
  font-size: 15px;
  font-family: "DejaVu Sans Mono", monospace;
}}
.text-input:focus {{
  outline: 2px solid var(--brand-color);
  border-color: transparent;
}}
.btn-primary {{
  width: 100%;
  background: #1F6FEB;
  border: 1px solid #388BFD;
  color: #FFFFFF;
  border-radius: 8px;
  padding: 12px 16px;
  font-size: 14px;
  font-weight: 700;
  cursor: pointer;
}}
.btn-primary:hover {{
  background: #388BFD;
}}
.btn-primary:disabled {{
  background: #21262D;
  border-color: #30363D;
  color: #8B949E;
  cursor: not-allowed;
}}
.login-error {{
  background: #3D1114;
  border: 1px solid #F85149;
  color: #FFA198;
  padding: 10px 12px;
  border-radius: 8px;
  font-size: 13px;
  margin-bottom: 14px;
  display: none;
}}
/* Studio Deck Card */
.studio-deck {{
  background: var(--bg-deck);
  border: 2px solid var(--border-subtle);
  border-radius: 12px;
  padding: 18px 22px;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}}
.studio-deck.deck-recording {{
  background: #1A0F12;
  border-color: var(--accent-rec);
}}
.studio-deck.deck-paused {{
  background: #1B160D;
  border-color: var(--accent-pause);
}}
.studio-deck.deck-talkback {{
  background: #1E170B;
  border-color: var(--accent-talkback);
}}
.studio-deck.deck-playing {{
  background: #0E1B2B;
  border-color: var(--brand-color);
}}
.deck-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}}
.state-banner {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 14px;
  border-radius: 6px;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.7px;
  background: #161B22;
  border: 1px solid #30363D;
  color: #8B949E;
}}
.state-banner.banner-rec {{
  background: #3D1114;
  border-color: #F85149;
  color: #FFA198;
}}
.state-banner.banner-paused {{
  background: #341A04;
  border-color: #D29922;
  color: #F2CC60;
}}
.state-banner.banner-talkback {{
  background: #3B2300;
  border-color: #F0883E;
  color: #FFDF5D;
}}
.state-banner.banner-playing {{
  background: #0D2744;
  border-color: #58A6FF;
  color: #79C0FF;
}}
.timer-display {{
  font-family: "DejaVu Sans Mono", "Consolas", monospace;
  font-size: 44px;
  font-weight: 700;
  letter-spacing: 2px;
  color: #8B949E;
}}
.timer-display.timer-rec {{
  color: #FF7B72;
}}
.timer-display.timer-paused {{
  color: #F2CC60;
}}
.timer-display.timer-playing {{
  color: #79C0FF;
}}
.deck-sub-row {{
  margin-top: 8px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--text-secondary);
}}
/* VU Meter Card */
.card {{
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 16px 18px;
}}
.card-header {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
  gap: 10px;
  flex-wrap: wrap;
}}
.card-title {{
  font-size: 11px;
  font-weight: 700;
  color: var(--text-secondary);
  letter-spacing: 1px;
  text-transform: uppercase;
}}
.vu-readout {{
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 12px;
  font-weight: 700;
  color: #C9D1D9;
}}
.vu-canvas {{
  width: 100%;
  height: 92px;
  display: block;
  background: #0D1014;
  border-radius: 6px;
  border: 1px solid #21262D;
}}
/* Controls Grid */
.controls-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 16px;
}}
.control-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-top: 10px;
}}
/* Brand-Consistent Toggle & Checkbox Styling + Fallbacks */
.switch-label {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  user-select: none;
}}
.switch-input {{
  accent-color: var(--brand-color);
  width: 18px;
  height: 18px;
  cursor: pointer;
}}
@supports not (accent-color: var(--brand-color)) {{
  .switch-label input[type="checkbox"] + span::before {{
    content: "";
    display: inline-block;
    width: 16px;
    height: 16px;
    border: 2px solid #58A6FF;
    border-radius: 4px;
    margin-right: 8px;
    vertical-align: middle;
  }}
  .switch-label input[type="checkbox"]:checked + span::after {{
    content: "✓";
    color: #58A6FF;
    font-weight: 700;
    margin-left: -18px;
    margin-right: 6px;
  }}
}}
/* Range Slider with Brand Progress */
input[type="range"].brand-slider {{
  accent-color: var(--brand-color);
  width: 100%;
  cursor: pointer;
  --progress: 85%;
}}
@supports not (accent-color: var(--brand-color)) {{
  input[type="range"].brand-slider {{
    -webkit-appearance: none;
    appearance: none;
    height: 6px;
    border-radius: 4px;
    background: linear-gradient(to right, var(--brand-color) var(--progress), #30363D var(--progress));
  }}
}}
/* Talkback Button */
.btn-talkback {{
  width: 100%;
  min-height: 64px;
  height: 64px;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 0 18px;
  border-radius: 10px;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.6px;
  cursor: pointer;
  border: 2px solid #9E6A03;
  background: #261A05;
  color: #F2CC60;
  user-select: none;
  touch-action: none;
  transition: background-color 0.1s ease, border-color 0.1s ease, color 0.1s ease;
}}
.btn-talkback:disabled {{
  background: #161B22;
  border-color: #30363D;
  color: #6E7681;
  cursor: not-allowed;
}}
.btn-talkback.talkback-live {{
  background: #D29922;
  border-color: #FFDF5D;
  color: #0D1014;
  box-shadow: 0 0 24px rgba(210, 153, 34, 0.45);
}}
.status-Strip {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--text-secondary);
}}
@keyframes muteFlashRed {{
  0%, 49% {{
    background-color: #D72638;
    color: #FFFFFF;
    border-color: #FF7B72;
  }}
  50%, 100% {{
    background-color: #490B11;
    color: #FFA198;
    border-color: #D72638;
  }}
}}
.pill-muted {{
  color: #FFFFFF;
  background-color: #D72638;
  border: 1px solid #FF7B72;
  border-radius: 5px;
  padding: 2px 8px;
  font-weight: 700;
  animation: muteFlashRed 0.8s steps(1, end) infinite;
}}
.pill-live {{
  color: #7EE787;
  font-weight: 700;
}}
/* Login Mode Switcher & Console Nav Tabs */
.login-mode-tabs, .nav-tabs {{
  display: flex;
  gap: 8px;
  margin-bottom: 14px;
  border-bottom: 1px solid var(--border-subtle);
  padding-bottom: 8px;
  flex-wrap: wrap;
}}
.tab-btn {{
  background: #21262D;
  border: 1px solid #30363D;
  color: #C9D1D9;
  border-radius: 7px;
  padding: 7px 14px;
  font-size: 13px;
  font-weight: 700;
  cursor: pointer;
}}
.tab-btn:hover {{
  border-color: #58A6FF;
}}
.tab-btn.active {{
  background: #1F6FEB;
  border-color: #388BFD;
  color: #FFFFFF;
}}
/* Rich-Text Script Editor */
.rte-toolbar {{
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  padding: 8px 10px;
  background: #0D1014;
  border: 1px solid #30363D;
  border-radius: 8px 8px 0 0;
}}
.rte-btn {{
  background: #21262D;
  border: 1px solid #30363D;
  color: #E6EDF3;
  border-radius: 5px;
  padding: 5px 9px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
}}
.rte-btn:hover {{
  background: #292E36;
  border-color: #58A6FF;
}}
.rte-sep {{
  width: 1px;
  height: 20px;
  background: #30363D;
  margin: 0 2px;
}}
.rte-editor {{
  min-height: 340px;
  max-height: 60vh;
  overflow-y: auto;
  background: #090C10;
  color: #F0F6FC;
  border: 1px solid #30363D;
  border-top: none;
  border-radius: 0 0 8px 8px;
  padding: 18px 22px;
  font-size: 18px;
  line-height: 1.65;
  outline: none;
}}
.rte-editor:focus {{
  border-color: #58A6FF;
}}
.script-actions-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 12px;
  flex-wrap: wrap;
}}
/* Projects Table */
.projects-table {{
  width: 100%;
  border-collapse: collapse;
  margin-top: 12px;
  font-size: 13px;
}}
.projects-table th, .projects-table td {{
  text-align: left;
  padding: 10px 10px;
  border-bottom: 1px solid #21262D;
}}
.projects-table th {{
  color: var(--text-secondary);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.7px;
}}
.proj-actions {{
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}}
.select-input {{
  background: var(--bg-deck);
  border: 1px solid #30363D;
  border-radius: 6px;
  color: var(--text-primary);
  padding: 6px 10px;
  font-size: 13px;
}}
/* Admin Settings Menus */
.sub-nav-tabs {{
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}}
.sub-tab-btn {{
  background: #161B22;
  border: 1px solid #30363D;
  color: #8B949E;
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
}}
.sub-tab-btn:hover {{
  color: #E6EDF3;
  border-color: #58A6FF;
}}
.sub-tab-btn.active {{
  background: #1B2738;
  border-color: #58A6FF;
  color: #79C0FF;
}}
.settings-form-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 12px 16px;
}}
.settings-field {{
  display: flex;
  flex-direction: column;
  gap: 5px;
}}
.settings-field label {{
  font-size: 12px;
  font-weight: 700;
  color: #C9D1D9;
}}
.settings-field .select-input,
.settings-field .text-input {{
  width: 100%;
  padding: 8px 10px;
  font-size: 13px;
  font-family: inherit;
}}
.settings-field .mono-input {{
  font-family: "DejaVu Sans Mono", monospace;
}}
.settings-inline-pair {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}}
.settings-split {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 16px;
  margin-top: 10px;
}}
.settings-subcard {{
  background: #0D1014;
  border: 1px solid #262C36;
  border-radius: 8px;
  padding: 14px;
}}
.settings-subcard h3 {{
  margin: 0 0 10px;
  font-size: 12px;
  font-weight: 700;
  color: #79C0FF;
  text-transform: uppercase;
  letter-spacing: 0.7px;
}}
.info-box {{
  background: #0D1014;
  border: 1px solid #262C36;
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 12px;
  color: #8B949E;
  line-height: 1.45;
  margin-top: 12px;
}}
.info-box.info-ok {{
  background: #0F2D1E;
  border-color: #2EA043;
  color: #7EE787;
}}
.info-box.info-warn {{
  background: #19150B;
  border-color: #D29922;
  color: #F2CC60;
}}
.info-box.info-err {{
  background: #240D11;
  border-color: #F85149;
  color: #FFA198;
}}
.info-box.info-blue {{
  background: #0E1B2B;
  border-color: #388BFD;
  color: #79C0FF;
}}
.settings-actions {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid #21262D;
}}
.settings-btn-group {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}}
.btn-success {{
  background: #238636;
  border: 1px solid #2EA043;
  color: #FFFFFF;
  border-radius: 6px;
  padding: 8px 14px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
}}
.btn-success:hover {{
  background: #2EA043;
}}
.btn-success:disabled {{
  opacity: 0.45;
  cursor: not-allowed;
}}
.btn-danger {{
  background: #8E1523;
  border: 1px solid #F85149;
  color: #FFFFFF;
  border-radius: 6px;
  padding: 7px 12px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
}}
.btn-danger:hover {{
  background: #B62324;
}}
.btn-danger:disabled {{
  opacity: 0.45;
  cursor: not-allowed;
}}
.settings-feedback {{
  font-size: 12px;
  font-weight: 600;
  margin-top: 10px;
  display: none;
}}
.user-list {{
  list-style: none;
  margin: 0;
  padding: 0;
  border: 1px solid #262C36;
  border-radius: 6px;
  background: #111418;
  max-height: 240px;
  overflow-y: auto;
}}
.user-list-item {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 10px;
  border-bottom: 1px solid #21262D;
  cursor: pointer;
  font-size: 13px;
}}
.user-list-item:last-child {{
  border-bottom: none;
}}
.user-list-item:hover {{
  background: #1B2738;
}}
.user-list-item.selected {{
  background: #1F3554;
  color: #F0F6FC;
}}
.user-list-empty {{
  padding: 14px 10px;
  font-size: 12px;
  color: #6E7681;
  text-align: center;
}}
.progress-track {{
  width: 100%;
  height: 10px;
  background: #0D1014;
  border: 1px solid #30363D;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 10px;
  display: none;
}}
.progress-fill {{
  height: 100%;
  width: 0%;
  background: #2EA043;
  transition: width 0.2s ease;
}}
.qr-session-row {{
  display: flex;
  gap: 16px;
  align-items: flex-start;
  flex-wrap: wrap;
}}
.qr-preview-box {{
  background: #FFFFFF;
  padding: 8px;
  border-radius: 8px;
  width: 168px;
  height: 168px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}
.qr-preview-box img {{
  width: 100%;
  height: 100%;
  display: block;
}}
.session-cred-pin {{
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 18px;
  font-weight: 700;
  color: #7EE787;
  background: #111418;
  border: 1px solid #2EA043;
  border-radius: 6px;
  padding: 6px 12px;
  display: inline-block;
}}
.mono-pre {{
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 11px;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0;
}}
.update-log-box {{
  background: #090C10;
  border: 1px solid #262C36;
  border-radius: 6px;
  color: #C9D1D9;
  padding: 10px 12px;
  min-height: 120px;
  max-height: 280px;
  overflow: auto;
  line-height: 1.45;
}}
/* File Explorer Responsive & Sortable Table */
.files-toolbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}}
.file-breadcrumbs {{
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
  font-size: 13px;
  color: var(--text-secondary);
}}
.crumb-btn {{
  background: transparent;
  border: 1px solid transparent;
  color: #79C0FF;
  border-radius: 5px;
  padding: 3px 7px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  font-family: "DejaVu Sans Mono", monospace;
}}
.crumb-btn:hover {{
  background: #1B2738;
  border-color: #388BFD;
}}
.crumb-btn.crumb-current {{
  color: #F0F6FC;
  cursor: default;
  background: #21262D;
  border-color: #30363D;
}}
.crumb-sep {{
  color: #6E7681;
  user-select: none;
}}
.files-filter-row {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  flex: 1 1 260px;
  justify-content: flex-end;
}}
.files-search-input {{
  min-width: 180px;
  max-width: 300px;
  flex: 1 1 180px;
  background: var(--bg-deck);
  border: 1px solid #30363D;
  border-radius: 6px;
  padding: 6px 10px;
  color: var(--text-primary);
  font-size: 13px;
}}
.files-search-input:focus {{
  outline: 2px solid var(--brand-color);
  border-color: transparent;
}}
.file-audio-preview {{
  background: #0D1014;
  border: 1px solid #388BFD;
  border-radius: 8px;
  padding: 10px 14px;
  margin-bottom: 12px;
  display: none;
  flex-direction: column;
  gap: 8px;
}}
.file-audio-preview-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}}
.file-audio-preview audio {{
  width: 100%;
  height: 36px;
}}
.table-wrapper.files-table-wrapper {{
  overflow: auto;
  max-inline-size: 100%;
  max-block-size: min(560px, 68vh);
  container-type: inline-size;
  border: 1px solid #21262D;
  border-radius: 8px;
  background: #0D1014;
}}
.table-wrapper.files-table-wrapper:focus-visible {{
  outline: 2px solid var(--brand-color);
  outline-offset: 2px;
}}
.files-table {{
  width: 100%;
  min-inline-size: 620px;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 13px;
  --label-1: "Name";
  --label-2: "Details";
  --label-3: "Size";
  --label-4: "Modified";
  --label-5: "Actions";
}}
.files-table thead {{
  position: sticky;
  inset-block-start: 0;
  z-index: 2;
  background: #161B22;
}}
.files-table th,
.files-table td {{
  text-align: left;
  padding: 9px 10px;
  border-bottom: 1px solid #21262D;
  vertical-align: middle;
}}
.files-table thead th {{
  color: var(--text-secondary);
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.7px;
  white-space: nowrap;
  border-bottom: 1px solid #30363D;
}}
.files-table thead th:has(> button) {{
  padding: 0;
}}
.files-table thead th > button {{
  width: 100%;
  min-height: 34px;
  padding: 8px 10px;
  background: transparent;
  border: none;
  color: inherit;
  font: inherit;
  text-transform: inherit;
  letter-spacing: inherit;
  display: flex;
  align-items: center;
  justify-content: flex-start;
  gap: 6px;
  cursor: pointer;
  text-align: left;
}}
.files-table thead th > button:hover {{
  color: #F0F6FC;
  background: #1B2738;
}}
.files-table thead th > button:focus-visible {{
  outline: 2px solid var(--brand-color);
  outline-offset: -2px;
}}
.sort-icon::after {{
  content: "↕";
  opacity: 0.4;
  font-size: 11px;
}}
th[aria-sort="ascending"] .sort-icon::after {{
  content: "▲";
  opacity: 1;
  color: #79C0FF;
}}
th[aria-sort="descending"] .sort-icon::after {{
  content: "▼";
  opacity: 1;
  color: #79C0FF;
}}
.files-table tbody th {{
  position: sticky;
  inset-inline-start: 0;
  z-index: 1;
  background: #0D1014;
  font-weight: 600;
  color: #F0F6FC;
  max-width: 340px;
}}
.files-table tbody tr:hover td,
.files-table tbody tr:hover th {{
  background: #141B24;
}}
.file-name-cell {{
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}}
.file-name-text {{
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 280px;
}}
.file-name-btn {{
  background: transparent;
  border: none;
  color: #79C0FF;
  font: inherit;
  font-weight: 700;
  padding: 0;
  cursor: pointer;
  text-align: left;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 280px;
}}
.file-name-btn:hover {{
  text-decoration: underline;
}}
.file-meta-muted {{
  color: var(--text-secondary);
  font-size: 12px;
  white-space: nowrap;
}}
.file-rec-pill {{
  background: #3D1114;
  border: 1px solid #F85149;
  color: #FFA198;
  font-size: 10px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 999px;
  white-space: nowrap;
}}
.file-link-btn {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  text-decoration: none;
}}
.files-table tbody tr {{
  view-transition-name: match-element;
}}
@media (prefers-reduced-motion: reduce) {{
  ::view-transition-group(*),
  ::view-transition-old(*),
  ::view-transition-new(*) {{
    animation: none;
  }}
}}
.files-empty-row td {{
  text-align: center;
  color: var(--text-muted);
  padding: 28px 14px;
}}
@container (width < 640px) {{
  .files-table {{
    min-inline-size: 0;
  }}
  .files-table,
  .files-table thead,
  .files-table tbody,
  .files-table tr,
  .files-table th,
  .files-table td {{
    display: block;
  }}
  .files-table thead {{
    display: none;
  }}
  .files-table tbody tr {{
    border: 1px solid #262C36;
    border-radius: 8px;
    margin: 10px;
    overflow: hidden;
  }}
  .files-table tbody th {{
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: #161B22;
    max-width: none;
  }}
  .files-table td {{
    border-bottom: 1px solid #1C2128;
    padding: 7px 12px;
  }}
  .files-table td:last-child {{
    border-bottom: none;
  }}
  .files-table tbody tr:not(.files-empty-row) td:nth-child(2)::before {{
    content: var(--label-2) ": ";
    color: var(--text-secondary);
    font-weight: 700;
  }}
  .files-table tbody tr:not(.files-empty-row) td:nth-child(3)::before {{
    content: var(--label-3) ": ";
    color: var(--text-secondary);
    font-weight: 700;
  }}
  .files-table tbody tr:not(.files-empty-row) td:nth-child(4)::before {{
    content: var(--label-4) ": ";
    color: var(--text-secondary);
    font-weight: 700;
  }}
  .files-table tbody tr:not(.files-empty-row) td:nth-child(5)::before {{
    content: var(--label-5) ": ";
    color: var(--text-secondary);
    font-weight: 700;
    display: block;
    margin-bottom: 4px;
  }}
}}
/* Dialog Modal */
dialog.confirm-dialog {{
  background: #161B22;
  color: #E6EDF3;
  border: 1px solid #30363D;
  border-radius: 10px;
  padding: 20px 22px;
  max-width: 420px;
  width: calc(100% - 32px);
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.65);
}}
dialog.confirm-dialog::backdrop {{
  background: rgba(0, 0, 0, 0.65);
}}
dialog.confirm-dialog h3 {{
  margin: 0 0 8px;
  font-size: 15px;
  color: #F0F6FC;
}}
dialog.confirm-dialog p {{
  margin: 0 0 16px;
  font-size: 13px;
  color: #C9D1D9;
  line-height: 1.45;
}}
.dialog-actions {{
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}}
</style>
</head>
<body>

<header class="top-bar">
  <div class="brand-group">
    <span class="brand-title">◉ ALPINE RECORDING STATION</span>
    <span class="role-pill">REMOTE PRODUCER — GUIDED VO</span>
  </div>
  <div class="header-meta">
    <span class="badge" id="hdr-session">Session: {safe_hdr_session}</span>
    <span class="badge" id="hdr-project">Project: {safe_hdr_project}</span>
    <button type="button" class="btn-subtle" id="btn-edit-project" style="display:none;" title="Update active Project Name">✎ Project</button>
    <span class="badge badge-conn-warn" id="hdr-conn">● Connecting...</span>
    <button type="button" class="btn-subtle" id="btn-logout" style="display:none;">Sign Out</button>
  </div>
</header>

<main class="main-wrap">
  <!-- SESSION-TIED & LOCAL ACCOUNT LOGIN VIEW -->
  <section class="login-card" id="login-view" style="display:none;">
    <h1 id="login-heading">Join Guided VO Session</h1>
    <div class="login-mode-tabs" role="tablist" aria-label="Login method">
      <button type="button" class="tab-btn active" id="btn-mode-session" role="tab" aria-selected="true">Session PIN</button>
      <button type="button" class="tab-btn" id="btn-mode-local" role="tab" aria-selected="false">Local Account</button>
    </div>
    <p id="login-desc">Authenticate with the Studio Session ID and 6-digit Session Passcode displayed on the studio's Remote Producer setup screen, or scan the session QR code.</p>
    <div class="login-error" id="login-error" role="alert"></div>
    <form id="login-form" action="/api/login" method="post">
      <input type="hidden" id="login-mode-input" name="login_mode" value="session">
      <div class="form-field">
        <label for="session-id-input" id="lbl-login-id">STUDIO SESSION ID</label>
        <input
          type="text"
          id="session-id-input"
          name="username"
          class="text-input"
          autocomplete="username"
          autocorrect="off"
          autocapitalize="off"
          spellcheck="false"
          enterkeyhint="next"
          maxlength="32"
          value="{safe_prefill_session}"
          placeholder="e.g. ARS-1A2B"
          required
        >
      </div>
      <div class="form-field">
        <label for="session-passcode" id="lbl-login-pass">SESSION PASSCODE (6-DIGIT PIN)</label>
        <div class="input-row">
          <input
            type="password"
            id="session-passcode"
            name="password"
            class="text-input"
            autocomplete="current-password"
            inputmode="numeric"
            enterkeyhint="done"
            maxlength="128"
            placeholder="Enter 6-digit passcode"
            required
          >
          <button
            type="button"
            class="btn-subtle"
            id="btn-toggle-pass"
            aria-label="Show session passcode"
            aria-pressed="false"
          >Show</button>
        </div>
      </div>
      <input type="hidden" id="invite-token-input" name="invite_token" value="{safe_prefill}">
      <button type="submit" class="btn-primary" id="btn-login-submit">Connect to Studio Session</button>
    </form>
  </section>

  <!-- PRODUCER CONSOLE, SCRIPT EDITOR & PROJECTS VIEW -->
  <section id="console-view" style="display:none;">
    <nav class="nav-tabs" role="tablist" aria-label="Producer console sections">
      <button type="button" class="tab-btn active" id="nav-tab-console" role="tab" aria-selected="true" aria-controls="panel-console">◉ Studio Console</button>
      <button type="button" class="tab-btn" id="nav-tab-script" role="tab" aria-selected="false" aria-controls="panel-script">▤ Script &amp; Prompter</button>
      <button type="button" class="tab-btn" id="nav-tab-projects" role="tab" aria-selected="false" aria-controls="panel-projects" style="display:none;">◈ Projects</button>
      <button type="button" class="tab-btn" id="nav-tab-files" role="tab" aria-selected="false" aria-controls="panel-files" style="display:none;">📁 Files</button>
      <button type="button" class="tab-btn" id="nav-tab-settings" role="tab" aria-selected="false" aria-controls="panel-settings" style="display:none;">⚙ Settings</button>
    </nav>

    <div id="panel-console" role="tabpanel">
    <!-- Optional Remote Project Rename Bar (shown only when enabled in studio settings) -->
    <div class="project-edit-bar" id="project-edit-bar">
      <div class="project-edit-row">
        <label for="project-name-input">PROJECT NAME</label>
        <input type="text" id="project-name-input" class="text-input" placeholder="Enter Project Name..." maxlength="{MAX_PROJECT_NAME_LENGTH}">
        <button type="button" class="btn-save-inline" id="btn-save-project">Save Project</button>
        <button type="button" class="btn-subtle" id="btn-cancel-project">Cancel</button>
      </div>
      <div class="project-edit-feedback" id="project-edit-feedback" role="alert"></div>
    </div>

    <!-- Studio Deck Readout -->
    <div class="studio-deck" id="studio-deck">
      <div class="deck-top">
        <div>
          <div class="state-banner" id="state-banner">● STANDBY — LIVE INPUT MONITOR</div>
          <div style="margin-top:8px; font-size:12px; color:#8B949E;" id="mode-summary">
            Mode: Studio Split Mode (2-Ch Dual Track: L = VO Talent, R = Producer &amp; Talent Talkback)
          </div>
        </div>
        <div class="timer-display" id="timer-display">00:00:00.0</div>
      </div>
      <div class="deck-sub-row">
        <span id="talent-feed-badge" class="pill-live">◉ Talent Mic Feed: LIVE</span>
        <span id="take-summary">Session Takes: 0</span>
        <span id="storage-summary">Storage Remaining: --</span>
      </div>
    </div>

    <!-- Live VU & Peak Hold Meter -->
    <div class="card" style="margin-top:14px;">
      <div class="card-header">
        <span class="card-title">LIVE STUDIO LEVEL METER (60 dB DIGITAL SCALE)</span>
        <span class="vu-readout" id="vu-readout">PEAK: -60.0 dBFS | HOLD: -60.0 dBFS | RMS: -60.0 dBFS</span>
      </div>
      <canvas class="vu-canvas" id="vu-canvas" width="880" height="92"></canvas>
    </div>

    <!-- Producer Audio & Talkback Controls -->
    <div class="controls-grid" style="margin-top:14px;">
      <!-- Listen to Talent Card -->
      <div class="card">
        <div class="card-header">
          <span class="card-title">1. LISTEN TO TALENT PERFORMANCE</span>
          <span class="badge" id="stream-rate-badge">24.0 kHz PCM</span>
        </div>
        <div class="control-row">
          <label class="switch-label" for="chk-listen-talent">
            <input type="checkbox" id="chk-listen-talent" class="switch-input" role="switch" checked>
            <span>Monitor Talent Audio Live</span>
          </label>
        </div>
        <div class="control-row" style="margin-top:14px;">
          <label for="monitor-volume" style="font-size:12px; color:#8B949E; min-width:110px;">Monitor Volume</label>
          <input type="range" id="monitor-volume" class="brand-slider" min="0" max="150" value="100">
          <span id="monitor-volume-val" style="font-size:12px; font-family:monospace; min-width:44px; text-align:right;">100%</span>
        </div>
      </div>

      <!-- Studio Talkback Prompt Card (Latch when idle, PTT when recording) -->
      <div class="card">
        <div class="card-header">
          <span class="card-title">2. DIRECT TALENT — STUDIO TALKBACK</span>
          <span class="badge badge-conn-ok" id="talkback-mode-badge">LATCH / TOGGLE (IDLE)</span>
        </div>
        <button
          type="button"
          class="btn-talkback"
          id="btn-talkback"
          aria-pressed="false"
          aria-describedby="talkback-hint"
        >
          ◉ TALKBACK — CLICK OR PRESS [T / SPACE]
        </button>
        <div style="margin-top:8px; font-size:12px; color:#8B949E;" id="talkback-hint">
          Idle: Click or press [T] / [Space] to latch Talkback ON or OFF (auto-unlatches to PTT when recording starts)
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:14px; padding:12px 18px;">
      <div class="status-Strip">
        <span>Mix-Minus Active: You hear the Talent Mic; Talent headphones hear your Talkback. In Studio Split Mode, Track R mixes Producer + Talent Mic with marker tones while Track L (VO) is muted; in Normal Mode, Talkback mixes onto the main channel(s).</span>
        <span id="rtt-readout">Link Latency: -- ms</span>
      </div>
    </div>
    </div><!-- /panel-console -->

    <!-- SCRIPT & TELEPROMPTER EDITOR PANEL -->
    <div id="panel-script" role="tabpanel" style="display:none;">
      <div class="card">
        <div class="card-header">
          <span class="card-title">PROJECT SCRIPT &amp; LIVE TELEPROMPTER SYNC</span>
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <label for="script-project-select" style="font-size:12px; color:#8B949E;">Project:</label>
            <select id="script-project-select" class="select-input"></select>
            <button type="button" class="btn-subtle" id="btn-reload-script">↻ Reload</button>
          </div>
        </div>
        <div class="rte-toolbar" role="toolbar" aria-label="Script formatting">
          <button type="button" class="rte-btn" data-cmd="bold" title="Bold"><b>B</b></button>
          <button type="button" class="rte-btn" data-cmd="italic" title="Italic"><i>I</i></button>
          <button type="button" class="rte-btn" data-cmd="underline" title="Underline"><u>U</u></button>
          <span class="rte-sep"></span>
          <button type="button" class="rte-btn" data-block="H2" title="Section Heading">H2</button>
          <button type="button" class="rte-btn" data-block="P" title="Paragraph">P</button>
          <button type="button" class="rte-btn" data-cmd="insertUnorderedList" title="Bullet List">• List</button>
          <span class="rte-sep"></span>
          <button type="button" class="rte-btn" data-color="#F0F6FC" title="Default White Text">White</button>
          <button type="button" class="rte-btn" data-color="#FFDF5D" style="color:#FFDF5D;" title="Amber Emphasis">Amber</button>
          <button type="button" class="rte-btn" data-color="#79C0FF" style="color:#79C0FF;" title="Cyan Note">Cyan</button>
          <button type="button" class="rte-btn" data-color="#7EE787" style="color:#7EE787;" title="Green Cue">Green</button>
          <button type="button" class="rte-btn" data-color="#FF7B72" style="color:#FF7B72;" title="Red Warning">Red</button>
          <span class="rte-sep"></span>
          <button type="button" class="rte-btn" data-insert="(pause)" title="Insert non-spoken (cue)">(Cue)</button>
          <button type="button" class="rte-btn" data-insert="[direction]" title="Insert non-spoken [note]">[Note]</button>
          <button type="button" class="rte-btn" data-insert="{{SFX}}" title="Insert non-spoken {{SFX}}">{{SFX}}</button>
          <span class="rte-sep"></span>
          <button type="button" class="rte-btn" data-cmd="removeFormat" title="Clear Formatting">Clear</button>
        </div>
        <div id="script-editor" class="rte-editor" contenteditable="true" spellcheck="true" aria-label="Rich text teleprompter script editor"></div>
        <div class="script-actions-row">
          <span id="script-status-msg" style="font-size:12px; color:#8B949E;">Saved to /storage/&lt;Project&gt;/script.html. Text in (...), [...], and {{...}} is styled as non-spoken cues. Edits preserve talent reading position.</span>
          <button type="button" class="btn-save-inline" id="btn-save-script">Save &amp; Sync to Prompter</button>
        </div>
      </div>
    </div>

    <!-- STANDING LOCAL ACCOUNT PROJECTS MANAGER PANEL -->
    <div id="panel-projects" role="tabpanel" style="display:none;">
      <div class="card">
        <div class="card-header">
          <span class="card-title">STUDIO PROJECTS &amp; SCRIPTS (STANDING LOCAL ACCESS)</span>
          <button type="button" class="btn-subtle" id="btn-refresh-projects">↻ Refresh Projects</button>
        </div>
        <div class="project-edit-row" style="margin-bottom:10px;">
          <label for="new-project-name">NEW PROJECT</label>
          <input type="text" id="new-project-name" class="text-input" placeholder="Enter new project name..." maxlength="{MAX_PROJECT_NAME_LENGTH}">
          <button type="button" class="btn-save-inline" id="btn-create-project">Create Project</button>
          <button type="button" class="btn-subtle" id="btn-create-activate-project">Create &amp; Set Active</button>
        </div>
        <div class="project-edit-feedback" id="projects-feedback" role="alert"></div>
        <table class="projects-table" aria-label="Available studio projects">
          <thead>
            <tr>
              <th>Project Name</th>
              <th>Takes</th>
              <th>Size</th>
              <th>Script</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody id="projects-tbody"></tbody>
        </table>
      </div>
    </div>

    <!-- STORAGE FILE EXPLORER & DOWNLOADS PANEL -->
    <div id="panel-files" role="tabpanel" style="display:none;">
      <div class="card">
        <div class="card-header">
          <span class="card-title">STORAGE FILE EXPLORER &amp; DOWNLOADS</span>
          <div class="settings-btn-group">
            <span class="badge" id="files-scope-badge">Scope: --</span>
            <span class="badge" id="files-storage-badge">Free: --</span>
            <button type="button" class="btn-subtle" id="btn-files-refresh">↻ Refresh</button>
            <a class="btn-save-inline file-link-btn" id="btn-files-zip" href="#" download style="display:none;">⬇ Download Folder (.zip)</a>
          </div>
        </div>

        <div class="files-toolbar">
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <button type="button" class="btn-subtle" id="btn-files-up" disabled>↑ Up</button>
            <nav aria-label="Folder breadcrumbs" class="file-breadcrumbs" id="file-breadcrumbs"></nav>
          </div>
          <div class="files-filter-row">
            <input type="search" id="files-search-input" class="files-search-input" placeholder="Filter files &amp; folders..." aria-label="Filter files and folders">
            <span class="badge" id="files-count-badge">0 items</span>
          </div>
        </div>

        <div class="file-audio-preview" id="file-audio-preview" aria-label="Audio preview player">
          <div class="file-audio-preview-top">
            <span id="file-preview-label" style="font-size:13px; font-weight:700; color:#79C0FF;">Preview</span>
            <div class="settings-btn-group">
              <a class="btn-subtle file-link-btn" id="file-preview-download" href="#" download>⬇ Download</a>
              <button type="button" class="btn-subtle" id="btn-file-preview-close">✕ Close</button>
            </div>
          </div>
          <audio id="file-preview-audio" controls preload="none"></audio>
        </div>

        <div class="settings-feedback" id="files-feedback" role="status" style="margin-top:0; margin-bottom:10px;"></div>
        <div id="files-sort-status" role="status" class="visually-hidden"></div>

        <div tabindex="0" role="region" aria-labelledby="files-table-caption" class="table-wrapper files-table-wrapper">
          <table id="files-table" class="files-table">
            <caption id="files-table-caption" class="visually-hidden">Storage files and folders</caption>
            <thead>
              <tr>
                <th scope="col" data-type="text" aria-sort="ascending">
                  <button type="button" commandfor="files-table" command="--sort" aria-description="Sortable">
                    <span>Name</span><span class="sort-icon" aria-hidden="true"></span>
                  </button>
                </th>
                <th scope="col" data-type="text">
                  <button type="button" commandfor="files-table" command="--sort" aria-description="Sortable">
                    <span>Details</span><span class="sort-icon" aria-hidden="true"></span>
                  </button>
                </th>
                <th scope="col" data-type="number">
                  <button type="button" commandfor="files-table" command="--sort" aria-description="Sortable">
                    <span>Size</span><span class="sort-icon" aria-hidden="true"></span>
                  </button>
                </th>
                <th scope="col" data-type="number">
                  <button type="button" commandfor="files-table" command="--sort" aria-description="Sortable">
                    <span>Modified</span><span class="sort-icon" aria-hidden="true"></span>
                  </button>
                </th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody id="files-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- ADMIN REMOTE SETTINGS MENUS PANEL -->
    <div id="panel-settings" role="tabpanel" style="display:none;">
      <div class="card">
        <div class="card-header">
          <span class="card-title">STUDIO ADMINISTRATION &amp; REMOTE SETTINGS</span>
          <div class="settings-btn-group">
            <span class="badge" id="settings-ip-badge">LAN: --</span>
            <button type="button" class="btn-subtle" id="btn-reload-all-settings">↻ Refresh Settings</button>
          </div>
        </div>

        <nav class="sub-nav-tabs" role="tablist" aria-label="Settings categories">
          <button type="button" class="sub-tab-btn active" id="subtab-audio" role="tab" aria-selected="true" aria-controls="settings-pane-audio">Audio &amp; Recording</button>
          <button type="button" class="sub-tab-btn" id="subtab-prompter" role="tab" aria-selected="false" aria-controls="settings-pane-prompter">Prompter</button>
          <button type="button" class="sub-tab-btn" id="subtab-webhooks" role="tab" aria-selected="false" aria-controls="settings-pane-webhooks">Automations &amp; Webhooks</button>
          <button type="button" class="sub-tab-btn" id="subtab-samba" role="tab" aria-selected="false" aria-controls="settings-pane-samba">Samba Share</button>
          <button type="button" class="sub-tab-btn" id="subtab-remote" role="tab" aria-selected="false" aria-controls="settings-pane-remote">Remote Producer &amp; SSL</button>
          <button type="button" class="sub-tab-btn" id="subtab-webusers" role="tab" aria-selected="false" aria-controls="settings-pane-webusers">Web UI Logins</button>
          <button type="button" class="sub-tab-btn" id="subtab-system" role="tab" aria-selected="false" aria-controls="settings-pane-system">System &amp; Updates</button>
        </nav>

        <!-- Sub-Tab 1: Audio & Recording Settings -->
        <div id="settings-pane-audio" role="tabpanel">
          <div class="info-box info-warn" id="audio-rec-lock-banner" style="display:none; margin-top:0; margin-bottom:12px;">
            ⚠ Recording is currently active or paused. Audio hardware and recording format settings cannot be changed until recording stops.
          </div>
          <div class="settings-form-grid">
            <div class="settings-field">
              <label for="set-input-device">Input Audio Interface</label>
              <select id="set-input-device" class="select-input"></select>
            </div>
            <div class="settings-field">
              <label for="set-output-device">Playback Output Device</label>
              <select id="set-output-device" class="select-input"></select>
            </div>
            <div class="settings-field">
              <label for="set-bit-depth">Bit Depth</label>
              <select id="set-bit-depth" class="select-input"></select>
            </div>
            <div class="settings-field">
              <label for="set-sample-rate">Sample Rate</label>
              <select id="set-sample-rate" class="select-input"></select>
            </div>
            <div class="settings-field">
              <label for="set-recording-mode">Recording Mode</label>
              <select id="set-recording-mode" class="select-input">
                <option value="normal">Normal Mode (Standard Mono / Stereo Recording)</option>
                <option value="studio">Studio Split Mode (Stereo: Left = Mic, Right = Tone + Talkback)</option>
              </select>
            </div>
            <div class="settings-field">
              <label for="set-channels">Recording Channels</label>
              <select id="set-channels" class="select-input">
                <option value="1">Mono (1 Channel)</option>
                <option value="2">Stereo (2 Channels)</option>
              </select>
            </div>
            <div class="settings-field">
              <label for="set-input-channel">Mic Input Channel</label>
              <select id="set-input-channel" class="select-input"></select>
            </div>
            <div class="settings-field">
              <label for="set-tone-freq">Talkback Tone Frequency</label>
              <select id="set-tone-freq" class="select-input"></select>
            </div>
            <div class="settings-field">
              <label>Talkback Tone Duration (Press / Release)</label>
              <div class="settings-inline-pair">
                <select id="set-tone-press" class="select-input" aria-label="Press tone duration"></select>
                <select id="set-tone-release" class="select-input" aria-label="Release tone duration"></select>
              </div>
            </div>
            <div class="settings-field">
              <label>Muted Mic Auto-Pause (Pause After / Session Stop)</label>
              <div class="settings-inline-pair">
                <select id="set-mute-auto-pause" class="select-input" aria-label="Muted mic auto-pause timeout"></select>
                <select id="set-auto-pause-stop" class="select-input" aria-label="Auto-pause session stop timeout"></select>
              </div>
            </div>
            <div class="settings-field">
              <label for="set-osk">On-Screen Keyboard (Local Kiosk)</label>
              <select id="set-osk" class="select-input">
                <option value="true">Enabled (Touchscreen Mode)</option>
                <option value="false">Disabled (Hardware Keyboard Mode)</option>
              </select>
            </div>
            <div class="settings-field">
              <label>Studio Clock Display (Time / Date)</label>
              <div class="settings-inline-pair">
                <select id="set-clock-time" class="select-input" aria-label="Clock time format"></select>
                <select id="set-clock-date" class="select-input" aria-label="Clock date format"></select>
              </div>
            </div>
          </div>

          <div class="info-box" id="set-audio-mode-hint"></div>
          <div class="info-box info-blue mono-pre" id="set-storage-preview"></div>
          <div class="settings-feedback" id="audio-settings-feedback" role="status"></div>

          <div class="settings-actions">
            <button type="button" class="btn-subtle" id="btn-rescan-audio">↻ Rescan Audio Hardware</button>
            <button type="button" class="btn-save-inline" id="btn-save-audio-settings">Save &amp; Apply Audio Settings</button>
          </div>
        </div>

        <!-- Sub-Tab 2: Prompter Settings -->
        <div id="settings-pane-prompter" role="tabpanel" style="display:none;">
          <p style="margin:0 0 12px; font-size:12px; color:#8B949E;">
            Configure the Talent Teleprompter display, text size, and Direct / Autoscroll behavior.
            Text in (parentheses), [brackets], or {{curly brackets}} is styled as non-spoken cues.
          </p>
          <div class="settings-form-grid">
            <div class="settings-field">
              <label for="set-prompter-font">Default Prompter Text Size (pt)</label>
              <input type="number" id="set-prompter-font" class="text-input mono-input" min="16" max="96" value="36">
            </div>
            <div class="settings-field">
              <label for="set-prompter-scroll-mode">Default Scroll Mode</label>
              <select id="set-prompter-scroll-mode" class="select-input">
                <option value="direct">Smooth Direct Navigation (Mouse Wheel &amp; Up/Down glide smoothly)</option>
                <option value="autoscroll">Smooth Wheel Speed Control (Mouse Wheel &amp; Up/Down control live +/− speed)</option>
              </select>
            </div>
            <div class="settings-field">
              <label for="set-prompter-speed">Default Autoscroll Speed (px/sec)</label>
              <input type="number" id="set-prompter-speed" class="text-input mono-input" min="5" max="300" step="5" value="45">
            </div>
          </div>

          <div class="settings-feedback" id="prompter-settings-feedback" role="status"></div>

          <div class="settings-actions">
            <div></div>
            <button type="button" class="btn-save-inline" id="btn-save-prompter-settings">Save Prompter Settings</button>
          </div>
        </div>

        <!-- Sub-Tab 3: Automations & Webhooks (Home Assistant) -->
        <div id="settings-pane-webhooks" role="tabpanel" style="display:none;">
          <p style="margin:0 0 12px; font-size:12px; color:#8B949E;">
            Send non-blocking HTTP webhooks to <strong>Home Assistant</strong> (or any local automation server) when recording starts, stops, pauses, or resumes — great for controlling On-Air lights, smart plugs, fans, and lighting scenes across any Google Home / Matter / Zigbee device vendor.
          </p>

          <div class="control-row" style="margin-top:0; margin-bottom:12px;">
            <label class="switch-label" for="set-webhook-enabled">
              <input type="checkbox" id="set-webhook-enabled" class="switch-input" role="switch">
              <span>Enable HTTP Webhooks (Home Assistant / Smart Home Automations)</span>
            </label>
          </div>

          <div class="settings-form-grid">
            <div class="settings-field" style="grid-column: 1 / -1;">
              <label for="set-webhook-url">Default Webhook URL (single endpoint for all events)</label>
              <input type="url" id="set-webhook-url" class="text-input mono-input" placeholder="http://homeassistant.local:8123/api/webhook/alpine_studio" autocomplete="off">
            </div>
            <div class="settings-field">
              <label for="set-webhook-start-url">Recording Started URL (Optional Override)</label>
              <input type="url" id="set-webhook-start-url" class="text-input mono-input" placeholder="Overrides Default URL on recording_started" autocomplete="off">
            </div>
            <div class="settings-field">
              <label for="set-webhook-stop-url">Recording Stopped URL (Optional Override)</label>
              <input type="url" id="set-webhook-stop-url" class="text-input mono-input" placeholder="Overrides Default URL on recording_stopped" autocomplete="off">
            </div>
          </div>

          <div class="control-row" style="margin-top:10px; margin-bottom:10px;">
            <label class="switch-label" for="set-webhook-send-pause">
              <input type="checkbox" id="set-webhook-send-pause" class="switch-input" role="switch">
              <span>Send Pause &amp; Resume Events (leave off to keep fans off during brief pauses)</span>
            </label>
          </div>

          <div class="settings-form-grid">
            <div class="settings-field">
              <label for="set-webhook-pause-url">Recording Paused URL (Optional Override)</label>
              <input type="url" id="set-webhook-pause-url" class="text-input mono-input" placeholder="Overrides Default URL on recording_paused" autocomplete="off">
            </div>
            <div class="settings-field">
              <label for="set-webhook-resume-url">Recording Resumed URL (Optional Override)</label>
              <input type="url" id="set-webhook-resume-url" class="text-input mono-input" placeholder="Overrides Default URL on recording_resumed" autocomplete="off">
            </div>
            <div class="settings-field">
              <label for="set-webhook-method">HTTP Method</label>
              <select id="set-webhook-method" class="select-input">
                <option value="POST">POST (JSON payload)</option>
                <option value="PUT">PUT (JSON payload)</option>
                <option value="GET">GET (No body)</option>
              </select>
            </div>
            <div class="settings-field">
              <label>Stop Delay / Timeout (seconds)</label>
              <div class="settings-inline-pair">
                <input type="number" id="set-webhook-stop-delay" class="text-input mono-input" min="0" max="60" step="1" value="0" aria-label="Stop delay seconds" title="Delay before sending recording_stopped (cancelled if recording restarts)">
                <input type="number" id="set-webhook-timeout" class="text-input mono-input" min="1" max="30" step="1" value="5" aria-label="Timeout seconds" title="HTTP request timeout in seconds">
              </div>
            </div>
            <div class="settings-field">
              <label for="set-webhook-auth">Authorization Header (Optional)</label>
              <input type="password" id="set-webhook-auth" class="text-input mono-input" placeholder="e.g. Bearer <token>" autocomplete="new-password">
            </div>
            <div class="settings-field" style="display:flex; align-items:flex-end;">
              <label class="switch-label" for="set-webhook-verify-ssl" style="padding-bottom:6px;">
                <input type="checkbox" id="set-webhook-verify-ssl" class="switch-input" role="switch" checked>
                <span>Verify HTTPS SSL Certificates</span>
              </label>
            </div>
            <div class="settings-field" style="grid-column: 1 / -1;">
              <label for="set-webhook-headers">Custom Headers (Optional, one <code>Name: Value</code> per line)</label>
              <textarea id="set-webhook-headers" class="text-input mono-input" rows="2" placeholder="X-Custom-Header: value"></textarea>
            </div>
          </div>

          <div class="settings-actions">
            <div class="settings-btn-group">
              <select id="set-webhook-test-event" class="select-input" aria-label="Test webhook event" style="width:auto;">
                <option value="recording_started">recording_started</option>
                <option value="recording_stopped">recording_stopped</option>
                <option value="recording_paused">recording_paused</option>
                <option value="recording_resumed">recording_resumed</option>
              </select>
              <button type="button" class="btn-subtle" id="btn-test-webhook">⚡ Test Webhook Now</button>
            </div>
            <button type="button" class="btn-save-inline" id="btn-save-webhooks">Save Webhook Settings</button>
          </div>

          <div class="settings-feedback" id="webhooks-feedback" role="status"></div>
          <div class="info-box mono-pre" id="webhook-last-delivery" style="margin-top:10px;">Last Delivery: None yet.</div>

          <div class="settings-subcard" style="margin-top:14px;">
            <h3>Home Assistant Quick Setup Guide (Built-in — No Plugin Needed)</h3>
            <ol style="margin:0 0 12px 18px; padding:0; font-size:12px; color:#C9D1D9; line-height:1.55;">
              <li>In Home Assistant (built-in — no plugin or add-on needed), go to <strong>Settings → Automations &amp; Scenes → Create Automation</strong>.</li>
              <li>Click <strong>Add Trigger → Other triggers → Webhook</strong> and enter a <strong>Webhook ID</strong> (e.g. <code>alpine_studio</code>).</li>
              <li>Click the gear icon next to the Webhook ID and make sure <strong>POST</strong> is allowed (and <strong>Local only</strong> is checked if both machines are on the same LAN).</li>
              <li>Paste <code>http://&lt;your-HA-IP&gt;:8123/api/webhook/&lt;webhook_id&gt;</code> into <strong>Default Webhook URL</strong> above (no <code>Authorization</code> header required) and click <strong>Test Webhook Now</strong>.</li>
              <li>Add your actions to toggle your On-Air light and fan (or switch to <strong>Edit in YAML</strong> and paste the example below).</li>
            </ol>
            <pre class="update-log-box mono-pre" style="margin:0;">alias: Alpine Studio On-Air &amp; Fan
triggers:
  - trigger: webhook
    webhook_id: alpine_studio
    allowed_methods: [POST, PUT]
    local_only: true
actions:
  - choose:
      - conditions:
          - condition: template
            value_template: "{{{{ trigger.json.on_air == true }}}}"
        sequence:
          - action: light.turn_on
            target:
              entity_id: light.on_air_light
          - action: switch.turn_off
            target:
              entity_id: switch.studio_fan
      - conditions:
          - condition: template
            value_template: "{{{{ trigger.json.on_air == false }}}}"
        sequence:
          - action: light.turn_off
            target:
              entity_id: light.on_air_light
          - action: switch.turn_on
            target:
              entity_id: switch.studio_fan</pre>
          </div>
        </div>

        <!-- Sub-Tab 4: Samba Share Administration -->
        <div id="settings-pane-samba" role="tabpanel" style="display:none;">
          <p style="margin:0 0 10px; font-size:12px; color:#8B949E;">
            Manage authenticated users for the <code>/storage</code> Samba network share. All files in <code>/storage</code> are permission-masked so authorized users have full read, write, and delete access.
          </p>
          <div class="settings-split">
            <div class="settings-subcard">
              <h3>Authorized Samba Users</h3>
              <ul class="user-list" id="samba-users-list" aria-label="Authorized Samba users"></ul>
              <div style="margin-top:10px;">
                <button type="button" class="btn-danger" id="btn-samba-remove">✕ Remove Selected User</button>
              </div>
            </div>
            <div class="settings-subcard">
              <h3>Add User / Update Password</h3>
              <div class="settings-field" style="margin-bottom:10px;">
                <label for="samba-username">Username</label>
                <input type="text" id="samba-username" class="text-input mono-input" placeholder="e.g. studio_engineer" maxlength="31" autocomplete="off">
              </div>
              <div class="settings-field" style="margin-bottom:10px;">
                <label for="samba-password">Password (min 4 chars)</label>
                <input type="password" id="samba-password" class="text-input mono-input" placeholder="Minimum 4 characters" autocomplete="new-password">
              </div>
              <div class="settings-field" style="margin-bottom:12px;">
                <label for="samba-password-confirm">Confirm Password</label>
                <input type="password" id="samba-password-confirm" class="text-input mono-input" placeholder="Confirm password" autocomplete="new-password">
              </div>
              <div class="settings-btn-group">
                <button type="button" class="btn-success" id="btn-samba-add">+ Add New User</button>
                <button type="button" class="btn-subtle" id="btn-samba-passwd">Update Password</button>
              </div>
              <div class="settings-feedback" id="samba-feedback" role="status"></div>
            </div>
          </div>
        </div>

        <!-- Sub-Tab 4: Remote Producer, Fail2Ban & SSL Setup -->
        <div id="settings-pane-remote" role="tabpanel" style="display:none;">
          <div class="settings-split" style="margin-top:0;">
            <!-- Session & QR Card -->
            <div class="settings-subcard">
              <h3>1. Session Access, QR Code &amp; Rotation</h3>
              <div class="qr-session-row">
                <div class="qr-preview-box">
                  <img id="admin-qr-img" alt="Remote Producer Session QR Code" src="">
                </div>
                <div style="flex:1 1 180px; display:flex; flex-direction:column; gap:8px;">
                  <div style="font-size:13px; font-weight:700; color:#79C0FF;" id="admin-session-id">Session ID: --</div>
                  <div>
                    <div style="font-size:11px; color:#8B949E; margin-bottom:3px;">SESSION PASSCODE (PIN)</div>
                    <span class="session-cred-pin" id="admin-session-pin">------</span>
                  </div>
                  <div style="font-size:12px; color:#8B949E;" id="admin-clients-count">Connected Producers: 0</div>
                  <div>
                    <button type="button" class="btn-subtle" id="btn-admin-rotate-session">↻ New Session &amp; Rotate Passcode</button>
                  </div>
                </div>
              </div>
              <div class="settings-field" style="margin-top:12px;">
                <label for="admin-session-url">Producer Invite URL (HTTPS)</label>
                <div class="input-row">
                  <input type="text" id="admin-session-url" class="text-input mono-input" readonly>
                  <button type="button" class="btn-subtle" id="btn-copy-session-url">Copy</button>
                </div>
              </div>
            </div>

            <!-- Privacy, Permissions & Fail2Ban Card -->
            <div class="settings-subcard">
              <h3>2. Privacy, Permissions &amp; Fail2Ban</h3>
              <div class="control-row" style="margin-top:0; margin-bottom:8px;">
                <label class="switch-label" for="set-send-talent-mic">
                  <input type="checkbox" id="set-send-talent-mic" class="switch-input" role="switch">
                  <span>Send Talent Mic Live to Remote Producer</span>
                </label>
              </div>
              <div class="control-row" style="margin-top:0; margin-bottom:8px;">
                <label class="switch-label" for="set-allow-project-rename">
                  <input type="checkbox" id="set-allow-project-rename" class="switch-input" role="switch">
                  <span>Allow Guest Producer to Update Project Name</span>
                </label>
              </div>
              <div class="control-row" style="margin-top:0; margin-bottom:12px;">
                <label class="switch-label" for="set-allow-guest-downloads">
                  <input type="checkbox" id="set-allow-guest-downloads" class="switch-input" role="switch">
                  <span>Allow Session Guests to Download Active Project Files</span>
                </label>
              </div>
              <div class="settings-inline-pair" style="margin-bottom:10px;">
                <div class="settings-field">
                  <label for="set-max-fails">Max Login Fails (1–20)</label>
                  <input type="number" id="set-max-fails" class="text-input mono-input" min="1" max="20" value="5">
                </div>
                <div class="settings-field">
                  <label for="set-ban-minutes">Base Ban (minutes)</label>
                  <input type="number" id="set-ban-minutes" class="text-input mono-input" min="1" max="1440" value="15">
                </div>
              </div>
              <div class="settings-inline-pair" style="margin-bottom:10px;">
                <div class="settings-field">
                  <label for="set-trusted-proxies">Trusted Reverse Proxies</label>
                  <input type="text" id="set-trusted-proxies" class="text-input mono-input" placeholder="127.0.0.1, ::1">
                </div>
                <div class="settings-field">
                  <label for="set-server-port">HTTPS Server Port</label>
                  <input type="number" id="set-server-port" class="text-input mono-input" min="1024" max="65535" value="8443">
                </div>
              </div>
              <div class="settings-btn-group">
                <button type="button" class="btn-save-inline" id="btn-save-remote-settings">Save Security &amp; Privacy</button>
                <button type="button" class="btn-subtle" id="btn-admin-unban">Unlock IPs (0)</button>
              </div>
              <div class="settings-feedback" id="remote-settings-feedback" role="status"></div>
            </div>
          </div>

          <!-- SSL Certificate Card -->
          <div class="settings-subcard" style="margin-top:14px;">
            <h3>3. SSL / TLS Certificate Management</h3>
            <div class="info-box mono-pre" id="admin-ssl-summary" style="margin-top:0; margin-bottom:12px;">Checking SSL certificate...</div>
            <div class="settings-btn-group" style="margin-bottom:12px;">
              <button type="button" class="btn-subtle" id="btn-ssl-import">Import Issued Cert (/storage/ssl)</button>
              <button type="button" class="btn-subtle" id="btn-ssl-regen">↺ Regenerate Self-Signed Cert</button>
            </div>
            <div class="settings-form-grid">
              <div class="settings-field">
                <label for="set-ssl-cert-path">Custom Certificate Path (.pem / .crt)</label>
                <input type="text" id="set-ssl-cert-path" class="text-input mono-input" placeholder="Optional custom fullchain/cert.pem path">
              </div>
              <div class="settings-field">
                <label for="set-ssl-key-path">Custom Private Key Path (.key / .pem)</label>
                <input type="text" id="set-ssl-key-path" class="text-input mono-input" placeholder="Optional custom privkey/key.pem path">
              </div>
            </div>
            <div style="margin-top:10px;">
              <button type="button" class="btn-subtle" id="btn-ssl-custom">Install &amp; Apply Custom Cert Paths</button>
            </div>
            <div class="settings-feedback" id="ssl-feedback" role="status"></div>
          </div>
        </div>

        <!-- Sub-Tab 5: Web UI Local Logins -->
        <div id="settings-pane-webusers" role="tabpanel" style="display:none;">
          <p style="margin:0 0 10px; font-size:12px; color:#8B949E;">
            Manage defined local Web UI accounts for standing access without needing the temporary Session ID and 6-digit PIN.
            <strong>Admin</strong> accounts have full access to remote studio settings; <strong>Producer</strong> accounts have standing project and script access only.
          </p>
          <div class="settings-split">
            <div class="settings-subcard">
              <h3>Defined Local Web UI Accounts</h3>
              <ul class="user-list" id="web-users-list" aria-label="Defined local Web UI accounts"></ul>
              <div style="margin-top:10px;">
                <button type="button" class="btn-danger" id="btn-webuser-remove">✕ Remove Selected Account</button>
              </div>
            </div>
            <div class="settings-subcard">
              <h3>Add Account / Update Password</h3>
              <div class="settings-field" style="margin-bottom:10px;">
                <label for="webuser-username">Username</label>
                <input type="text" id="webuser-username" class="text-input mono-input" placeholder="e.g. producer" maxlength="32" autocomplete="off">
              </div>
              <div class="settings-field" style="margin-bottom:10px;">
                <label for="webuser-role">Account Role</label>
                <select id="webuser-role" class="select-input">
                  <option value="admin">Admin (Full Remote Settings, Projects, Scripts &amp; Downloads)</option>
                  <option value="producer">Producer (Standing Projects &amp; Scripts)</option>
                </select>
              </div>
              <div class="control-row" style="margin-top:0; margin-bottom:10px;">
                <label class="switch-label" for="webuser-allow-downloads">
                  <input type="checkbox" id="webuser-allow-downloads" class="switch-input" role="switch" checked disabled>
                  <span>Allow File Explorer &amp; Downloads</span>
                </label>
              </div>
              <div class="settings-field" style="margin-bottom:10px;">
                <label for="webuser-password">Password (min 6 chars)</label>
                <input type="password" id="webuser-password" class="text-input mono-input" placeholder="Minimum 6 characters" autocomplete="new-password">
              </div>
              <div class="settings-field" style="margin-bottom:12px;">
                <label for="webuser-password-confirm">Confirm Password</label>
                <input type="password" id="webuser-password-confirm" class="text-input mono-input" placeholder="Confirm password" autocomplete="new-password">
              </div>
              <div class="settings-btn-group">
                <button type="button" class="btn-success" id="btn-webuser-add">+ Add Local Login</button>
                <button type="button" class="btn-subtle" id="btn-webuser-save-perms">Save Permissions</button>
                <button type="button" class="btn-subtle" id="btn-webuser-passwd">Update Password</button>
              </div>
              <div class="settings-feedback" id="webusers-feedback" role="status"></div>
            </div>
          </div>
        </div>

        <!-- Sub-Tab 6: System & Software Updates -->
        <div id="settings-pane-system" role="tabpanel" style="display:none;">
          <div class="info-box info-warn" id="update-rec-lock-banner" style="display:none; margin-top:0; margin-bottom:12px;">
            ⚠ Recording is currently active or paused. Software updates cannot be run until recording stops.
          </div>

          <div class="settings-subcard">
            <h3>1. Software Update (Git Pull &amp; install.sh)</h3>
            <p style="margin:0 0 10px; font-size:12px; color:#8B949E;">
              Pulls the latest commits from the configured Git repository (<code>git pull --ff-only</code>) and runs <code>install.sh</code> in a detached background process so the update finishes even when the studio service restarts.
            </p>
            <div class="info-box mono-pre" id="admin-update-summary" style="margin-top:0; margin-bottom:10px;">Loading repository status...</div>
            <div class="info-box info-blue mono-pre" id="admin-update-commits" style="display:none; margin-top:0; margin-bottom:10px;"></div>
            <div class="settings-btn-group">
              <button type="button" class="btn-subtle" id="btn-update-check">↻ Check for Updates</button>
              <button type="button" class="btn-success" id="btn-update-run">⬇ Update Repo &amp; Run install.sh</button>
              <button type="button" class="btn-subtle" id="btn-update-reload" style="display:none;">↻ Reload Web UI</button>
            </div>
            <div class="settings-feedback" id="update-feedback" role="status"></div>
          </div>

          <div class="settings-subcard" style="margin-top:14px;">
            <h3>2. Git Repository Path</h3>
            <div class="settings-field">
              <label for="set-git-repo-path">Local Checkout Directory (must contain .git and install.sh; leave blank for auto-detect)</label>
              <div class="input-row">
                <input type="text" id="set-git-repo-path" class="text-input mono-input" placeholder="Auto-detected (e.g. /root/Alpine-Recording-Station)">
                <button type="button" class="btn-subtle" id="btn-save-repo-path">Save Path</button>
                <button type="button" class="btn-subtle" id="btn-reset-repo-path">Auto-Detect</button>
              </div>
            </div>
            <div class="settings-feedback" id="repo-path-feedback" role="status"></div>
          </div>

          <div class="settings-subcard" style="margin-top:14px;">
            <h3>3. Live Update Log</h3>
            <pre id="admin-update-log" class="update-log-box mono-pre">No update log yet.</pre>
          </div>
        </div>
      </div>
    </div>
  </section>
</main>

<dialog id="confirm-dialog" class="confirm-dialog" aria-labelledby="confirm-dialog-title">
  <h3 id="confirm-dialog-title">Confirm Action</h3>
  <p id="confirm-dialog-message"></p>
  <div class="dialog-actions">
    <button type="button" class="btn-subtle" id="confirm-dialog-cancel">Cancel</button>
    <button type="button" class="btn-danger" id="confirm-dialog-ok">Confirm</button>
  </div>
</dialog>

<script nonce="{csp_nonce}">
(function() {{
  "use strict";

  let isAuthenticated = {auth_str};
  let authKind = {safe_js_auth_kind};
  let authUser = {safe_js_auth_user};
  let authRole = {safe_js_auth_role};
  let canDownloadFiles = {can_download_str};
  const hasLocalUsers = {has_local_users_str};
  function isAdminUser() {{
    return authKind === "local" && authRole === "admin";
  }}
  const initialError = {safe_js_initial_error};
  const initialRetryAfter = {safe_js_retry_after};
  let lockoutTimer = null;
  let lockoutUntilMs = 0;
  let activeNavTab = "console";
  let editingScriptProject = "";
  let scriptLoadSeq = 0;
  let cachedProjects = [];

  // Immediately strip sensitive URL query parameters (e.g. ?token= or ?session=) from browser bar/history
  if (window.location.search && window.history && window.history.replaceState) {{
    window.history.replaceState({{}}, document.title, window.location.pathname || "/");
  }}

  let ws = null;
  let reconnectTimer = null;
  let pingInterval = null;
  let lastPingTs = 0;

  // Audio playback (Talent -> Producer)
  let audioCtx = null;
  let monitorGainNode = null;
  let nextPlayTime = 0;
  let listenEnabled = true;
  let monitorVolume = 1.0;

  // Producer Mic capture (Producer -> Talent Talkback: latch when idle, push-to-talk when recording)
  let micStream = null;
  let micSourceNode = null;
  let micProcessorNode = null;
  let talkbackPressed = false;
  let talkbackDesired = false;
  let talkbackLatched = false;
  let talkbackHoldActive = false;
  let talkbackPressTs = 0;
  let lastTalkbackActionTs = 0;
  let latestIsRecording = false;
  let latestIsRecordPaused = false;
  let latestIsAutoPaused = false;

  // Latest VU state
  let latestVu = {{
    rms_db: -60.0,
    peak_db: -60.0,
    peak_hold_db: -60.0,
    clipped: false,
    channel_peaks: [-60.0, -60.0],
    channel_rms: [-60.0, -60.0],
    channel_peak_holds: [-60.0, -60.0]
  }};
  let latestStudioMode = true;
  let latestChannels = 2;
  let latestToneHz = 1000.0;
  let latestPressToneSec = 1.0;
  let latestReleaseToneSec = 0.5;
  let latestProjectName = {safe_js_project};
  let latestActiveProjectFolder = {safe_js_active_project_folder};
  let latestAllowProjectRename = false;
  let lastObservedLocalTbActive = null;
  let activeToneOsc = null;
  let activeToneGain = null;

  const loginView = document.getElementById("login-view");
  const consoleView = document.getElementById("console-view");
  const loginForm = document.getElementById("login-form");
  const loginError = document.getElementById("login-error");
  const loginModeInput = document.getElementById("login-mode-input");
  const btnModeSession = document.getElementById("btn-mode-session");
  const btnModeLocal = document.getElementById("btn-mode-local");
  const loginHeading = document.getElementById("login-heading");
  const loginDesc = document.getElementById("login-desc");
  const lblLoginId = document.getElementById("lbl-login-id");
  const lblLoginPass = document.getElementById("lbl-login-pass");
  const sessionInput = document.getElementById("session-id-input");
  const passInput = document.getElementById("session-passcode");
  const btnTogglePass = document.getElementById("btn-toggle-pass");
  const btnLoginSubmit = document.getElementById("btn-login-submit");
  const btnLogout = document.getElementById("btn-logout");

  const navTabConsole = document.getElementById("nav-tab-console");
  const navTabScript = document.getElementById("nav-tab-script");
  const navTabProjects = document.getElementById("nav-tab-projects");
  const navTabFiles = document.getElementById("nav-tab-files");
  const navTabSettings = document.getElementById("nav-tab-settings");
  const panelConsole = document.getElementById("panel-console");
  const panelScript = document.getElementById("panel-script");
  const panelProjects = document.getElementById("panel-projects");
  const panelFiles = document.getElementById("panel-files");
  const panelSettings = document.getElementById("panel-settings");
  const scriptProjectSelect = document.getElementById("script-project-select");
  const btnReloadScript = document.getElementById("btn-reload-script");
  const scriptEditor = document.getElementById("script-editor");
  const btnSaveScript = document.getElementById("btn-save-script");
  const scriptStatusMsg = document.getElementById("script-status-msg");
  const newProjectNameInput = document.getElementById("new-project-name");
  const btnCreateProject = document.getElementById("btn-create-project");
  const btnCreateActivateProject = document.getElementById("btn-create-activate-project");
  const btnRefreshProjects = document.getElementById("btn-refresh-projects");
  const projectsFeedback = document.getElementById("projects-feedback");
  const projectsTbody = document.getElementById("projects-tbody");

  const hdrConn = document.getElementById("hdr-conn");
  const hdrSession = document.getElementById("hdr-session");
  const hdrProject = document.getElementById("hdr-project");
  const btnEditProject = document.getElementById("btn-edit-project");
  const projectEditBar = document.getElementById("project-edit-bar");
  const projectNameInput = document.getElementById("project-name-input");
  const btnSaveProject = document.getElementById("btn-save-project");
  const btnCancelProject = document.getElementById("btn-cancel-project");
  const projectEditFeedback = document.getElementById("project-edit-feedback");

  const studioDeck = document.getElementById("studio-deck");
  const stateBanner = document.getElementById("state-banner");
  const modeSummary = document.getElementById("mode-summary");
  const timerDisplay = document.getElementById("timer-display");
  const talentFeedBadge = document.getElementById("talent-feed-badge");
  const takeSummary = document.getElementById("take-summary");
  const storageSummary = document.getElementById("storage-summary");
  const vuReadout = document.getElementById("vu-readout");
  const vuCanvas = document.getElementById("vu-canvas");

  const chkListen = document.getElementById("chk-listen-talent");
  const sliderVolume = document.getElementById("monitor-volume");
  const lblVolume = document.getElementById("monitor-volume-val");

  const btnTalkback = document.getElementById("btn-talkback");
  const talkbackModeBadge = document.getElementById("talkback-mode-badge");
  const talkbackHint = document.getElementById("talkback-hint");
  const rttReadout = document.getElementById("rtt-readout");

  function formatLockoutDuration(totalSec) {{
    const sec = Math.max(1, Math.floor(Number(totalSec) || 1));
    const hrs = Math.floor(sec / 3600);
    const mins = Math.floor((sec % 3600) / 60);
    const rem = sec % 60;
    if (hrs > 0) return hrs + "h " + mins + "m " + rem + "s";
    if (mins > 0) return mins + "m " + rem + "s";
    return rem + "s";
  }}

  function stopLockoutCountdown() {{
    if (lockoutTimer) {{
      clearInterval(lockoutTimer);
      lockoutTimer = null;
    }}
    lockoutUntilMs = 0;
    btnLoginSubmit.disabled = false;
  }}

  function startLockoutCountdown(seconds, baseMsg) {{
    stopLockoutCountdown();
    const secs = Math.max(1, Number(seconds) || 60);
    lockoutUntilMs = Date.now() + secs * 1000;
    btnLoginSubmit.disabled = true;

    const raw = (baseMsg || "Too many failed login attempts").trim();
    const marker = raw.toLowerCase().indexOf("try again in");
    let prefix = marker >= 0 ? raw.slice(0, marker).trim() : raw;
    while (prefix.endsWith(".")) {{
      prefix = prefix.slice(0, -1).trim();
    }}
    if (!prefix) {{
      prefix = "Too many failed login attempts";
    }}

    function tick() {{
      const rem = Math.max(0, Math.ceil((lockoutUntilMs - Date.now()) / 1000));
      if (rem <= 0) {{
        stopLockoutCountdown();
        loginError.textContent = "Lockout expired. Verify your Session ID and Passcode before trying again.";
        loginError.style.display = "block";
        return;
      }}
      loginError.textContent = prefix + ". Try again in " + formatLockoutDuration(rem) + ".";
      loginError.style.display = "block";
    }}
    tick();
    lockoutTimer = setInterval(tick, 1000);
  }}

  function setLoginMode(mode) {{
    const isLocal = mode === "local";
    loginModeInput.value = isLocal ? "local" : "session";
    btnModeSession.className = isLocal ? "tab-btn" : "tab-btn active";
    btnModeSession.setAttribute("aria-selected", isLocal ? "false" : "true");
    btnModeLocal.className = isLocal ? "tab-btn active" : "tab-btn";
    btnModeLocal.setAttribute("aria-selected", isLocal ? "true" : "false");
    if (isLocal) {{
      loginHeading.textContent = "Local Studio Account Login";
      loginDesc.textContent = "Sign in with a defined local Web UI account for standing access to all studio projects, script editing, and live producer monitoring.";
      lblLoginId.textContent = "USERNAME";
      sessionInput.placeholder = "Enter local username";
      lblLoginPass.textContent = "PASSWORD";
      passInput.placeholder = "Enter account password";
      passInput.inputMode = "text";
      btnLoginSubmit.textContent = "Sign In to Studio";
    }} else {{
      loginHeading.textContent = "Join Guided VO Session";
      loginDesc.textContent = "Authenticate with the Studio Session ID and 6-digit Session Passcode displayed on the studio's Remote Producer setup screen, or scan the session QR code.";
      lblLoginId.textContent = "STUDIO SESSION ID";
      sessionInput.placeholder = "e.g. ARS-1A2B";
      lblLoginPass.textContent = "SESSION PASSCODE (6-DIGIT PIN)";
      passInput.placeholder = "Enter 6-digit passcode";
      passInput.inputMode = "numeric";
      btnLoginSubmit.textContent = "Connect to Studio Session";
    }}
  }}
  btnModeSession.addEventListener("click", function() {{ setLoginMode("session"); }});
  btnModeLocal.addEventListener("click", function() {{ setLoginMode("local"); }});

  function switchNavTab(tabName) {{
    if (tabName === "settings" && !isAdminUser()) {{
      tabName = "console";
    }}
    if (tabName === "files" && !canDownloadFiles) {{
      tabName = "console";
    }}
    activeNavTab = tabName;
    const isConsole = tabName === "console";
    const isScript = tabName === "script";
    const isProjects = tabName === "projects";
    const isFiles = tabName === "files";
    const isSettings = tabName === "settings";
    panelConsole.style.display = isConsole ? "block" : "none";
    panelScript.style.display = isScript ? "block" : "none";
    panelProjects.style.display = isProjects ? "block" : "none";
    panelFiles.style.display = isFiles ? "block" : "none";
    panelSettings.style.display = isSettings ? "block" : "none";
    navTabConsole.className = isConsole ? "tab-btn active" : "tab-btn";
    navTabConsole.setAttribute("aria-selected", isConsole ? "true" : "false");
    navTabScript.className = isScript ? "tab-btn active" : "tab-btn";
    navTabScript.setAttribute("aria-selected", isScript ? "true" : "false");
    navTabProjects.className = isProjects ? "tab-btn active" : "tab-btn";
    navTabProjects.setAttribute("aria-selected", isProjects ? "true" : "false");
    navTabFiles.className = isFiles ? "tab-btn active" : "tab-btn";
    navTabFiles.setAttribute("aria-selected", isFiles ? "true" : "false");
    navTabSettings.className = isSettings ? "tab-btn active" : "tab-btn";
    navTabSettings.setAttribute("aria-selected", isSettings ? "true" : "false");
    if (isScript) {{
      loadScriptForProject(editingScriptProject || latestActiveProjectFolder || latestProjectName || "");
    }} else if (isProjects && authKind === "local") {{
      refreshProjectsList();
    }} else if (isFiles && canDownloadFiles) {{
      loadFilesDirectory(currentFilesPath);
    }} else if (isSettings && isAdminUser()) {{
      loadAdminSettings(false);
    }}
  }}
  navTabConsole.addEventListener("click", function() {{ switchNavTab("console"); }});
  navTabScript.addEventListener("click", function() {{ switchNavTab("script"); }});
  navTabProjects.addEventListener("click", function() {{ switchNavTab("projects"); }});
  navTabFiles.addEventListener("click", function() {{ switchNavTab("files"); }});
  navTabSettings.addEventListener("click", function() {{ switchNavTab("settings"); }});

  function showView(authenticated) {{
    isAuthenticated = authenticated;
    if (authenticated) {{
      stopLockoutCountdown();
      loginError.style.display = "none";
      loginView.style.display = "none";
      consoleView.style.display = "block";
      btnLogout.style.display = "inline-block";
      navTabProjects.style.display = (authKind === "local") ? "inline-block" : "none";
      navTabFiles.style.display = canDownloadFiles ? "inline-block" : "none";
      navTabSettings.style.display = isAdminUser() ? "inline-block" : "none";
      if (authKind === "local") {{
        refreshProjectsList();
      }}
      populateScriptProjectSelect();
      connectWebSocket();
    }} else {{
      authKind = "";
      authUser = "";
      authRole = "";
      canDownloadFiles = false;
      editingScriptProject = "";
      latestProjectName = "";
      latestActiveProjectFolder = "";
      cachedProjects = [];
      closeFileAudioPreview();
      loginView.style.display = "block";
      consoleView.style.display = "none";
      btnLogout.style.display = "none";
      navTabProjects.style.display = "none";
      navTabFiles.style.display = "none";
      navTabSettings.style.display = "none";
      if (activeNavTab === "settings" || activeNavTab === "projects" || activeNavTab === "files") {{
        switchNavTab("console");
      }}
      hdrSession.textContent = "Session: Auth Required";
      hdrProject.textContent = "Project: --";
      hdrConn.textContent = "● Auth Required";
      hdrConn.className = "badge badge-conn-warn";
    }}
  }}

  // Clear stale inline login error as soon as the user edits credentials (unless Fail2Ban lockout is active)
  function clearErrorOnEdit() {{
    if (Date.now() >= lockoutUntilMs && loginError.style.display !== "none") {{
      loginError.style.display = "none";
    }}
  }}
  sessionInput.addEventListener("input", clearErrorOnEdit);
  passInput.addEventListener("input", clearErrorOnEdit);

  // Password show/hide toggle
  btnTogglePass.addEventListener("click", function() {{
    const showing = passInput.type === "text";
    passInput.type = showing ? "password" : "text";
    btnTogglePass.textContent = showing ? "Show" : "Hide";
    btnTogglePass.setAttribute("aria-pressed", showing ? "false" : "true");
  }});

  // Login submit handler
  loginForm.addEventListener("submit", async function(ev) {{
    ev.preventDefault();
    if (Date.now() < lockoutUntilMs) {{
      return;
    }}
    loginError.style.display = "none";
    btnLoginSubmit.disabled = true;
    const modeVal = loginModeInput.value || "session";
    const sessionVal = sessionInput.value;
    const passVal = passInput.value;
    const inviteVal = document.getElementById("invite-token-input").value;
    try {{
      const resp = await fetch("/api/login", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          login_mode: modeVal,
          session_id: sessionVal,
          username: sessionVal,
          password: passVal,
          invite_token: inviteVal
        }})
      }});
      let data = {{}};
      try {{
        data = await resp.json();
      }} catch (_e) {{}}

      if (resp.ok && data.ok) {{
        authKind = data.auth_kind || "session";
        authUser = data.username || "";
        authRole = data.role || "";
        canDownloadFiles = Boolean(data.can_download_files);
        // Clean token from URL bar for security
        if (window.history && window.history.replaceState) {{
          window.history.replaceState({{}}, document.title, "/");
        }}
        showView(true);
      }} else if (resp.status === 429) {{
        const headerRetry = parseInt(resp.headers.get("Retry-After") || "60", 10);
        const retrySec = Number(data.retry_after) || (Number.isFinite(headerRetry) ? headerRetry : 60);
        startLockoutCountdown(retrySec, data.error || "Too many failed login attempts");
      }} else {{
        const remSuffix = (typeof data.attempts_remaining === "number")
          ? (" (" + data.attempts_remaining + " attempt" + (data.attempts_remaining === 1 ? "" : "s") + " left before temporary lockout)")
          : "";
        loginError.textContent = (data.error || "Authentication failed.") + remSuffix;
        loginError.style.display = "block";
        btnLoginSubmit.disabled = false;
      }}
    }} catch (err) {{
      loginError.textContent = "Network error connecting to studio.";
      loginError.style.display = "block";
      btnLoginSubmit.disabled = false;
    }}
  }});

  btnLogout.addEventListener("click", async function() {{
    stopMicCapture();
    if (ws) {{
      ws.close();
      ws = null;
    }}
    try {{
      await fetch("/api/logout", {{ method: "POST" }});
    }} catch (_e) {{}}
    showView(false);
  }});

  // Audio Context & Low-Latency Playback
  function ensureAudioContext() {{
    if (!audioCtx) {{
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) {{
        audioCtx = new Ctx({{ latencyHint: "interactive", sampleRate: 24000 }});
        monitorGainNode = audioCtx.createGain();
        monitorGainNode.gain.value = monitorVolume;
        monitorGainNode.connect(audioCtx.destination);
      }}
    }}
    if (audioCtx && audioCtx.state === "suspended") {{
      audioCtx.resume();
    }}
  }}

  document.body.addEventListener("pointerdown", ensureAudioContext, {{ passive: true }});

  chkListen.addEventListener("change", function() {{
    listenEnabled = Boolean(chkListen.checked);
    sendJson({{ type: "listen_state", enabled: listenEnabled }});
  }});

  function updateSliderProgress(slider) {{
    const min = parseFloat(slider.min || "0");
    const max = parseFloat(slider.max || "100");
    const val = parseFloat(slider.value || "0");
    const pct = ((val - min) / (max - min)) * 100;
    slider.style.setProperty("--progress", pct.toFixed(1) + "%");
  }}
  updateSliderProgress(sliderVolume);

  sliderVolume.addEventListener("input", function() {{
    updateSliderProgress(sliderVolume);
    const pct = parseInt(sliderVolume.value, 10);
    lblVolume.textContent = pct + "%";
    monitorVolume = pct / 100.0;
    if (monitorGainNode) {{
      monitorGainNode.gain.value = monitorVolume;
    }}
  }});

  // Push-to-Talk Talkback Capture (Producer -> Talent)
  async function ensureMicCapture() {{
    ensureAudioContext();
    if (micStream) {{
      return true;
    }}
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
      talkbackHint.textContent = "Microphone access unavailable in this browser.";
      return false;
    }}
    try {{
      micStream = await navigator.mediaDevices.getUserMedia({{
        audio: {{
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1
        }},
        video: false
      }});
      micSourceNode = audioCtx.createMediaStreamSource(micStream);
      micProcessorNode = audioCtx.createScriptProcessor(1024, 1, 1);
      micProcessorNode.onaudioprocess = function(ev) {{
        if (!talkbackPressed) {{
          return;
        }}
        if (!ws || ws.readyState !== WebSocket.OPEN) {{
          return;
        }}
        const input = ev.inputBuffer.getChannelData(0);
        const srDiv100 = Math.round(ev.inputBuffer.sampleRate / 100);
        const buf = new ArrayBuffer(4 + input.length * 2);
        const view = new DataView(buf);
        view.setUint8(0, 0x02);
        view.setUint8(1, 0x00);
        view.setUint16(2, srDiv100, true);
        let offset = 4;
        for (let i = 0; i < input.length; i++) {{
          let s = Math.max(-1, Math.min(1, input[i]));
          view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
          offset += 2;
        }}
        ws.send(buf);
      }};
      micSourceNode.connect(micProcessorNode);
      micProcessorNode.connect(audioCtx.destination);
      return true;
    }} catch (err) {{
      talkbackHint.textContent = "Microphone permission denied by browser.";
      return false;
    }}
  }}

  function stopMicCapture() {{
    talkbackPressed = false;
    talkbackLatched = false;
    talkbackHoldActive = false;
    if (micProcessorNode) {{
      try {{ micProcessorNode.disconnect(); }} catch (_e) {{}}
      micProcessorNode = null;
    }}
    if (micSourceNode) {{
      try {{ micSourceNode.disconnect(); }} catch (_e) {{}}
      micSourceNode = null;
    }}
    if (micStream) {{
      micStream.getTracks().forEach(function(t) {{ t.stop(); }});
      micStream = null;
    }}
    refreshMicAndTalkbackUi();
  }}

  function refreshMicAndTalkbackUi() {{
    btnTalkback.setAttribute("aria-pressed", talkbackPressed ? "true" : "false");
    if (latestIsRecording) {{
      if (talkbackModeBadge) {{
        talkbackModeBadge.textContent = "PUSH-TO-TALK";
        talkbackModeBadge.className = talkbackPressed ? "badge badge-conn-warn" : "badge badge-conn-ok";
      }}
      if (talkbackPressed) {{
        btnTalkback.className = "btn-talkback talkback-live";
        btnTalkback.textContent = "⚡ TALKBACK — HOLD TO PROMPT TALENT [Hold T or Space]";
        talkbackHint.textContent = "⚡ Push-to-Talk active — release button or [T] / [Space] to end";
      }} else {{
        btnTalkback.className = "btn-talkback";
        btnTalkback.textContent = "◉ TALKBACK — HOLD TO PROMPT TALENT [Hold T or Space]";
        talkbackHint.textContent = "Recording active: Hold Talkback button or [T] / [Space] for momentary Push-to-Talk";
      }}
    }} else {{
      if (talkbackModeBadge) {{
        talkbackModeBadge.textContent = talkbackLatched ? "LATCHED ON AIR" : "LATCH / TOGGLE (IDLE)";
        talkbackModeBadge.className = talkbackLatched ? "badge badge-conn-warn" : "badge badge-conn-ok";
      }}
      if (talkbackPressed) {{
        btnTalkback.className = "btn-talkback talkback-live";
        btnTalkback.textContent = "⚡ TALKBACK — CLICK OR PRESS [T / SPACE]";
        talkbackHint.textContent = "⚡ Talkback latched ON — click or press [T] / [Space] to unlatch (auto-unlatches when recording starts)";
      }} else {{
        btnTalkback.className = "btn-talkback";
        btnTalkback.textContent = "◉ TALKBACK — CLICK OR PRESS [T / SPACE]";
        talkbackHint.textContent = "Idle: Click or press [T] / [Space] to latch Talkback ON or OFF (auto-unlatches to PTT when recording starts)";
      }}
    }}
  }}

  function playHeadsetTalkbackTone(isPress) {{
    ensureAudioContext();
    if (!audioCtx) {{
      return;
    }}
    if (activeToneOsc) {{
      try {{ activeToneOsc.stop(); }} catch (_e) {{}}
      try {{ activeToneOsc.disconnect(); }} catch (_e) {{}}
      activeToneOsc = null;
    }}
    if (activeToneGain) {{
      try {{ activeToneGain.disconnect(); }} catch (_e) {{}}
      activeToneGain = null;
    }}
    const durSec = Number(isPress ? latestPressToneSec : latestReleaseToneSec);
    const freqHz = Number(latestToneHz) || 1000.0;
    if (!(durSec > 0) || !(freqHz > 0)) {{
      return;
    }}
    const now = audioCtx.currentTime;
    const fadeSec = Math.min(0.005, durSec * 0.25);
    const peakGain = Math.max(0.25, monitorVolume) * 0.5;
    const osc = audioCtx.createOscillator();
    const toneGain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(freqHz, now);
    toneGain.gain.setValueAtTime(0.0001, now);
    toneGain.gain.linearRampToValueAtTime(peakGain, now + fadeSec);
    if (durSec > fadeSec * 2) {{
      toneGain.gain.setValueAtTime(peakGain, now + durSec - fadeSec);
    }}
    toneGain.gain.linearRampToValueAtTime(0.0001, now + durSec);
    osc.connect(toneGain);
    toneGain.connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + durSec);
    activeToneOsc = osc;
    activeToneGain = toneGain;
    osc.onended = function() {{
      if (activeToneOsc === osc) {{
        activeToneOsc = null;
        activeToneGain = null;
      }}
    }};
  }}

  async function setTalkbackActive(active, latchedMode) {{
    const wantLatched = Boolean(latchedMode) && !latestIsRecording;
    talkbackDesired = Boolean(active);
    lastTalkbackActionTs = performance.now();
    if (active) {{
      const ok = await ensureMicCapture();
      if (!ok || !talkbackDesired) {{
        talkbackPressed = false;
        talkbackLatched = false;
        talkbackHoldActive = false;
        refreshMicAndTalkbackUi();
        return;
      }}
      if (talkbackPressed && talkbackLatched === wantLatched) {{
        return;
      }}
      const wasPressed = talkbackPressed;
      talkbackPressed = true;
      talkbackLatched = wantLatched;
      lastTalkbackActionTs = performance.now();
      if (!wasPressed && !lastObservedLocalTbActive) {{
        playHeadsetTalkbackTone(true);
      }}
      sendJson({{ type: "talkback", active: true, latched: talkbackLatched }});
      refreshMicAndTalkbackUi();
    }} else {{
      if (!talkbackPressed && !talkbackLatched) {{
        return;
      }}
      const wasPressed = talkbackPressed;
      talkbackPressed = false;
      talkbackLatched = false;
      talkbackHoldActive = false;
      lastTalkbackActionTs = performance.now();
      if (wasPressed && !lastObservedLocalTbActive) {{
        playHeadsetTalkbackTone(false);
      }}
      sendJson({{ type: "talkback", active: false, latched: false }});
      refreshMicAndTalkbackUi();
    }}
  }}

  function handleTalkbackPress() {{
    if (latestIsRecording && latestIsRecordPaused && !latestIsAutoPaused) {{
      return;
    }}
    talkbackPressTs = performance.now();
    if (!latestIsRecording) {{
      // Idle / Not Recording: click toggles latch; holding acts as momentary PTT
      if (talkbackPressed) {{
        talkbackHoldActive = false;
        setTalkbackActive(false, false);
      }} else {{
        talkbackHoldActive = true;
        setTalkbackActive(true, true);
      }}
    }} else {{
      // Recording: momentary Push-to-Talk (PTT)
      talkbackHoldActive = true;
      setTalkbackActive(true, false);
    }}
  }}

  function handleTalkbackRelease() {{
    const heldMs = performance.now() - talkbackPressTs;
    talkbackHoldActive = false;
    if (!latestIsRecording && talkbackLatched && heldMs < 250) {{
      // Quick click/tap (< 250ms) when idle keeps Talkback latched ON until clicked again
      refreshMicAndTalkbackUi();
      return;
    }}
    if (talkbackPressed || talkbackDesired) {{
      setTalkbackActive(false, false);
    }}
  }}

  btnTalkback.addEventListener("pointerdown", function(ev) {{
    ev.preventDefault();
    try {{ btnTalkback.setPointerCapture(ev.pointerId); }} catch (_e) {{}}
    handleTalkbackPress();
  }});
  btnTalkback.addEventListener("pointerup", function(ev) {{
    ev.preventDefault();
    try {{ btnTalkback.releasePointerCapture(ev.pointerId); }} catch (_e) {{}}
    handleTalkbackRelease();
  }});
  btnTalkback.addEventListener("pointercancel", function() {{
    handleTalkbackRelease();
  }});
  btnTalkback.addEventListener("pointerleave", function() {{
    if (latestIsRecording && talkbackPressed) {{
      handleTalkbackRelease();
    }}
  }});
  window.addEventListener("pointerup", function() {{
    if (talkbackHoldActive) {{
      handleTalkbackRelease();
    }}
  }});
  window.addEventListener("blur", function() {{
    if (talkbackHoldActive) {{
      handleTalkbackRelease();
    }}
  }});

  // Keyboard shortcuts: [T] or [Space] to toggle Talkback latch when idle, or hold for PTT when recording
  window.addEventListener("keydown", function(ev) {{
    if (!isAuthenticated) return;
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select" || (ev.target && ev.target.isContentEditable)) return;

    if ((ev.code === "KeyT" || ev.code === "Space") && !ev.repeat) {{
      ev.preventDefault();
      handleTalkbackPress();
    }}
  }});

  window.addEventListener("keyup", function(ev) {{
    if (!isAuthenticated) return;
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select" || (ev.target && ev.target.isContentEditable)) return;
    if (ev.code === "KeyT" || ev.code === "Space") {{
      handleTalkbackRelease();
    }}
  }});

  function openProjectEditBar() {{
    if (!latestAllowProjectRename || latestIsRecording) return;
    projectEditFeedback.style.display = "none";
    projectEditFeedback.textContent = "";
    projectNameInput.value = latestProjectName || "";
    projectEditBar.style.display = "flex";
    projectNameInput.focus();
    projectNameInput.select();
  }}

  function closeProjectEditBar() {{
    projectEditBar.style.display = "none";
    projectEditFeedback.style.display = "none";
    projectEditFeedback.textContent = "";
  }}

  function submitProjectRename() {{
    if (!latestAllowProjectRename || latestIsRecording) return;
    const nextName = (projectNameInput.value || "").trim();
    if (!nextName) {{
      projectEditFeedback.textContent = "Please enter a valid project name.";
      projectEditFeedback.style.display = "block";
      return;
    }}
    sendJson({{ type: "set_project_name", project_name: nextName }});
  }}

  btnEditProject.addEventListener("click", function() {{
    if (projectEditBar.style.display === "flex") {{
      closeProjectEditBar();
    }} else {{
      openProjectEditBar();
    }}
  }});
  btnCancelProject.addEventListener("click", closeProjectEditBar);
  btnSaveProject.addEventListener("click", submitProjectRename);
  projectNameInput.addEventListener("keydown", function(ev) {{
    if (ev.key === "Enter") {{
      ev.preventDefault();
      submitProjectRename();
    }} else if (ev.key === "Escape") {{
      ev.preventDefault();
      closeProjectEditBar();
    }}
  }});

  // WebSocket Connection & Binary Audio Handling
  function sendJson(obj) {{
    if (ws && ws.readyState === WebSocket.OPEN) {{
      ws.send(JSON.stringify(obj));
    }}
  }}

  function connectWebSocket() {{
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {{
      return;
    }}
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = proto + "//" + window.location.host + "/ws/producer";
    ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";

    ws.onopen = function() {{
      hdrConn.textContent = "● Live Secure Link";
      hdrConn.className = "badge badge-conn-ok";
      sendJson({{
        type: "mic_state",
        send_enabled: true,
        cough_muted: false
      }});
      sendJson({{ type: "listen_state", enabled: listenEnabled }});

      if (pingInterval) clearInterval(pingInterval);
      pingInterval = setInterval(function() {{
        lastPingTs = performance.now();
        sendJson({{ type: "ping", ts: lastPingTs }});
      }}, 2500);
    }};

    ws.onmessage = function(ev) {{
      if (typeof ev.data === "string") {{
        try {{
          const msg = JSON.parse(ev.data);
          handleServerJson(msg);
        }} catch (_e) {{}}
      }} else if (ev.data instanceof ArrayBuffer) {{
        handleServerBinaryAudio(ev.data);
      }}
    }};

    ws.onclose = function() {{
      hdrConn.textContent = "● Reconnecting...";
      hdrConn.className = "badge badge-conn-warn";
      if (pingInterval) {{
        clearInterval(pingInterval);
        pingInterval = null;
      }}
      if (isAuthenticated) {{
        if (reconnectTimer) clearTimeout(reconnectTimer);
        reconnectTimer = setTimeout(async function() {{
          try {{
            const statusResp = await fetch("/api/status", {{ cache: "no-store" }});
            if (statusResp.status === 401 || statusResp.status === 403 || statusResp.status === 429) {{
              stopMicCapture();
              showView(false);
              if (statusResp.status === 429) {{
                const ra = parseInt(statusResp.headers.get("Retry-After") || "60", 10);
                startLockoutCountdown(Number.isFinite(ra) ? ra : 60, "Too many failed login attempts");
              }}
              return;
            }}
          }} catch (_e) {{}}
          connectWebSocket();
        }}, 1500);
      }}
    }};
  }}

  function formatElapsed(sec) {{
    const s = Math.max(0, Number(sec) || 0);
    const hrs = Math.floor(s / 3600);
    const mins = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    const whole = Math.floor(rem);
    const tenths = Math.floor((rem - whole) * 10);
    const pad2 = function(n) {{ return n < 10 ? "0" + n : "" + n; }};
    return pad2(hrs) + ":" + pad2(mins) + ":" + pad2(whole) + "." + tenths;
  }}

  function handleServerJson(msg) {{
    if (msg.type === "session_revoked") {{
      stopMicCapture();
      showView(false);
      return;
    }}
    if (msg.type === "pong") {{
      const rtt = Math.max(1, Math.round(performance.now() - Number(msg.ts || lastPingTs)));
      rttReadout.textContent = "Link Latency: " + rtt + " ms";
      return;
    }}
    if (msg.type === "talkback_unlatched") {{
      const wasActive = talkbackPressed || Boolean(lastObservedLocalTbActive);
      talkbackPressed = false;
      talkbackDesired = false;
      talkbackLatched = false;
      talkbackHoldActive = false;
      lastTalkbackActionTs = performance.now();
      if (wasActive) {{
        playHeadsetTalkbackTone(false);
      }}
      lastObservedLocalTbActive = false;
      latestIsRecording = true;
      refreshMicAndTalkbackUi();
      return;
    }}
    if (msg.type === "script_updated") {{
      if (msg.project_name && msg.project_name === editingScriptProject && document.activeElement !== scriptEditor) {{
        scriptEditor.innerHTML = msg.html || "";
        scriptStatusMsg.textContent = "✓ Script updated from studio (" + msg.project_name + "/script.html).";
        scriptStatusMsg.style.color = "#7EE787";
      }}
      return;
    }}
    if (msg.type === "project_rename_result") {{
      if (msg.ok) {{
        handleActiveProjectUpdate(msg.project_name, msg.project_name);
        closeProjectEditBar();
      }} else {{
        projectEditFeedback.textContent = msg.error || "Could not update project name.";
        projectEditFeedback.style.display = "block";
      }}
      return;
    }}
    if (msg.type !== "state") {{
      return;
    }}

    const wasRecording = latestIsRecording;
    latestIsRecording = Boolean(msg.is_recording);
    latestIsRecordPaused = Boolean(msg.is_record_paused);
    latestIsAutoPaused = Boolean(msg.is_auto_paused);
    if (!wasRecording && latestIsRecording) {{
      // Recording just started: unlatch Talkback and switch to momentary PTT
      if (talkbackLatched || (talkbackPressed && !talkbackHoldActive)) {{
        talkbackPressed = false;
        talkbackDesired = false;
        talkbackLatched = false;
        talkbackHoldActive = false;
        lastTalkbackActionTs = performance.now();
        sendJson({{ type: "talkback", active: false, latched: false }});
      }}
    }} else if (
      talkbackPressed &&
      !talkbackHoldActive &&
      !msg.remote_talkback_active &&
      (performance.now() - lastTalkbackActionTs) > 600
    ) {{
      talkbackPressed = false;
      talkbackDesired = false;
      talkbackLatched = false;
    }}
    refreshMicAndTalkbackUi();

    hdrSession.textContent = "Session: " + (msg.session_id || "--");
    const prevProjectFolder = latestActiveProjectFolder;
    const nextDisplayProj = msg.project_name || "Default";
    const nextFolderProj = msg.active_project_folder || nextDisplayProj;
    const projectChanged = handleActiveProjectUpdate(nextDisplayProj, nextFolderProj);
    if (authKind === "session" && msg.allow_guest_downloads !== undefined) {{
      const nextGuestDl = Boolean(msg.allow_guest_downloads);
      if (nextGuestDl !== canDownloadFiles) {{
        canDownloadFiles = nextGuestDl;
        navTabFiles.style.display = canDownloadFiles ? "inline-block" : "none";
        if (!canDownloadFiles && activeNavTab === "files") {{
          closeFileAudioPreview();
          switchNavTab("console");
        }}
      }}
      if (canDownloadFiles && activeNavTab === "files" && prevProjectFolder && projectChanged) {{
        currentFilesPath = latestActiveProjectFolder;
        loadFilesDirectory(currentFilesPath);
      }}
    }}
    latestAllowProjectRename = Boolean(msg.allow_project_rename);
    btnEditProject.style.display = latestAllowProjectRename ? "inline-block" : "none";
    btnEditProject.disabled = latestIsRecording || latestIsRecordPaused;
    btnEditProject.title = (latestIsRecording || latestIsRecordPaused)
      ? "Project name cannot be changed while recording"
      : "Update active Project Name";
    btnSaveProject.disabled = latestIsRecording || latestIsRecordPaused;
    if (typeof updateAudioRecordingLockUi === "function") {{
      updateAudioRecordingLockUi(latestIsRecording || latestIsRecordPaused);
    }}
    if (!latestAllowProjectRename && projectEditBar.style.display === "flex") {{
      closeProjectEditBar();
    }}

    latestStudioMode = Boolean(msg.studio_mode);
    latestChannels = Number(msg.channels || 2);
    if (msg.talkback_tone_hz !== undefined) {{
      latestToneHz = Number(msg.talkback_tone_hz);
    }}
    if (msg.talkback_tone_duration_sec !== undefined) {{
      latestPressToneSec = Number(msg.talkback_tone_duration_sec);
    }}
    if (msg.talkback_release_tone_duration_sec !== undefined) {{
      latestReleaseToneSec = Number(msg.talkback_release_tone_duration_sec);
    }}

    const nowLocalTbActive = Boolean(msg.local_talkback_active);
    if (
      lastObservedLocalTbActive !== null &&
      nowLocalTbActive !== lastObservedLocalTbActive &&
      !talkbackPressed
    ) {{
      playHeadsetTalkbackTone(nowLocalTbActive);
    }}
    lastObservedLocalTbActive = nowLocalTbActive;

    if (latestStudioMode) {{
      modeSummary.textContent =
        "Mode: Studio Split Mode (Track L = Talent VO, Track R = Producer & Talent Talkback) @ " +
        (msg.sample_rate || 48000) + " Hz / " + (msg.bit_depth || 24) + "-bit";
    }} else {{
      modeSummary.textContent =
        "Mode: Standard (" + latestChannels + "-Ch) @ " +
        (msg.sample_rate || 48000) + " Hz / " + (msg.bit_depth || 24) + "-bit";
    }}

    if (msg.is_playing) {{
      timerDisplay.textContent = formatElapsed(msg.play_position_sec) + " / " + formatElapsed(msg.play_duration_sec);
    }} else {{
      timerDisplay.textContent = formatElapsed(msg.elapsed_seconds);
    }}

    if (msg.talkback_active) {{
      studioDeck.className = "studio-deck deck-talkback";
      stateBanner.className = "state-banner banner-talkback";
      const who = (msg.remote_talkback_active && msg.local_talkback_active)
        ? "PRODUCER & TALENT TALKBACK ON AIR"
        : (msg.remote_talkback_active
          ? (msg.remote_talkback_latched ? "PRODUCER TALKBACK LATCHED" : "PRODUCER TALKBACK ON AIR")
          : (msg.local_talkback_latched ? "TALENT TALKBACK LATCHED" : "TALENT TALKBACK ACTIVE"));
      const recTarget = latestStudioMode
        ? " — RECORDING TO TALKBACK TRACK (R)"
        : " — RECORDING TO MAIN CHANNEL(S)";
      stateBanner.textContent = "⚡ " + who + (msg.is_recording ? recTarget : "");
      timerDisplay.className = msg.is_recording ? "timer-display timer-rec" : "timer-display";
    }} else if (msg.is_recording && msg.is_record_paused) {{
      studioDeck.className = "studio-deck deck-paused";
      stateBanner.className = "state-banner banner-paused";
      stateBanner.textContent = msg.is_auto_paused
        ? "❚❚ RECORDING AUTO-PAUSED (MIC MUTED — TALKBACK OR UNMUTE TO RESUME)"
        : "❚❚ RECORDING PAUSED";
      timerDisplay.className = "timer-display timer-paused";
    }} else if (msg.is_recording) {{
      studioDeck.className = "studio-deck deck-recording";
      stateBanner.className = "state-banner banner-rec";
      stateBanner.textContent = "● RECORDING IN PROGRESS";
      timerDisplay.className = "timer-display timer-rec";
    }} else if (msg.is_playing && msg.is_play_paused) {{
      studioDeck.className = "studio-deck deck-paused";
      stateBanner.className = "state-banner banner-paused";
      const playClip = msg.playing_take_name ? (": " + msg.playing_take_name) : "";
      stateBanner.textContent = "❚❚ PLAYBACK PAUSED" + playClip;
      timerDisplay.className = "timer-display timer-paused";
    }} else if (msg.is_playing) {{
      studioDeck.className = "studio-deck deck-playing";
      stateBanner.className = "state-banner banner-playing";
      const playClip = msg.playing_take_name ? (": " + msg.playing_take_name) : "";
      stateBanner.textContent = "▶ PLAYING RECORDED TAKE" + playClip;
      timerDisplay.className = "timer-display timer-playing";
    }} else {{
      studioDeck.className = "studio-deck";
      stateBanner.className = "state-banner";
      stateBanner.textContent = "● STANDBY — LIVE INPUT MONITOR";
      timerDisplay.className = "timer-display";
    }}

    if (msg.is_playing) {{
      talentFeedBadge.textContent = "▶ Reference Playback Stream: LIVE";
      talentFeedBadge.className = "pill-live";
    }} else if (msg.talent_mic_live) {{
      talentFeedBadge.textContent = "◉ Talent Mic Feed: LIVE";
      talentFeedBadge.className = "pill-live";
    }} else if (msg.talent_cough_muted) {{
      talentFeedBadge.textContent = "✕ Talent Mic Feed: COUGH MUTE ACTIVE";
      talentFeedBadge.className = "pill-muted";
    }} else {{
      talentFeedBadge.textContent = "○ Talent Mic Feed: MUTED FOR PRIVACY";
      talentFeedBadge.className = "pill-muted";
    }}

    const activeTake = msg.active_take_name
      ? (" (" + msg.active_take_name + ")")
      : (msg.playing_take_name ? (" (Reviewing: " + msg.playing_take_name + ")") : "");
    takeSummary.textContent = "Session Takes: " + (msg.take_count || 0) + activeTake;
    storageSummary.textContent = "Storage Remaining: " + (msg.storage_remaining || "--");

    if (msg.vu) {{
      latestVu = msg.vu;
      const clipTxt = msg.vu.clipped ? " | CLIP!" : "";
      vuReadout.textContent =
        "PEAK: " + Number(msg.vu.peak_db).toFixed(1) + " dBFS | " +
        "HOLD: " + Number(msg.vu.peak_hold_db).toFixed(1) + " dBFS | " +
        "RMS: " + Number(msg.vu.rms_db).toFixed(1) + " dBFS" + clipTxt;
    }}
  }}

  function handleServerBinaryAudio(buf) {{
    if (!listenEnabled || !audioCtx || buf.byteLength <= 4) {{
      return;
    }}
    const view = new DataView(buf);
    const frameType = view.getUint8(0);
    if (frameType !== 0x01) {{
      return;
    }}
    const sr = Math.max(8000, view.getUint16(2, true) * 100);
    const numSamples = (buf.byteLength - 4) >> 1;
    if (numSamples <= 0) {{
      return;
    }}
    const audioBuf = audioCtx.createBuffer(1, numSamples, sr);
    const ch = audioBuf.getChannelData(0);
    let offset = 4;
    for (let i = 0; i < numSamples; i++) {{
      ch[i] = view.getInt16(offset, true) / 32768.0;
      offset += 2;
    }}
    const src = audioCtx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(monitorGainNode);
    const now = audioCtx.currentTime;
    if (nextPlayTime < now || nextPlayTime > now + 0.35) {{
      nextPlayTime = now + 0.025;
    }}
    src.start(nextPlayTime);
    nextPlayTime += audioBuf.duration;
  }}

  // 60-Segment LED VU & Peak Hold Canvas Renderer (Matching Talent UI)
  function dbToNorm(db) {{
    const num = Number(db);
    const validDb = Number.isFinite(num) ? num : -60.0;
    const clamped = Math.max(-60.0, Math.min(0.0, validDb));
    return (clamped + 60.0) / 60.0;
  }}

  function drawVuMeter() {{
    const ctx = vuCanvas.getContext("2d");
    const w = vuCanvas.width;
    const h = vuCanvas.height;
    ctx.fillStyle = "#0D1014";
    ctx.fillRect(0, 0, w, h);

    const labels = latestStudioMode ? ["VO (L)", "TB (R)"] : (latestChannels >= 2 ? ["CH 1", "CH 2"] : ["MONO"]);
    const peaks = Array.isArray(latestVu.channel_peaks) ? latestVu.channel_peaks : [-60.0, -60.0];
    const rmsList = Array.isArray(latestVu.channel_rms) ? latestVu.channel_rms : [-60.0, -60.0];
    const holds = Array.isArray(latestVu.channel_peak_holds) ? latestVu.channel_peak_holds : [-60.0, -60.0];

    const leftPad = 64;
    const rightPad = 24;
    const barW = w - leftPad - rightPad;
    const numSegments = 60;
    const segGap = 2;
    const segW = (barW - (numSegments - 1) * segGap) / numSegments;

    for (let chIdx = 0; chIdx < labels.length; chIdx++) {{
      const rowY = chIdx === 0 ? 14 : 46;
      const rowH = labels.length === 1 ? 38 : 22;

      ctx.fillStyle = "#8B949E";
      ctx.font = "bold 12px monospace";
      ctx.fillText(labels[chIdx], 10, rowY + rowH - 6);

      const chPeakDb = peaks[chIdx] !== undefined ? peaks[chIdx] : -60.0;
      const chRmsDb = rmsList[chIdx] !== undefined ? rmsList[chIdx] : -60.0;
      const chHoldDb = holds[chIdx] !== undefined ? holds[chIdx] : -60.0;

      const peakNorm = dbToNorm(chPeakDb);
      const rmsNorm = dbToNorm(chRmsDb);
      const holdNorm = dbToNorm(chHoldDb);

      const activePeakSegs = Math.round(peakNorm * numSegments);
      const activeRmsSegs = Math.round(rmsNorm * numSegments);
      const holdSeg = Math.min(numSegments - 1, Math.round(holdNorm * (numSegments - 1)));

      for (let s = 0; s < numSegments; s++) {{
        const segDb = -60.0 + ((s + 1) / numSegments) * 60.0;
        let rmsColor = "#3FB950";
        let peakColor = "#2EA043";
        let dimColor = "#112618";
        if (segDb >= -6.0) {{
          rmsColor = "#FF4444";
          peakColor = "#F85149";
          dimColor = "#2D1215";
        }} else if (segDb >= -18.0) {{
          rmsColor = "#F0B72F";
          peakColor = "#D29922";
          dimColor = "#2B2311";
        }}

        const x = leftPad + s * (segW + segGap);
        if (s < activeRmsSegs) {{
          ctx.fillStyle = rmsColor;
        }} else if (s < activePeakSegs) {{
          ctx.fillStyle = peakColor;
        }} else {{
          ctx.fillStyle = dimColor;
        }}
        ctx.fillRect(x, rowY, segW, rowH);

        if (s === holdSeg && holdNorm > 0.005) {{
          ctx.fillStyle = chHoldDb >= -3.0 ? "#FF5555" : (chHoldDb >= -18.0 ? "#FFDF5D" : "#58A6FF");
          ctx.fillRect(x, rowY, Math.max(2, segW), rowH);
        }}
      }}
    }}

    // Scale ticks at bottom
    const ticks = [-60, -48, -36, -24, -18, -12, -6, -3, 0];
    ctx.fillStyle = "#6E7681";
    ctx.font = "10px monospace";
    for (let i = 0; i < ticks.length; i++) {{
      const t = ticks[i];
      const tx = leftPad + dbToNorm(t) * barW;
      ctx.fillText(t + "", tx - 8, h - 4);
    }}

    requestAnimationFrame(drawVuMeter);
  }}

  // ------------------------------------------------------------------
  // Rich-Text Script Editor & Standing Projects Management
  // ------------------------------------------------------------------
  function handleActiveProjectUpdate(displayName, folderName, options) {{
    const opts = options || {{}};
    const nextDisplay = (displayName || "").trim();
    const nextFolder = (folderName || nextDisplay || "").trim();
    if (!nextFolder) return false;

    const prevFolder = latestActiveProjectFolder;
    const changed = nextFolder !== prevFolder;

    if (nextDisplay) {{
      latestProjectName = nextDisplay;
    }} else if (changed || !latestProjectName) {{
      latestProjectName = nextFolder;
    }}
    latestActiveProjectFolder = nextFolder;
    hdrProject.textContent = "Project: " + (latestProjectName || latestActiveProjectFolder || "Default");

    if (changed) {{
      editingScriptProject = latestActiveProjectFolder;
      populateScriptProjectSelect();
      if (activeNavTab === "script") {{
        loadScriptForProject(latestActiveProjectFolder);
      }}
      if (prevFolder && authKind === "local" && !opts.skipProjectsRefresh) {{
        refreshProjectsList();
      }}
    }} else if (!editingScriptProject) {{
      editingScriptProject = latestActiveProjectFolder;
      populateScriptProjectSelect();
    }}
    return changed;
  }}

  function populateScriptProjectSelect() {{
    const activeProj = latestActiveProjectFolder || latestProjectName || "";
    const preferredVal = editingScriptProject || activeProj;
    scriptProjectSelect.innerHTML = "";
    const names = [];
    if (authKind === "local" && cachedProjects.length > 0) {{
      cachedProjects.forEach(function(p) {{
        if (p && p.project_name && names.indexOf(p.project_name) === -1) {{
          names.push(p.project_name);
        }}
      }});
    }}
    if (activeProj && names.indexOf(activeProj) === -1) {{
      names.unshift(activeProj);
    }}
    if (editingScriptProject && (authKind !== "local" || cachedProjects.length === 0) && names.indexOf(editingScriptProject) === -1) {{
      names.push(editingScriptProject);
    }}
    if (names.length === 0) {{
      names.push(preferredVal || "Session");
    }}
    names.forEach(function(name) {{
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name + (activeProj && name === activeProj ? " (Active)" : "");
      scriptProjectSelect.appendChild(opt);
    }});
    if (preferredVal) {{
      if (names.indexOf(preferredVal) !== -1) {{
        scriptProjectSelect.value = preferredVal;
      }} else if (activeProj && names.indexOf(activeProj) !== -1) {{
        scriptProjectSelect.value = activeProj;
      }} else {{
        scriptProjectSelect.value = names[0];
      }}
      editingScriptProject = scriptProjectSelect.value;
    }} else {{
      scriptProjectSelect.value = names[0];
    }}
    scriptProjectSelect.disabled = (authKind !== "local");
  }}

  async function loadScriptForProject(projName) {{
    const target = (projName || latestActiveProjectFolder || latestProjectName || "").trim();
    if (!target) return;
    const reqSeq = ++scriptLoadSeq;
    editingScriptProject = target;
    populateScriptProjectSelect();
    scriptStatusMsg.textContent = "Loading script for " + target + "...";
    scriptStatusMsg.style.color = "#8B949E";
    try {{
      const resp = await fetch("/api/script?project=" + encodeURIComponent(target), {{ cache: "no-store" }});
      const data = await resp.json();
      if (reqSeq !== scriptLoadSeq) return;
      if (resp.ok && data.ok) {{
        editingScriptProject = data.project_name || target;
        populateScriptProjectSelect();
        scriptEditor.innerHTML = data.html || "";
        scriptStatusMsg.textContent = "Loaded /storage/" + editingScriptProject + "/script.html";
        scriptStatusMsg.style.color = "#8B949E";
      }} else {{
        scriptStatusMsg.textContent = data.error || "Could not load script.";
        scriptStatusMsg.style.color = "#FFA198";
      }}
    }} catch (_e) {{
      if (reqSeq !== scriptLoadSeq) return;
      scriptStatusMsg.textContent = "Network error loading script.";
      scriptStatusMsg.style.color = "#FFA198";
    }}
  }}

  async function saveCurrentScript() {{
    const target = (scriptProjectSelect.value || editingScriptProject || latestActiveProjectFolder || latestProjectName || "").trim();
    if (!target) return;
    btnSaveScript.disabled = true;
    scriptStatusMsg.textContent = "Saving & syncing to Prompter...";
    scriptStatusMsg.style.color = "#79C0FF";
    try {{
      const resp = await fetch("/api/script", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{
          project_name: target,
          html: scriptEditor.innerHTML
        }})
      }});
      const data = await resp.json();
      if (resp.ok && data.ok) {{
        scriptStatusMsg.textContent = "✓ Saved to /storage/" + data.project_name + "/script.html & synced live to Prompter.";
        scriptStatusMsg.style.color = "#7EE787";
        if (authKind === "local") {{
          refreshProjectsList();
        }}
      }} else {{
        scriptStatusMsg.textContent = data.error || "Failed to save script.";
        scriptStatusMsg.style.color = "#FFA198";
      }}
    }} catch (_e) {{
      scriptStatusMsg.textContent = "Network error saving script.";
      scriptStatusMsg.style.color = "#FFA198";
    }} finally {{
      btnSaveScript.disabled = false;
    }}
  }}

  document.querySelectorAll(".rte-btn").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      scriptEditor.focus();
      const cmd = btn.getAttribute("data-cmd");
      const block = btn.getAttribute("data-block");
      const color = btn.getAttribute("data-color");
      const ins = btn.getAttribute("data-insert");
      if (cmd) {{
        document.execCommand(cmd, false, null);
      }} else if (block) {{
        document.execCommand("formatBlock", false, block);
      }} else if (color) {{
        document.execCommand("foreColor", false, color);
      }} else if (ins) {{
        document.execCommand("insertText", false, " " + ins + " ");
      }}
    }});
  }});

  scriptProjectSelect.addEventListener("change", function() {{
    loadScriptForProject(scriptProjectSelect.value);
  }});
  btnReloadScript.addEventListener("click", function() {{
    loadScriptForProject(scriptProjectSelect.value || editingScriptProject || latestActiveProjectFolder || latestProjectName);
  }});
  btnSaveScript.addEventListener("click", saveCurrentScript);

  function showProjectsFeedback(msg, isError) {{
    if (!msg) {{
      projectsFeedback.style.display = "none";
      projectsFeedback.textContent = "";
      return;
    }}
    projectsFeedback.textContent = msg;
    projectsFeedback.style.color = isError ? "#FFA198" : "#7EE787";
    projectsFeedback.style.display = "block";
  }}

  async function refreshProjectsList() {{
    if (authKind !== "local") return;
    try {{
      const resp = await fetch("/api/projects", {{ cache: "no-store" }});
      const data = await resp.json();
      if (!resp.ok || !data.ok) {{
        showProjectsFeedback(data.error || "Could not load projects.", true);
        return;
      }}
      cachedProjects = Array.isArray(data.projects) ? data.projects : [];
      if (data.active_project) {{
        handleActiveProjectUpdate(
          latestActiveProjectFolder === data.active_project ? latestProjectName : data.active_project,
          data.active_project,
          {{ skipProjectsRefresh: true }}
        );
      }}
      populateScriptProjectSelect();
      renderProjectsTable(cachedProjects, Boolean(data.is_recording));
    }} catch (_e) {{
      showProjectsFeedback("Network error loading projects.", true);
    }}
  }}

  function renderProjectsTable(projects, isRecording) {{
    projectsTbody.innerHTML = "";
    projects.forEach(function(proj) {{
      const tr = document.createElement("tr");

      const tdName = document.createElement("td");
      tdName.style.fontWeight = "700";
      tdName.textContent = proj.project_name + (proj.is_active_project ? "  ★ ACTIVE" : "");
      if (proj.is_active_project) {{
        tdName.style.color = "#7EE787";
      }}
      tr.appendChild(tdName);

      const tdTakes = document.createElement("td");
      tdTakes.textContent = String(proj.recording_count || 0);
      tr.appendChild(tdTakes);

      const tdSize = document.createElement("td");
      tdSize.textContent = proj.formatted_size || "0 B";
      tr.appendChild(tdSize);

      const tdScript = document.createElement("td");
      tdScript.textContent = proj.has_script ? "✓ Script" : "—";
      tdScript.style.color = proj.has_script ? "#79C0FF" : "#6E7681";
      tr.appendChild(tdScript);

      const tdAct = document.createElement("td");
      const wrap = document.createElement("div");
      wrap.className = "proj-actions";

      const btnEdit = document.createElement("button");
      btnEdit.type = "button";
      btnEdit.className = "btn-subtle";
      btnEdit.textContent = "▤ Edit Script";
      btnEdit.addEventListener("click", function() {{
        editingScriptProject = proj.project_name;
        switchNavTab("script");
      }});
      wrap.appendChild(btnEdit);

      if (canDownloadFiles) {{
        const btnFiles = document.createElement("button");
        btnFiles.type = "button";
        btnFiles.className = "btn-subtle";
        btnFiles.textContent = "📁 Files";
        btnFiles.addEventListener("click", function() {{
          currentFilesPath = proj.project_name;
          switchNavTab("files");
        }});
        wrap.appendChild(btnFiles);
      }}

      if (!proj.is_active_project) {{
        const btnAct = document.createElement("button");
        btnAct.type = "button";
        btnAct.className = "btn-subtle";
        btnAct.textContent = "Set Active";
        btnAct.disabled = isRecording;
        btnAct.addEventListener("click", async function() {{
          const r = await fetch("/api/projects/select", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ project_name: proj.project_name }})
          }});
          const d = await r.json();
          if (r.ok && d.ok) {{
            handleActiveProjectUpdate(d.project_name, d.project_name, {{ skipProjectsRefresh: true }});
            showProjectsFeedback("Active project switched to '" + d.project_name + "'.", false);
            refreshProjectsList();
          }} else {{
            showProjectsFeedback(d.error || "Could not switch project.", true);
          }}
        }});
        wrap.appendChild(btnAct);
      }}

      const btnRen = document.createElement("button");
      btnRen.type = "button";
      btnRen.className = "btn-subtle";
      btnRen.textContent = "✎ Rename";
      btnRen.disabled = isRecording;
      btnRen.addEventListener("click", async function() {{
        const nextName = window.prompt("Rename project '" + proj.project_name + "' to:", proj.project_name);
        if (!nextName || nextName.trim() === proj.project_name) return;
        const r = await fetch("/api/projects/rename", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ old_name: proj.project_name, new_name: nextName.trim() }})
        }});
        const d = await r.json();
        if (r.ok && d.ok) {{
          if (proj.is_active_project) {{
            handleActiveProjectUpdate(d.project_name, d.project_name, {{ skipProjectsRefresh: true }});
          }} else if (editingScriptProject === proj.project_name) {{
            editingScriptProject = d.project_name;
            if (activeNavTab === "script") {{
              loadScriptForProject(editingScriptProject);
            }}
          }}
          showProjectsFeedback("Renamed project to '" + d.project_name + "'.", false);
          refreshProjectsList();
        }} else {{
          showProjectsFeedback(d.error || "Could not rename project.", true);
        }}
      }});
      wrap.appendChild(btnRen);

      tdAct.appendChild(wrap);
      tr.appendChild(tdAct);
      projectsTbody.appendChild(tr);
    }});
  }}

  async function createProjectFromBar(setActive) {{
    const name = (newProjectNameInput.value || "").trim();
    if (!name) {{
      showProjectsFeedback("Please enter a project name.", true);
      return;
    }}
    try {{
      const r = await fetch("/api/projects", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ project_name: name, set_active: Boolean(setActive) }})
      }});
      const d = await r.json();
      if (r.ok && d.ok) {{
        newProjectNameInput.value = "";
        if (d.active_project) {{
          handleActiveProjectUpdate(
            latestActiveProjectFolder === d.active_project ? latestProjectName : d.active_project,
            d.active_project,
            {{ skipProjectsRefresh: true }}
          );
        }}
        showProjectsFeedback("Created project '" + d.project_name + "'.", false);
        refreshProjectsList();
      }} else {{
        showProjectsFeedback(d.error || "Could not create project.", true);
      }}
    }} catch (_e) {{
      showProjectsFeedback("Network error creating project.", true);
    }}
  }}

  btnCreateProject.addEventListener("click", function() {{ createProjectFromBar(false); }});
  btnCreateActivateProject.addEventListener("click", function() {{ createProjectFromBar(true); }});
  btnRefreshProjects.addEventListener("click", refreshProjectsList);

  // ------------------------------------------------------------------
  // Storage File Explorer & Permission-Gated Downloads
  // ------------------------------------------------------------------
  let currentFilesPath = "";
  let filesParentPath = null;
  let filesRootPath = "";
  let filesEntriesCache = [];
  let filesSortCol = 0;
  let filesSortDir = "ascending";

  const filesScopeBadge = document.getElementById("files-scope-badge");
  const filesStorageBadge = document.getElementById("files-storage-badge");
  const btnFilesRefresh = document.getElementById("btn-files-refresh");
  const btnFilesZip = document.getElementById("btn-files-zip");
  const btnFilesUp = document.getElementById("btn-files-up");
  const fileBreadcrumbs = document.getElementById("file-breadcrumbs");
  const filesSearchInput = document.getElementById("files-search-input");
  const filesCountBadge = document.getElementById("files-count-badge");
  const filesFeedback = document.getElementById("files-feedback");
  const filesSortStatus = document.getElementById("files-sort-status");
  const filesTable = document.getElementById("files-table");
  const filesTbody = document.getElementById("files-tbody");
  const fileAudioPreview = document.getElementById("file-audio-preview");
  const filePreviewLabel = document.getElementById("file-preview-label");
  const filePreviewAudio = document.getElementById("file-preview-audio");
  const filePreviewDownload = document.getElementById("file-preview-download");
  const btnFilePreviewClose = document.getElementById("btn-file-preview-close");

  const fileCollator = new Intl.Collator(undefined, {{ numeric: true, sensitivity: "base" }});

  function closeFileAudioPreview() {{
    if (!fileAudioPreview || !filePreviewAudio) return;
    try {{
      filePreviewAudio.pause();
      filePreviewAudio.removeAttribute("src");
      filePreviewAudio.load();
    }} catch (_e) {{}}
    fileAudioPreview.style.display = "none";
  }}

  function openFileAudioPreview(entry) {{
    if (!entry || !entry.is_audio) return;
    const dlUrl = "/api/files/download?path=" + encodeURIComponent(entry.rel_path);
    const streamUrl = dlUrl + "&inline=1";
    const metaParts = [];
    if (entry.formatted_duration) metaParts.push(entry.formatted_duration);
    if (entry.bit_depth && entry.sample_rate) {{
      metaParts.push(entry.bit_depth + "-bit / " + Number(entry.sample_rate).toLocaleString() + " Hz");
    }}
    filePreviewLabel.textContent = "▶ " + entry.name + (metaParts.length ? "  (" + metaParts.join(" • ") + ")" : "");
    filePreviewDownload.href = dlUrl;
    filePreviewAudio.src = streamUrl;
    fileAudioPreview.style.display = "flex";
    const playPromise = filePreviewAudio.play();
    if (playPromise && typeof playPromise.catch === "function") {{
      playPromise.catch(function() {{}});
    }}
  }}

  if (btnFilePreviewClose) {{
    btnFilePreviewClose.addEventListener("click", closeFileAudioPreview);
  }}

  function getFileRowDetailsText(entry) {{
    if (entry.is_dir) {{
      const total = Number(entry.file_count || 0);
      const recs = Number(entry.recording_count || 0);
      const tag = entry.is_active_project ? "Active • " : "";
      if (recs > 0 && recs !== total) {{
        return tag + total + " file" + (total === 1 ? "" : "s") + " (" + recs + " WAV)";
      }}
      return tag + total + " file" + (total === 1 ? "" : "s");
    }}
    const parts = [];
    if (entry.formatted_duration) parts.push(entry.formatted_duration);
    if (entry.bit_depth && entry.sample_rate) {{
      const chLbl = entry.channels >= 2 ? "Stereo" : (entry.channels === 1 ? "Mono" : "");
      parts.push(entry.bit_depth + "-bit " + (entry.sample_rate / 1000).toFixed(entry.sample_rate % 1000 === 0 ? 0 : 1) + "kHz" + (chLbl ? " " + chLbl : ""));
    }} else if (entry.extension) {{
      parts.push(entry.extension.replace(".", "").toUpperCase());
    }} else {{
      parts.push("File");
    }}
    return parts.join(" • ");
  }}

  function sortFilesRows(rows, colIndex, dataType, direction) {{
    const factor = direction === "ascending" ? 1 : -1;
    const keyed = rows.map(function(row) {{
      const cell = row.cells[colIndex];
      const raw = (cell && cell.dataset && cell.dataset.value !== undefined)
        ? cell.dataset.value
        : (cell ? cell.textContent.trim() : "");
      return {{
        row: row,
        isDir: row.dataset.isDir === "1",
        val: dataType === "number" ? (Number(raw) || 0) : String(raw)
      }};
    }});
    keyed.sort(function(a, b) {{
      if (a.isDir !== b.isDir) return a.isDir ? -1 : 1;
      if (dataType === "number") {{
        return factor * (a.val - b.val);
      }}
      return factor * fileCollator.compare(a.val, b.val);
    }});
    return keyed.map(function(item) {{ return item.row; }});
  }}

  function applyFilesReorder(orderedRows) {{
    function doMove() {{
      orderedRows.forEach(function(row) {{
        if (typeof filesTbody.moveBefore === "function") {{
          filesTbody.moveBefore(row, null);
        }} else {{
          filesTbody.appendChild(row);
        }}
      }});
    }}
    if (filesTable && typeof filesTable.startViewTransition === "function") {{
      try {{
        filesTable.startViewTransition(doMove);
        return;
      }} catch (_e) {{}}
    }}
    doMove();
  }}

  function sortFilesTableByButton(button) {{
    const th = button.closest("th");
    if (!th) return;
    const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    Array.from(filesTable.tHead.rows[0].cells).forEach(function(hdr) {{
      hdr.removeAttribute("aria-sort");
    }});
    th.setAttribute("aria-sort", direction);
    filesSortCol = th.cellIndex;
    filesSortDir = direction;
    const dataRows = Array.from(filesTbody.rows).filter(function(r) {{
      return !r.classList.contains("files-empty-row");
    }});
    if (dataRows.length === 0) return;
    const ordered = sortFilesRows(dataRows, th.cellIndex, th.dataset.type || "text", direction);
    applyFilesReorder(ordered);
    if (filesSortStatus) {{
      filesSortStatus.textContent = "Sorted by " + button.textContent.trim() + ", " + direction + ", " + ordered.length + " rows";
    }}
  }}

  if (filesTable) {{
    filesTable.addEventListener("command", function(ev) {{
      if (ev.command === "--sort" && ev.source) {{
        sortFilesTableByButton(ev.source);
      }}
    }});
    if (!("commandForElement" in HTMLButtonElement.prototype)) {{
      filesTable.tHead.querySelectorAll('button[command="--sort"]').forEach(function(btn) {{
        btn.addEventListener("click", function() {{ sortFilesTableByButton(btn); }});
      }});
    }}
  }}

  function renderFileBreadcrumbs(crumbs) {{
    fileBreadcrumbs.innerHTML = "";
    const list = Array.isArray(crumbs) ? crumbs : [];
    list.forEach(function(crumb, idx) {{
      if (idx > 0) {{
        const sep = document.createElement("span");
        sep.className = "crumb-sep";
        sep.textContent = "/";
        fileBreadcrumbs.appendChild(sep);
      }}
      const btn = document.createElement("button");
      btn.type = "button";
      const isLast = idx === list.length - 1;
      btn.className = "crumb-btn" + (isLast ? " crumb-current" : "");
      btn.textContent = crumb.label;
      if (isLast) {{
        btn.setAttribute("aria-current", "location");
      }} else {{
        btn.addEventListener("click", function() {{
          loadFilesDirectory(crumb.path);
        }});
      }}
      fileBreadcrumbs.appendChild(btn);
    }});
  }}

  function renderFilesRows() {{
    const filterQ = (filesSearchInput.value || "").trim().toLowerCase();
    const filtered = filesEntriesCache.filter(function(entry) {{
      if (!filterQ) return true;
      return String(entry.name || "").toLowerCase().includes(filterQ);
    }});

    filesTbody.innerHTML = "";
    filesCountBadge.textContent = filtered.length + " item" + (filtered.length === 1 ? "" : "s");

    if (filtered.length === 0) {{
      const tr = document.createElement("tr");
      tr.className = "files-empty-row";
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = filterQ ? "No matching files or folders." : "This folder is empty.";
      tr.appendChild(td);
      filesTbody.appendChild(tr);
      return;
    }}

    filtered.forEach(function(entry) {{
      const tr = document.createElement("tr");
      tr.dataset.isDir = entry.is_dir ? "1" : "0";

      const thName = document.createElement("th");
      thName.scope = "row";
      thName.dataset.value = entry.name || "";
      const nameWrap = document.createElement("div");
      nameWrap.className = "file-name-cell";
      const iconSpan = document.createElement("span");
      iconSpan.setAttribute("aria-hidden", "true");
      iconSpan.textContent = entry.is_dir ? "📁" : (entry.is_audio ? "🎵" : "📄");
      nameWrap.appendChild(iconSpan);

      if (entry.is_dir) {{
        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "file-name-btn";
        openBtn.textContent = entry.name;
        openBtn.title = "Open folder " + entry.name;
        openBtn.addEventListener("click", function() {{
          loadFilesDirectory(entry.rel_path);
        }});
        nameWrap.appendChild(openBtn);
        if (entry.is_active_project) {{
          const actBadge = document.createElement("span");
          actBadge.className = "badge badge-conn-ok";
          actBadge.style.padding = "1px 6px";
          actBadge.style.fontSize = "10px";
          actBadge.textContent = "ACTIVE";
          nameWrap.appendChild(actBadge);
        }}
      }} else {{
        const nameSpan = document.createElement("span");
        nameSpan.className = "file-name-text";
        nameSpan.textContent = entry.name;
        nameSpan.title = entry.name;
        nameWrap.appendChild(nameSpan);
        if (entry.is_recording_active) {{
          const recPill = document.createElement("span");
          recPill.className = "file-rec-pill";
          recPill.textContent = "● REC";
          nameWrap.appendChild(recPill);
        }}
      }}
      thName.appendChild(nameWrap);
      tr.appendChild(thName);

      const detailsTxt = getFileRowDetailsText(entry);
      const tdDetails = document.createElement("td");
      tdDetails.className = "file-meta-muted";
      tdDetails.dataset.value = detailsTxt;
      tdDetails.textContent = detailsTxt;
      tr.appendChild(tdDetails);

      const tdSize = document.createElement("td");
      tdSize.className = "file-meta-muted";
      tdSize.dataset.value = String(entry.size_bytes || 0);
      tdSize.textContent = entry.formatted_size || "0 B";
      tr.appendChild(tdSize);

      const tdMod = document.createElement("td");
      tdMod.className = "file-meta-muted";
      tdMod.dataset.value = String(entry.modified_time || 0);
      tdMod.textContent = entry.formatted_modified || "--";
      tr.appendChild(tdMod);

      const tdAct = document.createElement("td");
      const actWrap = document.createElement("div");
      actWrap.className = "proj-actions";
      if (entry.is_dir) {{
        const btnOpen = document.createElement("button");
        btnOpen.type = "button";
        btnOpen.className = "btn-subtle";
        btnOpen.textContent = "Open";
        btnOpen.addEventListener("click", function() {{
          loadFilesDirectory(entry.rel_path);
        }});
        actWrap.appendChild(btnOpen);
        if (Number(entry.file_count || 0) > 0) {{
          const zipA = document.createElement("a");
          zipA.className = "btn-subtle file-link-btn";
          zipA.href = "/api/files/zip?path=" + encodeURIComponent(entry.rel_path);
          zipA.setAttribute("download", entry.name + ".zip");
          zipA.textContent = "⬇ ZIP";
          actWrap.appendChild(zipA);
        }}
      }} else {{
        if (entry.is_audio) {{
          const prevBtn = document.createElement("button");
          prevBtn.type = "button";
          prevBtn.className = "btn-subtle";
          prevBtn.textContent = "▶ Preview";
          prevBtn.addEventListener("click", function() {{
            openFileAudioPreview(entry);
          }});
          actWrap.appendChild(prevBtn);
        }}
        const dlA = document.createElement("a");
        dlA.className = "btn-subtle file-link-btn";
        dlA.href = "/api/files/download?path=" + encodeURIComponent(entry.rel_path);
        dlA.setAttribute("download", entry.name);
        dlA.textContent = "⬇ Download";
        actWrap.appendChild(dlA);
      }}
      tdAct.appendChild(actWrap);
      tr.appendChild(tdAct);
      filesTbody.appendChild(tr);
    }});

    const activeTh = filesTable.tHead.rows[0].cells[filesSortCol];
    if (activeTh && activeTh.dataset && activeTh.dataset.type) {{
      const rowsNow = Array.from(filesTbody.rows);
      const ordered = sortFilesRows(rowsNow, filesSortCol, activeTh.dataset.type, filesSortDir);
      ordered.forEach(function(r) {{ filesTbody.appendChild(r); }});
    }}
  }}

  async function loadFilesDirectory(targetPath) {{
    if (!canDownloadFiles) return;
    setSettingsFeedback(filesFeedback, "", false);
    const reqPath = (targetPath !== undefined && targetPath !== null) ? String(targetPath) : "";
    try {{
      const url = "/api/files?path=" + encodeURIComponent(reqPath);
      const resp = await fetch(url, {{ cache: "no-store" }});
      const data = await resp.json();
      if (!resp.ok || !data.ok) {{
        setSettingsFeedback(filesFeedback, data.error || "Could not load folder contents.", true);
        if (resp.status === 403 && authKind === "session") {{
          canDownloadFiles = false;
          navTabFiles.style.display = "none";
          switchNavTab("console");
        }}
        return;
      }}
      currentFilesPath = data.current_path || "";
      filesParentPath = (data.parent_path === undefined) ? null : data.parent_path;
      filesRootPath = data.root_path || "";
      filesEntriesCache = Array.isArray(data.entries) ? data.entries : [];

      filesScopeBadge.textContent = data.scope === "all"
        ? "Scope: All Projects"
        : ("Scope: " + (data.active_project || "Active Project") + " Only");
      if (data.storage && data.storage.available) {{
        filesStorageBadge.textContent = "Free: " + data.storage.formatted_free + " / " + data.storage.formatted_total;
      }} else {{
        filesStorageBadge.textContent = "Free: --";
      }}

      btnFilesUp.disabled = (filesParentPath === null);
      renderFileBreadcrumbs(data.breadcrumbs || []);

      const hasFilesHere = filesEntriesCache.some(function(e) {{
        return (!e.is_dir) || Number(e.file_count || 0) > 0;
      }});
      if (currentFilesPath && hasFilesHere) {{
        btnFilesZip.href = "/api/files/zip?path=" + encodeURIComponent(currentFilesPath);
        const zipLabel = currentFilesPath.split("/").pop() || "folder";
        btnFilesZip.setAttribute("download", zipLabel + ".zip");
        btnFilesZip.style.display = "inline-flex";
      }} else {{
        btnFilesZip.style.display = "none";
      }}

      renderFilesRows();
    }} catch (_e) {{
      setSettingsFeedback(filesFeedback, "Network error loading files.", true);
    }}
  }}

  btnFilesRefresh.addEventListener("click", function() {{ loadFilesDirectory(currentFilesPath); }});
  btnFilesUp.addEventListener("click", function() {{
    if (filesParentPath !== null) {{
      loadFilesDirectory(filesParentPath);
    }}
  }});
  filesSearchInput.addEventListener("input", renderFilesRows);

  // ------------------------------------------------------------------
  // Admin Remote Settings Menus
  // ------------------------------------------------------------------
  let adminSettingsCache = null;
  let selectedSambaUser = "";
  let selectedWebUser = "";

  const settingsIpBadge = document.getElementById("settings-ip-badge");
  const btnReloadAllSettings = document.getElementById("btn-reload-all-settings");
  const subtabButtons = {{
    audio: document.getElementById("subtab-audio"),
    prompter: document.getElementById("subtab-prompter"),
    webhooks: document.getElementById("subtab-webhooks"),
    samba: document.getElementById("subtab-samba"),
    remote: document.getElementById("subtab-remote"),
    webusers: document.getElementById("subtab-webusers"),
    system: document.getElementById("subtab-system")
  }};
  const settingsPanes = {{
    audio: document.getElementById("settings-pane-audio"),
    prompter: document.getElementById("settings-pane-prompter"),
    webhooks: document.getElementById("settings-pane-webhooks"),
    samba: document.getElementById("settings-pane-samba"),
    remote: document.getElementById("settings-pane-remote"),
    webusers: document.getElementById("settings-pane-webusers"),
    system: document.getElementById("settings-pane-system")
  }};

  // Audio & Recording elements
  const audioRecLockBanner = document.getElementById("audio-rec-lock-banner");
  const setInputDevice = document.getElementById("set-input-device");
  const setOutputDevice = document.getElementById("set-output-device");
  const setBitDepth = document.getElementById("set-bit-depth");
  const setSampleRate = document.getElementById("set-sample-rate");
  const setRecordingMode = document.getElementById("set-recording-mode");
  const setChannels = document.getElementById("set-channels");
  const setInputChannel = document.getElementById("set-input-channel");
  const setToneFreq = document.getElementById("set-tone-freq");
  const setTonePress = document.getElementById("set-tone-press");
  const setToneRelease = document.getElementById("set-tone-release");
  const setMuteAutoPause = document.getElementById("set-mute-auto-pause");
  const setAutoPauseStop = document.getElementById("set-auto-pause-stop");
  const setOsk = document.getElementById("set-osk");
  const setClockTime = document.getElementById("set-clock-time");
  const setClockDate = document.getElementById("set-clock-date");
  const setAudioModeHint = document.getElementById("set-audio-mode-hint");
  const setStoragePreview = document.getElementById("set-storage-preview");
  const audioSettingsFeedback = document.getElementById("audio-settings-feedback");
  const btnRescanAudio = document.getElementById("btn-rescan-audio");
  const btnSaveAudioSettings = document.getElementById("btn-save-audio-settings");

  // Prompter elements
  const setPrompterFont = document.getElementById("set-prompter-font");
  const setPrompterScrollMode = document.getElementById("set-prompter-scroll-mode");
  const setPrompterSpeed = document.getElementById("set-prompter-speed");
  const prompterSettingsFeedback = document.getElementById("prompter-settings-feedback");
  const btnSavePrompterSettings = document.getElementById("btn-save-prompter-settings");

  // Automations & Webhooks elements
  const setWebhookEnabled = document.getElementById("set-webhook-enabled");
  const setWebhookUrl = document.getElementById("set-webhook-url");
  const setWebhookStartUrl = document.getElementById("set-webhook-start-url");
  const setWebhookStopUrl = document.getElementById("set-webhook-stop-url");
  const setWebhookSendPause = document.getElementById("set-webhook-send-pause");
  const setWebhookPauseUrl = document.getElementById("set-webhook-pause-url");
  const setWebhookResumeUrl = document.getElementById("set-webhook-resume-url");
  const setWebhookMethod = document.getElementById("set-webhook-method");
  const setWebhookStopDelay = document.getElementById("set-webhook-stop-delay");
  const setWebhookTimeout = document.getElementById("set-webhook-timeout");
  const setWebhookAuth = document.getElementById("set-webhook-auth");
  const setWebhookVerifySsl = document.getElementById("set-webhook-verify-ssl");
  const setWebhookHeaders = document.getElementById("set-webhook-headers");
  const setWebhookTestEvent = document.getElementById("set-webhook-test-event");
  const btnTestWebhook = document.getElementById("btn-test-webhook");
  const btnSaveWebhooks = document.getElementById("btn-save-webhooks");
  const webhooksFeedback = document.getElementById("webhooks-feedback");
  const webhookLastDelivery = document.getElementById("webhook-last-delivery");

  // Samba Share elements
  const sambaUsersList = document.getElementById("samba-users-list");
  const btnSambaRemove = document.getElementById("btn-samba-remove");
  const sambaUsernameInput = document.getElementById("samba-username");
  const sambaPasswordInput = document.getElementById("samba-password");
  const sambaPasswordConfirmInput = document.getElementById("samba-password-confirm");
  const btnSambaAdd = document.getElementById("btn-samba-add");
  const btnSambaPasswd = document.getElementById("btn-samba-passwd");
  const sambaFeedback = document.getElementById("samba-feedback");

  // Remote Producer & SSL elements
  const adminQrImg = document.getElementById("admin-qr-img");
  const adminSessionId = document.getElementById("admin-session-id");
  const adminSessionPin = document.getElementById("admin-session-pin");
  const adminClientsCount = document.getElementById("admin-clients-count");
  const adminSessionUrl = document.getElementById("admin-session-url");
  const btnAdminRotateSession = document.getElementById("btn-admin-rotate-session");
  const btnCopySessionUrl = document.getElementById("btn-copy-session-url");
  const setSendTalentMic = document.getElementById("set-send-talent-mic");
  const setAllowProjectRename = document.getElementById("set-allow-project-rename");
  const setAllowGuestDownloads = document.getElementById("set-allow-guest-downloads");
  const setMaxFails = document.getElementById("set-max-fails");
  const setBanMinutes = document.getElementById("set-ban-minutes");
  const setTrustedProxies = document.getElementById("set-trusted-proxies");
  const setServerPort = document.getElementById("set-server-port");
  const btnSaveRemoteSettings = document.getElementById("btn-save-remote-settings");
  const btnAdminUnban = document.getElementById("btn-admin-unban");
  const remoteSettingsFeedback = document.getElementById("remote-settings-feedback");
  const adminSslSummary = document.getElementById("admin-ssl-summary");
  const btnSslImport = document.getElementById("btn-ssl-import");
  const btnSslRegen = document.getElementById("btn-ssl-regen");
  const setSslCertPath = document.getElementById("set-ssl-cert-path");
  const setSslKeyPath = document.getElementById("set-ssl-key-path");
  const btnSslCustom = document.getElementById("btn-ssl-custom");
  const sslFeedback = document.getElementById("ssl-feedback");

  // Web UI Local Logins elements
  const webUsersList = document.getElementById("web-users-list");
  const btnWebUserRemove = document.getElementById("btn-webuser-remove");
  const webUserUsernameInput = document.getElementById("webuser-username");
  const webUserRoleSelect = document.getElementById("webuser-role");
  const webUserAllowDownloads = document.getElementById("webuser-allow-downloads");
  const webUserPasswordInput = document.getElementById("webuser-password");
  const webUserPasswordConfirmInput = document.getElementById("webuser-password-confirm");
  const btnWebUserAdd = document.getElementById("btn-webuser-add");
  const btnWebUserSavePerms = document.getElementById("btn-webuser-save-perms");
  const btnWebUserPasswd = document.getElementById("btn-webuser-passwd");
  const webUsersFeedback = document.getElementById("webusers-feedback");

  // System & Updates elements
  const updateRecLockBanner = document.getElementById("update-rec-lock-banner");
  const adminUpdateSummary = document.getElementById("admin-update-summary");
  const adminUpdateCommits = document.getElementById("admin-update-commits");
  const btnUpdateCheck = document.getElementById("btn-update-check");
  const btnUpdateRun = document.getElementById("btn-update-run");
  const btnUpdateReload = document.getElementById("btn-update-reload");
  const updateFeedback = document.getElementById("update-feedback");
  const setGitRepoPath = document.getElementById("set-git-repo-path");
  const btnSaveRepoPath = document.getElementById("btn-save-repo-path");
  const btnResetRepoPath = document.getElementById("btn-reset-repo-path");
  const repoPathFeedback = document.getElementById("repo-path-feedback");
  const adminUpdateLog = document.getElementById("admin-update-log");
  let updatePollTimer = null;
  let lastUpdateJobState = "idle";
  let updateCheckBusy = false;
  let updateRunLocked = false;

  function syncWebUserDownloadCheckbox() {{
    if (!webUserRoleSelect || !webUserAllowDownloads) return;
    if (webUserRoleSelect.value === "admin") {{
      webUserAllowDownloads.checked = true;
      webUserAllowDownloads.disabled = true;
    }} else {{
      webUserAllowDownloads.disabled = false;
    }}
  }}
  if (webUserRoleSelect) {{
    webUserRoleSelect.addEventListener("change", syncWebUserDownloadCheckbox);
  }}

  // Native accessible confirmation modal
  const confirmDialog = document.getElementById("confirm-dialog");
  const confirmDialogTitle = document.getElementById("confirm-dialog-title");
  const confirmDialogMessage = document.getElementById("confirm-dialog-message");
  const confirmDialogCancel = document.getElementById("confirm-dialog-cancel");
  const confirmDialogOk = document.getElementById("confirm-dialog-ok");

  function showConfirmModal(title, message, okLabel) {{
    if (!confirmDialog || typeof confirmDialog.showModal !== "function") {{
      return Promise.resolve(window.confirm(message));
    }}
    return new Promise(function(resolve) {{
      confirmDialogTitle.textContent = title || "Confirm Action";
      confirmDialogMessage.textContent = message || "";
      confirmDialogOk.textContent = okLabel || "Confirm";
      function cleanup(result) {{
        confirmDialogCancel.removeEventListener("click", onCancel);
        confirmDialogOk.removeEventListener("click", onOk);
        confirmDialog.removeEventListener("cancel", onCancel);
        if (confirmDialog.open) {{
          confirmDialog.close();
        }}
        resolve(result);
      }}
      function onCancel() {{ cleanup(false); }}
      function onOk() {{ cleanup(true); }}
      confirmDialogCancel.addEventListener("click", onCancel);
      confirmDialogOk.addEventListener("click", onOk);
      confirmDialog.addEventListener("cancel", onCancel);
      confirmDialog.showModal();
    }});
  }}

  function setSettingsFeedback(el, msg, isError) {{
    if (!el) return;
    if (!msg) {{
      el.style.display = "none";
      el.textContent = "";
      return;
    }}
    el.textContent = msg;
    el.style.color = isError ? "#FFA198" : "#7EE787";
    el.style.display = "block";
  }}

  function switchSettingsSubTab(subName) {{
    Object.keys(subtabButtons).forEach(function(key) {{
      const active = key === subName;
      if (subtabButtons[key]) {{
        subtabButtons[key].className = active ? "sub-tab-btn active" : "sub-tab-btn";
        subtabButtons[key].setAttribute("aria-selected", active ? "true" : "false");
      }}
      if (settingsPanes[key]) {{
        settingsPanes[key].style.display = active ? "block" : "none";
      }}
    }});
  }}

  Object.keys(subtabButtons).forEach(function(key) {{
    if (subtabButtons[key]) {{
      subtabButtons[key].addEventListener("click", function() {{ switchSettingsSubTab(key); }});
    }}
  }});

  function updateAudioRecordingLockUi(locked) {{
    if (audioRecLockBanner && btnSaveAudioSettings) {{
      audioRecLockBanner.style.display = locked ? "block" : "none";
      btnSaveAudioSettings.disabled = Boolean(locked);
    }}
    if (updateRecLockBanner && btnUpdateRun) {{
      updateRecLockBanner.style.display = locked ? "block" : "none";
      btnUpdateRun.disabled = Boolean(locked || updateRunLocked || lastUpdateJobState === "running");
    }}
  }}

  function formatDurationLabel(sec, defaultSec) {{
    const val = Math.max(0, Number(sec) || 0);
    if (val <= 0) return "Off (0.0s — Disabled)";
    const numStr = (val === Math.round(val)) ? val.toFixed(1) : String(val);
    const unit = Math.abs(val - 1.0) < 1e-6 ? "second" : "seconds";
    const suffix = Math.abs(val - defaultSec) < 1e-6 ? " (Default)" : "";
    return numStr + " " + unit + suffix;
  }}

  function setSelectOptions(sel, items, selectedVal, customLabelFn) {{
    sel.innerHTML = "";
    let matched = false;
    const targetStr = String(selectedVal);
    items.forEach(function(item) {{
      const opt = document.createElement("option");
      opt.value = String(item[0]);
      opt.textContent = String(item[1]);
      if (opt.value === targetStr || (Number.isFinite(Number(item[0])) && Number.isFinite(Number(selectedVal)) && Math.abs(Number(item[0]) - Number(selectedVal)) < 1e-3)) {{
        opt.selected = true;
        matched = true;
      }}
      sel.appendChild(opt);
    }});
    if (!matched && selectedVal !== undefined && selectedVal !== null && targetStr !== "") {{
      const opt = document.createElement("option");
      opt.value = targetStr;
      opt.textContent = customLabelFn ? customLabelFn(selectedVal) : targetStr;
      opt.selected = true;
      sel.appendChild(opt);
    }}
  }}

  function findCaptureDevice(devId) {{
    if (!adminSettingsCache || !adminSettingsCache.devices) return null;
    const list = adminSettingsCache.devices.capture || [];
    for (let i = 0; i < list.length; i++) {{
      if (list[i].device_id === devId) return list[i];
    }}
    return null;
  }}

  function updateDeviceCapabilitiesUi(useSavedValues) {{
    if (!adminSettingsCache) return;
    const s = adminSettingsCache.audio_settings || {{}};
    const devId = setInputDevice.value || "";
    const dev = findCaptureDevice(devId);
    const known = (s.known_device_defaults && s.known_device_defaults[devId]) || {{}};

    const nativeBitDepths = (dev && Array.isArray(dev.supported_bit_depths)) ? dev.supported_bit_depths : [];
    const bitDepths = [16, 24, 32];
    const sampleRates = (dev && Array.isArray(dev.supported_sample_rates) && dev.supported_sample_rates.length > 0)
      ? dev.supported_sample_rates
      : [44100, 48000, 96000];
    const maxCh = dev ? Math.max(1, dev.max_channels || 1) : 1;

    let targetBd = dev ? dev.max_bit_depth : (s.bit_depth || 24);
    let targetSr = dev ? dev.max_sample_rate : (s.sample_rate || 48000);
    if (useSavedValues && bitDepths.indexOf(Number(s.bit_depth)) !== -1) {{
      targetBd = Number(s.bit_depth);
    }} else if (known.bit_depth && bitDepths.indexOf(Number(known.bit_depth)) !== -1) {{
      targetBd = Number(known.bit_depth);
    }}
    if (useSavedValues && sampleRates.indexOf(Number(s.sample_rate)) !== -1) {{
      targetSr = Number(s.sample_rate);
    }} else if (known.sample_rate && sampleRates.indexOf(Number(known.sample_rate)) !== -1) {{
      targetSr = Number(known.sample_rate);
    }}

    const markNativeBd = nativeBitDepths.length > 0 && nativeBitDepths.length < bitDepths.length;
    setSelectOptions(
      setBitDepth,
      bitDepths.map(function(bd) {{
        const tag = (markNativeBd && nativeBitDepths.indexOf(bd) !== -1) ? " (Hardware Native)" : "";
        return [bd, bd + "-bit PCM" + tag];
      }}),
      targetBd
    );
    setSelectOptions(
      setSampleRate,
      sampleRates.map(function(sr) {{ return [sr, Number(sr).toLocaleString() + " Hz"]; }}),
      targetSr
    );

    const chOpts = [];
    for (let i = 0; i < maxCh; i++) {{
      chOpts.push([i, "Input Channel " + (i + 1) + (i === 0 ? " (Default)" : "")]);
    }}
    setSelectOptions(setInputChannel, chOpts, Number(s.input_channel || 0));
    updateAudioModeAndStoragePreview();
  }}

  function formatRemainingDurationJs(sec) {{
    const total = Math.max(0, Math.floor(Number(sec) || 0));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad2 = function(n) {{ return n < 10 ? "0" + n : String(n); }};
    if (hrs >= 100) return hrs.toLocaleString() + "h " + pad2(mins) + "m";
    return pad2(hrs) + "h " + pad2(mins) + "m " + pad2(s) + "s";
  }}

  function updateAudioModeAndStoragePreview() {{
    const studio = setRecordingMode.value === "studio";
    if (studio) {{
      setChannels.value = "2";
      setChannels.disabled = true;
    }} else {{
      setChannels.disabled = false;
    }}

    const freqVal = Number(setToneFreq.value || 1000);
    const pressVal = Number(setTonePress.value || 0);
    const relVal = Number(setToneRelease.value || 0);
    const pressStr = pressVal > 0 ? (pressVal + "-second") : "disabled (0s)";
    const relStr = relVal > 0
      ? ("emits a " + relVal + "-second release tone (" + freqVal + " Hz) on the Right channel when concluded")
      : "concludes without a release tone (0s)";

    if (studio) {{
      setAudioModeHint.textContent =
        "Studio Split Mode Active: Output WAV is Stereo (2-channel). Microphone is recorded to the Left channel while the Right channel remains silent. " +
        "Holding Talkback mutes Left, plays a " + pressStr + " marker tone (" + freqVal + " Hz), records spoken notes on Right, and " + relStr + ".";
    }} else {{
      setAudioModeHint.textContent =
        "Normal Mode Active: Records microphone directly in Mono (1-channel) or Stereo (2-channel) at the selected bit depth and sample rate. " +
        "Holding Talkback mixes marker tones and spoken notes directly onto the main recording channel(s).";
    }}

    const st = adminSettingsCache && adminSettingsCache.storage;
    if (!st || !st.available) {{
      setStoragePreview.textContent = "Storage: Unavailable";
      setStoragePreview.className = "info-box mono-pre";
      return;
    }}
    const bd = Number(setBitDepth.value || 24);
    const sr = Number(setSampleRate.value || 48000);
    const ch = studio ? 2 : Number(setChannels.value || 1);
    const byteRate = sr * ch * (bd / 8);
    const mbPerMin = (byteRate * 60) / (1024 * 1024);
    const remSec = byteRate > 0 ? (Number(st.free_bytes || 0) / byteRate) : 0;
    const chLabel = studio ? "Studio Split Stereo (2ch)" : (ch >= 2 ? "Stereo (2ch)" : "Mono (1ch)");
    const prefix = st.level === "full"
      ? "⚠ DRIVE FULL — "
      : (st.level === "critical" ? "⚠ CRITICAL LOW SPACE — " : (st.level === "warning" ? "⚠ LOW DISK SPACE — " : ""));
    setStoragePreview.textContent =
      prefix + "/storage Utilization: " + Number(st.used_percent).toFixed(1) + "% used (" +
      st.formatted_free + " free of " + st.formatted_total + ")  •  Rate: " +
      mbPerMin.toFixed(1) + " MB/min (" + bd + "-bit / " + sr.toLocaleString() + " Hz / " + chLabel +
      ")  •  Time Remaining: " + formatRemainingDurationJs(remSec);
    setStoragePreview.className =
      "info-box mono-pre " + (st.level === "full" || st.level === "critical" ? "info-err" : (st.level === "warning" ? "info-warn" : "info-blue"));
  }}

  function renderSambaUsersList(users) {{
    sambaUsersList.innerHTML = "";
    const list = Array.isArray(users) ? users : [];
    if (list.length === 0) {{
      const li = document.createElement("li");
      li.className = "user-list-empty";
      li.textContent = "No Samba users configured.";
      sambaUsersList.appendChild(li);
      return;
    }}
    list.forEach(function(uname) {{
      const li = document.createElement("li");
      li.className = "user-list-item" + (uname === selectedSambaUser ? " selected" : "");
      li.textContent = uname;
      li.addEventListener("click", function() {{
        selectedSambaUser = uname;
        sambaUsernameInput.value = uname;
        renderSambaUsersList(list);
      }});
      sambaUsersList.appendChild(li);
    }});
  }}

  function renderWebUsersList(users) {{
    webUsersList.innerHTML = "";
    const list = Array.isArray(users) ? users : [];
    if (list.length === 0) {{
      const li = document.createElement("li");
      li.className = "user-list-empty";
      li.textContent = "No local Web UI accounts defined.";
      webUsersList.appendChild(li);
      return;
    }}
    list.forEach(function(acct) {{
      const uname = acct.username || "";
      const role = acct.role || "admin";
      const canDl = role === "admin" || Boolean(acct.can_download_files);
      const li = document.createElement("li");
      li.className = "user-list-item" + (uname === selectedWebUser ? " selected" : "");
      const nameSpan = document.createElement("span");
      nameSpan.textContent = uname + (uname === authUser ? " (You)" : "");
      const badgesWrap = document.createElement("span");
      badgesWrap.style.display = "inline-flex";
      badgesWrap.style.gap = "6px";
      const dlBadge = document.createElement("span");
      dlBadge.className = canDl ? "badge badge-conn-ok" : "badge";
      dlBadge.style.padding = "2px 7px";
      dlBadge.style.fontSize = "10px";
      dlBadge.textContent = canDl ? "FILES" : "NO FILES";
      const roleBadge = document.createElement("span");
      roleBadge.className = "badge";
      roleBadge.style.padding = "2px 7px";
      roleBadge.style.fontSize = "10px";
      roleBadge.textContent = role.toUpperCase();
      badgesWrap.appendChild(dlBadge);
      badgesWrap.appendChild(roleBadge);
      li.appendChild(nameSpan);
      li.appendChild(badgesWrap);
      li.addEventListener("click", function() {{
        selectedWebUser = uname;
        webUserUsernameInput.value = uname;
        webUserRoleSelect.value = role === "producer" ? "producer" : "admin";
        webUserAllowDownloads.checked = canDl;
        syncWebUserDownloadCheckbox();
        renderWebUsersList(list);
      }});
      webUsersList.appendChild(li);
    }});
  }}

  function syncWebhookPauseFields() {{
    const enabled = Boolean(setWebhookSendPause && setWebhookSendPause.checked);
    if (setWebhookPauseUrl) setWebhookPauseUrl.disabled = !enabled;
    if (setWebhookResumeUrl) setWebhookResumeUrl.disabled = !enabled;
  }}

  if (setWebhookSendPause) {{
    setWebhookSendPause.addEventListener("change", syncWebhookPauseFields);
  }}

  function renderWebhooksSettings(wh) {{
    if (!wh) return;
    if (setWebhookEnabled) setWebhookEnabled.checked = Boolean(wh.webhook_enabled);
    if (setWebhookUrl) setWebhookUrl.value = wh.webhook_url || "";
    if (setWebhookStartUrl) setWebhookStartUrl.value = wh.webhook_on_record_start_url || "";
    if (setWebhookStopUrl) setWebhookStopUrl.value = wh.webhook_on_record_stop_url || "";
    if (setWebhookSendPause) setWebhookSendPause.checked = Boolean(wh.webhook_send_pause_events);
    if (setWebhookPauseUrl) setWebhookPauseUrl.value = wh.webhook_on_record_pause_url || "";
    if (setWebhookResumeUrl) setWebhookResumeUrl.value = wh.webhook_on_record_resume_url || "";
    if (setWebhookMethod) setWebhookMethod.value = String(wh.webhook_method || "POST").toUpperCase();
    if (setWebhookStopDelay) setWebhookStopDelay.value = String(Number(wh.webhook_stop_delay_sec || 0));
    if (setWebhookTimeout) setWebhookTimeout.value = String(Number(wh.webhook_timeout_sec || 5));
    if (setWebhookAuth) setWebhookAuth.value = wh.webhook_auth_header || "";
    if (setWebhookVerifySsl) setWebhookVerifySsl.checked = wh.webhook_verify_ssl !== false;
    if (setWebhookHeaders) setWebhookHeaders.value = wh.webhook_custom_headers || "";
    syncWebhookPauseFields();
    if (webhookLastDelivery) {{
      if (wh.last_delivery && wh.last_delivery.summary) {{
        webhookLastDelivery.textContent = "Last Delivery: " + wh.last_delivery.summary;
        webhookLastDelivery.className = "info-box mono-pre " + (wh.last_delivery.ok ? "info-ok" : "info-err");
      }} else {{
        webhookLastDelivery.textContent = "Last Delivery: None yet.";
        webhookLastDelivery.className = "info-box mono-pre";
      }}
    }}
  }}

  function collectWebhookPayload() {{
    return {{
      webhook_enabled: Boolean(setWebhookEnabled && setWebhookEnabled.checked),
      webhook_url: setWebhookUrl ? (setWebhookUrl.value || "").trim() : "",
      webhook_on_record_start_url: setWebhookStartUrl ? (setWebhookStartUrl.value || "").trim() : "",
      webhook_on_record_stop_url: setWebhookStopUrl ? (setWebhookStopUrl.value || "").trim() : "",
      webhook_send_pause_events: Boolean(setWebhookSendPause && setWebhookSendPause.checked),
      webhook_on_record_pause_url: setWebhookPauseUrl ? (setWebhookPauseUrl.value || "").trim() : "",
      webhook_on_record_resume_url: setWebhookResumeUrl ? (setWebhookResumeUrl.value || "").trim() : "",
      webhook_method: setWebhookMethod ? setWebhookMethod.value : "POST",
      webhook_stop_delay_sec: setWebhookStopDelay ? Number(setWebhookStopDelay.value || 0) : 0,
      webhook_timeout_sec: setWebhookTimeout ? Number(setWebhookTimeout.value || 5) : 5,
      webhook_auth_header: setWebhookAuth ? (setWebhookAuth.value || "").trim() : "",
      webhook_verify_ssl: Boolean(setWebhookVerifySsl && setWebhookVerifySsl.checked),
      webhook_custom_headers: setWebhookHeaders ? (setWebhookHeaders.value || "") : ""
    }};
  }}

  function renderSslSummary(sslInfo) {{
    if (!sslInfo) return;
    const modeLabel = sslInfo.mode === "self-signed" ? "Self-Signed (Default)" : "Issued / Custom Certificate";
    const validStr = sslInfo.valid ? "✓ Valid" : ("⚠ " + (sslInfo.error || "Invalid"));
    const sans = (Array.isArray(sslInfo.san_entries) && sslInfo.san_entries.length > 0)
      ? sslInfo.san_entries.slice(0, 4).join(", ")
      : "localhost";
    const fp = sslInfo.fingerprint_sha256 ? (sslInfo.fingerprint_sha256.slice(0, 40) + "...") : "--";
    adminSslSummary.textContent = [
      "Status: " + validStr + "  |  Mode: " + modeLabel,
      "Subject: " + (sslInfo.subject || "CN=Alpine-Recording-Station"),
      "SANs: " + sans,
      "Expires: " + (sslInfo.not_after || "N/A"),
      "SHA-256: " + fp
    ].join("\\n");
    adminSslSummary.className = "info-box mono-pre " + (sslInfo.valid ? "info-ok" : "info-warn");
    if (sslInfo.ssl_cert_path !== undefined) setSslCertPath.value = sslInfo.ssl_cert_path || "";
    if (sslInfo.ssl_key_path !== undefined) setSslKeyPath.value = sslInfo.ssl_key_path || "";
  }}

  function renderRemoteSection(rp) {{
    if (!rp) return;
    adminSessionId.textContent = "Session ID: " + (rp.session_id || "--");
    adminSessionPin.textContent = rp.session_passcode || "------";
    adminClientsCount.textContent = "Connected Producers: " + (rp.connected_clients || 0);
    adminSessionUrl.value = rp.session_url || "";
    adminQrImg.src = "/api/qr.svg?v=" + encodeURIComponent(rp.session_id || String(Date.now()));
    setSendTalentMic.checked = Boolean(rp.send_talent_mic);
    setAllowProjectRename.checked = Boolean(rp.allow_project_rename);
    if (setAllowGuestDownloads) {{
      setAllowGuestDownloads.checked = Boolean(rp.allow_guest_downloads);
    }}
    setMaxFails.value = String(rp.max_login_attempts || 5);
    setBanMinutes.value = String(Math.max(1, Math.round((Number(rp.ban_duration_sec) || 900) / 60)));
    setTrustedProxies.value = rp.trusted_proxies || "";
    setServerPort.value = String(rp.configured_port || rp.port || 8443);
    const bannedCount = Array.isArray(rp.banned_ips) ? rp.banned_ips.length : 0;
    btnAdminUnban.textContent = "Unlock IPs (" + bannedCount + ")";
    btnAdminUnban.disabled = bannedCount === 0;
  }}

  function populateAdminSettingsUi(data) {{
    adminSettingsCache = data;
    if (data.network && data.network.primary_ip_display) {{
      settingsIpBadge.textContent = data.network.primary_ip_display;
    }}
    updateAudioRecordingLockUi(Boolean(data.is_recording));

    const s = data.audio_settings || {{}};
    const devs = data.devices || {{ capture: [], playback: [] }};
    const opts = data.options || {{}};

    // Capture devices
    const capOpts = (devs.capture || []).length > 0
      ? devs.capture.map(function(d) {{ return [d.device_id, d.display_name]; }})
      : [["", "No Audio Capture Interface Detected"]];
    setSelectOptions(
      setInputDevice,
      capOpts,
      s.input_device || (devs.capture && devs.capture[0] ? devs.capture[0].device_id : ""),
      function(v) {{ return "[Disconnected] " + v; }}
    );

    // Playback devices
    const playOpts = [["same", "Same as Input USB Audio Interface (Default)"]].concat(
      (devs.playback || []).map(function(d) {{ return [d.device_id, d.display_name]; }})
    );
    setSelectOptions(setOutputDevice, playOpts, s.output_device || "same");

    setRecordingMode.value = s.studio_mode ? "studio" : "normal";
    setChannels.value = String(s.studio_mode ? 2 : (s.channels || 1));

    setSelectOptions(
      setToneFreq,
      opts.talkback_tone_freqs || [],
      s.talkback_tone_hz,
      function(v) {{ return v + " Hz (Custom)"; }}
    );
    const durOptsPress = (opts.talkback_tone_durations || []).map(function(v) {{ return [v, formatDurationLabel(v, 1.0)]; }});
    const durOptsRel = (opts.talkback_tone_durations || []).map(function(v) {{ return [v, formatDurationLabel(v, 0.5)]; }});
    setSelectOptions(setTonePress, durOptsPress, s.talkback_tone_duration_sec, function(v) {{ return formatDurationLabel(v, 1.0); }});
    setSelectOptions(setToneRelease, durOptsRel, s.talkback_release_tone_duration_sec, function(v) {{ return formatDurationLabel(v, 0.5); }});
    setSelectOptions(setMuteAutoPause, opts.mute_auto_pause_timeouts || [], s.mute_auto_pause_timeout_sec, function(v) {{ return v + " seconds (Custom)"; }});
    setSelectOptions(setAutoPauseStop, opts.auto_pause_session_timeouts || [], s.auto_pause_session_timeout_sec, function(v) {{ return v + " seconds (Custom)"; }});
    setOsk.value = s.on_screen_keyboard ? "true" : "false";
    setSelectOptions(setClockTime, opts.clock_time_formats || [], s.clock_time_format || "12h");
    setSelectOptions(setClockDate, opts.clock_date_formats || [], s.clock_date_format || "YYYY-MM-DD");
    updateDeviceCapabilitiesUi(true);

    // Prompter
    const ps = data.prompter_settings || {{}};
    setPrompterFont.value = String(ps.prompter_font_size || 36);
    setPrompterScrollMode.value = ps.prompter_scroll_mode === "autoscroll" ? "autoscroll" : "direct";
    setPrompterSpeed.value = String(Math.round(Number(ps.prompter_autoscroll_speed || 45)));

    // Samba, Webhooks, Remote Producer, SSL, Web Users, System Updates
    renderWebhooksSettings(data.webhooks);
    renderSambaUsersList((data.samba && data.samba.users) || []);
    renderRemoteSection(data.remote_producer);
    renderSslSummary(data.ssl);
    renderWebUsersList(data.web_users || []);
    renderSystemUpdateUi(data.system_update);
  }}

  async function loadAdminSettings(rescanHardware) {{
    if (!isAdminUser()) return;
    try {{
      const url = rescanHardware ? "/api/admin/settings?rescan=1" : "/api/admin/settings";
      const r = await fetch(url, {{ cache: "no-store" }});
      const d = await r.json();
      if (r.ok && d.ok) {{
        populateAdminSettingsUi(d);
        if (rescanHardware) {{
          setSettingsFeedback(audioSettingsFeedback, "✓ Rescanned connected audio hardware.", false);
        }}
      }} else {{
        setSettingsFeedback(audioSettingsFeedback, d.error || "Could not load studio settings.", true);
      }}
    }} catch (_e) {{
      setSettingsFeedback(audioSettingsFeedback, "Network error loading studio settings.", true);
    }}
  }}

  btnReloadAllSettings.addEventListener("click", function() {{ loadAdminSettings(false); }});
  btnRescanAudio.addEventListener("click", function() {{ loadAdminSettings(true); }});
  setInputDevice.addEventListener("change", function() {{ updateDeviceCapabilitiesUi(false); }});
  [setBitDepth, setSampleRate, setRecordingMode, setChannels, setToneFreq, setTonePress, setToneRelease].forEach(function(el) {{
    el.addEventListener("change", updateAudioModeAndStoragePreview);
  }});

  btnSaveAudioSettings.addEventListener("click", async function() {{
    btnSaveAudioSettings.disabled = true;
    setSettingsFeedback(audioSettingsFeedback, "Saving audio & recording settings...", false);
    try {{
      const payload = {{
        input_device: setInputDevice.value,
        output_device: setOutputDevice.value,
        bit_depth: Number(setBitDepth.value),
        sample_rate: Number(setSampleRate.value),
        studio_mode: setRecordingMode.value === "studio",
        channels: setRecordingMode.value === "studio" ? 2 : Number(setChannels.value),
        input_channel: Number(setInputChannel.value),
        talkback_tone_hz: Number(setToneFreq.value),
        talkback_tone_duration_sec: Number(setTonePress.value),
        talkback_release_tone_duration_sec: Number(setToneRelease.value),
        mute_auto_pause_timeout_sec: Number(setMuteAutoPause.value),
        auto_pause_session_timeout_sec: Number(setAutoPauseStop.value),
        on_screen_keyboard: setOsk.value === "true",
        clock_time_format: setClockTime.value,
        clock_date_format: setClockDate.value
      }};
      const r = await fetch("/api/admin/settings/audio", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const d = await r.json();
      if (r.ok && d.ok) {{
        setSettingsFeedback(audioSettingsFeedback, "✓ " + (d.message || "Audio settings saved."), false);
        if (d.storage && adminSettingsCache) {{
          adminSettingsCache.storage = d.storage;
          updateAudioModeAndStoragePreview();
        }}
      }} else {{
        setSettingsFeedback(audioSettingsFeedback, d.error || "Failed to save audio settings.", true);
      }}
    }} catch (_e) {{
      setSettingsFeedback(audioSettingsFeedback, "Network error saving audio settings.", true);
    }} finally {{
      btnSaveAudioSettings.disabled = latestIsRecording || latestIsRecordPaused;
    }}
  }});

  btnSavePrompterSettings.addEventListener("click", async function() {{
    btnSavePrompterSettings.disabled = true;
    try {{
      const payload = {{
        prompter_font_size: Number(setPrompterFont.value),
        prompter_scroll_mode: setPrompterScrollMode.value,
        prompter_autoscroll_speed: Number(setPrompterSpeed.value)
      }};
      const r = await fetch("/api/admin/settings/prompter", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const d = await r.json();
      if (r.ok && d.ok) {{
        setSettingsFeedback(prompterSettingsFeedback, "✓ " + (d.message || "Prompter settings saved."), false);
      }} else {{
        setSettingsFeedback(prompterSettingsFeedback, d.error || "Failed to save prompter settings.", true);
      }}
    }} catch (_e) {{
      setSettingsFeedback(prompterSettingsFeedback, "Network error saving prompter settings.", true);
    }} finally {{
      btnSavePrompterSettings.disabled = false;
    }}
  }});

  if (btnSaveWebhooks) {{
    btnSaveWebhooks.addEventListener("click", async function() {{
      btnSaveWebhooks.disabled = true;
      setSettingsFeedback(webhooksFeedback, "Saving webhook settings...", false);
      try {{
        const r = await fetch("/api/admin/settings/webhooks", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(collectWebhookPayload())
        }});
        const d = await r.json();
        if (r.ok && d.ok) {{
          if (d.webhooks) renderWebhooksSettings(d.webhooks);
          setSettingsFeedback(webhooksFeedback, "✓ " + (d.message || "Webhook settings saved."), false);
        }} else {{
          setSettingsFeedback(webhooksFeedback, d.error || "Failed to save webhook settings.", true);
        }}
      }} catch (_e) {{
        setSettingsFeedback(webhooksFeedback, "Network error saving webhook settings.", true);
      }} finally {{
        btnSaveWebhooks.disabled = false;
      }}
    }});
  }}

  if (btnTestWebhook) {{
    btnTestWebhook.addEventListener("click", async function() {{
      btnTestWebhook.disabled = true;
      const evt = setWebhookTestEvent ? setWebhookTestEvent.value : "recording_started";
      setSettingsFeedback(webhooksFeedback, "Sending test '" + evt + "' webhook...", false);
      try {{
        const payload = collectWebhookPayload();
        payload.event = evt;
        const r = await fetch("/api/admin/settings/webhooks/test", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(payload)
        }});
        const d = await r.json();
        if (d.delivery && webhookLastDelivery) {{
          webhookLastDelivery.textContent = "Last Delivery: " + (d.delivery.summary || "");
          webhookLastDelivery.className = "info-box mono-pre " + (d.delivery.ok ? "info-ok" : "info-err");
        }}
        if (r.ok && d.ok) {{
          setSettingsFeedback(webhooksFeedback, "✓ " + (d.message || "Webhook test succeeded."), false);
        }} else {{
          setSettingsFeedback(webhooksFeedback, "⚠ " + (d.error || "Webhook test failed."), true);
        }}
      }} catch (_e) {{
        setSettingsFeedback(webhooksFeedback, "Network error testing webhook.", true);
      }} finally {{
        btnTestWebhook.disabled = false;
      }}
    }});
  }}

  // Samba handlers
  async function submitSambaAction(endpoint) {{
    const uname = (sambaUsernameInput.value || "").trim();
    const pw = sambaPasswordInput.value || "";
    const pw2 = sambaPasswordConfirmInput.value || "";
    if (pw !== pw2) {{
      setSettingsFeedback(sambaFeedback, "Passwords do not match.", true);
      return;
    }}
    try {{
      const r = await fetch(endpoint, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ username: uname, password: pw }})
      }});
      const d = await r.json();
      setSettingsFeedback(sambaFeedback, d.ok ? ("✓ " + d.message) : (d.error || "Samba operation failed."), !d.ok);
      if (d.ok) {{
        sambaPasswordInput.value = "";
        sambaPasswordConfirmInput.value = "";
        renderSambaUsersList(d.users || []);
      }}
    }} catch (_e) {{
      setSettingsFeedback(sambaFeedback, "Network error updating Samba users.", true);
    }}
  }}
  btnSambaAdd.addEventListener("click", function() {{ submitSambaAction("/api/admin/samba/add"); }});
  btnSambaPasswd.addEventListener("click", function() {{ submitSambaAction("/api/admin/samba/password"); }});
  btnSambaRemove.addEventListener("click", async function() {{
    const uname = selectedSambaUser || (sambaUsernameInput.value || "").trim();
    if (!uname) {{
      setSettingsFeedback(sambaFeedback, "Select a Samba user to remove first.", true);
      return;
    }}
    const confirmed = await showConfirmModal(
      "Remove Samba User",
      "Revoke Samba share access for '" + uname + "'?",
      "Remove User"
    );
    if (!confirmed) return;
    try {{
      const r = await fetch("/api/admin/samba/remove", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ username: uname }})
      }});
      const d = await r.json();
      setSettingsFeedback(sambaFeedback, d.ok ? ("✓ " + d.message) : (d.error || "Could not remove user."), !d.ok);
      if (d.ok) {{
        selectedSambaUser = "";
        sambaUsernameInput.value = "";
        renderSambaUsersList(d.users || []);
      }}
    }} catch (_e) {{
      setSettingsFeedback(sambaFeedback, "Network error removing Samba user.", true);
    }}
  }});

  // Remote Producer & SSL handlers
  btnCopySessionUrl.addEventListener("click", async function() {{
    const txt = adminSessionUrl.value || "";
    if (!txt) return;
    try {{
      await navigator.clipboard.writeText(txt);
      setSettingsFeedback(remoteSettingsFeedback, "✓ Session invite URL copied to clipboard.", false);
    }} catch (_e) {{
      adminSessionUrl.select();
      document.execCommand("copy");
      setSettingsFeedback(remoteSettingsFeedback, "✓ Session invite URL copied.", false);
    }}
  }});

  btnAdminRotateSession.addEventListener("click", async function() {{
    try {{
      const r = await fetch("/api/admin/remote/rotate", {{ method: "POST" }});
      const d = await r.json();
      if (r.ok && d.ok) {{
        adminSessionId.textContent = "Session ID: " + d.session_id;
        adminSessionPin.textContent = d.session_passcode;
        adminSessionUrl.value = d.session_url || "";
        adminQrImg.src = "/api/qr.svg?v=" + encodeURIComponent(d.session_id + "-" + Date.now());
        setSettingsFeedback(remoteSettingsFeedback, "✓ " + d.message, false);
      }} else {{
        setSettingsFeedback(remoteSettingsFeedback, d.error || "Could not rotate session.", true);
      }}
    }} catch (_e) {{
      setSettingsFeedback(remoteSettingsFeedback, "Network error rotating session.", true);
    }}
  }});

  btnSaveRemoteSettings.addEventListener("click", async function() {{
    try {{
      const payload = {{
        send_talent_mic: Boolean(setSendTalentMic.checked),
        allow_project_rename: Boolean(setAllowProjectRename.checked),
        allow_guest_downloads: Boolean(setAllowGuestDownloads && setAllowGuestDownloads.checked),
        max_login_attempts: Number(setMaxFails.value),
        ban_minutes: Number(setBanMinutes.value),
        trusted_proxies: setTrustedProxies.value,
        port: Number(setServerPort.value)
      }};
      const r = await fetch("/api/admin/remote/settings", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const d = await r.json();
      setSettingsFeedback(remoteSettingsFeedback, d.ok ? ("✓ " + d.message) : (d.error || "Could not save settings."), !d.ok);
    }} catch (_e) {{
      setSettingsFeedback(remoteSettingsFeedback, "Network error saving Remote Producer settings.", true);
    }}
  }});

  btnAdminUnban.addEventListener("click", async function() {{
    try {{
      const r = await fetch("/api/admin/remote/unban", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{}})
      }});
      const d = await r.json();
      if (r.ok && d.ok) {{
        const rem = Array.isArray(d.banned_ips) ? d.banned_ips.length : 0;
        btnAdminUnban.textContent = "Unlock IPs (" + rem + ")";
        btnAdminUnban.disabled = rem === 0;
        setSettingsFeedback(remoteSettingsFeedback, "✓ " + d.message, false);
      }}
    }} catch (_e) {{
      setSettingsFeedback(remoteSettingsFeedback, "Network error clearing bans.", true);
    }}
  }});

  async function submitSslAction(endpoint, bodyObj) {{
    try {{
      const r = await fetch(endpoint, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(bodyObj || {{}})
      }});
      const d = await r.json();
      if (d.ssl) renderSslSummary(d.ssl);
      setSettingsFeedback(sslFeedback, d.ok ? ("✓ " + d.message + " (Reloading TLS listener...)") : (d.error || "SSL action failed."), !d.ok);
    }} catch (_e) {{
      setSettingsFeedback(sslFeedback, "Network error updating SSL certificate.", true);
    }}
  }}
  btnSslImport.addEventListener("click", function() {{ submitSslAction("/api/admin/ssl/import", {{}}); }});
  btnSslRegen.addEventListener("click", async function() {{
    const ok = await showConfirmModal(
      "Regenerate Self-Signed Certificate",
      "Replace the current TLS certificate with a newly generated self-signed certificate? Active connections will briefly reconnect.",
      "Regenerate Cert"
    );
    if (ok) submitSslAction("/api/admin/ssl/regenerate", {{}});
  }});
  btnSslCustom.addEventListener("click", function() {{
    submitSslAction("/api/admin/ssl/custom", {{
      cert_path: (setSslCertPath.value || "").trim(),
      key_path: (setSslKeyPath.value || "").trim()
    }});
  }});

  // Web UI Local Logins handlers
  async function submitWebUserAction(endpoint, includeRole) {{
    const uname = (webUserUsernameInput.value || "").trim();
    const pw = webUserPasswordInput.value || "";
    const pw2 = webUserPasswordConfirmInput.value || "";
    if (pw !== pw2) {{
      setSettingsFeedback(webUsersFeedback, "Passwords do not match.", true);
      return;
    }}
    const payload = {{ username: uname, password: pw }};
    if (includeRole) {{
      payload.role = webUserRoleSelect.value || "admin";
      payload.can_download_files = payload.role === "admin" ? true : Boolean(webUserAllowDownloads && webUserAllowDownloads.checked);
    }}
    try {{
      const r = await fetch(endpoint, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const d = await r.json();
      setSettingsFeedback(webUsersFeedback, d.ok ? ("✓ " + d.message) : (d.error || "Account update failed."), !d.ok);
      if (d.ok) {{
        webUserPasswordInput.value = "";
        webUserPasswordConfirmInput.value = "";
        renderWebUsersList(d.users || []);
      }}
    }} catch (_e) {{
      setSettingsFeedback(webUsersFeedback, "Network error updating Web UI accounts.", true);
    }}
  }}
  btnWebUserAdd.addEventListener("click", function() {{ submitWebUserAction("/api/admin/web-users/add", true); }});
  btnWebUserPasswd.addEventListener("click", function() {{ submitWebUserAction("/api/admin/web-users/password", false); }});
  if (btnWebUserSavePerms) {{
    btnWebUserSavePerms.addEventListener("click", async function() {{
      const uname = selectedWebUser || (webUserUsernameInput.value || "").trim();
      if (!uname) {{
        setSettingsFeedback(webUsersFeedback, "Select a local account first.", true);
        return;
      }}
      const nextRole = webUserRoleSelect.value || "admin";
      const nextDl = nextRole === "admin" ? true : Boolean(webUserAllowDownloads && webUserAllowDownloads.checked);
      try {{
        const r = await fetch("/api/admin/web-users/permissions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            username: uname,
            role: nextRole,
            can_download_files: nextDl
          }})
        }});
        const d = await r.json();
        setSettingsFeedback(webUsersFeedback, d.ok ? ("✓ " + d.message) : (d.error || "Could not update permissions."), !d.ok);
        if (d.ok) {{
          renderWebUsersList(d.users || []);
          if (uname.toLowerCase() === (authUser || "").toLowerCase()) {{
            authRole = nextRole;
            canDownloadFiles = nextDl;
            navTabFiles.style.display = canDownloadFiles ? "inline-block" : "none";
            navTabSettings.style.display = isAdminUser() ? "inline-block" : "none";
          }}
        }}
      }} catch (_e) {{
        setSettingsFeedback(webUsersFeedback, "Network error updating account permissions.", true);
      }}
    }});
  }}
  btnWebUserRemove.addEventListener("click", async function() {{
    const uname = selectedWebUser || (webUserUsernameInput.value || "").trim();
    if (!uname) {{
      setSettingsFeedback(webUsersFeedback, "Select a local account to remove first.", true);
      return;
    }}
    const confirmed = await showConfirmModal(
      "Remove Local Web UI Account",
      "Remove standing Web UI access for '" + uname + "'?",
      "Remove Account"
    );
    if (!confirmed) return;
    try {{
      const r = await fetch("/api/admin/web-users/remove", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ username: uname }})
      }});
      const d = await r.json();
      setSettingsFeedback(webUsersFeedback, d.ok ? ("✓ " + d.message) : (d.error || "Could not remove account."), !d.ok);
      if (d.ok) {{
        selectedWebUser = "";
        webUserUsernameInput.value = "";
        renderWebUsersList(d.users || []);
      }}
    }} catch (_e) {{
      setSettingsFeedback(webUsersFeedback, "Network error removing account.", true);
    }}
  }});

  // System & Updates handlers
  function stopUpdatePolling() {{
    if (updatePollTimer) {{
      clearInterval(updatePollTimer);
      updatePollTimer = null;
    }}
  }}

  function startUpdatePolling() {{
    if (updatePollTimer) return;
    updatePollTimer = setInterval(pollSystemUpdateStatus, 1500);
  }}

  function renderSystemUpdateUi(su) {{
    if (!su || !adminUpdateSummary) return;
    const repo = su.repo || {{}};
    const job = su.job || {{}};
    const jobState = String(job.state || "idle");
    const wasRunning = lastUpdateJobState === "running";
    lastUpdateJobState = jobState;

    if (document.activeElement !== setGitRepoPath) {{
      setGitRepoPath.value = repo.configured_path || "";
    }}

    const lines = [];
    if (!repo.git_available) {{
      lines.push("Status: ⚠ git binary not found on this system");
    }} else if (!repo.repo_valid) {{
      lines.push("Status: ⚠ Repository not configured / invalid");
      if (repo.repo_error) lines.push("Details: " + repo.repo_error);
    }} else {{
      const dirtyWarn = repo.dirty ? ("  |  ⚠ Uncommitted changes: " + (repo.dirty_files || []).join(", ")) : "  |  Working tree clean";
      lines.push("Repository: " + (repo.repo_path || "--"));
      lines.push("Branch: " + (repo.branch || "unknown") + "  |  Commit: " + (repo.commit_hash || "unknown") + dirtyWarn);
      if (repo.commit_subject) lines.push("Latest: " + repo.commit_subject);
      if (repo.remote_url) lines.push("Remote: " + repo.remote_url);
      if (repo.last_check) {{
        const chk = repo.last_check;
        lines.push("Remote Check: " + (chk.ok ? (chk.message || "Checked") : ("⚠ " + (chk.error || "Check failed"))));
      }}
    }}
    if (jobState && jobState !== "idle") {{
      const labelMap = {{
        running: "↻ Updating (" + (job.step || "running") + ")",
        succeeded: "✓ Update Succeeded",
        failed: "⚠ Update Failed"
      }};
      lines.push("Last Update: " + (labelMap[jobState] || jobState) + (job.message ? " — " + job.message : ""));
    }}
    adminUpdateSummary.textContent = lines.join("\\n");
    if (jobState === "failed" || !repo.git_available || !repo.repo_valid || repo.dirty) {{
      adminUpdateSummary.className = "info-box mono-pre " + (jobState === "failed" || !repo.git_available || !repo.repo_valid ? "info-err" : "info-warn");
    }} else if (jobState === "running") {{
      adminUpdateSummary.className = "info-box mono-pre info-blue";
    }} else if (jobState === "succeeded" || (repo.last_check && repo.last_check.ok && repo.last_check.up_to_date)) {{
      adminUpdateSummary.className = "info-box mono-pre info-ok";
    }} else {{
      adminUpdateSummary.className = "info-box mono-pre";
    }}

    const incoming = (repo.last_check && Array.isArray(repo.last_check.incoming_commits)) ? repo.last_check.incoming_commits : [];
    if (incoming.length > 0) {{
      adminUpdateCommits.textContent = "Incoming commits:\\n" + incoming.join("\\n");
      adminUpdateCommits.style.display = "block";
    }} else {{
      adminUpdateCommits.style.display = "none";
      adminUpdateCommits.textContent = "";
    }}

    updateRunLocked = (!repo.git_available || !repo.repo_valid || !repo.sh_available || Boolean(repo.dirty));
    if (btnUpdateCheck) {{
      btnUpdateCheck.disabled = Boolean(updateCheckBusy || jobState === "running" || !repo.git_available || !repo.repo_valid);
    }}
    if (btnUpdateRun) {{
      btnUpdateRun.disabled = Boolean(latestIsRecording || latestIsRecordPaused || updateRunLocked || jobState === "running");
    }}
    if (btnUpdateReload) {{
      btnUpdateReload.style.display = (jobState === "succeeded") ? "inline-block" : "none";
    }}

    if (adminUpdateLog) {{
      const logTxt = String(job.log_tail || "").trim();
      const shouldStickBottom = (adminUpdateLog.scrollHeight - adminUpdateLog.scrollTop - adminUpdateLog.clientHeight) < 40;
      adminUpdateLog.textContent = logTxt || "No update log yet.";
      if (jobState === "running" || shouldStickBottom) {{
        adminUpdateLog.scrollTop = adminUpdateLog.scrollHeight;
      }}
    }}

    if (jobState === "running") {{
      setSettingsFeedback(updateFeedback, "↻ " + (job.message || "Update running..."), false);
      startUpdatePolling();
    }} else if (wasRunning) {{
      stopUpdatePolling();
      if (jobState === "succeeded") {{
        setSettingsFeedback(updateFeedback, "✓ " + (job.message || "Update completed successfully."), false);
        loadAdminSettings(false);
      }} else if (jobState === "failed") {{
        setSettingsFeedback(updateFeedback, "⚠ " + (job.message || "Update failed."), true);
      }}
    }}
  }}

  async function pollSystemUpdateStatus() {{
    if (!isAdminUser()) {{
      stopUpdatePolling();
      return;
    }}
    try {{
      const r = await fetch("/api/admin/system/update/status", {{ cache: "no-store" }});
      if (r.status === 401 || r.status === 403) {{
        stopUpdatePolling();
        return;
      }}
      const d = await r.json();
      if (r.ok && d.ok) {{
        if (d.is_recording !== undefined) {{
          updateAudioRecordingLockUi(Boolean(d.is_recording));
        }}
        renderSystemUpdateUi(d);
      }}
    }} catch (_e) {{
      if (lastUpdateJobState === "running") {{
        setSettingsFeedback(updateFeedback, "↻ Studio service is restarting after install.sh — waiting to reconnect...", false);
      }}
    }}
  }}

  if (btnUpdateCheck) {{
    btnUpdateCheck.addEventListener("click", async function() {{
      updateCheckBusy = true;
      btnUpdateCheck.disabled = true;
      setSettingsFeedback(updateFeedback, "↻ Checking remote Git repository for updates...", false);
      try {{
        const r = await fetch("/api/admin/system/update/check", {{ method: "POST" }});
        const d = await r.json();
        if (d.system_update) {{
          renderSystemUpdateUi(d.system_update);
        }}
        setSettingsFeedback(
          updateFeedback,
          d.ok ? ("✓ " + (d.message || "Update check complete.")) : (d.error || "Update check failed."),
          !d.ok
        );
      }} catch (_e) {{
        setSettingsFeedback(updateFeedback, "Network error checking for updates.", true);
      }} finally {{
        updateCheckBusy = false;
        if (btnUpdateCheck) btnUpdateCheck.disabled = (lastUpdateJobState === "running");
      }}
    }});
  }}

  if (btnUpdateRun) {{
    btnUpdateRun.addEventListener("click", async function() {{
      const confirmed = await showConfirmModal(
        "Update Repository & Run install.sh",
        "This will run git pull --ff-only and execute install.sh as a detached background task. The studio kiosk and Web UI will briefly restart when install.sh completes. Continue?",
        "Update Now"
      );
      if (!confirmed) return;
      btnUpdateRun.disabled = true;
      setSettingsFeedback(updateFeedback, "↻ Starting Git update and install.sh...", false);
      try {{
        const r = await fetch("/api/admin/system/update/run", {{ method: "POST" }});
        const d = await r.json();
        if (d.system_update) {{
          renderSystemUpdateUi(d.system_update);
        }}
        if (r.ok && d.ok) {{
          setSettingsFeedback(updateFeedback, "↻ " + (d.message || "Update started..."), false);
          startUpdatePolling();
        }} else {{
          setSettingsFeedback(updateFeedback, d.error || "Could not start update.", true);
        }}
      }} catch (_e) {{
        setSettingsFeedback(updateFeedback, "Network error starting update.", true);
      }}
    }});
  }}

  if (btnUpdateReload) {{
    btnUpdateReload.addEventListener("click", function() {{
      window.location.reload();
    }});
  }}

  async function saveRepoPath(nextPath) {{
    setSettingsFeedback(repoPathFeedback, "", false);
    try {{
      const r = await fetch("/api/admin/system/update/config", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ repo_path: nextPath }})
      }});
      const d = await r.json();
      if (d.system_update) {{
        renderSystemUpdateUi(d.system_update);
      }}
      setSettingsFeedback(
        repoPathFeedback,
        d.ok ? ("✓ " + (d.message || "Repository path saved.")) : (d.error || "Could not save path."),
        !d.ok
      );
    }} catch (_e) {{
      setSettingsFeedback(repoPathFeedback, "Network error saving repository path.", true);
    }}
  }}

  if (btnSaveRepoPath) {{
    btnSaveRepoPath.addEventListener("click", function() {{
      saveRepoPath((setGitRepoPath.value || "").trim());
    }});
  }}
  if (btnResetRepoPath) {{
    btnResetRepoPath.addEventListener("click", function() {{
      setGitRepoPath.value = "";
      saveRepoPath("");
    }});
  }}

  showView(isAuthenticated);
  if (!isAuthenticated) {{
    if (initialRetryAfter > 0) {{
      startLockoutCountdown(initialRetryAfter, initialError);
    }} else if (initialError) {{
      loginError.textContent = initialError;
      loginError.style.display = "block";
    }}
  }}
  refreshMicAndTalkbackUi();
  requestAnimationFrame(drawVuMeter);
}})();
</script>
</body>
</html>
"""


def html_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )
