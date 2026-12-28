"""Restart-safe Git repository updater and install.sh runner.

This module uses **only Python standard library imports** at top level and
inside ``run_update_worker()`` because ``install.sh`` replaces
``/opt/alpine-recorder/app`` on disk while the detached worker is running.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("AlpineRecorder.SystemUpdater")

UPDATE_STATUS_FILENAME = "update_status.json"
UPDATE_LOG_FILENAME = "update.log"
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_INSTALL_SH_NAME = "install.sh"

_DEFAULT_REPO_CANDIDATES: Tuple[Path, ...] = (
    Path(__file__).resolve().parent.parent,
    Path("/storage/Alpine-Recording-Station"),
    Path("/storage/.alpine-recorder/repo"),
    Path("/root/Alpine-Recording-Station"),
    Path("/opt/Alpine-Recording-Station"),
    Path("/opt/alpine-recorder"),
    Path("/usr/local/src/Alpine-Recording-Station"),
)


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text or "")


def _sanitize_remote_url(url: str) -> str:
    """Remove embedded user:pass credentials from HTTP(S) remote URLs."""
    raw = (url or "").strip()
    if not raw:
        return ""
    if raw.lower().startswith(("http://", "https://")):
        try:
            parsed = urllib.parse.urlsplit(raw)
            if parsed.username is not None or parsed.password is not None:
                host = parsed.hostname or ""
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
                return urllib.parse.urlunsplit(
                    (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
                )
        except Exception:
            return raw
    return raw


def _is_pyc_path(rel_path: str) -> bool:
    """Return True if a repository-relative path points to Python bytecode cache."""
    norm = (rel_path or "").strip().replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    return (
        norm.endswith(".pyc")
        or norm.endswith(".pyo")
        or norm.startswith("__pycache__/")
        or "/__pycache__/" in norm
    )


def validate_git_repo_dir(path: Path) -> Tuple[bool, str]:
    """Validate that ``path`` is a Git working tree containing a safe ``install.sh``."""
    try:
        resolved = path.expanduser().resolve()
    except OSError as exc:
        return (False, f"Invalid repository path: {exc}")

    if not resolved.exists() or not resolved.is_dir():
        return (False, f"Directory does not exist: {resolved}")

    git_marker = resolved / ".git"
    if not git_marker.exists():
        return (False, f"Not a Git repository (missing .git): {resolved}")

    install_sh = resolved / _INSTALL_SH_NAME
    if not install_sh.is_file():
        return (False, f"Missing {_INSTALL_SH_NAME} in repository: {resolved}")

    try:
        install_resolved = install_sh.resolve()
        if install_resolved.parent != resolved:
            return (
                False,
                f"{_INSTALL_SH_NAME} must reside directly inside the repository directory.",
            )
    except OSError as exc:
        return (False, f"Cannot resolve {_INSTALL_SH_NAME}: {exc}")

    return (True, "")


def _pid_is_alive(pid: int) -> bool:
    """Return True if process ``pid`` appears to still be running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write JSON dictionary to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(data, indent=2, sort_keys=True)
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(path)


def _read_json_dict(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        return None
    return None


def _read_log_tail(log_path: Path, max_bytes: int = 24000) -> str:
    if not log_path.is_file():
        return ""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(max(0, size - max_bytes))
                chunk = fh.read()
                text = chunk.decode("utf-8", errors="replace")
                nl = text.find("\n")
                if nl >= 0 and nl < len(text) - 1:
                    text = text[nl + 1 :]
                return "... (earlier output truncated) ...\n" + text
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _parse_porcelain_paths(output: str) -> Tuple[List[str], List[str]]:
    """Split ``git status --porcelain --untracked-files=no`` output into (pyc_files, other_files)."""
    pyc_files: List[str] = []
    other_files: List[str] = []
    for raw_line in (output or "").splitlines():
        line = raw_line.rstrip("\r\n")
        if len(line) < 4:
            continue
        path_part = line[3:].strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1].strip()
        if path_part.startswith('"') and path_part.endswith('"') and len(path_part) >= 2:
            path_part = path_part[1:-1]
        if not path_part:
            continue
        if _is_pyc_path(path_part):
            pyc_files.append(path_part)
        else:
            other_files.append(path_part)
    return (pyc_files, other_files)


def _run_git_cmd(
    git_bin: str,
    repo_path: Path,
    args: List[str],
    timeout: float = 30.0,
) -> Tuple[int, str, str]:
    """Execute a git command safely without shell invocation."""
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    cmd = [git_bin, "-c", f"safe.directory={repo_path}", "-C", str(repo_path), *args]
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            env=env,
        )
        return (int(res.returncode), res.stdout or "", res.stderr or "")
    except subprocess.TimeoutExpired:
        return (124, "", f"git {' '.join(args)} timed out after {int(timeout)}s.")
    except OSError as exc:
        return (127, "", f"Failed to execute git: {exc}")


def _default_job_status(log_path: Path) -> Dict[str, Any]:
    return {
        "state": "idle",
        "step": "idle",
        "started_at": 0.0,
        "finished_at": 0.0,
        "pid": 0,
        "repo_path": "",
        "branch": "",
        "before_commit": "",
        "after_commit": "",
        "exit_code": None,
        "message": "No update has been run yet.",
        "log_path": str(log_path),
        "log_tail": "",
    }


def _append_worker_log(log_file: Path, line: str) -> None:
    clean = _strip_ansi(line)
    if not clean.endswith("\n"):
        clean += "\n"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write(clean)
            fh.flush()
    except OSError:
        pass


def _stream_command_to_log(
    cmd: List[str],
    *,
    cwd: Path,
    log_file: Path,
    env: Dict[str, str],
) -> int:
    """Run a command and stream combined stdout/stderr lines into ``log_file``."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        close_fds=True,
        env=env,
    )
    if proc.stdout is not None:
        try:
            for line in proc.stdout:
                _append_worker_log(log_file, line)
        finally:
            proc.stdout.close()
    return int(proc.wait())


def run_update_worker(
    repo_dir: Path,
    status_file: Path,
    log_file: Path,
    git_bin: str,
    sh_bin: str,
) -> int:
    """Detached worker: pulls latest Git commit and runs ``install.sh``."""
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except Exception:
            pass

    repo_path = Path(repo_dir).resolve()
    status_path = Path(status_file)
    log_path = Path(log_file)

    current_status: Dict[str, Any] = _read_json_dict(status_path) or _default_job_status(log_path)
    started_at = float(current_status.get("started_at") or time.time())

    def _write_status(**updates: Any) -> None:
        current_status.update(updates)
        current_status["pid"] = os.getpid()
        current_status["log_path"] = str(log_path)
        current_status["started_at"] = started_at
        try:
            _atomic_write_json(status_path, current_status)
        except OSError:
            pass

    def _fail(message: str, exit_code: int = 1) -> int:
        _append_worker_log(log_path, f"[ERROR] {message}")
        _write_status(
            state="failed",
            step="error",
            exit_code=int(exit_code),
            finished_at=time.time(),
            message=message,
        )
        return int(exit_code)

    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"

    ok_repo, repo_err = validate_git_repo_dir(repo_path)
    if not ok_repo:
        return _fail(repo_err, exit_code=1)

    rc_br, out_br, _err_br = _run_git_cmd(git_bin, repo_path, ["rev-parse", "--abbrev-ref", "HEAD"])
    branch = out_br.strip() if rc_br == 0 else ""
    rc_hc, out_hc, _err_hc = _run_git_cmd(git_bin, repo_path, ["rev-parse", "--short", "HEAD"])
    before_commit = out_hc.strip() if rc_hc == 0 else ""

    _append_worker_log(log_path, f"=== Alpine Recording Station Update ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")
    _append_worker_log(log_path, f"Repository: {repo_path}")
    _append_worker_log(log_path, f"Branch: {branch or 'unknown'} | Current commit: {before_commit or 'unknown'}")

    _write_status(
        state="running",
        step="checking",
        repo_path=str(repo_path),
        branch=branch,
        before_commit=before_commit,
        after_commit="",
        exit_code=None,
        finished_at=0.0,
        message="Checking repository working tree...",
    )

    # Check tracked modifications: restore tracked .pyc files automatically, abort on real source edits.
    rc_st, out_st, err_st = _run_git_cmd(
        git_bin, repo_path, ["status", "--porcelain", "--untracked-files=no"]
    )
    if rc_st != 0:
        detail = (err_st or out_st).strip() or f"exit code {rc_st}"
        return _fail(f"Failed to check Git status: {detail}", exit_code=rc_st)

    pyc_files, other_files = _parse_porcelain_paths(out_st)
    if other_files:
        preview = ", ".join(other_files[:5])
        return _fail(
            f"Repository has uncommitted local changes ({preview}). Commit or discard them before updating.",
            exit_code=1,
        )

    if pyc_files:
        _append_worker_log(log_path, f"--- Restoring {len(pyc_files)} modified tracked bytecode (.pyc) file(s) ---")
        rc_co, out_co, err_co = _run_git_cmd(git_bin, repo_path, ["checkout", "HEAD", "--", *pyc_files])
        if rc_co != 0:
            detail = (err_co or out_co).strip() or f"exit code {rc_co}"
            return _fail(f"Failed to restore tracked .pyc files: {detail}", exit_code=rc_co)

    # Remove untracked bytecode (.pyc/.pyo) files (including ignored ones) so incoming tracked
    # bytecode files do not cause git pull --ff-only to abort.
    rc_untracked, out_untracked, err_untracked = _run_git_cmd(
        git_bin, repo_path, ["ls-files", "--others", "-z"]
    )
    if rc_untracked != 0:
        detail = (err_untracked or out_untracked).strip() or f"exit code {rc_untracked}"
        return _fail(f"Failed to list untracked files: {detail}", exit_code=rc_untracked)

    untracked_pyc_paths: List[Path] = []
    for raw_rel in (out_untracked or "").split("\x00"):
        rel_path = raw_rel.strip()
        if not rel_path or not _is_pyc_path(rel_path):
            continue
        candidate = repo_path / rel_path
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            candidate.resolve().relative_to(repo_path)
        except (ValueError, OSError):
            continue
        untracked_pyc_paths.append(candidate)

    if untracked_pyc_paths:
        _append_worker_log(
            log_path,
            f"--- Removing {len(untracked_pyc_paths)} untracked bytecode (.pyc) file(s) ---",
        )
        for target in untracked_pyc_paths:
            try:
                target.unlink(missing_ok=True)
            except OSError as exc:
                return _fail(f"Failed to remove untracked bytecode file {target}: {exc}", exit_code=1)

    # Fetch remote updates
    _write_status(step="fetching", message="Fetching latest commits from remote...")
    _append_worker_log(log_path, "--- Running: git fetch --prune ---")
    rc_fetch = _stream_command_to_log(
        [git_bin, "-c", f"safe.directory={repo_path}", "-C", str(repo_path), "fetch", "--prune"],
        cwd=repo_path,
        log_file=log_path,
        env=env,
    )
    if rc_fetch != 0:
        return _fail(f"git fetch --prune failed (exit code {rc_fetch}).", exit_code=rc_fetch)

    # Pull fast-forward only
    _write_status(step="pulling", message="Pulling latest changes (git pull --ff-only)...")
    _append_worker_log(log_path, "--- Running: git pull --ff-only ---")
    rc_pull = _stream_command_to_log(
        [git_bin, "-c", f"safe.directory={repo_path}", "-C", str(repo_path), "pull", "--ff-only"],
        cwd=repo_path,
        log_file=log_path,
        env=env,
    )
    if rc_pull != 0:
        return _fail(f"git pull --ff-only failed (exit code {rc_pull}).", exit_code=rc_pull)

    rc_ac, out_ac, _err_ac = _run_git_cmd(git_bin, repo_path, ["rev-parse", "--short", "HEAD"])
    after_commit = out_ac.strip() if rc_ac == 0 else before_commit

    # Run install.sh
    install_script = repo_path / _INSTALL_SH_NAME
    _write_status(
        step="installing",
        after_commit=after_commit,
        message="Running install.sh (studio service may briefly restart)...",
    )
    _append_worker_log(log_path, f"--- Running: {sh_bin} {install_script} ---")
    try:
        rc_inst = _stream_command_to_log(
            [sh_bin, str(install_script)],
            cwd=repo_path,
            log_file=log_path,
            env=env,
        )
    except OSError as exc:
        return _fail(f"Failed to execute install.sh: {exc}", exit_code=127)

    if rc_inst != 0:
        return _fail(f"install.sh exited with code {rc_inst}. Review the update log for details.", exit_code=rc_inst)

    if before_commit and after_commit and before_commit != after_commit:
        summary = f"Update complete ({before_commit} -> {after_commit}) and install.sh succeeded."
    else:
        summary = f"Update complete (at commit {after_commit or 'HEAD'}) and install.sh succeeded."

    _append_worker_log(log_path, f"=== {summary} ===")
    _write_status(
        state="succeeded",
        step="done",
        after_commit=after_commit,
        exit_code=0,
        finished_at=time.time(),
        message=summary,
    )
    return 0


class SystemUpdater:
    """Manages Git update checks, repository path config, and detached install.sh execution."""

    def __init__(
        self,
        config_manager: Any,
        git_bin: Optional[str] = None,
        sh_bin: Optional[str] = None,
        repo_candidates: Optional[List[Path]] = None,
    ) -> None:
        self.config_manager = config_manager
        self.status_path = Path(self.config_manager.storage_dir) / ".alpine-recorder" / UPDATE_STATUS_FILENAME
        self.log_path = Path(self.config_manager.storage_dir) / ".alpine-recorder" / UPDATE_LOG_FILENAME
        self._git_bin_override = git_bin
        self._sh_bin_override = sh_bin
        self._repo_candidates = repo_candidates
        self._lock = threading.RLock()
        self._last_check: Optional[Dict[str, Any]] = None

    def _resolve_git_bin(self) -> Optional[str]:
        if self._git_bin_override:
            return self._git_bin_override
        return shutil.which("git")

    def _resolve_sh_bin(self) -> Optional[str]:
        if self._sh_bin_override:
            return self._sh_bin_override
        found = shutil.which("sh")
        if found:
            return found
        if os.name == "posix" and Path("/bin/sh").is_file():
            return "/bin/sh"
        return None

    def resolve_repo_path(self) -> Tuple[Optional[Path], str]:
        configured = str(getattr(self.config_manager.settings, "git_repo_path", "") or "").strip()
        if configured:
            ok, err = validate_git_repo_dir(Path(configured))
            if ok:
                return (Path(configured).expanduser().resolve(), "")
            return (None, err)

        env_repo = os.environ.get("ALPINE_RECORDER_REPO_DIR", "").strip()
        if env_repo:
            ok, err = validate_git_repo_dir(Path(env_repo))
            if ok:
                return (Path(env_repo).expanduser().resolve(), "")

        candidates = (
            self._repo_candidates
            if self._repo_candidates is not None
            else list(_DEFAULT_REPO_CANDIDATES)
        )
        for cand in candidates:
            ok, _err = validate_git_repo_dir(Path(cand))
            if ok:
                return (Path(cand).resolve(), "")

        return (
            None,
            "No Git repository containing install.sh was found. Configure the repository path in System & Updates.",
        )

    def set_repo_path(self, raw_path: str) -> Tuple[bool, str, Optional[Path]]:
        raw = str(raw_path or "")
        if any(ch in raw for ch in ("\x00", "\r", "\n")):
            return (False, "Repository path contains invalid control characters.", None)

        cleaned = raw.strip()
        with self._lock:
            if not cleaned:
                self.config_manager.settings.git_repo_path = ""
                self.config_manager.save(commit_lbu=True)
                self._last_check = None
                resolved, _err = self.resolve_repo_path()
                return (True, "Repository path reset to automatic detection.", resolved)

            ok, err = validate_git_repo_dir(Path(cleaned))
            if not ok:
                return (False, err, None)

            resolved = Path(cleaned).expanduser().resolve()
            self.config_manager.settings.git_repo_path = str(resolved)
            self.config_manager.save(commit_lbu=True)
            self._last_check = None
            return (True, f"Saved Git repository path: {resolved}", resolved)

    def _run_git(self, repo_path: Path, args: List[str], timeout: float = 30.0) -> Tuple[int, str, str]:
        git_bin = self._resolve_git_bin()
        if not git_bin:
            return (127, "", "git executable not found on this system.")
        return _run_git_cmd(git_bin, repo_path, args, timeout=timeout)

    def get_repo_info(self) -> Dict[str, Any]:
        configured = str(getattr(self.config_manager.settings, "git_repo_path", "") or "").strip()
        git_bin = self._resolve_git_bin()
        sh_bin = self._resolve_sh_bin()
        repo_path, repo_err = self.resolve_repo_path()

        info: Dict[str, Any] = {
            "configured_path": configured,
            "repo_path": str(repo_path) if repo_path is not None else "",
            "repo_valid": repo_path is not None,
            "repo_error": repo_err,
            "git_available": git_bin is not None,
            "sh_available": sh_bin is not None,
            "branch": "",
            "commit_hash": "",
            "commit_subject": "",
            "commit_date": "",
            "remote_url": "",
            "dirty": False,
            "dirty_files": [],
            "last_check": self._last_check,
        }
        if repo_path is None or git_bin is None:
            return info

        rc_br, out_br, _ = self._run_git(repo_path, ["rev-parse", "--abbrev-ref", "HEAD"])
        if rc_br == 0:
            info["branch"] = out_br.strip()

        rc_log, out_log, _ = self._run_git(repo_path, ["log", "-1", "--format=%h%x1f%s%x1f%ci"])
        if rc_log == 0 and out_log.strip():
            parts = out_log.strip().split("\x1f", 2)
            info["commit_hash"] = parts[0].strip() if len(parts) > 0 else ""
            info["commit_subject"] = parts[1].strip() if len(parts) > 1 else ""
            info["commit_date"] = parts[2].strip() if len(parts) > 2 else ""

        rc_rem, out_rem, _ = self._run_git(repo_path, ["remote", "get-url", "origin"])
        if rc_rem == 0:
            info["remote_url"] = _sanitize_remote_url(out_rem.strip())

        rc_st, out_st, _ = self._run_git(repo_path, ["status", "--porcelain", "--untracked-files=no"])
        if rc_st == 0:
            _pyc_files, other_files = _parse_porcelain_paths(out_st)
            info["dirty"] = bool(other_files)
            info["dirty_files"] = other_files[:10]

        return info

    def check_for_updates(self) -> Dict[str, Any]:
        with self._lock:
            checked_at = time.time()
            git_bin = self._resolve_git_bin()
            if git_bin is None:
                self._last_check = {
                    "ok": False,
                    "checked_at": checked_at,
                    "upstream": "",
                    "commits_behind": 0,
                    "commits_ahead": 0,
                    "up_to_date": False,
                    "incoming_commits": [],
                    "message": "",
                    "error": "git executable not found on this system.",
                }
                return self.get_status()

            repo_path, repo_err = self.resolve_repo_path()
            if repo_path is None:
                self._last_check = {
                    "ok": False,
                    "checked_at": checked_at,
                    "upstream": "",
                    "commits_behind": 0,
                    "commits_ahead": 0,
                    "up_to_date": False,
                    "incoming_commits": [],
                    "message": "",
                    "error": repo_err,
                }
                return self.get_status()

            rc_fetch, out_fetch, err_fetch = self._run_git(
                repo_path, ["fetch", "--prune"], timeout=45.0
            )
            if rc_fetch != 0:
                detail = _strip_ansi((err_fetch or out_fetch).strip()) or f"exit code {rc_fetch}"
                self._last_check = {
                    "ok": False,
                    "checked_at": checked_at,
                    "upstream": "",
                    "commits_behind": 0,
                    "commits_ahead": 0,
                    "up_to_date": False,
                    "incoming_commits": [],
                    "message": "",
                    "error": f"Failed to fetch from remote: {detail}",
                }
                return self.get_status()

            rc_br, out_br, _ = self._run_git(repo_path, ["rev-parse", "--abbrev-ref", "HEAD"])
            branch = out_br.strip() if rc_br == 0 else ""

            upstream = ""
            rc_up, out_up, _ = self._run_git(
                repo_path, ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"]
            )
            if rc_up == 0 and out_up.strip():
                upstream = out_up.strip()
            elif branch and branch != "HEAD":
                candidate = f"origin/{branch}"
                rc_ver, _out_ver, _ = self._run_git(repo_path, ["rev-parse", "--verify", candidate])
                if rc_ver == 0:
                    upstream = candidate

            if not upstream:
                self._last_check = {
                    "ok": False,
                    "checked_at": checked_at,
                    "upstream": "",
                    "commits_behind": 0,
                    "commits_ahead": 0,
                    "up_to_date": False,
                    "incoming_commits": [],
                    "message": "",
                    "error": "No upstream tracking branch found for this repository.",
                }
                return self.get_status()

            rc_cnt, out_cnt, err_cnt = self._run_git(
                repo_path, ["rev-list", "--left-right", "--count", f"HEAD...{upstream}"]
            )
            if rc_cnt != 0:
                detail = _strip_ansi((err_cnt or out_cnt).strip()) or f"exit code {rc_cnt}"
                self._last_check = {
                    "ok": False,
                    "checked_at": checked_at,
                    "upstream": upstream,
                    "commits_behind": 0,
                    "commits_ahead": 0,
                    "up_to_date": False,
                    "incoming_commits": [],
                    "message": "",
                    "error": f"Could not compare HEAD against {upstream}: {detail}",
                }
                return self.get_status()

            parts = out_cnt.strip().split()
            ahead = int(parts[0]) if len(parts) >= 1 and parts[0].isdigit() else 0
            behind = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

            incoming: List[str] = []
            if behind > 0:
                rc_in, out_in, _ = self._run_git(
                    repo_path, ["log", "--oneline", "-n", "15", f"HEAD..{upstream}"]
                )
                if rc_in == 0:
                    incoming = [line.strip() for line in out_in.splitlines() if line.strip()]

            if behind > 0:
                noun = "commit" if behind == 1 else "commits"
                msg = f"{behind} new {noun} available from {upstream}."
            elif ahead > 0:
                noun = "commit" if ahead == 1 else "commits"
                msg = f"Up to date with {upstream} ({ahead} local {noun} ahead)."
            else:
                msg = f"Repository is up to date with {upstream}."

            self._last_check = {
                "ok": True,
                "checked_at": checked_at,
                "upstream": upstream,
                "commits_behind": behind,
                "commits_ahead": ahead,
                "up_to_date": behind == 0,
                "incoming_commits": incoming,
                "message": msg,
                "error": "",
            }
            return self.get_status()

    def get_job_status(self, log_tail_bytes: int = 24000) -> Dict[str, Any]:
        with self._lock:
            data = _read_json_dict(self.status_path)
            if data is None:
                job = _default_job_status(self.log_path)
            else:
                job = _default_job_status(self.log_path)
                job.update(data)

            if (
                str(job.get("state") or "") == "running"
                and int(job.get("pid") or 0) > 0
                and (time.time() - float(job.get("started_at") or 0.0)) > 3.0
                and not _pid_is_alive(int(job["pid"]))
            ):
                job["state"] = "failed"
                job["step"] = "error"
                job["finished_at"] = time.time()
                job["message"] = "Update process ended unexpectedly before completing. Check the update log."
                try:
                    _atomic_write_json(self.status_path, {k: v for k, v in job.items() if k != "log_tail"})
                except OSError:
                    pass

            job["log_tail"] = _read_log_tail(self.log_path, max_bytes=log_tail_bytes)
            return job

    def get_status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "repo": self.get_repo_info(),
            "job": self.get_job_status(),
        }

    def start_update(self, is_recording: bool = False) -> Tuple[bool, str, int, Dict[str, Any]]:
        if is_recording:
            return (
                False,
                "Cannot update while recording is in progress or paused.",
                409,
                self.get_status(),
            )

        with self._lock:
            job = self.get_job_status()
            if job.get("state") == "running":
                return (
                    False,
                    "An update is already in progress.",
                    409,
                    self.get_status(),
                )

            git_bin = self._resolve_git_bin()
            if not git_bin:
                return (
                    False,
                    "git executable not found on this system.",
                    400,
                    self.get_status(),
                )

            sh_bin = self._resolve_sh_bin()
            if not sh_bin:
                return (
                    False,
                    "Shell executable (sh) not found on this system.",
                    400,
                    self.get_status(),
                )

            repo_path, repo_err = self.resolve_repo_path()
            if repo_path is None:
                return (False, repo_err, 400, self.get_status())

            repo_info = self.get_repo_info()
            dirty_files = list(repo_info.get("dirty_files") or [])
            if dirty_files:
                preview = ", ".join(str(x) for x in dirty_files[:5])
                return (
                    False,
                    f"Repository has uncommitted local changes ({preview}). Commit or discard them before updating.",
                    400,
                    self.get_status(),
                )

            try:
                self.status_path.parent.mkdir(parents=True, exist_ok=True)
                self.log_path.write_text("", encoding="utf-8")
            except OSError as exc:
                return (
                    False,
                    f"Unable to prepare update log directory: {exc}",
                    500,
                    self.get_status(),
                )

            init_status: Dict[str, Any] = {
                "state": "running",
                "step": "starting",
                "started_at": time.time(),
                "finished_at": 0.0,
                "pid": 0,
                "repo_path": str(repo_path),
                "branch": str(repo_info.get("branch") or ""),
                "before_commit": str(repo_info.get("commit_hash") or ""),
                "after_commit": "",
                "exit_code": None,
                "message": "Starting Git repository update and install.sh...",
                "log_path": str(self.log_path),
            }
            try:
                _atomic_write_json(self.status_path, init_status)
            except OSError as exc:
                return (
                    False,
                    f"Unable to write update status file: {exc}",
                    500,
                    self.get_status(),
                )

            cmd = [
                sys.executable,
                "-m",
                "app.system_updater",
                "--run-worker",
                "--repo-dir",
                str(repo_path),
                "--status-file",
                str(self.status_path),
                "--log-file",
                str(self.log_path),
                "--git-bin",
                str(git_bin),
                "--sh-bin",
                str(sh_bin),
            ]
            app_root = str(Path(__file__).resolve().parent.parent)
            env = dict(os.environ)
            env["GIT_TERMINAL_PROMPT"] = "0"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{app_root}{os.pathsep}{existing_pp}" if existing_pp else app_root

            popen_kwargs: Dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "close_fds": True,
                "env": env,
            }
            if os.name == "nt":
                create_new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                popen_kwargs["creationflags"] = create_new_group | create_no_window
            else:
                popen_kwargs["start_new_session"] = True

            try:
                proc = subprocess.Popen(cmd, **popen_kwargs)
            except OSError as exc:
                init_status["state"] = "failed"
                init_status["step"] = "error"
                init_status["finished_at"] = time.time()
                init_status["exit_code"] = 127
                init_status["message"] = f"Failed to launch update worker: {exc}"
                try:
                    _atomic_write_json(self.status_path, init_status)
                except OSError:
                    pass
                return (
                    False,
                    init_status["message"],
                    500,
                    self.get_status(),
                )

            # Update PID only if the worker has not already moved past 'starting'
            latest = _read_json_dict(self.status_path)
            if latest is not None and latest.get("step") == "starting" and not latest.get("pid"):
                latest["pid"] = int(proc.pid)
                try:
                    _atomic_write_json(self.status_path, latest)
                except OSError:
                    pass

            self._last_check = None
            return (
                True,
                "Update started: pulling latest Git changes and running install.sh...",
                200,
                self.get_status(),
            )


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Alpine Recording Station System Updater Worker")
    parser.add_argument("--run-worker", action="store_true", help="Execute detached git pull + install.sh worker")
    parser.add_argument("--repo-dir", required=True, help="Path to Git repository containing install.sh")
    parser.add_argument("--status-file", required=True, help="Path to JSON status file")
    parser.add_argument("--log-file", required=True, help="Path to update log file")
    parser.add_argument("--git-bin", default=shutil.which("git") or "git", help="Path to git binary")
    parser.add_argument("--sh-bin", default=shutil.which("sh") or "/bin/sh", help="Path to shell binary")
    args = parser.parse_args(argv)

    if not args.run_worker:
        parser.error("--run-worker is required when executing this module directly.")

    return run_update_worker(
        repo_dir=Path(args.repo_dir),
        status_file=Path(args.status_file),
        log_file=Path(args.log_file),
        git_bin=args.git_bin,
        sh_bin=args.sh_bin,
    )


if __name__ == "__main__":
    raise SystemExit(_main())
