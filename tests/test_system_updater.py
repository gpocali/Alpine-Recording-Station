"""Unit and integration tests for SystemUpdater, Admin Web UI update endpoints, SettingsDialog tab, and install.sh."""

from __future__ import annotations

import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from app.audio_engine import AudioEngine
from app.config_manager import ConfigManager
from app.remote_producer import RemoteProducerServer
from app.samba_manager import SambaManager
from app.system_updater import SystemUpdater, _sanitize_remote_url

try:
    from PyQt6.QtWidgets import QApplication

    HAS_PYQT6 = True
except Exception:
    HAS_PYQT6 = False


def _git_available() -> bool:
    return shutil.which("git") is not None


def _run_git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return (res.stdout or "").strip()


def _create_temp_git_repos(base: Path, install_script_body: str | None = None) -> tuple[Path, Path, Path]:
    """Create (bare_remote, work_repo, second_clone) with an initial committed install.sh."""
    bare = base / "remote.git"
    bare.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--bare", str(bare)], capture_output=True, check=True)
    # Ensure default branch is main in bare repo
    subprocess.run(["git", "-C", str(bare), "symbolic-ref", "HEAD", "refs/heads/main"], capture_output=True, check=True)

    work = base / "repo"
    subprocess.run(["git", "clone", str(bare), str(work)], capture_output=True, check=True)
    _run_git(work, "checkout", "-b", "main")
    _run_git(work, "config", "user.name", "Test User")
    _run_git(work, "config", "user.email", "test@example.invalid")

    body = install_script_body or (
        "import pathlib\n"
        "marker = pathlib.Path(__file__).resolve().parent / 'install_marker.txt'\n"
        "marker.write_text('installed_v1\\n', encoding='utf-8')\n"
        "print('MOCK_INSTALL_DONE_V1')\n"
    )
    (work / "install.sh").write_text(body, encoding="utf-8")
    (work / "app_file.txt").write_text("v1\n", encoding="utf-8")
    pyc_dir = work / "app" / "__pycache__"
    pyc_dir.mkdir(parents=True, exist_ok=True)
    (pyc_dir / "sample.cpython-312.pyc").write_bytes(b"pyc-v1")

    _run_git(work, "add", "install.sh", "app_file.txt")
    _run_git(work, "add", "-f", "app/__pycache__/sample.cpython-312.pyc")
    _run_git(work, "commit", "-m", "Initial commit v1")
    _run_git(work, "push", "-u", "origin", "main")

    clone2 = base / "clone2"
    subprocess.run(["git", "clone", str(bare), str(clone2)], capture_output=True, check=True)
    _run_git(clone2, "config", "user.name", "Upstream Author")
    _run_git(clone2, "config", "user.email", "upstream@example.invalid")
    return (bare, work, clone2)


class TestSystemUpdaterUnit(unittest.TestCase):
    def test_sanitize_remote_url_strips_credentials(self) -> None:
        self.assertEqual(
            _sanitize_remote_url("https://user:secret_token@github.com/org/repo.git"),
            "https://github.com/org/repo.git",
        )
        self.assertEqual(
            _sanitize_remote_url("https://github.com/org/repo.git"),
            "https://github.com/org/repo.git",
        )
        self.assertEqual(
            _sanitize_remote_url("git@github.com:org/repo.git"),
            "git@github.com:org/repo.git",
        )

    @unittest.skipUnless(_git_available(), "git executable not available")
    def test_repo_validation_check_dirty_pyc_update_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            cm = ConfigManager(storage_dir=str(base / "storage"), etc_config_dir=str(base / "etc"))
            _bare, work, clone2 = _create_temp_git_repos(base)
            updater = SystemUpdater(
                config_manager=cm,
                sh_bin=sys.executable,
                repo_candidates=[],
            )

            # Non-git directory rejected
            plain_dir = base / "plain"
            plain_dir.mkdir()
            ok, msg, _ = updater.set_repo_path(str(plain_dir))
            self.assertFalse(ok)
            self.assertIn(".git", msg)

            # Git directory missing install.sh rejected
            no_install = base / "no_install"
            no_install.mkdir()
            subprocess.run(["git", "init", str(no_install)], capture_output=True, check=True)
            ok, msg, _ = updater.set_repo_path(str(no_install))
            self.assertFalse(ok)
            self.assertIn("install.sh", msg)

            # Symlink install.sh escaping repo rejected (skip if OS denies symlink)
            escape_repo = base / "escape_repo"
            escape_repo.mkdir()
            subprocess.run(["git", "init", str(escape_repo)], capture_output=True, check=True)
            outside = base / "outside.sh"
            outside.write_text("print('hi')\n", encoding="utf-8")
            try:
                os.symlink(outside, escape_repo / "install.sh")
                ok, _msg, _ = updater.set_repo_path(str(escape_repo))
                self.assertFalse(ok)
            except (OSError, NotImplementedError):
                pass

            # Control characters rejected
            ok, _msg, _ = updater.set_repo_path(f"{work}\nmalicious")
            self.assertFalse(ok)

            # Valid repo accepted and persisted
            ok, _msg, resolved = updater.set_repo_path(str(work))
            self.assertTrue(ok)
            self.assertEqual(resolved, work.resolve())
            self.assertEqual(cm.settings.git_repo_path, str(work.resolve()))

            info = updater.get_repo_info()
            self.assertTrue(info["repo_valid"])
            self.assertEqual(info["branch"], "main")
            self.assertFalse(info["dirty"])
            v1_hash = info["commit_hash"]

            # Push v2 commit to bare remote from clone2 (including a newly tracked .pyc file)
            (clone2 / "app_file.txt").write_text("v2\n", encoding="utf-8")
            (clone2 / "install.sh").write_text(
                "import pathlib\n"
                "marker = pathlib.Path(__file__).resolve().parent / 'install_marker.txt'\n"
                "marker.write_text('installed_v2\\n', encoding='utf-8')\n"
                "print('MOCK_INSTALL_DONE_V2')\n",
                encoding="utf-8",
            )
            c2_pyc = clone2 / "app" / "__pycache__" / "remote_producer.cpython-314.pyc"
            c2_pyc.parent.mkdir(parents=True, exist_ok=True)
            c2_pyc.write_bytes(b"pyc-upstream-314")
            _run_git(clone2, "add", "app_file.txt", "install.sh")
            _run_git(clone2, "add", "-f", "app/__pycache__/remote_producer.cpython-314.pyc")
            _run_git(clone2, "commit", "-m", "Release v2")
            _run_git(clone2, "push", "origin", "main")

            # Check for updates detects 1 incoming commit
            st_check = updater.check_for_updates()
            chk = st_check["repo"]["last_check"]
            self.assertTrue(chk["ok"])
            self.assertEqual(chk["commits_behind"], 1)
            self.assertFalse(chk["up_to_date"])
            self.assertTrue(any("Release v2" in line for line in chk["incoming_commits"]))

            # Active recording blocks update with 409
            ok, msg, code, _ = updater.start_update(is_recording=True)
            self.assertFalse(ok)
            self.assertEqual(code, 409)
            self.assertIn("recording", msg.lower())

            # Dirty non-.pyc tracked file blocks update with 400
            (work / "app_file.txt").write_text("dirty local edit\n", encoding="utf-8")
            ok, msg, code, _ = updater.start_update(is_recording=False)
            self.assertFalse(ok)
            self.assertEqual(code, 400)
            self.assertIn("uncommitted", msg.lower())
            _run_git(work, "checkout", "--", "app_file.txt")

            # Modified tracked .pyc file AND untracked conflicting .pyc file do NOT block
            # and are cleaned automatically by the worker before git pull --ff-only.
            (work / "app" / "__pycache__" / "sample.cpython-312.pyc").write_bytes(b"pyc-dirty")
            (work / "app" / "__pycache__" / "remote_producer.cpython-314.pyc").write_bytes(b"pyc-local-untracked")
            info_pyc = updater.get_repo_info()
            self.assertFalse(info_pyc["dirty"])

            ok, _msg, code, _ = updater.start_update(is_recording=False)
            self.assertTrue(ok)
            self.assertEqual(code, 200)

            deadline = time.monotonic() + 20.0
            job = updater.get_job_status()
            while job["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.1)
                job = updater.get_job_status()

            self.assertEqual(job["state"], "succeeded", job.get("log_tail", ""))
            self.assertEqual(job["exit_code"], 0)
            self.assertEqual(job["before_commit"], v1_hash)
            self.assertNotEqual(job["after_commit"], v1_hash)
            self.assertEqual((work / "app_file.txt").read_text(encoding="utf-8").strip(), "v2")
            self.assertEqual((work / "install_marker.txt").read_text(encoding="utf-8").strip(), "installed_v2")
            self.assertEqual(
                (work / "app" / "__pycache__" / "remote_producer.cpython-314.pyc").read_bytes(),
                b"pyc-upstream-314",
            )
            self.assertIn("MOCK_INSTALL_DONE_V2", job["log_tail"])
            self.assertIn("bytecode (.pyc)", job["log_tail"])
            self.assertIn("untracked bytecode (.pyc)", job["log_tail"])

            # Failing install.sh reports failed state and exit code 1
            (clone2 / "install.sh").write_text(
                "import sys\nprint('MOCK_INSTALL_BOOM')\nsys.exit(1)\n",
                encoding="utf-8",
            )
            _run_git(clone2, "add", "install.sh")
            _run_git(clone2, "commit", "-m", "Break install v3")
            _run_git(clone2, "push", "origin", "main")

            ok, _msg, code, _ = updater.start_update(is_recording=False)
            self.assertTrue(ok)
            self.assertEqual(code, 200)

            deadline = time.monotonic() + 20.0
            job2 = updater.get_job_status()
            while job2["state"] == "running" and time.monotonic() < deadline:
                time.sleep(0.1)
                job2 = updater.get_job_status()

            self.assertEqual(job2["state"], "failed", job2.get("log_tail", ""))
            self.assertEqual(job2["exit_code"], 1, job2.get("log_tail", ""))
            self.assertIn("MOCK_INSTALL_BOOM", job2["log_tail"])


@unittest.skipUnless(_git_available(), "git executable not available")
class TestAdminWebUpdateEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.base = base
        self._bare, self.work, self.clone2 = _create_temp_git_repos(base)
        self.cfg = ConfigManager(storage_dir=str(base / "storage"), etc_config_dir=str(base / "etc"))
        self.cfg.settings.git_repo_path = str(self.work.resolve())
        self.cfg.save()
        self.updater = SystemUpdater(
            config_manager=self.cfg,
            sh_bin=sys.executable,
            repo_candidates=[],
        )
        self.engine = AudioEngine(simulate_if_empty=True)
        self.server = RemoteProducerServer(
            audio_engine=self.engine,
            config_manager=self.cfg,
            system_updater=self.updater,
            host="127.0.0.1",
            port=0,
            runtime_dir=base / "runtime",
        )
        self.assertTrue(self.server.start(port=0))
        self.base_url = f"https://127.0.0.1:{self.server.port}"
        self.ssl_ctx = ssl._create_unverified_context()
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=self.ssl_ctx),
        )

    def tearDown(self) -> None:
        self.server.shutdown()
        self.engine.stop_monitoring()
        self._tmp.cleanup()

    def _req(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        token: str | None = None,
    ) -> tuple[int, dict]:
        headers = {
            "Origin": self.base_url,
            "Sec-Fetch-Site": "same-origin",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with self.opener.open(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="ignore")
            try:
                return exc.code, json.loads(raw)
            except Exception:
                return exc.code, {"raw": raw}

    def _req_html(self, token: str) -> tuple[int, str]:
        req = urllib.request.Request(
            f"{self.base_url}/",
            headers={"Authorization": f"Bearer {token}"},
            method="GET",
        )
        with self.opener.open(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def test_update_endpoints_rbac_html_and_run_flow(self) -> None:
        self.assertTrue(self.server.web_user_manager.add_user("updadmin", "adminPass123", role="admin")[0])
        self.assertTrue(self.server.web_user_manager.add_user("updprod", "prodPass123", role="producer")[0])

        # Unauthenticated -> 401
        for method, ep in (
            ("GET", "/api/admin/system/update/status"),
            ("POST", "/api/admin/system/update/config"),
            ("POST", "/api/admin/system/update/check"),
            ("POST", "/api/admin/system/update/run"),
        ):
            st, _ = self._req(method, ep, body={} if method == "POST" else None)
            self.assertEqual(st, 401, ep)

        # Session guest -> 403
        st, g_login = self._req(
            "POST",
            "/api/login",
            {"session_id": self.server.session.session_id, "password": self.server.session.session_passcode},
        )
        self.assertEqual(st, 200)
        for method, ep in (
            ("GET", "/api/admin/system/update/status"),
            ("POST", "/api/admin/system/update/config"),
            ("POST", "/api/admin/system/update/check"),
            ("POST", "/api/admin/system/update/run"),
        ):
            st, _ = self._req(method, ep, body={} if method == "POST" else None, token=g_login["auth_token"])
            self.assertEqual(st, 403, ep)

        # Standing producer -> 403
        st, p_login = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "updprod", "password": "prodPass123"},
        )
        self.assertEqual(st, 200)
        for method, ep in (
            ("GET", "/api/admin/system/update/status"),
            ("POST", "/api/admin/system/update/config"),
            ("POST", "/api/admin/system/update/check"),
            ("POST", "/api/admin/system/update/run"),
        ):
            st, _ = self._req(method, ep, body={} if method == "POST" else None, token=p_login["auth_token"])
            self.assertEqual(st, 403, ep)

        # Standing admin -> 200
        st, a_login = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "updadmin", "password": "adminPass123"},
        )
        self.assertEqual(st, 200)
        tok = a_login["auth_token"]

        st, settings = self._req("GET", "/api/admin/settings", token=tok)
        self.assertEqual(st, 200)
        self.assertIn("system_update", settings)

        st_html, html = self._req_html(tok)
        self.assertEqual(st_html, 200)
        for marker in (
            'id="subtab-system"',
            'id="settings-pane-system"',
            'id="btn-update-check"',
            'id="btn-update-run"',
            'id="admin-update-log"',
        ):
            self.assertIn(marker, html)

        st, cfg_bad = self._req(
            "POST",
            "/api/admin/system/update/config",
            {"repo_path": str(self.base / "nonexistent")},
            token=tok,
        )
        self.assertEqual(st, 400)
        self.assertFalse(cfg_bad["ok"])

        st, cfg_ok = self._req(
            "POST",
            "/api/admin/system/update/config",
            {"repo_path": str(self.work)},
            token=tok,
        )
        self.assertEqual(st, 200)
        self.assertTrue(cfg_ok["ok"])

        st, chk = self._req("POST", "/api/admin/system/update/check", {}, token=tok)
        self.assertEqual(st, 200)
        self.assertTrue(chk["ok"])

        # Push update and run via HTTPS API
        (self.clone2 / "app_file.txt").write_text("web-v2\n", encoding="utf-8")
        _run_git(self.clone2, "add", "app_file.txt")
        _run_git(self.clone2, "commit", "-m", "Web update v2")
        _run_git(self.clone2, "push", "origin", "main")

        st, run_res = self._req("POST", "/api/admin/system/update/run", {}, token=tok)
        self.assertEqual(st, 200)
        self.assertTrue(run_res["ok"])

        deadline = time.monotonic() + 20.0
        state = "running"
        final_payload: dict = {}
        while state == "running" and time.monotonic() < deadline:
            time.sleep(0.1)
            st, final_payload = self._req("GET", "/api/admin/system/update/status", token=tok)
            self.assertEqual(st, 200)
            state = final_payload["job"]["state"]

        self.assertEqual(state, "succeeded", final_payload.get("job", {}).get("log_tail", ""))
        self.assertEqual((self.work / "app_file.txt").read_text(encoding="utf-8").strip(), "web-v2")


class TestInstallScriptUpdateSupport(unittest.TestCase):
    def test_install_sh_includes_git_and_system_updater(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        self.assertIn("\n    git\n", install_sh)
        self.assertIn("app/system_updater.py", install_sh)
        self.assertIn('lbu include "${APP_DEST}/app/system_updater.py"', install_sh)
        self.assertIn("git_repo_path", install_sh)
        self.assertIn("ARS_INSTALL_REPO_DIR", install_sh)


@unittest.skipUnless(HAS_PYQT6 and _git_available(), "PyQt6 or git not available")
class TestSettingsDialogSystemUpdatesTab(unittest.TestCase):
    def test_settings_dialog_system_updates_tab(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        from app.ui.settings_dialog import SettingsDialog

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _bare, work, _clone2 = _create_temp_git_repos(base)
            cm = ConfigManager(storage_dir=str(base / "storage"), etc_config_dir=str(base / "etc"))
            ae = AudioEngine(simulate_if_empty=True)
            sm = SambaManager(cm)
            sm.pdbedit_bin = None
            sm.smbpasswd_bin = None
            updater = SystemUpdater(config_manager=cm, sh_bin=sys.executable, repo_candidates=[])

            dlg = SettingsDialog(
                config_manager=cm,
                audio_engine=ae,
                samba_manager=sm,
                system_updater=updater,
            )
            try:
                app.processEvents()
                tab_labels = [dlg.tabs.tabText(i) for i in range(dlg.tabs.count())]
                self.assertIn("System && Updates", tab_labels)
                self.assertIsNotNone(dlg.repo_path_edit)
                self.assertIsNotNone(dlg.check_updates_btn)
                self.assertIsNotNone(dlg.run_update_btn)
                self.assertIsNotNone(dlg.update_log_view)

                dlg.repo_path_edit.setText(str(work))
                dlg._on_save_repo_path()
                self.assertEqual(cm.settings.git_repo_path, str(work.resolve()))
                self.assertIn("main", dlg.update_info_label.text())
                self.assertTrue(dlg.run_update_btn.isEnabled())
            finally:
                dlg.close()
                ae.stop_monitoring()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
