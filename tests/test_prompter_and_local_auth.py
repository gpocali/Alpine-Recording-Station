"""Unit and integration tests for the Teleprompter, Whisper AI lookahead, script persistence, and local Web UI logins."""

from __future__ import annotations

import json
import os
import ssl
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from app.audio_engine import AudioEngine
from app.config_manager import ConfigManager
from app.prompter_engine import (
    PrompterTracker,
    WhisperSpeechWorker,
    extract_spoken_tokens,
    html_to_plain_text,
    sanitize_script_html,
)
from app.remote_producer import RemoteProducerServer
from app.web_auth import WebUserManager

try:
    from PyQt6.QtWidgets import QApplication

    HAS_PYQT6 = True
except Exception:
    HAS_PYQT6 = False


def _ensure_qapp():
    if not HAS_PYQT6:
        return None
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestPrompterEngine(unittest.TestCase):
    def test_sanitize_rich_text_html_preserves_formatting_and_strips_xss(self) -> None:
        raw = (
            "<h2>Intro</h2>"
            "<p>Welcome <b>everyone</b> to <span style='color: #FFDF5D; background-image: url(evil)'>Studio</span> "
            "<i>live</i>!</p>"
            "<script>alert(1)</script>"
            "<div onclick='evil()'>Safe text</div>"
            "<iframe src='https://evil.example'></iframe>"
        )
        cleaned = sanitize_script_html(raw)
        self.assertIn("<h2>Intro</h2>", cleaned)
        self.assertIn("<b>everyone</b>", cleaned)
        self.assertIn("<i>live</i>", cleaned)
        self.assertIn("color: #FFDF5D", cleaned)
        self.assertNotIn("<script", cleaned.lower())
        self.assertNotIn("alert(1)", cleaned)
        self.assertNotIn("onclick", cleaned.lower())
        self.assertNotIn("url(evil)", cleaned.lower())
        self.assertNotIn("<iframe", cleaned.lower())
        self.assertIn("Safe text", cleaned)

    def test_bracket_exclusion_for_parentheses_square_and_curly_brackets(self) -> None:
        script = (
            "Hello world (pause two seconds) welcome [smiling warmly] "
            "to the {SFX: thunder crash} alpine studio [nested (cue) here] today!"
        )
        tokens, non_spoken = extract_spoken_tokens(script)
        words = [t.raw for t in tokens]
        self.assertEqual(words, ["Hello", "world", "welcome", "to", "the", "alpine", "studio", "today"])
        self.assertEqual(len(non_spoken), 4)
        for s, e in non_spoken:
            self.assertIn(script[s], "([{")
            self.assertIn(script[e - 1], ")]}")

    def test_lookahead_window_and_whisper_matching_excludes_directions(self) -> None:
        tracker = PrompterTracker(lookahead_words=5)
        text = (
            "Welcome back (take a deep breath) to Alpine [pause 2s] Recording {music fades} "
            "Station where audio quality matters every single day."
        )
        tracker.set_text(text, reset_cursor=True)
        prompt = tracker.get_lookahead_prompt()
        self.assertEqual(prompt, "Welcome back to Alpine Recording")
        self.assertNotIn("breath", prompt)
        self.assertNotIn("pause", prompt)
        self.assertNotIn("music", prompt)

        # Simulated Whisper transcript advances past bracketed cues smoothly
        new_idx = tracker.match_transcript("welcome back to alpine")
        self.assertEqual(new_idx, 4)
        self.assertEqual(tracker.get_current_token().raw, "Recording")  # type: ignore[union-attr]

        # Configurable lookahead size
        tracker.lookahead_words = 3
        self.assertEqual(tracker.get_lookahead_prompt(), "Recording Station where")

    def test_edit_script_without_losing_reading_position(self) -> None:
        tracker = PrompterTracker(lookahead_words=10)
        original = (
            "First paragraph opening copy for the broadcast. "
            "Second paragraph introduces the microphone preamp chain. "
            "Third paragraph wraps up with the closing tagline."
        )
        tracker.set_text(original, reset_cursor=True)
        # Advance cursor to "introduces"
        intro_idx = next(t.index for t in tracker.tokens if t.normalized == "introduces")
        tracker.set_cursor(intro_idx)
        anchor = tracker.capture_anchor(scroll_ratio=0.45)

        # Producer inserts a brand new intro paragraph at the top!
        edited = (
            "Brand new producer slate and extra opening lines added live. "
            "First paragraph opening copy for the broadcast. "
            "Second paragraph introduces the microphone preamp chain. "
            "Third paragraph wraps up with the closing tagline."
        )
        new_idx, _ratio = tracker.update_text_preserving_position(edited, anchor=anchor)
        self.assertEqual(tracker.tokens[new_idx].normalized, "introduces")
        self.assertGreater(new_idx, intro_idx)

    def test_whisper_worker_advances_when_live_and_gates_on_mute_or_talkback(self) -> None:
        tracker = PrompterTracker(lookahead_words=6)
        tracker.set_text("Testing one two three (ignore me) four five six", reset_cursor=True)
        advanced = []
        prompts_seen = []

        def fake_transcribe(_audio: np.ndarray, prompt: str) -> str:
            prompts_seen.append(prompt)
            return "testing one two"

        worker = WhisperSpeechWorker(
            tracker=tracker,
            on_advance=lambda idx, txt: advanced.append((idx, txt)),
            transcribe_fn=fake_transcribe,
        )
        self.assertTrue(worker.start())
        try:
            loud = np.full(16000, 0.25, dtype=np.float32)
            # Muted audio should be ignored
            worker.push_audio(loud, 16000, is_muted=True)
            time.sleep(0.25)
            self.assertEqual(len(advanced), 0)

            # Talkback active should also gate audio
            worker.set_talkback_active(True)
            worker.push_audio(loud, 16000, is_muted=False)
            time.sleep(0.25)
            self.assertEqual(len(advanced), 0)

            # Unmuted & Talkback off -> should transcribe & advance
            worker.set_talkback_active(False)
            worker.push_audio(loud, 16000, is_muted=False)
            deadline = time.time() + 2.5
            while not advanced and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(advanced, "Expected WhisperSpeechWorker to advance cursor")
            self.assertEqual(advanced[-1][0], 3)
            self.assertTrue(any("ignore" not in p for p in prompts_seen))
        finally:
            worker.stop()

    def test_download_whisper_model_and_storage_bin_detection(self) -> None:
        from app.prompter_engine import download_whisper_model, get_whisper_dir

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            storage_dir = base / "storage"
            src_model = base / "fake-ggml-tiny.en.bin"
            src_model.write_bytes(b"GGML" + (b"\x00" * 4096))

            progress_events = []
            ok, msg, saved_path = download_whisper_model(
                model_name="tiny.en",
                storage_dir=storage_dir,
                on_progress=lambda pct, txt: progress_events.append((pct, txt)),
                url_override=src_model.as_uri(),
            )
            self.assertTrue(ok, msg)
            self.assertIsNotNone(saved_path)
            self.assertTrue(saved_path.is_file())  # type: ignore[union-attr]
            self.assertEqual(saved_path, get_whisper_dir(storage_dir) / "ggml-tiny.en.bin")
            self.assertTrue(any(p == 100 for p, _ in progress_events))

    def test_whisper_worker_passes_float32_normalizes_quiet_studio_mic_and_strips_blank_audio(self) -> None:
        tracker = PrompterTracker(lookahead_words=8)
        tracker.set_text("Welcome to Alpine Recording Station live broadcast", reset_cursor=True)
        seen_dtypes = []
        seen_peaks = []
        advanced = []

        def fake_transcribe(audio: np.ndarray, _prompt: str) -> str:
            seen_dtypes.append(audio.dtype)
            seen_peaks.append(float(np.max(np.abs(audio))))
            return "[BLANK_AUDIO] welcome to alpine (music)"

        worker = WhisperSpeechWorker(
            tracker=tracker,
            on_advance=lambda idx, txt: advanced.append((idx, txt)),
            transcribe_fn=fake_transcribe,
        )
        self.assertTrue(worker.start())
        try:
            # 48 kHz quiet studio mic (~-34 dBFS peak, ~-44 dBFS RMS — below old 0.008 RMS gate)
            t = np.arange(48000, dtype=np.float64) / 48000.0
            quiet_speech = (0.02 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float64)
            worker.push_audio(quiet_speech, 48000, is_muted=False)
            deadline = time.time() + 2.5
            while not advanced and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(advanced, "Expected quiet studio mic audio to pass VAD and advance cursor")
            self.assertEqual(advanced[-1][0], 3)
            self.assertTrue(all(dt == np.float32 for dt in seen_dtypes))
            self.assertTrue(any(p > 0.15 for p in seen_peaks), "Expected auto-gain normalization for STT copy")
        finally:
            worker.stop()

    def test_whisper_cli_command_flags_and_consecutive_error_status(self) -> None:
        tracker = PrompterTracker(lookahead_words=6)
        tracker.set_text("Alpha bravo charlie delta echo foxtrot", reset_cursor=True)
        statuses = []

        def failing_transcribe(_audio: np.ndarray, _prompt: str) -> str:
            raise RuntimeError("simulated cli failure")

        worker = WhisperSpeechWorker(
            tracker=tracker,
            on_status=lambda code, msg: statuses.append((code, msg)),
            model_name="tiny.en",
            transcribe_fn=failing_transcribe,
        )
        worker._cli_binary = "/usr/bin/whisper-cli"
        worker._cli_model_path = Path("/storage/.alpine-recorder/whisper/ggml-tiny.en.bin")
        cmd_fast = worker._build_cli_command("/tmp/in.wav", "Alpha bravo", minimal=False)
        self.assertIn("-bs", cmd_fast)
        self.assertIn("-bo", cmd_fast)
        self.assertIn("-nf", cmd_fast)
        self.assertIn("-l", cmd_fast)
        cmd_min = worker._build_cli_command("/tmp/in.wav", "Alpha bravo", minimal=True)
        self.assertNotIn("-nf", cmd_min)

        self.assertTrue(worker.start())
        try:
            loud = np.full(16000, 0.25, dtype=np.float32)
            worker.push_audio(loud, 16000, is_muted=False)
            time.sleep(0.35)
            worker.push_audio(loud, 16000, is_muted=False)
            deadline = time.time() + 2.5
            while not any(c == "error" for c, _ in statuses) and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(
                any(c == "error" and "simulated cli failure" in m for c, m in statuses),
                f"Expected error status after consecutive failures, got: {statuses}",
            )
        finally:
            worker.stop()

    def test_audio_engine_live_dispatch_downmixes_right_channel_stereo_mic(self) -> None:
        engine = AudioEngine(simulate_if_empty=True)
        received = []
        engine.register_live_audio_listener(
            lambda mono, sr, muted: received.append((mono.copy(), sr, muted))
        )
        # Mic plugged into Right channel only (Left is silent)
        stereo_block = np.zeros((480, 2), dtype=np.float64)
        stereo_block[:, 1] = 0.4
        engine._dispatch_live_input_block(stereo_block, 48000)
        self.assertEqual(len(received), 1)
        self.assertFalse(received[0][2])
        self.assertAlmostEqual(float(np.mean(received[0][0])), 0.2, places=3)


class TestLocalWebAuthAndHttpsEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.storage_dir = base / "storage"
        self.etc_dir = base / "etc"
        self.cfg = ConfigManager(storage_dir=str(self.storage_dir), etc_config_dir=str(self.etc_dir))
        self.cfg.settings.project_name = "AlphaProject"
        self.cfg.save()
        self.cfg.ensure_project_dir("AlphaProject")
        self.engine = AudioEngine(simulate_if_empty=True)
        self.script_events = []
        self.project_events = []
        self.server = RemoteProducerServer(
            audio_engine=self.engine,
            config_manager=self.cfg,
            on_project_name_changed=lambda name: self.project_events.append(name),
            on_script_updated=lambda proj, h: self.script_events.append((proj, h)),
            host="127.0.0.1",
            port=0,
            runtime_dir=base / "runtime",
        )
        ok = self.server.start(port=0)
        self.assertTrue(ok)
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
        token: str = "",
    ) -> tuple[int, dict]:
        url = f"{self.base_url}{path}"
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
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self.opener.open(req, timeout=5) as resp:
                return (resp.status, json.loads(resp.read().decode("utf-8")))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="ignore")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw}
            return (err.code, parsed)

    def test_web_user_manager_crud_and_token_revocation(self) -> None:
        mgr = WebUserManager(etc_config_dir=self.etc_dir, storage_dir=self.storage_dir)
        ok, _ = mgr.add_user("director", "studioSecret123")
        self.assertTrue(ok)
        acct = mgr.verify_credentials("director", "studioSecret123")
        self.assertIsNotNone(acct)
        self.assertIsNone(mgr.verify_credentials("director", "wrongPass"))

        tok = mgr.create_auth_token(acct)  # type: ignore[arg-type]
        self.assertIsNotNone(mgr.verify_auth_token(tok))

        # Changing password revokes prior token
        ok_pw, _ = mgr.change_password("director", "newSecret456")
        self.assertTrue(ok_pw)
        self.assertIsNone(mgr.verify_auth_token(tok))

        # Reloading from disk preserves account and secret
        mgr2 = WebUserManager(etc_config_dir=self.etc_dir, storage_dir=self.storage_dir)
        self.assertIsNotNone(mgr2.verify_credentials("director", "newSecret456"))

        ok_rm, _ = mgr2.remove_user("director")
        self.assertTrue(ok_rm)
        self.assertEqual(mgr2.list_users(), [])

    def test_standing_local_login_projects_and_script_sync_over_https(self) -> None:
        ok, _ = self.server.web_user_manager.add_user("producer1", "myPass1234")
        self.assertTrue(ok)

        # Login with local account WITHOUT knowing temporary session_id or PIN
        st, resp = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "producer1", "password": "myPass1234"},
        )
        self.assertEqual(st, 200)
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["auth_kind"], "local")
        local_token = resp["auth_token"]

        # Rotating temporary session does NOT invalidate local standing login
        self.server.rotate_session()
        st, st_resp = self._req("GET", "/api/status", token=local_token)
        self.assertEqual(st, 200)
        self.assertEqual(st_resp["auth_kind"], "local")

        # Create a new project & list all projects
        st, cr = self._req(
            "POST",
            "/api/projects",
            {"project_name": "BetaCommercial", "set_active": False},
            token=local_token,
        )
        self.assertEqual(st, 200)
        self.assertEqual(cr["project_name"], "BetaCommercial")

        st, pl = self._req("GET", "/api/projects", token=local_token)
        self.assertEqual(st, 200)
        names = [p["project_name"] for p in pl["projects"]]
        self.assertIn("AlphaProject", names)
        self.assertIn("BetaCommercial", names)

        # Save rich text script into BetaCommercial project directory
        st, sv = self._req(
            "POST",
            "/api/script",
            {
                "project_name": "BetaCommercial",
                "html": "<p>Hello <b>Beta</b> (pause) <script>bad()</script>world!</p>",
            },
            token=local_token,
        )
        self.assertEqual(st, 200)
        self.assertTrue(sv["ok"])
        self.assertNotIn("<script", sv["html"])
        script_file = self.storage_dir / "BetaCommercial" / "script.html"
        self.assertTrue(script_file.is_file())
        self.assertIn("<b>Beta</b>", script_file.read_text(encoding="utf-8"))
        self.assertEqual(len(self.script_events), 1)
        self.assertEqual(self.script_events[0][0], "BetaCommercial")

        # Switch active project and rename
        st, sel = self._req(
            "POST",
            "/api/projects/select",
            {"project_name": "BetaCommercial"},
            token=local_token,
        )
        self.assertEqual(st, 200)
        self.assertEqual(self.cfg.settings.project_name, "BetaCommercial")

        st, ren = self._req(
            "POST",
            "/api/projects/rename",
            {"old_name": "BetaCommercial", "new_name": "BetaFinal"},
            token=local_token,
        )
        self.assertEqual(st, 200)
        self.assertEqual(ren["project_name"], "BetaFinal")
        self.assertTrue((self.storage_dir / "BetaFinal" / "script.html").is_file())

        # Temporary session guest cannot access /api/projects (403)
        st, s_login = self._req(
            "POST",
            "/api/login",
            {
                "session_id": self.server.session.session_id,
                "password": self.server.session.session_passcode,
            },
        )
        self.assertEqual(st, 200)
        guest_token = s_login["auth_token"]
        st, forbid = self._req("GET", "/api/projects", token=guest_token)
        self.assertEqual(st, 403)

    def test_cli_user_add_passwd_remove_live_reloads_running_server(self) -> None:
        import contextlib
        import io
        from app.web_auth import run_user_cli

        rt_dir = str(Path(self._tmp.name) / "runtime")
        common = [
            "--config-dir",
            str(self.etc_dir),
            "--storage-dir",
            str(self.storage_dir),
            "--runtime-dir",
            rt_dir,
            "--json",
        ]

        # 1. Add user via CLI -> live server reloads immediately
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_user_cli(["add", "cliadmin", "--password", "initialPass99", *common])
        self.assertEqual(rc, 0)
        res_add = json.loads(buf.getvalue())
        self.assertTrue(res_add["ok"])
        self.assertTrue(res_add["live_reloaded"])

        st, login1 = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "cliadmin", "password": "initialPass99"},
        )
        self.assertEqual(st, 200)
        tok1 = login1["auth_token"]

        # 2. List users via CLI
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_user_cli(["list", *common])
        self.assertEqual(rc, 0)
        res_list = json.loads(buf.getvalue())
        self.assertEqual([u["username"] for u in res_list["users"]], ["cliadmin"])

        # 3. Change password via CLI -> old token invalidated, new password works live
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_user_cli(["passwd", "cliadmin", "--password", "updatedPass77", *common])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["live_reloaded"])

        st, _ = self._req("GET", "/api/status", token=tok1)
        self.assertEqual(st, 401)
        st, login2 = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "cliadmin", "password": "updatedPass77"},
        )
        self.assertEqual(st, 200)
        tok2 = login2["auth_token"]

        # 4. Remove user via CLI -> token revoked immediately
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_user_cli(["remove", "cliadmin", *common])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["live_reloaded"])

        st, _ = self._req("GET", "/api/status", token=tok2)
        self.assertEqual(st, 401)


@unittest.skipUnless(HAS_PYQT6, "PyQt6 not installed")
class TestPrompterDialogAndSettingsUi(unittest.TestCase):
    def setUp(self) -> None:
        self._app = _ensure_qapp()
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.cfg = ConfigManager(storage_dir=str(base / "storage"), etc_config_dir=str(base / "etc"))
        self.cfg.settings.project_name = "PrompterTest"
        self.cfg.save()
        self.engine = AudioEngine(simulate_if_empty=True)

    def tearDown(self) -> None:
        self.engine.stop_monitoring()
        self._tmp.cleanup()

    def test_prompter_dialog_font_scroll_modes_and_position_preserving_update(self) -> None:
        from app.ui.prompter_dialog import PrompterDialog

        self.cfg.save_project_script(
            "<p>Opening line one two three. (stage cue) Middle anchor phrase here. Closing line.</p>",
            project_name="PrompterTest",
        )
        actions = []
        dlg = PrompterDialog(
            config_manager=self.cfg,
            audio_engine=self.engine,
            on_record_clicked=lambda: actions.append("rec"),
            on_pause_clicked=lambda: actions.append("pause"),
            on_talkback_pressed=lambda: actions.append("tb_on"),
            on_talkback_released=lambda: actions.append("tb_off"),
            on_cough_pressed=lambda: actions.append("cough_on"),
            on_cough_released=lambda: actions.append("cough_off"),
        )
        try:
            # Verify compact critical buttons exist and ribbon buttons carry explicit compact padding
            self.assertIsNotNone(dlg.record_btn)
            self.assertIsNotNone(dlg.pause_btn)
            self.assertIsNotNone(dlg.talkback_btn)
            self.assertIsNotNone(dlg.cough_btn)
            for rib_btn in (
                dlg.btn_font_down,
                dlg.btn_font_up,
                dlg.btn_scroll_mode,
                dlg.btn_autoscroll_play,
                dlg.btn_speed_down,
                dlg.btn_speed_up,
                dlg.btn_top,
                dlg.btn_ai_toggle,
                dlg.btn_edit_local,
                dlg.btn_cancel_edit,
                dlg.close_btn,
            ):
                self.assertIn("padding:", rib_btn.styleSheet())
                self.assertGreaterEqual(rib_btn.minimumHeight(), 32)

            # Adjust font size and verify persistence
            orig_size = dlg._font_size
            dlg.adjust_font_size(6)
            self.assertEqual(dlg._font_size, orig_size + 6)
            self.assertEqual(self.cfg.settings.prompter_font_size, orig_size + 6)

            # Switch to autoscroll mode & adjust speed
            dlg._toggle_scroll_mode()
            self.assertEqual(dlg._scroll_mode, "autoscroll")
            orig_speed = dlg._autoscroll_speed
            dlg.adjust_autoscroll_speed(15.0)
            self.assertEqual(dlg._autoscroll_speed, orig_speed + 15.0)

            # Set reading position to "anchor", then push live edit inserting text above
            anchor_idx = next(t.index for t in dlg.tracker.tokens if t.normalized == "anchor")
            dlg.tracker.set_cursor(anchor_idx)
            dlg.apply_script_html(
                "<p>Inserted brand new intro paragraph! Opening line one two three. "
                "(stage cue) Middle anchor phrase here. Closing line.</p>",
                preserve_position=True,
            )
            self.assertEqual(dlg.tracker.get_current_token().normalized, "anchor")  # type: ignore[union-attr]
        finally:
            dlg.close()

    def test_settings_dialog_saves_prompter_ai_and_lookahead(self) -> None:
        from app.samba_manager import SambaManager
        from app.ui.settings_dialog import SettingsDialog

        dlg = SettingsDialog(
            config_manager=self.cfg,
            audio_engine=self.engine,
            samba_manager=SambaManager(),
        )
        try:
            dlg.prompter_ai_combo.setCurrentIndex(1)
            dlg.prompter_lookahead_spin.setValue(18)
            dlg.prompter_font_spin.setValue(44)
            dlg.prompter_scroll_mode_combo.setCurrentIndex(1)
            dlg.prompter_speed_spin.setValue(65.0)
            dlg._on_save_settings()
            self.assertTrue(self.cfg.settings.prompter_ai_enabled)
            self.assertEqual(self.cfg.settings.prompter_lookahead_words, 18)
            self.assertEqual(self.cfg.settings.prompter_font_size, 44)
            self.assertEqual(self.cfg.settings.prompter_scroll_mode, "autoscroll")
            self.assertEqual(self.cfg.settings.prompter_autoscroll_speed, 65.0)
        finally:
            dlg.close()


class TestPrompterStylesAndGlyphPackages(unittest.TestCase):
    def test_styles_include_double_spinbox_and_spinbox_buttons(self) -> None:
        from app.ui.styles import build_main_stylesheet

        css = build_main_stylesheet(1.0)
        self.assertIn("QDoubleSpinBox", css)
        self.assertIn("QDoubleSpinBox:focus", css)
        self.assertIn("QSpinBox::up-button, QDoubleSpinBox::up-button", css)
        self.assertIn("QSpinBox::down-button, QDoubleSpinBox::down-button", css)

    def test_installer_and_launcher_configure_alpine_font_and_glyph_packages(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
        launcher = (repo_root / "config" / "alpine-recorder").read_text(encoding="utf-8")

        for text in (install_sh, launcher):
            self.assertIn("font-dejavu", text)
            self.assertIn("ttf-dejavu", text)
            self.assertIn("font-cursor-misc", text)
            self.assertIn("font-misc-misc", text)
            self.assertIn("font-alias", text)
            self.assertIn("fc-cache -f", text)
            self.assertNotIn("xcursor-themes", text)

        self.assertIn("fc-list", launcher)


class TestAdminWebSettingsAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.storage_dir = base / "storage"
        self.etc_dir = base / "etc"
        self.cfg = ConfigManager(storage_dir=str(self.storage_dir), etc_config_dir=str(self.etc_dir))
        self.cfg.settings.project_name = "AdminTest"
        self.cfg.save()
        self.engine = AudioEngine(simulate_if_empty=True)
        self.settings_changed_count = 0
        self.server = RemoteProducerServer(
            audio_engine=self.engine,
            config_manager=self.cfg,
            on_settings_changed=self._on_settings_changed,
            host="127.0.0.1",
            port=0,
            runtime_dir=base / "runtime",
        )
        ok = self.server.start(port=0)
        self.assertTrue(ok)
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

    def _on_settings_changed(self) -> None:
        self.settings_changed_count += 1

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
            with self.opener.open(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="ignore")
            try:
                return exc.code, json.loads(raw)
            except Exception:
                return exc.code, {"raw": raw}

    def _req_html(self, path: str, token: str | None = None) -> tuple[int, str]:
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(f"{self.base_url}{path}", headers=headers, method="GET")
        with self.opener.open(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def test_admin_settings_rbac_and_html_menus(self) -> None:
        ok, _ = self.server.web_user_manager.add_user("studioadmin", "adminPass123", role="admin")
        self.assertTrue(ok)
        ok, _ = self.server.web_user_manager.add_user("staffprod", "prodPass123", role="producer")
        self.assertTrue(ok)

        # Unauthenticated -> 401
        st, _ = self._req("GET", "/api/admin/settings")
        self.assertEqual(st, 401)

        # Session guest -> 403
        st, g_login = self._req(
            "POST",
            "/api/login",
            {"session_id": self.server.session.session_id, "password": self.server.session.session_passcode},
        )
        self.assertEqual(st, 200)
        st, _ = self._req("GET", "/api/admin/settings", token=g_login["auth_token"])
        self.assertEqual(st, 403)

        # Standing non-admin producer -> 403
        st, p_login = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "staffprod", "password": "prodPass123"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(p_login["role"], "producer")
        st, _ = self._req("GET", "/api/admin/settings", token=p_login["auth_token"])
        self.assertEqual(st, 403)

        # Admin -> 200 with all settings sections
        st, a_login = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "studioadmin", "password": "adminPass123"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(a_login["role"], "admin")
        admin_tok = a_login["auth_token"]

        st, payload = self._req("GET", "/api/admin/settings", token=admin_tok)
        self.assertEqual(st, 200)
        self.assertTrue(payload["ok"])
        for key in (
            "audio_settings",
            "devices",
            "options",
            "storage",
            "prompter_settings",
            "whisper",
            "samba",
            "remote_producer",
            "ssl",
            "web_users",
        ):
            self.assertIn(key, payload)

        # HTML page renders all 5 settings sub-tabs and injects admin role
        st_html, html = self._req_html("/", token=admin_tok)
        self.assertEqual(st_html, 200)
        for token_str in (
            'id="nav-tab-settings"',
            'id="panel-settings"',
            'id="subtab-audio"',
            'id="subtab-prompter"',
            'id="subtab-samba"',
            'id="subtab-remote"',
            'id="subtab-webusers"',
            'id="confirm-dialog"',
            'let authRole = "admin";',
        ):
            self.assertIn(token_str, html)

    def test_admin_settings_audio_prompter_samba_remote_and_web_users(self) -> None:
        ok, _ = self.server.web_user_manager.add_user("rootadmin", "superPass123", role="admin")
        self.assertTrue(ok)
        st, a_login = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "rootadmin", "password": "superPass123"},
        )
        self.assertEqual(st, 200)
        tok = a_login["auth_token"]

        # 1. Audio & Recording settings
        st, res = self._req(
            "POST",
            "/api/admin/settings/audio",
            {
                "bit_depth": 24,
                "sample_rate": 48000,
                "studio_mode": True,
                "channels": 1,  # forced to 2 by studio_mode
                "talkback_tone_hz": 440.0,
                "talkback_tone_duration_sec": 0.75,
                "talkback_release_tone_duration_sec": 0.25,
                "mute_auto_pause_timeout_sec": 60.0,
                "auto_pause_session_timeout_sec": 900.0,
                "on_screen_keyboard": False,
                "clock_time_format": "24h",
                "clock_date_format": "DD MMM YYYY",
            },
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertTrue(res["ok"])
        self.assertEqual(self.cfg.settings.bit_depth, 24)
        self.assertEqual(self.cfg.settings.sample_rate, 48000)
        self.assertTrue(self.cfg.settings.studio_mode)
        self.assertEqual(self.cfg.settings.channels, 2)
        self.assertEqual(self.cfg.settings.talkback_tone_hz, 440.0)
        self.assertEqual(self.cfg.settings.talkback_tone_duration_sec, 0.75)
        self.assertEqual(self.cfg.settings.talkback_release_tone_duration_sec, 0.25)
        self.assertEqual(self.cfg.settings.mute_auto_pause_timeout_sec, 60.0)
        self.assertEqual(self.cfg.settings.auto_pause_session_timeout_sec, 900.0)
        self.assertFalse(self.cfg.settings.on_screen_keyboard)
        self.assertEqual(self.cfg.settings.clock_time_format, "24h")
        self.assertEqual(self.cfg.settings.clock_date_format, "DD MMM YYYY")
        self.assertGreaterEqual(self.settings_changed_count, 1)

        # Invalid audio bit depth -> 400
        st, _ = self._req("POST", "/api/admin/settings/audio", {"bit_depth": 12}, token=tok)
        self.assertEqual(st, 400)

        # 2. Prompter & Whisper AI settings
        st, res = self._req(
            "POST",
            "/api/admin/settings/prompter",
            {
                "prompter_ai_enabled": True,
                "prompter_lookahead_words": 16,
                "prompter_whisper_model": "base.en",
                "prompter_font_size": 48,
                "prompter_scroll_mode": "autoscroll",
                "prompter_autoscroll_speed": 70,
            },
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertTrue(self.cfg.settings.prompter_ai_enabled)
        self.assertEqual(self.cfg.settings.prompter_lookahead_words, 16)
        self.assertEqual(self.cfg.settings.prompter_whisper_model, "base.en")
        self.assertEqual(self.cfg.settings.prompter_font_size, 48)
        self.assertEqual(self.cfg.settings.prompter_scroll_mode, "autoscroll")
        self.assertEqual(self.cfg.settings.prompter_autoscroll_speed, 70.0)

        st, ws = self._req("GET", "/api/admin/whisper/status?model=base.en", token=tok)
        self.assertEqual(st, 200)
        self.assertTrue(ws["ok"])
        self.assertEqual(ws["model"], "base.en")

        # 3. Samba Share user administration
        st, res = self._req(
            "POST",
            "/api/admin/samba/add",
            {"username": "engineer1", "password": "smbPass99"},
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertIn("engineer1", res["users"])

        st, res = self._req(
            "POST",
            "/api/admin/samba/password",
            {"username": "engineer1", "password": "newSmbPass99"},
            token=tok,
        )
        self.assertEqual(st, 200, res)

        st, res = self._req(
            "POST",
            "/api/admin/samba/remove",
            {"username": "engineer1"},
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertNotIn("engineer1", res["users"])

        # 4. Remote Producer privacy, Fail2Ban, rotation & unban
        old_sid = self.server.session.session_id
        st, res = self._req(
            "POST",
            "/api/admin/remote/settings",
            {
                "send_talent_mic": False,
                "allow_project_rename": True,
                "max_login_attempts": 7,
                "ban_minutes": 20,
                "trusted_proxies": "127.0.0.1, ::1, 10.0.0.0/8",
            },
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertFalse(self.engine.talent_mic_send_enabled)
        self.assertTrue(self.cfg.settings.remote_producer_allow_project_rename)
        self.assertEqual(self.cfg.settings.remote_producer_max_login_attempts, 7)
        self.assertEqual(self.cfg.settings.remote_producer_ban_duration_sec, 1200)
        self.assertEqual(self.server.rate_limiter.max_attempts, 7)

        st, rot = self._req("POST", "/api/admin/remote/rotate", {}, token=tok)
        self.assertEqual(st, 200, rot)
        self.assertNotEqual(rot["session_id"], old_sid)

        # Trigger a ban for a dummy IP and verify unban endpoint clears it
        for _ in range(7):
            self.server.rate_limiter.record_failure("203.0.113.55")
        self.assertTrue(len(self.server.rate_limiter.get_banned_summary()) >= 1)
        st, unban = self._req("POST", "/api/admin/remote/unban", {}, token=tok)
        self.assertEqual(st, 200, unban)
        self.assertGreaterEqual(unban["cleared"], 1)
        self.assertEqual(unban["banned_ips"], [])

        # 5. Web UI local logins & last-admin lockout protection
        st, res = self._req(
            "POST",
            "/api/admin/web-users/remove",
            {"username": "rootadmin"},
            token=tok,
        )
        self.assertEqual(st, 400)
        self.assertIn("last remaining administrator", res["error"].lower())

        st, res = self._req(
            "POST",
            "/api/admin/web-users/add",
            {"username": "helper1", "password": "helperPass123", "role": "producer"},
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertTrue(any(u["username"] == "helper1" and u["role"] == "producer" for u in res["users"]))

        st, res = self._req(
            "POST",
            "/api/admin/web-users/password",
            {"username": "helper1", "password": "helperPass456"},
            token=tok,
        )
        self.assertEqual(st, 200, res)

        st, res = self._req(
            "POST",
            "/api/admin/web-users/remove",
            {"username": "helper1"},
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertFalse(any(u["username"] == "helper1" for u in res["users"]))

    def test_resolve_alsa_format_and_all_three_bit_depths_in_web_ui(self) -> None:
        from app.audio_engine import (
            SND_PCM_FORMAT_S24_3LE,
            SND_PCM_FORMAT_S32_LE,
            AudioDeviceCapabilities,
        )

        # USB Audio Class 2.0 interface exposing only S32_LE natively
        dev = AudioDeviceCapabilities(
            device_id="hw:1,0",
            card_index=1,
            device_index=0,
            name="USB Interface",
            description="Single-format UAC2",
            is_usb=True,
            is_capture=True,
            is_playback=True,
            supported_sample_rates=[48000, 96000],
            supported_bit_depths=[32],
            alsa_format_map={32: SND_PCM_FORMAT_S32_LE},
        )
        self.assertEqual(dev.resolve_alsa_format(32), SND_PCM_FORMAT_S32_LE)
        self.assertEqual(dev.resolve_alsa_format(24), SND_PCM_FORMAT_S32_LE)
        self.assertEqual(dev.resolve_alsa_format(16), SND_PCM_FORMAT_S32_LE)

        # Interface exposing 24-bit and 32-bit prefers exact match when available
        dev2 = AudioDeviceCapabilities(
            device_id="hw:2,0",
            card_index=2,
            device_index=0,
            name="Dual Format USB",
            description="Dual-format UAC2",
            is_usb=True,
            is_capture=True,
            is_playback=True,
            supported_sample_rates=[48000],
            supported_bit_depths=[24, 32],
            alsa_format_map={24: SND_PCM_FORMAT_S24_3LE, 32: SND_PCM_FORMAT_S32_LE},
        )
        self.assertEqual(dev2.resolve_alsa_format(24), SND_PCM_FORMAT_S24_3LE)
        self.assertEqual(dev2.resolve_alsa_format(16), SND_PCM_FORMAT_S32_LE)

        # Admin Web UI script populates all 3 standard bit depths [16, 24, 32]
        ok, _ = self.server.web_user_manager.add_user("bdadmin", "bdPass1234", role="admin")
        self.assertTrue(ok)
        st, login = self._req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "bdadmin", "password": "bdPass1234"},
        )
        self.assertEqual(st, 200)
        st_html, html = self._req_html("/", token=login["auth_token"])
        self.assertEqual(st_html, 200)
        self.assertIn("const bitDepths = [16, 24, 32];", html)
        self.assertIn("(Hardware Native)", html)


if __name__ == "__main__":
    unittest.main()
