"""Unit and integration tests for the Teleprompter, script persistence, and local Web UI logins."""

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
    MAX_AUTOSCROLL_SPEED,
    PrompterScrollController,
    PrompterTracker,
    WHEEL_SPEED_STEP,
    apply_zero_detent,
    compute_paper_roll_metrics,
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

    def test_edit_script_without_losing_reading_position(self) -> None:
        tracker = PrompterTracker()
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

    def test_paper_roll_metrics_virtual_lead_in_and_placeholder_lines(self) -> None:
        # Even with zero leading whitespace in the document (first_content_y=0.0),
        # virtual lead-in runway allows aligning Line 1 to the read line AND scrolling backward.
        metrics = compute_paper_roll_metrics(
            viewport_height=600.0,
            document_height=1200.0,
            line_height=48.0,
            guide_ratio=0.28,
            first_content_y=0.0,
        )
        self.assertGreater(metrics.top_lead_in_px, metrics.guide_y)
        self.assertGreater(metrics.read_line_start_scroll_y, 0.0)
        self.assertAlmostEqual(
            metrics.doc_y_to_viewport_y(0.0, metrics.read_line_start_scroll_y),
            metrics.guide_y,
            places=4,
        )
        self.assertAlmostEqual(
            metrics.scroll_y_for_doc_y_at_guide(0.0),
            metrics.read_line_start_scroll_y,
            places=4,
        )
        # Round-trip viewport <-> document coordinates
        sy = metrics.read_line_start_scroll_y + 137.25
        self.assertAlmostEqual(
            metrics.viewport_y_to_doc_y(metrics.doc_y_to_viewport_y(250.5, sy), sy),
            250.5,
            places=4,
        )

        # At read_line_start_scroll_y, top ~ placeholder lines exist above Line 1 spaced by line_height
        top_ys_start, bottom_ys_start = metrics.compute_placeholder_line_ys(
            metrics.read_line_start_scroll_y
        )
        self.assertGreaterEqual(len(top_ys_start), 1)
        self.assertEqual(top_ys_start, sorted(top_ys_start))
        self.assertLess(top_ys_start[-1], metrics.guide_y)
        self.assertAlmostEqual(
            metrics.guide_y - top_ys_start[-1], metrics.line_height, places=4
        )
        self.assertEqual(bottom_ys_start, [])

        # Scrolling backward to 0.0 reveals even more ~ placeholder lines above Line 1
        top_ys_back, _ = metrics.compute_placeholder_line_ys(0.0)
        self.assertGreater(len(top_ys_back), len(top_ys_start))
        for i in range(1, len(top_ys_back)):
            self.assertAlmostEqual(
                top_ys_back[i] - top_ys_back[i - 1], metrics.line_height, places=4
            )
        self.assertGreater(metrics.doc_y_to_viewport_y(0.0, 0.0), metrics.guide_y)

        # Scrolling to the very end allows the last line to reach the read line with trailing ~ markers
        end_top_ys, end_bottom_ys = metrics.compute_placeholder_line_ys(metrics.max_scroll_y)
        self.assertEqual(end_top_ys, [])
        self.assertGreaterEqual(len(end_bottom_ys), 1)
        self.assertLessEqual(
            metrics.doc_y_to_viewport_y(metrics.document_height, metrics.max_scroll_y),
            metrics.guide_y + metrics.viewport_height,
        )

    def test_bidirectional_wheel_speed_control_with_zero_detent_and_smooth_ramping(self) -> None:
        ctrl = PrompterScrollController(max_scroll_y=1000.0)
        ctrl.jump_to(200.0)

        # Wheel down (negative angleDelta) starts & accelerates forward (+ speed)
        self.assertEqual(ctrl.apply_wheel_speed_delta(-120, WHEEL_SPEED_STEP), 10.0)
        self.assertTrue(ctrl.velocity_mode_active)
        self.assertEqual(ctrl.apply_wheel_speed_delta(-120, WHEEL_SPEED_STEP), 20.0)

        # 60 FPS ticking ramps velocity smoothly and produces continuous sub-pixel scroll_y values
        positions = []
        velocities = []
        for _ in range(15):
            moved, hit = ctrl.tick(1.0 / 60.0)
            self.assertTrue(moved)
            self.assertFalse(hit)
            positions.append(ctrl.scroll_y)
            velocities.append(ctrl.current_velocity)
        self.assertTrue(all(positions[i] > positions[i - 1] for i in range(1, len(positions))))
        self.assertTrue(any(abs(p - round(p)) > 1e-4 for p in positions))
        self.assertGreater(velocities[-1], velocities[0])
        self.assertLess(velocities[-1], 20.0)

        # Zero-crossing detent snaps cleanly to 0.0 even from non-multiple speed
        self.assertEqual(apply_zero_detent(14.0, -20.0), 0.0)
        self.assertEqual(apply_zero_detent(-14.0, 20.0), 0.0)

        ctrl.set_target_velocity(14.0)
        self.assertEqual(ctrl.apply_wheel_speed_delta(240, WHEEL_SPEED_STEP), 0.0)
        self.assertFalse(ctrl.velocity_mode_active)

        # Next wheel up engages reverse (- speed)
        self.assertEqual(ctrl.apply_wheel_speed_delta(120, WHEEL_SPEED_STEP), -10.0)
        self.assertTrue(ctrl.velocity_mode_active)
        self.assertEqual(ctrl.apply_wheel_speed_delta(120, WHEEL_SPEED_STEP), -20.0)

        # Clamping at +/- MAX_AUTOSCROLL_SPEED
        self.assertEqual(ctrl.set_target_velocity(-MAX_AUTOSCROLL_SPEED - 100.0), -MAX_AUTOSCROLL_SPEED)
        self.assertEqual(ctrl.set_target_velocity(MAX_AUTOSCROLL_SPEED + 100.0), MAX_AUTOSCROLL_SPEED)

        # Reverse to top boundary auto-stops cleanly at 0.0
        ctrl.jump_to(5.0)
        ctrl.set_target_velocity(-200.0)
        hit_top = False
        for _ in range(60):
            _moved, hit_top = ctrl.tick(1.0 / 60.0)
            if hit_top:
                break
        self.assertTrue(hit_top)
        self.assertEqual(ctrl.scroll_y, 0.0)
        self.assertFalse(ctrl.velocity_mode_active)
        self.assertEqual(ctrl.current_velocity, 0.0)

        # Forward to bottom boundary auto-stops cleanly at max_scroll_y
        ctrl.jump_to(995.0)
        ctrl.set_target_velocity(200.0)
        hit_bottom = False
        for _ in range(60):
            _moved, hit_bottom = ctrl.tick(1.0 / 60.0)
            if hit_bottom:
                break
        self.assertTrue(hit_bottom)
        self.assertEqual(ctrl.scroll_y, 1000.0)
        self.assertFalse(ctrl.velocity_mode_active)
        self.assertEqual(ctrl.current_velocity, 0.0)

        # Smooth braking decelerates to zero cleanly
        ctrl.jump_to(300.0)
        ctrl.set_target_velocity(120.0)
        for _ in range(20):
            ctrl.tick(1.0 / 60.0)
        speed_before_brake = ctrl.current_velocity
        ctrl.stop_smooth()
        self.assertFalse(ctrl.velocity_mode_active)
        ctrl.tick(1.0 / 60.0)
        self.assertLess(ctrl.current_velocity, speed_before_brake)
        self.assertGreater(ctrl.current_velocity, 0.0)
        for _ in range(60):
            ctrl.tick(1.0 / 60.0)
        self.assertEqual(ctrl.current_velocity, 0.0)

    def test_smooth_direct_scroll_glides_without_jumping(self) -> None:
        ctrl = PrompterScrollController(max_scroll_y=1000.0)
        ctrl.jump_to(200.0)
        ctrl.glide_by(120.0)
        self.assertEqual(ctrl.target_scroll_y, 320.0)

        # First frame moves smoothly partway rather than jumping immediately
        moved, hit = ctrl.tick(1.0 / 60.0)
        self.assertTrue(moved)
        self.assertFalse(hit)
        self.assertGreater(ctrl.scroll_y, 200.0)
        self.assertLess(ctrl.scroll_y, 320.0)

        # Reversing mid-glide pivots immediately from current scroll_y
        pos_mid = ctrl.scroll_y
        ctrl.glide_by(-60.0)
        self.assertAlmostEqual(ctrl.target_scroll_y, pos_mid - 60.0, places=4)

        # Converges cleanly to target_scroll_y
        for _ in range(80):
            ctrl.tick(1.0 / 60.0)
        self.assertAlmostEqual(ctrl.scroll_y, pos_mid - 60.0, places=3)
        self.assertFalse(ctrl.is_animating)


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
                dlg.btn_edit_local,
                dlg.btn_cancel_edit,
                dlg.close_btn,
            ):
                self.assertIn("padding:", rib_btn.styleSheet())
                self.assertGreaterEqual(rib_btn.minimumHeight(), 32)
            self.assertFalse(hasattr(dlg, "btn_ai_toggle"))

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

            # Verify Prompter uses extra-wide touchscreen scrollbars and drag sync does not error
            self.assertEqual(dlg.script_view.objectName(), "PrompterScriptView")
            dlg.resize(1280, 720)
            self._app.processEvents()
            self.assertIn("width: 44px;", dlg.script_view.styleSheet())
            script_sb = dlg.script_view.verticalScrollBar()
            self.assertIsNotNone(script_sb)
            self.assertGreaterEqual(script_sb.sizeHint().width(), 38)
            script_sb.sliderMoved.emit(0)

            # Verify sub-pixel hinting preference and virtual lead-in alignment
            from PyQt6.QtGui import QFont

            self.assertEqual(
                dlg.script_view.document().defaultFont().hintingPreference(),
                QFont.HintingPreference.PreferNoHinting,
            )
            self.assertGreater(dlg.script_view.read_line_start_scroll_y, 0.0)
            dlg.scroll_to_top()
            self.assertAlmostEqual(
                dlg.script_view.scroll_y,
                dlg.script_view.read_line_start_scroll_y,
                places=2,
            )

            # Verify live bidirectional wheel speed control with zero detent
            dlg.stop_scroll_smooth()
            dlg._on_script_wheel(-120, False)
            self.assertEqual(dlg._autoscroll_speed, WHEEL_SPEED_STEP)
            self.assertTrue(dlg._autoscroll_running)
            dlg._on_script_wheel(120, False)
            self.assertEqual(dlg._autoscroll_speed, 0.0)
            self.assertFalse(dlg._autoscroll_running)
            dlg._on_script_wheel(120, False)
            self.assertEqual(dlg._autoscroll_speed, -WHEEL_SPEED_STEP)
            self.assertTrue(dlg._autoscroll_running)

            # Verify local edit round-trips cleanly via stacked script_editor
            dlg._toggle_local_edit()
            self.assertIs(dlg.script_stack.currentWidget(), dlg.script_editor)
            dlg._cancel_local_edit()
            self.assertIs(dlg.script_stack.currentWidget(), dlg.script_view)
        finally:
            dlg.close()

    def test_other_studio_interfaces_use_wide_scrollbars_and_per_pixel_scroll(self) -> None:
        from PyQt6.QtWidgets import QAbstractItemView, QComboBox, QScrollArea
        from app.remote_producer import RemoteProducerServer
        from app.samba_manager import SambaManager
        from app.ui.file_manager_dialog import StorageFileManagerDialog
        from app.ui.main_window import HelpDialog, MainWindow
        from app.ui.remote_producer_dialog import RemoteProducerDialog
        from app.ui.settings_dialog import SettingsDialog

        sm = SambaManager(self.cfg)
        sm.pdbedit_bin = None
        sm.smbpasswd_bin = None
        srv = RemoteProducerServer(
            audio_engine=self.engine,
            config_manager=self.cfg,
            samba_manager=sm,
            host="127.0.0.1",
            port=0,
            runtime_dir=Path(self._tmp.name) / "runtime",
        )
        win = MainWindow(
            config_manager=self.cfg,
            audio_engine=self.engine,
            samba_manager=sm,
            fullscreen=False,
            remote_producer_server=srv,
        )
        win.resize(1280, 720)
        help_dlg = HelpDialog(parent=win)
        fm_dlg = StorageFileManagerDialog(
            config_manager=self.cfg,
            audio_engine=self.engine,
            fullscreen=False,
            parent=win,
        )
        settings_dlg = SettingsDialog(
            config_manager=self.cfg,
            audio_engine=self.engine,
            samba_manager=sm,
            parent=win,
        )
        rp_dlg = RemoteProducerDialog(
            remote_server=srv,
            audio_engine=self.engine,
            config_manager=self.cfg,
            parent=win,
        )
        try:
            self._app.processEvents()
            per_pixel_lists = [
                win.recordings_list,
                fm_dlg.project_list,
                fm_dlg.files_list,
                settings_dlg.samba_users_list,
                rp_dlg.web_users_list,
            ]
            for lst in per_pixel_lists:
                self.assertEqual(
                    lst.verticalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
                )
                self.assertEqual(
                    lst.horizontalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
                )
                sb = lst.verticalScrollBar()
                self.assertIsNotNone(sb)
                self.assertGreaterEqual(sb.sizeHint().width(), 28)

            scroll_areas = help_dlg.findChildren(QScrollArea)
            self.assertGreaterEqual(len(scroll_areas), 1)
            for sa in scroll_areas:
                sb = sa.verticalScrollBar()
                self.assertIsNotNone(sb)
                self.assertGreaterEqual(sb.sizeHint().width(), 28)

            combos = settings_dlg.findChildren(QComboBox)
            self.assertGreaterEqual(len(combos), 1)
            for combo in combos:
                view = combo.view()
                self.assertIsNotNone(view)
                self.assertEqual(
                    view.verticalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
                )
                self.assertEqual(
                    view.horizontalScrollMode(), QAbstractItemView.ScrollMode.ScrollPerPixel
                )
                sb = view.verticalScrollBar()
                self.assertIsNotNone(sb)
                self.assertGreaterEqual(sb.sizeHint().width(), 28)
        finally:
            rp_dlg.close()
            settings_dlg.close()
            fm_dlg.close()
            help_dlg.close()
            win.close()
            srv.shutdown()
            self._app.processEvents()

    def test_settings_dialog_saves_prompter_display_and_scroll_settings(self) -> None:
        from app.samba_manager import SambaManager
        from app.ui.settings_dialog import SettingsDialog

        dlg = SettingsDialog(
            config_manager=self.cfg,
            audio_engine=self.engine,
            samba_manager=SambaManager(),
        )
        try:
            self.assertFalse(hasattr(dlg, "prompter_ai_combo"))
            dlg.prompter_font_spin.setValue(44)
            dlg.prompter_scroll_mode_combo.setCurrentIndex(1)
            dlg.prompter_speed_spin.setValue(65.0)
            dlg._on_save_settings()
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

    def test_touch_friendly_wide_scrollbar_styles_and_metrics(self) -> None:
        from app.ui.styles import (
            build_combo_popup_stylesheet,
            build_main_stylesheet,
            compute_scrollbar_metrics,
        )

        std_1x = compute_scrollbar_metrics(1.0, prominent=False)
        pro_1x = compute_scrollbar_metrics(1.0, prominent=True)
        self.assertEqual(std_1x["thickness"], 34)
        self.assertEqual(pro_1x["thickness"], 44)
        for s in (0.8, 1.0, 1.5):
            self.assertGreater(
                compute_scrollbar_metrics(s, prominent=True)["thickness"],
                compute_scrollbar_metrics(s, prominent=False)["thickness"],
            )

        main_qss = build_main_stylesheet(1.0)
        combo_qss = build_combo_popup_stylesheet(1.0)
        for qss in (main_qss, combo_qss):
            self.assertIn("QScrollBar:vertical", qss)
            self.assertIn("QScrollBar:horizontal", qss)
            self.assertIn("width: 34px;", qss)
            self.assertIn("height: 34px;", qss)
            self.assertIn("min-height: 64px;", qss)
            self.assertIn("QScrollBar::handle:vertical:pressed", qss)
            self.assertIn("QScrollBar::add-line:vertical", qss)
        self.assertIn("QAbstractScrollArea::corner", main_qss)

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
            "samba",
            "remote_producer",
            "ssl",
            "web_users",
        ):
            self.assertIn(key, payload)
        self.assertNotIn("whisper", payload)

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
            'id="subtab-system"',
            'id="confirm-dialog"',
            'let authRole = "admin";',
            '--scrollbar-thumb:',
            '--scrollbar-track:',
            'scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);',
            '@media (prefers-contrast: more)',
            '@supports not (scrollbar-color: auto)',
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

        # 2. Prompter settings
        st, res = self._req(
            "POST",
            "/api/admin/settings/prompter",
            {
                "prompter_font_size": 48,
                "prompter_scroll_mode": "autoscroll",
                "prompter_autoscroll_speed": 70,
            },
            token=tok,
        )
        self.assertEqual(st, 200, res)
        self.assertEqual(self.cfg.settings.prompter_font_size, 48)
        self.assertEqual(self.cfg.settings.prompter_scroll_mode, "autoscroll")
        self.assertEqual(self.cfg.settings.prompter_autoscroll_speed, 70.0)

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


class TestWebFileExplorerAndPermissions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.storage_dir = base / "storage"
        self.etc_dir = base / "etc"
        self.outside_file = base / "secret_outside.txt"
        self.outside_file.write_text("TOP SECRET OUTSIDE STORAGE", encoding="utf-8")

        self.cfg = ConfigManager(storage_dir=str(self.storage_dir), etc_config_dir=str(self.etc_dir))
        self.cfg.settings.project_name = "AlphaProject"
        self.cfg.save()
        self.alpha_dir = self.cfg.ensure_project_dir("AlphaProject")
        self.beta_dir = self.cfg.ensure_project_dir("BetaProject")
        self.empty_dir = self.cfg.ensure_project_dir("EmptyProject")
        self.ssl_dir = self.storage_dir / "ssl"
        self.ssl_dir.mkdir(parents=True, exist_ok=True)
        (self.ssl_dir / "server.key").write_text("PRIVATE KEY DATA", encoding="utf-8")

        # Create valid minimal WAV files (44-byte header + PCM payload)
        self.wav_bytes_alpha = self._make_wav_bytes(sample_rate=48000, channels=1, bit_depth=16, frames=4800)
        (self.alpha_dir / "take1.wav").write_bytes(self.wav_bytes_alpha)
        (self.alpha_dir / "script.html").write_text("<script>alert(1)</script><p>Hi</p>", encoding="utf-8")
        (self.alpha_dir / ".hidden.wav").write_bytes(self.wav_bytes_alpha)
        nested = self.alpha_dir / "sub"
        nested.mkdir(parents=True, exist_ok=True)
        (nested / "notes.txt").write_text("Nested director notes.", encoding="utf-8")

        self.wav_bytes_beta = self._make_wav_bytes(sample_rate=44100, channels=2, bit_depth=16, frames=4410)
        (self.beta_dir / "beta_take.wav").write_bytes(self.wav_bytes_beta)

        # Optional symlink pointing outside /storage (skip silently if OS denies symlink privilege)
        self.symlink_created = False
        try:
            os.symlink(self.outside_file, self.alpha_dir / "escape_link.txt")
            self.symlink_created = True
        except (OSError, NotImplementedError):
            self.symlink_created = False

        self.engine = AudioEngine(simulate_if_empty=True)
        self.server = RemoteProducerServer(
            audio_engine=self.engine,
            config_manager=self.cfg,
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

    @staticmethod
    def _make_wav_bytes(
        sample_rate: int = 48000, channels: int = 1, bit_depth: int = 16, frames: int = 1000
    ) -> bytes:
        import struct

        bytes_per_sample = bit_depth // 8
        block_align = channels * bytes_per_sample
        byte_rate = sample_rate * block_align
        data_size = frames * block_align
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bit_depth,
            b"data",
            data_size,
        )
        return header + (b"\x01\x02" * (data_size // 2))

    def _raw_req(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        token: str = "",
        extra_headers: dict | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {
            "Origin": self.base_url,
            "Sec-Fetch-Site": "same-origin",
        }
        if extra_headers:
            headers.update(extra_headers)
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with self.opener.open(req, timeout=5) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return (resp.status, hdrs, resp.read())
        except urllib.error.HTTPError as err:
            hdrs = {k.lower(): v for k, v in err.headers.items()}
            return (err.code, hdrs, err.read())

    def _json_req(
        self, method: str, path: str, body: dict | None = None, token: str = ""
    ) -> tuple[int, dict]:
        st, _h, raw = self._raw_req(method, path, body=body, token=token)
        try:
            return (st, json.loads(raw.decode("utf-8")))
        except Exception:
            return (st, {"raw": raw.decode("utf-8", errors="ignore")})

    def test_rbac_matrix_for_admin_producer_and_session_guest(self) -> None:
        self.assertTrue(
            self.server.web_user_manager.add_user("fileadmin", "adminPass123", role="admin")[0]
        )
        self.assertTrue(
            self.server.web_user_manager.add_user(
                "fileprod", "prodPass123", role="producer", can_download_files=False
            )[0]
        )

        # Unauthenticated -> 401
        for ep in (
            "/api/files",
            "/api/files/download?path=AlphaProject/take1.wav",
            "/api/files/zip?path=AlphaProject",
        ):
            st, _ = self._json_req("GET", ep)
            self.assertEqual(st, 401, ep)

        # Admin login -> full access to /storage root, all projects, download, and ZIP
        st, a_login = self._json_req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "fileadmin", "password": "adminPass123"},
        )
        self.assertEqual(st, 200)
        self.assertTrue(a_login["can_download_files"])
        admin_tok = a_login["auth_token"]

        st, root_list = self._json_req("GET", "/api/files", token=admin_tok)
        self.assertEqual(st, 200)
        self.assertEqual(root_list["scope"], "all")
        root_names = [e["name"] for e in root_list["entries"]]
        self.assertIn("AlphaProject", root_names)
        self.assertIn("BetaProject", root_names)
        self.assertNotIn("ssl", root_names)
        self.assertNotIn(".alpine-recorder", root_names)

        # Producer without download permission -> 403 and canDownloadFiles = false in HTML
        st, p_login = self._json_req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "fileprod", "password": "prodPass123"},
        )
        self.assertEqual(st, 200)
        self.assertFalse(p_login["can_download_files"])
        prod_tok = p_login["auth_token"]

        for ep in (
            "/api/files",
            "/api/files/download?path=AlphaProject/take1.wav",
            "/api/files/zip?path=AlphaProject",
        ):
            st, _ = self._json_req("GET", ep, token=prod_tok)
            self.assertEqual(st, 403, ep)

        st_html, _h, html_bytes = self._raw_req("GET", "/", token=prod_tok)
        self.assertEqual(st_html, 200)
        html_prod = html_bytes.decode("utf-8")
        self.assertIn("let canDownloadFiles = false;", html_prod)
        for token_str in (
            'id="nav-tab-files"',
            'id="panel-files"',
            'id="files-table"',
            'id="file-preview-audio"',
            'id="set-allow-guest-downloads"',
            'id="webuser-allow-downloads"',
            'id="btn-webuser-save-perms"',
        ):
            self.assertIn(token_str, html_prod)

        # Grant producer download permission live via admin API -> immediate 200 on existing token
        st, perm_res = self._json_req(
            "POST",
            "/api/admin/web-users/permissions",
            {"username": "fileprod", "role": "producer", "can_download_files": True},
            token=admin_tok,
        )
        self.assertEqual(st, 200, perm_res)
        st, plist = self._json_req("GET", "/api/files?path=BetaProject", token=prod_tok)
        self.assertEqual(st, 200)
        self.assertEqual([e["name"] for e in plist["entries"]], ["beta_take.wav"])
        st, _h, dl = self._raw_req(
            "GET", "/api/files/download?path=BetaProject/beta_take.wav", token=prod_tok
        )
        self.assertEqual(st, 200)
        self.assertEqual(dl, self.wav_bytes_beta)

        # Revoke permission -> immediate 403
        st, _ = self._json_req(
            "POST",
            "/api/admin/web-users/permissions",
            {"username": "fileprod", "can_download_files": False},
            token=admin_tok,
        )
        self.assertEqual(st, 200)
        st, _ = self._json_req("GET", "/api/files", token=prod_tok)
        self.assertEqual(st, 403)

        # Last-admin demotion protection -> 400
        st, demote = self._json_req(
            "POST",
            "/api/admin/web-users/permissions",
            {"username": "fileadmin", "role": "producer"},
            token=admin_tok,
        )
        self.assertEqual(st, 400)
        self.assertIn("last remaining administrator", demote["error"].lower())

        # Session guest with guest downloads disabled -> 403
        st, g_login = self._json_req(
            "POST",
            "/api/login",
            {
                "session_id": self.server.session.session_id,
                "password": self.server.session.session_passcode,
            },
        )
        self.assertEqual(st, 200)
        self.assertFalse(g_login["can_download_files"])
        guest_tok = g_login["auth_token"]
        st, _ = self._json_req("GET", "/api/files", token=guest_tok)
        self.assertEqual(st, 403)

        # Enable guest downloads -> active project only (other projects return 403)
        st, _ = self._json_req(
            "POST",
            "/api/admin/remote/settings",
            {"allow_guest_downloads": True},
            token=admin_tok,
        )
        self.assertEqual(st, 200)

        st, g_list = self._json_req("GET", "/api/files", token=guest_tok)
        self.assertEqual(st, 200)
        self.assertEqual(g_list["scope"], "active_project")
        self.assertEqual(g_list["current_path"], "AlphaProject")
        names = [e["name"] for e in g_list["entries"]]
        self.assertIn("take1.wav", names)
        self.assertNotIn(".hidden.wav", names)
        if self.symlink_created:
            self.assertNotIn("escape_link.txt", names)

        st, _h, g_dl = self._raw_req(
            "GET", "/api/files/download?path=AlphaProject/take1.wav", token=guest_tok
        )
        self.assertEqual(st, 200)
        self.assertEqual(g_dl, self.wav_bytes_alpha)

        st, _ = self._json_req("GET", "/api/files?path=BetaProject", token=guest_tok)
        self.assertEqual(st, 403)
        st, _ = self._json_req(
            "GET", "/api/files/download?path=BetaProject/beta_take.wav", token=guest_tok
        )
        self.assertEqual(st, 403)
        st, _ = self._json_req("GET", "/api/files/zip?path=BetaProject", token=guest_tok)
        self.assertEqual(st, 403)

        # Switch active project -> guest immediately switches to BetaProject and loses AlphaProject
        st, _ = self._json_req(
            "POST",
            "/api/projects/select",
            {"project_name": "BetaProject"},
            token=admin_tok,
        )
        self.assertEqual(st, 200)
        st, _ = self._json_req("GET", "/api/files?path=AlphaProject", token=guest_tok)
        self.assertEqual(st, 403)
        st, g_beta = self._json_req("GET", "/api/files", token=guest_tok)
        self.assertEqual(st, 200)
        self.assertEqual(g_beta["current_path"], "BetaProject")

    def test_path_traversal_xss_range_head_and_streaming_zip(self) -> None:
        import io
        import zipfile

        self.assertTrue(
            self.server.web_user_manager.add_user("secadmin", "adminPass123", role="admin")[0]
        )
        st, login = self._json_req(
            "POST",
            "/api/login",
            {"login_mode": "local", "username": "secadmin", "password": "adminPass123"},
        )
        self.assertEqual(st, 200)
        tok = login["auth_token"]

        # Reject path traversal, backslashes, hidden/protected directories, and symlinks
        bad_paths = [
            "../etc/passwd",
            "AlphaProject/../../secret_outside.txt",
            "%2e%2e/secret_outside.txt",
            "AlphaProject\\take1.wav",
            ".alpine-recorder/settings.json",
            "ssl/server.key",
            "AlphaProject/.hidden.wav",
        ]
        if self.symlink_created:
            bad_paths.append("AlphaProject/escape_link.txt")
        for bp in bad_paths:
            q = urllib.parse.quote(bp, safe="")
            st, _ = self._json_req("GET", f"/api/files/download?path={q}", token=tok)
            self.assertIn(st, (400, 403, 404), f"Expected rejection for {bp}, got {st}")

        # Non-audio HTML file MUST be forced to attachment even with inline=1
        st, hdrs, _body = self._raw_req(
            "GET", "/api/files/download?path=AlphaProject/script.html&inline=1", token=tok
        )
        self.assertEqual(st, 200)
        self.assertTrue(hdrs.get("content-disposition", "").startswith("attachment;"))
        self.assertNotIn("text/html", hdrs.get("content-type", ""))
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")

        # Audio file preview with inline=1
        st, hdrs, body = self._raw_req(
            "GET", "/api/files/download?path=AlphaProject/take1.wav&inline=1", token=tok
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("content-type"), "audio/wav")
        self.assertTrue(hdrs.get("content-disposition", "").startswith("inline;"))
        self.assertEqual(hdrs.get("accept-ranges"), "bytes")
        self.assertEqual(body, self.wav_bytes_alpha)

        # HTTP Range 206 Partial Content (RIFF header)
        st, hdrs, body = self._raw_req(
            "GET",
            "/api/files/download?path=AlphaProject/take1.wav",
            token=tok,
            extra_headers={"Range": "bytes=0-43"},
        )
        self.assertEqual(st, 206)
        self.assertEqual(body, self.wav_bytes_alpha[:44])
        self.assertEqual(
            hdrs.get("content-range"), f"bytes 0-43/{len(self.wav_bytes_alpha)}"
        )

        # Invalid Range -> 416
        st, hdrs, _body = self._raw_req(
            "GET",
            "/api/files/download?path=AlphaProject/take1.wav",
            token=tok,
            extra_headers={"Range": "bytes=9999999-"},
        )
        self.assertEqual(st, 416)
        self.assertEqual(hdrs.get("content-range"), f"bytes */{len(self.wav_bytes_alpha)}")

        # HEAD request -> 200 with Content-Length and empty body
        st, hdrs, body = self._raw_req(
            "HEAD", "/api/files/download?path=AlphaProject/take1.wav", token=tok
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("content-length"), str(len(self.wav_bytes_alpha)))
        self.assertEqual(body, b"")

        # Streamed folder ZIP archive integrity & hidden/symlink exclusion
        st, hdrs, zip_bytes = self._raw_req(
            "GET", "/api/files/zip?path=AlphaProject", token=tok
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("content-type"), "application/zip")
        self.assertTrue(hdrs.get("content-disposition", "").startswith("attachment;"))
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            self.assertIsNone(zf.testzip())
            names = zf.namelist()
            self.assertIn("AlphaProject/take1.wav", names)
            self.assertIn("AlphaProject/sub/notes.txt", names)
            self.assertNotIn("AlphaProject/.hidden.wav", names)
            if self.symlink_created:
                self.assertNotIn("AlphaProject/escape_link.txt", names)
            self.assertEqual(zf.read("AlphaProject/take1.wav"), self.wav_bytes_alpha)
            self.assertEqual(zf.read("AlphaProject/sub/notes.txt"), b"Nested director notes.")

        # Empty folder ZIP -> 400
        st, empty_zip = self._json_req("GET", "/api/files/zip?path=EmptyProject", token=tok)
        self.assertEqual(st, 400)
        self.assertIn("empty", empty_zip["error"].lower())

    def test_cli_user_download_permissions_flags(self) -> None:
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

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_user_cli(
                [
                    "add",
                    "cliprod",
                    "--password",
                    "clipass123",
                    "--role",
                    "producer",
                    "--allow-downloads",
                    *common,
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["live_reloaded"])

        acct = self.server.web_user_manager.get_user("cliprod")
        self.assertIsNotNone(acct)
        self.assertEqual(acct.role, "producer")  # type: ignore[union-attr]
        self.assertTrue(acct.effective_can_download_files)  # type: ignore[union-attr]

        # Revoke downloads via CLI without changing role
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_user_cli(["permissions", "cliprod", "--deny-downloads", *common])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["live_reloaded"])

        acct2 = self.server.web_user_manager.get_user("cliprod")
        self.assertIsNotNone(acct2)
        self.assertEqual(acct2.role, "producer")  # type: ignore[union-attr]
        self.assertFalse(acct2.effective_can_download_files)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
