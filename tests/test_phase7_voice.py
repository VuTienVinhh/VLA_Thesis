"""Phase 7 unit tests: voice normalizer, LAN HTTPS/QR helpers, and voice sync API."""
from __future__ import annotations

import builtins
import http.client
import ipaddress
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "src" / "vla_web_oneclick"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

import control_web  # noqa: E402
import install_view  # noqa: E402
from voice_normalizer import normalize_voice_command  # noqa: E402


class TestVoiceNormalizer(unittest.TestCase):
    def test_vietnamese_color_and_material_examples(self):
        r1 = normalize_voice_command("đi tới cái ghế nhựa màu xanh rồi dừng lại", lang="vi-VN")
        self.assertEqual(r1["action"], "navigate")
        self.assertEqual(r1["normalized"], "Go to the blue plastic chair and stop.")
        self.assertEqual(r1["raw"], "đi tới cái ghế nhựa màu xanh rồi dừng lại")
        self.assertEqual(r1["lang"], "vi-VN")

        r2 = normalize_voice_command("lại chỗ nồi cơm điện", lang="vi-VN")
        self.assertEqual(r2["action"], "navigate")
        self.assertEqual(r2["normalized"], "Go to the rice cooker and stop.")

        r3 = normalize_voice_command("chạy tới cái ghế gỗ màu nâu", lang="vi-VN")
        self.assertEqual(r3["action"], "navigate")
        self.assertEqual(r3["normalized"], "Go to the brown wooden chair and stop.")

    def test_english_navigation(self):
        r = normalize_voice_command("go to the red backpack", lang="en-US")
        self.assertEqual(r["action"], "navigate")
        self.assertEqual(r["normalized"], "Go to the red backpack and stop.")
        self.assertEqual(r["lang"], "en-US")

    def test_emergency_stop_keywords_have_highest_priority(self):
        for phrase in (
            "dừng",
            "dừng lại",
            "đứng lại",
            "ngưng",
            "hủy",
            "stop",
            "halt",
            "cancel",
            "emergency stop",
            "xe ơi dừng lại ngay",
        ):
            with self.subTest(phrase=phrase):
                res = normalize_voice_command(phrase)
                self.assertEqual(res["action"], "stop")
                self.assertEqual(res["normalized"], "")

    def test_single_target_strips_multi_obstacle_avoidance_clause(self):
        res = normalize_voice_command("đi vòng qua cái bàn rồi đi tới cái ghế nhựa màu xanh")
        self.assertEqual(res["action"], "navigate")
        self.assertEqual(res["normalized"], "Go to the blue plastic chair and stop.")

    def test_unknown_vietnamese_noun_fallback_preserves_target(self):
        res = normalize_voice_command("đi tới cái máy pha cà phê giúp tôi")
        self.assertEqual(res["action"], "navigate")
        self.assertEqual(res["normalized"], "Go to the máy pha cà phê and stop.")

    def test_empty_and_noise_inputs(self):
        for bad in ("", "   ", "...", "?! , "):
            with self.subTest(bad=bad):
                res = normalize_voice_command(bad)
                self.assertEqual(res["action"], "empty")
                self.assertEqual(res["normalized"], "")


class TestVoiceSyncAPI(unittest.TestCase):
    def setUp(self):
        self.orig_control = control_web.CONTROL
        self.orig_server_info = dict(control_web.SERVER_INFO)
        self.controller = control_web.Controller()
        self.start_calls: list[tuple[str, int]] = []
        self.stop_calls = 0

        def fake_start(instruction, history=8, *, observe_only=False):
            self.start_calls.append((instruction, history))
            return {"started": True, "message": "mock started"}

        def fake_stop():
            self.stop_calls += 1
            return {"requested": True, "message": "mock stopped"}

        self.controller.start = fake_start
        self.controller.stop = fake_stop
        control_web.CONTROL = self.controller

        self.server = control_web.ThreadingHTTPServer(("127.0.0.1", 0), control_web.Handler)
        self.port = self.server.server_address[1]
        control_web.SERVER_INFO.update({
            "https_enabled": True,
            "lan_ip": "192.168.1.99",
            "port": self.port,
            "local_url": f"https://127.0.0.1:{self.port}",
            "phone_url": f"https://192.168.1.99:{self.port}",
            "qr_svg": control_web._generate_qr_svg(f"https://192.168.1.99:{self.port}"),
        })
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        control_web.CONTROL = self.orig_control
        control_web.SERVER_INFO.clear()
        control_web.SERVER_INFO.update(self.orig_server_info)

    def _request(self, method: str, path: str, body=None, content_type="application/json", origin=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        headers = {}
        payload = None
        if method == "POST":
            headers["X-VLA-CSRF"] = control_web.CSRF
            headers["Content-Type"] = content_type
            if origin is not None:
                headers["Origin"] = origin
            if isinstance(body, (bytes, bytearray)):
                payload = bytes(body)
            elif body is not None:
                payload = json.dumps(body).encode("utf-8")
            else:
                payload = b"{}"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw

    def test_phone_to_pc_sync_and_auto_start_false_vs_true_and_stop(self):
        # 1. Phone sends command with auto_start=False -> fills prompt only, increments voice_seq
        status, raw = self._request(
            "POST",
            "/api/voice_command",
            {
                "transcript": "đi tới cái ghế nhựa màu xanh rồi dừng lại",
                "lang": "vi-VN",
                "auto_start": False,
                "source": "phone",
            },
            origin=f"https://192.168.1.99:{self.port}",
        )
        self.assertEqual(status, 200)
        res1 = json.loads(raw.decode("utf-8"))
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["voice_seq"], 1)
        self.assertEqual(res1["action"], "navigate")
        self.assertEqual(res1["normalized"], "Go to the blue plastic chair and stop.")
        self.assertFalse(res1["started"])
        self.assertFalse(res1["stopped"])
        self.assertEqual(len(self.start_calls), 0)

        # PC polls /api/voice_state and sees phone command
        st_status, st_raw = self._request("GET", "/api/voice_state")
        self.assertEqual(st_status, 200)
        state = json.loads(st_raw.decode("utf-8"))
        self.assertEqual(state["voice_seq"], 1)
        self.assertEqual(state["source"], "phone")
        self.assertEqual(state["normalized_prompt"], "Go to the blue plastic chair and stop.")

        # 2. auto_start=True -> triggers start() handler with normalized prompt
        status, raw = self._request(
            "POST",
            "/api/voice_command",
            {
                "transcript": "lại chỗ nồi cơm điện",
                "lang": "vi-VN",
                "auto_start": True,
                "source": "pc",
                "history": 4,
            },
        )
        self.assertEqual(status, 200)
        res2 = json.loads(raw.decode("utf-8"))
        self.assertEqual(res2["voice_seq"], 2)
        self.assertTrue(res2["started"])
        self.assertEqual(self.start_calls, [("Go to the rice cooker and stop.", 4)])

        # 3. Stop command -> triggers stop() handler immediately
        status, raw = self._request(
            "POST",
            "/api/voice_command",
            {
                "transcript": "dừng lại",
                "lang": "vi-VN",
                "auto_start": True,
                "source": "phone",
            },
        )
        self.assertEqual(status, 200)
        res3 = json.loads(raw.decode("utf-8"))
        self.assertEqual(res3["voice_seq"], 3)
        self.assertEqual(res3["action"], "stop")
        self.assertTrue(res3["stopped"])
        self.assertFalse(res3["started"])
        self.assertEqual(self.stop_calls, 1)

    def test_voice_audio_fallback_and_page_contains_voice_ui_and_qr(self):
        status, raw = self._request(
            "POST", "/api/voice_audio", body=b"RIFF\x00\x00\x00\x00WAVE", content_type="audio/webm"
        )
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertFalse(data["ok"])
        self.assertFalse(data["supported"])
        self.assertIn("HTTPS", data["error"])

        page_status, page_raw = self._request("GET", "/")
        self.assertEqual(page_status, 200)
        html_text = page_raw.decode("utf-8")
        self.assertIn('id="micBtn"', html_text)
        self.assertIn('id="voiceLang"', html_text)
        self.assertIn('id="voiceAutoStart"', html_text)
        self.assertIn('id="phoneBox"', html_text)
        self.assertIn("<svg ", html_text)
        self.assertIn(f"https://192.168.1.99:{self.port}", html_text)

    def test_ui_settings_two_way_sync_pc_and_phone(self):
        # Initial state via GET /api/ui_settings (defaults to en-US on load)
        st, raw = self._request("GET", "/api/ui_settings")
        self.assertEqual(st, 200)
        init = json.loads(raw.decode("utf-8"))
        self.assertEqual(init["ui_seq"], 0)
        self.assertEqual(init["voice_lang"], "en-US")
        self.assertFalse(init["voice_auto_start"])
        self.assertEqual(init["drive_history"], 8)

        # Phone switches language to vi-VN -> ui_seq becomes 1, visible in /api/status
        st, raw = self._request(
            "POST",
            "/api/ui_settings",
            {"voice_lang": "vi-VN", "source": "phone"},
            origin=f"https://192.168.1.99:{self.port}",
        )
        self.assertEqual(st, 200)
        u1 = json.loads(raw.decode("utf-8"))
        self.assertEqual(u1["ui_seq"], 1)
        self.assertEqual(u1["voice_lang"], "vi-VN")
        self.assertEqual(u1["updated_by"], "phone")

        st, status_raw = self._request("GET", "/api/status")
        self.assertEqual(st, 200)
        status_data = json.loads(status_raw.decode("utf-8"))
        self.assertEqual(status_data["ui_settings"]["ui_seq"], 1)
        self.assertEqual(status_data["ui_settings"]["voice_lang"], "vi-VN")

        # No-op update does not increment ui_seq
        st, raw = self._request("POST", "/api/ui_settings", {"voice_lang": "vi-VN", "source": "pc"})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw.decode("utf-8"))["ui_seq"], 1)

        # PC switches back to en-US + voice_auto_start=True + drive_history=4 -> ui_seq becomes 2
        st, raw = self._request(
            "POST",
            "/api/ui_settings",
            {"voice_lang": "en-US", "voice_auto_start": True, "drive_history": 4, "source": "pc"},
        )
        self.assertEqual(st, 200)
        u2 = json.loads(raw.decode("utf-8"))
        self.assertEqual(u2["ui_seq"], 2)
        self.assertEqual(u2["voice_lang"], "en-US")
        self.assertTrue(u2["voice_auto_start"])
        self.assertEqual(u2["drive_history"], 4)
        self.assertEqual(u2["updated_by"], "pc")

        # Phone reads GET /api/ui_settings and sees PC's changes
        st, raw = self._request("GET", "/api/ui_settings")
        self.assertEqual(st, 200)
        phone_seen = json.loads(raw.decode("utf-8"))
        self.assertEqual(phone_seen["voice_lang"], "en-US")
        self.assertTrue(phone_seen["voice_auto_start"])
        self.assertEqual(phone_seen["drive_history"], 4)

        # Validation rejects invalid lang or history
        st_bad_lang, _ = self._request("POST", "/api/ui_settings", {"voice_lang": "fr-FR", "source": "pc"})
        self.assertEqual(st_bad_lang, 409)
        st_bad_hist, _ = self._request("POST", "/api/ui_settings", {"drive_history": 6, "source": "pc"})
        self.assertEqual(st_bad_hist, 409)

        # voice_command with changed lang/auto_start auto-syncs ui_settings
        st, _ = self._request(
            "POST",
            "/api/voice_command",
            {"transcript": "đi tới cái ghế nhựa màu xanh", "lang": "vi-VN", "auto_start": False, "source": "phone"},
        )
        self.assertEqual(st, 200)
        synced = self.controller.get_ui_settings()
        self.assertEqual(synced["ui_seq"], 3)
        self.assertEqual(synced["voice_lang"], "vi-VN")
        self.assertFalse(synced["voice_auto_start"])
        self.assertEqual(synced["updated_by"], "phone")

    def test_page_zero_emoji_svg_icons_and_phone_remote_view(self):
        # Also test with https_enabled=False so https_warn is rendered and checked for zero emoji
        control_web.SERVER_INFO["https_enabled"] = False
        st, raw = self._request("GET", "/?view=phone")
        self.assertEqual(st, 200)
        html_text = raw.decode("utf-8")
        for forbidden in ("🎙️", "🎙", "📱", "⚠️", "⚠", "fonts.googleapis.com", "cdn.jsdelivr.net", "unpkg.com"):
            self.assertNotIn(forbidden, html_text)
        self.assertIn("phone-remote", html_text)
        self.assertIn('id="phoneMicBtn"', html_text)
        self.assertIn("urlParams.get('view')==='phone'", html_text)
        self.assertIn('stroke="currentColor"', html_text)
        # PC bar Final English UI labels
        for pc_label in (
            "LightNav VLA Control",
            "AI Standby",
            "Phone Mic (LAN)",
            "Log Details",
            "Mic",
            "Ready",
            ">VI<",
            ">EN<",
            "Auto-Run",
            "8 frames",
            "Start Camera/AI",
            "Start Robot",
            "Stop Robot",
            "Pause AI",
            "Reset Run",
            "Export Log",
            "Download ZIP",
        ):
            self.assertIn(pc_label, html_text)
        # Phone remote Final English UI labels
        for phone_label in (
            "LightNav Voice Remote",
            "Connected",
            "Auto-Run",
            "Tap to Speak",
            "Listening...",
            "Status: ",
            "Emergency Stop",
            "LAST HEARD",
            "PC PROMPT",
            "Ready for voice command.",
        ):
            self.assertIn(phone_label, html_text)
        # Default voice language on load is English (en-US), zero MutationObserver, synchronous normalizeEn
        self.assertIn('<option value="en-US" selected>en-US</option>', html_text)
        self.assertIn("function normalizeEn(", html_text)
        self.assertIn("function setText(", html_text)
        self.assertNotIn("MutationObserver", html_text)

    def test_install_view_obsidian_english_patch_and_idempotency(self):
        sample_html = (
            '<!doctype html><html><head><meta name="ui-token" content="tok123">'
            '<title>LightNav — mũi tên liên tục</title></head><body>'
            '<header><h1>LightNav — mũi tên liên tục</h1></header>'
            '<div class="controls"></div>'
            '<main><section id="observation"><h2>1. Camera trực tiếp</h2><img id="live"></section>'
            '<section><h2>2. Hidden</h2></section>'
            '<section class="graph"><h2>3. Hướng và đường dự đoán</h2>'
            '<p>Đọc đơn giản: mũi tên chỉ hướng đi tiếp theo.</p></section></main>'
            '</body></html>'
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            idx = Path(tmpdir) / "index.html"
            idx.write_text(sample_html, encoding="utf-8")
            install_view.install(idx)
            patched1 = idx.read_text(encoding="utf-8")
            backup = idx.with_name("index.before_waypoint_control.html")
            self.assertTrue(backup.is_file())
            self.assertEqual(backup.read_text(encoding="utf-8"), sample_html)

            # Preserves required markers and ui-token
            for required in ('name="ui-token" content="tok123"', 'id="observation"', 'id="live"', 'class="controls"'):
                self.assertIn(required, patched1)

            # Dark Obsidian styling + Final English observer strings + inline SVG + zero CDN/emoji
            for expected in (
                "#060714",
                "backdrop-filter: blur(14px)",
                "Real-Time VLA Navigation Monitor",
                "ONBOARD MONOCULAR RGB \\u00b7 LIGHTNAV-0 SE(2) TELEMETRY",
                "OBSERVER MODE \\u00b7 STANDBY",
                "ACTIVE NAVIGATION",
                "Live Monocular Camera",
                "Predicted Heading & SE(2) Trajectory",
                "Live stream from Raspberry Pi (10 FPS target)",
                "FORWARD",
                "Left (+)",
                "Right (\\u2212)",
                "Initial Waypoint Heading:",
                "LIGHTNAV SE(2) TRAJECTORY \\u00b7 METERS",
                "+ Forward",
                "+ Left",
                "Rear \\u2212",
                "Right \\u2212",
                "Robot origin (white dot) \\u00b7 Ego-centric frame",
                "Session Telemetry",
                "Recording session directory:",
                "Flag Event",
                "max-width: min(1480px, 96%)",
                "margin-left: auto !important",
                "shrinkCanvasFont",
                "LightNav-0 VLA Navigation Console \\u00b7 Dual-Rate Host Telemetry",
                "LightNav active \\u2014 smoothed heading vector",
                "function normalizeEn(",
                "HIDE_HELPER_RE",
                "HIDE_GAUGE_SUB_RE",
                '<svg class="vla-ico"',
            ):
                self.assertIn(expected, patched1)
            for forbidden in (
                "fonts.googleapis.com",
                "cdn.jsdelivr.net",
                "unpkg.com",
                "MutationObserver",
                "setInterval(",
                "setTimeout(",
                "🎙",
                "📱",
                "⚠",
            ):
                self.assertNotIn(forbidden, patched1)

            # Running install() a second time is strictly idempotent
            install_view.install(idx)
            patched2 = idx.read_text(encoding="utf-8")
            self.assertEqual(patched1, patched2)


class TestNetworkCertAndQRHelpers(unittest.TestCase):
    def test_detect_lan_ip_valid_and_offline_fallback(self):
        ip = control_web._detect_lan_ip()
        # Must be a valid IPv4 address
        parsed = ipaddress.ip_address(ip)
        self.assertEqual(parsed.version, 4)

        # Offline fallback returns 127.0.0.1 without raising
        with mock.patch("socket.socket", side_effect=OSError("no network")), \
             mock.patch("socket.gethostbyname", side_effect=OSError("no host")):
            self.assertEqual(control_web._detect_lan_ip(), "127.0.0.1")

    def test_detect_lan_ip_prefers_real_lan_over_cloudflare_warp(self):
        class FakeWarpSocket:
            def settimeout(self, _t):
                pass

            def connect(self, _target):
                pass

            def getsockname(self):
                return ("172.16.0.2", 54321)

            def close(self):
                pass

        fake_addrinfo = [
            (2, 1, 0, "", ("172.16.0.2", 0)),
            (2, 1, 0, "", ("169.254.10.20", 0)),
            (2, 1, 0, "", ("192.168.1.88", 0)),
        ]
        with mock.patch("socket.socket", return_value=FakeWarpSocket()), \
             mock.patch("socket.getaddrinfo", return_value=fake_addrinfo):
            self.assertEqual(control_web._detect_lan_ip(), "192.168.1.88")

    def test_ensure_self_signed_cert_graceful_fallback_when_tools_missing(self):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "cryptography" or name.startswith("cryptography."):
                raise ImportError("simulated missing cryptography")
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch("builtins.__import__", side_effect=fake_import), \
                 mock.patch.object(control_web, "_find_openssl_cli", return_value=None):
                result = control_web._ensure_self_signed_cert(Path(tmpdir), "192.168.1.50")
                self.assertIsNone(result)

    def test_generate_qr_svg_returns_valid_inline_svg(self):
        svg = control_web._generate_qr_svg("https://192.168.1.50:8877")
        self.assertTrue(svg.startswith("<svg "))
        self.assertTrue(svg.endswith("</svg>"))
        self.assertIn("http://www.w3.org/2000/svg", svg)
        self.assertIn("viewBox=", svg)
        self.assertIn("<path ", svg)


if __name__ == "__main__":
    unittest.main()
