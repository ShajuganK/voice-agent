"""Headless smoke test of the HUD (Qt 'offscreen' platform). Skipped without PyQt6."""

import os
import time

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

W, H = 320, 180
FRAME = bytes([255, 0, 0, 255]) * (W * H)


@pytest.fixture(scope="module")
def hud():
    mp = pytest.MonkeyPatch()
    for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "GOOGLE_API_KEY"):
        mp.delenv(k, raising=False)
    # never read the developer's real .env.local during tests
    from voice import settings

    mp.setattr(settings, "ENV_FILE", settings.ROOT / "tests" / "_no_such_env", raising=False)

    from PyQt6.QtWidgets import QApplication

    from ui import JarvisUI

    ui = JarvisUI("face.png")
    app = QApplication.instance()

    def pump(sec=0.3):
        end = time.time() + sec
        while time.time() < end:
            app.processEvents()
            time.sleep(0.01)

    pump(1.0)
    yield ui, ui._win, pump
    mp.undo()


def test_setup_panel_appears_without_keys_and_validates(hud):
    ui, win, pump = hud
    assert win._ready is False
    ov = win._overlay
    assert type(ov).__name__ == "SetupOverlay"
    ov._submit()
    assert "LIVEKIT URL" in ov._msg.text().upper()
    ov._inputs["LIVEKIT_URL"].setText("https://demo.livekit.cloud")
    ov._inputs["LIVEKIT_API_KEY"].setText("APIkey123")
    ov._inputs["LIVEKIT_API_SECRET"].setText("secretvalue")
    got = {}
    ov.done.disconnect()
    ov.done.connect(got.update)
    ov._submit()
    assert got["LIVEKIT_URL"] == "wss://demo.livekit.cloud"  # https:// -> wss://
    assert got["LIVEKIT_API_KEY"] == "APIkey123"


def test_mute_toggle_reaches_the_hook(hud):
    ui, win, pump = hud
    seen = []
    ui.on_mute_change = seen.append
    win._toggle_mute()
    pump(0.1)
    win._toggle_mute()
    pump(0.1)
    assert seen == [True, False]


def test_agent_browser_frames_show_in_the_camera_pane_and_can_be_closed_and_reopened(hud):
    ui, win, pump = hud
    ui.set_browser_available(True)
    pump(0.1)
    ui.push_browser_frame(W, H, FRAME)
    pump(0.3)
    assert win._live_source == "browser"
    assert win._hud_cam_stack.currentIndex() == 1
    assert win._cam_title.text().endswith("AGENT BROWSER")
    pm = win._cam_live_lbl.pixmap()
    assert pm is not None and not pm.isNull()

    win._close_live_view()
    pump(0.1)
    assert win._browser_wanted is False
    ui.push_browser_frame(W, H, FRAME)
    pump(0.2)
    assert win._hud_cam_stack.currentIndex() == 0  # dropped while closed

    win._toggle_browser_view()
    pump(0.1)  # F6
    ui.push_browser_frame(W, H, FRAME)
    pump(0.3)
    assert win._hud_cam_stack.currentIndex() == 1

    ui.set_browser_available(False)
    pump(0.2)
    assert win._hud_cam_stack.currentIndex() == 0  # agent closed its browser


def test_garbage_frames_and_state_updates_do_not_crash(hud):
    ui, win, pump = hud
    ui.push_browser_frame(10, 10, b"short")
    pump(0.1)
    ui.push_browser_frame(0, 0, b"")
    pump(0.1)
    ui.set_state("THINKING")
    ui.set_audio_level(0.5)
    ui.write_log("You: hello")
    ui.write_log("JARVIS: good morning")
    pump(0.2)
    ui.push_visemes([(0.5, 0.6, 0.1)] * 10, 0.02, time.time() + 0.1)
    pump(0.2)
