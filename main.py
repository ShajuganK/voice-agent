"""JARVIZ HUD — Mark-LVIII's interface on top of jarviz's LiveKit voice agent.

    python main.py                 start the HUD (and the agent worker with it)
    python main.py --external      HUD only; the agent runs somewhere else
    python main.py --check         print what is configured, then exit
    python main.py --download-models   fetch the agent's model files, then exit

How the two halves meet
-----------------------
* ``agent/``  is jarviz, unchanged in method: a LiveKit ``AgentSession`` with a
  Gemini realtime model, turn detection, adaptive interruption, background
  voice cancellation, web search and a controllable browser.
* ``gui/`` + ``ui.py`` are Mark-LVIII's HUD: avatar, log, panels, settings.
* ``voice/client.py`` joins the same LiveKit room as the user and connects the
  two — microphone and speakers one way, transcripts, state, lip-sync and the
  agent's browser view the other.
"""

from __future__ import annotations

# ── Console must survive non-UTF-8 code pages (from Mark-LVIII) ──────────────
# Status lines carry symbols; on a legacy Windows console the active code page
# can't print them and a UnicodeEncodeError would end the app at start-up.
import sys as _sys

for _stream in ("stdout", "stderr"):
    try:
        _s = getattr(_sys, _stream, None)
        if _s is not None and hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass  # pythonw / redirected pipes — never fatal

import argparse
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voice import settings

settings.load_env()

# The audio mixer warns every 100 ms while the agent is silent ("stream timeout,
# ignoring"). It is harmless and would bury everything else in the console.
logging.getLogger("livekit").setLevel(logging.ERROR)
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s: %(message)s")


def _embedded(args: argparse.Namespace) -> bool:
    if args.external:
        return False
    return os.getenv("AGENT_MODE", "embedded").strip().lower() != "external"


def _check(embedded: bool) -> int:
    """Say what is set up. Never prints a secret."""
    flags = settings.saved_flags()
    print("JARVIZ HUD — configuration")
    for key, ok in flags.items():
        need = key in settings.LIVEKIT_KEYS or embedded
        mark = "ok     " if ok else ("MISSING" if need else "not set")
        print(f"  {key:<20} {mark}")
    url = settings.get("LIVEKIT_URL")
    if url:
        print(f"  LiveKit host         {url.split('://')[-1].split('/')[0]}")
    print(
        f"  agent mode           {'embedded (HUD starts the worker)' if embedded else 'external'}"
    )
    print(f"  .env.local           {'found' if settings.ENV_FILE.exists() else 'not found'}")
    missing = (
        settings.missing_for_agent()
        if embedded
        else [k for k in settings.LIVEKIT_KEYS if not settings.get(k)]
    )
    if missing:
        print("\nStill needed:", ", ".join(missing))
        print("Copy .env.example to .env.local and fill it in, or start the HUD and use")
        print("SETUP → LIVEKIT & GEMINI KEYS.")
        return 1
    print("\nReady.")
    return 0


def _download_models() -> int:
    from voice.agent_process import AGENT_SCRIPT

    print("Downloading the agent's model files (first run only)…")
    return subprocess.call([sys.executable, str(AGENT_SCRIPT), "download-files"], cwd=str(ROOT))


def _resolve_devices():
    """The mic and speaker picked in SETUP → AUDIO DEVICES, as sounddevice indices."""
    try:
        from core import audio_devices
        from memory.config_manager import get_input_device, get_output_device

        audio_devices.configure(48000, 48000)  # LiveKit's MediaDevices default rate
        return (
            audio_devices.resolve(get_input_device(), "input"),
            audio_devices.resolve(get_output_device(), "output"),
        )
    except Exception:
        return None, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="main.py", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--external",
        action="store_true",
        help="don't start the agent worker; connect to one already running",
    )
    parser.add_argument("--check", action="store_true", help="print configuration status and exit")
    parser.add_argument(
        "--download-models", action="store_true", help="download the agent's model files and exit"
    )
    args = parser.parse_args(argv)
    embedded = _embedded(args)

    if args.check:
        return _check(embedded)
    if args.download_models:
        return _download_models()

    # Qt and the rest are imported only now, so --check works without a display.
    from memory.config_manager import get_voice
    from ui import JarvisUI
    from voice.agent_process import AgentWorker
    from voice.client import VoiceClient

    ui = JarvisUI("face.png")

    worker: AgentWorker | None = None
    if embedded:
        worker = AgentWorker(
            on_error=lambda line: ui.write_log(f"ERR: agent — {line}"),
            on_exit=lambda code: ui.write_log(
                f"ERR: The agent worker stopped (exit code {code}). See logs/agent.log."
            ),
        )

    client = VoiceClient(
        ui,
        voice=get_voice,
        devices=_resolve_devices,
        wait_for_agent=(lambda: worker.wait_ready(30.0)) if worker else None,
    )

    # ── the HUD's controls → the voice client ────────────────────────────────
    ui.on_text_command = client.send_text
    ui.on_interrupt = client.interrupt
    ui.on_mute_change = client.on_mute_changed
    ui.on_push_to_talk = client.set_push_to_talk
    ui.ptt_hold = client.push_to_talk_hold
    ui.on_voice_change = lambda: client.reconnect("voice changed")
    ui.on_audio_device_change = lambda: client.reconnect("audio device changed")

    # ── Mark-LVIII's tools, memory, routines, plugins, dashboard ─────────────
    # They run here, in the HUD process, and the agent reaches them over RPC.
    host = None
    try:
        from memory.config_manager import get_brief_enabled
        from voice.mark_host import MarkHost

        def quit_app() -> None:
            # "shut down" by voice: leave through the same door as closing the window
            from PyQt6.QtCore import QTimer
            from PyQt6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                QTimer.singleShot(0, app.quit)

        host = MarkHost(ui, client, on_shutdown=quit_app)
        # With the morning brief on, the briefing is the greeting; otherwise the
        # agent greets by itself. A later session in the same run (voice change)
        # always gets the agent's own greeting, because the briefing runs once.
        client.greet = lambda: (not get_brief_enabled()) or client.sessions_started > 1
        host.start()
    except Exception as exc:  # the voice assistant must still come up
        logging.getLogger("main").exception("Mark-LVIII features unavailable")
        ui.write_log(f"ERR: Mark-LVIII features are unavailable — {exc}")

    state = {"client_started": False}
    lock = threading.Lock()

    def start_backend() -> None:
        """(Re)start the worker if we own it, then (re)connect the client.
        Safe to call again after the keys change."""
        with lock:
            settings.load_env()
            if worker is not None:
                missing = settings.missing_for_agent()
                if missing:
                    ui.write_log(
                        f"ERR: Still needed: {', '.join(missing)} — open SETUP → LIVEKIT & GEMINI KEYS."
                    )
                    return
                worker.stop()
                worker.ensure_models(
                    on_start=lambda: ui.write_log(
                        "SYS: Downloading the voice models — first run only, this can take a few minutes…"
                    )
                )
                worker.start()
            if state["client_started"]:
                client.reconnect("keys updated")
            else:
                state["client_started"] = True
                client.start()

    ui.on_setup_saved = start_backend

    if settings.livekit_configured():
        threading.Thread(target=start_backend, daemon=True, name="backend-start").start()
    # else: the HUD is showing its setup panel; saving it calls start_backend().

    try:
        ui.root.mainloop()
    except KeyboardInterrupt:
        pass

    # The window is closed: stop the client, then the worker, then leave. The
    # exit is forced because a worker thread parked in audio I/O would otherwise
    # keep the process alive after the window is gone.
    try:
        if host is not None:
            host.stop()  # saves the session summary, stops routines and tasks
    finally:
        try:
            client.stop()
        finally:
            if worker is not None:
                worker.stop()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
