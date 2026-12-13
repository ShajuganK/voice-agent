"""voice/client.py — the HUD as a LiveKit participant.

This is the piece that replaces Mark-LVIII's own Gemini Live engine. The voice
*method* is jarviz's: a LiveKit room with the user in it and an ``AgentSession``
(see ``agent/agent.py``) doing the listening, thinking and speaking. This module
is the user's side of that room, wired to the HUD:

    microphone ──► (echo-cancelled) ──► LiveKit room ──► agent
    speakers   ◄── agent's voice   ◄── LiveKit room ◄── agent
    HUD log    ◄── transcripts     ◄── "lk.transcription" text streams
    HUD state  ◄── "lk.agent.state" participant attribute
    avatar     ◄── lip-sync + level computed from the agent's voice
    centre pane◄── the agent's browser, a screen-share video track

It runs its own asyncio loop on a background thread, because the Qt event loop
owns the main thread. Every method the HUD calls is thread-safe.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable

import numpy as np
from livekit import rtc

from voice import protocol, settings
from voice.audio_analysis import (
    VISEME_HOP_SECONDS,
    VISEME_RATE,
    pcm_level,
    pcm_visemes,
)

log = logging.getLogger("voice.client")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


# How long to wait for the agent to join before concluding no worker took the job.
JOIN_TIMEOUT = _env_float("HUD_AGENT_JOIN_TIMEOUT", 30.0)
# Pause before trying again after that (a fresh room means a fresh job request).
NO_AGENT_RETRY_DELAY = 5.0
# The mouth is scheduled for "when this audio will be heard"; the player buffers
# about 100 ms, plus the audio device. Tune if the lips lead or lag the voice.
LIPSYNC_LEAD = _env_float("HUD_LIPSYNC_LEAD_MS", 150.0) / 1000.0
BROWSER_FPS = max(0.5, _env_float("HUD_BROWSER_FPS", 6.0))
_VISEME_BATCH = int(VISEME_RATE * 0.2)  # analyse the agent's voice in 200 ms slices


class _Restart(Exception):
    """Raised inside a session to leave it and start a fresh one."""

    def __init__(self, reason: str, delay: float = 0.0) -> None:
        super().__init__(reason)
        self.reason, self.delay = reason, delay


class VoiceClient:
    """Connects the HUD (``ui``) to the jarviz agent over LiveKit.

    ``ui``       the ``JarvisUI`` object.
    ``voice``    () -> str    the Gemini voice name to ask the agent for.
    ``devices``  () -> (input_index | None, output_index | None).
    ``wait_for_agent``  optional () -> bool called before each connect, e.g. to
                 wait until the embedded worker has registered.
    """

    def __init__(
        self,
        ui,
        *,
        voice: Callable[[], str] = lambda: "Enceladus",
        devices: Callable[[], tuple[int | None, int | None]] = lambda: (None, None),
        wait_for_agent: Callable[[], bool] | None = None,
    ) -> None:
        self.ui = ui
        self._voice = voice
        self._devices = devices
        self._wait_for_agent = wait_for_agent

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()
        self._restart: asyncio.Event | None = None
        self._restart_reason = ""

        # live-session state (only touched on the loop thread, except the flags)
        self._room: rtc.Room | None = None
        self._identity = ""
        self._agent_identity: str | None = None
        self._mic_track: rtc.LocalAudioTrack | None = None
        self._last_state = ""
        self._agent_state = ""
        self._mic_level_until = 0.0
        self._last_mic_push = 0.0

        self._user_once = protocol.FinalOnce()

        # ── hooks for the Mark-LVIII features (voice/mark_host.py) ───────────
        # sync callables the *agent* may invoke over RPC, by method name; they run
        # in a worker thread and return a str.
        self.rpc_handlers: dict[str, Callable[[str], str]] = {}
        self.on_agent_ready: Callable[[], None] | None = None  # agent is up and listening
        self.greet: Callable[[], bool] = lambda: True  # should the agent greet by itself?
        self.sessions_started = 0
        self._ready_fired = False
        self.on_turn: Callable[[str, str], None] | None = None  # ("user"|"assistant", text)
        self.mic_blocked: Callable[[], bool] = lambda: False  # e.g. Face Lock holds input
        self._last_user_speech = time.monotonic()

        # push-to-talk
        self._ptt_enabled = False
        self._ptt_held = False

    # ═════════════════════════════════════════════════════════════════ lifecycle
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._thread_main, daemon=True, name="voice-client")
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        loop = self._loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(self._request_restart, "shutdown")
        if self._thread:
            self._thread.join(timeout)

    def reconnect(self, reason: str = "settings changed") -> None:
        """Leave the room and join a fresh one (new agent job, same HUD)."""
        loop = self._loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(self._request_restart, reason)

    def _request_restart(self, reason: str) -> None:
        self._restart_reason = reason
        if self._restart is not None:
            self._restart.set()

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run_forever())
        except Exception:
            log.exception("voice client crashed")
            self.ui.write_log("ERR: Voice client stopped unexpectedly — see the console.")

    async def _run_forever(self) -> None:
        self._loop = asyncio.get_running_loop()
        failures = 0
        while not self._stop.is_set():
            self._restart = asyncio.Event()
            try:
                if self._wait_for_agent is not None:
                    ok = await asyncio.to_thread(self._wait_for_agent)
                    if not ok:
                        self.ui.write_log("SYS: Agent worker is not ready yet — connecting anyway.")
                await self._session()
                failures = 0
            except _Restart as r:
                if r.reason == "shutdown" or self._stop.is_set():
                    break
                self.ui.write_log(f"SYS: Reconnecting — {r.reason}.")
                failures = 0
                await self._sleep(r.delay)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                wait = min(30.0, 3.0 * failures)
                log.exception("session failed")
                self.ui.set_state("INITIALISING")
                self.ui.write_log(
                    f"ERR: Voice session failed — {_short(exc)}. Retrying in {wait:.0f}s."
                )
                await self._sleep(wait)
        self.ui.write_log("SYS: Voice client stopped.")

    async def _sleep(self, seconds: float) -> None:
        """Sleep, but wake early (within 0.1 s) if the app is shutting down."""
        end = time.monotonic() + max(0.0, seconds)
        while not self._stop.is_set():
            left = end - time.monotonic()
            if left <= 0:
                return
            await asyncio.sleep(min(0.1, left))

    # ═════════════════════════════════════════════════════════════════ a session
    async def _session(self) -> None:
        url = settings.normalize_url(settings.get("LIVEKIT_URL"))
        room_name, identity = settings.new_room_name(), settings.new_identity()
        self._identity = identity
        self._agent_identity = None
        self._agent_state = ""
        self._ready_fired = False
        self.sessions_started += 1

        token = settings.mint_token(
            identity=identity,
            room=room_name,
            metadata={"voice": self._voice(), "client": "jarviz-hud", "greet": bool(self.greet())},
        )

        room = rtc.Room(loop=asyncio.get_running_loop())
        self._room = room
        gone = asyncio.Event()
        agent_joined = asyncio.Event()
        tasks: set[asyncio.Task] = set()
        player = capture = None
        audio_tasks: dict[str, asyncio.Task] = {}

        def spawn(coro) -> asyncio.Task:
            t = asyncio.ensure_future(coro)
            tasks.add(t)
            t.add_done_callback(tasks.discard)
            return t

        # ── room events ──────────────────────────────────────────────────────
        def is_agent(p: rtc.Participant) -> bool:
            return p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT

        def adopt_agent(p: rtc.Participant) -> None:
            if self._agent_identity is None and is_agent(p):
                self._agent_identity = p.identity
                agent_joined.set()
                self.ui.write_log("SYS: Agent connected.")
                st = p.attributes.get(protocol.ATTR_AGENT_STATE)
                if st:
                    self._on_agent_state(st)

        @room.on("participant_connected")
        def _(p: rtc.RemoteParticipant) -> None:
            adopt_agent(p)

        @room.on("participant_disconnected")
        def _(p: rtc.RemoteParticipant) -> None:
            if p.identity == self._agent_identity:
                self._agent_identity = None
                self.ui.write_log("SYS: The agent left the room.")
                self.ui.set_browser_available(False)
                self._request_restart("agent left")

        @room.on("participant_attributes_changed")
        def _(changed: dict, p: rtc.Participant) -> None:
            if is_agent(p) and protocol.ATTR_AGENT_STATE in changed:
                self._on_agent_state(changed[protocol.ATTR_AGENT_STATE])

        @room.on("track_subscribed")
        def _(track: rtc.Track, pub: rtc.RemoteTrackPublication, p: rtc.RemoteParticipant) -> None:
            if not is_agent(p):
                return
            if track.kind == rtc.TrackKind.KIND_AUDIO and player is not None:
                spawn(self._add_agent_audio(player, track, audio_tasks, spawn))
            elif track.kind == rtc.TrackKind.KIND_VIDEO:
                spawn(self._pump_browser(track))

        @room.on("track_unsubscribed")
        def _(track: rtc.Track, pub: rtc.RemoteTrackPublication, p: rtc.RemoteParticipant) -> None:
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                t = audio_tasks.pop(track.sid, None)
                if t:
                    t.cancel()
                if player is not None:
                    spawn(player.remove_track(track))
            elif track.kind == rtc.TrackKind.KIND_VIDEO:
                self.ui.set_browser_available(False)

        @room.on("disconnected")
        def _(reason) -> None:
            gone.set()

        room.register_text_stream_handler(
            protocol.TOPIC_TRANSCRIPTION,
            lambda reader, sender: spawn(self._read_transcription(reader, sender)),
        )

        # ── audio first, then the network ────────────────────────────────────
        # Devices open before connecting so the player already exists when the
        # agent's first audio track is subscribed — nothing can arrive early.
        self.ui.set_state("INITIALISING")
        try:
            in_idx, out_idx = self._devices()
            md = rtc.MediaDevices(loop=asyncio.get_running_loop())
            try:
                capture = md.open_input(input_device=in_idx)
                player = md.open_output(output_device=out_idx)
                await player.start()
            except Exception as exc:  # no mic, device busy, wrong rate…
                raise RuntimeError(
                    f"audio device unavailable ({_short(exc)}). "
                    "Pick another in SETUP → AUDIO DEVICES."
                ) from exc
            self._meter_mic(capture.source)

            self.ui.write_log("SYS: Connecting to LiveKit…")
            await room.connect(url, token, rtc.RoomOptions(auto_subscribe=True))
            self._register_rpc(room)

            self._mic_track = rtc.LocalAudioTrack.create_audio_track("microphone", capture.source)
            await room.local_participant.publish_track(
                self._mic_track,
                rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
            )
            self._apply_mute()

            # An agent that was already in the room when we arrived has no
            # participant_connected event; adopt it. (Its tracks still reach us
            # through track_subscribed, because the handlers are registered.)
            for p in room.remote_participants.values():
                adopt_agent(p)

            # ── wait for the agent worker to pick the job up ───────────────────
            try:
                await asyncio.wait_for(agent_joined.wait(), JOIN_TIMEOUT)
            except asyncio.TimeoutError:
                raise _Restart(
                    "no agent joined — is the worker running and the LiveKit "
                    "credentials right? (see logs/agent.log)",
                    delay=NO_AGENT_RETRY_DELAY,
                ) from None

            # ── run until the room drops or somebody asks for a new one ────────
            waiters = [
                asyncio.ensure_future(gone.wait()),
                asyncio.ensure_future(self._restart.wait()),  # type: ignore[union-attr]
            ]
            done, pending = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            for w in pending:
                w.cancel()
            if self._restart.is_set():  # type: ignore[union-attr]
                raise _Restart(self._restart_reason or "restart")
            raise _Restart("connection to LiveKit closed", delay=2.0)
        finally:
            await self._teardown(room, capture, player, tasks, audio_tasks)

    async def _teardown(self, room, capture, player, tasks, audio_tasks) -> None:
        self.ui.set_audio_level(0.0)
        self.ui.set_browser_available(False)
        for t in list(tasks) + list(audio_tasks.values()):
            t.cancel()
        for coro in (
            player.aclose() if player else None,
            capture.aclose() if capture else None,
            room.disconnect(),
        ):
            if coro is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(coro, 3.0)
        self._mic_track = None
        self._room = None

    # ═════════════════════════════════════════════════════════════ agent → HUD
    def _on_agent_state(self, state: str) -> None:
        self._agent_state = (state or "").lower()
        self._show_state()
        if self._agent_state != "speaking":
            self.ui.set_audio_level(0.0)
        if self._agent_state in ("listening", "idle") and not self._ready_fired:
            self._ready_fired = True
            if self.on_agent_ready:
                # off the loop: the hook may start routines and do file I/O
                threading.Thread(
                    target=self._run_ready_hook, daemon=True, name="agent-ready"
                ).start()

    def _run_ready_hook(self) -> None:
        try:
            if self.on_agent_ready:
                self.on_agent_ready()
        except Exception:
            log.exception("on_agent_ready hook failed")

    def _show_state(self, force: bool = False) -> None:
        """Put the right state on the HUD chip. ``force`` skips the de-dupe —
        needed after the HUD changed the chip itself (mute / un-mute)."""
        hud = protocol.hud_state(self._agent_state, self._effective_muted())
        if hud and (force or hud != self._last_state):
            self._last_state = hud
            self.ui.set_state(hud)

    async def _read_transcription(self, reader: rtc.TextStreamReader, sender: str) -> None:
        """One text stream == one transcript segment (see protocol.py)."""
        attrs = dict(reader.info.attributes or {})
        segment = attrs.get(protocol.ATTR_SEGMENT_ID, "")
        is_user = sender == self._identity
        try:
            if is_user:
                text = await reader.read_all()
                final = (reader.info.attributes or {}).get(protocol.ATTR_FINAL) == "true"
                if text.strip():
                    self._last_user_speech = time.monotonic()
                if self._user_once.first_final(segment, final) and text.strip():
                    self.ui.write_log(f"You: {text.strip()}")
                    self._notify_turn("user", text.strip())
                return

            chunker = protocol.SentenceChunker()
            name = self.ui.assistant_name
            try:
                async for chunk in reader:
                    for piece in chunker.feed(chunk):
                        self.ui.write_log(f"{name}: {piece}")
                        self._notify_turn("assistant", piece)
            except Exception:  # aborted by an interruption — keep what we got
                log.debug("transcript stream ended abnormally", exc_info=True)
            tail = chunker.flush()
            if tail:
                self.ui.write_log(f"{name}: {tail}")
                self._notify_turn("assistant", tail)
        except Exception:
            log.debug("could not read transcript", exc_info=True)
            with contextlib.suppress(Exception):
                await reader.aclose()

    # ── the agent's voice: playback + lip-sync ───────────────────────────────
    async def _add_agent_audio(self, player, track, audio_tasks, spawn) -> None:
        try:
            await player.add_track(track)
        except ValueError:
            return  # already added
        audio_tasks[track.sid] = spawn(self._analyse_voice(track))

    async def _analyse_voice(self, track: rtc.Track) -> None:
        """Read the agent's voice a second time, only to animate the avatar."""
        stream = rtc.AudioStream(track, sample_rate=VISEME_RATE, num_channels=1)
        pending = np.empty(0, dtype=np.int16)
        cursor = 0.0  # wall-clock time at which the next batch will be heard
        try:
            async for ev in stream:
                pending = np.concatenate([pending, np.frombuffer(ev.frame.data, dtype=np.int16)])
                while pending.size >= _VISEME_BATCH:
                    chunk, pending = pending[:_VISEME_BATCH], pending[_VISEME_BATCH:]
                    now = time.time()
                    start = max(cursor, now + LIPSYNC_LEAD)
                    frames = pcm_visemes(chunk, VISEME_RATE)
                    if frames:
                        self.ui.push_visemes(frames, VISEME_HOP_SECONDS, start)
                    cursor = start + chunk.size / VISEME_RATE
                    if self._agent_state == "speaking":
                        self.ui.set_audio_level(pcm_level(chunk))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("voice analysis stopped", exc_info=True)
        finally:
            with contextlib.suppress(Exception):
                await stream.aclose()

    # ── the agent's browser ──────────────────────────────────────────────────
    async def _pump_browser(self, track: rtc.Track) -> None:
        stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA)
        min_gap, last = 1.0 / BROWSER_FPS, 0.0
        self.ui.set_browser_available(True)
        try:
            async for ev in stream:
                now = time.monotonic()
                if now - last < min_gap:
                    continue
                last = now
                f = ev.frame
                self.ui.push_browser_frame(f.width, f.height, bytes(f.data))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("browser view stopped", exc_info=True)
        finally:
            self.ui.set_browser_available(False)
            with contextlib.suppress(Exception):
                await stream.aclose()

    # ═════════════════════════════════════════════════════════════ mic handling
    def _meter_mic(self, source: rtc.AudioSource) -> None:
        """Wrap ``capture_frame`` so every mic frame also feeds the waveform."""
        original = source.capture_frame

        async def metered(frame: rtc.AudioFrame) -> None:
            now = time.monotonic()
            if now - self._last_mic_push >= 0.033 and self._agent_state != "speaking":
                self._last_mic_push = now
                if self._effective_muted():
                    self.ui.set_audio_level(0.0)
                else:
                    self.ui.set_audio_level(pcm_level(np.frombuffer(frame.data, dtype=np.int16)))
            await original(frame)

        source.capture_frame = metered  # type: ignore[method-assign]

    def _effective_muted(self) -> bool:
        return (
            bool(self.ui.muted)
            or (self._ptt_enabled and not self._ptt_held)
            or bool(self.mic_blocked())
        )

    def _apply_mute(self) -> None:
        track = self._mic_track
        if track is None:
            return
        try:
            track.mute() if self._effective_muted() else track.unmute()
        except Exception:
            log.debug("mute failed", exc_info=True)

    # ═════════════════════════════════════════════════ calls made by the HUD
    # (any thread)
    def on_mute_changed(self, muted: bool) -> None:
        def go() -> None:
            self._apply_mute()
            # The HUD set its own chip (MUTED / LISTENING) a moment ago; restore
            # what the agent is really doing, e.g. THINKING after an un-mute.
            if self._agent_state:
                self._show_state(force=True)

        self._call(go)

    def set_push_to_talk(self, enabled: bool) -> str:
        """Returns the shortcut scope the HUD should use ('windowed')."""
        self._ptt_enabled = bool(enabled)
        self._ptt_held = False
        self._call(self._refresh_mic)
        return "windowed"

    def push_to_talk_hold(self, held: bool) -> None:
        self._ptt_held = bool(held)
        self._call(self._refresh_mic)

    def _refresh_mic(self) -> None:
        self._apply_mute()
        if self._agent_state:
            self._show_state(force=True)

    def send_text(self, text: str) -> None:
        """A typed message to the agent (the HUD has already logged it)."""
        text = (text or "").strip()
        room, agent = self._room, self._agent_identity
        if not text or room is None or agent is None:
            self.ui.write_log("SYS: Not connected to the agent yet.")
            return

        async def go() -> None:
            await room.local_participant.send_text(
                text, topic=protocol.TOPIC_CHAT, destination_identities=[agent]
            )

        self._submit(go(), "could not send your message")

    def interrupt(self) -> None:
        """Stop the assistant mid-sentence (ESC / the HUD's interrupt button)."""
        room, agent = self._room, self._agent_identity
        if room is None or agent is None:
            return

        async def go() -> None:
            await room.local_participant.perform_rpc(
                destination_identity=agent,
                method=protocol.RPC_INTERRUPT,
                payload="",
                response_timeout=4.0,
            )
            self.ui.write_log("SYS: Interrupted — listening...")

        self._submit(go(), "interrupt failed")

    def refresh_mic(self) -> None:
        """Re-apply the mute state (e.g. after Face Lock lets go of the input)."""
        self._call(self._refresh_mic)

    @property
    def agent_connected(self) -> bool:
        return self._agent_identity is not None

    def ready_to_speak(self) -> bool:
        """True when a background feature may start talking: the agent is there,
        idle or listening, and the user is not being listened to mid-sentence."""
        return self._agent_identity is not None and self._agent_state in ("listening", "idle")

    def seconds_since_user_speech(self) -> float:
        return time.monotonic() - self._last_user_speech

    def say(self, instruction: str) -> None:
        """Ask the agent to speak, phrased by the model from ``instruction``
        (reminders, the briefing, alerts). Thread-safe; silently dropped when the
        agent is not connected."""
        room, agent = self._room, self._agent_identity
        if not (instruction or "").strip() or room is None or agent is None:
            return

        async def go() -> None:
            end = time.monotonic() + 15.0
            while True:
                try:
                    await room.local_participant.perform_rpc(
                        destination_identity=agent,
                        method=protocol.RPC_SAY,
                        payload=instruction,
                        response_timeout=10.0,
                    )
                    return
                except rtc.RpcError as e:
                    # the agent registers "say" a moment after it joins
                    unsupported = e.code == rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD
                    if unsupported and time.monotonic() < end:
                        await asyncio.sleep(0.5)
                        continue
                    raise

        self._submit(go(), "could not speak")

    # ── RPC the agent calls on us (tools, context) ───────────────────────────
    def _register_rpc(self, room: rtc.Room) -> None:
        for method, fn in self.rpc_handlers.items():
            room.local_participant.register_rpc_method(method, self._make_rpc_handler(room, fn))

    def _make_rpc_handler(self, room: rtc.Room, fn: Callable[[str], str]):
        async def handler(data: rtc.RpcInvocationData) -> str:
            # These handlers drive this computer (files, apps, screen). Only the
            # agent that this app asked for may call them — never another
            # participant that happens to be in the room.
            caller = room.remote_participants.get(data.caller_identity)
            if caller is None or caller.kind != rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                raise rtc.RpcError(rtc.RpcError.ErrorCode.APPLICATION_ERROR, "not allowed")
            try:
                out = await asyncio.get_running_loop().run_in_executor(None, fn, data.payload)
            except Exception as exc:
                log.exception("rpc handler failed")
                raise rtc.RpcError(rtc.RpcError.ErrorCode.APPLICATION_ERROR, _short(exc)) from exc
            return protocol.clip_utf8(str(out if out is not None else ""), protocol.RPC_MAX_BYTES)

        return handler

    def _notify_turn(self, who: str, text: str) -> None:
        if self.on_turn:
            try:
                self.on_turn(who, text)
            except Exception:
                log.debug("on_turn hook failed", exc_info=True)

    # ── plumbing ─────────────────────────────────────────────────────────────
    def _call(self, fn: Callable[[], None]) -> None:
        loop = self._loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(fn)

    def _submit(self, coro, failure: str) -> None:
        loop = self._loop
        if not (loop and loop.is_running()):
            coro.close()
            return
        fut = asyncio.run_coroutine_threadsafe(coro, loop)

        def done(f) -> None:
            exc = f.exception()
            if exc:
                self.ui.write_log(f"ERR: {failure} — {_short(exc)}")

        fut.add_done_callback(done)


def _short(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
    return text[:160]
