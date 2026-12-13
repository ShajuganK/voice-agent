"""VoiceClient against a fake LiveKit room.

The fakes copy the *shapes* the real SDK uses (read from the installed
``livekit`` / ``livekit-agents`` source): decorator-style ``room.on(...)``,
``register_text_stream_handler(topic, handler)`` with ``(reader, sender)``,
readers that are async-iterable and carry ``info.attributes``, participants with
``kind``/``identity``/``attributes``. They do NOT prove a real LiveKit server
accepts the connection — that needs a server and keys — but they do prove that
what the HUD does with each message is right.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from livekit import api, rtc

import voice.client as vc
from voice import protocol

KEY, SECRET = "devkey", "a-long-enough-development-secret-0123456789"


# ─────────────────────────────────────────────────────────────────── fakes ──
class FakeUI:
    def __init__(self):
        self.muted = False
        self.assistant_name = "JARVIS"
        self.logs, self.states, self.levels = [], [], []
        self.visemes, self.browser_frames, self.browser_avail = [], [], []
        self._lock = threading.Lock()

    def write_log(self, t):
        with self._lock:
            self.logs.append(t)

    def set_state(self, s):
        with self._lock:
            self.states.append(s)

    def set_audio_level(self, v):
        with self._lock:
            self.levels.append(v)

    def push_visemes(self, frames, hop, at):
        with self._lock:
            self.visemes.append((frames, hop, at))

    def push_browser_frame(self, w, h, data):
        with self._lock:
            self.browser_frames.append((w, h, len(data)))

    def set_browser_available(self, a):
        with self._lock:
            self.browser_avail.append(a)


class FakeTrack:
    def __init__(self, kind, sid):
        self.kind, self.sid, self.muted = kind, sid, False

    def mute(self):
        self.muted = True

    def unmute(self):
        self.muted = False


class FakeLocal:
    def __init__(self):
        self.published, self.sent, self.rpcs = [], [], []

    async def publish_track(self, track, options):
        self.published.append((track, options))

    async def send_text(self, text, *, topic="", destination_identities=None, **_):
        self.sent.append((text, topic, destination_identities))

    async def perform_rpc(self, *, destination_identity, method, payload, response_timeout=None):
        self.rpcs.append((destination_identity, method, payload))
        return "ok"


class FakeRoom:
    instances: list[FakeRoom] = []

    def __init__(self, loop=None):
        self.handlers: dict[str, list] = {}
        self.text_handlers: dict[str, object] = {}
        self.local_participant = FakeLocal()
        self.remote_participants: dict = {}
        self.connect_args = None
        self.disconnected = False
        FakeRoom.instances.append(self)

    def on(self, event, cb=None):
        def reg(fn):
            self.handlers.setdefault(event, []).append(fn)
            return fn

        return reg(cb) if cb else reg

    def register_text_stream_handler(self, topic, handler):
        self.text_handlers[topic] = handler

    async def connect(self, url, token, options=None):
        self.connect_args = (url, token, options)

    async def disconnect(self):
        self.disconnected = True

    def fire(self, event, *args):
        for fn in self.handlers.get(event, []):
            fn(*args)


class FakePlayer:
    def __init__(self):
        self.started, self.tracks, self.removed, self.closed = False, [], [], False

    async def start(self):
        self.started = True

    async def add_track(self, track):
        self.tracks.append(track)

    async def remove_track(self, track):
        self.removed.append(track)

    async def aclose(self):
        self.closed = True


class FakeCapture:
    def __init__(self):
        self.frames = []
        outer = self

        class Source:
            async def capture_frame(self, frame):
                outer.frames.append(frame)

        self.source = Source()
        self.closed = False

    async def aclose(self):
        self.closed = True


class FakeMediaDevices:
    last: FakeMediaDevices | None = None
    fail_input = False

    def __init__(self, loop=None):
        self.player, self.capture, self.args = FakePlayer(), FakeCapture(), {}
        FakeMediaDevices.last = self

    def open_input(self, *, input_device=None, **_):
        if FakeMediaDevices.fail_input:
            raise OSError("no such device")
        self.args["in"] = input_device
        return self.capture

    def open_output(self, *, output_device=None):
        self.args["out"] = output_device
        return self.player


class FakeStream:
    """Stands in for rtc.AudioStream / rtc.VideoStream: yields queued events."""

    queues: dict[str, asyncio.Queue] = {}

    def __init__(self, track, *a, **kw):
        self.q = FakeStream.queues.setdefault(track.sid, asyncio.Queue())

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.q.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def aclose(self):
        pass


class FakeReader:
    def __init__(self, chunks, attrs, final_attrs=None):
        self._chunks = chunks
        self.info = SimpleNamespace(attributes=dict(attrs))
        self._final = final_attrs or {}

    async def read_all(self):
        self.info.attributes.update(self._final)
        return "".join(self._chunks)

    def __aiter__(self):
        async def gen():
            for c in self._chunks:
                yield c
            self.info.attributes.update(self._final)

        return gen()

    async def aclose(self):
        pass


def agent_participant(identity="agent-1", state=None):
    attrs = {protocol.ATTR_AGENT_STATE: state} if state else {}
    return SimpleNamespace(
        identity=identity, kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT, attributes=attrs
    )


# ───────────────────────────────────────────────────────────────── harness ──
@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("LIVEKIT_URL", "https://fake.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", KEY)
    monkeypatch.setenv("LIVEKIT_API_SECRET", SECRET)
    FakeRoom.instances.clear()
    FakeStream.queues.clear()
    FakeMediaDevices.last, FakeMediaDevices.fail_input = None, False
    monkeypatch.setattr(vc.rtc, "Room", FakeRoom)
    monkeypatch.setattr(vc.rtc, "MediaDevices", FakeMediaDevices)
    monkeypatch.setattr(vc.rtc, "AudioStream", FakeStream)
    monkeypatch.setattr(vc.rtc, "VideoStream", FakeStream)
    monkeypatch.setattr(
        vc.rtc.LocalAudioTrack,
        "create_audio_track",
        staticmethod(lambda name, source: FakeTrack(rtc.TrackKind.KIND_AUDIO, "local-mic")),
    )
    monkeypatch.setattr(vc, "NO_AGENT_RETRY_DELAY", 0.05)


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class Session:
    """A running VoiceClient plus helpers to act as the LiveKit server."""

    def __init__(self, **kw):
        self.ui = FakeUI()
        self.client = vc.VoiceClient(
            self.ui,
            voice=kw.pop("voice", lambda: "Puck"),
            devices=kw.pop("devices", lambda: (3, 4)),
            **kw,
        )
        self.client.start()

    @property
    def room(self) -> FakeRoom:
        assert wait_for(lambda: FakeRoom.instances and FakeRoom.instances[-1].connect_args), (
            "never connected"
        )
        return FakeRoom.instances[-1]

    def on_loop(self, fn, *args):
        """Run ``fn`` on the client's event loop, as a real SDK event would."""
        self.client._loop.call_soon_threadsafe(fn, *args)

    def push(self, track_sid, item):
        self.client._loop.call_soon_threadsafe(
            FakeStream.queues.setdefault(track_sid, asyncio.Queue()).put_nowait, item
        )

    def join_agent(self, state="listening"):
        room = self.room
        self.on_loop(room.fire, "participant_connected", agent_participant(state=state))
        assert wait_for(lambda: "SYS: Agent connected." in self.ui.logs)
        return room

    def stop(self):
        self.client.stop(timeout=3)


@pytest.fixture
def session(env):
    s = Session()
    yield s
    s.stop()


# ─────────────────────────────────────────────────────────────────── tests ──
def test_connects_with_a_token_that_dispatches_the_agent_with_the_voice(session):
    room = session.room
    url, token, _ = room.connect_args
    assert url == "wss://fake.livekit.cloud"  # https:// normalised
    claims = api.TokenVerifier(KEY, SECRET).verify(token)
    assert claims.video.room_join and claims.video.room.startswith("jarviz-")
    (dispatch,) = claims.room_config.agents
    assert dispatch.agent_name == "jarviz"
    assert json.loads(dispatch.metadata)["voice"] == "Puck"
    assert claims.identity.startswith("hud-")


def test_devices_open_before_connecting_and_use_the_chosen_indices(session):
    session.room  # noqa: B018 - wait for the connection
    md = FakeMediaDevices.last
    assert md.args == {"in": 3, "out": 4}
    assert md.player.started
    # the mic track was published as a microphone
    track, options = session.room.local_participant.published[0]
    assert options.source == rtc.TrackSource.SOURCE_MICROPHONE


def test_agent_state_drives_the_hud_chip(session):
    room = session.join_agent(state="initializing")
    agent = agent_participant()
    for state, hud in [
        ("listening", "LISTENING"),
        ("thinking", "THINKING"),
        ("speaking", "SPEAKING"),
    ]:
        session.on_loop(
            room.fire, "participant_attributes_changed", {protocol.ATTR_AGENT_STATE: state}, agent
        )
        assert wait_for(lambda hud=hud: session.ui.states[-1] == hud), (state, session.ui.states)
    # an unrelated attribute change must not move the chip
    n = len(session.ui.states)
    session.on_loop(room.fire, "participant_attributes_changed", {"other": "x"}, agent)
    time.sleep(0.1)
    assert len(session.ui.states) == n


def test_muted_mic_shows_muted_but_speaking_still_shows_speaking(session):
    room = session.join_agent(state="listening")
    agent = agent_participant()
    session.ui.muted = True
    session.client.on_mute_changed(True)
    assert wait_for(lambda: room.local_participant.published and session.client._mic_track.muted)
    session.on_loop(
        room.fire, "participant_attributes_changed", {protocol.ATTR_AGENT_STATE: "thinking"}, agent
    )
    assert wait_for(lambda: session.ui.states[-1] == "MUTED")
    session.on_loop(
        room.fire, "participant_attributes_changed", {protocol.ATTR_AGENT_STATE: "speaking"}, agent
    )
    assert wait_for(lambda: session.ui.states[-1] == "SPEAKING")


def test_unmute_restores_what_the_agent_is_really_doing(session):
    """Regression: after un-mute the chip must show THINKING, not a stale LISTENING."""
    room = session.join_agent(state="listening")
    agent = agent_participant()
    session.ui.muted = True
    session.client.on_mute_changed(True)
    session.on_loop(
        room.fire, "participant_attributes_changed", {protocol.ATTR_AGENT_STATE: "thinking"}, agent
    )
    assert wait_for(lambda: session.ui.states[-1] == "MUTED")
    session.ui.muted = False
    session.client.on_mute_changed(False)
    assert wait_for(lambda: session.ui.states[-1] == "THINKING"), session.ui.states
    assert not session.client._mic_track.muted


def test_push_to_talk_gates_the_mic(session):
    session.join_agent()
    track = session.client._mic_track
    assert session.client.set_push_to_talk(True) == "windowed"
    assert wait_for(lambda: track.muted)
    session.client.push_to_talk_hold(True)
    assert wait_for(lambda: not track.muted)
    session.client.push_to_talk_hold(False)
    assert wait_for(lambda: track.muted)
    session.client.set_push_to_talk(False)
    assert wait_for(lambda: not track.muted)


def test_your_words_are_logged_once_when_final(session):
    room = session.join_agent()
    me = session.client._identity
    handler = room.text_handlers[protocol.TOPIC_TRANSCRIPTION]
    seg = {protocol.ATTR_SEGMENT_ID: "SG_user1"}

    def deliver(text, final):
        attrs = {**seg, protocol.ATTR_FINAL: "true" if final else "false"}
        session.on_loop(handler, FakeReader([text], attrs), me)

    deliver("open goo", False)
    deliver("open google dot com", False)
    deliver("open google dot com", True)
    deliver("open google dot com", True)  # a re-delivery
    assert wait_for(lambda: "You: open google dot com" in session.ui.logs)
    time.sleep(0.15)
    assert session.ui.logs.count("You: open google dot com") == 1
    assert not any(line.removeprefix("You: ") == "open goo" for line in session.ui.logs)


def test_the_assistants_reply_is_logged_progressively_under_its_name(session):
    room = session.join_agent()
    session.ui.assistant_name = "JARVIS"
    handler = room.text_handlers[protocol.TOPIC_TRANSCRIPTION]
    sentence_a = (
        "Good morning, Sir, and welcome back to your desk where everything is ready for you today. "
    )
    sentence_b = (
        "I have checked the weather and it is a pleasant day with light cloud and a gentle breeze. "
    )
    tail = "Shall we begin"
    reader = FakeReader(
        [sentence_a, sentence_b, tail],
        {protocol.ATTR_SEGMENT_ID: "SG_a"},
        final_attrs={protocol.ATTR_FINAL: "true"},
    )
    session.on_loop(handler, reader, "agent-1")
    assert wait_for(lambda: any(line.endswith(tail) for line in session.ui.logs))
    ai = [line for line in session.ui.logs if line.startswith("JARVIS: ")]
    assert len(ai) >= 2  # not one giant line
    assert (
        "".join(line[len("JARVIS: ") :] + " " for line in ai).split()
        == (sentence_a + sentence_b + tail).split()
    )


def test_typed_text_is_sent_to_the_agent_on_the_chat_topic(session):
    room = session.join_agent()
    session.client.send_text("  what time is it  ")
    assert wait_for(lambda: room.local_participant.sent)
    assert room.local_participant.sent[0] == ("what time is it", "lk.chat", ["agent-1"])


def test_typing_before_the_agent_joins_says_so_instead_of_failing_silently(session):
    session.room  # noqa: B018
    session.client.send_text("hello?")
    assert any("Not connected to the agent yet" in line for line in session.ui.logs)


def test_interrupt_calls_the_agents_rpc(session):
    room = session.join_agent()
    session.client.interrupt()
    assert wait_for(lambda: room.local_participant.rpcs)
    assert room.local_participant.rpcs[0] == ("agent-1", "interrupt", "")
    assert wait_for(lambda: any("Interrupted" in line for line in session.ui.logs))


def test_agents_voice_track_is_played_and_animates_the_avatar(session):
    room = session.join_agent(state="speaking")
    player = FakeMediaDevices.last.player
    voice_track = FakeTrack(rtc.TrackKind.KIND_AUDIO, "agent-audio")
    session.on_loop(room.fire, "track_subscribed", voice_track, None, agent_participant())
    assert wait_for(lambda: voice_track in player.tracks)

    # 0.4 s of a 700 Hz "vowel" at the analysis rate -> two 200 ms batches
    t = np.arange(int(vc.VISEME_RATE * 0.4)) / vc.VISEME_RATE
    pcm = (9000 * np.sin(2 * np.pi * 700 * t)).astype(np.int16)
    session.push("agent-audio", SimpleNamespace(frame=SimpleNamespace(data=pcm.tobytes())))
    assert wait_for(lambda: len(session.ui.visemes) >= 2)

    (f1, hop1, at1), (f2, hop2, at2) = session.ui.visemes[:2]
    assert len(f1) == len(f2) == 10 and abs(hop1 - 0.02) < 1e-9
    assert at1 >= time.time() - 0.5  # scheduled for when it is heard
    assert at2 == pytest.approx(at1 + 0.2, abs=1e-6)  # batches are contiguous
    assert max(session.ui.levels) > 0.3  # waveform moves while speaking

    session.on_loop(room.fire, "track_unsubscribed", voice_track, None, agent_participant())
    assert wait_for(lambda: voice_track in player.removed)


def test_agents_browser_video_reaches_the_hud(session):
    room = session.join_agent()
    video = FakeTrack(rtc.TrackKind.KIND_VIDEO, "agent-browser")
    session.on_loop(room.fire, "track_subscribed", video, None, agent_participant())
    assert wait_for(lambda: True in session.ui.browser_avail)
    frame = SimpleNamespace(frame=SimpleNamespace(width=64, height=36, data=bytes(64 * 36 * 4)))
    session.push("agent-browser", frame)
    assert wait_for(lambda: session.ui.browser_frames)
    assert session.ui.browser_frames[0] == (64, 36, 64 * 36 * 4)
    session.on_loop(room.fire, "track_unsubscribed", video, None, agent_participant())
    assert wait_for(lambda: session.ui.browser_avail[-1] is False)


def test_browser_frames_are_rate_limited(session, monkeypatch):
    monkeypatch.setattr(vc, "BROWSER_FPS", 2.0)
    room = session.join_agent()
    video = FakeTrack(rtc.TrackKind.KIND_VIDEO, "agent-browser")
    session.on_loop(room.fire, "track_subscribed", video, None, agent_participant())
    wait_for(lambda: True in session.ui.browser_avail)
    frame = SimpleNamespace(frame=SimpleNamespace(width=8, height=8, data=bytes(8 * 8 * 4)))
    for _ in range(30):  # a burst, far above 2 fps
        session.push("agent-browser", frame)
    time.sleep(0.3)
    assert len(session.ui.browser_frames) <= 2


def test_microphone_level_feeds_the_waveform_until_the_agent_speaks(session):
    session.join_agent(state="listening")
    capture = FakeMediaDevices.last.capture
    loud = SimpleNamespace(data=(np.full(480, 6000, dtype=np.int16)).tobytes())

    async def pump():
        await capture.source.capture_frame(loud)

    asyncio.run_coroutine_threadsafe(pump(), session.client._loop).result(2)
    assert capture.frames, "the original capture_frame must still receive the audio"
    assert session.ui.levels and session.ui.levels[-1] > 0.5


def test_agent_leaving_starts_a_fresh_session(session):
    room = session.join_agent()
    session.on_loop(room.fire, "participant_disconnected", agent_participant())
    assert wait_for(lambda: len(FakeRoom.instances) >= 2, timeout=4)
    assert any("agent left" in line for line in session.ui.logs)
    assert room.disconnected  # old room torn down
    assert FakeRoom.instances[1].connect_args[1] != room.connect_args[1]  # new room, new token


def test_reconnect_request_makes_a_new_room_with_the_new_voice(env):
    voice = {"v": "Puck"}
    s = Session(voice=lambda: voice["v"])
    try:
        first = s.room
        s.join_agent()
        voice["v"] = "Kore"
        s.client.reconnect("voice changed")
        assert wait_for(lambda: len(FakeRoom.instances) >= 2, timeout=4)
        second = FakeRoom.instances[1]
        assert wait_for(lambda: second.connect_args is not None)
        meta = json.loads(
            api.TokenVerifier(KEY, SECRET)
            .verify(second.connect_args[1])
            .room_config.agents[0]
            .metadata
        )
        assert meta["voice"] == "Kore"
        assert first.disconnected
        assert any("voice changed" in line for line in s.ui.logs)
    finally:
        s.stop()


def test_no_agent_joining_is_reported_with_a_useful_hint_and_retried(env, monkeypatch):
    monkeypatch.setattr(vc, "JOIN_TIMEOUT", 0.2)
    s = Session()
    try:
        assert wait_for(lambda: any("no agent joined" in line for line in s.ui.logs), timeout=4)
        assert any("logs/agent.log" in line for line in s.ui.logs)
        assert wait_for(lambda: len(FakeRoom.instances) >= 2, timeout=4)
    finally:
        s.stop()


def test_missing_audio_device_is_reported_clearly_and_not_a_crash(env):
    FakeMediaDevices.fail_input = True
    s = Session()
    try:
        assert wait_for(lambda: any("audio device unavailable" in line for line in s.ui.logs))
        assert any("AUDIO DEVICES" in line for line in s.ui.logs)
        assert s.client._thread.is_alive()  # still retrying, not dead
    finally:
        s.stop()


def test_wait_for_agent_hook_runs_before_each_connect(env):
    calls = []
    s = Session(wait_for_agent=lambda: calls.append(1) or True)
    try:
        s.room  # noqa: B018
        assert calls == [1]
    finally:
        s.stop()


def test_stop_returns_promptly_even_while_waiting_to_retry(env, monkeypatch):
    monkeypatch.setattr(vc, "JOIN_TIMEOUT", 0.1)
    monkeypatch.setattr(
        vc, "NO_AGENT_RETRY_DELAY", 30.0
    )  # would hang for 30 s if not interruptible
    s = Session()
    wait_for(lambda: any("no agent joined" in line for line in s.ui.logs), timeout=3)
    t0 = time.time()
    s.client.stop(timeout=3)
    assert time.time() - t0 < 1.5
    assert not s.client._thread.is_alive()
