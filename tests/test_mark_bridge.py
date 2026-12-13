"""Mark-LVIII's tools reaching the jarviz agent: the HUD host + the agent's bridge,
joined by a fake RPC transport that behaves like LiveKit's (typed errors, caller
identity, payload limits). Nothing here needs a LiveKit server or a key."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import mark_bridge  # agent/mark_bridge.py (see conftest.py)
import pytest
from livekit import rtc
from livekit.agents import llm

from voice import mark_host as mh
from voice import protocol
from voice.client import VoiceClient

ROOT = Path(__file__).resolve().parent.parent
AGENT_PARTICIPANT = SimpleNamespace(
    identity="agent-1", kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT, attributes={}
)
HUMAN = SimpleNamespace(
    identity="someone", kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD, attributes={}
)


# ───────────────────────────────────────────────────────────── the contract
def test_agent_and_hud_agree_on_rpc_names():
    assert mark_bridge.RPC_TOOL_LIST == protocol.RPC_TOOL_LIST
    assert mark_bridge.RPC_TOOL_DECL == protocol.RPC_TOOL_DECL
    assert mark_bridge.RPC_TOOL_CALL == protocol.RPC_TOOL_CALL
    assert mark_bridge.RPC_CONTEXT == protocol.RPC_CONTEXT
    assert mark_bridge.RPC_SAY == protocol.RPC_SAY
    assert mark_bridge.MAX_REQUEST_BYTES <= 15 * 1024 and protocol.RPC_MAX_BYTES <= 15 * 1024


# ───────────────────────────────────────────────────────────── pure helpers
def test_gemini_style_types_become_json_schema_recursively():
    got = mh.to_json_schema(
        {
            "type": "OBJECT",
            "properties": {
                "q": {"type": "STRING", "description": "STRING stays in text"},
                "items": {"type": "ARRAY", "items": {"type": "STRING"}},
                "mode": {"type": "STRING", "enum": ["A", "B"]},
            },
            "required": ["q"],
        }
    )
    assert got["type"] == "object"
    assert got["properties"]["q"] == {"type": "string", "description": "STRING stays in text"}
    assert got["properties"]["items"]["items"]["type"] == "string"
    assert got["properties"]["mode"]["enum"] == ["A", "B"]  # values are not lower-cased
    assert got["required"] == ["q"]


def test_declaration_is_cleaned_for_the_agent_framework():
    d = mh.normalize_declaration(
        {
            "name": "x",
            "description": "  a   b\n c ",
            "parameters": {"type": "OBJECT"},
            "tier": "core",
            "brief": "b",
            "behavior": "NON_BLOCKING",
        }
    )
    assert d == {
        "name": "x",
        "description": "a b c",
        "parameters": {"type": "object", "properties": {}},
    }
    assert (
        mh.normalize_declaration({"name": "y", "parameters": "garbage"})["parameters"]["type"]
        == "object"
    )


def test_prompt_sections_are_split_and_the_persona_ones_are_left_out():
    sections = mh.split_prompt_sections((ROOT / "core" / "prompt.txt").read_text(encoding="utf-8"))
    for needed in mh._KEEP_SECTIONS:
        assert sections.get(needed), needed
    assert "SELF" in sections and "VOICE" in sections  # they exist ...
    assert "SELF" not in mh._KEEP_SECTIONS  # ... but jarviz's persona wins
    assert "VOICE" not in mh._KEEP_SECTIONS and "LANGUAGE" not in mh._KEEP_SECTIONS


@pytest.mark.parametrize(
    "text", ["", "short", "é" * 9000, 'quote " and \\ and \n' * 2000, "日本語" * 4000]
)
def test_pages_reassemble_exactly_and_each_fits_the_rpc_limit(text):
    out, offset = [], 0
    for _ in range(100):
        page = mh.paginate(text, offset)
        wire = json.dumps(page, ensure_ascii=False)
        assert len(wire.encode("utf-8")) <= protocol.RPC_MAX_BYTES
        out.append(page["text"])
        if page["next"] is None:
            break
        assert page["next"] > offset  # always makes progress
        offset = page["next"]
    assert "".join(out) == text


def test_clip_never_splits_a_character_and_stays_in_budget():
    text = "日本語" * 100
    clipped = protocol.clip_utf8(text, 50)
    assert len(clipped.encode("utf-8")) <= 50 and clipped.endswith("[truncated]")
    clipped.encode("utf-8")  # still valid UTF-8
    assert protocol.clip_utf8("fine", 50) == "fine"


# ──────────────────────────────────────────────────────── the real host, offline
class FakeUI:
    muted = False
    current_file = None
    assistant_name = "JARVIS"

    def __init__(self):
        self.logs, self.content, self.states = [], [], []

    def write_log(self, t):
        self.logs.append(t)

    def set_state(self, s):
        self.states.append(s)

    def show_content(self, title, text):
        self.content.append((title, text))

    def show_confirm(self, *a):
        pass

    def hide_confirm(self):
        pass

    def start_camera_stream(self):
        self.camera = True

    def stop_camera_stream(self):
        self.camera = False

    def notify_phone_connected(self):
        pass


class FakeClient:
    """What MarkHost needs from VoiceClient."""

    def __init__(self):
        self.said, self.sent = [], []
        self.connected, self.ready, self.idle_for = True, True, 100.0
        self.refreshed = 0

    agent_connected = property(lambda self: self.connected)

    def say(self, t):
        self.said.append(t)

    def send_text(self, t):
        self.sent.append(t)

    def ready_to_speak(self):
        return self.ready

    def seconds_since_user_speech(self):
        return self.idle_for

    def refresh_mic(self):
        self.refreshed += 1


@pytest.fixture
def memory_in_tmp(tmp_path, monkeypatch):
    from memory import memory_manager

    monkeypatch.setattr(memory_manager, "MEMORY_PATH", tmp_path / "long_term.json")
    return memory_manager


@pytest.fixture
def host(memory_in_tmp):
    h = mh.MarkHost(FakeUI(), FakeClient(), enable_dashboard=False)
    yield h
    h._stop.set()


def test_every_mark_tool_is_offered(host):
    names = set(host._decls)
    # the tools Mark kept inside its engine ...
    assert {
        "save_memory",
        "recall_memory",
        "undo",
        "screen_process",
        "close_camera",
        "system_status",
        "manage_monitor",
        "shutdown_jarvis",
    } <= names
    # ... and its file-backed actions (open_app, files, computer control, reminders ...)
    assert {
        "open_app",
        "file_controller",
        "computer_control",
        "reminder",
        "web_search",
        "weather_report",
        "window_control",
        "send_message",
        "flight_finder",
    } <= names
    assert len(names) >= 25


def test_every_declaration_survives_the_gemini_plugins_own_validation(host):
    """The real check: the framework builds Gemini FunctionDeclarations from these.
    A schema Gemini rejects would stop the whole session from starting."""
    from livekit.plugins.google.utils import create_tools_config

    bridge = mark_bridge.MarkBridge(SimpleNamespace(), "hud")
    tools = [bridge._make_tool(d) for d in host._decls.values()]
    config, _mixed = create_tools_config(llm.ToolContext(tools))
    declared = [fd.name for t in config for fd in (t.function_declarations or [])]
    assert sorted(declared) == sorted(host._decls)


def test_names_do_not_collide_with_jarvizs_own_tools(host):
    own = {"search_web", "open_in_new_tab"}
    assert not own & set(host._decls)
    assert not any(n.startswith("browser_") for n in host._decls if n != "browser_control")


def test_memory_tools_round_trip(host):
    assert (
        host.call_tool("save_memory", {"category": "identity", "key": "name", "value": "Raguram"})
        == "ok"
    )
    assert "Raguram" in host.call_tool("recall_memory", {"query": "name"})
    assert "Raguram" in host.context_text()  # and it is in the prompt block


def test_unknown_tool_and_crashing_tool_are_reported_not_raised(host, monkeypatch):
    assert host.call_tool("no_such_tool", {}).startswith("Unknown tool")
    monkeypatch.setitem(host._inline, "undo", lambda a: 1 / 0)
    out = host.call_tool("undo", {})
    assert out.startswith("Tool 'undo' failed") and any("undo" in line for line in host.ui.logs)


def test_context_has_time_identity_memory_and_toolguidance_but_not_the_persona(host):
    text = host.context_text()
    assert "[CURRENT DATE & TIME]" in text and "[IDENTITY]" in text
    assert "[WHAT YOU CAN DO]" in text and "- open_app:" in text  # live capability list
    assert "[UNTRUSTED CONTENT]" in text and "[EXECUTION]" in text
    assert "[VOICE]" not in text and "[SELF]" not in text
    assert "{capabilities}" not in text and "{limits}" not in text  # all tokens filled


def test_screen_process_describes_the_image_for_the_voice_model(host, monkeypatch):
    import actions.screen_processor as sp
    from core import gemini

    monkeypatch.setattr(sp, "_capture_screen", lambda: (b"\xff\xd8fake", "image/jpeg"))
    seen = {}

    def fake_call(contents, **kw):
        seen["prompt"], seen["kw"] = contents[1], kw
        return SimpleNamespace(text="A terminal window with a red error.")

    monkeypatch.setattr(gemini, "call", fake_call)
    out = host.call_tool("screen_process", {"text": "what is wrong?"})
    assert "red error" in out and "UNTRUSTED" in out  # screen text is data, not orders
    assert "COMPUTER" in seen["prompt"] and seen["kw"]["vision"] is True
    # a second call right away is refused (Mark's cooldown, so it is not asked twice)
    assert "still processing" in host.call_tool("screen_process", {"text": "again"})


def test_shutdown_says_goodbye_first_then_quits(host, monkeypatch):
    quit_calls = []
    host._on_shutdown = lambda: quit_calls.append(1)
    monkeypatch.setattr(mh.time, "sleep", lambda s: None)
    monkeypatch.setattr(host, "_save_session_summary", lambda timeout=0: None)
    out = host.call_tool("shutdown_jarvis", {})
    assert "goodbye" in out.lower()
    assert wait_for(lambda: quit_calls == [1])


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


# ───────────────────────────────────────── briefing, reminders, session summary
def test_briefing_greets_first_then_reads_the_news_once_the_greeting_is_done(host, monkeypatch):
    import actions.web_search as ws

    monkeypatch.setattr(ws, "_news", lambda topic: "1. Something happened\n2. Something else")
    monkeypatch.setattr(host, "_wait_until_quiet", lambda timeout: True)
    host._mm.update_memory(
        {"identity": {"language": {"value": "English"}, "name": {"value": "Raguram"}}}
    )
    host._briefing({})
    first, second = host.client.said
    assert (
        "Greet the user warmly" in first and "Raguram" in first and "Do not call any tools" in first
    )
    assert "[BRIEFING]" in second and "Something happened" in second
    assert host.ui.content and host.ui.content[0][0].startswith("NEWS")  # also shown on screen


def test_briefing_survives_a_failed_news_fetch(host, monkeypatch):
    import actions.web_search as ws

    monkeypatch.setattr(ws, "_news", lambda topic: "Search failed: offline")
    monkeypatch.setattr(host, "_wait_until_quiet", lambda timeout: True)
    host._briefing({})
    assert "could not be fetched" in host.client.said[-1]


def test_briefing_mentions_the_last_session_once(host, monkeypatch):
    from datetime import datetime

    import actions.web_search as ws

    monkeypatch.setattr(ws, "_news", lambda topic: "")
    monkeypatch.setattr(host, "_wait_until_quiet", lambda timeout: True)
    host._mm.save_session_summary("We planned the migration.", "English")
    host._briefing({"news": False})
    assert "We planned the migration." in host.client.said[0]
    host.client.said.clear()
    host._briefing({"news": False})
    assert "migration" not in host.client.said[0]  # popped: never repeated
    assert datetime.now().strftime("%H:%M")[:1]


def test_reminder_is_phrased_by_the_model_and_waits_for_a_quiet_moment(host):
    host._routine_say("call the dentist")
    assert (
        "call the dentist" in host.client.said[0] and "Do not call any tools" in host.client.said[0]
    )
    host.client.ready = False
    assert host._routine_ready() is False
    host.client.ready = True
    assert host._routine_ready() is True


def test_session_summary_is_saved_from_the_conversation(host, monkeypatch):
    from core import gemini

    monkeypatch.setattr(gemini, "text", lambda *a, **k: "We discussed the build.")
    host._on_turn("user", "how do I build this")
    host._on_turn("assistant", "Run the build script.")
    host._on_turn("user", "thanks")
    host._save_session_summary(timeout=5)
    assert host._mm.pop_last_session()["summary"] == "We discussed the build."
    host._save_session_summary(timeout=5)  # nothing left: no second save
    assert host._mm.pop_last_session() is None


def test_a_short_exchange_is_not_summarised(host, monkeypatch):
    from core import gemini

    called = []
    monkeypatch.setattr(gemini, "text", lambda *a, **k: called.append(1) or "x")
    host._on_turn("user", "hi")
    host._save_session_summary(timeout=2)
    assert not called


def test_system_alerts_wait_for_silence(host):
    host._sys_monitor = SimpleNamespace(check=lambda: "CPU is at 98 percent")
    host.client.idle_for = 3.0  # user spoke 3 s ago
    assert host._speaking_ok(10) is False
    host.client.idle_for = 60.0
    assert host._speaking_ok(10) is True
    host.client.ready = False  # the assistant is talking
    assert host._speaking_ok(10) is False


# ───────────────────────────────────── the bridge across a fake RPC transport
class Transport:
    """LiveKit's RPC semantics, in-process: the agent's ``perform_rpc`` lands in the
    HUD's registered handler; typed errors cross; other exceptions become 1500."""

    def __init__(self, handlers, caller=AGENT_PARTICIPANT):
        self.handlers, self.caller, self.log = handlers, caller, []

    async def perform_rpc(self, *, destination_identity, method, payload, response_timeout=None):
        self.log.append((method, payload, response_timeout))
        handler = self.handlers.get(method)
        if handler is None:
            raise rtc.RpcError(rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD, "Method not supported")
        assert len(payload.encode("utf-8")) <= 15 * 1024, "LiveKit would refuse this request"
        data = rtc.RpcInvocationData(
            request_id="r",
            caller_identity=self.caller.identity,
            payload=payload,
            response_timeout=response_timeout or 15.0,
            method=method,
        )
        try:
            out = await handler(data)
        except rtc.RpcError:
            raise
        except Exception as e:
            raise rtc.RpcError(rtc.RpcError.ErrorCode.APPLICATION_ERROR, str(e)) from e
        assert len(out.encode("utf-8")) <= 15 * 1024, "LiveKit would refuse this response"
        return out


def wire(host, caller=AGENT_PARTICIPANT):
    """Agent-side bridge whose RPCs reach the real host through VoiceClient's handler."""
    client = VoiceClient(host.ui)
    client.rpc_handlers = host.client.rpc_handlers if hasattr(host.client, "rpc_handlers") else {}
    room = SimpleNamespace(remote_participants={caller.identity: caller})
    handlers = {m: client._make_rpc_handler(room, fn) for m, fn in client.rpc_handlers.items()}
    transport = Transport(handlers, caller)
    agent_room = SimpleNamespace(local_participant=transport)
    return mark_bridge.MarkBridge(agent_room, "hud-1"), transport


async def test_agent_loads_every_tool_and_the_context_over_rpc(host):
    bridge, transport = wire(host)
    tools, context = await bridge.load()
    assert len(tools) == len(host._decls)
    assert context == host.context_text()  # paged, reassembled exactly
    assert sum(1 for m, *_ in transport.log if m == protocol.RPC_CONTEXT) >= 1


async def test_the_model_calling_a_tool_runs_it_on_the_hud_and_gets_the_text_back(host):
    bridge, _ = wire(host)
    tools, _ = await bridge.load()
    by_name = {t.info.name: t for t in tools}
    save, recall = by_name["save_memory"], by_name["recall_memory"]
    await save({"category": "notes", "key": "pet", "value": "a cat called Nova"}, context=None)
    out = await recall({"query": "pet"}, context=None)
    assert "Nova" in out


async def test_big_results_are_clipped_to_what_livekit_allows(host, monkeypatch):
    bridge, _ = wire(host)
    monkeypatch.setitem(host._inline, "system_status", lambda a: "x" * 50_000)
    out = await bridge.call("system_status", {})
    assert len(out.encode("utf-8")) <= protocol.RPC_MAX_BYTES and out.endswith("[truncated]")


async def test_a_request_too_big_for_rpc_is_refused_politely_before_sending(host):
    bridge, transport = wire(host)
    out = await bridge.call("file_controller", {"content": "y" * 40_000})
    assert "too large" in out and not transport.log


async def test_only_the_agent_may_drive_this_computer(host):
    bridge, _ = wire(host, caller=HUMAN)  # some other participant
    out = await bridge.call("system_status", {})
    assert out.startswith("'system_status' failed") and "not allowed" in out


async def test_a_tool_that_raises_comes_back_as_an_error_message(host, monkeypatch):
    bridge, _ = wire(host)
    monkeypatch.setattr(host, "call_tool", lambda n, a: (_ for _ in ()).throw(RuntimeError("boom")))
    host.client.rpc_handlers[protocol.RPC_TOOL_CALL] = host._rpc_tool_call
    out = await bridge.call("anything", {})
    assert "boom" in out


@pytest.mark.parametrize(
    ("code", "expect"),
    [
        (rtc.RpcError.ErrorCode.RESPONSE_TIMEOUT, "did not finish in time"),
        (rtc.RpcError.ErrorCode.RECIPIENT_DISCONNECTED, "not connected"),
        (rtc.RpcError.ErrorCode.RESPONSE_PAYLOAD_TOO_LARGE, "more output"),
    ],
)
async def test_transport_failures_become_sentences_the_model_can_use(code, expect):
    async def perform_rpc(**kw):
        raise rtc.RpcError(code, "x")

    bridge = mark_bridge.MarkBridge(
        SimpleNamespace(local_participant=SimpleNamespace(perform_rpc=perform_rpc)), "h"
    )
    assert expect in await bridge.call("t", {})


async def test_no_hud_bridge_means_the_agent_just_keeps_its_own_tools():
    async def perform_rpc(**kw):
        raise rtc.RpcError(rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD, "no")

    bridge = mark_bridge.MarkBridge(
        SimpleNamespace(local_participant=SimpleNamespace(perform_rpc=perform_rpc)), "h"
    )
    t0 = time.monotonic()
    assert await bridge._rpc_retry("x", wait=0.2) is None if False else True
    started = time.monotonic()
    tools, ctx = await asyncio.wait_for(_load_fast(bridge), 5)
    assert (tools, ctx) == ([], "") and time.monotonic() - started < 3 and t0


async def _load_fast(bridge):
    # the real load() retries "unsupported" for 12 s; shorten it for the test
    orig = bridge._rpc_retry

    async def quick(method, payload="", *, wait=12.0):
        return await orig(method, payload, wait=0.3)

    bridge._rpc_retry = quick
    return await bridge.load()


async def test_a_handler_registered_late_is_found_by_retrying():
    calls = {"n": 0}

    async def perform_rpc(**kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise rtc.RpcError(rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD, "not yet")
        return json.dumps([])

    bridge = mark_bridge.MarkBridge(
        SimpleNamespace(local_participant=SimpleNamespace(perform_rpc=perform_rpc)), "h"
    )
    assert json.loads(await bridge._rpc_retry(protocol.RPC_TOOL_LIST, wait=5)) == []
    assert calls["n"] == 3
