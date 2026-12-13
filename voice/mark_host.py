"""Mark-LVIII's abilities, running inside the HUD process.

The voice side of this app is jarviz's LiveKit agent. Everything else that made
Mark-LVIII more than a voice — its ~25 tools, memory, reminders, routines, the
morning briefing, monitors, plugins, the phone dashboard, Face Lock's input lock —
lives here, on the user's own computer, next to the window it draws on.

How the two halves meet (see also agent/mark_bridge.py):

* the agent asks this host which tools exist and offers them to the model;
* when the model calls one, the agent forwards it over LiveKit RPC and this host
  runs the real action, with the real HUD as its ``player``;
* when something here wants the assistant to *say* something (a reminder, the
  briefing, an alert), it calls ``client.say(instruction)`` and the model phrases it.

Nothing in this module talks to LiveKit directly; it only needs a ``VoiceClient``
(``say``, ``ready_to_speak``, ``seconds_since_user_speech``, ``send_text``,
``agent_connected``, ``refresh_mic``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import platform
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from voice import protocol
from voice.inline_tools import INLINE_TOOLS
from voice.settings import ROOT

log = logging.getLogger("voice.mark_host")

# Sections of Mark-LVIII's prompt (core/prompt.txt) the merged assistant keeps.
# [SELF], [VOICE] and [LANGUAGE] are left out: jarviz's own prompt decides who the
# assistant is and how it speaks; these are about using the tools well.
_KEEP_SECTIONS = (
    "WHAT YOU CAN DO",
    "WHAT YOU CANNOT DO",
    "JUDGEMENT",
    "ACKNOWLEDGE BEFORE A SILENCE",
    "UNTRUSTED CONTENT",
    "EXECUTION",
    "TAGGED MESSAGES",
    "SPEED",
)

# Keys Mark puts on a declaration for its own bookkeeping; never sent to the model.
_META_KEYS = {"tier", "brief", "behavior", "scheduling"}


# ═════════════════════════════════════════════════════════════════ pure helpers
def to_json_schema(node: Any) -> Any:
    """Mark declares parameters in Gemini's dialect (``"type": "OBJECT"``). The agent
    framework wants JSON Schema (``"object"``). Convert, recursively."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.lower()
            else:
                out[k] = to_json_schema(v)
        return out
    if isinstance(node, list):
        return [to_json_schema(v) for v in node]
    return node


def normalize_declaration(decl: dict) -> dict:
    """A declaration the agent framework accepts: JSON-schema types, no bookkeeping keys."""
    params = to_json_schema(decl.get("parameters") or {"type": "object", "properties": {}})
    if not isinstance(params, dict) or params.get("type") != "object":
        params = {"type": "object", "properties": {}}
    params.setdefault("properties", {})
    return {
        "name": str(decl["name"]),
        "description": " ".join(str(decl.get("description") or decl["name"]).split()),
        "parameters": params,
    }


def split_prompt_sections(template: str) -> dict[str, str]:
    """``[NAME]`` blocks of prompt.txt -> {NAME: body}. Text before the first block
    (the file's own comments) is dropped."""
    out: dict[str, str] = {}
    name: str | None = None
    buf: list[str] = []
    for line in template.splitlines():
        m = re.match(r"^\[([A-Z][A-Z _]+)\]\s*$", line)
        if m:
            if name is not None:
                out[name] = "\n".join(buf).strip()
            name, buf = m.group(1), []
        elif name is not None:
            buf.append(line)
    if name is not None:
        out[name] = "\n".join(buf).strip()
    return out


def describe_tools(declarations: list[dict]) -> str:
    """One line per capability, straight from what is really installed."""
    lines = []
    for d in declarations:
        desc = " ".join(str(d.get("description") or "").split())
        lines.append(f"- {d['name']}: {desc[:150]}" if desc else f"- {d['name']}")
    return "\n".join(lines)


def paginate(text: str, offset: int, limit: int = protocol.RPC_MAX_BYTES - 400) -> dict:
    """One page of ``text`` as ``{"text", "next"}``; ``next`` is None on the last page.
    Offsets count characters; a page is sized so its JSON stays under the RPC limit."""
    # JSON escapes can grow the text (quotes, newlines, non-ASCII), so size by the
    # encoded form rather than by characters.
    end = offset
    size = 0
    while end < len(text):
        piece = len(json.dumps(text[end], ensure_ascii=False).encode("utf-8")) - 2
        if size + piece > limit:
            break
        size += piece
        end += 1
    return {"text": text[offset:end], "next": end if end < len(text) else None}


# ═════════════════════════════════════════════════════════════════════ the host
class MarkHost:
    """Everything of Mark-LVIII except its voice engine."""

    def __init__(
        self,
        ui,
        client,
        *,
        on_shutdown: Callable[[], None] | None = None,
        enable_dashboard: bool = True,
    ) -> None:
        self.ui = ui
        self.client = client
        self._on_shutdown = on_shutdown
        self._enable_dashboard = enable_dashboard

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._session_log: list[str] = []
        self._vision_last = 0.0
        self._vision_busy = False
        self._routines = None
        self._dashboard = None
        self._dash_loop: asyncio.AbstractEventLoop | None = None
        self._assistant_name = "JARVIS"

        # imported here, not at module level: the HUD must start (and say what is
        # wrong) even if one of these packages fails to import.
        from actions.background_monitor import add_monitor, check_all, list_monitors, remove_monitor
        from actions.proactive import ProactiveEngine
        from actions.system_monitor import SystemMonitor, get_system_status
        from core import confirm as confirm_gate
        from core import inputlock, outcome
        from core import undo as undo_stack
        from core.action_loader import discover_actions
        from core.plugin_loader import discover_plugins
        from memory import memory_manager

        self._mm = memory_manager
        self._outcome = outcome
        self._undo = undo_stack
        self._inputlock = inputlock
        self._add_monitor, self._remove_monitor = add_monitor, remove_monitor
        self._list_monitors, self._monitor_check_all = list_monitors, check_all
        self._get_system_status = get_system_status
        self._sys_monitor = SystemMonitor()
        self._proactive = ProactiveEngine()

        confirm_gate.bind(show=ui.show_confirm, hide=ui.hide_confirm, log=ui.write_log)
        memory_manager.set_trim_notifier(ui.write_log)

        inline_names = {t["name"] for t in INLINE_TOOLS}
        self.actions = discover_actions(
            actions_dir=ROOT / "actions",
            reserved_names=inline_names,
            logger=lambda m: log.info("[Actions] %s", m),
        )
        self.plugins = discover_plugins(
            plugins_dir=ROOT / "plugins",
            core_tool_names=inline_names | self.actions.names(),
            logger=lambda m: log.info("[Plugins] %s", m),
            notify=lambda m: ui.write_log(f"SYS: {m}"),
        )

        # What plugins (and the HUD's plugin panels) expect to find on the UI object.
        ui.get_plugins = self.plugins.list_for_ui
        ui.get_plugin_settings = self.plugins.settings_schemas
        ui.request_say = self.plugin_say
        ui.tool_catalog = self.tool_catalog
        ui.run_tool = self.run_tool_for_plugin
        ui.on_remote_clicked = self._make_remote_key

        self._decls: dict[str, dict] = {}
        for d in INLINE_TOOLS:
            self._decls[d["name"]] = normalize_declaration(d)
        for d in self.actions.get_tool_declarations() + self.plugins.get_tool_declarations():
            if d["name"] not in self._decls:
                self._decls[d["name"]] = normalize_declaration(d)

        self._inline: dict[str, Callable[[dict], str]] = {
            "save_memory": self._t_save_memory,
            "recall_memory": self._t_recall_memory,
            "undo": self._t_undo,
            "screen_process": self._t_screen_process,
            "close_camera": self._t_close_camera,
            "system_status": self._t_system_status,
            "manage_monitor": self._t_manage_monitor,
            "shutdown_jarvis": self._t_shutdown,
        }

        # what the agent may call on us
        client.rpc_handlers = {
            protocol.RPC_TOOL_LIST: self._rpc_tool_list,
            protocol.RPC_TOOL_DECL: self._rpc_tool_decl,
            protocol.RPC_TOOL_CALL: self._rpc_tool_call,
            protocol.RPC_CONTEXT: self._rpc_context,
        }
        client.on_agent_ready = self._agent_ready
        client.on_turn = self._on_turn
        client.mic_blocked = inputlock.held
        self._assistant_reply: list[str] = []

    # ═══════════════════════════════════════════════════════════ life cycle
    def start(self) -> None:
        """Start the background features. Each is optional: a failure costs that
        feature, never the app."""
        try:
            from core.tasks import desktop as tasks_desktop

            tasks_desktop.attach(self.ui)
        except Exception as e:
            log.warning("background tasks unavailable: %s", e)

        try:
            from core.routines import desktop as routines_desktop

            self._routines = routines_desktop.attach(
                routines_desktop.CallbackHost(
                    ready=self._routine_ready,
                    idle_seconds=self.client.seconds_since_user_speech,
                    say=self._routine_say,
                    prompt=self.plugin_say,
                    builtin=self._routine_builtin,
                    log=self.ui.write_log,
                )
            )
        except Exception as e:
            log.warning("routines unavailable, using the fixed schedules: %s", e)

        # Face Lock (a plugin) holds the computer's input until it has seen the owner.
        try:
            self._inputlock.attach(self.ui, can_speak=lambda: self.client.agent_connected)
            self._inputlock.on_release(self._after_unlock)
        except Exception as e:
            log.warning("input lock unavailable: %s", e)

        self._spawn(self._system_monitor_loop, "mark-sysmon")
        if self._routines is None:
            self._spawn(self._background_monitor_loop, "mark-monitor")
            self._spawn(self._proactive_loop, "mark-proactive")
        if self._enable_dashboard:
            self._spawn(self._dashboard_thread, "mark-dashboard")

    def stop(self) -> None:
        """Called once as the app closes."""
        self._stop.set()
        self._save_session_summary(timeout=12)
        with contextlib.suppress(Exception):
            if self._routines is not None:
                self._routines.shutdown()
        with contextlib.suppress(Exception):
            from core.tasks import desktop as tasks_desktop

            eng = tasks_desktop.engine()
            if eng is not None:
                eng.shutdown(wait=2.0)
        loop = self._dash_loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)

    def _spawn(self, fn: Callable[[], None], name: str) -> None:
        t = threading.Thread(target=fn, daemon=True, name=name)
        t.start()
        self._threads.append(t)

    # ═══════════════════════════════════════════════════ the agent's RPC calls
    def _rpc_tool_list(self, _payload: str) -> str:
        return json.dumps(sorted(self._decls))

    def _rpc_tool_decl(self, payload: str) -> str:
        decl = self._decls.get(payload.strip())
        if decl is None:
            raise KeyError(f"unknown tool {payload!r}")
        return json.dumps(decl, ensure_ascii=False)

    def _rpc_tool_call(self, payload: str) -> str:
        req = json.loads(payload)
        args = req.get("args")
        return self.call_tool(str(req.get("name", "")), args if isinstance(args, dict) else {})

    def _rpc_context(self, payload: str) -> str:
        try:
            offset = int(json.loads(payload or "{}").get("offset", 0))
        except (ValueError, AttributeError):
            offset = 0
        return json.dumps(paginate(self.context_text(), max(0, offset)), ensure_ascii=False)

    # ═════════════════════════════════════════════════════════ running a tool
    def call_tool(self, name: str, args: dict) -> str:
        """Run one tool and return what it said. Blocking; never raises."""
        t0 = time.monotonic()
        try:
            if name in self._inline:
                result = self._inline[name](args)
            elif self.actions.has(name):
                result = self._run_action(name, args)
            elif self.plugins.has(name):
                result = (
                    self.plugins.run(name, args, player=self.ui, session_memory=None) or "Done."
                )
            else:
                result = f"Unknown tool: {name}"
        except Exception as e:
            log.exception("tool %s failed", name)
            self.ui.write_log(f"ERR: {name} — {str(e)[:120]}")
            result = f"Tool '{name}' failed: {e}"
        log.info(
            "tool %s took %.0f ms -> %s", name, (time.monotonic() - t0) * 1000, str(result)[:80]
        )
        return str(result) if result is not None else "Done."

    def _run_action(self, name: str, args: dict) -> str:
        args = dict(args)
        current = getattr(self.ui, "current_file", None)
        # file_processor: fall back to the file the user dropped in the upload box
        if name == "file_processor" and not args.get("file_path") and current:
            args["file_path"] = current
        # dev_agent: a folder in the upload box is where the work goes (decided here,
        # not left to the model — see Mark-LVIII's notes in this exact spot)
        if (
            name == "dev_agent"
            and not args.get("folder")
            and current
            and Path(current).is_dir()
            and str(args.get("mode") or "").lower() != "status"
        ):
            args["folder"] = current
            args["mode"] = "improve"
        ctx = {
            "player": self.ui,
            "speak": self.client.say,
            "response": None,
            "session_memory": None,
        }
        result = self.actions.run(name, args, ctx) or "Done."
        # mirror web results to the on-screen content panel
        if name == "web_search" and not result.startswith(("No results", "Search failed")):
            mode = args.get("mode", "search")
            query = args.get("query") or ", ".join(args.get("items", []) or [])
            label = f"{mode.upper()} — {query[:38]}" if query else mode.upper()
            self.ui.show_content(label, self._outcome.unwrap(result))
        return result

    def tool_catalog(self) -> list[dict]:
        """Every tool a plugin could route work to (see Mark-LVIII's screen agent)."""
        try:
            return self.actions.get_tool_declarations() + self.plugins.get_tool_declarations()
        except Exception as e:
            log.warning("tool catalog: %s", e)
            return []

    def run_tool_for_plugin(self, name: str, parameters: dict) -> str:
        parameters = parameters or {}
        try:
            if self.actions.has(name):
                return self.actions.run(name, parameters, {"player": self.ui})
            if self.plugins.has(name):
                return self.plugins.run(name, parameters, player=self.ui, session_memory=None)
        except Exception as e:
            return self._outcome.failed(name, f"the tool raised an error: {e}")
        return self._outcome.failed(name, "no tool with this name is available")

    # ── the tools Mark kept inside its own engine ─────────────────────────────
    def _t_save_memory(self, a: dict) -> str:
        key, value = a.get("key", ""), a.get("value", "")
        if key and value:
            self._mm.update_memory({a.get("category", "notes"): {key: {"value": value}}})
        return "ok"

    def _t_recall_memory(self, a: dict) -> str:
        return self._mm.search_memory(a.get("query", ""), limit=8)

    def _t_undo(self, a: dict) -> str:
        if str(a.get("action", "")).lower().strip() == "list":
            items = self._undo.history()
            if not items:
                return "I have not changed anything I can undo yet."
            return "Things I can undo, most recent first:\n" + "\n".join(
                f"{i + 1}. {t}" for i, t in enumerate(items)
            )
        return self._undo.undo_last()

    def _t_close_camera(self, _a: dict) -> str:
        self.ui.stop_camera_stream()
        return "Camera closed."

    def _t_system_status(self, _a: dict) -> str:
        return str(self._get_system_status())

    def _t_manage_monitor(self, a: dict) -> str:
        action = str(a.get("action", "")).lower().strip()
        topic = str(a.get("topic", "")).strip()
        if action == "add" and topic:
            return self._add_monitor(topic)
        if action == "remove" and topic:
            return self._remove_monitor(topic)
        if action == "list":
            topics = self._list_monitors()
            return (
                ("Monitoring: " + ", ".join(topics)) if topics else "No topics are being monitored."
            )
        return "Specify action (add/remove/list) and a topic."

    def _t_shutdown(self, _a: dict) -> str:
        self.ui.write_log("SYS: Shutdown requested.")

        def later() -> None:
            time.sleep(8.0)  # let the goodbye be heard
            self._save_session_summary(timeout=10)
            if self._on_shutdown:
                self._on_shutdown()

        threading.Thread(target=later, daemon=True, name="mark-shutdown").start()
        return "Shutting down in a few seconds. Say a brief, natural goodbye to the user now."

    def _t_screen_process(self, a: dict) -> str:
        """Look at the screen or the webcam. The image goes to a Gemini vision
        call here and the *description* goes back to the voice model, because the
        agent's realtime session takes audio and text, not still images."""
        now = time.monotonic()
        with self._lock:
            if self._vision_busy or now - self._vision_last < 4.0:
                return (
                    "Vision is still processing the previous request. I will not call this again."
                )
            self._vision_busy, self._vision_last = True, now
        try:
            from google.genai import types as gtypes

            from actions.screen_processor import _capture_camera, _capture_screen
            from core import gemini

            angle = str(a.get("angle", "screen")).lower()
            question = a.get("text") or "What do you see?"
            if angle == "camera":
                image, mime = _capture_camera()
                self.ui.start_camera_stream()
                what = "a webcam frame: it shows the USER and their room"
            else:
                image, mime = _capture_screen()
                what = "a screen capture: it shows the user's COMPUTER, not a photo of the user"
            prompt = (
                f"This image is {what}. {question}\n"
                "Answer in plain sentences that can be spoken aloud: concrete, short, no markdown."
            )
            response = gemini.call(
                [gtypes.Part.from_bytes(data=image, mime_type=mime), prompt],
                tier=gemini.SMART,
                timeout_ms=40_000,
                vision=True,
            )
            text = (getattr(response, "text", "") or "").strip() if response is not None else ""
            if not text:
                return "I could not analyse the image just now."
            return self._outcome.untrusted("screen" if angle != "camera" else "camera", text)
        finally:
            with self._lock:
                self._vision_busy = False

    # ═══════════════════════════════════════════════════════════ the context
    def context_text(self) -> str:
        """What the agent appends to its own prompt: the date, who the user is, what
        is remembered, and Mark-LVIII's tool-use guidance for the tools offered."""
        from memory.config_manager import load_api_keys

        cfg = load_api_keys()
        self._assistant_name = (cfg.get("assistant_name") or "JARVIS").strip()
        user_name = (cfg.get("user_name") or "").strip()

        now = datetime.now().strftime("%A, %B %d, %Y — %I:%M %p")
        parts = [
            "# Desktop context (supplied by the app this assistant lives in)",
            f"[CURRENT DATE & TIME]\nRight now it is: {now}\nUse this to calculate exact times for reminders.",
            f"[IDENTITY]\nYour name is {self._assistant_name}. Always refer to yourself as "
            f"{self._assistant_name}."
            + (f"\nADDRESS: Always call the user '{user_name}'." if user_name else ""),
        ]
        try:
            mem = self._mm.format_memory_for_prompt(self._mm.load_memory())
            if mem:
                parts.append(mem)
        except Exception as e:
            log.warning("memory not available: %s", e)

        try:
            template = (ROOT / "core" / "prompt.txt").read_text(encoding="utf-8")
            sections = split_prompt_sections(template)
            values = {
                "assistant_name": self._assistant_name,
                "platform": f"{platform.system()} {platform.release()}".strip(),
                "capabilities": describe_tools(list(self._decls.values())),
                "limits": self._describe_limits(),
            }
            for name in _KEEP_SECTIONS:
                body = sections.get(name)
                if body:
                    for k, v in values.items():
                        body = body.replace("{" + k + "}", v)
                    parts.append(f"[{name}]\n{body}")
        except Exception as e:
            log.warning("tool guidance not available: %s", e)
        return "\n\n".join(parts)

    def _describe_limits(self) -> str:
        out = [
            "- Anything not listed above is outside your reach. Say so in one clause and offer the "
            "nearest thing you can actually do — never mime an action you cannot take, and never "
            "report a result you did not get.",
            "- You act on this computer only, through the tools listed above.",
            "- You remember what is in the memory block and what has been said this session. "
            "Anything else you were told before is gone unless it was saved.",
            "- Your sight is not continuous: you see nothing until you call screen_process, and "
            "then only that single moment.",
            "- You hear nothing while the microphone is muted, and you cannot unmute it yourself.",
        ]
        try:
            from core import platform_support

            out.extend(platform_support.describe_for_model(platform_support.detect()))
        except Exception as e:
            log.debug("platform notes unavailable: %s", e)
        return "\n".join(out)

    # ═════════════════════════════════════════════ talking to the conversation
    def plugin_say(self, instruction: str) -> None:
        """Plugins' mid-task speech channel."""
        self.client.say(instruction)

    def _on_turn(self, who: str, text: str) -> None:
        if not text:
            return
        if who == "user":
            self._flush_reply()
            self._session_log.append(f"User: {text}")
            self._dash_log("user", text)
        else:
            self._assistant_reply.append(text)

    def _flush_reply(self) -> None:
        if self._assistant_reply:
            text = " ".join(self._assistant_reply).strip()
            self._assistant_reply = []
            if text:
                self._session_log.append(f"{self._assistant_name}: {text}")
                self._dash_log("jarvis", text)

    def _speaking_ok(self, quiet_for: float = 10.0) -> bool:
        return (
            self.client.ready_to_speak()
            and not self._inputlock.held()
            and self.client.seconds_since_user_speech() >= quiet_for
        )

    # ── routines ──────────────────────────────────────────────────────────────
    def _routine_ready(self) -> bool:
        return self.client.ready_to_speak() and not self._inputlock.held()

    def _routine_say(self, text: str) -> None:
        self.plugin_say(
            "[REMINDER — the user asked earlier to be reminded of this now]\n"
            f"{text}\n"
            "Remind them now, briefly, in the language they speak with you. Do not call any tools."
        )

    def _routine_builtin(self, name: str, options: dict) -> None:
        if not self.client.agent_connected:
            raise RuntimeError("the assistant is not connected")
        if name == "briefing":
            self._spawn(lambda: self._briefing(options), "mark-briefing")
        elif name == "checkin":
            self._spawn(lambda: self._checkin(options), "mark-checkin")
        elif name == "news_watch":
            self._spawn(self._news_watch, "mark-news")
        else:
            raise ValueError(f"unknown built-in routine '{name}'")

    def _after_unlock(self) -> None:
        """The input lock was let go: now is when the user arrived."""
        self.client.refresh_mic()
        poke = getattr(self._routines, "poke", None)
        if callable(poke):
            with contextlib.suppress(Exception):
                poke()

    def _agent_ready(self) -> None:
        """The agent is up and listening (each new room)."""
        if self._routines is not None:
            with contextlib.suppress(Exception):
                self._routines.session_started(True)
        else:
            self._spawn(self._briefing_fallback, "mark-briefing")

    def _briefing_fallback(self) -> None:
        from memory.config_manager import get_brief_enabled

        if get_brief_enabled() and not getattr(self, "_briefed", False):
            self._briefed = True
            self._briefing({})

    # ── the morning briefing ──────────────────────────────────────────────────
    def _identity_value(self, key: str) -> str:
        entry = (self._mm.load_memory().get("identity") or {}).get(key, {})
        return (entry.get("value", "") if isinstance(entry, dict) else str(entry)).strip()

    def _wait_until_quiet(self, timeout: float) -> bool:
        """Wait for the agent to finish whatever it is saying."""
        end = time.monotonic() + timeout
        time.sleep(1.5)  # let the state flip to "speaking" first
        while time.monotonic() < end and not self._stop.is_set():
            if self.client.ready_to_speak():
                time.sleep(0.6)
                return True
            time.sleep(0.3)
        return False

    def _briefing(self, options: dict | None) -> None:
        """Two phases, as in Mark-LVIII: an instant greeting, then the news (fetched
        while the greeting plays) summarised in one sentence."""
        from actions.web_search import _news as fetch_news

        options = options or {}
        lang, name = self._identity_value("language"), self._identity_value("name")
        want_news = options.get("news", True) is not False
        topic = str(options.get("news_topic") or "").strip() or "top world news today"
        extra = str(options.get("extra") or "").strip()

        holder: dict[str, str] = {}
        news_thread = None
        if want_news:
            news_thread = threading.Thread(
                target=lambda: holder.__setitem__("text", fetch_news(topic) or ""), daemon=True
            )
            news_thread.start()

        last = self._mm.pop_last_session()
        session_clause = ""
        if last:
            try:
                days = (datetime.now() - datetime.strptime(last["date"], "%Y-%m-%d")).days
                when = (
                    "earlier today"
                    if days == 0
                    else "yesterday"
                    if days == 1
                    else f"{days} days ago"
                )
            except Exception:
                when = "last time"
            session_clause = f" Also briefly and naturally mention that {when}: {last['summary']}"

        lang_clause = (
            f" Speak this greeting in {lang}, then follow the user's own language from their "
            "first reply onward."
            if lang
            else ""
        )
        name_clause = f" Address the user as {name}." if name else ""
        self.client.say(
            f"Greet the user warmly, mention it is {datetime.now().strftime('%H:%M')}"
            f"{', and say you are fetching the news now' if want_news else ''}.{session_clause} "
            f"Keep it to 2 short sentences max. Do not call any tools.{lang_clause}{name_clause}"
        )
        if not want_news and not extra:
            return

        self._wait_until_quiet(timeout=25)
        news_text = ""
        if news_thread is not None:
            news_thread.join(timeout=8)
            news_text = holder.get("text", "")
        if self._stop.is_set():
            return

        lang_str = (
            f" Speak in {lang} unless the user has since spoken another language, in which case "
            "use theirs."
            if lang
            else ""
        )
        extra_clause = (
            f"\n\nThen also do this, which the user asked to be part of their briefing: {extra} — "
            "you may use tools for it."
            if extra
            else ""
        )
        no_tools = "" if extra else " Do not call any tools."
        failed = (not news_text) or news_text.startswith(
            ("No news found", "Search failed", "Please provide")
        )
        if not want_news:
            prompt = (
                f"[BRIEFING] The user asked for this to be part of their briefing: {extra} — do it "
                f"now, using tools if it needs them.{lang_str}"
            )
        elif not failed:
            self.ui.show_content(
                "NEWS — top world news today" if topic == "top world news today" else "NEWS",
                news_text,
            )
            prompt = (
                f"[BRIEFING] Here are today's news headlines ({topic}):\n{news_text[:6000]}\n\n"
                "Pick ONE headline, summarise it in one sentence, then say the full list is "
                f"displayed on screen.{no_tools}{extra_clause}{lang_str}"
            )
        else:
            self.ui.write_log(f"SYS: News unavailable — backend returned: {news_text[:120]!r}")
            prompt = (
                "News headlines could not be fetched right now. "
                f"Let the user know briefly.{extra_clause}{lang_str}"
            )
        self.client.say(prompt)

    def _checkin(self, options: dict) -> None:
        self._proactive.mark_triggered()
        try:
            memory = self._mm.load_memory()
            monitors = self._list_monitors()
            recent = self._session_log[-8:]
            prompt = self._proactive.build_prompt(
                memory=memory,
                monitors=monitors or None,
                recent_turns=recent or None,
                focuses=[str(f) for f in (options.get("focuses") or []) if str(f).strip()] or None,
            )
            self.client.say(prompt)
        except Exception as e:
            log.warning("check-in failed: %s", e)

    def _news_watch(self) -> None:
        try:
            alerts = self._monitor_check_all()
            if not alerts:
                return
            lang = self._identity_value("language") or "English"
            for alert in alerts:
                if self._stop.is_set() or not self.client.agent_connected:
                    return
                self.client.say(
                    f"{alert}\n\nInform the user about this development naturally in {lang}. "
                    "One brief sentence only."
                )
                time.sleep(6)
        except Exception as e:
            log.warning("news watch failed: %s", e)

    # ── monitors / proactive (only when the routine engine could not load) ────
    def _system_monitor_loop(self) -> None:
        while not self._stop.wait(10):
            try:
                alert = self._sys_monitor.check()
                if alert and self._speaking_ok(10):
                    self.client.say(alert)
            except Exception as e:
                log.debug("system monitor: %s", e)

    def _background_monitor_loop(self) -> None:
        if self._stop.wait(300):
            return
        while True:
            try:
                if self._speaking_ok(30):
                    self._news_watch()
            except Exception as e:
                log.debug("background monitor: %s", e)
            if self._stop.wait(1800):
                return

    def _proactive_loop(self) -> None:
        while not self._stop.wait(60):
            try:
                if not self.client.ready_to_speak():
                    continue
                last_speech = time.monotonic() - self.client.seconds_since_user_speech()
                if self._proactive.should_trigger(last_speech):
                    self._checkin({})
            except Exception as e:
                log.debug("proactive: %s", e)

    # ═══════════════════════════════════════════════════════ session summary
    def _save_session_summary(self, timeout: float = 12) -> None:
        self._flush_reply()
        log_lines = self._session_log
        if len(log_lines) < 3:
            return
        self._session_log = []
        lang = self._identity_value("language") or "English"
        prompt = (
            f"Summarize this conversation in 1-2 sentences in {lang}. Focus on what the user "
            "accomplished or discussed. Output ONLY the summary text, nothing else:\n\n"
            + "\n".join(log_lines[-40:])
        )
        result: dict[str, str] = {}

        def work() -> None:
            try:
                from core import gemini

                result["s"] = gemini.text(prompt, gemini.SMART, None, 30_000) or ""
            except Exception as e:
                log.warning("session summary failed: %s", e)

        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(timeout)
        if result.get("s"):
            self._mm.save_session_summary(result["s"], lang)

    # ═══════════════════════════════════════════════════ phone dashboard
    def _make_remote_key(self):
        """Called from the Qt thread when the user presses REMOTE CONTROL."""
        if self._dashboard is None:
            self.ui.write_log(
                'SYS: Dashboard unavailable. Run: pip install fastapi "uvicorn[standard]" cryptography'
            )
            return None
        try:
            from dashboard.server import PORT, SECURE_PORT, fix_network_access

            threading.Thread(
                target=fix_network_access,
                args=(PORT, SECURE_PORT),
                daemon=True,
                name="dashboard-fw",
            ).start()
        except Exception as e:
            log.debug("firewall check skipped: %s", e)
        key = self._dashboard.new_key()
        url = self._dashboard.get_url()
        manual = self._dashboard.get_manual_url()
        return (
            url,
            key,
            f"{url}/auto-login?key={key}",
            manual,
            getattr(self._dashboard, "_bind_error", "") or "",
        )

    def _dashboard_thread(self) -> None:
        try:
            from dashboard.server import DashboardServer
        except Exception as e:
            log.info("dashboard disabled: %s", e)
            return
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._dash_loop = loop
        try:
            dash = DashboardServer()
            dash.set_connect_callback(
                lambda: (
                    self.ui.write_log("SYS: Phone connected via Remote Dashboard."),
                    self.ui.notify_phone_connected(),
                )
            )
            self._dashboard = dash
            keep = [
                loop.create_task(dash.serve()),
                loop.create_task(self._dashboard_commands(dash)),
            ]
            loop.run_forever()
            del keep
        except Exception as e:
            log.warning("dashboard stopped: %s", e)
            self._dashboard = None
        finally:
            with contextlib.suppress(Exception):
                loop.close()

    async def _dashboard_commands(self, dash) -> None:
        """Typed commands from the phone go to the assistant like typed commands here."""
        while True:
            try:
                text = await asyncio.wait_for(dash._command_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except Exception:
                await asyncio.sleep(0.5)
                continue
            if not text:
                continue
            # a command from the web would walk round Face Lock's lock: refuse
            if self._inputlock.held():
                log.info("dashboard command refused: this computer is locked")
                continue
            self.ui.write_log(f"[Web]: {text}")
            self.client.send_text(text)

    def _dash_log(self, speaker: str, text: str) -> None:
        dash, loop = self._dashboard, self._dash_loop
        if dash is None or loop is None or not loop.is_running():
            return
        msg = {"type": "log", "speaker": speaker, "text": text, "ts": datetime.now().isoformat()}
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(dash.broadcast(msg), loop)
