"""voice/protocol.py — the LiveKit-agent wire protocol, as pure functions.

Everything here is the HUD's reading of what ``livekit-agents`` puts on the wire
(constants copied from ``livekit/agents/types.py``). No Qt, no LiveKit import:
that is what makes it testable without a server.

* Agent state lives in the agent participant's attribute ``lk.agent.state``.
* Transcripts arrive as text streams on topic ``lk.transcription``; each stream
  is one *segment* with a ``lk.segment_id``. The user's own words are published
  by the agent *on behalf of* the user, so the sender identity tells you whose
  words they are.
* Typed input goes the other way on topic ``lk.chat``.
"""

from __future__ import annotations

import re
from collections import OrderedDict

TOPIC_TRANSCRIPTION = "lk.transcription"
TOPIC_CHAT = "lk.chat"

ATTR_AGENT_STATE = "lk.agent.state"
ATTR_SEGMENT_ID = "lk.segment_id"
ATTR_FINAL = "lk.transcription_final"

# RPC the HUD calls on the agent (registered in agent/agent.py).
RPC_INTERRUPT = "interrupt"

# RPC the HUD offers to the agent (Mark-LVIII's tools and context; see voice/mark_host.py
# and agent/mark_bridge.py — the agent keeps its own copy of these names, and
# tests/test_mark_bridge.py checks the two agree).
RPC_TOOL_LIST = "mark.tools"
RPC_TOOL_DECL = "mark.tool"
RPC_TOOL_CALL = "mark.call"
RPC_CONTEXT = "mark.context"
# RPC the agent offers to the HUD: say something (the model phrases it).
RPC_SAY = "say"
# LiveKit's RPC payloads are limited to 15 KiB; stay well under it.
RPC_MAX_BYTES = 14_000


def clip_utf8(text: str, limit: int, marker: str = "\n…[truncated]") -> str:
    """``text`` cut to at most ``limit`` UTF-8 bytes, never in the middle of a character."""
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    keep = max(0, limit - len(marker.encode("utf-8")))
    return raw[:keep].decode("utf-8", errors="ignore") + marker


def hud_state(agent_state: str | None, muted: bool) -> str | None:
    """Map a LiveKit agent state to one of the HUD's state names.

    Returns ``None`` when the state should be left alone. The mic being muted
    wins over "listening"/"idle"/"thinking" (the HUD keeps showing MUTED), but
    never over "speaking": when the assistant is talking, that is what the
    avatar should show, exactly as Mark-LVIII's own engine behaved.
    """
    s = (agent_state or "").strip().lower()
    if not s:
        return None
    if s == "speaking":
        return "SPEAKING"
    if muted:
        return "MUTED"
    return {
        "initializing": "INITIALISING",
        "idle": "LISTENING",
        "listening": "LISTENING",
        "thinking": "THINKING",
    }.get(s)


class FinalOnce:
    """Remember which segment ids were already printed, bounded in size.

    The user's transcript is re-published as it grows (same segment id, final
    flag false) and once more when the turn ends (final true). The log must
    show it once, at the end.
    """

    def __init__(self, limit: int = 128) -> None:
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._limit = limit

    def first_final(self, segment_id: str, final: bool) -> bool:
        if not final or not segment_id:
            return False
        if segment_id in self._seen:
            return False
        self._seen[segment_id] = None
        while len(self._seen) > self._limit:
            self._seen.popitem(last=False)
        return True


# A sentence ends at ". ! ? …" (or the Devanagari danda) followed by whitespace and
# then something that does not start in lower case — "e.g. a hammer" continues,
# "Fine. Next" ends. Scripts without case (Tamil, Hindi, Japanese) always pass
# the "not lower case" test, so they split normally.
_SPACED_END = re.compile(r"""([.!?…।]+["'”’)\]]*)\s+""")
# Full-width terminators are not followed by a space in Japanese/Chinese.
_WIDE_END = re.compile(r"""([。！？]+[」』”’)\]]*)""")


class SentenceChunker:
    """Cut a streaming reply into log-sized pieces at sentence boundaries.

    The HUD log types each line out, so one line per word would be unreadable
    and one line for a two-minute explanation would arrive only when the
    assistant has finished speaking. This holds text until it has at least
    ``min_chars`` and then releases it at the next completed sentence (a
    terminator, whitespace, then a character that is not lower case — a trailing
    "." might be "e.g.", so it waits to see what follows). ``max_chars`` is a
    safety valve for text with no usable punctuation — it cuts at a space.
    """

    def __init__(self, min_chars: int = 140, max_chars: int = 420) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buf = ""

    def feed(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self._buf = self._buf[:cut].strip(), self._buf[cut:].lstrip()
            if piece:
                out.append(piece)
        return out

    def flush(self) -> str | None:
        piece, self._buf = self._buf.strip(), ""
        return piece or None

    def _boundaries(self) -> list[int]:
        buf, found = self._buf, []
        for m in _SPACED_END.finditer(buf):
            nxt = buf[m.end() : m.end() + 1]
            if nxt and not nxt.islower():
                found.append(m.end(1))
        found += [m.end(1) for m in _WIDE_END.finditer(buf) if m.end(1) < len(buf)]
        return sorted(found)

    def _find_cut(self) -> int | None:
        for end in self._boundaries():
            if end >= self.min_chars:
                return end
        if len(self._buf) >= self.max_chars:
            space = self._buf.rfind(" ", 0, self.max_chars)
            return space if space > 0 else self.max_chars
        return None
