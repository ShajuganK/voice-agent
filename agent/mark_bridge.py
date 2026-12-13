"""The agent's side of the Mark-LVIII bridge.

Mark-LVIII's abilities (opening apps, controlling files, reminders, memory, the
screen, plugins ...) are code that has to run on the user's own computer, inside the
desktop HUD. The jarviz agent may run anywhere, so it never imports that code. It
asks the HUD, over LiveKit RPC, which tools exist, offers them to the model, and
forwards every tool call back to the HUD to be carried out there.

    model ──calls──► agent (this module) ──RPC "mark.call"──► HUD runs the action
    model ◄─result── agent               ◄──────────────────── HUD returns text

The HUD side is voice/mark_host.py + voice/client.py. The RPC names below must match
voice/protocol.py (tests/test_mark_bridge.py checks it).

If the HUD does not answer (a different front-end, the HUD predates this bridge),
``load()`` returns nothing and the agent carries on with only its own tools.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from livekit import rtc
from livekit.agents import RunContext, function_tool

logger = logging.getLogger("agent.mark_bridge")

RPC_TOOL_LIST = "mark.tools"
RPC_TOOL_DECL = "mark.tool"
RPC_TOOL_CALL = "mark.call"
RPC_CONTEXT = "mark.context"
RPC_SAY = "say"

# LiveKit RPC payloads are limited to 15 KiB.
MAX_REQUEST_BYTES = 14_000
# Some tools legitimately run for minutes (the coding agent, big downloads).
TOOL_TIMEOUT = 300.0


class MarkBridge:
    def __init__(self, room: rtc.Room, hud_identity: str) -> None:
        self._room = room
        self._hud = hud_identity

    # ── plumbing ─────────────────────────────────────────────────────────────
    async def _rpc(self, method: str, payload: str = "", timeout: float = 15.0) -> str:
        return await self._room.local_participant.perform_rpc(
            destination_identity=self._hud,
            method=method,
            payload=payload,
            response_timeout=timeout,
        )

    async def _rpc_retry(self, method: str, payload: str = "", *, wait: float = 12.0) -> str:
        """The HUD registers its handlers right after connecting; the agent can be
        a little faster. Retry 'unsupported method' for a few seconds."""
        loop = asyncio.get_running_loop()
        end = loop.time() + wait
        while True:
            try:
                return await self._rpc(method, payload)
            except rtc.RpcError as e:
                unsupported = e.code == rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD
                if unsupported and loop.time() < end:
                    await asyncio.sleep(0.5)
                    continue
                raise

    # ── what the HUD can do ──────────────────────────────────────────────────
    async def load(self) -> tuple[list[Any], str]:
        """Returns ``(tools, context_text)``; both empty if the HUD has no bridge."""
        try:
            names = json.loads(await self._rpc_retry(RPC_TOOL_LIST))
        except Exception as e:
            logger.info("HUD tool bridge not available (%s); using the agent's own tools", e)
            return [], ""

        tools: list[Any] = []
        for name in names:
            try:
                decl = json.loads(await self._rpc(RPC_TOOL_DECL, str(name)))
                tools.append(self._make_tool(decl))
            except Exception as e:
                logger.warning("skipping HUD tool %r: %s", name, e)
        context = await self._load_context()
        logger.info("HUD tools loaded: %d", len(tools))
        return tools, context

    async def _load_context(self) -> str:
        """The memory / identity / guidance block, fetched in 14 KB pieces."""
        parts: list[str] = []
        offset = 0
        try:
            for _ in range(20):  # 280 KB at most
                page = json.loads(await self._rpc(RPC_CONTEXT, json.dumps({"offset": offset})))
                parts.append(page.get("text", ""))
                nxt = page.get("next")
                if nxt is None:
                    break
                offset = int(nxt)
        except Exception as e:
            logger.warning("could not load the HUD context: %s", e)
        return "".join(parts)

    def _make_tool(self, decl: dict[str, Any]):
        name = str(decl["name"])
        schema = {
            "name": name,
            "description": str(decl.get("description") or name),
            "parameters": decl.get("parameters") or {"type": "object", "properties": {}},
        }

        async def handler(raw_arguments: dict[str, object], context: RunContext) -> str:
            return await self.call(name, dict(raw_arguments or {}))

        return function_tool(handler, raw_schema=schema)

    async def call(self, name: str, args: dict[str, object]) -> str:
        payload = json.dumps({"name": name, "args": args}, ensure_ascii=False)
        if len(payload.encode("utf-8")) > MAX_REQUEST_BYTES:
            return (
                f"The request for '{name}' is too large to send to the user's computer. "
                "Ask for something smaller, or split it into parts."
            )
        try:
            return await self._rpc(RPC_TOOL_CALL, payload, timeout=TOOL_TIMEOUT)
        except rtc.RpcError as e:
            code = e.code
            if code == rtc.RpcError.ErrorCode.RESPONSE_TIMEOUT:
                return f"'{name}' did not finish in time. It may still be running on the computer."
            if code in (
                rtc.RpcError.ErrorCode.RECIPIENT_DISCONNECTED,
                rtc.RpcError.ErrorCode.RECIPIENT_NOT_FOUND,
            ):
                return "The desktop app is not connected, so that could not be done."
            if code == rtc.RpcError.ErrorCode.RESPONSE_PAYLOAD_TOO_LARGE:
                return f"'{name}' produced more output than could be sent back."
            return f"'{name}' failed: {e.message}"
        except Exception as e:  # never let a transport problem crash the conversation
            logger.exception("tool call %s failed", name)
            return f"'{name}' failed: {e}"
