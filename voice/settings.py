"""voice/settings.py — where the LiveKit and Gemini credentials come from.

Both halves of this project read the same file, ``.env.local`` in the project
root (the convention jarviz already used): the agent worker loads it on start
and the HUD loads it here. Nothing in this module ever prints a secret.

Public surface
--------------
``load_env()``              read ``.env.local`` into ``os.environ`` (never overrides
                            a variable the shell already set)
``livekit_configured()``    are URL + key + secret all present?
``missing_for_agent()``     names of what an *embedded* agent still needs
``save_env_values(d)``      merge keys into ``.env.local``, keep comments/others
``normalize_url(u)``        http(s):// -> ws(s)://, reject anything else
``mint_token(...)``         a LiveKit access token that also dispatches the agent
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import secrets
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env.local"

LIVEKIT_KEYS = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
AGENT_KEYS = ("GOOGLE_API_KEY",)

# The name the agent registers under (see agent/agent.py). Explicit dispatch:
# the agent only joins rooms that ask for it by name, which is what lets one
# LiveKit project serve several agents.
AGENT_NAME = os.getenv("JARVIZ_AGENT_NAME", "jarviz")

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


# ── reading ──────────────────────────────────────────────────────────────────
def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def read_env_file(path: Path | None = None) -> dict[str, str]:
    """Parse ``.env.local`` into a dict. Missing file -> empty dict."""
    path = path or ENV_FILE
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        if raw.lstrip().startswith("#"):
            continue
        m = _LINE.match(raw)
        if m:
            out[m.group(1)] = _unquote(m.group(2))
    return out


def load_env(path: Path | None = None) -> None:
    """Load ``.env.local`` into ``os.environ`` without overriding the shell."""
    for key, value in read_env_file(path).items():
        if value != "" and key not in os.environ:
            os.environ[key] = value


def get(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def livekit_configured() -> bool:
    return all(get(k) for k in LIVEKIT_KEYS)


def missing_for_agent() -> list[str]:
    """What an agent started by *this* app still lacks (empty list = fine)."""
    return [k for k in (*LIVEKIT_KEYS, *AGENT_KEYS) if not get(k)]


def saved_flags() -> dict[str, bool]:
    """Which of the four credentials are already set — for the setup panel, so
    it can say 'saved' without ever being handed the secret itself."""
    return {k: bool(get(k)) for k in (*LIVEKIT_KEYS, *AGENT_KEYS)}


# ── writing ──────────────────────────────────────────────────────────────────
def save_env_values(values: dict[str, str], path: Path | None = None) -> None:
    """Merge ``values`` into ``.env.local``.

    * Keys not mentioned keep their line, order and any comment above them.
    * A value of ``""`` means "leave as is" — so the setup panel can leave a
      secret field blank without wiping the stored one.
    * The write is atomic (temp file + replace) and, on POSIX, the file is
      private to the user (0600) because it holds API secrets.
    * ``os.environ`` is updated too, so a running app sees the change at once.
    """
    path = path or ENV_FILE
    updates = {k: str(v).strip() for k, v in values.items() if str(v).strip() != ""}
    if not updates:
        return

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []

    seen: set[str] = set()
    out: list[str] = []
    for raw in lines:
        m = _LINE.match(raw)
        if m and not raw.lstrip().startswith("#") and m.group(1) in updates:
            key = m.group(1)
            out.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            out.append(raw)
    for key, value in updates.items():
        if key not in seen:
            out.append(f"{key}={value}")

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".env.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(out).rstrip("\n") + "\n")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass  # Windows: ACLs, not modes
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    os.environ.update(updates)


# ── LiveKit ──────────────────────────────────────────────────────────────────
def normalize_url(url: str) -> str:
    """Accept what people paste. ``https://x.livekit.cloud`` -> ``wss://...``."""
    url = (url or "").strip().rstrip("/")
    if not url:
        raise ValueError("LiveKit URL is empty")
    if url.startswith("https://"):
        url = "wss://" + url[len("https://") :]
    elif url.startswith("http://"):
        url = "ws://" + url[len("http://") :]
    if not url.startswith(("ws://", "wss://")):
        raise ValueError("LiveKit URL must start with wss:// (or ws:// for a local server)")
    return url


def new_room_name() -> str:
    """A fresh room per launch: every launch dispatches a fresh agent job."""
    return f"jarviz-{secrets.token_hex(4)}"


def new_identity() -> str:
    return f"hud-{secrets.token_hex(3)}"


def mint_token(
    *,
    identity: str,
    room: str,
    metadata: dict | None = None,
    agent_name: str | None = None,
    ttl_minutes: int = 60,
    api_key: str | None = None,
    api_secret: str | None = None,
) -> str:
    """A join token that *also* asks LiveKit to dispatch the agent into the room.

    The agent is dispatched when the room is created by this participant's
    connection, with ``metadata`` (voice etc.) delivered to the job.

    The key and secret stay on this machine — this is a personal desktop app.
    If you ever ship the HUD to other people, mint tokens on a server instead.
    """
    from livekit import api

    key = api_key or get("LIVEKIT_API_KEY")
    secret = api_secret or get("LIVEKIT_API_SECRET")
    if not key or not secret:
        raise ValueError("LIVEKIT_API_KEY / LIVEKIT_API_SECRET are not set")

    token = (
        api.AccessToken(key, secret)
        .with_identity(identity)
        .with_name("Sir")
        .with_ttl(_dt.timedelta(minutes=ttl_minutes))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .with_room_config(
            api.RoomConfiguration(
                agents=[
                    api.RoomAgentDispatch(
                        agent_name=agent_name or AGENT_NAME,
                        metadata=json.dumps(metadata or {}),
                    )
                ]
            )
        )
    )
    return token.to_jwt()
