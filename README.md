# JARVIZ HUD

A desktop voice assistant that you talk to. It combines two projects:

- **jarviz** supplies the voice. It is a [LiveKit Agents](https://docs.livekit.io/agents/) voice agent that uses Google Gemini's realtime model, with web search and a Playwright-driven browser.
- **Mark-LVIII** supplies everything else: a PyQt6 heads-up display (HUD), about 25 PC-control tools, long-term memory, reminders and routines, plugins and a phone dashboard.

You speak, the agent answers in a natural voice, and it can act on your computer for you. For example, you can say "open Notepad", "remind me at 5 to call Sam" or "what is my system status?", and it does it.

<p align="center">
  <img src="docs/hud.png" alt="JARVIZ HUD: system gauges on the left, the animated core in the middle, the conversation log and command box on the right" width="900">
</p>
 
<p align="center"><em>The HUD while the assistant is speaking: live system gauges (left), the animated core and state (centre), the conversation log and command box (right), and the dock with Setup, Controls, Look, Plugins, Memory and Screen (bottom).</em></p>

> **Status:** personal project. The automated tests pass, but it has **not** been run end to end against a live LiveKit server, a live Gemini session or Windows. Expect to fix a few things on first use. See [Known limits](#known-limits).

---

## Contents

- [How it works](#how-it-works)
- [Features](#features)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Using it](#using-it)
- [Project layout](#project-layout)
- [Plugins](#plugins)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Known limits](#known-limits)
- [Security](#security)
- [Credits and licence](#credits-and-licence)

---

## How it works

There are two programs. They talk to each other through a LiveKit room.

```
┌──────────────── your PC ────────────────┐      ┌── LiveKit ──┐      ┌──── agent worker ────┐
│  HUD (PyQt6)                            │      │             │      │  agent/agent.py      │
│   • face, waveform, log, panels         │ audio│  room       │audio │  Gemini realtime     │
│   • microphone + speaker                ├─────►│  jarviz-…   │◄────►│  web search, browser │
│                                         │ text │             │ text │                      │
│  MarkHost (voice/mark_host.py)          │◄────►│             │◄────►│  MarkBridge          │
│   • ~25 tools, memory, routines,        │ RPC  │             │ RPC  │  (agent/mark_bridge) │
│     plugins, dashboard                  │      │             │      │                      │
└─────────────────────────────────────────┘      └─────────────┘      └──────────────────────┘
```

1. **The HUD** joins a fresh LiveKit room, sends your microphone audio, plays the agent's voice and shows the conversation. By default it also starts the agent worker for you.
2. **The agent** (jarviz) listens, thinks with Gemini and speaks back.
3. **The tool bridge.** The agent asks the HUD which tools exist, using LiveKit RPC. It offers them to the model as voice-callable tools. When the model calls one, the agent forwards the call to the HUD, which runs the real action on your PC and returns the result.
4. **Going the other way.** When the HUD needs the assistant to say something (a reminder, the morning briefing, a system alert), it asks the agent to speak, and the model words it naturally.

Only a participant that LiveKit identifies as an **agent** may call the tools, because they control your files, apps and screen.

---

## Features

**Voice (from jarviz)**
- Realtime voice conversation with Gemini, with interruption and turn detection
- Noise cancellation (ai-coustics)
- Web search and a browser the assistant can drive (Playwright MCP)

**Control of your PC (from Mark-LVIII)**
- Open apps, manage files and windows, change system settings, computer control
- Reminders, messages, weather, flight search, YouTube, code helper and dev agent, file processor
- Screen and camera vision: Gemini describes what it sees and the assistant tells you
- System status and monitors, plus undo for actions it can reverse

**Memory and automation**
- Long-term memory (stored locally) and short summaries of past sessions
- Reminders, routines, background tasks, morning briefing, proactive check-ins, news watch, system alerts

**Interface**
- HUD with an animated face, waveform, conversation log, confirmation prompts and panels
- Phone dashboard (REMOTE CONTROL button) for typed commands from your phone
- Plugin loader: drop a plugin `.py` file into `plugins/` and it becomes a tool

---

## Requirements

- **Python 3.10 or newer** (3.13 was used during development)
- A **LiveKit** project: [LiveKit Cloud](https://cloud.livekit.io) (free tier available) or a self-hosted server
- A **Google AI Studio** API key with access to a Gemini Live model: <https://aistudio.google.com/apikey>
- **Node.js and Google Chrome** (only for the browser tools)
- A microphone and speakers

Windows is the main target. The code also has macOS and Linux paths, but those are less tested.

---

## Quick start

```bash
# 1. Get the code
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create and activate a virtual environment
python -m venv .venv
#   Windows PowerShell:   .venv\Scripts\Activate.ps1
#   Windows cmd:          .venv\Scripts\activate.bat
#   macOS / Linux:        source .venv/bin/activate

# 3. Install
pip install -r requirements.txt
#   (uv users:  uv sync --extra hud)

# 4. Add your keys
cp .env.example .env.local        # Windows: copy .env.example .env.local
#   then edit .env.local (see Configuration)

# 5. Check, then download the voice models once
python main.py --check
python main.py --download-models

# 6. Run
python main.py
```

On first launch you can also skip step 4 and enter your keys in the app: **SETUP → LIVEKIT & GEMINI KEYS**. The app writes `.env.local` for you.

---

## Configuration

Settings live in `.env.local` (git-ignored). Copy `.env.example` as a starting point.

| Variable | Required | Meaning |
|---|---|---|
| `LIVEKIT_URL` | yes | `wss://<your-project>.livekit.cloud` |
| `LIVEKIT_API_KEY` | yes | LiveKit API key |
| `LIVEKIT_API_SECRET` | yes | LiveKit API secret |
| `GOOGLE_API_KEY` | yes | Gemini API key (also read as `GEMINI_API_KEY`) |
| `GEMINI_LIVE_MODEL` | no | Gemini Live model name. Default `gemini-3.1-flash-live-preview` |
| `AGENT_MODE` | no | `embedded` (HUD starts the agent, default) or `external` |
| `JARVIZ_AGENT_NAME` | no | Must match the agent name in `agent/agent.py` (default `jarviz`) |
| `BROWSER_HEADLESS` | no | `true` or `false` (default `false`) |
| `BROWSER_CDP_PORT` | no | Chrome debugging port (default `9222`) |
| `HUD_LIPSYNC_LEAD_MS`, `HUD_BROWSER_FPS`, `HUD_AGENT_JOIN_TIMEOUT` | no | HUD tuning, see `.env.example` |

Mark's own settings (assistant name, your name, language, audio devices, morning brief) are stored in `config/api_keys.json`. The app manages that file, and it is git-ignored.

If you get a Gemini **404** error, your key does not have access to the model named in `GEMINI_LIVE_MODEL`. Run `python scripts/list_live_models.py` to list the models your key can use, then set one in `.env.local`.

---

## Using it

| Key | Action |
|---|---|
| `F4` | Mute or unmute the microphone |
| `F6` | Show the agent's browser pane |
| `F11` | Fullscreen |
| `Esc` | Interrupt the assistant |

You can also type in the HUD's command box, which sends text to the assistant.

Useful run options:

```bash
python main.py --external          # don't start the agent; connect to one already running
python main.py --check             # show what is configured
python main.py --download-models   # fetch turn-detector and noise-cancellation models
uv run agent/agent.py dev          # run the agent alone (no HUD)
```

Example things to say:
- "Open Chrome and search for Spring Boot tutorials."
- "Remind me in 20 minutes to stand up."
- "What's on my screen?"
- "Remember that my project deadline is Friday."
- "What is my system status?"

---

## Project layout

```
main.py              entry point (HUD + optional agent worker)
agent/               the LiveKit voice agent (jarviz)
  agent.py             session, prompt, Gemini realtime, greeting
  tools.py             web search and open-in-tab tools
  browser*.py          Playwright MCP browser and its video stream
  mark_bridge.py       turns the HUD's tools into agent tools (RPC)
voice/               the HUD's LiveKit client
  client.py            joins the room, audio, transcripts, state, RPC
  mark_host.py         Mark's tools, memory, routines, dashboard, briefing
  inline_tools.py      declarations of Mark's 8 built-in tools
  protocol.py          shared names and limits for the RPC link
  agent_process.py     starts and stops the agent worker
  settings.py          .env.local loading and saving
actions/             Mark's action tools (apps, files, computer, web, ...)
core/ memory/        Mark's services: memory, routines, tasks, confirmations, ...
gui/ ui.py           the PyQt6 HUD
dashboard/           phone dashboard server
plugins/             drop-in plugins (see below)
scripts/             helper scripts (list Gemini models)
tests/               automated tests
scenarios.yaml       jarviz's LiveKit simulation scenarios
```

---

## Plugins

Put a plugin `.py` file in `plugins/` and restart the app. It is loaded and offered to the assistant as a tool. Start from `plugins/_template.py`. Missing optional dependencies disable only that plugin, not the app.

Face Lock (an Academy plugin from Mark-LVIII) is **not** included in this repository. The input-lock hook it uses is present, so it will work if you add that plugin yourself.

---

## Tests

```bash
pip install pytest pytest-asyncio ruff   # or: uv sync --extra hud
pytest                                   # about 150 tests, no network or keys needed
ruff check . && ruff format --check .
```

What the tests cover: the protocol, tokens and settings, lip-sync maths, the agent's construction, the HUD (headless), and the tool bridge. The bridge tests run the HUD side and the agent side against a fake RPC transport and check every tool's schema against the Gemini plugin's own validation.

What they do **not** cover: a real LiveKit server, a real microphone, a live Gemini session, or Windows-specific behaviour.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` on start | The venv is not active, or you installed into a different one. Activate it and run `pip install -r requirements.txt`. |
| Gemini **HTTP 404** in the log | The model name is not available to your key. Run `python scripts/list_live_models.py` and set `GEMINI_LIVE_MODEL`. |
| "The agent worker stopped" | Open `logs/agent.log`. A leftover worker holding port 8081 is cleaned automatically; if not, end the stale `python` process. |
| "Still needed: LIVEKIT_URL…" | A key is missing. Run `python main.py --check` and fill the missing ones. |
| No sound or no microphone | Choose the device in **SETUP → AUDIO DEVICES**. |
| Phone dashboard does not open | Install `fastapi`, `uvicorn[standard]` and `cryptography` (already in `requirements.txt`), and allow the port through your firewall. |

---

## Known limits

- **Tool results are capped at about 14 KB.** LiveKit RPC allows 15 KiB per message. Longer output is cut with a `[truncated]` marker. A single tool call times out after 5 minutes.
- **The HUD must be open for the tools to work,** because they run on your PC. An agent deployed alone (for example in Docker or LiveKit Cloud) has the voice and browser tools only.
- **Not included from Mark-LVIII:** its own Gemini Live engine, local speech-to-text and text-to-speech, the providers panel, the wake word and the phone's live-audio relay. The jarviz voice method replaces them.
- Changing the voice or audio device reconnects and starts a new session.
- Tools that take a screenshot or camera frame describe the image in text; the voice model does not receive raw images.

---

## Security

- Secrets are kept in `.env.local` and `config/api_keys.json`, both git-ignored. **Never commit them.** If a key was ever committed or shared, delete it at the provider and create a new one.
- The HUD creates its LiveKit access token locally with your API secret. That is fine for a personal desktop app. Do not publish a build that contains the secret.
- The assistant can control your files, apps and screen. Only the agent in your own room is allowed to call those tools. Destructive actions ask for confirmation in the HUD.
- The browser tools are limited by an allow-list (`BROWSER_ALLOWED_TOOLS`), and code-execution tools stay blocked.
- The phone dashboard uses HTTPS with a self-signed certificate and a pairing code. Use it only on a network you trust.

---

## Credits and licence

- **jarviz**: the LiveKit voice agent (`agent/`). No licence file was included in the copy used here, so check the original project's terms before redistributing.
- **Mark-LVIII**: the HUD, tools, memory, routines and dashboard. Licensed **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. The licence text is in `LICENSE.mark-lviii`.
- Built on [LiveKit Agents](https://github.com/livekit/agents), [Google Gemini](https://ai.google.dev/), [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) and [Playwright](https://playwright.dev/).

Because it includes Mark-LVIII code, **this combined project is non-commercial** under CC BY-NC 4.0.