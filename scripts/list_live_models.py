"""List the Gemini models your GOOGLE_API_KEY can use for live voice.

    python scripts/list_live_models.py

Prints the model names that support the Live (bidiGenerateContent) API. Put one in
.env.local as  GEMINI_LIVE_MODEL=<name>.  The key is read from .env.local / the
environment and is never printed.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice import settings

URL = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"


def live_models(payload: dict) -> list[str]:
    """Model ids (without the 'models/' prefix) that support the Live API."""
    out = []
    for m in payload.get("models", []):
        if "bidiGenerateContent" in (m.get("supportedGenerationMethods") or []):
            out.append(str(m.get("name", "")).removeprefix("models/"))
    return sorted(x for x in out if x)


def main() -> int:
    settings.load_env()
    import os

    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        print("No GOOGLE_API_KEY found. Put it in .env.local first.")
        return 2
    req = urllib.request.Request(URL, headers={"x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        print(f"Google answered HTTP {e.code}. 400/403 usually means the key is invalid or")
        print("not enabled for the Gemini API; check it at https://aistudio.google.com/apikey")
        return 1
    except OSError as e:
        print(f"Could not reach Google: {e}")
        return 1

    names = live_models(payload)
    if not names:
        print("This key can see no Live-capable models.")
        return 1
    print("Models your key can use for live voice:\n")
    for n in names:
        print("  ", n)
    print("\nTo choose one, add this line to .env.local:")
    print(f"  GEMINI_LIVE_MODEL={names[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
