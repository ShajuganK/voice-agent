"""Shared test setup: project root on sys.path, and no real credentials."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "agent"):  # `import agent` resolves to agent/agent.py
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Qt must never try to open a window during tests.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
