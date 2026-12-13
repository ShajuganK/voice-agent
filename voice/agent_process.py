"""voice/agent_process.py — run the jarviz agent worker as a child process.

The voice brain (``agent/agent.py``) is a LiveKit *worker*: a separate process
that registers with LiveKit and is handed a job each time a room asks for it.
In the default "embedded" mode the HUD starts that worker for you and stops it
when the window closes; set ``AGENT_MODE=external`` to run it yourself (or on
LiveKit Cloud) and let the HUD be only a client.

The worker's output goes to ``logs/agent.log``. Only its errors are surfaced in
the HUD, and at most one every couple of seconds.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable

from voice.settings import ROOT

AGENT_SCRIPT = ROOT / "agent" / "agent.py"
LOG_DIR = ROOT / "logs"
PID_FILE = LOG_DIR / "agent.pid"

# Logged by livekit-agents (worker.py) once it has connected to LiveKit and can
# accept jobs. We wait for it before dispatching so the first request is not
# sent to an empty pool.
_READY_MARK = "registered worker"
_ERROR_MARKS = (" ERROR ", " CRITICAL ", "Traceback (most recent call last)")


class AgentWorker:
    def __init__(
        self,
        on_error: Callable[[str], None] | None = None,
        on_exit: Callable[[int], None] | None = None,
    ) -> None:
        self._on_error = on_error
        self._on_exit = on_exit
        self._proc: subprocess.Popen | None = None
        self._ready = threading.Event()
        self._reader: threading.Thread | None = None
        self._last_error_at = 0.0
        self._stopping = False

    # ── state ────────────────────────────────────────────────────────────────
    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def wait_ready(self, timeout: float) -> bool:
        return self._ready.wait(timeout)

    # ── lifecycle ────────────────────────────────────────────────────────────
    def ensure_models(
        self, on_start: Callable[[], None] | None = None, timeout: float = 900.0
    ) -> bool:
        """Run ``agent.py download-files`` once (turn-detector / noise-cancelling
        model files). A marker file records success so later launches skip it.
        Returns False if the download failed — the worker may still start; the
        reason is in ``logs/agent.log``."""
        marker = LOG_DIR / ".models_ready"
        if marker.exists():
            return True
        if on_start:
            on_start()
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with open(LOG_DIR / "agent.log", "a", encoding="utf-8", errors="replace") as log:
                log.write(f"\n===== download-files {time.ctime()} =====\n")
                log.flush()
                done = subprocess.run(
                    [sys.executable, str(AGENT_SCRIPT), "download-files"],
                    cwd=str(ROOT),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    **(
                        {"creationflags": subprocess.CREATE_NO_WINDOW}
                        if sys.platform == "win32"
                        else {}
                    ),
                )
        except (OSError, subprocess.TimeoutExpired):
            return False
        if done.returncode == 0:
            marker.write_text(time.ctime(), encoding="utf-8")
            return True
        return False

    def kill_stale(self) -> bool:
        """Stop a worker left over from a previous HUD run (crash, closed terminal).

        Two workers registered under the same agent name would split the jobs between
        them, and the old one may be running old code. We only touch the pid we wrote
        ourselves, and only if that process's command line still says agent.py.
        """
        try:
            import psutil

            pid = int(PID_FILE.read_text().strip())
            proc = psutil.Process(pid)
            if "agent.py" not in " ".join(proc.cmdline()):
                return False
            family = [*proc.children(recursive=True), proc]
            for p in family:
                with contextlib.suppress(psutil.Error):
                    p.kill()
            psutil.wait_procs(family, timeout=5)
            return True
        except Exception:
            return False
        finally:
            with contextlib.suppress(OSError):
                PID_FILE.unlink()

    def start(self) -> None:
        if self.alive:
            return
        if self.kill_stale() and self._on_error:
            self._on_error("Stopped an old agent worker left over from a previous run.")
        if not AGENT_SCRIPT.exists():
            raise FileNotFoundError(f"agent script not found: {AGENT_SCRIPT}")

        self._ready.clear()
        self._stopping = False
        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        # Let the OS pick the worker's health-check port, so a busy 8081 (another
        # worker, another app) can never stop it from starting.
        env.setdefault("AGENT_HTTP_PORT", "0")

        kwargs: dict = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            kwargs["start_new_session"] = True  # own process group -> clean kill

        # cwd=ROOT so the agent finds .env.local the same way `uv run` would.
        self._proc = subprocess.Popen(
            [sys.executable, str(AGENT_SCRIPT), "start"],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **kwargs,
        )
        with contextlib.suppress(OSError):
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            PID_FILE.write_text(str(self._proc.pid))
        self._reader = threading.Thread(
            target=self._pump, args=(self._proc,), daemon=True, name="agent-log"
        )
        self._reader.start()

    def stop(self, timeout: float = 6.0) -> None:
        proc, self._proc = self._proc, None
        self._stopping = True
        with contextlib.suppress(OSError):
            PID_FILE.unlink()
        if proc is None or proc.poll() is not None:
            return
        try:
            import psutil

            parent = psutil.Process(proc.pid)
            family = parent.children(recursive=True) + [parent]
            for p in family:
                try:
                    p.terminate()
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(family, timeout=timeout)
            for p in alive:  # job processes can ignore SIGTERM while draining
                try:
                    p.kill()
                except psutil.Error:
                    pass
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                proc.kill()

    # ── output ───────────────────────────────────────────────────────────────
    def _pump(self, proc: subprocess.Popen) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        try:
            log = open(LOG_DIR / "agent.log", "a", encoding="utf-8", errors="replace")
        except OSError:
            log = None
        try:
            log and log.write(f"\n===== agent worker started {time.ctime()} =====\n")
            assert proc.stdout is not None
            for line in proc.stdout:
                if log:
                    log.write(line)
                    log.flush()
                if _READY_MARK in line:
                    self._ready.set()
                if self._on_error and any(m in line for m in _ERROR_MARKS):
                    now = time.monotonic()
                    if now - self._last_error_at > 2.0:
                        self._last_error_at = now
                        self._on_error(line.strip()[:220])
        finally:
            code = proc.wait()
            if log:
                log.write(f"===== agent worker exited with code {code} =====\n")
                log.close()
            if self._on_exit and not self._stopping:
                self._on_exit(code)
