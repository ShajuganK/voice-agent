"""Leftover-worker cleanup (the 'port 8081 already in use' failure on Windows)."""

import subprocess
import sys
import time

import pytest

psutil = pytest.importorskip("psutil")

from voice import agent_process


def _sleeper(marker: str) -> subprocess.Popen:
    # the marker ends up on the command line, like "agent.py" does for the real worker
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker])


@pytest.fixture
def pidfile(tmp_path, monkeypatch):
    f = tmp_path / "agent.pid"
    monkeypatch.setattr(agent_process, "PID_FILE", f)
    return f


def _worker():
    return agent_process.AgentWorker(on_error=None)


def test_kills_a_leftover_agent_worker_and_removes_the_pid_file(pidfile):
    p = _sleeper("agent.py")
    try:
        pidfile.write_text(str(p.pid))
        assert _worker().kill_stale() is True
        assert p.wait(timeout=5) is not None
        assert not pidfile.exists()
    finally:
        if p.poll() is None:
            p.kill()


def test_never_touches_an_unrelated_process_that_reused_the_pid(pidfile):
    p = _sleeper("something-else.py")
    try:
        pidfile.write_text(str(p.pid))
        assert _worker().kill_stale() is False
        time.sleep(0.2)
        assert p.poll() is None  # still alive
        assert not pidfile.exists()  # stale file is cleaned up anyway
    finally:
        p.kill()


@pytest.mark.parametrize("content", [None, "", "not-a-number", "999999999"])
def test_missing_or_garbage_pid_file_is_harmless(pidfile, content):
    if content is not None:
        pidfile.write_text(content)
    assert _worker().kill_stale() is False


def test_worker_is_started_with_an_os_chosen_health_port(monkeypatch, tmp_path):
    seen = {}

    class Boom(Exception):
        pass

    def fake_popen(cmd, **kw):
        seen["env"] = kw["env"]
        raise Boom

    monkeypatch.setattr(agent_process, "PID_FILE", tmp_path / "agent.pid")
    monkeypatch.setattr(agent_process.subprocess, "Popen", fake_popen)
    monkeypatch.delenv("AGENT_HTTP_PORT", raising=False)
    with pytest.raises(Boom):
        _worker().start()
    assert seen["env"]["AGENT_HTTP_PORT"] == "0"
