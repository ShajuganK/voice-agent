"""The jarviz agent, offline.

Conversation-level behaviour is covered by the simulations in scenarios.yaml
(they run on LiveKit Cloud and spend inference — see README). These are the
fast checks that need no network and no keys.
"""

import json

import browser
import pytest

import agent as jarviz_agent  # agent/agent.py (see conftest.py)
from voice import protocol, settings


@pytest.fixture(autouse=True)
def _fake_google_key(monkeypatch):
    # The Gemini realtime model insists on a key at construction time.
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-for-tests")


class TestVoiceFromDispatchMetadata:
    def test_default_when_missing(self):
        assert jarviz_agent._voice_from_metadata(None) == "Enceladus"
        assert jarviz_agent._voice_from_metadata("") == "Enceladus"
        assert jarviz_agent._voice_from_metadata("{}") == "Enceladus"

    def test_voice_is_taken_from_the_metadata(self):
        assert jarviz_agent._voice_from_metadata(json.dumps({"voice": "Puck"})) == "Puck"

    @pytest.mark.parametrize(
        "raw",
        [
            "{{not json",
            json.dumps({"voice": "../../etc/passwd"}),
            json.dumps({"voice": "a b"}),
            json.dumps({"voice": ""}),
            json.dumps({"voice": 12}),
            json.dumps(["Puck"]),
            "null",
        ],
    )
    def test_anything_odd_falls_back_instead_of_breaking_the_session(self, raw):
        assert jarviz_agent._voice_from_metadata(raw) == "Enceladus"


class TestAssistant:
    def test_uses_the_requested_voice(self):
        a = jarviz_agent.Assistant(None, voice="Kore")
        assert a.llm._opts.voice == "Kore"

    def test_keeps_jarvizs_original_voice_and_model_by_default(self):
        a = jarviz_agent.Assistant(None)
        assert a.llm._opts.voice == "Enceladus"
        assert a.llm.model == jarviz_agent.GEMINI_LIVE_MODEL

    def test_falls_back_to_open_in_new_tab_without_the_browser(self):
        names = {t.info.name for t in jarviz_agent.Assistant(None).tools}
        assert names == {"search_web", "open_in_new_tab"}

    def test_still_introduces_itself_as_jarvis(self):
        assert jarviz_agent.Assistant(None).instructions.startswith("You are JARVIS")


class TestAgentRegistration:
    def test_hud_and_agent_agree_on_the_interrupt_rpc(self):
        assert jarviz_agent.INTERRUPT_RPC_METHOD == protocol.RPC_INTERRUPT

    def test_agent_name_matches_what_the_hud_dispatches(self):
        import re
        from pathlib import Path

        src = Path(jarviz_agent.__file__).read_text(encoding="utf-8")
        assert (
            re.search(r'rtc_session\(agent_name="([^"]+)"\)', src).group(1) == settings.AGENT_NAME
        )


class TestUrlNormalisation:
    @pytest.mark.parametrize(
        ("raw", "want"),
        [("google.com", "https://google.com"), ("  http://a.b/c ", "http://a.b/c")],
    )
    def test_ok(self, raw, want):
        assert jarviz_agent._normalize_url(raw) == want

    @pytest.mark.parametrize("bad", ["", "   ", "file:///etc/passwd", "ftp://x"])
    def test_refuses_other_schemes_and_empty(self, bad):
        with pytest.raises(ValueError):
            jarviz_agent._normalize_url(bad)

    def test_scheme_less_input_can_only_ever_become_http_or_https(self):
        # "javascript:..." has no "://", so it gets an https:// prefix (jarviz's
        # original behaviour) and is never handed to the browser as a script URL.
        assert jarviz_agent._normalize_url("javascript:alert(1)").startswith("https://")


class TestBrowserSafety:
    """The agent drives a real browser; these guard the allowlist."""

    def test_dangerous_tools_are_never_allowed(self, monkeypatch):
        monkeypatch.setenv(
            "BROWSER_ALLOWED_TOOLS",
            ",".join(
                [
                    "browser_click",
                    "browser_run_code_unsafe",
                    "browser_evaluate",
                    "browser_file_upload",
                ]
            ),
        )
        assert browser._resolve_allowed_tools() == {"browser_click"}

    def test_default_allowlist_excludes_the_blocklist(self, monkeypatch):
        monkeypatch.delenv("BROWSER_ALLOWED_TOOLS", raising=False)
        assert not (browser._resolve_allowed_tools() & browser.ALWAYS_BLOCKED_TOOLS)
        assert "browser_navigate" in browser._resolve_allowed_tools()

    def test_cdp_port_is_configurable(self, monkeypatch):
        monkeypatch.setenv("BROWSER_CDP_PORT", "9333")
        assert browser.default_cdp_url() == "http://127.0.0.1:9333"


class _FakeBrowser:
    def __init__(self, connected: bool = True, raises: bool = False) -> None:
        self._connected = connected
        self._raises = raises

    def is_connected(self) -> bool:
        if self._raises:
            raise RuntimeError("connection closed")
        return self._connected


class _FakeProcess:
    def __init__(self, returncode: int | None = None) -> None:
        self._returncode = returncode

    def poll(self) -> int | None:
        return self._returncode


class TestBrowserSessionLiveness:
    """After the user closes the window by hand, the session must report dead so
    the agent relaunches a fresh browser instead of failing every later call."""

    def _session(self, browser_obj, process=None):
        return browser.BrowserSession(
            playwright=object(),
            browser=browser_obj,
            cdp_url="http://127.0.0.1:9222",
            process=process,
        )

    def test_connected_browser_is_alive(self):
        assert self._session(_FakeBrowser(connected=True)).is_alive()

    def test_closed_browser_is_not_alive(self):
        assert not self._session(_FakeBrowser(connected=False)).is_alive()

    def test_exited_process_is_not_alive_even_if_socket_lags(self):
        session = self._session(_FakeBrowser(connected=True), process=_FakeProcess(returncode=0))
        assert not session.is_alive()

    def test_a_connection_error_counts_as_dead(self):
        session = self._session(_FakeBrowser(raises=True), process=_FakeProcess())
        assert not session.is_alive()
