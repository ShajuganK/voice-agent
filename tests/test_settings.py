"""Credentials: reading, merging, and the LiveKit token that dispatches the agent."""

import json
import os
import stat
import sys

import pytest

from voice import settings


@pytest.fixture
def envfile(tmp_path, monkeypatch):
    for k in (*settings.LIVEKIT_KEYS, *settings.AGENT_KEYS):
        monkeypatch.delenv(k, raising=False)
    return tmp_path / ".env.local"


class TestEnvFile:
    def test_read_handles_comments_quotes_export_and_blanks(self, envfile):
        envfile.write_text(
            "# a comment\n\nLIVEKIT_URL='wss://x.livekit.cloud'\nexport LIVEKIT_API_KEY=abc\n"
            'LIVEKIT_API_SECRET="s e c"\nEMPTY=\n'
        )
        got = settings.read_env_file(envfile)
        assert got["LIVEKIT_URL"] == "wss://x.livekit.cloud"
        assert got["LIVEKIT_API_KEY"] == "abc"
        assert got["LIVEKIT_API_SECRET"] == "s e c"
        assert got["EMPTY"] == ""

    def test_missing_file_is_empty(self, tmp_path):
        assert settings.read_env_file(tmp_path / "nope") == {}

    def test_load_env_never_overrides_the_shell(self, envfile, monkeypatch):
        envfile.write_text("LIVEKIT_API_KEY=from-file\nLIVEKIT_API_SECRET=file-secret\n")
        monkeypatch.setenv("LIVEKIT_API_KEY", "from-shell")
        monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
        settings.load_env(envfile)
        assert os.environ["LIVEKIT_API_KEY"] == "from-shell"
        assert os.environ["LIVEKIT_API_SECRET"] == "file-secret"

    def test_save_merges_and_keeps_comments_and_other_keys(self, envfile, monkeypatch):
        monkeypatch.delenv("BROWSER_HEADLESS", raising=False)
        envfile.write_text("# my notes\nBROWSER_HEADLESS=true\nLIVEKIT_URL=wss://old\n")
        settings.save_env_values(
            {"LIVEKIT_URL": "wss://new", "GOOGLE_API_KEY": "AIzaTEST"}, envfile
        )
        text = envfile.read_text()
        assert "# my notes" in text and "BROWSER_HEADLESS=true" in text
        assert "LIVEKIT_URL=wss://new" in text and "wss://old" not in text
        assert "GOOGLE_API_KEY=AIzaTEST" in text
        assert settings.get("LIVEKIT_URL") == "wss://new"  # live process updated

    def test_blank_value_keeps_the_saved_secret(self, envfile):
        envfile.write_text("LIVEKIT_API_SECRET=keepme\n")
        settings.save_env_values({"LIVEKIT_API_SECRET": "", "LIVEKIT_API_KEY": "k"}, envfile)
        got = settings.read_env_file(envfile)
        assert got["LIVEKIT_API_SECRET"] == "keepme" and got["LIVEKIT_API_KEY"] == "k"

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
    def test_file_is_private(self, envfile):
        settings.save_env_values({"LIVEKIT_API_KEY": "k"}, envfile)
        assert stat.S_IMODE(envfile.stat().st_mode) == 0o600

    def test_no_temp_files_left_behind(self, envfile):
        settings.save_env_values({"LIVEKIT_API_KEY": "k"}, envfile)
        assert [p.name for p in envfile.parent.iterdir()] == [".env.local"]


class TestReadiness:
    def test_flags_never_contain_values(self, envfile, monkeypatch):
        monkeypatch.setenv("LIVEKIT_API_SECRET", "supersecret")
        flags = settings.saved_flags()
        assert flags["LIVEKIT_API_SECRET"] is True
        assert "supersecret" not in json.dumps(flags)

    def test_configured_needs_all_three(self, monkeypatch):
        for k in settings.LIVEKIT_KEYS:
            monkeypatch.delenv(k, raising=False)
        assert not settings.livekit_configured()
        monkeypatch.setenv("LIVEKIT_URL", "wss://x")
        monkeypatch.setenv("LIVEKIT_API_KEY", "k")
        assert not settings.livekit_configured()
        monkeypatch.setenv("LIVEKIT_API_SECRET", "s")
        assert settings.livekit_configured()

    def test_embedded_agent_also_needs_google_key(self, monkeypatch):
        for k in (*settings.LIVEKIT_KEYS, *settings.AGENT_KEYS):
            monkeypatch.setenv(k, "x")
        assert settings.missing_for_agent() == []
        monkeypatch.delenv("GOOGLE_API_KEY")
        assert settings.missing_for_agent() == ["GOOGLE_API_KEY"]


class TestUrl:
    @pytest.mark.parametrize(
        ("raw", "want"),
        [
            ("wss://a.livekit.cloud", "wss://a.livekit.cloud"),
            ("https://a.livekit.cloud/", "wss://a.livekit.cloud"),
            ("http://localhost:7880", "ws://localhost:7880"),
            ("  ws://127.0.0.1:7880  ", "ws://127.0.0.1:7880"),
        ],
    )
    def test_normalize(self, raw, want):
        assert settings.normalize_url(raw) == want

    @pytest.mark.parametrize("bad", ["", "   ", "livekit.cloud", "ftp://x"])
    def test_rejects(self, bad):
        with pytest.raises(ValueError):
            settings.normalize_url(bad)


class TestToken:
    KEY, SECRET = "devkey", "a-long-enough-development-secret-0123456789"

    def _claims(self, jwt):
        from livekit import api

        return api.TokenVerifier(self.KEY, self.SECRET).verify(jwt)

    def test_token_joins_the_room_and_dispatches_the_agent(self):
        jwt = settings.mint_token(
            identity="hud-1",
            room="jarviz-abcd",
            metadata={"voice": "Puck"},
            api_key=self.KEY,
            api_secret=self.SECRET,
        )
        claims = self._claims(jwt)
        assert claims.identity == "hud-1"
        assert claims.video.room == "jarviz-abcd" and claims.video.room_join
        (dispatch,) = claims.room_config.agents
        assert dispatch.agent_name == "jarviz"
        assert json.loads(dispatch.metadata) == {"voice": "Puck"}

    def test_agent_name_matches_the_agent_registration(self):
        """The name in the token and in agent.py must be the same string."""
        import re
        from pathlib import Path

        src = (Path(__file__).resolve().parent.parent / "agent" / "agent.py").read_text()
        registered = re.search(r'rtc_session\(agent_name="([^"]+)"\)', src).group(1)
        assert registered == settings.AGENT_NAME

    def test_wrong_secret_fails_verification(self):
        from livekit import api

        jwt = settings.mint_token(identity="x", room="r", api_key=self.KEY, api_secret=self.SECRET)
        with pytest.raises(Exception):  # noqa: B017 - any verification error
            api.TokenVerifier(self.KEY, "different-secret-different-secret-000000").verify(jwt)

    def test_missing_credentials_raise_a_clear_error(self, monkeypatch):
        monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
        monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
        with pytest.raises(ValueError, match="LIVEKIT_API_KEY"):
            settings.mint_token(identity="x", room="r")

    def test_names_are_unique(self):
        assert len({settings.new_room_name() for _ in range(50)}) == 50
        assert settings.new_room_name().startswith("jarviz-")


def test_live_model_listing_keeps_only_live_capable_models():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "list_live_models",
        Path(__file__).resolve().parent.parent / "scripts" / "list_live_models.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    payload = {
        "models": [
            {"name": "models/gemini-x-live", "supportedGenerationMethods": ["bidiGenerateContent"]},
            {"name": "models/gemini-text", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/no-methods"},
        ]
    }
    assert mod.live_models(payload) == ["gemini-x-live"]
    assert mod.live_models({}) == []
