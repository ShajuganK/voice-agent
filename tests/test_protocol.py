"""The wire-protocol helpers: pure functions, no LiveKit, no Qt."""

import pytest

from voice import protocol
from voice.protocol import FinalOnce, SentenceChunker, hud_state


@pytest.mark.parametrize(
    ("agent_state", "muted", "expected"),
    [
        ("speaking", False, "SPEAKING"),
        ("speaking", True, "SPEAKING"),  # talking beats muted
        ("listening", False, "LISTENING"),
        ("idle", False, "LISTENING"),
        ("thinking", False, "THINKING"),
        ("initializing", False, "INITIALISING"),
        ("listening", True, "MUTED"),  # muted beats listening
        ("thinking", True, "MUTED"),
        ("SPEAKING", False, "SPEAKING"),  # case-insensitive
        ("", False, None),
        (None, False, None),
        ("something-new", False, None),  # unknown states are left alone
    ],
)
def test_hud_state(agent_state, muted, expected):
    assert hud_state(agent_state, muted) == expected


def test_constants_match_livekit_agents():
    """If a livekit-agents upgrade renames a wire constant, fail here, loudly."""
    from livekit.agents import types

    assert protocol.TOPIC_TRANSCRIPTION == types.TOPIC_TRANSCRIPTION
    assert protocol.TOPIC_CHAT == types.TOPIC_CHAT
    assert protocol.ATTR_AGENT_STATE == types.ATTRIBUTE_AGENT_STATE
    assert protocol.ATTR_SEGMENT_ID == types.ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID
    assert protocol.ATTR_FINAL == types.ATTRIBUTE_TRANSCRIPTION_FINAL


class TestFinalOnce:
    def test_prints_only_the_first_final(self):
        f = FinalOnce()
        assert f.first_final("SG_1", final=False) is False  # interim: never
        assert f.first_final("SG_1", final=True) is True
        assert f.first_final("SG_1", final=True) is False  # duplicate

    def test_missing_id_never_prints(self):
        assert FinalOnce().first_final("", final=True) is False

    def test_memory_is_bounded(self):
        f = FinalOnce(limit=3)
        for i in range(10):
            assert f.first_final(f"SG_{i}", final=True)
        assert len(f._seen) == 3


class TestSentenceChunker:
    def test_short_text_waits_for_flush(self):
        c = SentenceChunker(min_chars=50)
        assert c.feed("Hello there, Sir. ") == []
        assert c.flush() == "Hello there, Sir."
        assert c.flush() is None

    def test_cuts_at_a_sentence_after_min_chars(self):
        c = SentenceChunker(min_chars=30)
        out = c.feed("This is the first sentence of the reply. And here is the second one. Third")
        # The first sentence alone is >= 30 chars, so it is released. The second is
        # only 27 chars: it waits (with what follows) until it reaches min_chars.
        assert out == ["This is the first sentence of the reply."]
        assert c.flush() == "And here is the second one. Third"

    def test_a_trailing_period_waits_for_the_next_character(self):
        """'e.g.' / 'Dr.' must not be cut until we see what follows."""
        c = SentenceChunker(min_chars=10)
        assert c.feed("Use a tool, e.g.") == []  # nothing follows yet
        assert c.feed(" a hammer.") == []  # "e.g. a" is not a sentence end
        assert c.feed(" Then rest") == ["Use a tool, e.g. a hammer."]

    def test_streaming_in_small_pieces_gives_the_same_result(self):
        text = "Alpha beta gamma delta epsilon zeta. Eta theta iota kappa lambda mu. Nu xi"
        whole = SentenceChunker(min_chars=20)
        parts = SentenceChunker(min_chars=20)
        a = whole.feed(text)
        b = [p for ch in text for p in parts.feed(ch)]
        assert a == b == ["Alpha beta gamma delta epsilon zeta.", "Eta theta iota kappa lambda mu."]

    def test_unpunctuated_text_is_cut_at_a_space(self):
        c = SentenceChunker(min_chars=10, max_chars=40)
        out = c.feed("word " * 30)
        assert out and all(len(p) <= 40 for p in out)
        assert " ".join(out + [c.flush() or ""]).split() == ["word"] * 30  # nothing lost

    def test_question_and_exclamation_are_sentence_ends(self):
        c = SentenceChunker(min_chars=5)
        # "Yes!" alone is under min_chars, so it travels with the next sentence.
        assert c.feed("Really? Yes! Fine. Ok") == ["Really?", "Yes! Fine."]

    def test_unicode_terminators(self):
        c = SentenceChunker(min_chars=3)
        assert c.feed("こんにちは。 次の文。 ") == ["こんにちは。", "次の文。"]


def test_lowercase_after_a_period_is_not_a_sentence_end():
    c = SentenceChunker(min_chars=5)
    assert c.feed("See fig. two for details. Next") == ["See fig. two for details."]


def test_caseless_scripts_split_normally():
    c = SentenceChunker(min_chars=5)
    # Tamil and Hindi have no lower case, so the "not lower case" test always passes.
    assert c.feed("இது ஒரு வாக்கியம். இது இன்னொன்று. ") == ["இது ஒரு வாக்கியம்."]
    c2 = SentenceChunker(min_chars=5)
    assert c2.feed("यह एक वाक्य है। यह दूसरा। ") == ["यह एक वाक्य है।"]


def test_japanese_without_spaces():
    c = SentenceChunker(min_chars=3)
    assert c.feed("こんにちは。次の文です。さらに") == ["こんにちは。", "次の文です。"]
