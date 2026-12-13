"""Level and lip-sync maths, carried over from Mark-LVIII."""

import numpy as np

from voice.audio_analysis import VISEME_HOP_SECONDS, VISEME_RATE, pcm_level, pcm_visemes


def tone(freq, seconds=0.2, amp=8000, sr=VISEME_RATE):
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def test_silence_is_zero():
    assert pcm_level(np.zeros(480, dtype=np.int16)) == 0.0


def test_empty_and_garbage_never_raise():
    assert pcm_level([]) == 0.0
    assert pcm_level(None) == 0.0
    assert pcm_visemes(np.zeros(10, dtype=np.int16)) == []


def test_level_is_monotonic_and_bounded():
    quiet, mid, loud = (pcm_level(tone(300, amp=a)) for a in (150, 900, 20000))
    assert 0.0 <= quiet < mid < loud <= 1.0


def test_one_frame_per_20ms():
    frames = pcm_visemes(tone(700, seconds=0.2))
    assert len(frames) == 10 and abs(VISEME_HOP_SECONDS - 0.02) < 1e-9


def test_open_vowel_opens_the_jaw_more_than_a_close_vowel():
    """~700 Hz (like /a/) must read more open than ~300 Hz (like /i/, /u/)."""
    open_ = np.mean([f[1] for f in pcm_visemes(tone(700))])
    close = np.mean([f[1] for f in pcm_visemes(tone(300))])
    assert open_ > close


def test_silence_closes_the_mouth():
    assert all(f == (0.0, 0.0, 0.0) for f in pcm_visemes(np.zeros(4800, dtype=np.int16)))


def test_values_stay_in_range():
    for lvl, openness, width in pcm_visemes(tone(1200, amp=30000)):
        assert 0 <= lvl <= 1 and 0 <= openness <= 1 and -1 <= width <= 1
