"""voice/audio_analysis.py — turn PCM into what the HUD draws.

``pcm_level`` drives the waveform and ``pcm_visemes`` drives the avatar's mouth.
Both are taken from Mark-LVIII (``main.py``), where they were tuned
against real speech: loudness is mapped through a floor/ceiling so quiet talkers
still move the bars, and the mouth shape is read from the spectrum of each 20 ms
slice (first formant -> jaw opening, second formant -> lip spread), so it needs
no transcript and works the same in any language.

One deliberate fix: non-finite input (NaN) now reads as silence. In the original,
``NaN <= floor`` was False, so ``min(1.0, NaN)`` returned 1.0 — a full-height bar for
garbage input, contradicting the function's own docstring.

They are pure functions of an int16 sample array — no Qt, no LiveKit — which is
why they can be unit-tested without either.
"""

from __future__ import annotations

import math

import numpy as np

# RMS below which 16-bit PCM is treated as room silence; above _LEVEL_FULL it
# reads as a full-height waveform. Language- and device-independent.
_LEVEL_FLOOR = 60.0
_LEVEL_FULL = 2600.0

# ~43 ms analysis window at 24 kHz: enough to resolve formants. One frame per
# 20 ms hop, i.e. 50 mouth shapes a second.
_VIS_WIN = 1024  # ~43 ms analysis window at 24 kHz: enough for formants
_VIS_HOP = 480  # 20 ms between frames, i.e. 50 shapes a second

# Sample rate the viseme analysis is tuned for (the agent's voice is resampled
# to this before it is analysed).
VISEME_RATE = 24000
VISEME_HOP_SECONDS = _VIS_HOP / VISEME_RATE


def _pcm_level(samples) -> float:
    """Map a block of int16 PCM samples to a 0.0–1.0 loudness level for the HUD
    waveform. Returns 0.0 on empty/invalid input so it can never raise."""
    try:
        x = np.asarray(samples, dtype=np.float32)
        if x.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(x * x)))
    except Exception:
        return 0.0
    if not math.isfinite(rms):  # NaN compares False to everything and would read as full-scale
        return 0.0
    if rms <= _LEVEL_FLOOR:
        return 0.0
    return min(1.0, (rms - _LEVEL_FLOOR) / (_LEVEL_FULL - _LEVEL_FLOOR))


def _pcm_visemes(samples, sr: int = 24000):
    """Slice a PCM block into (level, openness, width) frames, one per 20 ms.

    Returns [] on anything unexpected — the mouth falls back to loudness-only
    articulation rather than the caller having to handle an error.
    """
    try:
        x = np.asarray(samples, dtype=np.float32)
        if x.size < _VIS_WIN:
            return []
        win = np.hanning(_VIS_WIN).astype(np.float32)
        freqs = np.fft.rfftfreq(_VIS_WIN, 1.0 / sr)
        b_f1_lo = (freqs >= 150) & (freqs < 450)  # F1 of close vowels
        b_f1_hi = (freqs >= 450) & (freqs < 1100)  # F1 of open vowels
        b_f2_bk = (freqs >= 600) & (freqs < 1300)  # F2 of rounded vowels
        b_f2_fr = (freqs >= 1700) & (freqs < 3200)  # F2 of spread vowels
        b_hiss = (freqs >= 3800) & (freqs < 8000)  # fricatives

        # One frame per hop across the *whole* block. Stepping only while a full
        # window fits stopped 1024 - 480 samples short of the end, so a 200 ms
        # batch yielded 160 ms of schedule: the mouth ran out of frames before
        # the audio ran out of sound, and each batch no longer lined up with the
        # end of the one before it. Losing 20 % of every batch is most of why
        # the mouth did not track the words.
        out = []
        for start in range(0, x.size, _VIS_HOP):
            # The level gates closures, so it is measured over exactly this
            # 20 ms and never looks ahead. The spectrum needs a longer window
            # to resolve formants and may be short-filled at the very end.
            level = _pcm_level(x[start : start + _VIS_HOP])
            seg = x[start : start + _VIS_WIN]
            if seg.size < _VIS_WIN:
                seg = np.concatenate([seg, np.zeros(_VIS_WIN - seg.size, dtype=np.float32)])
            if level <= 0.0:
                out.append((0.0, 0.0, 0.0))
                continue
            mag = np.abs(np.fft.rfft((seg - seg.mean()) * win))
            f1l, f1h = float(mag[b_f1_lo].sum()), float(mag[b_f1_hi].sum())
            f2b, f2f = float(mag[b_f2_bk].sum()), float(mag[b_f2_fr].sum())
            hiss = float(mag[b_hiss].sum())

            openness = f1h / (f1l + f1h + 1e-6)
            width = (f2f - f2b) / (f2f + f2b + 1e-6)
            # A wide-open jaw physically cannot purse, so openness damps width.
            # /a/ has a low enough F2 to read as "rounded" on the bands alone;
            # letting openness suppress the width term is what keeps an open
            # vowel from pursing.
            width *= (1.0 - openness) ** 0.8
            # Fricatives are formed with a nearly closed mouth.
            h = hiss / (f1l + f1h + f2b + f2f + hiss + 1e-6)
            openness *= 1.0 - 0.65 * min(1.0, h * 2.5)
            out.append(
                (level, float(min(1.0, max(0.0, openness))), float(min(1.0, max(-1.0, width))))
            )
        return out
    except Exception:
        return []


# Public names (the leading underscore was a main.py-internal convention).
pcm_level = _pcm_level
pcm_visemes = _pcm_visemes
