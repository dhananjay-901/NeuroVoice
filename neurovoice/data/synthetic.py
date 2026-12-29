"""Fake "speech" for testing the software. Nothing more than that.

It's a buzzy run of vowel sounds. The "patient" class gets longer pauses, a
shakier voice and flatter intonation because we put them there. Doing well on
this data tells you the code works, and tells you nothing about real people.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

# Approximate first three formants (Hz) for a handful of vowels.
VOWELS = [
    (730, 1090, 2440),
    (270, 2290, 3010),
    (300, 870, 2240),
    (530, 1840, 2480),
    (570, 840, 2410),
]


def _resonate(source, freq, bandwidth, sr):
    """A single formant: a two-pole resonant filter."""
    radius = np.exp(-np.pi * bandwidth / sr)
    coeffs = [1, -2 * radius * np.cos(2 * np.pi * freq / sr), radius * radius]
    return lfilter([1 - radius], coeffs, source)


def synth_utterance(rng, severity: float, base_f0: float, sr=16000, seconds=6.0):
    """Generate one recording. `severity` runs from 0 (healthy) to 1."""
    pieces, length = [], 0

    # How shaky the timing and loudness are, and how much the pitch moves.
    jitter = 0.006 + 0.022 * severity + rng.normal(0, 0.004)
    shimmer = 0.03 + 0.10 * severity + rng.normal(0, 0.015)
    intonation = max(0.02, 0.14 - 0.08 * severity + rng.normal(0, 0.025))

    while length < int(sr * seconds):
        # one "syllable"
        n = int(sr * rng.uniform(0.15, 0.35))
        f0 = base_f0 * (1 + rng.normal(0, intonation))

        # glottal pulses, each a bit off in both height and timing
        source, t = np.zeros(n), 0.0
        while t < n:
            i = int(t)
            source[i] = 1 + rng.normal(0, abs(shimmer))
            t += sr / f0 * max(0.5, 1 + rng.normal(0, abs(jitter)))
        source = lfilter([1], [1, -0.95], source)

        # shape the pulses into a vowel
        formants = VOWELS[rng.integers(len(VOWELS))]
        syllable = sum(
            _resonate(source, freq, bandwidth, sr)
            for freq, bandwidth in zip(formants, (80, 100, 140))
        )
        syllable *= np.hanning(n) ** 0.4
        syllable /= np.abs(syllable).max() + 1e-9

        # followed by a pause, which tends to be longer when severity is high
        pause = rng.gamma(2.0, 0.04 + 0.10 * severity)
        pieces += [syllable, np.zeros(int(sr * pause))]
        length += n + int(sr * pause)

    audio = np.concatenate(pieces)[: int(sr * seconds)]
    # random volume and a touch of background noise
    audio = audio * rng.uniform(0.2, 0.7) + rng.normal(0, 0.002, audio.size)
    return audio.astype(np.float32)


def make_dataset(out_dir: str | Path, subjects: int = 40, per_subject: int = 2,
                 seconds: float = 6.0, seed: int = 7) -> Path:
    """Write WAV files plus a manifest, and return the manifest's path."""
    out = Path(out_dir)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows = []
    for subject in range(subjects):
        label = subject % 2  # alternate, so the classes are balanced
        # The two classes overlap on purpose, so the task isn't trivial.
        severity = float(np.clip(rng.normal(0.25 + 0.4 * label, 0.18), 0, 1))
        base_f0 = rng.uniform(95, 230)

        for take in range(per_subject):
            name = f"wav/S{subject:03d}_{take}.wav"
            audio = synth_utterance(rng, severity, base_f0, seconds=seconds)
            sf.write(out / name, audio, 16000)
            rows.append({
                "path": name,
                "subject_id": f"S{subject:03d}",
                "label": label,
                "age": int(rng.normal(68, 7)),
                "sex": "F" if rng.random() < .5 else "M",
            })

    manifest = out / "manifest.csv"
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest
