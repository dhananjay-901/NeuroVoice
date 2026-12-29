"""Getting a raw recording into shape before we measure anything on it.

The steps are: load, mix to mono, resample, remove rumble, find the speech,
and even out the loudness. We deliberately don't denoise, because denoisers
change the voice itself.
"""
from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from ..config import AudioConfig

# Keeps us clear of log(0) and division by zero.
EPS = 1e-10


def load_audio(path: str, sr: int) -> np.ndarray:
    """Read a file as mono float audio at sample rate `sr`."""
    audio, native_sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)

    if native_sr != sr:
        common = gcd(native_sr, sr)
        audio = resample_poly(audio, sr // common, native_sr // common).astype(np.float32)

    # Better to stop here than to carry a broken file into training.
    if audio.size < sr // 2:
        raise ValueError(f"{path}: shorter than 0.5 s")
    if not np.isfinite(audio).all():
        raise ValueError(f"{path}: contains NaN or Inf")
    return audio


def highpass(audio: np.ndarray, sr: int, cutoff: float = 50.0) -> np.ndarray:
    """Remove DC offset and low rumble (handling noise, mains hum and so on)."""
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    # Filtering forwards and backwards avoids shifting anything in time.
    return sosfiltfilt(sos, audio - audio.mean()).astype(np.float32)


def frame_signal(audio: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    """Slice audio into overlapping frames, one per row."""
    if audio.size < frame_length:
        audio = np.pad(audio, (0, frame_length - audio.size))
    return np.lib.stride_tricks.sliding_window_view(audio, frame_length)[::hop]


def energy_vad(audio: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Mark which frames contain speech (True) and which are pauses (False).

    The threshold is relative to the loud parts of this recording, taken as
    the 95th percentile level.

    Note that we return a mask and never cut the silence out. How often and how
    long someone pauses is one of the things we're trying to measure.
    """
    frame_length = int(cfg.sample_rate * cfg.frame_ms / 1000)
    hop = int(cfg.sample_rate * cfg.hop_ms / 1000)
    frames = frame_signal(audio, frame_length, hop)

    level_db = 10 * np.log10(np.mean(frames ** 2, axis=1) + EPS)
    threshold = np.percentile(level_db, 95) - cfg.vad_threshold_db
    is_speech = level_db > threshold

    # A 5-frame majority vote gets rid of one-off flickers.
    votes = np.convolve(is_speech.astype(float), np.ones(5) / 5, mode="same")
    return votes[: len(is_speech)] >= 0.5


def normalise_loudness(audio: np.ndarray, mask: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Scale the recording so that its *speech* sits at a fixed level.

    This mostly cancels out how close the speaker was to the microphone.
    """
    hop = int(cfg.sample_rate * cfg.hop_ms / 1000)

    # Stretch the per-frame mask out to one value per sample.
    sample_mask = np.repeat(mask, hop)[: audio.size]
    sample_mask = np.pad(sample_mask, (0, audio.size - sample_mask.size))

    speech = audio[sample_mask] if sample_mask.any() else audio
    rms = np.sqrt(np.mean(speech ** 2) + EPS)
    gain = 10 ** (cfg.target_rms_db / 20) / rms
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def preprocess(path: str, cfg: AudioConfig) -> tuple[np.ndarray, np.ndarray]:
    """Run the whole chain on one file. Returns (audio, speech mask)."""
    audio = highpass(load_audio(path, cfg.sample_rate), cfg.sample_rate)
    mask = energy_vad(audio, cfg)
    return normalise_loudness(audio, mask, cfg), mask
