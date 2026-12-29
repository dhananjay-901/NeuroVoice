"""Turning audio into numbers.

There are two levels here:

* frame features: 49 values every 10 ms, which the neural networks read;
* biomarkers: 12 values per recording that a person can actually interpret.

One caveat worth repeating: jitter, shimmer and HNR are estimated frame by
frame, not cycle by cycle as Praat does. Treat them as rough estimates and
don't compare them with clinical reference values.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, irfft, rfft

from ..config import AudioConfig
from .preprocess import EPS, frame_signal


def _hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def _mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


def mel_filterbank(cfg: AudioConfig) -> np.ndarray:
    """Triangular filters spaced evenly on the mel scale."""
    mel_points = np.linspace(_hz_to_mel(cfg.fmin), _hz_to_mel(cfg.fmax), cfg.n_mels + 2)
    points = _mel_to_hz(mel_points)
    freqs = np.linspace(0, cfg.sample_rate / 2, cfg.n_fft // 2 + 1)

    # Each filter rises from `left` to `centre` and falls back down to `right`.
    left = points[:-2, None]
    centre = points[1:-1, None]
    right = points[2:, None]
    rising = (freqs - left) / (centre - left)
    falling = (right - freqs) / (right - centre)
    return np.maximum(0, np.minimum(rising, falling))


def deltas(features: np.ndarray, width: int = 2) -> np.ndarray:
    """How fast each feature is changing, fitted over a few neighbouring frames."""
    n_frames = len(features)
    padded = np.pad(features, ((width, width), (0, 0)), mode="edge")

    weighted_sum = sum(
        n * (padded[width + n: n_frames + width + n] - padded[width - n: n_frames + width - n])
        for n in range(1, width + 1)
    )
    return weighted_sum / (2 * sum(n * n for n in range(1, width + 1)))


def pitch_and_periodicity(audio: np.ndarray, cfg: AudioConfig) -> tuple[np.ndarray, np.ndarray]:
    """Track pitch using the normalised autocorrelation.

    Returns two arrays with one value per frame:
      f0 - pitch in Hz, or 0 where the frame is unvoiced
      r  - how periodic the frame is, between 0 and just under 1
    """
    sr = cfg.sample_rate
    hop = int(sr * cfg.hop_ms / 1000)
    win = int(sr * 0.040)  # 40 ms, long enough for a couple of cycles of a low voice

    frames = frame_signal(audio, win, hop).astype(np.float64)
    frames = frames - frames.mean(axis=1, keepdims=True)
    window = np.hanning(win)
    nfft = 2 ** int(np.ceil(np.log2(2 * win)))

    def autocorrelate(signal):
        power = np.abs(rfft(signal, nfft, axis=-1)) ** 2
        return irfft(power, nfft, axis=-1)[..., :win]

    ac = autocorrelate(frames * window)
    ac = ac / (ac[:, :1] + EPS)

    # The window itself drags the autocorrelation down at long lags, so divide
    # that effect back out (the trick from Boersma, 1993).
    window_ac = autocorrelate(window)
    ac = ac / (window_ac / window_ac[0] + EPS)

    shortest_lag = int(sr / cfg.f0_max)
    longest_lag = min(int(sr / cfg.f0_min), win - 2)
    search = ac[:, shortest_lag: longest_lag + 1]

    # Simply taking the highest peak often lands an octave too low. Taking the
    # first peak that gets within 90% of the highest one behaves much better.
    is_peak = (
        (search >= ac[:, shortest_lag - 1: longest_lag])
        & (search >= ac[:, shortest_lag + 1: longest_lag + 2])
    )
    good = is_peak & (search >= 0.9 * search.max(axis=1, keepdims=True))
    best = np.where(good.any(axis=1), good.argmax(axis=1), search.argmax(axis=1))
    lag = best + shortest_lag

    # Fit a parabola through the peak and its neighbours to get between samples.
    rows = np.arange(len(ac))
    before, peak, after = ac[rows, lag - 1], ac[rows, lag], ac[rows, lag + 1]
    curvature = before - 2 * peak + after
    shift = np.where(np.abs(curvature) > EPS, 0.5 * (before - after) / (curvature + EPS), 0.0)

    r = np.clip(peak, 0.0, 0.9999)
    f0 = sr / (lag + np.clip(shift, -0.5, 0.5))
    return np.where(r > 0.45, f0, 0.0), r


def frame_features(audio: np.ndarray, mask: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Build the (frames, 49) matrix the models are trained on.

    Columns: 13 MFCCs, their deltas, their delta-deltas, then 10 prosody and
    voice-quality values.
    """
    sr = cfg.sample_rate
    frame_length = int(sr * cfg.frame_ms / 1000)
    hop = int(sr * cfg.hop_ms / 1000)
    frames = frame_signal(audio, frame_length, hop)

    # --- spectral shape ---
    power = np.abs(rfft(frames * np.hamming(frame_length), cfg.n_fft, axis=1)) ** 2
    log_mel = np.log(power @ mel_filterbank(cfg).T + EPS)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, : cfg.n_mfcc]

    # --- pitch ---
    f0, r = pitch_and_periodicity(audio, cfg)

    # The pitch tracker uses a longer window, so the lengths can differ by a
    # frame or two. Trim everything to the shortest.
    n = min(len(mfcc), len(f0), len(mask))
    mfcc = mfcc[:n]
    power = power[:n]
    frames = frames[:n]
    f0 = f0[:n]
    r = r[:n]
    mask = mask[:n]
    voiced = (f0 > 0) & mask

    freqs = np.linspace(0, sr / 2, power.shape[1])
    total_power = power.sum(axis=1) + EPS
    centroid = (power @ freqs) / total_power
    flatness = np.exp(np.mean(np.log(power + EPS), axis=1)) / (total_power / power.shape[1])
    zero_crossings = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    energy = np.log(np.mean(frames ** 2, axis=1) + EPS)

    # --- voice quality, only meaningful on voiced frames ---
    hnr = np.where(voiced, 10 * np.log10(r[:n] / (1 - r[:n]) + EPS), 0.0)
    period = np.where(voiced, 1.0 / np.maximum(f0, 1.0), 0.0)
    amplitude = np.abs(frames).max(axis=1)

    # Jitter and shimmer compare a frame with the one before it, so we need
    # both to be voiced.
    both_voiced = voiced & np.roll(voiced, 1)
    both_voiced[0] = False
    jitter = np.where(both_voiced, np.abs(period - np.roll(period, 1)) / (period + EPS), 0.0)
    shimmer = np.where(
        both_voiced, np.abs(amplitude - np.roll(amplitude, 1)) / (amplitude + EPS), 0.0
    )

    # The order matters: biomarkers() and feature_groups() pick these by position.
    prosody = np.stack([
        np.where(voiced, np.log(np.maximum(f0, 1.0)), 0.0),  # 0: log pitch
        voiced.astype(float),                                # 1: voiced?
        energy,                                              # 2
        zero_crossings,                                      # 3
        centroid / (sr / 2),                                 # 4
        flatness,                                            # 5
        np.clip(hnr, -20, 40) / 40,                          # 6
        np.clip(jitter, 0, 1),                               # 7
        np.clip(shimmer, 0, 1),                              # 8
        mask.astype(float),                                  # 9: speech?
    ], axis=1)

    features = np.concatenate([mfcc, deltas(mfcc), deltas(deltas(mfcc)), prosody], axis=1)
    return np.nan_to_num(features).astype(np.float32)


BIOMARKER_NAMES = [
    "duration_s", "speech_ratio", "pause_rate_per_s", "mean_pause_s", "max_pause_s",
    "f0_mean_hz", "f0_std_semitones", "jitter_est", "shimmer_est", "hnr_db",
    "syllable_rate_est", "energy_std",
]


def _find_pauses(speech: np.ndarray, hop_s: float) -> list[float]:
    """Lengths (in seconds) of the gaps of 150 ms or more inside the speech.

    Silence before the first word and after the last one doesn't count.
    """
    pauses = []
    if not speech.any():
        return pauses

    first, last = np.flatnonzero(speech)[[0, -1]]
    silent_frames = 0
    for is_speech in speech[first: last + 1]:
        if is_speech:
            if silent_frames * hop_s >= 0.15:
                pauses.append(silent_frames * hop_s)
            silent_frames = 0
        else:
            silent_frames += 1
    return pauses


def biomarkers(features: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Summarise a recording as the 12 values listed in BIOMARKER_NAMES."""
    hop_s = cfg.hop_ms / 1000
    prosody = features[:, 3 * cfg.n_mfcc:]
    log_f0 = prosody[:, 0]
    voiced = prosody[:, 1] > 0.5
    energy = prosody[:, 2]
    speech = prosody[:, 9] > 0.5
    duration = len(features) * hop_s

    pauses = _find_pauses(speech, hop_s)

    # Pitch spread is in semitones so that high and low voices are comparable.
    f0 = np.exp(log_f0[voiced]) if voiced.any() else np.zeros(1)
    semitones = 12 * np.log2(f0 / np.median(f0)) if voiced.any() else np.zeros(1)

    # Very rough syllable counter: peaks in the smoothed loudness curve.
    envelope = np.convolve(np.exp(energy), np.ones(9) / 9, mode="same")
    middle = envelope[1:-1]
    peaks = (
        (middle > envelope[:-2])
        & (middle >= envelope[2:])
        & speech[1:-1]
        & (middle > envelope.mean())
    )

    def voiced_mean(column):
        return float(prosody[voiced, column].mean()) if voiced.any() else 0.0

    return np.array([
        duration,
        speech.mean(),
        len(pauses) / duration,
        np.mean(pauses) if pauses else 0.0,
        max(pauses, default=0.0),
        f0.mean(),
        semitones.std(),
        voiced_mean(7),       # jitter
        voiced_mean(8),       # shimmer
        voiced_mean(6) * 40,  # HNR, undoing the scaling from frame_features
        peaks.sum() / max(speech.sum() * hop_s, hop_s),
        energy[speech].std() if speech.any() else 0.0,
    ], dtype=np.float32)
