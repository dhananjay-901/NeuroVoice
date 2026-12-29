"""Saving a trained model, using it on a new file, and asking why it said that."""
from __future__ import annotations

import numpy as np
import torch

from .audio.features import BIOMARKER_NAMES, biomarkers, frame_features
from .audio.preprocess import preprocess
from .config import Config
from .data.dataset import Standardiser, segment
from .models.networks import build_model
from .training.metrics import sigmoid


def save_checkpoint(path, model, scaler, cfg: Config, name, temperature, threshold):
    """Store everything needed to use the model later, not just its weights."""
    torch.save({
        "state": model.state_dict(),
        "name": name,
        "config": cfg.to_dict(),
        "mean": torch.from_numpy(scaler.mean),
        "std": torch.from_numpy(scaler.std),
        "temperature": float(temperature),
        "threshold": float(threshold),
    }, path)


def load_checkpoint(path):
    """Returns (model, scaler, config, raw checkpoint)."""
    # weights_only=True means loading a file can't run arbitrary code.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config().update(checkpoint["config"])

    scaler = Standardiser()
    scaler.mean = checkpoint["mean"].numpy()
    scaler.std = checkpoint["std"].numpy()

    model = build_model(checkpoint["name"], len(scaler.mean), cfg.model)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, scaler, cfg, checkpoint


def integrated_gradients(model, x: torch.Tensor, steps: int = 32) -> torch.Tensor:
    """How much each value in `x` pushed the output (Sundararajan et al., 2017).

    We walk from an all-zero input (the training average, after scaling) to the
    real one and add up the gradients along the way.
    """
    model.eval()
    total = torch.zeros_like(x)
    for alpha in (torch.arange(steps) + 0.5) / steps:
        point = (alpha * x).requires_grad_(True)
        total += torch.autograd.grad(model(point).sum(), point)[0]
    return x * total / steps


def feature_groups(n_mfcc: int) -> dict[str, slice]:
    """Name the columns, so attributions can be reported in words."""
    base = 3 * n_mfcc
    groups = {
        "mfcc": slice(0, n_mfcc),
        "delta": slice(n_mfcc, 2 * n_mfcc),
        "delta2": slice(2 * n_mfcc, base),
    }
    # Same order as the prosody block in frame_features().
    prosody = ["f0", "voicing", "energy", "zcr", "centroid",
               "flatness", "hnr", "jitter", "shimmer", "speech_mask"]
    for i, name in enumerate(prosody):
        groups[name] = slice(base + i, base + i + 1)
    return groups


def predict_file(checkpoint, wav: str, explain: bool = False) -> dict:
    """Score one recording with a saved model."""
    model, scaler, cfg, saved = load_checkpoint(checkpoint)

    audio, mask = preprocess(wav, cfg.audio)
    features = frame_features(audio, mask, cfg.audio)
    segments = segment(scaler(features), cfg.segment.frames,
                       cfg.segment.hop_frames, cfg.segment.max_segments)
    segments = torch.from_numpy(segments).float()

    with torch.no_grad():
        logits = model(segments).numpy()
    probability = float(sigmoid(logits.mean() / saved["temperature"]))

    markers = biomarkers(features, cfg.audio).round(4)
    report = {
        "probability": probability,
        "flag_for_clinical_review": bool(probability >= saved["threshold"]),
        "threshold": saved["threshold"],
        "segment_probabilities": sigmoid(logits / saved["temperature"]).round(4).tolist(),
        "speech_ratio": float(mask.mean()),
        "biomarkers": dict(zip(BIOMARKER_NAMES, map(float, markers))),
        "warning": "Research software. Not a diagnosis and not a medical device.",
    }

    if explain:
        # Ignore the sign: we only care how much each group mattered.
        attributions = integrated_gradients(model, segments).abs().numpy()
        share = {
            name: float(attributions[..., columns].sum())
            for name, columns in feature_groups(cfg.audio.n_mfcc).items()
        }
        total = sum(share.values()) or 1.0
        ranked = sorted(share.items(), key=lambda item: -item[1])
        report["attribution_share"] = {name: round(value / total, 4) for name, value in ranked}

    return report
