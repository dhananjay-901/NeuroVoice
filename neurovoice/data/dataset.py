"""Reading the manifest, caching features, splitting and segmenting.

The manifest is a CSV with `path`, `subject_id` and `label` (0 = control,
1 = patient). `age`, `sex`, `site` and `task` are optional extras.

The one rule that matters most in this file: a person is never split across
training, validation and test. Otherwise a model can just learn their voice.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from ..audio.features import biomarkers, frame_features
from ..audio.preprocess import preprocess
from ..config import Config


@dataclass
class Recording:
    path: str
    subject_id: str
    label: int
    features: np.ndarray  # (frames, features)
    markers: np.ndarray   # the recording-level biomarkers
    meta: dict            # whatever other columns the manifest had


def read_manifest(path: str | Path) -> list[dict]:
    """Load the CSV and check it makes sense."""
    path = Path(path)
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        raise ValueError("empty manifest")
    missing = {"path", "subject_id", "label"} - set(rows[0])
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")

    label_of_subject: dict[str, int] = {}
    for row in rows:
        # Relative paths are taken to be relative to the manifest itself.
        audio_path = Path(row["path"])
        row["path"] = str(audio_path if audio_path.is_absolute() else path.parent / audio_path)

        row["label"] = int(row["label"])
        if row["label"] not in (0, 1):
            raise ValueError("label must be 0 or 1")

        # The same person can't be both a patient and a control.
        first_seen = label_of_subject.setdefault(row["subject_id"], row["label"])
        if first_seen != row["label"]:
            raise ValueError(f"subject {row['subject_id']} has conflicting labels")
    return rows


def load_recordings(manifest: str | Path, cfg: Config,
                    cache: str | Path | None = None) -> list[Recording]:
    """Extract features for every file, reusing cached results where we can."""
    cache = Path(cache) if cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    recordings = []
    for row in read_manifest(manifest):
        # The cache key changes if the file or the audio settings change.
        stat = Path(row["path"]).stat()
        fingerprint = [row["path"], stat.st_size, stat.st_mtime_ns, cfg.to_dict()["audio"]]
        key = hashlib.sha1(json.dumps(fingerprint).encode()).hexdigest()
        cached = cache / f"{key}.npz" if cache else None

        if cached and cached.exists():
            with np.load(cached) as saved:
                features, markers = saved["features"], saved["markers"]
        else:
            audio, mask = preprocess(row["path"], cfg.audio)
            features = frame_features(audio, mask, cfg.audio)
            markers = biomarkers(features, cfg.audio)
            if cached:
                np.savez_compressed(cached, features=features, markers=markers)

        meta = {k: v for k, v in row.items() if k not in ("path", "subject_id", "label")}
        recordings.append(Recording(
            row["path"], row["subject_id"], row["label"], features, markers, meta
        ))
    return recordings


def subject_splits(recs: list[Recording], folds: int, val_fraction: float, seed: int):
    """Yield (train, validation, test) indices for each outer fold."""
    labels = np.array([r.label for r in recs])
    groups = np.array([r.subject_id for r in recs])
    outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)

    for fold, (dev, test) in enumerate(outer.split(labels, labels, groups)):
        # Carve the validation set out of what's left, again by person.
        subjects = np.unique(groups[dev])
        subject_labels = np.array([labels[groups == s][0] for s in subjects])
        inner = StratifiedShuffleSplit(1, test_size=val_fraction, random_state=seed + fold)
        train_subjects, val_subjects = next(inner.split(subjects, subject_labels))

        train = dev[np.isin(groups[dev], subjects[train_subjects])]
        val = dev[np.isin(groups[dev], subjects[val_subjects])]
        yield train, val, test


class Standardiser:
    """Z-score each feature.

    Fit this on the training recordings only, or information from the test set
    leaks into the model.
    """

    def fit(self, recs: list[Recording]) -> "Standardiser":
        all_frames = np.concatenate([r.features for r in recs])
        self.mean = all_frames.mean(axis=0).astype(np.float32)
        self.std = (all_frames.std(axis=0) + 1e-6).astype(np.float32)
        return self

    def __call__(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) / self.std


def segment(features: np.ndarray, frames: int, hop: int, max_segments: int) -> np.ndarray:
    """Cut one recording into fixed-length pieces: (pieces, frames, features)."""
    n_frames, _ = features.shape

    # Too short for even one piece: pad it with zeros.
    if n_frames <= frames:
        return np.pad(features, ((0, frames - n_frames), (0, 0)))[None]

    starts = list(range(0, n_frames - frames + 1, hop))
    # Add one last piece flush with the end, so no audio gets dropped.
    if starts[-1] != n_frames - frames:
        starts.append(n_frames - frames)
    # If there are too many, keep an evenly spaced selection.
    if len(starts) > max_segments:
        keep = np.linspace(0, len(starts) - 1, max_segments).astype(int)
        starts = [starts[i] for i in keep]

    return np.stack([features[s: s + frames] for s in starts])


class SegmentSet(torch.utils.data.Dataset):
    """All the segments from a list of recordings, ready for training."""

    def __init__(self, recs: list[Recording], scaler: Standardiser, cfg: Config):
        pieces, labels, recording_ids = [], [], []
        for index, rec in enumerate(recs):
            segments = segment(scaler(rec.features), cfg.segment.frames,
                               cfg.segment.hop_frames, cfg.segment.max_segments)
            pieces.append(segments)
            labels += [rec.label] * len(segments)
            recording_ids += [index] * len(segments)

        self.x = torch.from_numpy(np.concatenate(pieces)).float()
        self.y = torch.tensor(labels).float()
        self.rec = torch.tensor(recording_ids)

        # Weight segments so every person counts the same overall, however
        # much they happened to talk.
        subject_of_segment = [recs[i].subject_id for i in recording_ids]
        counts = {s: subject_of_segment.count(s) for s in set(subject_of_segment)}
        weights = torch.tensor([1.0 / counts[s] for s in subject_of_segment])
        self.w = weights * len(weights) / weights.sum()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i], self.w[i], self.rec[i]
