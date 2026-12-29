"""All the settings for an experiment, in one place.

Anything you might want to change lives here (or in a YAML file that overrides
it), so a saved config is enough to tell how a result was produced.
"""
from __future__ import annotations

import dataclasses as dc
from pathlib import Path

import yaml


@dc.dataclass
class AudioConfig:
    sample_rate: int = 16000
    frame_ms: float = 25.0          # analysis window
    hop_ms: float = 10.0            # step between windows
    n_fft: int = 512
    n_mels: int = 40
    n_mfcc: int = 13
    fmin: float = 50.0              # mel filterbank range, Hz
    fmax: float = 7600.0
    f0_min: float = 60.0            # pitch search range, Hz
    f0_max: float = 450.0
    vad_threshold_db: float = 30.0  # how far below the loud parts still counts as speech
    target_rms_db: float = -25.0    # loudness every recording is scaled to


@dc.dataclass
class SegmentConfig:
    frames: int = 300       # 3 seconds at a 10 ms hop
    hop_frames: int = 150   # so neighbouring segments overlap by half
    max_segments: int = 20  # stops very long recordings from taking over


@dc.dataclass
class ModelConfig:
    name: str = "fusion"    # rnn | lstm | gnn | fusion
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.3
    gat_heads: int = 4
    knn: int = 4            # "sounds similar" edges per graph node
    node_frames: int = 10   # frames that make up one graph node (100 ms)


@dc.dataclass
class TrainConfig:
    seed: int = 13
    outer_folds: int = 5
    val_fraction: float = 0.2
    epochs: int = 40
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-2
    patience: int = 8       # epochs without improvement before we stop
    grad_clip: float = 1.0
    focal_gamma: float = 1.5
    augment: bool = True
    target_sensitivity: float = 0.85
    bootstrap: int = 1000   # resamples for the confidence intervals
    device: str = "auto"


@dc.dataclass
class Config:
    audio: AudioConfig = dc.field(default_factory=AudioConfig)
    segment: SegmentConfig = dc.field(default_factory=SegmentConfig)
    model: ModelConfig = dc.field(default_factory=ModelConfig)
    train: TrainConfig = dc.field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        """Start from the defaults and apply a YAML file on top, if given."""
        cfg = cls()
        if path is None:
            return cfg
        overrides = yaml.safe_load(Path(path).read_text()) or {}
        return cfg.update(overrides)

    def update(self, overrides: dict) -> "Config":
        # Fail loudly on unknown names. A typo that silently does nothing is
        # a miserable thing to track down after a long training run.
        for section_name, values in overrides.items():
            section = getattr(self, section_name, None)
            if section is None:
                raise KeyError(f"unknown config section: {section_name}")
            for key, value in values.items():
                if not hasattr(section, key):
                    raise KeyError(f"unknown config key: {section_name}.{key}")
                setattr(section, key, value)
        return self

    def to_dict(self) -> dict:
        return dc.asdict(self)
