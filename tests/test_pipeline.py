"""Tests for the things that would hurt most if they quietly broke."""
import numpy as np
import pytest
import soundfile as sf
import torch

from neurovoice.audio.features import frame_features, pitch_and_periodicity
from neurovoice.audio.preprocess import preprocess
from neurovoice.config import Config
from neurovoice.data.dataset import load_recordings, segment, subject_splits
from neurovoice.data.synthetic import make_dataset
from neurovoice.inference import integrated_gradients, predict_file, save_checkpoint
from neurovoice.models.networks import build_adjacency, build_model
from neurovoice.training import metrics as M
from neurovoice.training.trainer import fit


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A tiny dataset and a tiny config, so the tests stay quick."""
    folder = tmp_path_factory.mktemp("synth")
    cfg = Config().update({
        "train": {"epochs": 2, "batch_size": 8},
        "model": {"hidden": 16, "layers": 1},
    })
    manifest = make_dataset(folder, subjects=16, seconds=4.0)
    return folder, cfg, load_recordings(manifest, cfg, cache=folder / "cache")


@pytest.mark.parametrize("hz", [100.0, 220.0, 400.0])
def test_pitch_tracker_recovers_tone(hz):
    # A pure tone has a known pitch, so there's nowhere to hide.
    t = np.arange(16000) / 16000
    f0, r = pitch_and_periodicity(np.sin(2 * np.pi * hz * t), Config().audio)
    assert np.median(f0) == pytest.approx(hz, rel=0.01)
    assert np.median(r) > 0.9


def test_features_are_finite_on_silence():
    cfg = Config().audio
    features = frame_features(np.zeros(16000, np.float32), np.zeros(98, bool), cfg)
    assert features.shape[1] == 49
    assert np.isfinite(features).all()


def test_no_subject_leakage(data):
    _, cfg, recs = data
    tested = []
    for train, val, test in subject_splits(recs, 4, 0.25, 0):
        people = [{recs[i].subject_id for i in part} for part in (train, val, test)]
        assert not people[0] & people[1]
        assert not people[0] & people[2]
        assert not people[1] & people[2]
        tested += list(people[2])
    # and everybody gets tested exactly once
    assert sorted(tested) == sorted({r.subject_id for r in recs})


def test_segmenting_covers_end():
    features = np.arange(700, dtype=np.float32)[:, None]
    pieces = segment(features, 300, 150, 20)
    assert pieces.shape[1:] == (300, 1)
    assert pieces[-1, -1, 0] == 699  # the very last frame made it in


@pytest.mark.parametrize("name", ["rnn", "lstm", "gnn", "fusion"])
def test_models_forward_backward(name):
    model = build_model(name, 49, Config().model)
    out = model(torch.randn(3, 300, 49))
    assert out.shape == (3,)
    out.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_adjacency_symmetric_with_self_loops():
    adjacency = build_adjacency(torch.randn(2, 12, 8), 3)
    assert torch.equal(adjacency, adjacency.transpose(1, 2))
    assert adjacency.diagonal(dim1=1, dim2=2).all()


def test_threshold_meets_target():
    p = np.linspace(0, 1, 20)
    y = np.ones(20, int)
    threshold = M.threshold_for_sensitivity(p, y, 0.85)
    assert (p >= threshold).mean() >= 0.85


def test_integrated_gradients_completeness():
    """The attributions should add up to the change in the model's output."""
    model = build_model("gnn", 8, Config().model).eval()
    # With a single node the graph can't change along the way.
    x = torch.randn(1, 10, 8)
    attributions = integrated_gradients(model, x, steps=200)
    with torch.no_grad():
        change = model(x) - model(torch.zeros_like(x))
    assert attributions.sum().item() == pytest.approx(change.item(), abs=0.05)


def test_train_save_predict(data):
    """The whole journey: train, save, load and score a file."""
    folder, cfg, recs = data
    model, scaler, temperature, threshold, history = fit(recs[:24], recs[24:], cfg, "fusion", 0)
    assert history

    save_checkpoint(folder / "m.pt", model, scaler, cfg, "fusion", temperature, threshold)
    report = predict_file(folder / "m.pt", recs[0].path, explain=True)
    assert 0 <= report["probability"] <= 1
    assert sum(report["attribution_share"].values()) == pytest.approx(1, abs=0.01)


def test_short_audio_rejected(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros(100), 16000)
    with pytest.raises(ValueError):
        preprocess(str(tmp_path / "a.wav"), Config().audio)
