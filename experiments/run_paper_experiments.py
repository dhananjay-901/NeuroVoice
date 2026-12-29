"""Re-runs the experiments reported in the paper.

Everything here uses synthetic audio, so the numbers show that the software
works, not that it can detect any disease.

Usage: python experiments/run_paper_experiments.py [output_folder]
"""
import copy
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from neurovoice.config import Config
from neurovoice.data.dataset import load_recordings
from neurovoice.data.synthetic import make_dataset
from neurovoice.training.trainer import cross_validate, shallow_baseline

# name of the ablation -> (model it applies to, setting to change)
ABLATIONS = {
    "gnn_no_similarity_edges": ("gnn", {"model": {"knn": 0}}),
    "lstm_no_augmentation": ("lstm", {"train": {"augment": False}}),
}


def marker_summary(recs):
    """Average biomarkers per class, to check the synthetic signal is there."""
    labels = np.array([r.label for r in recs])
    markers = np.stack([r.markers for r in recs])
    control = markers[labels == 0]
    patient = markers[labels == 1]
    return {
        "control": control.mean(0).tolist(),
        "patient": patient.mean(0).tolist(),
        "control_sd": control.std(0).tolist(),
        "patient_sd": patient.std(0).tolist(),
    }


def make_biased_copy(manifest: Path, trap: Path) -> Path:
    """Copy the dataset, adding background noise to the "patient" files only.

    The speech is untouched. A good audit should notice the shortcut.
    """
    (trap / "wav").mkdir(parents=True, exist_ok=True)
    with open(manifest) as fh:
        rows = list(csv.DictReader(fh))

    rng = np.random.default_rng(0)
    for row in rows:
        audio, sr = sf.read(manifest.parent / row["path"])
        if row["label"] == "1":
            audio = audio + rng.normal(0, 0.01, audio.size)
        sf.write(trap / row["path"], audio, sr)

    with open(trap / "manifest.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return trap / "manifest.csv"


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/paper")
    root.mkdir(parents=True, exist_ok=True)

    base = Config().update({"train": {"epochs": 20, "patience": 6}})
    manifest = make_dataset(root / "data", subjects=120, per_subject=2, seconds=6.0, seed=7)
    recs = load_recordings(manifest, base, cache=root / "cache")

    results = {
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "device": "cpu"},
        "config": base.to_dict(),
    }

    def save():
        # Save as we go, so a crash late in the run doesn't lose everything.
        (root / "results.json").write_text(json.dumps(results, indent=2))

    results["baselines"] = [shallow_baseline(recs, base, k) for k in ("confounds", "markers")]
    results["marker_means"] = marker_summary(recs)

    results["models"] = []
    for name in ("rnn", "lstm", "gnn", "fusion"):
        results["models"].append(cross_validate(recs, base, name))
        save()

    results["ablations"] = {}
    for label, (name, change) in ABLATIONS.items():
        config = copy.deepcopy(base).update(change)
        results["ablations"][label] = cross_validate(recs, config, name)
        save()

    biased_manifest = make_biased_copy(manifest, root / "trap")
    biased_recs = load_recordings(biased_manifest, base, cache=root / "cache")
    results["bias_trap"] = shallow_baseline(biased_recs, base, "confounds")
    save()
    print("DONE")


if __name__ == "__main__":
    main()
