# NeuroVoice

Can the way someone speaks hint at a neurodegenerative disease early on? This is
a research pipeline for exploring that question. It compares a bidirectional
RNN, a bidirectional LSTM, a graph attention network (GNN) and a gated fusion of
the three.

**Please note: this is not a medical device.** So far it has only been tested on
synthetic audio, so it makes no claim about diagnostic accuracy.

## Quick start

```bash
pip install -e ".[test]"
pytest -q

# make some fake data and try the whole pipeline on it
neurovoice synth data/demo --subjects 40
neurovoice evaluate data/demo/manifest.csv --config configs/smoke.yaml --out runs/demo
neurovoice train data/demo/manifest.csv --config configs/smoke.yaml --model fusion --out runs/demo
neurovoice predict runs/demo/fusion.pt data/demo/wav/S001_0.wav --explain
```

## Using your own data

Make a CSV with the columns `path`, `subject_id` and `label` (0 = control,
1 = patient). You can also add `age`, `sex`, `site` and `task`. Paths are read
relative to the CSV. Then run `neurovoice evaluate` on it.

Look at the `logreg_confounds` row before anything else. It only sees recording
length, background level, age and sex. If its AUC interval is above 0.5, your
dataset has a shortcut in it, and you shouldn't trust the other scores yet.

Also note that `train` keeps back a validation set but no test set, so always
quote performance from `evaluate`.

## What's where

| Path | What's in it |
| --- | --- |
| `neurovoice/audio` | preprocessing, features, augmentation |
| `neurovoice/data` | manifest, subject-level splits, synthetic audio |
| `neurovoice/models` | RNN, LSTM, GNN and fusion |
| `neurovoice/training` | training, metrics, calibration, baselines |
| `neurovoice/inference.py`, `cli.py` | using a trained model, command line |
| `experiments` | the script and results behind the paper |
| `tests` | automated tests |

## Privacy

A voice can identify a person. Don't commit audio, manifests, feature caches or
model checkpoints.
