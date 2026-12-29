"""Training, cross-validation and the simple baselines.

The idea throughout: every choice (which epoch, which temperature, which
threshold) is made on validation data. The test fold is only looked at once,
right at the end.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from ..audio.augment import augment
from ..config import Config
from ..data.dataset import Recording, SegmentSet, Standardiser, subject_splits
from ..models.networks import build_model, count_parameters
from . import metrics as M


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def focal_loss(logit, target, weight, gamma: float):
    """Cross-entropy that turns down the volume on examples already got right."""
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    prob_of_truth = torch.exp(-bce)
    return (weight * (1 - prob_of_truth) ** gamma * bce).mean()


@torch.no_grad()
def predict_subjects(model, ds: SegmentSet, recs, device, batch: int = 64):
    """Get one score per person: average segments, then average recordings.

    Returns (subject ids, logits, labels).
    """
    model.eval()
    segment_logits = torch.cat([
        model(ds.x[i: i + batch].to(device)).cpu() for i in range(0, len(ds), batch)
    ]).numpy()

    recording_logits = [segment_logits[ds.rec.numpy() == i].mean() for i in range(len(recs))]

    subjects = sorted({r.subject_id for r in recs})
    logits = np.array([
        np.mean([recording_logits[i] for i, r in enumerate(recs) if r.subject_id == s])
        for s in subjects
    ])
    labels = np.array([next(r.label for r in recs if r.subject_id == s) for s in subjects])
    return subjects, logits, labels


def fit(train: list[Recording], val: list[Recording], cfg: Config, name: str, seed: int):
    """Train one model, keeping the epoch that did best on validation.

    Returns (model, scaler, temperature, threshold, history).
    """
    set_seed(seed)
    device = pick_device(cfg.train.device)

    scaler = Standardiser().fit(train)  # training data only
    train_set = SegmentSet(train, scaler, cfg)
    val_set = SegmentSet(val, scaler, cfg)

    model = build_model(name, train_set.x.shape[-1], cfg.model).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg.train.epochs)
    loader = DataLoader(
        train_set, batch_size=cfg.train.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    # Balance the two classes in the loss.
    positive_weight = train_set.w[train_set.y == 1].sum()
    total_weight = train_set.w.sum()
    class_weight = {
        1: float(total_weight / (2 * positive_weight)),
        0: float(total_weight / (2 * (total_weight - positive_weight))),
    }

    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(cfg.train.epochs):
        model.train()
        running_loss = 0.0
        for x, y, w, _ in loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            if cfg.train.augment:
                x = augment(x)
            w = w * torch.where(y == 1, class_weight[1], class_weight[0])

            loss = focal_loss(model(x), y, w, cfg.train.focal_gamma)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimiser.step()
            running_loss += loss.item() * len(y)
        schedule.step()

        # Check progress on people, not segments.
        _, val_logits, val_labels = predict_subjects(model, val_set, val, device)
        val_loss = F.binary_cross_entropy_with_logits(
            torch.tensor(val_logits), torch.tensor(val_labels, dtype=torch.float32)
        ).item()
        history.append({
            "epoch": epoch + 1,
            "train_loss": running_loss / len(train_set),
            "val_loss": val_loss,
        })

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.train.patience:
                break

    model.load_state_dict(best_state)

    # With the model fixed, calibrate it and choose the threshold.
    _, val_logits, val_labels = predict_subjects(model, val_set, val, device)
    temperature = M.fit_temperature(val_logits, val_labels)
    threshold = M.threshold_for_sensitivity(
        M.sigmoid(val_logits / temperature), val_labels, cfg.train.target_sensitivity
    )
    return model, scaler, temperature, threshold, history


def cross_validate(recs: list[Recording], cfg: Config, name: str, log=print) -> dict:
    """Train and test one architecture across all the outer folds."""
    device = pick_device(cfg.train.device)
    predictions, histories = [], []
    started = time.time()

    splits = subject_splits(recs, cfg.train.outer_folds, cfg.train.val_fraction, cfg.train.seed)
    for fold, (train_idx, val_idx, test_idx) in enumerate(splits):
        train = [recs[i] for i in train_idx]
        val = [recs[i] for i in val_idx]
        test = [recs[i] for i in test_idx]

        model, scaler, temperature, threshold, history = fit(
            train, val, cfg, name, cfg.train.seed + fold
        )
        subjects, logits, labels = predict_subjects(
            model, SegmentSet(test, scaler, cfg), test, device
        )
        probs = M.sigmoid(logits / temperature)
        predictions += [
            {"subject": s, "fold": fold, "y": int(label), "p": float(prob),
             "decision": int(prob >= threshold)}
            for s, label, prob in zip(subjects, labels, probs)
        ]
        histories.append(history)
        log(f"[{name}] fold {fold + 1}/{cfg.train.outer_folds}: "
            f"epochs={len(history)} T={temperature:.2f} threshold={threshold:.2f}")

    y = np.array([r["y"] for r in predictions])
    p = np.array([r["p"] for r in predictions])
    decision = np.array([r["decision"] for r in predictions])

    # AUC per fold too, skipping any fold that only has one class.
    fold_auc = []
    for k in range(cfg.train.outer_folds):
        in_fold = np.array([r["fold"] == k for r in predictions])
        if len(np.unique(y[in_fold])) == 2:
            fold_auc.append(float(M.roc_auc_score(y[in_fold], p[in_fold])))

    return {
        "model": name,
        "parameters": count_parameters(model),
        "subjects": len(predictions),
        "metrics": M.evaluate(y, p, decision),
        "ci95": M.bootstrap_ci(y, p, decision, cfg.train.bootstrap, cfg.train.seed),
        "fold_auc": fold_auc,
        "seconds": round(time.time() - started, 1),
        "predictions": predictions,
        "history": histories,
    }


def shallow_baseline(recs: list[Recording], cfg: Config, kind: str) -> dict:
    """A plain logistic regression, run on the same splits as the deep models.

    kind="markers": uses the interpretable voice biomarkers. If a neural network
    can't beat this, it isn't earning its keep.

    kind="confounds": uses only recording length, background level, age and sex.
    None of these should predict disease. If they do, the dataset is biased and
    you shouldn't believe any other score until that's fixed.
    """
    def features_for(rec: Recording):
        if kind == "markers":
            return rec.markers

        hop_s = cfg.audio.hop_ms / 1000
        prosody = rec.features[:, 3 * cfg.audio.n_mfcc:]
        quiet = prosody[prosody[:, 9] < 0.5]  # frames without speech
        noise_floor = quiet[:, 2].mean() if len(quiet) else prosody[:, 2].min()
        age = float(rec.meta.get("age") or 0)
        sex = 1.0 if str(rec.meta.get("sex", "")).upper().startswith("F") else 0.0
        return np.array([len(rec.features) * hop_s, noise_floor, age, sex])

    X = np.stack([features_for(r) for r in recs])
    y = np.array([r.label for r in recs])

    rows = []
    splits = subject_splits(recs, cfg.train.outer_folds, cfg.train.val_fraction, cfg.train.seed)
    for train_idx, val_idx, test_idx in splits:
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        classifier.fit(X[train_idx], y[train_idx])

        def score_subjects(indices):
            """Average a person's recordings into one probability."""
            subjects = sorted({recs[i].subject_id for i in indices})
            probs = classifier.predict_proba(X[indices])[:, 1]
            subject_probs = np.array([
                np.mean([probs[j] for j, i in enumerate(indices) if recs[i].subject_id == s])
                for s in subjects
            ])
            subject_labels = np.array([
                next(recs[i].label for i in indices if recs[i].subject_id == s)
                for s in subjects
            ])
            return subject_probs, subject_labels

        val_probs, val_labels = score_subjects(val_idx)
        threshold = M.threshold_for_sensitivity(
            val_probs, val_labels, cfg.train.target_sensitivity
        )
        test_probs, test_labels = score_subjects(test_idx)
        rows += [
            (label, prob, int(prob >= threshold))
            for label, prob in zip(test_labels, test_probs)
        ]

    y, p, decision = (np.array(column) for column in zip(*rows))
    return {
        "model": f"logreg_{kind}",
        "subjects": len(y),
        "metrics": M.evaluate(y, p, decision),
        "ci95": M.bootstrap_ci(y, p, decision, cfg.train.bootstrap, cfg.train.seed),
    }
