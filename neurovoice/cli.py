"""The command line: synth, evaluate, train and predict."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config
from .data.dataset import load_recordings, subject_splits
from .data.synthetic import make_dataset
from .inference import predict_file, save_checkpoint
from .training.trainer import cross_validate, fit, shallow_baseline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neurovoice")
    commands = parser.add_subparsers(dest="cmd", required=True)

    synth = commands.add_parser("synth", help="make synthetic test data")
    synth.add_argument("out")
    synth.add_argument("--subjects", type=int, default=40)
    synth.add_argument("--seconds", type=float, default=6.0)

    # evaluate and train take the same basic arguments
    for name in ("evaluate", "train"):
        command = commands.add_parser(name)
        command.add_argument("manifest")
        command.add_argument("--config")
        command.add_argument("--out", default="runs")
    commands.choices["evaluate"].add_argument(
        "--models", nargs="+", default=["rnn", "lstm", "gnn", "fusion"])
    commands.choices["train"].add_argument("--model", default="fusion")

    predict = commands.add_parser("predict")
    predict.add_argument("checkpoint")
    predict.add_argument("wav")
    predict.add_argument("--explain", action="store_true")
    return parser


def run_evaluate(args, cfg, recs, out: Path):
    """Cross-validate the baselines and models, then print a summary table."""
    # Baselines go first: if the confound check fails, you want to know early.
    results = [
        shallow_baseline(recs, cfg, "confounds"),
        shallow_baseline(recs, cfg, "markers"),
    ]
    results += [cross_validate(recs, cfg, model) for model in args.models]
    (out / "results.json").write_text(json.dumps(
        {"config": cfg.to_dict(), "results": results}, indent=2))

    print(f"{'model':18s} {'AUC [95% CI]':22s} {'sens':>5s} {'spec':>5s} {'ECE':>5s}")
    for result in results:
        scores = result["metrics"]
        low, high = result["ci95"]["roc_auc"]
        print(f"{result['model']:18s} {scores['roc_auc']:.3f} [{low:.3f}, {high:.3f}]   "
              f"{scores['sensitivity']:.2f}  {scores['specificity']:.2f}  {scores['ece']:.2f}")


def run_train(args, cfg, recs, out: Path):
    """Fit one model to keep and use.

    There's no test set here, so quote performance from `evaluate`, not this.
    """
    train_idx, val_idx, test_idx = next(subject_splits(
        recs, cfg.train.outer_folds, cfg.train.val_fraction, cfg.train.seed))

    # Nothing needs to be held back for testing, so train on that part too.
    everything_but_val = list(train_idx) + list(test_idx)
    model, scaler, temperature, threshold, _ = fit(
        [recs[i] for i in everything_but_val], [recs[i] for i in val_idx],
        cfg, args.model, cfg.train.seed)

    n_val = len({recs[i].subject_id for i in val_idx})
    if n_val < 30:
        print(f"WARNING: only {n_val} validation subjects; temperature and threshold "
              "are unstable and the clinical-review flag should not be relied on.")

    path = out / f"{args.model}.pt"
    save_checkpoint(path, model, scaler, cfg, args.model, temperature, threshold)
    print(f"saved {path} (temperature={temperature:.3f}, threshold={threshold:.3f})")


def main(argv=None):
    args = build_parser().parse_args(argv)

    # These two don't need a dataset loaded.
    if args.cmd == "synth":
        print(make_dataset(args.out, args.subjects, seconds=args.seconds))
        return
    if args.cmd == "predict":
        print(json.dumps(predict_file(args.checkpoint, args.wav, args.explain), indent=2))
        return

    cfg = Config.load(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = load_recordings(args.manifest, cfg, cache=out / "cache")

    if args.cmd == "evaluate":
        run_evaluate(args, cfg, recs, out)
    else:
        run_train(args, cfg, recs, out)


if __name__ == "__main__":
    main()
