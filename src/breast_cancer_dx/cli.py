"""Command line entry point: ``bcdx train | predict | figures``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .config import Paths, TrainingConfig
from .data import DataValidationError
from .predictor import ModelLoadError, Predictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bcdx", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(), help="project directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="compare models, select one, test it once and save it")
    commands.add_parser("figures", help="redraw every README figure from the saved reports")
    predict = commands.add_parser("predict", help="score a CSV of tumour measurements")
    predict.add_argument("csv", type=Path)
    predict.add_argument("-o", "--output", type=Path, help="write a CSV instead of printing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    paths = Paths(args.root)
    try:
        if args.command == "train":
            from .training import train

            report = train(paths, TrainingConfig())
            test = report["test"]
            print(f"{report['selected_model']} | threshold {report['threshold']}")
            print(f"test {test['confusion']} | ROC AUC {test['metrics']['roc_auc']:.4f}")
        elif args.command == "figures":
            from .plots import draw_all

            draw_all(paths)
        else:
            result = Predictor.load(paths.models).predict(pd.read_csv(args.csv))
            if args.output:
                result.to_csv(args.output, index=False)
            else:
                print(result.to_string())
    except (DataValidationError, ModelLoadError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
