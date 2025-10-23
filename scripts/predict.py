"""Predict the sentiment for raw review text using a trained model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amazon_reviews import NaiveBayesTextClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "text",
        type=str,
        help="The review text to analyse.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/naive_bayes.json"),
        help="Path to a trained model produced by scripts/train_model.py",
    )
    parser.add_argument(
        "--proba",
        action="store_true",
        help="If set, returns the probability distribution across classes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(
            f"Could not locate a trained model at {args.model_path!s}. "
            "Run scripts/train_model.py first."
        )

    classifier = NaiveBayesTextClassifier.load(args.model_path)
    if args.proba:
        probabilities = classifier.predict_proba(args.text)
        print(json.dumps(probabilities, indent=2))
    else:
        label = classifier.predict([args.text])[0]
        print(label)


if __name__ == "__main__":
    main()
