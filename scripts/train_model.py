"""Command line entry point to train the Naive Bayes sentiment classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amazon_reviews import (
    NaiveBayesTextClassifier,
    compute_classification_report,
    iter_texts_and_labels,
    load_dataset,
    split_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("amazon_reviews.csv"),
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/naive_bayes.json"),
        help="Where to store the trained model.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of the dataset to reserve for evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=13,
        help="Random seed controlling the train/test split.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Additive smoothing parameter for the Naive Bayes model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.data_path)
    train, test = split_dataset(dataset, test_ratio=args.test_ratio, seed=args.seed)

    classifier = NaiveBayesTextClassifier(alpha=args.alpha)
    train_texts, train_labels = zip(*iter_texts_and_labels(train))
    classifier.fit(train_texts, train_labels)

    test_texts, test_labels = zip(*iter_texts_and_labels(test))
    predictions = classifier.predict(test_texts)
    report = compute_classification_report(test_labels, predictions)

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(args.model_path)

    print("Model saved to", args.model_path)
    print("Evaluation report:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
