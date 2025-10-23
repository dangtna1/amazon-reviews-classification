"""Utilities for working with the Amazon reviews dataset."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class ReviewExample:
    """Represents a single cleaned review and its sentiment label."""

    sentiment: str
    text: str


def load_dataset(path: str | Path) -> List[ReviewExample]:
    """Load the pre-cleaned dataset from ``path``.

    Parameters
    ----------
    path:
        Path to the CSV file containing the dataset. The file must expose the
        ``sentiments`` and ``cleaned_review`` columns as produced by the
        exploratory notebooks shipped with the project.
    """

    resolved_path = Path(path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Dataset not found at {resolved_path!s}")

    examples: List[ReviewExample] = []
    with resolved_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sentiment = (row.get("sentiments") or "").strip()
            text = (row.get("cleaned_review") or "").strip()
            if not sentiment or not text:
                # Skip malformed rows.
                continue
            examples.append(ReviewExample(sentiment=sentiment, text=text))
    if not examples:
        raise ValueError(
            "The dataset appears to be empty or missing the required columns."
        )
    return examples


def split_dataset(
    examples: Sequence[ReviewExample],
    test_ratio: float = 0.2,
    seed: int | None = None,
) -> Tuple[List[ReviewExample], List[ReviewExample]]:
    """Split ``examples`` into train and test partitions.

    Parameters
    ----------
    examples:
        A sequence of :class:`ReviewExample` values.
    test_ratio:
        Fraction of examples to reserve for evaluation.
    seed:
        Optional random seed to ensure reproducibility.
    """

    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be in the (0, 1) interval")
    indices = list(range(len(examples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    pivot = int(len(indices) * (1.0 - test_ratio))
    train_idx, test_idx = indices[:pivot], indices[pivot:]
    train = [examples[i] for i in train_idx]
    test = [examples[i] for i in test_idx]
    return train, test


def iter_texts_and_labels(
    examples: Iterable[ReviewExample],
) -> Iterable[Tuple[str, str]]:
    """Yield ``(text, label)`` pairs from the provided examples."""

    for example in examples:
        yield example.text, example.sentiment
