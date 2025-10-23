"""Evaluation metrics for classification models."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List


def compute_classification_report(
    true_labels: Iterable[str], predicted_labels: Iterable[str]
) -> Dict[str, Dict[str, float]]:
    """Compute precision, recall, f1-score, and support for each class."""

    true_counts: Counter = Counter()
    pred_counts: Counter = Counter()
    correct_counts: Counter = Counter()

    for truth, pred in zip(true_labels, predicted_labels):
        true_counts[truth] += 1
        pred_counts[pred] += 1
        if truth == pred:
            correct_counts[truth] += 1

    classes = sorted(set(true_counts) | set(pred_counts))
    report: Dict[str, Dict[str, float]] = {}

    for label in classes:
        tp = correct_counts[label]
        fp = pred_counts[label] - tp
        fn = true_counts[label] - tp

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        report[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": true_counts[label],
        }

    total = sum(true_counts.values()) or 1
    accuracy = sum(correct_counts.values()) / total
    macro_f1 = sum(item["f1"] for item in report.values()) / (len(report) or 1)

    report["overall"] = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "samples": total,
    }
    return report
