"""Amazon Reviews Text Classification utilities."""

from .dataset import iter_texts_and_labels, load_dataset, split_dataset
from .model import NaiveBayesTextClassifier
from .evaluation import compute_classification_report

__all__ = [
    "load_dataset",
    "split_dataset",
    "iter_texts_and_labels",
    "NaiveBayesTextClassifier",
    "compute_classification_report",
]
