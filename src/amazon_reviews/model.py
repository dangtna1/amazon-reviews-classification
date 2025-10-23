"""Implementation of a multinomial Naive Bayes text classifier."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

from .preprocessing import tokenize


@dataclass
class NaiveBayesModelState:
    """Encapsulates the learnt parameters of the classifier."""

    class_priors: Dict[str, float] = field(default_factory=dict)
    token_log_probs: Dict[str, Dict[str, float]] = field(default_factory=dict)
    default_log_probs: Dict[str, float] = field(default_factory=dict)
    vocabulary: List[str] = field(default_factory=list)
    alpha: float = 1.0


class NaiveBayesTextClassifier:
    """A light-weight multinomial Naive Bayes model for text classification."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0.0:
            raise ValueError("alpha must be strictly positive")
        self.alpha = alpha
        self._state: NaiveBayesModelState | None = None

    @property
    def is_fitted(self) -> bool:
        return self._state is not None

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> None:
        """Estimate the model parameters from ``texts`` and ``labels``."""

        token_counts: Dict[str, Counter] = defaultdict(Counter)
        class_counts: Counter = Counter()
        total_tokens: Dict[str, int] = defaultdict(int)
        vocabulary: set[str] = set()

        for text, label in zip(texts, labels):
            class_counts[label] += 1
            tokens = tokenize(text)
            if not tokens:
                continue
            vocabulary.update(tokens)
            token_counter = token_counts[label]
            for token in tokens:
                token_counter[token] += 1
                total_tokens[label] += 1

        if not class_counts:
            raise ValueError("Cannot fit model on empty data")

        total_examples = sum(class_counts.values())
        class_priors = {
            label: math.log(count / total_examples) for label, count in class_counts.items()
        }

        vocab_size = len(vocabulary) or 1
        token_log_probs: Dict[str, Dict[str, float]] = {}
        default_log_probs: Dict[str, float] = {}
        for label, counts in token_counts.items():
            denominator = total_tokens[label] + self.alpha * vocab_size
            token_log_probs[label] = {}
            default_log_probs[label] = math.log(self.alpha / denominator)
            for token in vocabulary:
                numerator = counts[token] + self.alpha
                token_log_probs[label][token] = math.log(numerator / denominator)

        self._state = NaiveBayesModelState(
            class_priors=class_priors,
            token_log_probs=token_log_probs,
            default_log_probs=default_log_probs,
            vocabulary=sorted(vocabulary),
            alpha=self.alpha,
        )

    def _predict_log_proba_single(self, text: str) -> Dict[str, float]:
        if not self.is_fitted or self._state is None:
            raise RuntimeError("Model must be fit before calling predict")

        tokens = tokenize(text)
        if not tokens:
            tokens = [""]

        log_scores: Dict[str, float] = {}
        vocab = self._state.vocabulary

        for label, prior in self._state.class_priors.items():
            score = prior
            token_probs = self._state.token_log_probs[label]
            for token in tokens:
                log_prob = token_probs.get(token, self._state.default_log_probs[label])
                score += log_prob
            log_scores[label] = score
        return log_scores

    def predict(self, texts: Iterable[str]) -> List[str]:
        """Predict the label for each text in ``texts``."""

        return [self._predict_single(text) for text in texts]

    def _predict_single(self, text: str) -> str:
        log_scores = self._predict_log_proba_single(text)
        return max(log_scores.items(), key=lambda item: item[1])[0]

    def predict_proba(self, text: str) -> Dict[str, float]:
        """Return the posterior probabilities for each label."""

        log_scores = self._predict_log_proba_single(text)
        max_log = max(log_scores.values())
        exp_scores = {label: math.exp(score - max_log) for label, score in log_scores.items()}
        normaliser = sum(exp_scores.values()) or 1.0
        return {label: value / normaliser for label, value in exp_scores.items()}

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Serialise the model to ``path`` as JSON."""

        if not self.is_fitted or self._state is None:
            raise RuntimeError("Model must be trained before saving")

        payload = {
            "class_priors": self._state.class_priors,
            "token_log_probs": self._state.token_log_probs,
            "default_log_probs": self._state.default_log_probs,
            "vocabulary": self._state.vocabulary,
            "alpha": self._state.alpha,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NaiveBayesTextClassifier":
        """Load a previously saved model from ``path``."""

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        instance = cls(alpha=payload.get("alpha", 1.0))
        instance._state = NaiveBayesModelState(
            class_priors={k: float(v) for k, v in payload["class_priors"].items()},
            token_log_probs={
                label: {token: float(value) for token, value in probs.items()}
                for label, probs in payload["token_log_probs"].items()
            },
            default_log_probs={
                label: float(value)
                for label, value in payload.get("default_log_probs", {}).items()
            },
            vocabulary=list(payload["vocabulary"]),
            alpha=float(payload.get("alpha", 1.0)),
        )
        if not instance._state.default_log_probs:
            raise ValueError("Model payload missing default_log_probs; retrain the model.")
        return instance
