import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amazon_reviews import NaiveBayesTextClassifier
from amazon_reviews.evaluation import compute_classification_report
from amazon_reviews.preprocessing import tokenize


class TokenizeTests(unittest.TestCase):
    def test_tokenize_basic(self) -> None:
        text = "The Laptop's stand is AMAZING!"
        self.assertEqual(tokenize(text), ["the", "laptop's", "stand", "is", "amazing"])


class ClassifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = [
            "great product works like a charm",
            "excellent quality and fast shipping",
            "very disappointed poor build quality",
            "terrible support and awful experience",
        ]
        self.labels = ["positive", "positive", "negative", "negative"]

    def test_fit_and_predict(self) -> None:
        model = NaiveBayesTextClassifier(alpha=1.0)
        model.fit(self.texts, self.labels)
        predictions = model.predict([
            "fast shipping and great quality",
            "awful build and terrible support",
        ])
        self.assertEqual(predictions, ["positive", "negative"])

    def test_serialization_roundtrip(self) -> None:
        model = NaiveBayesTextClassifier(alpha=0.5)
        model.fit(self.texts, self.labels)
        with tempfile.NamedTemporaryFile(suffix=".json") as handle:
            model.save(handle.name)
            handle.seek(0)
            payload = json.loads(handle.read().decode("utf-8"))
            self.assertIn("class_priors", payload)
            restored = NaiveBayesTextClassifier.load(handle.name)
        self.assertEqual(
            restored.predict(["great support"]),
            model.predict(["great support"]),
        )

    def test_classification_report_structure(self) -> None:
        model = NaiveBayesTextClassifier()
        model.fit(self.texts, self.labels)
        predictions = model.predict(self.texts)
        report = compute_classification_report(self.labels, predictions)
        self.assertIn("positive", report)
        self.assertIn("negative", report)
        self.assertIn("overall", report)
        self.assertIn("accuracy", report["overall"])


if __name__ == "__main__":
    unittest.main()
