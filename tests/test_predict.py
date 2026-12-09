"""Automatic checks for predict.py and the FastAPI endpoint (run: python -m unittest -v)."""

# json reads the example input files.
import json
# sys and Path let the tests import the project modules from the parent folder.
import sys
from pathlib import Path
# unittest is Python's built-in test framework.
import unittest

# The project folder is one level above this tests/ folder; add it to the import path.
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from fastapi.testclient import TestClient  # noqa: E402  (import after the path fix)

import api  # noqa: E402
from bank_utils import REQUIRED_FEATURES  # noqa: E402
from predict import load_model, predict_record  # noqa: E402


def load_example(name="example_input.json"):
    """Read one of the example customer records as a Python dict."""
    return json.loads((PROJECT_DIR / name).read_text(encoding="utf-8"))


class PredictTests(unittest.TestCase):
    """Checks on the command-line prediction code."""

    def test_model_does_not_use_duration(self):
        """The saved model was fitted on exactly the 19 allowed inputs, without duration."""
        pipeline, _ = load_model()
        self.assertNotIn("duration", list(pipeline.feature_names_in_))
        self.assertEqual(list(pipeline.feature_names_in_), REQUIRED_FEATURES)

    def test_example_returns_label_and_probability(self):
        """A valid record gives yes/no and a probability between 0 and 1."""
        result = predict_record(load_example())
        self.assertIn(result["prediction"], {"yes", "no"})
        self.assertGreaterEqual(result["probability_yes"], 0.0)
        self.assertLessEqual(result["probability_yes"], 1.0)

    def test_unseen_category_does_not_crash(self):
        """job = "astronaut" was never seen in training; prediction still works and is reported."""
        result = predict_record(load_example("example_input_unseen.json"))
        self.assertIn(result["prediction"], {"yes", "no"})
        self.assertTrue(any("astronaut" in n for n in result["notes"]))

    def test_missing_feature_is_a_clear_error(self):
        """A record without euribor3m is rejected with a message naming that field."""
        record = load_example()
        del record["euribor3m"]
        with self.assertRaisesRegex(ValueError, "euribor3m"):
            predict_record(record)

    def test_duration_is_ignored(self):
        """Sending duration changes nothing: the probability is identical and a note says so."""
        record = load_example()
        base = predict_record(record)["probability_yes"]
        record["duration"] = 4000
        result = predict_record(record)
        self.assertEqual(result["probability_yes"], base)
        self.assertTrue(any("duration" in n for n in result["notes"]))


class ApiTests(unittest.TestCase):
    """Checks on the FastAPI service, called in-process (no server needed)."""

    def setUp(self):
        # TestClient sends HTTP requests straight to the app object.
        self.client = TestClient(api.app)

    def test_predict_endpoint(self):
        response = self.client.post("/predict", json=load_example())
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["prediction"], {"yes", "no"})

    def test_predict_endpoint_unseen_category(self):
        response = self.client.post("/predict", json=load_example("example_input_unseen.json"))
        self.assertEqual(response.status_code, 200)

    def test_predict_endpoint_rejects_missing_field(self):
        record = load_example()
        del record["age"]
        response = self.client.post("/predict", json=record)
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
