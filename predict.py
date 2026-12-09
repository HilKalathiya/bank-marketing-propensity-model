"""Predict whether one customer is likely to subscribe, using the saved model.joblib.

The record must contain the 19 pre-call features (no duration). Examples:

    python predict.py --input example_input.json
    python predict.py --json "{\"age\": 35, \"job\": \"admin.\", ...}"

Output: the yes/no prediction, the estimated probability of "yes" and the threshold used.
If the record has a category the model never saw (e.g. job = "astronaut"), the
prediction still works: that field is simply treated as "none of the known values".
"""

# argparse reads the command-line options (--input / --json).
import argparse
# json reads the customer record and the model metadata.
import json
# sys lets us exit with an error code when the input is invalid.
import sys
# warnings lets us replace sklearn's technical warning with a plain note.
import warnings

# joblib loads the saved Pipeline (preprocessing + model in one object).
import joblib
# pandas turns the record into the one-row table the Pipeline expects.
import pandas as pd

# Column lists and file paths shared with train.py. Importing bank_utils also makes
# add_pdays_flag available, which the saved Pipeline needs.
from bank_utils import (
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    MODEL_META_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    REQUIRED_FEATURES,
)


def load_model():
    """Load the fitted Pipeline and its metadata (chosen threshold, model name)."""
    if not MODEL_PATH.exists():
        sys.exit(f"Error: {MODEL_PATH.name} not found. Run 'python train.py' first.")
    pipeline = joblib.load(MODEL_PATH)
    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    return pipeline, meta


def prepare_record(record):
    """Check one customer record and return it as a one-row DataFrame plus any notes.

    Raises ValueError with a clear message if a required field is missing or a numeric
    field is not a number.
    """
    notes = []
    # Every one of the 19 pre-call features must be present.
    missing = [f for f in REQUIRED_FEATURES if f not in record]
    if missing:
        raise ValueError(f"Missing required feature(s): {', '.join(missing)}")
    # duration is not needed; if someone sends it anyway, ignore it and say so.
    for col in LEAKAGE_COLUMNS:
        if col in record:
            notes.append(f"'{col}' was provided but ignored: it is only known after the call.")
    # Any other unexpected keys are ignored too.
    extra = [k for k in record if k not in REQUIRED_FEATURES and k not in LEAKAGE_COLUMNS]
    if extra:
        notes.append(f"Ignored unknown field(s): {', '.join(extra)}")
    # Numeric fields must be numbers (a string like "35" is accepted and converted).
    row = {}
    for f in NUMERIC_FEATURES:
        try:
            row[f] = float(record[f])
        except (TypeError, ValueError):
            raise ValueError(f"Feature '{f}' must be a number, got {record[f]!r}") from None
    # Categorical fields are kept as text.
    for f in CATEGORICAL_FEATURES:
        row[f] = str(record[f])
    # One-row table with the columns in the same order as in training.
    return pd.DataFrame([row], columns=REQUIRED_FEATURES), notes


def unseen_categories(pipeline, X):
    """List fields whose value was never seen in training (they will be encoded as all zeros)."""
    # Walk into the Pipeline to the fitted one-hot encoder.
    encoder = (
        pipeline.named_steps["preprocess"]
        .named_steps["columns"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )
    found = []
    # encoder.categories_ holds the known values, in the same order as CATEGORICAL_FEATURES.
    for feature, known in zip(CATEGORICAL_FEATURES, encoder.categories_):
        value = X.iloc[0][feature]
        if value not in set(known):
            found.append(f"{feature}={value!r}")
    return found


def predict_record(record, pipeline=None, meta=None):
    """Score one customer. Returns a dict with prediction, probability and notes."""
    if pipeline is None or meta is None:
        pipeline, meta = load_model()
    X, notes = prepare_record(record)
    unseen = unseen_categories(pipeline, X)
    if unseen:
        notes.append("Unseen category handled safely (treated as no known value): " + ", ".join(unseen))
    with warnings.catch_warnings():
        # sklearn warns about unknown categories; we already report them in plain words above.
        warnings.simplefilter("ignore", category=UserWarning)
        probability = float(pipeline.predict_proba(X)[0, 1])
    threshold = float(meta["threshold"])
    return {
        "prediction": "yes" if probability >= threshold else "no",
        "probability_yes": round(probability, 4),
        "threshold": threshold,
        "model": meta["model"],
        "notes": notes,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict term-deposit subscription for one customer.")
    # Exactly one way of giving the record: a JSON file or a JSON string.
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="path to a JSON file with one customer record")
    source.add_argument("--json", help="the customer record as a JSON string")
    args = parser.parse_args()

    try:
        if args.input:
            with open(args.input, encoding="utf-8") as fh:
                record = json.load(fh)
        else:
            record = json.loads(args.json)
        result = predict_record(record)
    except (OSError, json.JSONDecodeError, ValueError) as err:
        sys.exit(f"Error: {err}")

    print(f"prediction:      {result['prediction']}")
    print(f"probability_yes: {result['probability_yes']:.4f}")
    print(f"threshold:       {result['threshold']:.2f}  ({result['model']})")
    for note in result["notes"]:
        print(f"note: {note}")


if __name__ == "__main__":
    main()
