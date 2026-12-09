# Model Card: Term-Deposit Propensity Model v1.0.0

**Bank Marketing Subscription Prediction** / Technical Assessment / Set E

A short, standard summary of what the released model is, how it was built and how well it works.
Full details are in the [README](README.md).

## Model details

| | |
|---|---|
| **Model** | Random Forest with balanced class weights (300 trees, `min_samples_leaf=5`, `class_weight="balanced_subsample"`) |
| **Packaging** | One scikit-learn `Pipeline` (pdays step + imputers + scaler + one-hot encoder + classifier), saved with `joblib` |
| **File** | `model.joblib` (about 8.4 MB) and `model_meta.json` (threshold and feature list) |
| **Framework** | scikit-learn 1.6.0, Python 3.10 or later |
| **Decision threshold** | 0.49, chosen to maximise F1 for "yes" on out-of-fold training predictions |
| **Author** | Hil Kalathiya |

> [!NOTE]
> The model is a tree ensemble, not a neural network, so it has no weight tensors and no `.safetensors` / `.pt` / `.onnx` files.
> `model.joblib` is the complete trained model: load it with `joblib.load("model.joblib")` and call `predict_proba` on raw customer records.

## Intended use

- **Use:** rank customers by how likely they are to subscribe to a term deposit, **before** a marketing call, so a call team can prioritise its list.
- **Not for:** credit decisions, decisions about individuals without human review, or data from other banks or periods without re-validation.

## Inputs and output

- **Inputs (19):** `age`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`,
  `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`.
- **Excluded:** `duration`, because it is only known after the call (post-event leakage).
- **Output:** probability of "yes", and a yes/no decision at threshold 0.49. Unseen categories are handled safely.

## Training data

UCI Bank Marketing, `bank-additional.csv`: 4,119 customers, 10.95% "yes" (CC BY 4.0).
Split 80/20 with stratification and `random_state=42` (3,295 train, 824 test). Model choice used 5-fold `StratifiedKFold` on the training part only.

## Performance

| Metric | Cross-validation (train, 5 folds) | Held-out test (824 customers) | Always "no" baseline (test) |
|---|:---:|:---:|:---:|
| Average precision | 0.443 ± 0.070 | **0.430** | 0.109 |
| ROC AUC | 0.771 ± 0.031 | **0.768** | 0.500 |
| F1 (yes) | 0.492 ± 0.056 | **0.487** | 0.000 |
| Recall (yes) | 0.560 ± 0.076 | **0.522** | 0.000 |
| Precision (yes) | 0.441 ± 0.054 | **0.456** | 0.000 |
| Accuracy | 0.873 ± 0.016 | 0.880 | 0.891 |

Cross-validation values are at threshold 0.5; test values are at the chosen threshold 0.49.
Test confusion matrix: TN 678, FP 56, FN 43, TP 47.

## Limitations

- Small sample (451 subscribers); scores vary across folds.
- Economic indicators describe 2008 to 2010; retrain before use on recent campaigns.
- Probabilities are not calibrated; use them for ranking, or calibrate first.
- `campaign` includes the current contact, so it is slightly optimistic at planning time.

## How to use

```bash
pip install -r requirements.txt
python predict.py --input example_input.json
```

```python
import json
from predict import predict_record      # loads model.joblib and the threshold

with open("example_input.json") as f:
    record = json.load(f)
print(predict_record(record))           # prediction, probability_yes, threshold, notes
```
