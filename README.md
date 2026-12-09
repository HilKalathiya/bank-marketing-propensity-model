<div align="center">

# Pre-Call Propensity Modelling for Term-Deposit Subscription

### A leakage-safe machine learning pipeline on the UCI Bank Marketing data

**Hil Kalathiya**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Jupyter](https://img.shields.io/badge/Notebook-EDA-F37626?logo=jupyter&logoColor=white)](eda.ipynb)
[![Tests](https://img.shields.io/badge/tests-8%20passing-2EA44F)](tests/test_predict.py)
[![Data](https://img.shields.io/badge/data-UCI%20Bank%20Marketing-6E5494)](https://archive.ics.uci.edu/dataset/222/bank+marketing)
[![Data license](https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

</div>

---

## Abstract

Telemarketing campaigns spend most of their effort on customers who will not buy. In the UCI Bank Marketing subset studied here,
only **10.95%** of 4,119 contacted customers subscribed to a term deposit. This work builds a classifier that ranks customers by their
probability of subscribing **before a call is made**, so that a campaign can be planned around the most promising contacts.
The call `duration` field is excluded as post-event leakage; we show that including it would inflate cross-validated average precision
from 0.43 to 0.61. All preprocessing is fitted inside a scikit-learn `Pipeline` and evaluated with 5-fold stratified cross-validation
on an 80% training split. A class-weighted Random Forest is selected by mean cross-validated average precision (0.443 ± 0.070), and its decision
threshold is fixed on out-of-fold predictions. On the untouched 20% test set it reaches **average precision 0.430** (versus 0.109
for a no-skill baseline), **recall 0.52** and **precision 0.46**: about one in two recommended calls converts, against one in nine for random calling.
The fitted pipeline is shipped as a command-line predictor and a FastAPI service.

**Keywords:** imbalanced classification, data leakage, propensity modelling, cross-validation, threshold selection, scikit-learn

---

## Contents

1. [Introduction](#1-introduction)
2. [Dataset](#2-dataset)
3. [Exploratory Data Analysis](#3-exploratory-data-analysis)
4. [Methodology](#4-methodology)
5. [Experimental Setup](#5-experimental-setup)
6. [Results](#6-results)
7. [Error Analysis](#7-error-analysis)
8. [Discussion](#8-discussion)
9. [Limitations and Future Work](#9-limitations-and-future-work)
10. [Conclusion](#10-conclusion)
11. [Reproducibility](#11-reproducibility)
12. [Inference and Deployment](#12-inference-and-deployment)
13. [References](#13-references)

---

## 1. Introduction

### 1.1 Problem

A Portuguese retail bank ran phone campaigns to sell term deposits. Each call costs agent time, and most calls end in "no".
The question this project answers is:

> *Given what we know about a customer before calling, how likely are they to subscribe?*

The answer must be usable **at planning time**. Any information that only exists once the call has happened cannot be an input.

### 1.2 Contributions

1. An exploratory analysis of the 4,119-row subset that documents missing values, coded values and the subscription rate across key fields.
2. An explicit leakage review, with a measured estimate of how much the post-call `duration` field would inflate results.
3. A reproducible, leakage-safe training pipeline comparing a Dummy baseline, Logistic Regression and a Random Forest under 5-fold stratified cross-validation.
4. A threshold analysis that translates model scores into outreach workload (calls made vs subscribers found).
5. A packaged model (`model.joblib`) with a robust command-line predictor and a REST endpoint.

---

## 2. Dataset

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, *Bank Marketing* (Moro, Cortez and Rita, 2014) [1, 2] |
| File | `bank-additional.csv` from `bank-additional.zip` (10% random subset), separator `;` |
| Size | 4,119 rows, 20 input fields, binary target `y` |
| Quality | No empty cells, no duplicate rows |
| Class balance | no = 3,668 (89.05%), yes = 451 (10.95%) |
| License | CC BY 4.0 |

**Table 1.** Input fields by group. `duration` is struck out because it is excluded from modelling (Section 4.1).

| Group | Fields | Type |
|---|---|---|
| Client | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` | 1 numeric, 6 categorical |
| This contact | `contact`, `month`, `day_of_week`, `campaign`, ~~`duration`~~ | 1 numeric (+1 removed), 3 categorical |
| Earlier campaigns | `pdays`, `previous`, `poutcome` | 2 numeric, 1 categorical |
| Economic context | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` | 5 numeric |

After removing `duration`, the model uses **19 inputs: 9 numeric and 10 categorical**.

---

## 3. Exploratory Data Analysis

The full analysis, with commentary under every chart, is in [`eda.ipynb`](eda.ipynb).

### 3.1 Class imbalance and missing values

<table>
<tr>
<td width="50%"><img src="figures/class_distribution.png" alt="Class distribution"></td>
<td width="50%"><img src="figures/unknown_values.png" alt="Unknown values per field"></td>
</tr>
<tr>
<td align="center"><b>Figure 1.</b> Target distribution.</td>
<td align="center"><b>Figure 2.</b> Fields containing "unknown".</td>
</tr>
</table>

- Only about **1 in 9** customers subscribes. An always-"no" classifier would be 89% accurate, so accuracy is not a useful headline metric.
- Missing information is stored as the text `"unknown"`: `default` 803 rows (19.5%), `education` 167, `housing` 105, `loan` 105, `job` 39, `marital` 11.
- `default = "yes"` occurs only once. Customers with `default = "unknown"` subscribe at about 6%, against 12% for "no", so the missingness itself carries signal.

### 3.2 Unusual numeric values

- **`pdays = 999`** for **96.1%** of rows. It is a code for "never contacted before", not a number of days. Real values range from 0 to 21.
- **`campaign`** is right-skewed: median 2, maximum 35, with 87 customers contacted more than ten times. These are genuine values and are kept.
- The economic indicators take only a handful of distinct values, because they are monthly or quarterly figures shared by everyone contacted in the same period.

### 3.3 Subscription rate by feature

<table>
<tr>
<td width="50%"><img src="figures/rate_by_poutcome.png" alt="Rate by previous outcome"></td>
<td width="50%"><img src="figures/rate_by_job.png" alt="Rate by job"></td>
</tr>
<tr>
<td align="center"><b>Figure 3.</b> Previous campaign outcome.</td>
<td align="center"><b>Figure 4.</b> Job.</td>
</tr>
<tr>
<td><img src="figures/rate_by_month.png" alt="Rate by month"></td>
<td><img src="figures/rate_by_campaign.png" alt="Rate by number of contacts"></td>
</tr>
<tr>
<td align="center"><b>Figure 5.</b> Month of contact.</td>
<td align="center"><b>Figure 6.</b> Contacts in this campaign.</td>
</tr>
</table>

| Finding | Evidence |
|---|---|
| A past success is the strongest single signal | 64.8% subscribe after a previous success, against 8.3% for customers never contacted |
| Some occupations respond far more | Students 23.2%, retired 22.9%; blue-collar 6.9%, entrepreneurs 5.4% |
| Busy months convert worst | May has the most calls (1,378) and the lowest rate (6.5%); March is 58.3%, but from only 48 calls |
| Repeated calls bring diminishing returns | 12.4% after one contact, about 1% after more than ten |
| The economic period matters | 44% subscribe when Euribor is below 1%, under 5% when it is above 4% |
| Channel matters | Mobile 14.1% vs landline 5.2% |

---

## 4. Methodology

### 4.1 Leakage review

The model is meant to be used **when planning a call**, so every input must be known at that moment.

<p align="center"><img src="figures/duration_leakage.png" width="62%" alt="Duration by outcome"></p>
<p align="center"><b>Figure 7.</b> Call duration by outcome. The median "yes" call lasts 458 s, against 165 s for "no".</p>

**Table 2.** Effect of including `duration`: Logistic Regression, 5-fold CV on the training split.

| Inputs | Average precision | ROC AUC |
|---|---|---|
| With `duration` (leaky) | 0.607 | 0.930 |
| Without `duration` (used) | 0.426 | 0.767 |

The gain from `duration` exists only because an interested customer stays on the line longer. That value is recorded after the
call, so the gain could never be reproduced in practice. The UCI documentation gives the same advice [1].

**Table 3.** Leakage decision for each field group.

| Field | Known before the call? | Decision |
|---|---|---|
| `duration` | No, it is measured during the call | **Excluded** |
| `campaign` | Mostly: it counts contacts including the last one; at planning time the count so far is known | Kept; noted as a limitation |
| `pdays`, `previous`, `poutcome` | Yes, they describe earlier campaigns | Kept |
| `contact`, `month`, `day_of_week` | Yes, they are part of the call plan | Kept |
| Economic indicators | Yes, they are published figures for the period | Kept; time-dependent |
| Client fields | Yes, they come from the customer record | Kept |

### 4.2 Pipeline

```mermaid
flowchart LR
    A[Raw record<br/>19 inputs] --> B[pdays step<br/>flag + recode 999]
    B --> C{ColumnTransformer}
    C -->|9 numeric + flag| D[Median imputer<br/>StandardScaler]
    C -->|10 categorical| E[Constant imputer<br/>OneHotEncoder<br/>handle_unknown=ignore]
    D --> F[Classifier]
    E --> F
    F --> G[P yes]
```

**Figure 8.** The single `Pipeline` that is cross-validated, fitted and saved as `model.joblib`.

| Step | Choice | Reason |
|---|---|---|
| `pdays` | Add `previously_contacted` (0/1) and replace 999 with -1 | 999 is a code; left as a number it would dominate scaling |
| Numeric | Median imputation, `StandardScaler` | Imputation is a safety net for incomplete records at prediction time; scaling helps Logistic Regression |
| Categorical | Constant imputation to `"unknown"`, `OneHotEncoder(handle_unknown="ignore")` | `"unknown"` is kept as a real category (it carries signal); unseen categories become all zeros instead of an error |
| Leakage control | Every learned step lives inside the `Pipeline` | In each CV fold the scaler and encoder see only that fold's training rows |

### 4.3 Models

| Model | Configuration | Role |
|---|---|---|
| Dummy | `strategy="most_frequent"` | Lower bound: always predicts "no" |
| Logistic Regression | `max_iter=2000`, no class weights | Shows the effect of ignoring the imbalance |
| Logistic Regression | `class_weight="balanced"` | Linear, interpretable candidate |
| Random Forest | 300 trees, `min_samples_leaf=5`, `class_weight="balanced_subsample"`, `random_state=42` | Non-linear candidate |

### 4.4 Model and threshold selection

1. **Model:** highest mean 5-fold CV **average precision** among the two real candidates. Average precision summarises how well
   subscribers are ranked above non-subscribers, does not depend on a threshold, and is not inflated by the 89% majority class.
2. **Threshold:** out-of-fold probabilities for the chosen model are produced with `cross_val_predict` on the training split, and the threshold
   that maximises F1 for "yes" is selected (grid 0.05 to 0.95). The result is **0.49**.
3. **Test set:** used **once**, after both choices were fixed.

---

## 5. Experimental Setup

| Item | Setting |
|---|---|
| Split | 80/20 `train_test_split`, `stratify=y`, `random_state=42`: 3,295 train rows (361 yes), 824 test rows (90 yes) |
| Cross-validation | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, training split only |
| Metrics | Accuracy; precision, recall and F1 for class "yes"; average precision; ROC AUC; confusion matrix |
| Software | Python 3.12.5, scikit-learn 1.6.0, pandas 2.2.3, NumPy 2.2.6 |
| Hardware | CPU only, Windows 11 laptop; full training run about 10 s |

---

## 6. Results

### 6.1 Cross-validation

**Table 4.** 5-fold CV on the training split, mean ± standard deviation, threshold 0.5. Best real model in bold.

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | Average precision | ROC AUC |
|---|---|---|---|---|---|---|
| Dummy (most frequent) | 0.890 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.110 ± 0.001 | 0.500 ± 0.000 |
| Logistic Regression (no class weights) | 0.899 ± 0.007 | 0.594 ± 0.074 | 0.236 ± 0.072 | 0.333 ± 0.080 | 0.434 ± 0.066 | 0.770 ± 0.038 |
| Logistic Regression (balanced) | 0.815 ± 0.012 | 0.321 ± 0.019 | 0.615 ± 0.064 | 0.421 ± 0.026 | 0.430 ± 0.066 | 0.766 ± 0.036 |
| **Random Forest (balanced)** | 0.873 ± 0.016 | 0.441 ± 0.054 | 0.560 ± 0.076 | **0.492 ± 0.056** | **0.443 ± 0.070** | 0.771 ± 0.031 |

<p align="center"><img src="figures/cv_model_comparison.png" width="85%" alt="Cross-validation comparison"></p>
<p align="center"><b>Figure 9.</b> Cross-validation comparison. Whiskers show one standard deviation across folds.</p>

The Random Forest has the highest mean average precision and the highest F1. Its lead over balanced Logistic Regression (0.443 vs 0.430)
is smaller than the fold-to-fold spread, so the two are statistically close. The forest was kept, and Logistic Regression remains a
simpler, more explainable alternative.

### 6.2 Held-out test set

**Table 5.** Random Forest (balanced), threshold 0.49, 824 test customers (90 yes).

| Metric | Model | Always-"no" baseline |
|---|---|---|
| Accuracy | 0.880 | 0.891 |
| Precision (yes) | 0.456 | 0.000 |
| Recall (yes) | 0.522 | 0.000 |
| F1 (yes) | 0.487 | 0.000 |
| Average precision | 0.430 | 0.109 |
| ROC AUC | 0.768 | 0.500 |

<table>
<tr>
<td width="46%"><img src="figures/confusion_matrix.png" alt="Confusion matrix"></td>
<td width="54%"><img src="figures/precision_recall_curve.png" alt="Precision-recall curve"></td>
</tr>
<tr>
<td align="center"><b>Figure 10.</b> Confusion matrix: TN 678, FP 56, FN 43, TP 47.</td>
<td align="center"><b>Figure 11.</b> Precision-recall curve with the chosen threshold.</td>
</tr>
</table>

Test scores are close to the CV estimates (average precision 0.430 vs 0.443, F1 0.487 vs 0.492), so there is no sign of overfitting
to the training split.

### 6.3 Threshold and outreach workload

**Table 6.** Effect of the threshold on the 824 test customers (full table: `results/threshold_workload.csv`).

| Threshold | Customers called | Share of list | Subscribers found | Precision | Recall | Calls per subscriber |
|---|---|---|---|---|---|---|
| 0.20 | 413 | 50.1% | 68 of 90 | 0.165 | 0.756 | 6.1 |
| 0.30 | 204 | 24.8% | 58 of 90 | 0.284 | 0.644 | 3.5 |
| 0.40 | 139 | 16.9% | 52 of 90 | 0.374 | 0.578 | 2.7 |
| **0.49 (chosen)** | **103** | **12.5%** | **47 of 90** | **0.456** | **0.522** | **2.2** |
| 0.60 | 79 | 9.6% | 38 of 90 | 0.481 | 0.422 | 2.1 |
| 0.70 | 54 | 6.6% | 27 of 90 | 0.500 | 0.300 | 2.0 |

<p align="center"><img src="figures/threshold_workload.png" width="75%" alt="Threshold vs workload"></p>
<p align="center"><b>Figure 12.</b> Recall, precision and call volume as the threshold changes.</p>

Lowering the threshold lengthens the call list: at 0.20 the team calls half of all customers and finds about three quarters of subscribers,
at roughly six calls per sale. Raising it to 0.70 means only 54 calls with half of them converting, but 70% of subscribers are missed.
The threshold is stored in `model_meta.json`, so it can be matched to call-centre capacity without retraining.

---

## 7. Error Analysis

**Table 7.** The most confident mistake in each direction (all examples: `results/misclassified_examples.csv`).

| Case | P(yes) | Profile | Likely cause |
|---|---|---|---|
| **False positive**, row 673 | 0.88 | 25, admin, previous campaign *success*, last contact 1 day earlier, mobile, September, Euribor 0.81% | Every strong pre-call signal points to "yes" (64.8% of previous successes subscribe again), but about a third of such customers still decline for reasons that are not in the data. |
| **False negative**, row 3199 | 0.08 | 30, technician, never contacted, landline, May, Euribor 4.86% | Every condition sits in the lowest-rate groups (May 6.5%, landline 5.2%, high Euribor under 5%). Only information from the call itself would reveal the interest, which is exactly what the model must not use. |

<p align="center"><img src="figures/feature_importance.png" width="65%" alt="Feature importance"></p>
<p align="center"><b>Figure 13.</b> Top 15 features of the final model (impurity-based importance).</p>

The model relies mostly on the economic indicators, then on age and contact history. This is consistent with the rate analysis in Section 3.3.

---

## 8. Discussion

### 8.1 Why accuracy misleads under class imbalance

On the test set the always-"no" baseline is *more* accurate than the model (0.891 vs 0.880), yet it recommends no calls and finds none
of the 90 subscribers. Its business value is zero. The same effect appears in cross-validation: Logistic Regression without class weights
is the most accurate model (0.899) but finds fewer than a quarter of subscribers. With `class_weight="balanced"`, each "yes" row counts about
eight times as much during training, recall rises to about 0.6, and accuracy falls. Average precision barely moves, because the weights shift the
decision point rather than the ranking quality. For a campaign, the relevant measures are recall (subscribers found), precision (calls that convert)
and average precision (ranking quality).

### 8.2 Correlated features vs features unavailable at prediction time

> *What is the difference between a feature that is correlated with the target and a feature that is unavailable at the time of prediction?*

A **correlated feature** has a statistical relationship with the outcome and is known **before** the decision is made. Using it is legitimate,
however strong the link. `poutcome = success` (64.8% subscribe) and `euribor3m` are examples: both are known when the call is planned.

A feature **unavailable at prediction time** is recorded only **during or after** the event being predicted. Here that is `duration`, which exists
only once the call has ended. It looks highly predictive because it partly *contains* the outcome: interested customers stay on the line longer.
Training with it inflates validation scores (average precision 0.61 instead of 0.43, Table 2) and produces a model that cannot run in practice,
because the value is never available when the decision is made.

The test is therefore not *"how strongly does it correlate?"* but *"would I have this value at the moment I need to decide?"*

---

## 9. Limitations and Future Work

| Limitation | Possible next step |
|---|---|
| Small sample: 4,119 rows and 451 subscribers; scores vary across folds (average precision std about 0.07) | Train on the full 41,188-row `bank-additional-full.csv` and report confidence intervals |
| Economic indicators are strong but describe 2008 to 2010 | Retrain on recent campaigns; validate with a time-based split |
| `campaign` includes the current contact, so it is slightly optimistic at planning time | Replace it with "contacts so far" when such a log is available |
| Probabilities are not calibrated (class weights push scores upwards) | Apply `CalibratedClassifierCV` if exact probabilities are needed |
| Small groups (March, December under 50 calls) give uncertain rates | Pool rare categories or use target smoothing |
| Impurity importance favours numeric fields | Use permutation importance or SHAP values for explanation |
| One bank and one country | Validate on data from other institutions before reuse |

---

## 10. Conclusion

A leakage-safe pipeline using only pre-call information ranks customers about four times better than chance (average precision 0.430 vs 0.109).
At the chosen threshold, it focuses calls on 12.5% of the list and finds over half of all subscribers, with roughly one call in two converting.
Removing `duration` costs apparent performance but is what makes the model usable for planning. The threshold analysis turns the model
into a practical lever: the campaign team can trade call volume for coverage according to its capacity.

---

## 11. Reproducibility

### 11.1 System requirements

| Item | Requirement |
|---|---|
| Operating system | Windows, macOS or Linux (developed on Windows 11) |
| Python | 3.10 or later (developed with 3.12.5) |
| Hardware | CPU only; training takes about 10 seconds |
| Dependencies | Pinned in [`requirements.txt`](requirements.txt) |

### 11.2 Installation and commands

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train: cross-validation, final fit, test evaluation, saves model.joblib
python train.py

# 4. Predict for a new customer
python predict.py --input example_input.json

# 5. Run the automated checks
python -m unittest discover -s tests -v
```

To view or re-run the analysis, run `python train.py` first, then open `eda.ipynb` in VS Code, or install Jupyter with `pip install notebook` and run `jupyter notebook eda.ipynb`.

Every random step uses `random_state=42`, so repeated runs give identical numbers.

### 11.3 Repository structure

```
bank-marketing-propensity-model/
├── data/
│   └── bank-additional.csv        # UCI dataset, 4,119 rows, semicolon-separated
├── figures/                       # all charts, produced by the code
├── results/
│   ├── cv_results.csv             # mean and std of every CV metric per model
│   ├── cv_folds.csv               # score of every model in every fold
│   ├── metrics.json               # final test metrics, baseline, data summary
│   ├── threshold_workload.csv     # calls needed vs subscribers found per threshold
│   └── misclassified_examples.csv # most confident mistakes
├── tests/
│   └── test_predict.py            # checks for predict.py and the API
├── bank_utils.py                  # shared feature lists, data loading, Pipeline, plot style
├── train.py                       # training, cross-validation, evaluation, saving
├── predict.py                     # command-line prediction for one customer
├── api.py                         # FastAPI service with POST /predict
├── eda.ipynb                      # exploratory analysis and results review
├── model.joblib                   # fitted Pipeline: preprocessing + model
├── model_meta.json                # chosen model, threshold, feature list
├── example_input.json             # valid customer record (no duration)
├── example_input_unseen.json      # record with an unseen category
├── requirements.txt
└── README.md
```

---

## 12. Inference and Deployment

### 12.1 Command line

`predict.py` loads `model.joblib` and scores one customer given as JSON with the 19 pre-call fields. **`duration` is not required.**

```bash
python predict.py --input example_input.json
```
```
prediction:      no
probability_yes: 0.1304
threshold:       0.49  (Random Forest (balanced))
```

An **unseen category** (`job = "astronaut"`) is handled without error:

```bash
python predict.py --input example_input_unseen.json
```
```
prediction:      yes
probability_yes: 0.8341
threshold:       0.49  (Random Forest (balanced))
note: Unseen category handled safely (treated as no known value): job='astronaut'
```

| Input case | Behaviour |
|---|---|
| All 19 fields present | Prints `yes`/`no`, the probability of yes, and the threshold |
| Unseen category | Predicts normally; prints a note naming the field |
| `duration` included | Ignored, with a note that it is only known after the call |
| Missing field | Stops with a clear error listing the missing fields |
| Non-numeric value in a numeric field | Stops with a clear error naming the field |

### 12.2 REST API

```bash
uvicorn api:app --reload
```

Interactive documentation is served at http://127.0.0.1:8000/docs.

```bash
# macOS / Linux / Git Bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @example_input.json
```
```powershell
# Windows PowerShell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -InFile example_input.json
```
```json
{"prediction": "no", "probability_yes": 0.1304, "threshold": 0.49, "model": "Random Forest (balanced)", "notes": []}
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | Score one customer (same JSON as `example_input.json`) |
| `/health` | GET | Service status and model name |

Requests with missing fields are rejected with HTTP 422. Both endpoints are covered by `tests/test_predict.py`.

---

## 13. References

1. S. Moro, P. Rita and P. Cortez. *Bank Marketing* [Dataset]. UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5K306
2. S. Moro, P. Cortez and P. Rita. A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62:22-31, 2014.
3. F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12:2825-2830, 2011.
4. T. Saito and M. Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3):e0118432, 2015.
5. S. Kaufman, S. Rosset, C. Perlich and O. Stitelman. Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4):1-21, 2012.
6. FastAPI documentation. https://fastapi.tiangolo.com/

All training, evaluation and tests were run locally, and every number in this document comes from those runs (`results/` and `figures/`).
