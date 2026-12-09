<div align="center">

# Bank Marketing Subscription Prediction

**Technical Assessment / Set E**

### Mixed-type data / Imbalanced binary classification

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

## Summary

A propensity classifier that estimates, **before a marketing call is made**, how likely a customer is to subscribe to a term deposit.
Only 10.95% of the 4,119 customers in the data subscribed, so the work focuses on finding that minority without using any information
that is only known after the call, in particular `duration`.

| | |
|---|---|
| **Data** | UCI Bank Marketing, `bank-additional.csv`: 4,119 rows, 20 inputs, target `y` |
| **Inputs used** | 19 (9 numeric, 10 categorical); `duration` excluded as post-call leakage |
| **Validation** | 80/20 stratified split, `random_state=42`; 5-fold `StratifiedKFold` on the training part only |
| **Final model** | Random Forest with balanced class weights, inside one scikit-learn `Pipeline` |
| **Test result** | Average precision **0.430** (baseline 0.109), recall **0.52**, precision **0.46**, ROC AUC **0.77** |
| **Deliverables** | `eda.ipynb`, `train.py`, `predict.py`, `model.joblib`, metrics, figures, FastAPI `/predict` |

### Quick start

```bash
pip install -r requirements.txt
python train.py                                  # trains, evaluates, saves model.joblib
python predict.py --input example_input.json     # predicts one new customer
```

---

## Contents

| Section | Assessment area | Marks |
|---|---|---|
| [Task 1 \| Data exploration](#task-1--data-exploration) | Exploratory data analysis | 15 |
| [Task 2 \| Preprocessing and split](#task-2--preprocessing-and-split) | Data preprocessing | 10 |
| [Task 3 \| Model development and cross-validation](#task-3--model-development-and-cross-validation) | Model development | 15 |
| [Task 4 \| Evaluation and error analysis](#task-4--evaluation-and-error-analysis) | Model evaluation | 15 |
| [Task 5 \| Model serialization and inference](#task-5--model-serialization-and-inference) | Inference and packaging | 10 |
| [Task 6 \| README and reproducibility](#task-6--readme-and-reproducibility) | Documentation | 5 |
| [Special reasoning question](#special-reasoning-question) | | |
| [Optional bonus \| FastAPI /predict endpoint](#optional-bonus--fastapi-predict-endpoint) | Optional bonus | +5 |
| [References](#references) | | |

---

## Task 1 | Data exploration

| Requirement | Where it is covered |
|---|---|
| Load the 4,119-row subset; inspect data types, counts and target labels | [1.1](#11-loading-and-inspection), `eda.ipynb` section 1 |
| Examine missing/unknown categorical values and unusual numeric values | [1.2](#12-missing-and-unknown-values), [1.3](#13-unusual-numeric-values) |
| Show class distribution and at least two subscription-rate plots | Figure 1, Figures 3 to 6 (six rate plots in the notebook) |
| Identify numeric and categorical features; discuss post-event leakage | [1.5](#15-feature-types), [1.6](#16-post-event-leakage) |

### 1.1 Loading and inspection

The file is semicolon-separated and read with `pd.read_csv(path, sep=";")`.

- **4,119 rows x 21 columns** (20 inputs + target `y`), as required.
- **No empty cells** and **no duplicate rows**.
- Target labels: **no = 3,668 (89.05%)**, **yes = 451 (10.95%)**.

### 1.2 Missing and unknown values

There are no empty cells, but six categorical fields use the text `"unknown"` for missing information.

<table>
<tr>
<td width="50%"><img src="figures/class_distribution.png" alt="Class distribution"></td>
<td width="50%"><img src="figures/unknown_values.png" alt="Unknown values per field"></td>
</tr>
<tr>
<td align="center"><b>Figure 1.</b> Class distribution.</td>
<td align="center"><b>Figure 2.</b> Fields containing "unknown".</td>
</tr>
</table>

| Field | "unknown" rows | Share |
|---|---|---|
| `default` | 803 | 19.5% |
| `education` | 167 | 4.05% |
| `housing` | 105 | 2.5% |
| `loan` | 105 | 2.5% |
| `job` | 39 | 0.9% |
| `marital` | 11 | 0.3% |

`default = "yes"` appears only once. Customers with `default = "unknown"` subscribe at about 6%, against 12% for "no", so the missingness
itself carries signal. **Decision:** keep `"unknown"` as its own category.

### 1.3 Unusual numeric values

| Field | Observation | Handling |
|---|---|---|
| `pdays` | **999 in 96.1% of rows**: a code for "never contacted before", not a number of days. Real values are 0 to 21 | Pipeline step adds a `previously_contacted` flag and replaces 999 with -1 |
| `campaign` | Right-skewed: median 2, maximum 35; 87 customers contacted more than 10 times | Genuine values, kept and scaled |
| `age` | 18 to 88; customers aged 60+ are few but subscribe far more often | Kept |
| Economic indicators | Only 10 to 26 distinct values each (monthly or quarterly figures) | Kept and scaled |

### 1.4 Subscription rates

<table>
<tr>
<td width="50%"><img src="figures/rate_by_poutcome.png" alt="Rate by previous outcome"></td>
<td width="50%"><img src="figures/rate_by_job.png" alt="Rate by job"></td>
</tr>
<tr>
<td align="center"><b>Figure 3.</b> By previous campaign outcome.</td>
<td align="center"><b>Figure 4.</b> By job.</td>
</tr>
<tr>
<td><img src="figures/rate_by_month.png" alt="Rate by month"></td>
<td><img src="figures/rate_by_campaign.png" alt="Rate by contacts"></td>
</tr>
<tr>
<td align="center"><b>Figure 5.</b> By month of contact.</td>
<td align="center"><b>Figure 6.</b> By contacts in this campaign.</td>
</tr>
</table>

| Finding | Evidence |
|---|---|
| A past success is the strongest single signal | 64.8% subscribe after a previous success, against 8.3% for customers never contacted |
| Some occupations respond far more | Students 23.2%, retired 22.9%; blue-collar 6.9%, entrepreneurs 5.4% |
| Busy months convert worst | May has the most calls (1,378) and the lowest rate (6.5%); March is 58.3%, but from only 48 calls |
| Repeated calls bring diminishing returns | 12.4% after one contact, about 1% after more than ten |
| Economic period matters | 44% subscribe when Euribor is below 1%; under 5% when it is above 4% |
| Channel matters | Mobile 14.1% vs landline 5.2% |

### 1.5 Feature types

| Type | Count | Fields |
|---|---|---|
| Numeric | 10 | `age`, `duration`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |
| Categorical | 10 | `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome` |

After removing `duration`, the model uses **9 numeric + 10 categorical = 19 inputs**.

### 1.6 Post-event leakage

The model is used **when planning a call**, so every input must be known at that moment.

<p align="center"><img src="figures/duration_leakage.png" width="60%" alt="Duration by outcome"></p>
<p align="center"><b>Figure 7.</b> Call duration by outcome: median 458 s for "yes", 165 s for "no".</p>

| Field | Known before the call? | Decision |
|---|---|---|
| `duration` | No, it is measured during the call | **Excluded** |
| `campaign` | Mostly: it counts contacts including the last one; at planning time the count so far is known | Kept; noted as a limitation |
| `pdays`, `previous`, `poutcome` | Yes, they describe earlier campaigns | Kept |
| `contact`, `month`, `day_of_week` | Yes, they are part of the call plan | Kept |
| Economic indicators | Yes, they are published figures for the period | Kept |
| Client fields | Yes, they come from the customer record | Kept |

---

## Task 2 | Preprocessing and split

| Requirement | Where it is covered |
|---|---|
| Exclude `duration`; document why it is unusable pre-call | [2.1](#21-excluding-duration) |
| 80/20 stratified split with `random_state=42` | [2.2](#22-traintest-split) |
| `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")` and numeric preprocessing | [2.3](#23-preprocessing-pipeline) |
| All learned transforms inside Pipelines | [2.3](#23-preprocessing-pipeline), `bank_utils.build_pipeline` |

### 2.1 Excluding duration

`duration` is the length of the call in seconds. It is only known **after the call has ended**, and a call of 0 seconds always means "no".
It is strongly related to the outcome only because an interested customer stays on the line longer, so it partly *contains* the answer.

Measured effect (Logistic Regression, 5-fold CV on the training split):

| Inputs | Average precision | ROC AUC |
|---|---|---|
| With `duration` (leaky) | 0.607 | 0.930 |
| Without `duration` (used) | 0.426 | 0.767 |

That gain could never be reproduced when planning calls. `duration` is therefore removed from the inputs, `train.py` asserts that
the fitted model does not use it, and `predict.py` does not ask for it.

### 2.2 Train/test split

```python
train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
```

| Part | Rows | "yes" | Share "yes" |
|---|---|---|---|
| Train | 3,295 | 361 | 10.96% |
| Test | 824 | 90 | 10.92% |

The test part is used **once**, for the final evaluation in Task 4.

### 2.3 Preprocessing pipeline

```mermaid
flowchart LR
    A[Raw record<br/>19 inputs] --> B[pdays step<br/>flag + recode 999]
    B --> C{ColumnTransformer}
    C -->|9 numeric + flag| D[SimpleImputer median<br/>StandardScaler]
    C -->|10 categorical| E[SimpleImputer constant<br/>OneHotEncoder<br/>handle_unknown=ignore]
    D --> F[Classifier]
    E --> F
    F --> G[P yes]
```

<p align="center"><b>Figure 8.</b> One <code>Pipeline</code> holds every learned step; it is cross-validated, fitted and saved as a whole.</p>

| Step | Choice | Reason |
|---|---|---|
| `pdays` | Add `previously_contacted` (0/1); replace 999 with -1 | 999 is a code; as a number it would distort scaling |
| Numeric | `SimpleImputer(strategy="median")` then `StandardScaler()` | Safety net for incomplete records; puts features on one scale for Logistic Regression |
| Categorical | `SimpleImputer(strategy="constant", fill_value="unknown")` then `OneHotEncoder(handle_unknown="ignore")` | Keeps "unknown" as a real category; unseen categories become all zeros instead of an error |
| Leakage control | Everything inside `Pipeline` | In each CV fold the imputers, scaler and encoder see only that fold's training rows |

---

## Task 3 | Model development and cross-validation

| Requirement | Where it is covered |
|---|---|
| Train Dummy, Logistic Regression and Random Forest | [3.1](#31-models) |
| 5-fold `StratifiedKFold(shuffle=True, random_state=42)` | [3.2](#32-cross-validation-results) |
| Compare CV scores; discuss class imbalance | [3.2](#32-cross-validation-results), [3.3](#33-effect-of-class-imbalance) |

### 3.1 Models

| Model | Configuration | Role |
|---|---|---|
| Dummy | `strategy="most_frequent"` | Lower bound: always predicts "no" |
| Logistic Regression | `max_iter=2000`, no class weights | Shows what happens when the imbalance is ignored |
| Logistic Regression | `class_weight="balanced"` | Linear, interpretable candidate |
| Random Forest | 300 trees, `min_samples_leaf=5`, `class_weight="balanced_subsample"` | Non-linear candidate |

### 3.2 Cross-validation results

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 3,295 training rows. Mean ± standard deviation over the folds, threshold 0.5.

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | Average precision | ROC AUC |
|---|---|---|---|---|---|---|
| Dummy (most frequent) | 0.890 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.110 ± 0.001 | 0.500 ± 0.000 |
| Logistic Regression (no class weights) | 0.899 ± 0.007 | 0.594 ± 0.074 | 0.236 ± 0.072 | 0.333 ± 0.080 | 0.434 ± 0.066 | 0.770 ± 0.038 |
| Logistic Regression (balanced) | 0.815 ± 0.012 | 0.321 ± 0.019 | 0.615 ± 0.064 | 0.421 ± 0.026 | 0.430 ± 0.066 | 0.766 ± 0.036 |
| **Random Forest (balanced)** | 0.873 ± 0.016 | 0.441 ± 0.054 | 0.560 ± 0.076 | **0.492 ± 0.056** | **0.443 ± 0.070** | 0.771 ± 0.031 |

<p align="center"><img src="figures/cv_model_comparison.png" width="85%" alt="Cross-validation comparison"></p>
<p align="center"><b>Figure 9.</b> Cross-validation comparison; whiskers show one standard deviation across folds.</p>

Per-fold scores are in `results/cv_folds.csv`.

### 3.3 Effect of class imbalance

- The **Dummy** model is 89% accurate and finds no subscribers at all.
- **Logistic Regression without weights** is the most *accurate* model (0.899), yet finds fewer than a quarter of subscribers (recall 0.24).
- With **`class_weight="balanced"`**, each "yes" row counts about eight times as much in training. Recall rises to about 0.6, while precision and accuracy fall.
- **Average precision barely moves** (0.434 vs 0.430): class weights shift the decision point, not how well customers are ranked.

So accuracy rewards ignoring the minority class. Models are compared on average precision, F1, recall and precision for "yes".

---

## Task 4 | Evaluation and error analysis

| Requirement | Where it is covered |
|---|---|
| Accuracy, precision/recall/F1 for "yes", confusion matrix, average precision | [4.1](#41-test-set-metrics) |
| Why "always no" has high accuracy but low business value | [4.2](#42-why-always-no-is-useless) |
| Justify model choice; effect of threshold on outreach workload | [4.3](#43-model-choice), [4.4](#44-threshold-and-outreach-workload) |
| Misclassification example | [4.5](#45-misclassification-examples) |

### 4.1 Test-set metrics

Random Forest (balanced), threshold 0.49, evaluated once on the 824 held-out customers (90 yes).

| Metric | Model | Always "no" baseline |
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
<td align="center"><b>Figure 10.</b> Confusion matrix.</td>
<td align="center"><b>Figure 11.</b> Precision-recall curve.</td>
</tr>
</table>

| | Predicted no | Predicted yes |
|---|---|---|
| **Actual no** | 678 (TN) | 56 (FP) |
| **Actual yes** | 43 (FN) | 47 (TP) |

Test scores are close to the CV estimates (average precision 0.430 vs 0.443, F1 0.487 vs 0.492), so the model is not overfitting.

### 4.2 Why "always no" is useless

The always-"no" baseline is *more* accurate than the model (0.891 vs 0.880), because 89% of customers say no. But it recommends
no calls and finds **none** of the 90 subscribers, so it brings no business value. The model calls 103 people (12.5% of the list) and finds 47 subscribers:
about **1 in 2 calls converts**, against **1 in 9** for random calling. For a campaign, recall, precision and average precision for "yes"
are the measures that matter.

### 4.3 Model choice

- **Rule, fixed in advance:** highest mean CV average precision, because it measures ranking quality independent of any threshold and is not inflated by the majority class.
- **Result:** Random Forest 0.443 vs Logistic Regression 0.430. It also has the best CV F1 (0.492 vs 0.421).
- **Caveat:** the gap is within one standard deviation, so the two are close. Logistic Regression is a simpler, more explainable alternative.
- **Threshold 0.49:** chosen to maximise F1 on *out-of-fold* training predictions (`cross_val_predict`), before the test set was used.

### 4.4 Threshold and outreach workload

| Threshold | Customers called | Share of list | Subscribers found | Precision | Recall | Calls per subscriber |
|---|---|---|---|---|---|---|
| 0.20 | 413 | 50.1% | 68 of 90 | 0.165 | 0.756 | 6.1 |
| 0.30 | 204 | 24.8% | 58 of 90 | 0.284 | 0.644 | 3.5 |
| 0.40 | 139 | 16.9% | 52 of 90 | 0.374 | 0.578 | 2.7 |
| **0.49 (chosen)** | **103** | **12.5%** | **47 of 90** | **0.456** | **0.522** | **2.2** |
| 0.60 | 79 | 9.6% | 38 of 90 | 0.481 | 0.422 | 2.1 |
| 0.70 | 54 | 6.6% | 27 of 90 | 0.500 | 0.300 | 2.0 |

<p align="center"><img src="figures/threshold_workload.png" width="75%" alt="Threshold vs workload"></p>
<p align="center"><b>Figure 12.</b> Recall, precision and call volume against the threshold (test set).</p>

- **Lower threshold:** a longer call list, more subscribers found, more wasted calls. At 0.20 the team calls half the list and finds three quarters of subscribers.
- **Higher threshold:** fewer, better-targeted calls but more missed subscribers. At 0.70 only 54 calls are made, but 70% of subscribers are missed.
- The threshold is stored in `model_meta.json`, so it can be matched to call-centre capacity without retraining.

### 4.5 Misclassification examples

The most confident mistakes are saved in `results/misclassified_examples.csv`.

| Case | P(yes) | Profile | Why the model was wrong |
|---|---|---|---|
| **False positive**, row 673 | 0.88 | 25, admin, previous campaign *success*, last contact 1 day earlier, mobile, September, Euribor 0.81% | Every strong pre-call signal says yes (64.8% of previous successes subscribe again), but a third of such customers still decline for reasons not in the data. |
| **False negative**, row 3199 | 0.08 | 30, technician, never contacted, landline, May, Euribor 4.86% | Every condition sits in the lowest-rate groups (May 6.5%, landline 5.2%). Only information from the call itself would reveal the interest, which the model must not use. |

<p align="center"><img src="figures/feature_importance.png" width="62%" alt="Feature importance"></p>
<p align="center"><b>Figure 13.</b> Top 15 features of the final model (impurity-based importance).</p>

---

## Task 5 | Model serialization and inference

| Requirement | Where it is covered |
|---|---|
| Save the complete fitted Pipeline via joblib | [5.1](#51-saved-model) |
| `predict.py` accepts a record with all allowed features | [5.2](#52-predictpy) |
| Return yes/no and probability; handle unseen categories | [5.2](#52-predictpy), [5.3](#53-robustness) |
| Show inference does not need `duration` | [5.3](#53-robustness) |

### 5.1 Saved model

`train.py` saves the **whole fitted Pipeline** (pdays step + imputers + scaler + encoder + Random Forest) with
`joblib.dump(pipeline, "model.joblib")`. Raw customer records go straight in; no separate preprocessing is needed.
`model_meta.json` stores the model name, the decision threshold and the 19 required features.

### 5.2 predict.py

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

### 5.3 Robustness

| Input case | Behaviour |
|---|---|
| All 19 fields present | Prints `yes`/`no`, the probability of yes, and the threshold |
| Unseen category | Predicts normally; prints a note naming the field |
| **No `duration` field** | **Works: `duration` is not a model input** (`example_input.json` has none) |
| `duration` included anyway | Ignored, with a note; the probability is identical |
| Missing field | Stops with a clear error listing the missing fields |
| Non-numeric value in a numeric field | Stops with a clear error naming the field |

These cases are covered by automated tests in `tests/test_predict.py`, including a check that the saved model's input columns are exactly the 19 allowed features.

---

## Task 6 | README and reproducibility

| Requirement | Where it is covered |
|---|---|
| System requirements and installation | [6.1](#61-system-requirements), [6.2](#62-installation) |
| Exact commands to train and predict | [6.3](#63-commands) |
| Dataset source, CV results, final metrics, decisions, limitations | [6.4](#64-dataset), Task 3, Task 4, Task 2, [6.6](#66-known-limitations) |

### 6.1 System requirements

| Item | Requirement |
|---|---|
| Operating system | Windows, macOS or Linux (developed on Windows 11) |
| Python | 3.10 or later (developed with 3.12.5) |
| Hardware | CPU only; training takes about 10 seconds |
| Dependencies | Pinned in [`requirements.txt`](requirements.txt) |

### 6.2 Installation

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

### 6.3 Commands

```bash
python train.py                                     # CV, final fit, test evaluation, saves model.joblib
python predict.py --input example_input.json        # predict one new customer
python -m unittest discover -s tests -v             # run the 8 automated checks
```

To view or re-run the analysis, run `python train.py` first, then open `eda.ipynb` in VS Code, or install Jupyter with
`pip install notebook` and run `jupyter notebook eda.ipynb`. Every random step uses `random_state=42`, so repeated runs give identical numbers.

### 6.4 Dataset

- **Source:** UCI Machine Learning Repository, *Bank Marketing*, https://archive.ics.uci.edu/dataset/222/bank+marketing (CC BY 4.0).
- **File:** `bank-additional.csv` from `bank-additional.zip`, placed at `data/bank-additional.csv`. Separator `;`.

### 6.5 Repository structure

```
bank-marketing-propensity-model/
├── data/
│   └── bank-additional.csv        # UCI dataset, 4,119 rows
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
├── train.py                       # Tasks 2 to 4: split, CV, final fit, evaluation
├── predict.py                     # Task 5: command-line prediction
├── api.py                         # Bonus: FastAPI /predict
├── eda.ipynb                      # Task 1: exploratory analysis, plus results review
├── model.joblib                   # fitted Pipeline (preprocessing + model)
├── model_meta.json                # chosen model, threshold, feature list
├── example_input.json             # valid customer record (no duration)
├── example_input_unseen.json      # record with an unseen category
├── requirements.txt
└── README.md
```

### 6.6 Known limitations

| Limitation | Possible next step |
|---|---|
| Small sample: 451 subscribers; scores vary across folds (average precision std about 0.07) | Train on the full 41,188-row `bank-additional-full.csv` |
| Economic indicators are strong but describe 2008 to 2010 | Retrain on recent campaigns; validate with a time-based split |
| `campaign` includes the current contact, so it is slightly optimistic at planning time | Use "contacts so far" when such a log exists |
| Probabilities are not calibrated (class weights push scores up) | Apply `CalibratedClassifierCV` if exact probabilities are needed |
| Small groups (March, December under 50 calls) give uncertain rates | Pool rare categories |
| Impurity importance favours numeric fields | Use permutation importance or SHAP |
| One bank, one country | Validate on other institutions before reuse |

---

## Special reasoning question

> *What is the difference between a feature that is correlated with the target and a feature that is unavailable at the time of prediction?*

A **correlated feature** has a statistical relationship with the outcome and is known **before** the decision is made. Using it is
legitimate, however strong the link. `poutcome = success` (64.8% subscribe) and `euribor3m` are examples: both are known when the call is planned.

A feature **unavailable at prediction time** is recorded only **during or after** the event being predicted. Here that is `duration`,
which exists only once the call has ended. It looks highly predictive because it partly *contains* the outcome: interested customers stay
on the line longer. Training with it inflates validation scores (average precision 0.61 instead of 0.43) and produces a model that cannot
run in practice, because the value never exists when the decision is made.

**The test is not "how strongly does it correlate?" but "would I have this value at the moment I need to decide?"**

---

## Optional bonus | FastAPI /predict endpoint

`api.py` serves the same saved model.

```bash
uvicorn api:app --reload
```

Interactive documentation: http://127.0.0.1:8000/docs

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

## References

1. S. Moro, P. Rita and P. Cortez. *Bank Marketing* [Dataset]. UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5K306
2. S. Moro, P. Cortez and P. Rita. A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62:22-31, 2014.
3. F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12:2825-2830, 2011.
4. T. Saito and M. Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3):e0118432, 2015.
5. S. Kaufman, S. Rosset, C. Perlich and O. Stitelman. Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4):1-21, 2012.
6. FastAPI documentation. https://fastapi.tiangolo.com/

All training, evaluation and tests were run locally, and every number in this document comes from those runs (`results/` and `figures/`).
