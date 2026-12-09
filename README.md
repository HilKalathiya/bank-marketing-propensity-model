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
[![Release](https://img.shields.io/github/v/release/HilKalathiya/bank-marketing-propensity-model?label=release&color=257de0)](https://github.com/HilKalathiya/bank-marketing-propensity-model/releases)
[![Model card](https://img.shields.io/badge/model%20card-read-191919)](MODEL_CARD.md)
[![Paper](https://img.shields.io/badge/results%20paper-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](report/results_paper.pdf)

</div>

---

## Summary

A propensity classifier that estimates, **before a marketing call is made**, how likely a customer is to subscribe to a term deposit.
Only 10.95% of the 4,119 customers subscribed, so the work focuses on finding that minority without using any information
that is only known after the call, in particular `duration`.

<div align="center">

| Average precision | Recall (yes) | Precision (yes) | ROC AUC |
|:---:|:---:|:---:|:---:|
| **0.448** | **0.50** | **0.43** | **0.78** |
| baseline 0.109 | 45 of 90 found | 4x random calling | baseline 0.50 |

<sub>Held-out test set, 824 customers. Tuned Random Forest with balanced class weights, threshold 0.54.</sub>

</div>

- **Data:** UCI Bank Marketing, `bank-additional.csv`, 4,119 rows, 20 inputs, target `y`.
- **Inputs used:** 19 (9 numeric, 10 categorical). `duration` is excluded as post-call leakage.
- **Validation:** 80/20 stratified split with `random_state=42`, then 5-fold `StratifiedKFold` on the training part only.
- **Final model:** Random Forest with balanced class weights, inside a single scikit-learn `Pipeline`.

### Downloads

The trained model, results, SVG figures and documentation are attached to each
[GitHub release](https://github.com/HilKalathiya/bank-marketing-propensity-model/releases), with SHA-256 checksums.
A one-page summary of the model is in the [model card](MODEL_CARD.md), and the full study is written up as a
9-page research paper, [**results_paper.pdf**](report/results_paper.pdf) (vector figures, every number generated from the saved run).

### Quick start

```bash
pip install -r requirements.txt
python train.py                                  # trains, evaluates, saves model.joblib
python predict.py --input example_input.json     # predicts one new customer
```

---

## Contents

| | Section | Marks |
|:---:|---|:---:|
| 1 | [Data exploration](#task-1) | 15 |
| 2 | [Preprocessing and split](#task-2) | 10 |
| 3 | [Model development and cross-validation](#task-3) | 15 |
| 4 | [Evaluation and error analysis](#task-4) | 15 |
| 5 | [Model serialization and inference](#task-5) | 10 |
| 6 | [README and reproducibility](#task-6) | 5 |
| Q | [Special reasoning question](#reasoning) | |
| B | [Optional bonus: FastAPI /predict endpoint](#bonus) | +5 |
| | [References](#references) | |

<br>

<a name="task-1"></a>

![Task 1 | Data exploration](assets/banners/task1.svg)

> [!NOTE]
> **What the brief asks for, and where it is answered**
> - [x] Load the 4,119-row subset; inspect data types, counts and target labels: [1.1](#11-loading-and-inspection)
> - [x] Examine missing/unknown categorical values and unusual numeric values: [1.2](#12-missing-and-unknown-values), [1.3](#13-unusual-numeric-values)
> - [x] Show the class distribution and at least two subscription-rate plots: Figure 1, Figures 3 to 6
> - [x] Identify numeric and categorical features; discuss post-event leakage: [1.5](#15-feature-types), [1.6](#16-post-event-leakage)

### 1.1 Loading and inspection

The file is semicolon-separated and is read with `pd.read_csv(path, sep=";")`. Full details are in [`eda.ipynb`](eda.ipynb).

- **4,119 rows x 21 columns** (20 inputs + target `y`), as required.
- **No empty cells** and **no duplicate rows**.
- Target labels: **no = 3,668 (89.05%)** and **yes = 451 (10.95%)**.

### 1.2 Missing and unknown values

There are no empty cells, but six categorical fields use the text `"unknown"` for missing information.

<table>
<tr>
<td width="50%"><img src="figures/class_distribution.svg" alt="Class distribution"></td>
<td width="50%"><img src="figures/unknown_values.svg" alt="Unknown values per field"></td>
</tr>
<tr>
<td align="center"><b>Figure 1.</b> Class distribution</td>
<td align="center"><b>Figure 2.</b> Fields containing "unknown"</td>
</tr>
</table>

- `default` is unknown for **803 rows (19.5%)**, followed by `education` 167, `housing` 105, `loan` 105, `job` 39 and `marital` 11.
- `default = "yes"` appears only once, so this field is really "no" vs "unknown".
- Customers with `default = "unknown"` subscribe at about 6%, against 12% for "no", so the missingness itself carries signal.

**Decision:** keep `"unknown"` as its own category instead of dropping rows or filling it in.

### 1.3 Unusual numeric values

- **`pdays`** is **999 in 96.1% of rows**. This is a code for "never contacted before", not a number of days; real values are 0 to 21.
  *Handling:* a pipeline step adds a `previously_contacted` flag and replaces 999 with -1.
- **`campaign`** is right-skewed: median 2, maximum 35, and 87 customers were contacted more than 10 times. These are genuine values, so they are kept and scaled.
- **`age`** ranges from 18 to 88. Customers aged 60 and over are few but subscribe far more often.
- **Economic indicators** take only 10 to 26 distinct values each, because they are monthly or quarterly figures.

### 1.4 Subscription rates

<table>
<tr>
<td width="50%"><img src="figures/rate_by_poutcome.svg" alt="Rate by previous outcome"></td>
<td width="50%"><img src="figures/rate_by_job.svg" alt="Rate by job"></td>
</tr>
<tr>
<td align="center"><b>Figure 3.</b> By previous campaign outcome</td>
<td align="center"><b>Figure 4.</b> By job</td>
</tr>
<tr>
<td><img src="figures/rate_by_month.svg" alt="Rate by month"></td>
<td><img src="figures/rate_by_campaign.svg" alt="Rate by contacts"></td>
</tr>
<tr>
<td align="center"><b>Figure 5.</b> By month of contact</td>
<td align="center"><b>Figure 6.</b> By contacts in this campaign</td>
</tr>
</table>

- **A past success is the strongest single signal:** 64.8% subscribe after a previous success, against 8.3% for customers never contacted.
- **Some occupations respond far more:** students 23.2% and retired 22.9%, against blue-collar 6.9% and entrepreneurs 5.4%.
- **Busy months convert worst:** May has the most calls (1,378) and the lowest rate (6.5%). March reaches 58.3%, but from only 48 calls.
- **Repeated calls bring diminishing returns:** 12.4% after one contact, about 1% after more than ten.
- **The economic period matters:** 44% subscribe when Euribor is below 1%, under 5% when it is above 4%.
- **The channel matters:** mobile converts at 14.1%, landline at 5.2%.

### 1.5 Feature types

- **Numeric (10):** `age`, `duration`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`
- **Categorical (10):** `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`

After removing `duration`, the model uses **9 numeric + 10 categorical = 19 inputs**.

### 1.6 Post-event leakage

The model is used **when planning a call**, so every input must be known at that moment.

<p align="center"><img src="figures/duration_leakage.svg" width="60%" alt="Duration by outcome"></p>
<p align="center"><b>Figure 7.</b> Call duration by outcome: median 458 s for "yes", 165 s for "no"</p>

- **`duration`**: not known before the call, because it is measured during the call. **Excluded.**
- **`campaign`**: mostly known. It counts contacts including the last one; at planning time the count so far is known. Kept, and noted as a limitation.
- **`pdays`, `previous`, `poutcome`**: known, because they describe earlier campaigns. Kept.
- **`contact`, `month`, `day_of_week`**: known, because they are part of the call plan. Kept.
- **Economic indicators and client fields**: known, because they are published figures and customer records. Kept.

<div align="right"><a href="#contents">Back to contents</a></div>

<br>

<a name="task-2"></a>

![Task 2 | Preprocessing and split](assets/banners/task2.svg)

> [!NOTE]
> **What the brief asks for, and where it is answered**
> - [x] Exclude `duration` and document why it is unusable for a pre-call prediction: [2.1](#21-excluding-duration)
> - [x] Create an 80/20 stratified split with `random_state=42`: [2.2](#22-traintest-split)
> - [x] Use `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")` and numeric preprocessing: [2.3](#23-preprocessing-pipeline)
> - [x] Keep all learned transforms inside Pipelines: [2.3](#23-preprocessing-pipeline)

### 2.1 Excluding duration

`duration` is the length of the call in seconds. It is only known **after the call has ended**, and a call of 0 seconds always means "no".
It looks predictive only because an interested customer stays on the line longer, so it partly *contains* the answer.

The measured effect, using Logistic Regression with 5-fold CV on the training split:

<div align="center">

| Inputs | Average precision | ROC AUC |
|---|:---:|:---:|
| With `duration` (leaky) | 0.607 | 0.930 |
| Without `duration` (used) | 0.426 | 0.767 |

</div>

That gain could never be reproduced when planning calls. `duration` is therefore removed from the inputs. `train.py` asserts that the
fitted model does not use it, and `predict.py` does not ask for it.

### 2.2 Train/test split

```python
train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
```

<div align="center">

| Part | Rows | "yes" | Share "yes" |
|---|:---:|:---:|:---:|
| Train | 3,295 | 361 | 10.96% |
| Test | 824 | 90 | 10.92% |

</div>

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

<p align="center"><b>Figure 8.</b> A single <code>Pipeline</code> holds every learned step. It is cross-validated, fitted and saved as a whole.</p>

- **`pdays` step:** adds `previously_contacted` (0/1) and replaces 999 with -1, so the code does not distort scaling.
- **Numeric columns:** `SimpleImputer(strategy="median")`, then `StandardScaler()`. The imputer is a safety net for incomplete records at prediction time.
- **Categorical columns:** `SimpleImputer(strategy="constant", fill_value="unknown")`, then `OneHotEncoder(handle_unknown="ignore")`. An unseen category becomes all zeros instead of an error.
- **Leakage control:** every step lives inside the `Pipeline`, so in each CV fold the imputers, scaler and encoder see only that fold's training rows.

<div align="right"><a href="#contents">Back to contents</a></div>

<br>

<a name="task-3"></a>

![Task 3 | Model development and cross-validation](assets/banners/task3.svg)

> [!NOTE]
> **What the brief asks for, and where it is answered**
> - [x] Train Dummy, Logistic Regression and Random Forest models: [3.1](#31-models)
> - [x] Use 5-fold `StratifiedKFold(shuffle=True, random_state=42)`: [3.2](#32-cross-validation-results)
> - [x] Compare cross-validation scores and discuss the effect of class imbalance: [3.2](#32-cross-validation-results), [3.3](#33-effect-of-class-imbalance)

### 3.1 Models

- **Dummy** (`strategy="most_frequent"`): the lower bound. It always predicts "no".
- **Logistic Regression, no class weights:** shows what happens when the imbalance is ignored.
- **Logistic Regression** (`class_weight="balanced"`): the linear, interpretable candidate.
- **Random Forest** (500 trees, `class_weight="balanced_subsample"`): the non-linear candidate.

**Tuning.** Before the comparison, both real models were tuned with `GridSearchCV` on the same 5 training folds, scored by average precision. The test set played no part.

- **Random Forest:** `min_samples_leaf` in {5, 10, 20, 40} x `max_features` in {sqrt, 0.3, 0.5}. Best: `min_samples_leaf=20`, `max_features=0.3`.
- **Logistic Regression (balanced):** `C` in {0.01, 0.05, 0.2, 1.0}. Best: `C=0.2`.

All 16 settings and their scores are in `results/tuning_results.csv`.

### 3.2 Cross-validation results

The scores come from `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 3,295 training rows. Each cell shows the mean ± standard deviation over the 5 folds, at threshold 0.5.

| Model | Accuracy | Precision | Recall | F1 | Avg. precision | ROC AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Dummy | 0.890 ± 0.001 | 0.000 | 0.000 | 0.000 | 0.110 ± 0.001 | 0.500 |
| LogReg, no weights | 0.899 ± 0.007 | 0.594 ± 0.074 | 0.236 ± 0.072 | 0.333 ± 0.080 | 0.434 ± 0.066 | 0.770 ± 0.038 |
| LogReg, balanced, tuned | 0.817 ± 0.017 | 0.326 ± 0.031 | 0.621 ± 0.060 | 0.427 ± 0.035 | 0.436 ± 0.064 | 0.769 ± 0.036 |
| **Random Forest, balanced, tuned** | 0.859 ± 0.014 | 0.403 ± 0.039 | 0.585 ± 0.063 | **0.476 ± 0.044** | **0.451 ± 0.068** | 0.770 ± 0.033 |

<sub>Precision, recall and F1 are for the class "yes". Per-fold scores are in <code>results/cv_folds.csv</code>.</sub>

<p align="center"><img src="figures/cv_model_comparison.svg" width="85%" alt="Cross-validation comparison"></p>
<p align="center"><b>Figure 9.</b> Cross-validation comparison. Whiskers show one standard deviation across folds.</p>

### 3.3 Effect of class imbalance

- The **Dummy** model is 89% accurate but finds no subscribers at all.
- **Logistic Regression without weights** is the most *accurate* model (0.899), yet it finds fewer than a quarter of subscribers (recall 0.24).
- With **`class_weight="balanced"`**, each "yes" row counts about eight times as much in training. Recall rises to about 0.6, while precision and accuracy fall.
- **Average precision barely moves** (0.434 vs 0.436). Class weights shift the decision point; they do not change how well customers are ranked.

Accuracy rewards ignoring the minority class, so the models are compared on average precision, F1, recall and precision for "yes".

<div align="right"><a href="#contents">Back to contents</a></div>

<br>

<a name="task-4"></a>

![Task 4 | Evaluation and error analysis](assets/banners/task4.svg)

> [!NOTE]
> **What the brief asks for, and where it is answered**
> - [x] Report accuracy, precision/recall/F1 for "yes", the confusion matrix and average precision: [4.1](#41-test-set-metrics)
> - [x] Explain why "always no" can have high accuracy but low business value: [4.2](#42-why-always-no-is-useless)
> - [x] Justify the model choice and show how the threshold affects outreach workload: [4.3](#43-model-choice), [4.4](#44-threshold-and-outreach-workload)
> - [x] Explain a misclassification: [4.5](#45-misclassification-examples)

### 4.1 Test-set metrics

These are the results for the tuned Random Forest (balanced) at threshold 0.54, evaluated once on the 824 held-out customers (90 of them "yes").

<div align="center">

| Metric | Model | Always "no" |
|---|:---:|:---:|
| Accuracy | 0.874 | 0.891 |
| Precision (yes) | **0.433** | 0.000 |
| Recall (yes) | **0.500** | 0.000 |
| F1 (yes) | **0.464** | 0.000 |
| Average precision | **0.448** | 0.109 |
| ROC AUC | **0.778** | 0.500 |

</div>

<table>
<tr>
<td width="46%"><img src="figures/confusion_matrix.svg" alt="Confusion matrix"></td>
<td width="54%"><img src="figures/precision_recall_curve.svg" alt="Precision-recall curve"></td>
</tr>
<tr>
<td align="center"><b>Figure 10.</b> Confusion matrix: TN 675, FP 59, FN 45, TP 45</td>
<td align="center"><b>Figure 11.</b> Precision-recall curve</td>
</tr>
</table>

Test scores are close to the CV estimates (average precision 0.448 vs 0.451, F1 0.464 vs 0.476), so the model is not overfitting.

Compared with the untuned forest (300 trees, `min_samples_leaf=5`), tuning raised the ranking scores on the test set: average precision 0.430 to 0.448 and ROC AUC 0.768 to 0.778. At the chosen threshold it calls about the same number of customers (104 vs 103) and finds 2 fewer subscribers (45 vs 47), a difference well within the noise of a 90-subscriber test set.

### 4.2 Why "always no" is useless

The always-"no" baseline is *more* accurate than the model (0.891 vs 0.874), because 89% of customers say no. But it recommends no
calls and finds **none** of the 90 subscribers, so it has no business value.

The model calls 104 people (12.6% of the list) and finds 45 subscribers. That is about **1 in 2.3 calls converting**, against **1 in 9**
for random calling. For a campaign, recall, precision and average precision for "yes" are the measures that matter.

### 4.3 Model choice

- **Rule, fixed in advance:** pick the highest mean CV average precision. It measures ranking quality independent of any threshold and is not inflated by the majority class.
- **Result:** the tuned Random Forest scores 0.451 against 0.436 for the tuned Logistic Regression. It also has the best CV F1 (0.476 vs 0.427).
- **Caveat:** the gap is within one standard deviation, so the two models are close. Logistic Regression is a simpler, more explainable alternative.
- **Threshold 0.54:** chosen to maximise F1 on *out-of-fold* training predictions (`cross_val_predict`), before the test set was used.

### 4.4 Threshold and outreach workload

<div align="center">

| Threshold | Customers called | Subscribers found | Precision | Recall | Calls per sale |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.20 | 567 (68.8%) | 82 of 90 | 0.145 | 0.911 | 6.9 |
| 0.30 | 324 (39.3%) | 65 of 90 | 0.201 | 0.722 | 5.0 |
| 0.40 | 164 (19.9%) | 59 of 90 | 0.360 | 0.656 | 2.8 |
| **0.54** | **104 (12.6%)** | **45 of 90** | **0.433** | **0.500** | **2.3** |
| 0.60 | 93 (11.3%) | 40 of 90 | 0.430 | 0.444 | 2.3 |
| 0.70 | 73 (8.9%) | 34 of 90 | 0.466 | 0.378 | 2.1 |

</div>

<p align="center"><img src="figures/threshold_workload.svg" width="75%" alt="Threshold vs workload"></p>
<p align="center"><b>Figure 12.</b> Recall, precision and call volume against the threshold (test set)</p>

- **A lower threshold** gives a longer call list: more subscribers are found, but more calls are wasted. At 0.20 the team calls 69% of the list and finds 91% of the subscribers.
- **A higher threshold** gives fewer, better-targeted calls, but more subscribers are missed. At 0.70 only 73 calls are made, and 62% of subscribers are missed.
- The threshold is stored in `model_meta.json`, so it can be matched to call-centre capacity without retraining.

### 4.5 Misclassification examples

The most confident mistakes are saved in `results/misclassified_examples.csv`.

> **False positive (row 673): predicted "yes" with probability 0.90, but the customer said "no".**
> This is a 25-year-old admin worker whose previous campaign was a *success*. They were last contacted 1 day earlier, reached by mobile in September, while Euribor was 0.81%.
> Every strong pre-call signal says yes, since 64.8% of previous successes subscribe again. But about a third of such customers still decline, for reasons that are not in the data.

> **False negative (row 3199): predicted "no" with probability 0.10, but the customer said "yes".**
> This is a 30-year-old technician, never contacted before, reached by landline in May, while Euribor was 4.86%.
> Every condition sits in the lowest-rate groups (May 6.5%, landline 5.2%). Only information from the call itself would reveal the interest, and the model must not use that.

<p align="center"><img src="figures/feature_importance.svg" width="62%" alt="Feature importance"></p>
<p align="center"><b>Figure 13.</b> Top 15 features of the final model (impurity-based importance)</p>

<div align="right"><a href="#contents">Back to contents</a></div>

<br>

<a name="task-5"></a>

![Task 5 | Model serialization and inference](assets/banners/task5.svg)

> [!NOTE]
> **What the brief asks for, and where it is answered**
> - [x] Save the complete fitted preprocessing/model Pipeline via joblib: [5.1](#51-saved-model)
> - [x] Implement `predict.py` accepting a customer record with all required features: [5.2](#52-predictpy)
> - [x] Return yes/no and the estimated probability; handle unseen categories without crashing: [5.2](#52-predictpy)
> - [x] Show that inference does not require `duration`: [5.3](#53-robustness)

### 5.1 Saved model

`train.py` saves the **whole fitted Pipeline** with `joblib.dump(pipeline, "model.joblib")`. It contains the pdays step, the imputers, the scaler, the encoder and the Random Forest.
Raw customer records go straight in, with no separate preprocessing. `model_meta.json` stores the model name, the decision threshold and the 19 required features.

### 5.2 predict.py

```bash
python predict.py --input example_input.json
```
```
prediction:      no
probability_yes: 0.1430
threshold:       0.54  (Random Forest (balanced))
```

An **unseen category** (`job = "astronaut"`) is handled without error:

```bash
python predict.py --input example_input_unseen.json
```
```
prediction:      yes
probability_yes: 0.9000
threshold:       0.54  (Random Forest (balanced))
note: Unseen category handled safely (treated as no known value): job='astronaut'
```

### 5.3 Robustness

- **All 19 fields present:** prints `yes`/`no`, the probability of yes, and the threshold.
- **No `duration` field:** works, because `duration` is not a model input. `example_input.json` has no `duration`.
- **`duration` included anyway:** ignored, with a note. The probability is identical.
- **Unseen category:** predicts normally and prints a note naming the field.
- **Missing field:** stops with a clear error listing the missing fields.
- **Non-numeric value in a numeric field:** stops with a clear error naming the field.

All of these cases are covered by automated tests in `tests/test_predict.py`. The tests include a check that the saved model's input columns are exactly the 19 allowed features.

<div align="right"><a href="#contents">Back to contents</a></div>

<br>

<a name="task-6"></a>

![Task 6 | README and reproducibility](assets/banners/task6.svg)

> [!NOTE]
> **What the brief asks for, and where it is answered**
> - [x] Include system requirements and dependency installation instructions: [6.1](#61-system-requirements), [6.2](#62-installation)
> - [x] Include the exact commands to run training and make a new prediction: [6.3](#63-commands)
> - [x] Document the dataset source, CV results, final metrics, decisions and known limitations: [6.4](#64-dataset), [Task 3](#task-3), [Task 4](#task-4), [Task 2](#task-2), [6.6](#66-known-limitations)

### 6.1 System requirements

- **Operating system:** Windows, macOS or Linux (developed on Windows 11).
- **Python:** 3.10 or later (developed with 3.12.5).
- **Hardware:** CPU only. Training takes about 10 seconds.
- **Dependencies:** pinned in [`requirements.txt`](requirements.txt).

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

To view or re-run the analysis, run `python train.py` first. Then open `eda.ipynb` in VS Code, or install Jupyter with
`pip install notebook` and run `jupyter notebook eda.ipynb`. Every random step uses `random_state=42`, so repeated runs give identical numbers.

### 6.4 Dataset

- **Source:** UCI Machine Learning Repository, *Bank Marketing*, https://archive.ics.uci.edu/dataset/222/bank+marketing (CC BY 4.0).
- **File:** `bank-additional.csv` from `bank-additional.zip`, placed at `data/bank-additional.csv`. The separator is `;`.

### 6.5 Repository structure

```
bank-marketing-propensity-model/
├── assets/banners/                # section headers for this README
├── data/
│   └── bank-additional.csv        # UCI dataset, 4,119 rows
├── figures/                       # all charts, produced by the code
├── results/
│   ├── cv_results.csv             # mean and std of every CV metric per model
│   ├── cv_folds.csv               # score of every model in every fold
│   ├── tuning_results.csv         # every hyperparameter setting tried, with its CV score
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
├── MODEL_CARD.md                  # one-page summary of the released model
├── report/
│   ├── results_paper.pdf          # results paper in research-paper structure
│   ├── build_report.py            # rebuilds the paper from results/ and figures/
│   └── paper.css                  # print layout of the paper
├── example_input.json             # valid customer record (no duration)
├── example_input_unseen.json      # record with an unseen category
├── requirements.txt
└── README.md
```

### 6.6 Known limitations

- **Small sample:** only 451 subscribers, and scores vary across folds (average precision std about 0.07). *Next step:* train on the full 41,188-row `bank-additional-full.csv`.
- **Time-bound economics:** the economic indicators are strong but describe 2008 to 2010. *Next step:* retrain on recent campaigns and validate with a time-based split.
- **`campaign` is slightly optimistic:** it includes the current contact. *Next step:* use "contacts so far" when such a log exists.
- **Tuned CV score is slightly optimistic:** the same folds chose the settings and scored them. The untouched test set (0.448) confirms the estimate.
- **Uncalibrated probabilities:** class weights push scores upwards. *Next step:* apply `CalibratedClassifierCV` if exact probabilities are needed.
- **Small groups:** March and December have under 50 calls each, so their rates are uncertain.
- **Importance bias:** impurity importance favours numeric fields. *Next step:* use permutation importance or SHAP.
- **One bank, one country:** validate on other institutions before reuse.

<div align="right"><a href="#contents">Back to contents</a></div>

<br>

<a name="reasoning"></a>

![Special reasoning question](assets/banners/reasoning.svg)

> *What is the difference between a feature that is correlated with the target and a feature that is unavailable at the time of prediction?*

A **correlated feature** has a statistical relationship with the outcome and is known **before** the decision is made. Using it is
legitimate, however strong the link. `poutcome = success` (64.8% subscribe) and `euribor3m` are examples: both are known when the call is planned.

A feature **unavailable at prediction time** is recorded only **during or after** the event being predicted. Here that is `duration`,
which exists only once the call has ended. It looks highly predictive because it partly *contains* the outcome: interested customers stay
on the line longer. Training with it inflates validation scores (average precision 0.61 instead of 0.43). It also produces a model that cannot
run in practice, because the value never exists when the decision is made.

> [!IMPORTANT]
> The test is not *"how strongly does it correlate?"* but *"would I have this value at the moment I need to decide?"*

<div align="right"><a href="#contents">Back to contents</a></div>

<br>

<a name="bonus"></a>

![Optional bonus | FastAPI /predict endpoint](assets/banners/bonus.svg)

`api.py` serves the same saved model.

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
{"prediction": "no", "probability_yes": 0.1430, "threshold": 0.54, "model": "Random Forest (balanced)", "notes": []}
```

- **`POST /predict`** scores one customer, using the same JSON as `example_input.json`.
- **`GET /health`** returns the service status and model name.

Requests with missing fields are rejected with HTTP 422. Both endpoints are covered by `tests/test_predict.py`.

<div align="right"><a href="#contents">Back to contents</a></div>

---

## References

1. S. Moro, P. Rita and P. Cortez. *Bank Marketing* [Dataset]. UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5K306
2. S. Moro, P. Cortez and P. Rita. A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62:22-31, 2014.
3. F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12:2825-2830, 2011.
4. T. Saito and M. Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3):e0118432, 2015.
5. S. Kaufman, S. Rosset, C. Perlich and O. Stitelman. Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4):1-21, 2012.
6. FastAPI documentation. https://fastapi.tiangolo.com/

All training, evaluation and tests were run locally, and every number in this document comes from those runs (`results/` and `figures/`).
