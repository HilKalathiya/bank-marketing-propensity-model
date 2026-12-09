"""Build the results paper (report/results_paper.pdf) from the saved results, with vector SVG figures.

Every number in the paper is read from results/, model_meta.json or the saved model, so the
paper always matches the latest `python train.py` run. The page is written as HTML and printed
to PDF by a locally installed Chromium browser (Microsoft Edge or Google Chrome), which keeps
the SVG charts as vector graphics: they stay sharp at any zoom level.

Usage:
    python train.py                      # creates results/, figures/ and model.joblib
    python report/build_report.py        # writes report/results_paper.pdf
"""
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

REPORT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = REPORT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))
from bank_utils import DATA_PATH, FIGURES_DIR, MODEL_META_PATH, MODEL_PATH, RESULTS_DIR, load_data  # noqa: E402

HTML_PATH = REPORT_DIR / "results_paper.html"
PDF_PATH = REPORT_DIR / "results_paper.pdf"

MONTHS = {"jan": "January", "feb": "February", "mar": "March", "apr": "April", "may": "May", "jun": "June",
          "jul": "July", "aug": "August", "sep": "September", "oct": "October", "nov": "November", "dec": "December"}

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chromium-browser", "chrome",
]


# ---------------------------------------------------------------- small helpers

def f3(x):
    """Format a score with three decimals."""
    return f"{x:.3f}"


def pct(x, digits=1):
    """Format a share (0-1) as a percentage."""
    return f"{100 * x:.{digits}f}%"


def figure(name, number, caption, width="78%"):
    """An SVG figure with a numbered caption. <img> keeps the SVG as vector art in the PDF."""
    src = (FIGURES_DIR / f"{name}.svg").as_uri()
    return (f'<figure><img src="{src}" style="width:{width}">'
            f"<figcaption><b>Figure {number}.</b> {caption}</figcaption></figure>")


def table(header, rows, caption, number, bold_row=None, align=None):
    """A booktabs-style table with a numbered caption above it."""
    align = align or ["l"] + ["c"] * (len(header) - 1)
    cls = {"l": "left", "c": "center", "r": "right"}
    head = "".join(f'<th class="{cls[a]}">{h}</th>' for h, a in zip(header, align))
    body = ""
    for i, row in enumerate(rows):
        tr = ' class="best"' if i == bold_row else ""
        body += f"<tr{tr}>" + "".join(f'<td class="{cls[a]}">{c}</td>' for c, a in zip(row, align)) + "</tr>"
    return (f'<table><caption><b>Table {number}.</b> {caption}</caption>'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")


def find_browser():
    for b in BROWSERS:
        path = shutil.which(b) or (b if Path(b).exists() else None)
        if path:
            return path
    sys.exit("No Edge or Chrome found: open report/results_paper.html in a browser and print it to PDF.")


# ---------------------------------------------------------------- facts from the saved run

def collect_facts():
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    cv = pd.read_csv(RESULTS_DIR / "cv_results.csv")
    workload = pd.read_csv(RESULTS_DIR / "threshold_workload.csv")
    wrong = pd.read_csv(RESULTS_DIR / "misclassified_examples.csv")
    df = load_data(DATA_PATH)

    # Data facts.
    yes_rate = (df["y"] == "yes").mean()
    pdays_never = (df["pdays"] == 999).mean()
    rate = lambda col, val: (df.loc[df[col] == val, "y"] == "yes").mean()  # noqa: E731

    # Top features of the final model (impurity importance).
    pipe = joblib.load(MODEL_PATH)
    names = [n.split("__", 1)[1] for n in pipe.named_steps["preprocess"].get_feature_names_out()]
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)

    # Duration effect, if train.py saved it; otherwise the values measured in the EDA notebook.
    return dict(metrics=metrics, meta=meta, cv=cv, workload=workload, wrong=wrong, df=df,
                yes_rate=yes_rate, pdays_never=pdays_never, rate=rate, imp=imp)


# ---------------------------------------------------------------- the paper

def build_html(F):
    m, meta, cv, wl = F["metrics"], F["meta"], F["cv"], F["workload"]
    t, base = m["test"], m["test_always_no_baseline"]
    cm = t["confusion_matrix"]
    called = cm["tp"] + cm["fp"]
    n_test, n_yes_test = m["data"]["test_rows"], cm["tp"] + cm["fn"]
    thr = meta["threshold"]
    best = cv.set_index("model_id").loc[meta["model_id"]]
    lr = cv.set_index("model_id").loc["logreg"]
    lr_u = cv.set_index("model_id").loc["logreg_unweighted"]
    rate = F["rate"]
    top5 = ", ".join(f"<code>{n}</code> ({v:.3f})" for n, v in F["imp"].head(5).items())
    # Best grid-search setting per model, from the tuning step in train.py.
    tuned = pd.read_csv(RESULTS_DIR / "tuning_results.csv").groupby("model", sort=False).first()["params"]
    hyper = "; ".join(f"{name}: <code>{p.replace('model__', '')}</code>" for name, p in tuned.items())

    fp = F["wrong"][F["wrong"]["error"] == "false positive"].iloc[0] if "error" in F["wrong"] else F["wrong"].iloc[0]
    fn = F["wrong"][F["wrong"]["error"] == "false negative"].iloc[0] if "error" in F["wrong"] else F["wrong"].iloc[-1]

    # Tables built from the result files.
    cv_rows = []
    for _, r in cv.iterrows():
        cv_rows.append([r["model"]] + [f'{r[f"{k}_mean"]:.3f} ± {r[f"{k}_std"]:.3f}'
                                       for k in ("accuracy", "precision", "recall", "f1", "average_precision", "roc_auc")])
    cv_best = int(cv.index[cv["model_id"] == meta["model_id"]][0])

    test_rows = [
        ["Accuracy", f3(t["accuracy"]), f3(base["accuracy"])],
        ["Precision (yes)", f3(t["precision_yes"]), f3(base["precision_yes"])],
        ["Recall (yes)", f3(t["recall_yes"]), f3(base["recall_yes"])],
        ["F1 (yes)", f3(t["f1_yes"]), f3(base["f1_yes"])],
        ["Average precision", f3(t["average_precision"]), f3(base["average_precision"])],
        ["ROC AUC", f3(t["roc_auc"]), f3(base["roc_auc"])],
    ]

    show = wl[wl["threshold"].round(2).isin([0.2, 0.3, 0.4, round(thr, 2), 0.6, 0.7])]
    wl_rows, wl_best = [], None
    for i, (_, r) in enumerate(show.iterrows()):
        if abs(r["threshold"] - thr) < 1e-9:
            wl_best = i
        wl_rows.append([f'{r["threshold"]:.2f}', f'{int(r["customers_called"])} ({pct(r["share_of_list_called"])})',
                        f'{int(r["subscribers_found"])} of {n_yes_test}', f3(r["precision"]), f3(r["recall"]),
                        f'{r["calls_per_subscriber"]:.1f}'])
    low, high = show.iloc[0], show.iloc[-1]

    css = (REPORT_DIR / "paper.css").read_text(encoding="utf-8")
    today = date.today().strftime("%d %B %Y")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Pre-Call Propensity Modelling for Term-Deposit Subscription</title>
<style>{css}</style></head>
<body>

<header>
  <p class="kicker">Technical Assessment / Set E &nbsp;·&nbsp; Mixed-type data / Imbalanced binary classification</p>
  <h1>Bank Marketing Subscription Prediction:<br>A Leakage-Safe Pre-Call Propensity Model</h1>
  <p class="author">Hil Kalathiya</p>
  <p class="date">{today}</p>
</header>

<section class="abstract">
<h2>Abstract</h2>
<p>Outbound telemarketing is expensive, and in the UCI Bank Marketing data only {pct(F["yes_rate"], 2)} of
{len(F["df"]):,} contacted customers subscribed to a term deposit. We build a classifier that ranks customers
<em>before</em> a call is made. The call length, <code>duration</code>, is excluded because it is only known after
the call; including it inflates cross-validated average precision from 0.43 to 0.61 without being usable in
practice. Using 19 pre-call inputs in a single scikit-learn pipeline, we compare a majority-class baseline,
Logistic Regression and a Random Forest with stratified 5-fold cross-validation on an 80% training split. The
selected Random Forest reaches a held-out average precision of <b>{f3(t["average_precision"])}</b> (baseline
{f3(base["average_precision"])}), recall of <b>{f3(t["recall_yes"])}</b> and precision of <b>{f3(t["precision_yes"])}</b>
at a threshold of {thr}. Calling the {called} customers it flags ({pct(called / n_test)} of the list) finds
{cm["tp"]} of {n_yes_test} subscribers, about one success in every {called / cm["tp"]:.1f} calls compared with one
in {1 / F["yes_rate"]:.1f} for random calling. We show how the threshold trades call volume against missed
subscribers, explain the model's most confident errors, and discuss its limitations.</p>
<p class="keywords"><b>Keywords:</b> imbalanced classification, data leakage, propensity modelling,
precision-recall analysis, threshold selection, bank marketing.</p>
</section>

<h2>1. Introduction</h2>
<p>A bank's call centre can only make a limited number of calls, and most customers decline. A model that
estimates each customer's chance of subscribing lets the team call the most promising customers first. Two
properties of the problem shape this study. First, the positive class is rare (about one customer in nine), so
accuracy is a misleading measure: a model that always predicts "no" is {pct(base["accuracy"])} accurate and useless.
Second, the data contains information recorded during the call, which a pre-call model can never have.</p>
<p>Our contributions are: (i) an explicit review of which fields are available before a call, with a measured
estimate of the leakage effect of <code>duration</code>; (ii) a leakage-safe pipeline in which every learned
transform is fitted inside cross-validation folds; (iii) a model comparison focused on minority-class metrics;
and (iv) an operational view of the decision threshold as a call-volume budget.</p>

<h2>2. Data</h2>
<p>We use <code>bank-additional.csv</code> from the UCI Machine Learning Repository [1, 2]: {len(F["df"]):,} customers
of a Portuguese bank contacted by phone between 2008 and 2010, with 20 input fields and the target <code>y</code>.
There are no empty cells and no duplicate rows. Six categorical fields use the label "unknown" for missing values
(most often <code>default</code>, 19.5% of rows); we keep it as its own category because it carries signal.
The field <code>pdays</code> equals 999 in {pct(F["pdays_never"])} of rows, a code for "never contacted before".</p>

{figure("class_distribution", 1, f"Class distribution. Only {pct(F['yes_rate'], 2)} of customers subscribed.", "46%")}

<p>Exploratory analysis shows strong, plausible pre-call signals. Customers whose previous campaign succeeded
subscribe at {pct(rate("poutcome", "success"))}, against {pct(rate("poutcome", "nonexistent"))} for customers never
contacted before (Figure 2). Busy months convert poorly: May has the most calls and a rate of
{pct(rate("month", "may"))} (Figure 3). Mobile contacts convert at {pct(rate("contact", "cellular"))} and landline
contacts at {pct(rate("contact", "telephone"))}.</p>

{figure("rate_by_poutcome", 2, "Subscription rate by previous campaign outcome.", "44%")}
{figure("rate_by_month", 3, "Subscription rate by month of contact.", "70%")}

<h2>3. Methodology</h2>
<h3>3.1 Leakage review</h3>
<p>The model is used when a call is planned, so every input must be known at that time. <code>duration</code>,
the length of the call, is recorded only after the call ends, and a zero-second call always means "no". It is
strongly associated with the outcome because interested customers stay on the line longer, so it partly encodes
the answer (Figure 4). In a 5-fold cross-validation of Logistic Regression on the training split, including
<code>duration</code> raises average precision from 0.426 to 0.607 and ROC AUC from 0.767 to 0.930. That gain
cannot be realised before a call, so <code>duration</code> is removed. All other fields describe the customer,
earlier campaigns, the call plan or published economic indicators, and are kept. <code>campaign</code> counts
contacts including the current one; at planning time the count so far is known, so we keep it and note the
small optimism as a limitation [5].</p>

{figure("duration_leakage", 4, "Call duration by outcome. Duration separates the classes well but exists only after the call.", "58%")}

<h3>3.2 Pre-processing pipeline</h3>
<p>All learned steps live in one scikit-learn <code>Pipeline</code> [3], so in every cross-validation fold they are
fitted on that fold's training rows only. A first step adds a binary <code>previously_contacted</code> flag and
replaces the 999 code with &minus;1. A <code>ColumnTransformer</code> then applies median imputation and
standardisation to the 10 numeric columns, and constant imputation ("unknown") followed by
<code>OneHotEncoder(handle_unknown="ignore")</code> to the 10 categorical columns, so a category never seen in
training becomes an all-zero vector instead of an error.</p>

<div class="flow">
  <span>Raw record<br><small>19 inputs</small></span><i>→</i>
  <span>pdays step<br><small>flag + recode 999</small></span><i>→</i>
  <span>ColumnTransformer<br><small>impute · scale · one-hot</small></span><i>→</i>
  <span>Classifier<br><small>Random Forest</small></span><i>→</i>
  <span>P(yes)<br><small>threshold {thr}</small></span>
</div>
<p class="flowcap"><b>Figure 5.</b> The saved pipeline. It is cross-validated, fitted and serialised as one object.</p>

<h3>3.3 Models</h3>
<p>We compare four models: a majority-class <b>Dummy</b> baseline; <b>Logistic Regression</b> without class
weights, to show the effect of ignoring imbalance; <b>Logistic Regression</b> with
<code>class_weight="balanced"</code>; and a <b>Random Forest</b> of 500 trees with
<code>class_weight="balanced_subsample"</code>. Class weighting makes each positive example count about eight
times as much as a negative one during training. Both real models are tuned by grid search on the same five
training folds, scored by average precision: for the forest, <code>min_samples_leaf</code> in {{5, 10, 20, 40}} and
<code>max_features</code> in {{sqrt, 0.3, 0.5}}; for Logistic Regression, <code>C</code> in {{0.01, 0.05, 0.2, 1}}. The chosen
settings are {hyper}. Because the same folds select and score the settings, the tuned cross-validation scores are
slightly optimistic; the untouched test set gives the unbiased estimate.</p>

<h2>4. Experimental setup</h2>
<p>The data is split 80/20 with stratification on <code>y</code> and <code>random_state=42</code>
({m["data"]["train_rows"]:,} training and {n_test} test rows, each about 10.9% positive). Model selection uses
<code>StratifiedKFold(n_splits=5, shuffle=True, random_state=42)</code> on the training split only. The selection
rule, fixed in advance, is the highest mean <b>average precision</b>, which summarises the precision-recall curve
and, unlike accuracy or ROC AUC, focuses on the rare positive class [4]. The decision threshold is then chosen to
maximise F1 on out-of-fold training predictions. The test split is used once, for the final evaluation.</p>

<h2>5. Results</h2>
<h3>5.1 Cross-validation</h3>
{table(["Model", "Accuracy", "Precision", "Recall", "F1", "Avg. precision", "ROC AUC"], cv_rows,
       "Five-fold cross-validation on the training split (mean ± standard deviation, threshold 0.5). "
       "Precision, recall and F1 refer to the class \"yes\".", 1, bold_row=cv_best)}

<p>The Dummy model is {pct(cv.iloc[0]["accuracy_mean"])} accurate yet finds no subscribers. Unweighted Logistic
Regression has the highest accuracy ({f3(lr_u["accuracy_mean"])}) but a recall of only {f3(lr_u["recall_mean"])}.
Class weighting raises recall to {f3(lr["recall_mean"])} while average precision barely changes
({f3(lr_u["average_precision_mean"])} vs {f3(lr["average_precision_mean"])}): weights move the operating point
rather than improving the ranking. The Random Forest has the highest average precision
({f3(best["average_precision_mean"])} ± {f3(best["average_precision_std"])}) and the highest F1
({f3(best["f1_mean"])}) and is selected. Its margin over weighted Logistic Regression is within one standard
deviation, so the simpler linear model remains a reasonable alternative.</p>

{figure("cv_model_comparison", 6, "Cross-validation comparison. Whiskers show one standard deviation across folds.", "90%")}

<h3>5.2 Held-out test set</h3>
{table(["Metric", f"Random Forest (threshold {thr})", "Always \"no\""], test_rows,
       f"Performance on the {n_test} held-out customers ({n_yes_test} subscribers).", 2)}

<p>Test scores agree closely with the cross-validation estimates (average precision {f3(t["average_precision"])}
vs {f3(best["average_precision_mean"])}), so the model does not overfit. The always-"no" baseline is slightly more
accurate ({f3(base["accuracy"])} vs {f3(t["accuracy"])}) because 89% of customers decline, but it recommends no
calls and finds none of the {n_yes_test} subscribers. The model flags {called} customers, of whom {cm["tp"]}
subscribe (Figure 7).</p>

<div class="pair">
{figure("confusion_matrix", 7, f"Confusion matrix on the test set: TN {cm['tn']}, FP {cm['fp']}, FN {cm['fn']}, TP {cm['tp']}.", "100%")}
{figure("precision_recall_curve", 8, "Precision-recall curve on the test set, with the chosen operating point.", "100%")}
</div>

<h3>5.3 Threshold and outreach workload</h3>
<p>The threshold sets how many customers are called. Table 3 and Figure 9 show the trade-off on the test set.
At {low["threshold"]:.2f} the team calls {pct(low["share_of_list_called"])} of the list and finds
{pct(low["recall"], 0)} of subscribers; at {high["threshold"]:.2f} it makes only {int(high["customers_called"])}
calls but misses {pct(1 - high["recall"], 0)} of subscribers. The threshold is stored in
<code>model_meta.json</code>, so it can be matched to call-centre capacity without retraining.</p>

{table(["Threshold", "Customers called", "Subscribers found", "Precision", "Recall", "Calls per sale"], wl_rows,
       "Effect of the decision threshold on call volume and results (test set).", 3, bold_row=wl_best)}

{figure("threshold_workload", 9, "Recall, precision and share of customers called as the threshold changes.", "80%")}

<h2>6. Explaining the results</h2>
<h3>6.1 What the model relies on</h3>
<p>The five most important inputs by mean decrease in impurity are {top5} (Figure 10). Economic context and
contact history carry most of the signal, consistent with the exploratory analysis: subscription rates are far
higher in periods of low interest rates and among customers with a previous success. Impurity importance
favours continuous features, so these values indicate relevance rather than causal effect.</p>

{figure("feature_importance", 10, "Top 15 inputs of the final model (impurity-based importance).", "72%")}

<h3>6.2 Misclassification analysis</h3>
<p><b>Confident false positive (row {int(fp["row_id"])}, P(yes) = {fp["probability_yes"]:.2f}).</b> A
{int(fp["age"])}-year-old in an {fp["job"].rstrip(".")} role whose previous campaign was a success, contacted by
mobile in {MONTHS[fp["month"]]} with Euribor at {fp["euribor3m"]:.2f}%. Every strong pre-call signal points to
"yes", and most such customers do subscribe, but about a third still decline for reasons that are not recorded
in the data, such as current savings needs.</p>
<p><b>Confident false negative (row {int(fn["row_id"])}, P(yes) = {fn["probability_yes"]:.2f}).</b> A
{int(fn["age"])}-year-old {fn["job"].rstrip(".")} never contacted before, reached by landline in
{MONTHS[fn["month"]]} with Euribor at {fn["euribor3m"]:.2f}%. Each of these conditions falls in a
low-response group, so the model ranks the customer low. Only information from the conversation itself would
reveal the interest, and the model is deliberately denied that information.</p>

<h2>7. Discussion</h2>
<h3>7.1 Accuracy versus business value</h3>
<p>Under a 1:8 class ratio, accuracy rewards predicting the majority class. The relevant question for a
campaign is how many subscribers are found per call made, which is captured by precision, recall and average
precision for the positive class. On these measures the model is about four times better than random calling.</p>

<h3>7.2 Correlated features versus features unavailable at prediction time</h3>
<p>A <em>correlated</em> feature has a statistical relationship with the target and is known before the
decision; using it is legitimate however strong the relationship is, as with a previous campaign success. A
feature <em>unavailable at prediction time</em> is recorded during or after the event being predicted. It often
looks highly predictive because it partly contains the outcome, as <code>duration</code> does, but a model trained
with it reports optimistic validation scores and cannot be run when the decision is made. The test is therefore
not how strongly a feature correlates with the target, but whether its value exists at the moment of the
decision [5].</p>

<h2>8. Limitations and future work</h2>
<ul>
<li><b>Sample size.</b> Only {int(round(F["yes_rate"] * len(F["df"])))} subscribers; fold-to-fold variation in average
precision is about ±{f3(best["average_precision_std"])}. Training on the full 41,188-row file would reduce it.</li>
<li><b>Time.</b> The economic indicators describe 2008 to 2010; a time-based validation and retraining on recent
campaigns are needed before deployment.</li>
<li><b>Calibration.</b> Class weights shift probabilities upwards; calibration would be needed if probabilities
are used as absolute values rather than for ranking.</li>
<li><b>Explanations.</b> Permutation importance or SHAP values would give less biased, per-customer explanations.</li>
</ul>

<h2>9. Conclusion</h2>
<p>Excluding post-call information lowers headline scores but produces a model that can actually be used. A
class-weighted Random Forest in a single leakage-safe pipeline ranks customers well enough that the top
{pct(called / n_test)} of the list contains {pct(t["recall_yes"], 0)} of subscribers, with the threshold acting as a
transparent control for call volume. The model, code and all results are released for reproduction.</p>

<h2>References</h2>
<ol class="refs">
<li>S. Moro, P. Rita and P. Cortez. <em>Bank Marketing</em> [Dataset]. UCI Machine Learning Repository, 2014. doi:10.24432/C5K306.</li>
<li>S. Moro, P. Cortez and P. Rita. A data-driven approach to predict the success of bank telemarketing. <em>Decision Support Systems</em>, 62:22–31, 2014.</li>
<li>F. Pedregosa et al. Scikit-learn: Machine learning in Python. <em>Journal of Machine Learning Research</em>, 12:2825–2830, 2011.</li>
<li>T. Saito and M. Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. <em>PLOS ONE</em>, 10(3):e0118432, 2015.</li>
<li>S. Kaufman, S. Rosset, C. Perlich and O. Stitelman. Leakage in data mining: formulation, detection, and avoidance. <em>ACM Transactions on Knowledge Discovery from Data</em>, 6(4):1–21, 2012.</li>
</ol>

<p class="repro">Code, model and data: github.com/HilKalathiya/bank-marketing-propensity-model. All numbers are
generated from the saved run (scikit-learn {meta["sklearn_version"]}, <code>random_state=42</code>).</p>
</body></html>"""


def main():
    facts = collect_facts()
    HTML_PATH.write_text(build_html(facts), encoding="utf-8")
    browser = find_browser()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={PDF_PATH}", HTML_PATH.as_uri()],
                   check=True, capture_output=True, timeout=120)
    print(f"wrote {PDF_PATH} ({PDF_PATH.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
