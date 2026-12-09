"""Train and evaluate the term-deposit propensity model, then save it as model.joblib.

Steps, in order:
  1. Load the 4,119-row dataset and drop `duration` (only known after the call).
  2. Split 80/20, stratified, random_state=42. The test part is locked away until step 6.
  3. Run 5-fold stratified cross-validation on the training part for every candidate model.
  4. Pick the final model by mean cross-validated average precision.
  5. Pick the decision threshold from out-of-fold predictions on the training part.
  6. Fit the chosen Pipeline on all training rows and evaluate it once on the test part.
  7. Save the model, metric files and figures.

Run from the project folder:  python train.py
"""

# json writes the metric and metadata files.
import json
# time measures how long training takes (reported in the README).
import time
# warnings lets us silence one harmless message from the Dummy model.
import warnings

# joblib saves the fitted Pipeline to disk in one file.
import joblib
# matplotlib draws the evaluation figures.
import matplotlib.pyplot as plt
# A smooth light-to-dark blue colour scale for the confusion matrix.
from matplotlib.colors import LinearSegmentedColormap
# numpy does the threshold arithmetic.
import numpy as np
# pandas builds and saves the result tables.
import pandas as pd
# sklearn is imported only to record its version next to the model.
import sklearn
# Three model types the brief asks for.
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
# Metric functions for the final test evaluation.
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
# Splitting and cross-validation tools.
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)

# Our shared helpers: column lists, data loading, the Pipeline builder and paths.
from bank_utils import (
    COLOR_ALT,
    COLOR_GREY,
    COLOR_LIGHT,
    COLOR_NO,
    COLOR_YES,
    INK,
    INK_SOFT,
    add_titles,
    value_grid,
    FIGURES_DIR,
    LEAKAGE_COLUMNS,
    MODEL_META_PATH,
    MODEL_PATH,
    REQUIRED_FEATURES,
    RESULTS_DIR,
    build_pipeline,
    load_data,
    set_plot_style,
    split_features_target,
)

# One seed for every random step, so the whole run is reproducible.
RANDOM_STATE = 42
# Share of rows held out as the test set.
TEST_SIZE = 0.20
# Number of cross-validation folds.
N_FOLDS = 5


# Small hyperparameter grids, searched with the same 5 folds on the training data only.
# The test set plays no part in this choice.
RF_GRID = {
    "model__min_samples_leaf": [5, 10, 20, 40],  # minimum rows per leaf: larger = smoother trees
    "model__max_features": ["sqrt", 0.3, 0.5],  # share of inputs each split may look at
}
LOGREG_GRID = {
    "model__C": [0.01, 0.05, 0.2, 1.0],  # inverse regularisation strength: smaller = simpler model
}


def tune(estimator, grid, X_train, y_train, cv, name):
    """Grid-search one model on the training folds by average precision; return the best settings."""
    search = GridSearchCV(build_pipeline(estimator), grid, scoring="average_precision", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    table = pd.DataFrame(search.cv_results_)
    table = table[["params", "mean_test_score", "std_test_score", "rank_test_score"]].sort_values("rank_test_score")
    table.insert(0, "model", name)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print(f"  {name}: best {best} (CV average precision {search.best_score_:.3f})")
    return best, table


def make_models(rf_params=None, logreg_C=1.0):
    """Return the candidate models, keyed by a short id, with a readable label each."""
    rf_params = rf_params or {"min_samples_leaf": 5, "max_features": "sqrt"}
    return {
        # Baseline: always predicts the most common class ("no"). Any real model must beat it.
        "dummy": (
            "Dummy (most frequent)",
            DummyClassifier(strategy="most_frequent"),
        ),
        # Logistic Regression with no imbalance handling, kept only to show the effect of imbalance.
        "logreg_unweighted": (
            "Logistic Regression (no class weights)",
            LogisticRegression(max_iter=2000),
        ),
        # Logistic Regression where each "yes" row counts about 8 times more than a "no" row,
        # so the model cannot win by ignoring the rare class.
        "logreg": (
            "Logistic Regression (balanced)",
            LogisticRegression(max_iter=2000, class_weight="balanced", C=logreg_C),
        ),
        # Random Forest: 500 trees; leaf size and features per split come from the tuning
        # step, and class weights are recomputed for each tree's bootstrap sample.
        "random_forest": (
            "Random Forest (balanced)",
            RandomForestClassifier(
                n_estimators=500,
                **rf_params,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    }


# Metrics measured in every CV fold. zero_division=0 stops a warning when the Dummy
# model predicts no "yes" at all (precision is then reported as 0).
CV_SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": make_scorer(f1_score, zero_division=0),
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
}


def run_cross_validation(models, X_train, y_train, cv):
    """Cross-validate every model on the training data; return per-fold and summary tables."""
    fold_rows = []
    for model_id, (label, estimator) in models.items():
        # A fresh Pipeline for each model: preprocessing is refitted inside every fold,
        # so the validation fold never influences the scaler or the encoder.
        pipeline = build_pipeline(estimator)
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=CV_SCORING)
        # One row per fold, so the spread between folds is visible.
        for fold in range(N_FOLDS):
            row = {"model_id": model_id, "model": label, "fold": fold + 1}
            for metric in CV_SCORING:
                row[metric] = scores[f"test_{metric}"][fold]
            fold_rows.append(row)
        print(f"  done: {label}")

    folds = pd.DataFrame(fold_rows)
    # Mean and standard deviation across the 5 folds for each model and metric.
    summary = folds.groupby(["model_id", "model"], sort=False)[list(CV_SCORING)].agg(["mean", "std"])
    # Flatten the two-level column names to e.g. "average_precision_mean".
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    return folds, summary


def threshold_table(y_true, proba, thresholds):
    """For each threshold: how many customers we would call and what that call list achieves."""
    rows = []
    total_yes = int(y_true.sum())
    for t in thresholds:
        # Customers whose probability reaches the threshold are put on the call list.
        flagged = proba >= t
        n_called = int(flagged.sum())
        # True positives: called customers who really subscribe.
        tp = int((flagged & (y_true == 1)).sum())
        rows.append(
            {
                "threshold": round(float(t), 2),
                "customers_called": n_called,
                "share_of_list_called": n_called / len(y_true),
                "subscribers_found": tp,
                "subscribers_missed": total_yes - tp,
                "precision": tp / n_called if n_called else 0.0,
                "recall": tp / total_yes if total_yes else 0.0,
                "calls_per_subscriber": n_called / tp if tp else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(y_true, proba):
    """Return the threshold (0.05 to 0.95) with the best F1 for "yes" on out-of-fold data."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def test_metrics(y_true, proba, threshold):
    """All test-set numbers for one threshold, as plain Python types (ready for JSON)."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_yes": float(precision_score(y_true, pred, zero_division=0)),
        "recall_yes": float(recall_score(y_true, pred, zero_division=0)),
        "f1_yes": float(f1_score(y_true, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


# ---------------------------------------------------------------- figures


def plot_cv_comparison(summary, path):
    """Grouped bars: mean CV score (with std as error bars) for each model and key metric."""
    metrics = ["accuracy", "precision", "recall", "f1", "average_precision"]
    names = ["Accuracy", "Precision (yes)", "Recall (yes)", "F1 (yes)", "Average precision"]
    # Grey baseline, two blues for the Logistic Regression variants, orange for the forest.
    colors = {"dummy": COLOR_GREY, "logreg_unweighted": COLOR_LIGHT,
              "logreg": COLOR_NO, "random_forest": COLOR_YES}
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    n = len(summary)
    # Bars take 70% of each metric's slot; a thin white gap separates neighbours.
    width = 0.7 / n
    x = np.arange(len(metrics))
    for i, row in enumerate(summary.itertuples(index=False)):
        means = [getattr(row, f"{m}_mean") for m in metrics]
        stds = [getattr(row, f"{m}_std") for m in metrics]
        pos = x - 0.35 + width * (i + 0.5)
        ax.bar(pos, means, width, color=colors.get(row.model_id, COLOR_GREY),
               edgecolor="white", linewidth=1.5, label=row.model, zorder=2)
        # Fold-to-fold spread as a thin grey whisker.
        ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor="#7a7a7a",
                    elinewidth=1, capsize=0, zorder=3)
    ax.set_xticks(x, labels=names)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
    value_grid(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, handlelength=1.2,
              columnspacing=1.6)
    add_titles(ax, "Model comparison: 5-fold cross-validation",
               "Training set only. Bars show the mean over 5 folds; whiskers show one standard deviation.")
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm, threshold, path):
    """Confusion matrix as a labelled 2x2 grid of counts and row percentages."""
    grid = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    # Colour each cell by its share of the actual class (row), so the small "yes" row
    # is as readable as the large "no" row. One blue, light to dark.
    shares = grid / grid.sum(axis=1, keepdims=True)
    ramp = LinearSegmentedColormap.from_list("blue_ramp", ["#eef5fe", "#84b9f3", "#1b64be"])
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for (r, c), value in np.ndenumerate(grid):
        colour = ramp(shares[r, c])
        dark = shares[r, c] > 0.55
        # Each cell is its own square with a white gap around it.
        ax.add_patch(plt.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, facecolor=colour,
                                   edgecolor="white", linewidth=3))
        ink = "white" if dark else INK
        ax.text(c, r - 0.12, f"{value:,}", ha="center", va="center", fontsize=22,
                fontweight="semibold", color=ink)
        ax.text(c, r + 0.15, f"{shares[r, c]:.0%} of actual {'no' if r == 0 else 'yes'}",
                ha="center", va="center", fontsize=10, color=ink)
        ax.text(c, r + 0.33, names[r][c], ha="center", va="center", fontsize=9,
                color="white" if dark else INK_SOFT)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    ax.set_xticks([0, 1], labels=["Predicted no", "Predicted yes"])
    ax.set_yticks([0, 1], labels=["Actual no", "Actual yes"])
    ax.tick_params(labelsize=11, colors=INK)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    add_titles(ax, "Confusion matrix", f"Test set, {grid.sum():,} customers, threshold {threshold:.2f}")
    fig.savefig(path)
    plt.close(fig)


def plot_pr_curve(y_true, proba, threshold, path):
    """Precision-recall curve with the chosen operating point and the no-skill line."""
    precision, recall, thr = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    # The curve, with a light wash underneath (its area is roughly the average precision).
    ax.step(recall, precision, where="post", color=COLOR_NO)
    ax.fill_between(recall, precision, step="post", color=COLOR_NO, alpha=0.08)
    # A model with no skill has precision equal to the share of "yes" at every recall.
    base = y_true.mean()
    ax.axhline(base, color=COLOR_GREY, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(0.01, base - 0.015, f"No-skill baseline ({base:.1%} yes)", ha="left", va="top",
            fontsize=9.5, color=INK_SOFT)
    # Mark the chosen threshold, using the exact precision and recall at that threshold.
    pred = proba >= threshold
    p_at = (pred & (y_true == 1)).sum() / pred.sum()
    r_at = (pred & (y_true == 1)).sum() / (y_true == 1).sum()
    ax.scatter(r_at, p_at, s=90, color=COLOR_YES, edgecolor="white", linewidth=2, zorder=4)
    ax.annotate(f"Threshold {threshold:.2f}\nprecision {p_at:.2f}, recall {r_at:.2f}",
                xy=(r_at, p_at), xytext=(r_at + 0.08, p_at + 0.18),
                fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_SOFT, linewidth=0.8))
    ax.text(0.99, 0.97, f"Average precision {ap:.3f}", transform=ax.transAxes, ha="right",
            va="top", fontsize=11, fontweight="semibold", color=COLOR_NO)
    ax.set_xlabel("Recall: share of subscribers found")
    ax.set_ylabel("Precision: share of calls that convert")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    add_titles(ax, "Precision-recall curve", "Test set. Each point is one possible threshold.")
    fig.savefig(path)
    plt.close(fig)


def plot_threshold_workload(table, threshold, path):
    """How recall, precision and the size of the call list change with the threshold."""
    fig, ax = plt.subplots(figsize=(9, 5.2))
    lines = [
        ("recall", COLOR_NO, "Subscribers found (recall)"),
        ("precision", COLOR_YES, "Calls that convert (precision)"),
        ("share_of_list_called", COLOR_ALT, "Customers called"),
    ]
    for col, colour, label in lines:
        ax.plot(table["threshold"], table[col], color=colour, label=label)
    # The chosen threshold as a light vertical guide with a small label on top.
    ax.axvline(threshold, color=COLOR_GREY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.text(threshold + 0.008, 0.96, f"chosen threshold {threshold:.2f}", ha="left", va="top",
            fontsize=9.5, color=INK_SOFT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlabel("Decision threshold: call the customer if probability >= threshold")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(table["threshold"].min(), table["threshold"].max())
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    value_grid(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, handlelength=1.6)
    add_titles(ax, "Threshold vs outreach workload",
               "Test set. A lower threshold calls more people and finds more subscribers, but more calls are wasted.")
    fig.savefig(path)
    plt.close(fig)


def plot_feature_importance(pipeline, model_id, path, top_n=15):
    """Top features: coefficients for Logistic Regression, impurity importance for the forest."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    # Drop the "num__" / "cat__" prefixes so the labels read cleanly.
    names = [n.split("__", 1)[1] for n in names]
    model = pipeline.named_steps["model"]
    if model_id.startswith("logreg"):
        # Signed coefficients: orange pushes towards "yes", blue towards "no".
        values = model.coef_[0]
        xlabel = "Coefficient (positive = more likely to subscribe)"
    else:
        # Forest importances are always positive and have no direction.
        values = model.feature_importances_
        xlabel = "Mean decrease in impurity (no direction; favours numeric features)"
    s = pd.Series(values, index=names)
    top = s.reindex(s.abs().sort_values(ascending=False).index[:top_n])[::-1]
    if model_id.startswith("logreg"):
        colors = [COLOR_YES if v > 0 else COLOR_NO for v in top.values]
    else:
        colors = COLOR_NO
    fig, ax = plt.subplots(figsize=(8.5, 6))
    bars = ax.barh(top.index, top.values, height=0.6, color=colors)
    # Small value labels just past the end of each bar.
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9, color=INK_SOFT)
    if not model_id.startswith("logreg"):
        # Leave room on the right for the value labels.
        ax.set_xlim(0, top.max() * 1.15)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", labelcolor=INK)
    value_grid(ax, "x")
    add_titles(ax, f"What the final model relies on (top {top_n})",
               "Economic context, age and contact history carry most of the signal.")
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main():
    start = time.time()
    # Make sure the output folders exist.
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    set_plot_style()

    # 1. Load data and separate inputs from the target. split_features_target keeps only the
    #    19 allowed inputs, so duration is excluded from here on.
    df = load_data()
    X, y = split_features_target(df)
    print(f"Loaded {len(df):,} rows. Positive rate (yes): {y.mean():.2%}")
    print(f"Excluded as post-call leakage: {LEAKAGE_COLUMNS}")

    # 2. 80/20 stratified split: both parts keep the ~11% "yes" share.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train):,} rows ({y_train.sum()} yes) | "
          f"Test: {len(X_test):,} rows ({y_test.sum()} yes)")

    # 3. Cross-validation on the training part only.
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 3a. Tune the two real models on the training folds (test set untouched).
    print("\nTuning hyperparameters (5-fold CV, average precision):")
    rf_params, rf_table = tune(
        RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                               random_state=RANDOM_STATE, n_jobs=-1),
        RF_GRID, X_train, y_train, cv, "Random Forest")
    lr_params, lr_table = tune(
        LogisticRegression(max_iter=3000, class_weight="balanced"),
        LOGREG_GRID, X_train, y_train, cv, "Logistic Regression")
    pd.concat([rf_table, lr_table]).to_csv(RESULTS_DIR / "tuning_results.csv", index=False)

    # 3b. Cross-validate every model (with the tuned settings) on the same folds.
    models = make_models(rf_params=rf_params, logreg_C=lr_params["C"])
    print("\nCross-validating (5 folds):")
    with warnings.catch_warnings():
        # The Dummy model gives every row the same score, which is expected; hide that note.
        warnings.simplefilter("ignore", category=UserWarning)
        folds, summary = run_cross_validation(models, X_train, y_train, cv)
    folds.to_csv(RESULTS_DIR / "cv_folds.csv", index=False)
    summary.to_csv(RESULTS_DIR / "cv_results.csv", index=False)
    show = ["model", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean",
            "average_precision_mean", "average_precision_std"]
    print(summary[show].round(3).to_string(index=False))

    # 4. Final model = best mean CV average precision among the two required real models.
    #    Average precision summarises how well "yes" customers are ranked above "no"
    #    customers, independent of any threshold, and it is not fooled by the 89% "no".
    candidates = summary[summary["model_id"].isin(["logreg", "random_forest"])]
    best = candidates.sort_values("average_precision_mean", ascending=False).iloc[0]
    best_id, best_label = best["model_id"], best["model"]
    print(f"\nChosen model: {best_label} (CV average precision "
          f"{best['average_precision_mean']:.3f} +/- {best['average_precision_std']:.3f})")

    # 5. Threshold from out-of-fold probabilities: every training row is scored by a model
    #    that did not see it, so this choice never looks at the test set.
    oof_proba = cross_val_predict(
        build_pipeline(models[best_id][1]), X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    threshold = choose_threshold(y_train.to_numpy(), oof_proba)
    print(f"Decision threshold (best out-of-fold F1 on training data): {threshold:.2f}")

    # 6. Fit the chosen Pipeline on all training rows.
    final_pipeline = build_pipeline(models[best_id][1])
    final_pipeline.fit(X_train, y_train)
    # Proof that the model never sees duration: it is not among the columns it was fitted on.
    assert "duration" not in final_pipeline.feature_names_in_, "duration leaked into the model"
    print(f"Check passed: model inputs ({len(final_pipeline.feature_names_in_)}) "
          f"do not include duration.")

    # ...and evaluate it once on the untouched test set.
    test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    final = test_metrics(y_test, test_proba, threshold)
    # Same model at the default 0.5 threshold, for comparison only.
    at_default = test_metrics(y_test, test_proba, 0.5)
    # The "always no" baseline on the same test set, to show why accuracy misleads.
    dummy = build_pipeline(models["dummy"][1]).fit(X_train, y_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        baseline = test_metrics(y_test, dummy.predict_proba(X_test)[:, 1], 0.5)

    print("\nTest set results:")
    for name in ["accuracy", "precision_yes", "recall_yes", "f1_yes", "average_precision", "roc_auc"]:
        print(f"  {name:<18} {final[name]:.3f}   (always-no baseline: {baseline[name]:.3f})")
    print(f"  confusion matrix   {final['confusion_matrix']}")

    # Workload table on the test set: what calling different-sized lists would achieve.
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    workload = threshold_table(y_test.to_numpy(), test_proba, sorted(set(thresholds) | {threshold}))
    workload.to_csv(RESULTS_DIR / "threshold_workload.csv", index=False)

    # Misclassification examples: the most confident mistakes in each direction.
    errors = X_test.copy()
    errors["actual"] = np.where(y_test == 1, "yes", "no")
    errors["probability_yes"] = test_proba
    errors["predicted"] = np.where(test_proba >= threshold, "yes", "no")
    wrong = errors[errors["actual"] != errors["predicted"]]
    false_pos = wrong[wrong["actual"] == "no"].nlargest(3, "probability_yes")
    false_neg = wrong[wrong["actual"] == "yes"].nsmallest(3, "probability_yes")
    examples = pd.concat([false_pos.assign(error="false positive"),
                          false_neg.assign(error="false negative")])
    examples.index.name = "row_id"
    examples.to_csv(RESULTS_DIR / "misclassified_examples.csv")

    # 7. Save the model and its small metadata file.
    joblib.dump(final_pipeline, MODEL_PATH)
    meta = {
        "model_id": best_id,
        "model": best_label,
        "threshold": threshold,
        "threshold_rule": "maximises F1 for 'yes' on out-of-fold training predictions",
        "hyperparameters": rf_params if best_id == "random_forest" else lr_params,
        "required_features": REQUIRED_FEATURES,
        "excluded_features": LEAKAGE_COLUMNS,
        "sklearn_version": sklearn.__version__,
    }
    MODEL_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    metrics = {
        "data": {
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_rate": float(y.mean()),
            "features_used": len(REQUIRED_FEATURES),
            "duration_used": False,
        },
        "chosen_model": best_label,
        "selection_rule": "highest mean 5-fold CV average precision on the training set",
        "cv_average_precision_mean": float(best["average_precision_mean"]),
        "cv_average_precision_std": float(best["average_precision_std"]),
        "test": final,
        "test_at_threshold_0.5": at_default,
        "test_always_no_baseline": baseline,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Figures.
    plot_cv_comparison(summary, FIGURES_DIR / "cv_model_comparison.svg")
    plot_confusion(final["confusion_matrix"], threshold, FIGURES_DIR / "confusion_matrix.svg")
    plot_pr_curve(y_test.to_numpy(), test_proba, threshold, FIGURES_DIR / "precision_recall_curve.svg")
    plot_threshold_workload(workload, threshold, FIGURES_DIR / "threshold_workload.svg")
    plot_feature_importance(final_pipeline, best_id, FIGURES_DIR / "feature_importance.svg")

    print(f"\nSaved: {MODEL_PATH.name}, {MODEL_META_PATH.name}, results/, figures/")
    print(f"Total time: {time.time() - start:.1f} s")


# Run main() only when the file is executed directly, not when it is imported.
if __name__ == "__main__":
    main()
