"""Shared helpers: feature lists, data loading and the preprocessing + model Pipeline.

train.py, predict.py and api.py all import this file, so the column lists and the
pdays fix are defined in exactly one place. The saved model also needs this file:
joblib stores a reference to add_pdays_flag, so it must be importable at predict time.
"""

# pathlib gives us file paths that work on Windows, Mac and Linux alike.
from pathlib import Path

# pandas reads the CSV and holds the table of customers.
import pandas as pd

# ColumnTransformer sends numeric and categorical columns down different preprocessing paths.
from sklearn.compose import ColumnTransformer
# SimpleImputer fills empty cells (none in the CSV, but a new record might have one).
from sklearn.impute import SimpleImputer
# Pipeline chains steps so that "fit" learns every step from training data only.
from sklearn.pipeline import Pipeline
# FunctionTransformer wraps our own pdays function so it can live inside the Pipeline.
# OneHotEncoder turns text categories into 0/1 columns; StandardScaler puts numbers on one scale.
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Folder that holds this file; every other path is built from it.
PROJECT_DIR = Path(__file__).resolve().parent
# Location of the dataset (semicolon-separated file from bank-additional.zip).
DATA_PATH = PROJECT_DIR / "data" / "bank-additional.csv"
# Where the fitted Pipeline is saved by train.py and read by predict.py / api.py.
MODEL_PATH = PROJECT_DIR / "model.joblib"
# Small JSON file with the chosen model name and decision threshold.
MODEL_META_PATH = PROJECT_DIR / "model_meta.json"

# Folder for saved charts and folder for metric tables.
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"

# One colour scheme for every chart in the project (train.py and the notebook).
# Blue and orange are the first two slots of a colour-blind-safe categorical palette.
COLOR_NO = "#257de0"     # blue: class "no", and single-series bars
COLOR_YES = "#f47230"    # orange: class "yes" (the class we care about)
COLOR_ALT = "#00b894"    # aqua: a third series when needed
COLOR_GREY = "#a6a6a6"   # neutral grey: baselines and reference lines
COLOR_LIGHT = "#9dc8f7"  # light blue: de-emphasised bars
INK = "#191919"          # main text
INK_SOFT = "#666666"     # axis labels, subtitles, legends
GRID = "#e7e7e7"         # hairline gridlines
AXIS = "#c2c2c2"         # baseline / axis line

# Name of the target column in the CSV ("yes" / "no").
TARGET = "y"

# Call duration is only known after the call has ended, so it must never be a model input.
LEAKAGE_COLUMNS = ["duration"]

# Numeric inputs that are known before we make the call.
NUMERIC_FEATURES = [
    "age",             # customer age in years
    "campaign",        # contacts made in this campaign (see README note on this one)
    "pdays",           # days since last contact in an earlier campaign (999 = never)
    "previous",        # number of contacts before this campaign
    "emp.var.rate",    # employment variation rate (quarterly, economy-wide)
    "cons.price.idx",  # consumer price index (monthly)
    "cons.conf.idx",   # consumer confidence index (monthly)
    "euribor3m",       # 3-month Euribor interest rate (daily)
    "nr.employed",     # number of employees in the economy (quarterly)
]

# Text (categorical) inputs that are known before we make the call.
CATEGORICAL_FEATURES = [
    "job",          # type of job
    "marital",      # marital status
    "education",    # education level
    "default",      # has credit in default?
    "housing",      # has a housing loan?
    "loan",         # has a personal loan?
    "contact",      # contact channel: cellular or telephone
    "month",        # month of the planned contact
    "day_of_week",  # weekday of the planned contact
    "poutcome",     # result of the previous campaign
]

# Every field a caller must send to predict.py: 19 inputs, no duration.
REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The pdays value the data uses to mean "never contacted before".
PDAYS_NEVER = 999


def set_plot_style():
    """Apply one tidy matplotlib style so every saved figure looks the same."""
    # Imported here so predict.py and api.py do not need matplotlib just to load this file.
    import matplotlib.pyplot as plt

    # Start from matplotlib's defaults so nothing from another style leaks in.
    plt.style.use("default")
    plt.rcParams.update(
        {
            # Clean sans-serif font (Segoe UI on Windows, DejaVu Sans elsewhere).
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            # White background, sharp export, small margin around the saved image.
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "svg.fonttype": "path",  # text as outlines: looks the same on every machine
            "svg.hashsalt": "bank-marketing",  # stable ids, so re-runs give identical SVG files
            "savefig.pad_inches": 0.25,
            # Text colours: dark ink for titles and values, soft grey for axes.
            "text.color": INK,
            "axes.labelcolor": INK_SOFT,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            # Sizes: titles left-aligned and medium weight, everything else smaller.
            "axes.titlesize": 14,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 28,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.frameon": False,
            # Only the bottom axis line, in light grey; no box around the plot.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1.0,
            # Hairline gridlines, drawn behind the data.
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            # No tick marks, just the labels.
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            # 2px lines with round ends.
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
        }
    )


def add_titles(ax, title, subtitle=None):
    """Left-aligned title with an optional grey one-line subtitle underneath."""
    ax.set_title(title)
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=10.5,
                color=INK_SOFT, ha="left", va="bottom")


def value_grid(ax, axis="y"):
    """Keep gridlines only along the value axis (the other direction adds clutter)."""
    ax.grid(False)
    ax.grid(True, axis=axis)
    if axis == "x":
        # Horizontal bar charts: the baseline is on the left, so show that axis line instead.
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(True)


def load_data(path=DATA_PATH):
    """Read the CSV and return the full table (all 21 columns, 4,119 rows)."""
    # sep=";" because the UCI file uses semicolons, not commas.
    return pd.read_csv(path, sep=";")


def split_features_target(df):
    """Return X (the 19 allowed inputs) and y (1 = yes, 0 = no)."""
    # Keep only the allowed inputs; this drops duration and the target itself.
    X = df[REQUIRED_FEATURES].copy()
    # Turn "yes"/"no" into 1/0 so every metric treats "yes" as the positive class.
    y = (df[TARGET] == "yes").astype(int)
    return X, y


def add_pdays_flag(X):
    """Add a 0/1 'previously_contacted' column and replace the 999 code in pdays with -1.

    Why: 999 is a code, not a real number of days. Left as is, the scaler would treat it
    as a huge value. The flag carries the "contacted before or not" information, and -1
    keeps the never-contacted rows clearly apart from real day counts (0 to 21 in this file).
    This step learns nothing from data, so it is safe to run inside the Pipeline.
    """
    # Work on a copy so the caller's table is never changed.
    X = X.copy()
    # True/False -> 1/0: was the customer contacted in an earlier campaign?
    X["previously_contacted"] = (X["pdays"] != PDAYS_NEVER).astype(int)
    # Replace the 999 code with -1; real day counts stay unchanged.
    X["pdays"] = X["pdays"].where(X["pdays"] != PDAYS_NEVER, -1)
    return X


def pdays_feature_names(transformer, input_features):
    """Tell sklearn the column names after add_pdays_flag (the inputs plus the new flag)."""
    return list(input_features) + ["previously_contacted"]


def build_preprocessor():
    """Build the preprocessing part: pdays fix, then scale numbers and one-hot encode text."""
    # Numbers: fill any empty cell with the median, then scale to mean 0 and std 1.
    numeric_steps = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    # Text: fill any empty cell with "unknown" (the dataset's own word for missing),
    # then one-hot encode. handle_unknown="ignore" means a category never seen in
    # training becomes all zeros instead of crashing the prediction.
    categorical_steps = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    # Send each column group down its own path; drop anything else (e.g. duration).
    columns = ColumnTransformer(
        transformers=[
            ("num", numeric_steps, NUMERIC_FEATURES + ["previously_contacted"]),
            ("cat", categorical_steps, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    # First add the pdays flag, then apply the column-wise preprocessing.
    return Pipeline(
        steps=[
            (
                "pdays_flag",
                FunctionTransformer(add_pdays_flag, feature_names_out=pdays_feature_names),
            ),
            ("columns", columns),
        ]
    )


def build_pipeline(model):
    """Join the preprocessing and a model into one Pipeline that is fitted as a whole."""
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", model)])
