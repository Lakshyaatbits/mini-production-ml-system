"""Central configuration: paths, schema, split cut-offs and business constants.

Dataset: Kaggle "Credit Card Fraud Detection" (ULB / Worldline), 284,807 card transactions made by
European cardholders over ~48 hours in September 2013; 492 frauds (0.173 %). Columns: Time (seconds since
the first transaction), V1..V28 (PCA-anonymised components), Amount (EUR), Class (1 = fraud).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
FIGURE_DIR = ROOT / "reports" / "figures"
RAW_CSV = DATA_DIR / "creditcard.csv"
KAGGLE_SLUG = "mlg-ulb/creditcardfraud"

SEED = 42
MODEL_VERSION = "1.0.0"

# ----------------------------------------------------------------------------
# Strict temporal split on the `Time` axis (fractions of the observed horizon)
#   train: [0, 65 %)   validation: [65 %, 82.5 %)   test: [82.5 %, 100 %]
# ----------------------------------------------------------------------------
TRAIN_FRAC = 0.65
VAL_FRAC = 0.825

# ----------------------------------------------------------------------------
# Schema (after renaming Time->time_seconds, Amount->amount, Class->is_fraud, V1->v1 ...)
# ----------------------------------------------------------------------------
ID_COL = "transaction_id"       # synthesised from the row order (dataset has no id)
TIME_COL = "time_seconds"
TARGET = "is_fraud"
V_COLS = [f"v{i}" for i in range(1, 29)]
RAW_NUMERIC = ["amount"] + V_COLS
DERIVED_NUMERIC = ["log_amount", "hour_of_day"]
NUMERIC = RAW_NUMERIC + DERIVED_NUMERIC
FEATURES = NUMERIC                     # all-numeric dataset: no categorical features
# Columns that must never reach the model: target, id and the raw elapsed-time counter
# (an ever-growing counter cannot generalise to future time; we use hour_of_day instead).
FORBIDDEN_FEATURES = [TARGET, ID_COL, TIME_COL]

REQUIRED_FIELDS = [ID_COL, TIME_COL, "amount"]     # v1..v28 are optional at serving time (median-imputed)

# Hard validity bounds (outside -> rejected; plausible extremes are winsorised at train quantiles).
FIELD_BOUNDS = {TIME_COL: (0.0, 1e10), "amount": (0.0, 1e7), **{v: (-1e4, 1e4) for v in V_COLS}}
MAX_STR_LEN = 64
MAX_API_BATCH = 1000

# ----------------------------------------------------------------------------
# Business economics (EUR): a missed fraud costs the (capped) amount; each flagged transaction costs
# analyst review + customer friction.  Amounts are capped at the train 99.9th percentile.
# ----------------------------------------------------------------------------
REVIEW_COST = 10.0

# Monitoring thresholds
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_ALERT = 0.10
OOR_ALERT = 0.02                  # share of rows with any feature beyond train winsorisation bounds
LATENCY_P95_BUDGET_MS = 100.0
ERROR_RATE_ALERT = 0.01
FALLBACK_RATE_ALERT = 0.005
