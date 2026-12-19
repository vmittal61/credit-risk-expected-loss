from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

LOANS_CSV = DATA_DIR / "loans.csv"
MONTHLY_STATUS_CSV = DATA_DIR / "loan_monthly_status.csv"

SEED = 42
N_LOANS = 6000

# Origination vintages 2023-01 .. 2024-12 observed through 2025-12 so every
# loan has at least 12 full months on book (no right-censoring bias).
ORIGINATION_START = "2023-01-01"
ORIGINATION_MONTHS = 24
OBSERVATION_END = "2025-12-01"
OOT_CUTOFF_MONTH = "2024-07"  # train: 2023-01..2024-06 (18m), OOT test: 2024-07..2024-12 (6m)

# Retail scorecard scaling: score = offset + factor * ln(good / bad)
BASE_SCORE = 600.0
BASE_ODDS = 50.0
PDO = 20.0

# Credit risk feature definitions
CATEGORICAL_FEATURES = ["product", "employment_type", "city_tier"]
NUMERIC_FEATURES = [
    "bureau_score",
    "foir",
    "ltv",
    "tenure_months",
    "loan_amount_inr",
    "age_years",
    "prior_enquiries_6m",
    "dpd_history_max_12m",
]

# Risk grade cutoffs on calibrated 12m PD
GRADE_BANDS = [
    ("G1 (Prime)", 0.00, 0.03),
    ("G2 (Low)", 0.03, 0.07),
    ("G3 (Moderate)", 0.07, 0.14),
    ("G4 (Elevated)", 0.14, 0.25),
    ("G5 (High)", 0.25, 1.01),
]
