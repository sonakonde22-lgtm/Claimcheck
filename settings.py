"""All settings of the project in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # downloaded + cleaned data (not uploaded to GitHub)
MODEL_DIR = ROOT / "models"       # trained model
RESULTS_DIR = ROOT / "results"    # result tables
FIGURES_DIR = ROOT / "figures"    # charts

SEED = 42

# Dataset: LIAR-PLUS (Alhindi et al., 2018), official train / validation / test splits
DATA_URL = "https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv"
DATA_FILES = {"train": "train2.tsv", "val": "val2.tsv", "test": "test2.tsv"}

# PolitiFact's six verdicts, from most false to most true
LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
LIKELY_FALSE = ["pants-fire", "false", "barely-true"]   # target y = 1

# Business assumptions (fact-checking desk)
CLAIMS_PER_WEEK = 250
CAPACITY = 0.20            # the desk can check 20% of claims (50 per week)
HOURS_PER_CHECK = 3.0
HOURLY_COST_EUR = 45

# Model settings
C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]   # logistic-regression strength tried on validation
MIN_GAIN = 0.01                       # a more complex model must win by at least this PR-AUC
BOOTSTRAP_SAMPLES = 1000
PSI_ALERT = 0.25                      # drift alert levels
OOV_ALERT = 0.35
