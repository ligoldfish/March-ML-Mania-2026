from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FEATURE_DIR = OUTPUT_DIR / "features"
MODEL_DIR = OUTPUT_DIR / "models"
OOF_DIR = OUTPUT_DIR / "oof"
REPORT_DIR = OUTPUT_DIR / "reports"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"

for p in [FEATURE_DIR, MODEL_DIR, OOF_DIR, REPORT_DIR, SUBMISSION_DIR]:
    p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET_SEASON = 2026
INFO_CUTOFF_DAY = 132
NONCONF_CUTOFF_DAY = 60

ROLLING_WINDOWS = {
    "season": None,
    "d30": 30,
    "d14": 14,
}

USE_MASSEY_FOR_MEN = True
TOP_MASSEY_SYSTEMS = [
    "POM", "SAG", "DOK", "MOR", "WOL", "RTH", "COL", "MAS", "BPI", "AP", "USA"
]

PROB_CLIP_GRID = [
    (0.01, 0.99),
    (0.02, 0.98),
    (0.03, 0.97),
    (0.05, 0.95),
]
SHRINK_GRID = [1.00, 0.99, 0.98, 0.97, 0.96, 0.94, 0.92]
DEFAULT_PROB_CLIP = (0.03, 0.97)
DEFAULT_SHRINK_K = 0.96
ENSEMBLE_WEIGHT_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

MIN_TRAIN_SEASON = 2008
CV_RECENT_N = 10
INNER_CV_MIN_SEASONS = 5

MARGIN_MODEL_GRID = [
    {"alpha": 0.020, "l1_ratio": 0.05},
    {"alpha": 0.050, "l1_ratio": 0.05},
    {"alpha": 0.100, "l1_ratio": 0.05},
    {"alpha": 0.150, "l1_ratio": 0.10},
    {"alpha": 0.200, "l1_ratio": 0.10},
    {"alpha": 0.300, "l1_ratio": 0.10},
]

PROB_MODEL_GRID = [
    {"C": 0.25, "l1_ratio": 0.05},
    {"C": 0.50, "l1_ratio": 0.05},
    {"C": 1.00, "l1_ratio": 0.10},
    {"C": 2.00, "l1_ratio": 0.10},
    {"C": 4.00, "l1_ratio": 0.20},
]


P6_ALPHA_GRID = [0.00, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25]
P6_DECAY_GRID = [1.00, 0.85, 0.70, 0.55]
