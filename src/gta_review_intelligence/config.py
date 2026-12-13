from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = ROOT / "data" / "raw" / "reviews.csv"
INTERIM_PATH = ROOT / "data" / "interim" / "reviews_en.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "reviews_clean.csv"
MODEL_PATH = ROOT / "models" / "baseline_lr.joblib"
ALL_PATH = ROOT / "data" / "processed" / "reviews_clean_all.csv"

SEED = 42
LABEL_BINS = [-1, 3, 6, 10]
LABELS = ["negative", "mixed", "positive"]