from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

FIRE_SMOKE_MODEL_PATH = MODELS_DIR / "fire_smoke_yolo11n.pt"
FIRE_SMOKE_TRAINING_PATH = REPORTS_DIR / "fire_smoke_training.json"

MODEL_B2_PATH = MODELS_DIR / "model_b2_shield_lstm.pth"
B2_SUMMARY_PATH = REPORTS_DIR / "model_b2_shield_summary.json"
B2_LABEL_AUDIT_PATH = REPORTS_DIR / "model_b2_label_audit.json"
B2_THRESHOLD_SENSITIVITY_PATH = (
    REPORTS_DIR / "model_b2_threshold_sensitivity.csv"
)

ROBUST_MODEL_PATH = MODELS_DIR / "model_a_robust_zscore.joblib"
AUTOENCODER_MODEL_PATH = MODELS_DIR / "model_a_autoencoder.pt"
BENCHMARK_SUMMARY_PATH = REPORTS_DIR / "model_a_benchmark_summary.json"
BENCHMARK_METRICS_PATH = REPORTS_DIR / "model_a_benchmark_metrics.csv"
BENCHMARK_OVERLAP_PATH = REPORTS_DIR / "model_a_benchmark_overlap.csv"
BENCHMARK_DAILY_PATH = REPORTS_DIR / "model_a_benchmark_daily.csv"
BENCHMARK_HISTORY_PATH = REPORTS_DIR / "model_a_autoencoder_training.csv"
BENCHMARK_SCORES_PATH = REPORTS_DIR / "model_a_benchmark_scores.csv.gz"
BENCHMARK_MODEL_LABELS = {
    "isolation_forest": "Isolation Forest",
    "robust_zscore": "Robust Z-score",
    "autoencoder": "Autoencoder",
}
