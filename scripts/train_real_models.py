import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_a import train_model_a
from src.model_a_benchmark import train_model_a_benchmark
from src.model_a_validation import run_model_a_validation
from src.model_b1 import train_model_b1
from src.model_b2 import prepare_model_b2


def _print_result(title: str, summary: dict) -> None:
    fields = {
        key: summary[key]
        for key in [
            "model_key",
            "analysis",
            "algorithm",
            "training_rows",
            "train_rows",
            "test_rows",
            "rows",
            "detected_anomalies",
            "ml_anomaly_count",
            "metrics",
            "aggregation",
            "review_queue",
        ]
        if key in summary
    }
    print(f"\n[{title}] complete")
    print(json.dumps(fields, ensure_ascii=False, indent=2))


def main() -> None:
    print("[1/5] Training Model A on commercial live-network KPI...")
    _print_result("Model A", train_model_a())

    print("\n[2/5] Validating Model A candidates and feature drift...")
    _print_result("Model A validation", run_model_a_validation())

    print("\n[3/5] Comparing Model A with robust Z-score and autoencoder baselines...")
    _print_result("Model A benchmark", train_model_a_benchmark())

    print("\n[4/5] Training Model B1 on the complete labeled SpotLight dataset...")
    _print_result("Model B1", train_model_b1())

    print("\n[5/5] Preparing the official SHIELD r0 LSTM and inference report...")
    _print_result("Model B2", prepare_model_b2())
    print("\nAll real-data model artifacts are ready.")


if __name__ == "__main__":
    main()
