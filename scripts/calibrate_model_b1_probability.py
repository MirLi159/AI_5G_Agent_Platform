import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.probability_calibration import calibrate_model_b1_probability


if __name__ == "__main__":
    print(
        json.dumps(
            calibrate_model_b1_probability(), ensure_ascii=False, indent=2
        )
    )
