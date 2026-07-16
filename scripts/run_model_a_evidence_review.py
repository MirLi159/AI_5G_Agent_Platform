import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_a_evidence_review import run_model_a_evidence_review


if __name__ == "__main__":
    print(
        json.dumps(
            run_model_a_evidence_review(),
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
