import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vision_validation import audit_vision_validation_sources


if __name__ == "__main__":
    print(
        json.dumps(
            audit_vision_validation_sources(), ensure_ascii=False, indent=2
        )
    )
