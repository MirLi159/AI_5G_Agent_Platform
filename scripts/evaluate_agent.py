import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_evaluation import run_agent_evaluation


if __name__ == "__main__":
    print(json.dumps(run_agent_evaluation(), ensure_ascii=False, indent=2))
