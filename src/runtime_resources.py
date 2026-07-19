from __future__ import annotations

import subprocess
from functools import lru_cache


@lru_cache(maxsize=1)
def nvidia_gpu_status() -> dict[str, str | bool | None]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return {"available": False, "device": None, "probe": "nvidia-smi"}
    devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return {
        "available": bool(devices),
        "device": devices[0] if devices else None,
        "probe": "nvidia-smi",
    }
