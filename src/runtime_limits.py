from __future__ import annotations

import os


LOW_MEMORY_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NUMEXPR_MAX_THREADS": "1",
    "OPENCV_FOR_THREADS_NUM": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def configure_low_memory_runtime() -> dict[str, str]:
    for name, value in LOW_MEMORY_THREAD_ENV.items():
        os.environ.setdefault(name, value)
    return {name: os.environ[name] for name in LOW_MEMORY_THREAD_ENV}
