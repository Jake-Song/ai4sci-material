"""Process settings and local CLI discovery."""

import os
import shutil
from pathlib import Path


def cli_binary(name: str) -> str:
    local = Path.home() / ".local" / "bin" / name
    return shutil.which(name) or (str(local) if local.is_file() else name)


def configure_cpu():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
