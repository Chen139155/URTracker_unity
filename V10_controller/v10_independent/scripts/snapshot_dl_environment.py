"""Persist the existing DL environment before replacing its PyTorch build."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "V10_DL_ENVIRONMENT_BEFORE_CUDA.json"


def _run(*arguments: str) -> list[str]:
    result = subprocess.run(
        arguments,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def snapshot() -> dict[str, object]:
    conda_executable = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda_executable:
        raise RuntimeError("cannot locate the Conda executable for rollback metadata")
    return {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "purpose": "rollback record before replacing CPU PyTorch with CUDA PyTorch",
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch": {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        },
        "pip_freeze": _run(sys.executable, "-m", "pip", "freeze", "--all"),
        "conda_list_explicit": _run(
            conda_executable,
            "list",
            "--prefix",
            str(Path(sys.executable).resolve().parent),
            "--explicit",
        ),
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"environment snapshot already exists: {OUTPUT}")
    value = snapshot()
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(OUTPUT)
    print(str(OUTPUT.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
