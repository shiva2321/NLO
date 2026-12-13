"""Reproducibility metadata helper per GEMINI.md §6."""

from __future__ import annotations

import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch


def git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def build_metadata(exp_id: str, seeds: list[int], config: dict[str, Any], command: str) -> dict[str, Any]:
    return {
        "exp_id": exp_id,
        "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": git_info(),
        "command": command,
        "seeds": seeds,
        "config": config,
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def save_json(path: Path | str, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
