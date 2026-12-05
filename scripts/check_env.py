"""Verify Python environment, GPU CUDA availability, and package versions."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    """Inspect environment and write results/env_check.json."""
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "NONE"
    vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
        if cuda_available
        else 0.0
    )

    git_commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    info = {
        "timestamp": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_name": device_name,
        "gpu_vram_mb": vram_mb,
        "numpy_version": np.__version__,
        "git_commit": git_commit,
    }

    out_path = Path("results/env_check.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
