"""Environment fingerprinting for reproducible experiments.

Every benchmark result directory gets an ``environment.json`` produced by this
module.  It is intentionally over-complete: when two result files disagree it
must be possible to find out why without re-running the experiment.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from mini_llm_infra.utils.device import device_fingerprint


def git_commit(cwd: str | Path | None = None) -> str | None:
    """Return the current git commit SHA, or ``None`` outside a git repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def git_dirty(cwd: str | Path | None = None) -> bool | None:
    """Whether *tracked* files differ from the recorded commit.

    Untracked files (new result directories, caches) are ignored on purpose: the
    question a fingerprint must answer is "did the code differ from this commit?",
    not "was the working directory empty?".
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return bool(out.stdout.strip())


def _triton_version() -> str | None:
    try:  # Triton is an optional, Linux-only dependency.
        import triton  # noqa: PLC0415

        return getattr(triton, "__version__", "unknown")
    except ImportError:
        return None


def _driver_version() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None


def _total_ram_bytes() -> int | None:
    try:
        import psutil  # noqa: PLC0415

        return psutil.virtual_memory().total
    except ImportError:
        return None


def collect_environment(
    device: torch.device | str | None = None,
    *,
    extra: dict[str, Any] | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Collect a JSON-serialisable environment fingerprint."""
    env: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "triton_version": _triton_version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "mps_available": torch.backends.mps.is_available(),
        "cpu_count": os.cpu_count(),
        "total_ram_bytes": _total_ram_bytes(),
        "driver_version": _driver_version(),
        "git_commit": git_commit(repo_root),
        "git_dirty": git_dirty(repo_root),
        "env_vars": {
            key: os.environ.get(key)
            for key in ("CUDA_VISIBLE_DEVICES", "PYTORCH_ENABLE_MPS_FALLBACK", "OMP_NUM_THREADS")
            if os.environ.get(key) is not None
        },
    }
    if device is not None:
        env["device"] = device_fingerprint(device)
    if extra:
        env.update(extra)
    return env


def write_environment_json(path: str | Path, environment: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(environment, indent=2, sort_keys=True) + "\n")
    return path


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process; ``None`` if psutil is missing."""
    try:
        import psutil  # noqa: PLC0415

        return psutil.Process().memory_info().rss
    except ImportError:
        return None
