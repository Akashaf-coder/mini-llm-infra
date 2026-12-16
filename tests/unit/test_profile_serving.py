"""Smoke-test the serving profiler's CPU path and its written artifacts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_profile_serving_cpu_writes_accounting_and_component_tables(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "profile_serving.py"),
            "--device",
            "cpu",
            "--config",
            "configs/tiny.yaml",
            "--num-requests",
            "1",
            "--prompt-len",
            "4",
            "--output-len",
            "2",
            "--max-num-seqs",
            "1",
            "--impls",
            "ours",
            "--decode-steps",
            "1",
            "--top",
            "3",
            "--attention-backend",
            "eager",
            "--out-root",
            str(tmp_path),
            "--no-trace",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    directories = list(tmp_path.glob("*/*profile_serving*"))
    assert directories, "profiler did not write a result directory"
    directory = directories[0]
    assert (directory / "config.json").exists()
    assert (directory / "profile_top.csv").exists()
    assert (directory / "components.csv").exists()
    assert "wall=" in result.stdout
