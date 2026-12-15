"""The deliverable entry points must work before anyone uses them.

These tests cover the pieces a reader is told to run first: every Python script
answers ``--help``, every shell script parses, the benchmark dispatcher maps every
config file to a real benchmark, and the cloud bootstrap refuses to run without a GPU
instead of silently producing CPU "CUDA" numbers.

They are deliberately cheap (no model loads, no benchmarking) and run in the default
CPU suite.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_SCRIPTS = [
    "check_env.py",
    "download_model.py",
    "run_benchmark.py",
    "plot_results.py",
    "summarize_results.py",
    "profile_attention.py",
    "preflight_gpu.py",
    "tune_triton_kernel.py",
]
SHELL_SCRIPTS = ["bootstrap_autodl.sh", "run_gpu_benchmarks.sh", "run_all_p0_p1_p2.sh"]


@pytest.mark.parametrize("script", PYTHON_SCRIPTS)
def test_python_script_answers_help(script: str) -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


@pytest.mark.parametrize("script", SHELL_SCRIPTS)
def test_shell_script_parses(script: str) -> None:
    result = subprocess.run(
        ["bash", "-n", str(REPO_ROOT / "scripts" / script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_bootstrap_refuses_to_run_without_nvidia_smi() -> None:
    """A CPU-only host must get a clear error, not a half-installed environment."""
    import shutil

    if shutil.which("nvidia-smi") is not None:
        pytest.skip("this host has nvidia-smi; the guard path cannot be exercised")
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "bootstrap_autodl.sh")],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 3
    assert "nvidia-smi not found" in result.stdout + result.stderr


def test_every_benchmark_config_dispatches() -> None:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import run_benchmark

    configs = sorted((REPO_ROOT / "configs" / "benchmarks").glob("*.yaml"))
    assert configs, "no benchmark configs found"
    for path in configs:
        config = yaml.safe_load(path.read_text())
        assert config["benchmark"] in run_benchmark.BENCHMARKS, path
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_benchmark.py"),
                "--config",
                str(path),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert "python -m bench_" in result.stdout


def test_project_configs_parse() -> None:
    from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig

    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        ModelConfig.from_dict(raw["model"])
        if "cache" in raw:
            CacheConfig.from_dict(raw["cache"])
        if "scheduler" in raw:
            SchedulerConfig.from_dict(raw["scheduler"])


def test_bootstrap_dry_run_succeeds_and_touches_nothing(tmp_path: Path) -> None:
    """--dry-run must be safe on any machine, including one without a GPU."""
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "bootstrap_autodl.sh"), "--mirror", "cn", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "HF_ENDPOINT=https://hf-mirror.com" in result.stdout
    assert "[dry-run]" in result.stdout
    assert "fingerprint written" not in result.stdout, "dry-run must not claim side effects"


def test_bootstrap_reuses_an_existing_venv_instead_of_recreating_it() -> None:
    """`uv venv` prompts (and wipes torch) when .venv exists; the script must not call it.

    Regression: the first AutoDL run re-created the venv, throwing away a good torch
    install and re-downloading 2.5 GB; with no TTY it would hang on the prompt forever.
    """
    assert (REPO_ROOT / ".venv" / "bin" / "python").exists(), "test needs the dev venv"
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "bootstrap_autodl.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "reusing existing .venv" in result.stdout
    assert "[dry-run] uv venv" not in result.stdout


def test_bootstrap_warns_when_no_package_mirror_is_configured() -> None:
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "bootstrap_autodl.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        cwd=REPO_ROOT,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "no package mirror configured" in result.stdout


def test_bootstrap_accepts_setup_only_and_mirror_in_both_forms() -> None:
    for extra in (["--mirror", "cn", "--setup-only"], ["--mirror=cn", "--setup-only"]):
        result = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "bootstrap_autodl.sh"), *extra, "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            cwd=REPO_ROOT,
        )
        assert result.returncode == 0, result.stderr
        assert "setup-only" in result.stdout


def test_preflight_passes_without_cuda() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "preflight_gpu.py"), "--skip-tests"],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 failed" in result.stdout
