#!/usr/bin/env python
"""Pre-flight check for the CUDA benchmark run.

Runs the *cheap* half of the cloud runbook on any machine: config parsing, benchmark
dispatch, GPU-test collection, shell-script syntax, Triton availability, disk space.
Only the very last items need an actual GPU.

Use it twice:

* on the laptop, to make sure the repository is ready to be shipped to a GPU host;
* on the cloud host, after `bootstrap_autodl.sh`, to catch a broken image *before*
  spending 20 minutes on benchmarks.

    uv run python scripts/preflight_gpu.py                     # warns if no CUDA
    uv run python scripts/preflight_gpu.py --require-cuda       # fails without CUDA

Exit codes: 0 = all checks passed (warnings allowed), 1 = at least one FAIL.
"""

from __future__ import annotations

import argparse
import importlib
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

MIN_FREE_GB = 5.0


@dataclass
class Report:
    passed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    def check(self, ok: bool, name: str, detail: str = "") -> bool:
        (self.passed if ok else self.failed).append(f"{name}{f' — {detail}' if detail else ''}")
        return ok

    def warn(self, name: str, detail: str = "") -> None:
        self.warnings.append(f"{name}{f' — {detail}' if detail else ''}")

    def render(self) -> str:
        lines = []
        for title, items, mark in (
            ("PASS", self.passed, "✔"),
            ("WARN", self.warnings, "!"),
            ("FAIL", self.failed, "✘"),
        ):
            if not items:
                continue
            lines.append(f"{title}")
            lines.extend(f"  {mark} {item}" for item in items)
        return "\n".join(lines)

    @property
    def ok(self) -> bool:
        return not self.failed


def check_python_and_torch(report: Report, require_cuda: bool) -> None:
    report.check(sys.version_info >= (3, 10), "python >= 3.10", sys.version.split()[0])
    try:
        import torch
    except ImportError:
        report.failed.append("torch import — run: uv pip install -e '.[dev]'")
        return
    report.check(True, "torch import", torch.__version__)
    if torch.cuda.is_available():
        report.check(True, "CUDA available", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        report.check(
            props.total_memory >= 8 * 1024**3,
            "GPU memory >= 8 GiB",
            f"{props.total_memory / 1024**3:.1f} GiB",
        )
        report.check(torch.version.cuda is not None, "torch built with CUDA", str(torch.version.cuda))
    elif require_cuda:
        report.failed.append("CUDA unavailable — this host cannot run the GPU suite")
    else:
        report.warn("CUDA unavailable", "GPU benchmarks cannot run here; laptop checks only")


def check_triton(report: Report) -> None:
    try:
        import triton  # noqa: PLC0415

        report.check(True, "triton import", getattr(triton, "__version__", "unknown"))
    except ImportError as exc:
        report.warn(
            "triton not installed",
            f"{exc} — expected on macOS; install the 'cuda' extra on the Linux GPU host",
        )


def check_benchmark_configs(report: Report) -> None:
    import yaml

    sys.path.insert(0, str(REPO_ROOT))
    try:
        import run_benchmark  # noqa: PLC0415
    except ImportError:
        from scripts import run_benchmark  # type: ignore[no-redef]  # noqa: PLC0415

    configs = sorted((REPO_ROOT / "configs" / "benchmarks").glob("*.yaml"))
    report.check(bool(configs), "benchmark configs present", f"{len(configs)} files")
    for path in configs:
        config = yaml.safe_load(path.read_text()) or {}
        name = config.get("benchmark")
        known = name in run_benchmark.BENCHMARKS
        module_ok = False
        if known:
            try:
                importlib.import_module(run_benchmark.BENCHMARKS[name])
                module_ok = True
            except Exception as exc:  # noqa: BLE001 - report, do not crash the preflight
                report.warn(f"{path.name} import failed", str(exc))
        report.check(known and module_ok, f"config {path.name}", f"benchmark={name}")


def check_gpu_tests(report: Report) -> None:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "gpu", "--collect-only", "-q"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        report.failed.append(f"pytest collection — {exc}")
        return
    output = result.stdout + result.stderr
    collected = 0
    match = re.search(r"(\d+)(?:/\d+)? tests? collected", output)
    if match:
        collected = int(match.group(1))
    report.check(collected > 0, "GPU-marked tests collected", f"{collected} tests")
    if collected == 0:
        report.warn("no GPU tests collected", "check pytest markers in pyproject.toml")


def check_shell_scripts(report: Report) -> None:
    scripts = sorted((REPO_ROOT / "scripts").glob("*.sh"))
    report.check(bool(scripts), "shell scripts present", f"{len(scripts)} files")
    for script in scripts:
        result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        report.check(result.returncode == 0, f"bash -n {script.name}", result.stderr.strip()[:120])


def check_disk(report: Report) -> None:
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1024**3
    report.check(free_gb >= MIN_FREE_GB, f"disk free >= {MIN_FREE_GB:.0f} GiB", f"{free_gb:.1f} GiB")


def check_model(report: Report, optional: bool = True) -> None:
    model_dir = REPO_ROOT / "models" / "Qwen2-0.5B"
    if model_dir.exists():
        size_gb = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / 1024**3
        report.check(size_gb > 0.5, "Qwen2-0.5B checkpoint", f"{size_gb:.2f} GiB")
    elif optional:
        report.warn("Qwen2-0.5B not downloaded", "uv run python scripts/download_model.py")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="fail when no GPU is visible")
    parser.add_argument("--skip-tests", action="store_true", help="skip pytest collection")
    args = parser.parse_args(argv)

    report = Report()
    check_python_and_torch(report, args.require_cuda)
    check_triton(report)
    check_benchmark_configs(report)
    if not args.skip_tests:
        check_gpu_tests(report)
    check_shell_scripts(report)
    check_disk(report)
    check_model(report)

    print(report.render())
    print(f"\n{len(report.passed)} passed, {len(report.warnings)} warnings, {len(report.failed)} failed")
    if not report.ok:
        print("\nFix the failures above before starting a formal run.", file=sys.stderr)
        return 1
    if report.warnings:
        print(
            "\nWarnings are acceptable on a laptop. On the GPU host, re-run with --require-cuda.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
