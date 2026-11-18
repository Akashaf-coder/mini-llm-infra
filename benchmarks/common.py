"""Shared benchmark plumbing: metadata, raw/summary writes, CLI conventions.

Every experiment writes a directory of the shape required by the spec::

    results/<yyyy-mm-dd>/<experiment>/
    ├── config.yaml        exact knobs used
    ├── environment.json   hardware + software fingerprint
    ├── raw.csv            one row per repeat
    ├── summary.csv        aggregated per configuration
    ├── notes.md           what was measured and what was NOT concluded
    └── plot.png           produced by scripts/plot_results.py

A benchmark never prints only a number: it always leaves the rows behind.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from mini_llm_infra.config import (
    CacheConfig,
    ModelConfig,
    SchedulerConfig,
    dtype_from_str,
    dtype_to_str,
)
from mini_llm_infra.utils.device import device_name, resolve_device
from mini_llm_infra.utils.environment import collect_environment, git_commit
from mini_llm_infra.utils.memory import current_memory_bytes, peak_memory_bytes, reset_peak_memory
from mini_llm_infra.utils.stats import summarize

BASE_FIELDS = [
    "run_id",
    "timestamp",
    "git_commit",
    "device",
    "gpu_name",
    "torch_version",
    "cuda_version",
    "model",
    "dtype",
    "backend",
    "phase",
    "batch_size",
    "concurrency",
    "prompt_len",
    "output_len",
    "block_size",
    "warmup_iters",
    "repeat_idx",
    "latency_ms",
    "ttft_ms",
    "tpot_ms",
    "tokens_per_sec",
    "peak_memory_bytes",
    "status",
    "error",
]

# Metrics aggregated into summary.csv (mean/median/p95/...). Extras that describe
# the configuration rather than a measurement stay in raw.csv only.
AGGREGATED_METRICS = (
    "latency_ms",
    "ttft_ms",
    "tpot_ms",
    "tokens_per_sec",
    "peak_memory_bytes",
    "forward_tokens_per_output",
    "kv_bytes_theoretical",
    "kv_bytes_allocated",
    "internal_fragmentation",
    "max_concurrency",
    "scheduler_overhead_fraction",
    "e2e_p95",
)

GROUP_FIELDS = [
    "model",
    "dtype",
    "backend",
    "phase",
    "batch_size",
    "concurrency",
    "prompt_len",
    "output_len",
    "block_size",
    "cache_backend",
    "mode",
    "label",
]


def yamlable(value: Any) -> Any:
    """Recursively convert torch/Path objects into plain JSON/YAML scalars.

    ``torch.__version__`` is a ``TorchVersion`` instance (not a ``str``) in recent
    releases, and ``yaml.safe_dump`` refuses to represent it -- which silently
    destroyed an entire experiment's output the first time it happened.
    """
    if isinstance(value, dict):
        return {str(key): yamlable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yamlable(item) for item in value]
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        # Type subclasses such as ``torch.TorchVersion`` are not representable by
        # yaml.safe_dump; normalise them to plain str.
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return dtype_to_str(value)
    if isinstance(value, torch.device):
        return str(value)
    return str(value)


def experiment_dir(root: str | Path, name: str, *, today: str | None = None) -> Path:
    """``results/<date>/<name>`` with a date stamp, never overwriting older runs."""
    path = Path(root) / (today or date.today().isoformat()) / name
    if path.exists():
        suffix = 1
        candidate = path
        while candidate.exists():
            candidate = path.with_name(f"{path.name}-{suffix}")
            suffix += 1
        path = candidate
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class BenchmarkSuite:
    """Collect rows and persist them with full provenance.

    Args:
        name: experiment name (also the result directory name).
        config: the exact configuration dict, written verbatim to ``config.yaml``.
        device: device spec string (``cpu``/``mps``/``cuda``).
        out_root: ``results/`` by default.
        model_name: label written to the ``model`` column.
        dtype: dtype label.
        write: set ``False`` for dry runs in tests.
    """

    name: str
    config: dict[str, Any]
    device: str = "cpu"
    out_root: str | Path = "results"
    model_name: str = "tiny"
    dtype: str = "float32"
    persist: bool = True
    rows: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    run_id: str = ""
    directory: Path | None = None
    environment: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.device_obj = resolve_device(self.device)
        self.start_date = date.today().isoformat()
        if self.persist:
            self.directory = experiment_dir(self.out_root, self.name, today=self.start_date)
            self.run_id = f"{self.start_date}-{self.name}-{datetime.now().strftime('%H%M%S')}"
            self.environment = collect_environment(
                self.device_obj, extra={"experiment": self.name, "config": self.config}
            )
        else:
            self.run_id = f"dry-{self.name}"

    # -- rows --------------------------------------------------------------
    def record(self, **fields: Any) -> None:
        """Append one sample row, filling the mandatory metadata columns."""
        row: dict[str, Any] = {
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": self.environment.get("git_commit"),
            "device": self.device_obj.type,
            "gpu_name": (
                self.environment.get("device", {}).get("gpu_name")
                if self.device_obj.type == "cuda"
                else device_name(self.device_obj)
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "model": fields.pop("model", self.model_name),
            "dtype": fields.pop("dtype", self.dtype),
            "backend": fields.pop("backend", "eager"),
            "phase": fields.pop("phase", "e2e"),
            "batch_size": fields.pop("batch_size", 1),
            "concurrency": fields.pop("concurrency", 1),
            "prompt_len": fields.pop("prompt_len", 0),
            "output_len": fields.pop("output_len", 0),
            "block_size": fields.pop("block_size", None),
            "warmup_iters": fields.pop("warmup_iters", None),
            "repeat_idx": fields.pop("repeat_idx", 0),
            "latency_ms": fields.pop("latency_ms", None),
            "ttft_ms": fields.pop("ttft_ms", None),
            "tpot_ms": fields.pop("tpot_ms", None),
            "tokens_per_sec": fields.pop("tokens_per_sec", None),
            "peak_memory_bytes": fields.pop("peak_memory_bytes", None),
            "status": fields.pop("status", "ok"),
            "error": fields.pop("error", None),
        }
        row.update(fields)
        self.rows.append(row)

    def record_failure(self, error: str, **fields: Any) -> None:
        """Record an error/OOM sample -- failures are results too."""
        self.record(status="error", error=error, **fields)

    # -- output ------------------------------------------------------------
    def _fields(self) -> list[str]:
        seen = list(BASE_FIELDS)
        for row in self.rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        return seen

    def raw_rows(self) -> list[dict[str, Any]]:
        return self.rows

    def summary_rows(self) -> list[dict[str, Any]]:
        """Aggregate numeric columns per configuration; keeps count as n."""
        if not self.rows:
            return []
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for row in self.rows:
            key = tuple(row.get(name) for name in GROUP_FIELDS)
            groups.setdefault(key, []).append(row)

        summaries: list[dict[str, Any]] = []
        for key, rows in groups.items():
            entry = dict(zip(GROUP_FIELDS, key, strict=True))
            entry["n"] = len(rows)
            statuses = {row.get("status") for row in rows}
            entry["status"] = "ok" if statuses == {"ok"} else ",".join(sorted(map(str, statuses)))
            for metric in (
                "latency_ms",
                "ttft_ms",
                "tpot_ms",
                "tokens_per_sec",
                "peak_memory_bytes",
            ):
                values = [row[metric] for row in rows if isinstance(row.get(metric), (int, float))]
                if not values:
                    continue
                stats = summarize(values)
                for stat_name, value in stats.items():
                    if stat_name == "count":
                        continue
                    entry[f"{metric}_{stat_name}"] = value
            summaries.append(entry)
        summaries.sort(key=lambda item: tuple(str(item.get(name)) for name in GROUP_FIELDS))
        return summaries

    def finalize(self, notes: str = "") -> Path | None:
        if not self.persist or self.directory is None:
            return None
        directory = self.directory
        (directory / "config.yaml").write_text(
            yaml.safe_dump(yamlable(self.config), sort_keys=False), encoding="utf-8"
        )
        (directory / "environment.json").write_text(
            json.dumps(yamlable(self.environment), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._write_csv(directory / "raw.csv", self.rows)
        self._write_csv(directory / "summary.csv", self.summary_rows())
        (directory / "notes.md").write_text(notes.strip() + "\n", encoding="utf-8")
        return directory

    def _write_csv(self, path: Path, rows: Iterable[dict[str, Any]]) -> None:
        rows = list(rows)
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fields = self._fields() if path.name == "raw.csv" else list(rows[0].keys())
        extra = [key for row in rows for key in row if key not in fields]
        fields.extend(dict.fromkeys(extra))
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in fields})


# -- measuring helpers -----------------------------------------------------


def measure_single(fn, *, device: str, warmup: int, repeat: int) -> list[float]:
    """Run ``fn`` ``warmup + repeat`` times, returning per-iteration ms."""
    from mini_llm_infra.utils.device import synchronize

    device_obj = resolve_device(device)
    for _ in range(warmup):
        fn()
    synchronize(device_obj)
    latencies: list[float] = []
    for _ in range(repeat):
        reset_peak_memory(device_obj)
        synchronize(device_obj)
        start = time.perf_counter()
        fn()
        synchronize(device_obj)
        latencies.append((time.perf_counter() - start) * 1e3)
    return latencies


def warmup_device(device: str, *, iters: int = 3) -> None:
    """Initialise the CUDA context and cuBLAS before any measurement.

    Without this, the first implementation measured in a process pays context creation,
    kernel module loading and cuBLAS workspace allocation -- hundreds of milliseconds
    that look like a 10x throughput difference. On CPU/MPS it is a no-op.
    """
    from mini_llm_infra.utils.device import resolve_device, synchronize  # noqa: PLC0415

    device_obj = resolve_device(device)
    if device_obj.type != "cuda":
        return
    a = torch.randn(512, 512, device=device_obj, dtype=torch.float16)
    for _ in range(iters):
        a = a @ a
    synchronize(device_obj)


def memory_snapshot(device: str) -> int | None:
    device_obj = resolve_device(device)
    return peak_memory_bytes(device_obj) or current_memory_bytes(device_obj)


def throughput_tokens_per_second(num_tokens: int, latency_ms: float) -> float:
    if latency_ms <= 0:
        raise ValueError(f"latency must be positive, got {latency_ms}")
    return num_tokens / (latency_ms / 1e3)


# -- configs ---------------------------------------------------------------


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def configs_from_yaml(
    path: str | Path,
) -> tuple[ModelConfig, CacheConfig | None, SchedulerConfig | None, dict]:
    """Parse ``configs/*.yaml`` into validated objects plus the raw dict."""
    raw = load_yaml_config(path)
    if "model" not in raw:
        raise ValueError(f"{path}: missing 'model' section")
    model_config = ModelConfig.from_dict(raw["model"])
    cache_config = CacheConfig.from_dict(raw["cache"]) if "cache" in raw else None
    scheduler_config = SchedulerConfig.from_dict(raw["scheduler"]) if "scheduler" in raw else None
    return model_config, cache_config, scheduler_config, raw


def dtype_label(dtype: torch.dtype | str) -> str:
    return dtype_to_str(dtype) if isinstance(dtype, torch.dtype) else str(dtype)


def parse_dtype(value: str) -> torch.dtype:
    return dtype_from_str(value)


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--device", default="auto", help="cpu | mps | cuda | auto")
    parser.add_argument("--dtype", default=None, help="float32 | float16 | bfloat16")
    parser.add_argument("--config", default=None, help="experiment YAML (configs/*.yaml)")
    parser.add_argument("--out-root", default="results")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="reduced matrix for smoke runs")
    parser.add_argument("--no-write", action="store_true", help="do not create result files")
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="override the result directory name (e.g. kv_cache_mps)",
    )
    return parser


def suite_name(base: str, args: argparse.Namespace) -> str:
    """Result directory name: ``--experiment-name`` wins, otherwise the benchmark name.

    MPS runs use this to stay in their own directory instead of colliding with the
    CPU run of the same benchmark.
    """
    override = getattr(args, "experiment_name", None)
    return override or base


def apply_dtype_arg(default: torch.dtype, value: str | None) -> torch.dtype:
    return parse_dtype(value) if value else default


def notes_template(
    *,
    question: str,
    config: str,
    environment: str,
    method: str,
    limitations: Sequence[str],
    conclusion: str,
) -> str:
    lines = [
        f"# {question}",
        "",
        "## Configuration",
        "",
        config,
        "",
        "## Environment",
        "",
        environment,
    ]
    lines += ["", "## Method", "", method, "", "## Limitations", ""]
    lines += [f"- {item}" for item in limitations]
    lines += ["", "## Conclusion", "", conclusion, ""]
    return "\n".join(lines)


def platform_line(device: str) -> str:
    device_obj = resolve_device(device)
    return f"{platform.platform()} / {device_name(device_obj)} / torch {torch.__version__}"


def seeded_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def git_short(repo_root: str | Path | None = None) -> str:
    commit = git_commit(repo_root)
    return commit[:8] if commit else "uncommitted"
