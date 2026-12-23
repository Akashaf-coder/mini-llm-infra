#!/usr/bin/env python
"""Run a benchmark described by a YAML file.

The config is a thin command-line mapping, so a formal run is reproducible from a
single small file::

    # configs/benchmarks/kv_cache_cuda.yaml
    benchmark: kv_cache
    args:
      device: cuda
      repeat: 30
      output-lens: 32,128

    uv run python scripts/run_benchmark.py --config configs/benchmarks/kv_cache_cuda.yaml

Every benchmark module is imported lazily; a missing optional dependency in one
benchmark cannot break the others.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = {
    "kv_cache": "bench_kv_cache",
    "paged_kv": "bench_paged_kv",
    "scheduler": "bench_scheduler",
    "attention": "bench_attention",
    "paged_decode": "bench_paged_decode",
    "prefix_cache": "bench_prefix_cache",
    "profile_serving": "profile_serving",
    "batch_kv": "bench_batch_kv",
    "serving": "bench_serving",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="benchmark YAML")
    parser.add_argument("--dry-run", action="store_true", help="print the argv instead of running")
    args = parser.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text()) or {}
    name = config.get("benchmark")
    if name not in BENCHMARKS:
        raise SystemExit(f"unknown benchmark {name!r}; expected one of {sorted(BENCHMARKS)}")

    module_name = BENCHMARKS[name]
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    module = importlib.import_module(module_name)

    cli: list[str] = []
    for key, value in (config.get("args") or {}).items():
        flag = f"--{str(key).replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                cli.append(flag)
            continue
        if isinstance(value, (list, tuple)):
            cli.extend([flag, ",".join(str(item) for item in value)])
            continue
        cli.extend([flag, str(value)])

    print(f"python -m {module_name} {' '.join(cli)}")
    if args.dry_run:
        return 0
    return int(module.main(cli) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
