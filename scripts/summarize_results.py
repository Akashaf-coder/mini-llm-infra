#!/usr/bin/env python
"""Turn a ``summary.csv`` into a Markdown table for the reports.

Raw data stays authoritative; this only formats it so the docs cannot drift from
the numbers by hand-transcription.

    uv run python scripts/summarize_results.py --results-dir results/2026-11-11/kv_cache \
        --columns cache_backend,prompt_len,output_len,phase,latency_ms_p50,tokens_per_sec_p50

    # filter and sort
    uv run python scripts/summarize_results.py --results-dir results/2026-11-11/scheduler \
        --where phase=aggregate --sort prompt_len --columns label,ttft_p50,e2e_p95
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT_COLUMNS = [
    "label",
    "cache_backend",
    "mode",
    "phase",
    "prompt_len",
    "output_len",
    "latency_ms_p50",
    "ttft_ms_p50",
    "tokens_per_sec_p50",
    "n",
]


def find_summaries(root: Path) -> list[Path]:
    if (root / "summary.csv").exists():
        return [root / "summary.csv"]
    return sorted(root.glob("*/summary.csv"))


def format_cell(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        if value == 0:
            return "0"
        magnitude = abs(value)
        if magnitude >= 1000:
            return f"{value:,.0f}"
        if magnitude >= 10:
            return f"{value:.1f}"
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def render(frame: pd.DataFrame, columns: list[str]) -> str:
    present = [column for column in columns if column in frame.columns]
    if not present:
        raise SystemExit(f"none of the requested columns exist: {columns}")
    lines = ["| " + " | ".join(present) + " |", "|" + "|".join("---" for _ in present) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(format_cell(row[column]) for column in present) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--columns", default=None, help="comma separated column names")
    parser.add_argument("--where", action="append", default=[], help="key=value filter")
    parser.add_argument("--sort", default=None, help="comma separated column names")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="aggregate raw.csv on the fly (median) instead of reading summary.csv",
    )
    parser.add_argument(
        "--group-by",
        default="label,cache_backend,mode,phase,prompt_len,output_len",
        help="grouping columns when using --from-raw",
    )
    args = parser.parse_args(argv)

    targets = find_summaries(args.results_dir)
    if not targets:
        print(f"no summary.csv under {args.results_dir}", file=sys.stderr)
        return 2

    columns = [column.strip() for column in args.columns.split(",")] if args.columns else DEFAULT_COLUMNS
    for target in targets:
        if args.from_raw:
            raw_path = target.parent / "raw.csv"
            if not raw_path.exists():
                continue
            raw = pd.read_csv(raw_path)
            for condition in args.where:
                key, _, value = condition.partition("=")
                if key in raw.columns:
                    raw = raw[raw[key].astype(str) == value]
            groups = [column for column in args.group_by.split(",") if column in raw.columns]
            metrics = [
                column
                for column in raw.columns
                if column.endswith(("_p50", "_mean", "_median"))
                or column
                in (
                    "latency_ms",
                    "ttft_ms",
                    "tpot_ms",
                    "tokens_per_sec",
                    "forward_tokens_per_output",
                    "kv_bytes_theoretical",
                    "kv_bytes_allocated",
                    "internal_fragmentation",
                    "max_concurrency",
                )
            ]
            numeric = [column for column in metrics if pd.api.types.is_numeric_dtype(raw[column])]
            frame = raw.groupby(groups, dropna=False)[numeric].median(numeric_only=True).reset_index()
            frame["n"] = raw.groupby(groups, dropna=False).size().values
            if args.sort:
                keys = [key.strip() for key in args.sort.split(",") if key.strip() in frame.columns]
                frame = frame.sort_values(keys) if keys else frame
            print(f"\n<!-- {raw_path} (raw, median) -->")
            print(
                render(
                    frame,
                    [c.strip() for c in args.columns.split(",")] if args.columns else list(frame.columns),
                )
            )
            continue
        frame = pd.read_csv(target)
        for condition in args.where:
            key, _, value = condition.partition("=")
            if key not in frame.columns:
                raise SystemExit(f"{target}: no column {key!r}")
            frame = frame[frame[key].astype(str) == value]
        if args.sort:
            keys = [key.strip() for key in args.sort.split(",") if key.strip() in frame.columns]
            if keys:
                frame = frame.sort_values(keys)
        if args.limit:
            frame = frame.head(args.limit)
        print(f"\n<!-- {target} -->")
        print(render(frame, columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
