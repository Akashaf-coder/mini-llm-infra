#!/usr/bin/env python
"""Plot ``summary.csv`` files from one or more experiment directories.

Raw data stays in CSV; this script only ever *reads* it and writes a PNG next to
it.  Deleting a plot can never destroy an experiment.

Example::

    uv run python scripts/plot_results.py --results-dir results/2026-11-11/kv_cache \
        --metric latency_ms --x prompt_len --group cache_backend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def plot_one(
    path: Path,
    metric: str,
    x: str,
    group: str,
    output: Path | None,
    where: list[str] | None = None,
) -> Path:
    import matplotlib  # noqa: PLC0415 - optional dependency

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    frame = pd.read_csv(path)
    for condition in where or []:
        key, _, value = condition.partition("=")
        if key.startswith("~"):  # ~label=prefix -> substring match
            column = key[1:]
            if column in frame.columns:
                frame = frame[frame[column].astype(str).str.contains(value, regex=False)]
        elif key in frame.columns:
            frame = frame[frame[key].astype(str) == value]
    if frame.empty:
        raise SystemExit(f"{path}: empty selection after --where {where}")
    mean_column = f"{metric}_p50"
    if mean_column not in frame.columns:
        mean_column = metric if metric in frame.columns else f"{metric}_mean"
    if mean_column not in frame.columns:
        raise SystemExit(f"{path}: no column for metric {metric!r} (tried {mean_column})")
    if x not in frame.columns:
        raise SystemExit(f"{path}: no column {x!r}")

    group_columns = [column for column in group.split(",") if column and column in frame.columns]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    if group_columns:
        for keys, subset in frame.groupby(group_columns, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            label = " / ".join(str(key) for key in keys)
            subset = subset.sort_values(x)
            # Duplicate x values mean several configurations share a length; markers only,
            # otherwise the connecting line would imply a trend that does not exist.
            duplicates = subset[x].duplicated().any()
            axis.plot(
                subset[x],
                subset[mean_column],
                marker="o",
                linestyle="none" if duplicates else "-",
                label=label,
            )
        axis.legend(title=", ".join(group_columns))
    else:
        subset = frame.sort_values(x)
        axis.plot(subset[x], subset[mean_column], marker="o")

    axis.set_xlabel(x)
    axis.set_ylabel(mean_column)
    axis.set_title(f"{path.parent.name}: {metric} vs {x}")
    axis.grid(alpha=0.3)
    figure.tight_layout()

    destination = output or (path.parent / "plot.png")
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--metric", default="latency_ms")
    parser.add_argument("--x", default="prompt_len")
    parser.add_argument("--group", default="backend")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--where",
        action="append",
        default=[],
        help="key=value exact filter; use ~key=substring for a prefix/substring match",
    )
    args = parser.parse_args(argv)

    targets = []
    if (args.results_dir / "summary.csv").exists():
        targets = [args.results_dir / "summary.csv"]
    else:
        targets = sorted(args.results_dir.glob("*/summary.csv"))
    if not targets:
        print(f"no summary.csv under {args.results_dir}", file=sys.stderr)
        return 2

    for target in targets:
        try:
            written = plot_one(target, args.metric, args.x, args.group, args.output, where=args.where)
        except (SystemExit, KeyError, ValueError) as exc:
            print(f"skip {target}: {exc}", file=sys.stderr)
            continue
        print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
