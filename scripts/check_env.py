#!/usr/bin/env python
"""Print or save an environment fingerprint.

Used by the cloud runbook before *every* formal benchmark run: result files are
only comparable if the hardware/software fingerprint matches.

Examples::

    uv run python scripts/check_env.py
    uv run python scripts/check_env.py --output results/env.json --device cuda
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_llm_infra.utils.device import device_fingerprint, resolve_device  # noqa: E402
from mini_llm_infra.utils.environment import (  # noqa: E402
    collect_environment,
    write_environment_json,
)


def nvidia_smi() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="cpu | mps | cuda | auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--nvidia-smi", action="store_true", help="embed the full nvidia-smi dump")
    args = parser.parse_args(argv)

    try:
        device = resolve_device(args.device)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    info = collect_environment(device)
    info["device_detail"] = device_fingerprint(device)
    if args.nvidia_smi:
        info["nvidia_smi"] = nvidia_smi()

    print(json.dumps(info, indent=2, sort_keys=True))
    if args.output:
        write_environment_json(args.output, info)
        print(f"\nwrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
