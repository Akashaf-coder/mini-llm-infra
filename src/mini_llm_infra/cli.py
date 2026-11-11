"""Command line entry points (installed as ``mli``).

Thin wrappers only: the real logic lives in ``scripts/`` and the package modules
so that everything stays importable from tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mini_llm_infra.utils.device import resolve_device
from mini_llm_infra.utils.environment import collect_environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mli", description="mini-llm-infra command line")
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("check-env", help="print an environment fingerprint")
    env.add_argument("--device", default="auto")
    env.add_argument("--output", type=Path, default=None, help="write JSON to this path")

    args = parser.parse_args(argv)
    if args.command == "check-env":
        device = resolve_device(args.device)
        fingerprint = collect_environment(device)
        text = json.dumps(fingerprint, indent=2, sort_keys=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n")
            print(f"wrote {args.output}")
        else:
            print(text)
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
