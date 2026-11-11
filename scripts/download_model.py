#!/usr/bin/env python
"""Download a Hugging Face checkpoint into ``models/<name>``.

Weights are never committed: ``models/`` is gitignored.  Authentication, when
needed, comes from the ``HF_TOKEN`` environment variable -- never from a file in
the repository.

Example::

    uv run python scripts/download_model.py --repo Qwen/Qwen2-0.5B
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="Qwen/Qwen2-0.5B")
    parser.add_argument("--local-dir", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument(
        "--allow-patterns",
        default="*.json,*.safetensors,*.txt,tokenizer*",
        help="comma separated glob patterns",
    )
    args = parser.parse_args(argv)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("error: huggingface_hub is required (pip install huggingface_hub)", file=sys.stderr)
        return 2

    local_dir = args.local_dir or str(Path("models") / args.repo.split("/")[-1])
    token = os.environ.get(args.token_env) or None
    if token is None:
        print(f"note: {args.token_env} is not set; only public repositories work", file=sys.stderr)

    path = snapshot_download(
        repo_id=args.repo,
        revision=args.revision,
        local_dir=local_dir,
        token=token,
        allow_patterns=[pattern for pattern in args.allow_patterns.split(",") if pattern],
        ignore_patterns=["*.md", "*.gitattributes"],
    )
    total = sum(file.stat().st_size for file in Path(path).rglob("*") if file.is_file())
    print(f"downloaded {args.repo} -> {path} ({total / 1e6:.0f} MB)")
    print("verify with: uv run python examples/generate_qwen2.py --model-path", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
