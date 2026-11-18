#!/usr/bin/env python
"""Download a Hugging Face checkpoint into ``models/<name>``.

Weights are never committed: ``models/`` is gitignored.  Authentication, when
needed, comes from the ``HF_TOKEN`` environment variable -- never from a file in
the repository.

Three download backends, because a mainland-China host is not the same network as a
laptop:

* ``hf``        -- huggingface_hub (honours ``HF_ENDPOINT``, e.g. hf-mirror.com);
* ``modelscope``-- ModelScope mirror (usually the fastest option inside China);
* ``auto``      -- ``hf``, falling back to ``modelscope`` when the HF download fails.

Downloads resume: re-running the same command continues from the partial file.  If a
transfer is crawling, ``Ctrl-C`` and re-run with another backend or with
``--workers 8``; nothing is lost.

Examples::

    uv run python scripts/download_model.py --repo Qwen/Qwen2-0.5B
    uv run python scripts/download_model.py --repo Qwen/Qwen2-0.5B --backend modelscope
    HF_ENDPOINT=https://hf-mirror.com uv run python scripts/download_model.py --workers 8
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

MODELSCOPE_IDS = {
    "Qwen/Qwen2-0.5B": "qwen/Qwen2-0.5B",
}


def _download_huggingface(
    repo: str,
    local_dir: str,
    *,
    revision: str | None,
    token: str | None,
    allow_patterns: list[str],
    workers: int | None,
) -> str:
    from huggingface_hub import snapshot_download

    kwargs: dict[str, object] = {}
    if workers is not None:
        kwargs["max_workers"] = workers
    return snapshot_download(
        repo_id=repo,
        revision=revision,
        local_dir=local_dir,
        token=token,
        allow_patterns=allow_patterns,
        ignore_patterns=["*.md", "*.gitattributes"],
        **kwargs,
    )


def _download_modelscope(repo: str, local_dir: str, *, revision: str | None) -> str:
    try:
        from modelscope import snapshot_download as ms_snapshot_download
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "modelscope is not installed; run 'uv pip install modelscope' or use --backend hf"
        ) from exc

    model_id = MODELSCOPE_IDS.get(repo, repo)
    return str(
        ms_snapshot_download(
            model_id,
            revision=revision,
            local_dir=local_dir,
            ignore_file_pattern=[r".*\.md$"],
        )
    )


def _report(path: str) -> None:
    total = sum(file.stat().st_size for file in Path(path).rglob("*") if file.is_file())
    print(f"downloaded -> {path} ({total / 1e6:.0f} MB)")
    print("verify with: uv run python examples/generate_qwen2.py --model-path", path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="Qwen/Qwen2-0.5B")
    parser.add_argument("--local-dir", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument(
        "--backend",
        choices=["auto", "hf", "modelscope"],
        default="auto",
        help="auto tries huggingface_hub first, then ModelScope",
    )
    parser.add_argument("--workers", type=int, default=None, help="parallel connections (hf only)")
    parser.add_argument(
        "--allow-patterns",
        default="*.json,*.safetensors,*.txt,tokenizer*",
        help="comma separated glob patterns",
    )
    args = parser.parse_args(argv)

    local_dir = args.local_dir or str(Path("models") / args.repo.split("/")[-1])
    token = os.environ.get(args.token_env) or None
    patterns = [pattern for pattern in args.allow_patterns.split(",") if pattern]

    if token is None:
        print(f"note: {args.token_env} is not set; only public repositories work", file=sys.stderr)
    if os.environ.get("HF_ENDPOINT"):
        print(f"note: using HF_ENDPOINT={os.environ['HF_ENDPOINT']}", file=sys.stderr)
    try:
        import hf_transfer  # noqa: F401
    except ImportError:
        print(
            "tip: 'uv pip install hf_transfer' + HF_HUB_ENABLE_HF_TRANSFER=1 is several "
            "times faster than the default downloader",
            file=sys.stderr,
        )
    else:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    attempts: list[str] = []
    if args.backend in ("auto", "hf"):
        attempts.append("hf")
    if args.backend in ("auto", "modelscope"):
        attempts.append("modelscope")

    last_error: Exception | None = None
    for backend in attempts:
        try:
            if backend == "hf":
                path = _download_huggingface(
                    args.repo,
                    local_dir,
                    revision=args.revision,
                    token=token,
                    allow_patterns=patterns,
                    workers=args.workers,
                )
            else:
                path = _download_modelscope(args.repo, local_dir, revision=args.revision)
        except Exception as exc:  # noqa: BLE001 - report which backend failed and why
            last_error = exc
            print(f"backend {backend} failed: {exc}", file=sys.stderr)
            if backend == "hf" and args.backend == "auto":
                print("falling back to ModelScope ...", file=sys.stderr)
            continue
        _report(path)
        return 0

    print(
        "\nall download backends failed.\n"
        "  * mainland China: export HF_ENDPOINT=https://hf-mirror.com\n"
        "  * AutoDL: source /etc/network_turbo   (academic acceleration)\n"
        "  * or: uv pip install modelscope && re-run with --backend modelscope\n"
        "  * partial files are kept, re-running resumes",
        file=sys.stderr,
    )
    print(f"last error: {last_error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
