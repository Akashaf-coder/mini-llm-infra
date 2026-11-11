"""Generate text with the tiny random-weight model (no downloads, CPU-only).

Run with::

    uv run python examples/generate_tiny.py --max-new-tokens 24 --debug

Output is deterministic: same seed + same prompt => same token ids.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig  # noqa: E402
from mini_llm_infra.engine import InferenceEngine  # noqa: E402
from mini_llm_infra.generation import generate_greedy_no_cache  # noqa: E402
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.request import GenerateRequest, SamplingParams  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.logging import configure_logging, get_logger  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--device", default="cpu", help="cpu | mps | cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prompt", default=None, help="comma separated token ids")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="run the reference path instead")
    args = parser.parse_args(argv)

    configure_logging("DEBUG" if args.debug else "WARNING")
    logger = get_logger("examples.tiny")
    set_seed(args.seed)
    device = resolve_device(args.device)

    raw = yaml.safe_load(Path(args.config).read_text())
    model_config = ModelConfig.from_dict(raw["model"])
    prompt = [int(token) for token in args.prompt.split(",")] if args.prompt else [1, 2, 3, 4, 5, 6, 7, 8]
    model = CausalLMModel(model_config, attention_backend="eager", device=device, dtype=torch.float32)

    print(f"device={device} params={model.num_parameters():,} prompt_len={len(prompt)}")
    logger.debug("model description: %s", model.describe())

    if args.no_cache:
        result = generate_greedy_no_cache(model, prompt, args.max_new_tokens)
        print(f"tokens (no cache): {result.token_ids}")
        print(f"ttft={result.ttft_ms:.1f} ms, forward tokens={result.num_forward_tokens}")
        return 0

    cache_config = CacheConfig(
        block_size=16,
        num_blocks=64,
        dtype=torch.float32,
        backend="paged",
        device=str(device),
    )
    scheduler_config = SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=512)
    engine = InferenceEngine.from_config(
        model_config, cache_config, scheduler_config, model=model, batching_mode="continuous"
    )
    outputs = engine.generate(
        [
            GenerateRequest(
                prompt=prompt, sampling_params=SamplingParams(max_new_tokens=args.max_new_tokens)
            ),
            GenerateRequest(
                prompt=prompt[:4],
                sampling_params=SamplingParams(max_new_tokens=args.max_new_tokens),
            ),
        ]
    )
    for output in outputs:
        print(
            f"{output.request_id}: {output.output_token_ids} "
            f"ttft={output.metrics.ttft_ms:.1f}ms tpot={output.metrics.tpot_ms or 0:.1f}ms "
            f"e2e={output.metrics.e2e_ms:.1f}ms"
        )
    print(f"engine stats: {engine.stats.to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
