"""Generate text with a real checkpoint (Qwen2-0.5B) or the tiny model.

    uv run python examples/generate_qwen2.py --model-path models/Qwen2-0.5B \
        --prompt "The capital of France is" --max-new-tokens 32

    # random-weight tiny model, no download needed:
    uv run python examples/generate_qwen2.py --config configs/tiny.yaml --prompt "1,2,3"

What this example proves when run against the checkpoint:
  * weight loading is complete (any missing/unexpected key raises);
  * the engine's continuous-batching path works on a 24-layer GQA model;
  * greedy tokens match the Hugging Face reference (also covered by tests).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_llm_infra.cache import build_kv_cache  # noqa: E402
from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig  # noqa: E402
from mini_llm_infra.engine import InferenceEngine  # noqa: E402
from mini_llm_infra.model.adapters.qwen2 import load_checkpoint  # noqa: E402
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.request import GenerateRequest, SamplingParams  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.logging import configure_logging  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=None, help="local HF checkpoint directory")
    parser.add_argument("--config", default=None, help="YAML for a random-weight model instead")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default=None, help="float32 | float16 | bfloat16")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    configure_logging("DEBUG" if args.debug else "WARNING")
    set_seed(args.seed)
    device = resolve_device(args.device)
    dtype = (
        torch.float16
        if args.dtype == "float16"
        else torch.bfloat16
        if args.dtype == "bfloat16"
        else torch.float32
    )
    if device.type == "cpu" and dtype == torch.float16:
        raise SystemExit("float16 on CPU is not a supported reference path; use float32/bfloat16")

    tokenizer = None
    prompt = args.prompt
    if args.model_path:
        model, _adapter, tokenizer = load_checkpoint(args.model_path, device=str(device), dtype=dtype)
    elif args.config:
        raw = yaml.safe_load(Path(args.config).read_text())
        model = CausalLMModel(
            ModelConfig.from_dict(raw["model"]),
            attention_backend="eager",
            device=device,
            dtype=dtype,
        )
        prompt = [int(token) for token in args.prompt.split(",")]
    else:
        raise SystemExit("pass --model-path or --config")

    model_config = model.config
    cache_config = CacheConfig(
        block_size=16,
        num_blocks=256,
        dtype=dtype,
        backend="paged",
        device=str(device),
    )
    scheduler_config = SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=1024)
    engine = InferenceEngine(
        model,
        build_kv_cache(cache_config, model_config),
        cache_config,
        scheduler_config,
        tokenizer=tokenizer,
    )

    print(f"device={device} dtype={dtype} params={model.num_parameters():,}")
    print(f"prompt: {prompt!r}")

    outputs = engine.generate(
        [
            GenerateRequest(
                prompt=prompt,
                sampling_params=SamplingParams(
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    seed=args.seed,
                ),
            )
        ]
    )
    output = outputs[0]
    print(f"tokens: {output.output_token_ids}")
    if output.text is not None:
        print(f"text:   {output.text!r}")
    if output.metrics.ttft_ms is not None:
        print(
            f"ttft={output.metrics.ttft_ms:.1f}ms "
            f"tpot={(output.metrics.tpot_ms or 0):.1f}ms "
            f"e2e={(output.metrics.e2e_ms or 0):.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
