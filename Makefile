# Thin wrappers only; the real logic lives in scripts/ and benchmarks/.
PY := .venv/bin/python

.PHONY: help install test test-gpu lint type fmt bench-cpu bench-mps env preflight clean

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | sed 's/:.*## / -> /'

install:  ## create .venv and install dev dependencies
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e ".[dev]"

test:  ## CPU test suite (excludes GPU-marked tests)
	$(PY) -m pytest -m "not gpu" -q

test-gpu:  ## CUDA-only test suite (run on the GPU host)
	$(PY) -m pytest -m gpu -q

lint:  ## ruff
	$(PY) -m ruff check .

fmt:  ## ruff format
	$(PY) -m ruff format .

type:  ## mypy
	$(PY) -m mypy

env:  ## environment fingerprint
	$(PY) scripts/check_env.py --device auto

preflight:  ## check the repo is ready for a CUDA benchmark run (works on a laptop)
	$(PY) scripts/preflight_gpu.py

bench-cpu:  ## Mac CPU experiments (writes results/)
	$(PY) benchmarks/bench_kv_cache.py --device cpu --repeat 3 --prompt-lens 128,512,1024,2048 --output-lens 32,128
	$(PY) benchmarks/bench_paged_kv.py --device cpu
	$(PY) benchmarks/bench_attention.py --device cpu --repeat 5
	$(PY) benchmarks/bench_scheduler.py --device cpu --concurrency 1,4
	$(PY) benchmarks/bench_serving.py --device cpu --num-requests 4 --prompt-len 128 --output-len 32

bench-mps:  ## Mac MPS experiments (separate from CPU numbers)
	$(PY) benchmarks/bench_kv_cache.py --device mps --repeat 3 --prompt-lens 128,512 --output-lens 32
	$(PY) benchmarks/bench_attention.py --device mps --repeat 5 --seq-lens 128,512

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
