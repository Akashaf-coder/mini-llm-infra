# mini-llm-infra 项目介绍

## 一句话概览

`mini-llm-infra` 是一个**教学级、单节点、可完整解释每一步开销的 LLM 推理引擎**。
它实现了 Transformer 推理、连续批处理、paged KV cache、attention backend 和一套
可复现 benchmark，并特别强调：**每一个性能结论都对应原始数据、环境指纹、正确性测试
和记录在案的失败/修正。**

## 项目定位

- 不是另一个“生产级 vLLM 替代品”；目标是理解推理系统的机制，并把测量做干净。
- 设计原则：每个优化都有可开关的 baseline、正确性证据和独立测量。
- 规格与验收路径见 [原始 8 周工程规格](../docs/report.md)；最终工程记录在
  [GPU 验证报告](experiments/p0-p1-p2-gpu-validation-2026-12-21.md) 和各决策记录中。

## 主要组件

| 组件 | 实现 |
|---|---|
| 模型 | Llama/Qwen2 风格 decoder-only Transformer：RMSNorm、RoPE、SwiGLU、GQA、tied embedding |
| 真实模型 | Qwen2-0.5B adapter，CPU fp32 与 HF logits bit-exact（`max \|Δlogit\| = 0.0`） |
| KV cache | contiguous 和 paged 两种存储；block allocator、block table、slot mapping、容量和碎片统计 |
| 调度 | FCFS serial / static / continuous batching；token、sequence、block 三种预算；可选 chunked prefill 和 recompute preemption |
| Attention | `eager` 参考实现、SDPA、dense Triton decode、`triton_paged` 直接 block-table decode |
| GPU 执行 | 可选 decode CUDA Graph（static batch 下按 batch size capture）；支持 `triton_paged` + paged cache |
| 采样 | greedy、top-k/top-p、temperature、per-request seed；greedy 批量单次同步 |
| 基准和 profiling | KV cache、paged KV、scheduler、attention、serving、batch KV、Triton tuning、serving profiler |
| 工程化 | 统一配置、结果 provenance、错误/异常记录（不丢弃失败结果）、环境指纹、CI、决策记录 |

数据流：

```text
request queue
  → ContinuousScheduler (budget / block table / token slots)
  → BatchPlan (prefill or decode, per-request q_lens / kv_lens / slot mapping)
  → InputBuilder → CausalLMModel → Attention backend + KV cache
  → Sampler → Request bookkeeping / outputs / metrics
```

## 最终性能与正确性证据

### 正确性

- CPU / MPS：**271 tests**（当前代码）+ 27 个 GPU-marked tests。
- Qwen2-0.5B CPU fp32 对 HF：`max |Δlogit| = 0.0`，greedy token 一致。
- cache parity、paged vs contiguous、ragged batch、CUDA Graph parity、Triton kernel
  parity 均有独立测试。
- 一次完整的 GPU 会话（2026-12-21，RTX 4090 D）：**22 → 26 GPU tests passed**，
  统一验证脚本的 **13 个阶段全部成功**。
- 真实工程教训：2026-12-16 的 serving backend 标签曾因模型先构造而忽略
  `attention_backend`，相关 serving 数据已被 errata 标记并重新测量；修正后结果见
  [2026-12-21 报告](experiments/p0-p1-p2-gpu-validation-2026-12-21.md)。

### 主要性能结果

**CPU（Apple M5，fp32，tiny model）**

- KV cache 3.2×–56.4× E2E 提速（prompt 128→2048，output 32→128）。
- Paged KV 在同一 16k-slot pool 上把可并发请求数从 8 提到 16，内部碎片从 60–72%
  降到 0.7%（block size 8）。
- Qwen2-0.5B CPU serving：连续批处理相对 HF 静态 batch 1.04×/1.44× throughput，
  TTFT 1.64×/2.61× 更低。

**GPU（RTX 4090 D，fp16，Qwen2-0.5B，batch 8，output 64，5-repeat medians，commit `37de22a`）**

| 路径 | fixed | mixed | 对比 HF |
|---|---:|---:|---:|
| 初版匹配 GPU（SDPA） | 1054.3 ms | 1146.0 ms | ~1.28–1.36× slower |
| `triton_paged`（无 graph） | 1006.9 ms | 1036.7 ms | ~1.15–1.17× slower |
| `triton_paged` + CUDA Graph | 285.2 ms | 327.0 ms | 3.24× / 2.73× faster |
| 最终版本（SwiGLU/RoPE/RMSNorm/GEMM 融合 + graph） | **188.8 ms** | **215.7 ms** | **4.89× / 4.38× faster** |

最终 graph GPU work 为 **2.483 ms/decode step**（CUDA-event timing）。关键优化链：

1. 去掉每层 host 同步和 per-layer mask/revalidation
2. 融合 paged decode kernel，避免 per-layer gather
3. CUDA Graph 覆盖 decode forward
4. prefill fallback 从 eager 改为 SDPA
5. 缓存 fused q/k/v 和 gate/up 权重，合并 GEMM
6. 跨层共享 RoPE cos/sin 表，再用 Triton kernel 融合 RoPE
7. CUDA RMSNorm 使用 `F.rms_norm`
8. SwiGLU 用单个 Triton kernel

### 已实现但需注意的边界

- GPU 数字来自 RTX 4090 D；不同 GPU、驱动和运行批次会有差异，HF baseline 的
  5-repeat 中位数在不同 run 之间可波动约 10%。
- `bf16` 有性能数据，但没有单独的 bf16 数值 parity 测试。
- chunked prefill 能让低 token-budget 下的 2048-token prompt 跑起来，但当前比
  大 budget baseline 慢约 1.63×。
- recompute preemption 在 KV 压力下能完成请求（65 次抢占、0 starved），但比
  充足 KV baseline 慢约 3.19×；没有 swap。
- 新增（本地 2026-12-23，opt-in）：block-level prefix cache（完整 block、链式 hash、引用计数、LRU 淘汰）；GPU shared-prefix benchmark 修正后：256-token 前缀 TTFT 18.8 → 17.0 ms、wall 152.7 → 151.3 ms；512-token 前缀 TTFT 32.6 → 17.3 ms；128-token 前缀反而略慢（TTFT +29%）。fp32 parity 通过，fp16 跨 prefill 形状可能有 token 数值差异。
- 未实现：multi-GPU、quantization、HTTP serving、speculative decoding。

## 下一步

### 已在 GPU 上验证（2026-12-23，RTX 4090 D）

新增 **opt-in fused residual-add + RMSNorm**：

- `ModelConfig.fused_add_rmsnorm` 默认 `False`
- CUDA + flag 时用 Triton kernel 同时输出 `residual + delta` 和 RMSNorm 结果，
  替代一次 add 加一次 norm 的两次 launch
- CPU 自动回退到 torch 路径
- 新增 CPU fallback parity 测试和 GPU kernel parity 测试
- benchmark/profiler 增加 `--fused-add-rmsnorm` 开关
- 2026-12-23 同机 A/B：fixed 194.4 → 191.0 ms，mixed 220.8 → 218.6 ms（约 1–2%，接近噪声）；graph GPU 2.366 → 2.357 ms/step
- 27 个 GPU-marked 测试通过；因收益小，仍**默认关闭**

### GPU 续做顺序

1. 在 GPU 上跑 `pytest -m gpu -q` 和 `--fused-add-rmsnorm` 的 serving/profile 对比。
2. 如果有效，把 flag 提升为默认或成为配置项，并更新实验报告。
3. 继续考虑 RMSNorm+residual 的跨层融合、attention/prefill 的进一步 kernel 融合。
4. 下一功能：为刚实现的 prefix cache 跑 shared-system-prompt benchmark；再考虑 BF16 parity、HTTP server、vLLM/SGLang 对照。

## 快速开始

```bash
uv sync --extra dev
uv run pytest -m "not gpu" -q
uv run python examples/generate_tiny.py
```

GPU / Qwen2 命令和完整结果见 [README](../README.md)、
[GPU 验证报告](experiments/p0-p1-p2-gpu-validation-2026-12-21.md) 和
[决策记录](decisions/)。


GPU 验证细节: [fused-add-rmsnorm-gpu-2026-12-23.md](experiments/fused-add-rmsnorm-gpu-2026-12-23.md)。


Prefix cache GPU 验证: [prefix-cache-gpu-2026-12-24.md](experiments/prefix-cache-gpu-2026-12-24.md)。旧 12-23 数字因 block pool 过小导致 baseline 被限流，已作废。
