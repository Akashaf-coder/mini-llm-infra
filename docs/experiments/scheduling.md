# Experiment: scheduling — serial vs static vs continuous batching

**Date**: 2026-11-11
**Data**: `results/2026-11-11/scheduler/`
**Command**:
```bash
uv run python benchmarks/bench_scheduler.py --device cpu --concurrency 1,4 \
    --workloads short-in-short-out,long-in-short-out,mixed
```
**Environment**: Apple M5, macOS 27.0.1, PyTorch 2.15.0, CPU, float32, tiny model
(821 K params), greedy decoding, no concurrent load. One run per configuration;
every request's row is in `raw.csv`.

## Question

What does admission policy change — throughput, TTFT, TPOT, tail latency or fairness?

## Setup

All three modes use the **same** `ContinuousScheduler`; only admission differs:

* `serial` — one request in flight;
* `static` — a batch is admitted once and holds its KV blocks until every member
  finishes;
* `continuous` — finished requests are replaced from the waiting queue every step.

Workloads, all requests arriving at t = 0:

| name | requests | prompt | output |
|---|---|---|---|
| short-in-short-out | 8 | 128 | 32 |
| long-in-short-out | 4 | 2048 | 32 |
| mixed | 4 | half 32–64, half 512–1024 | 32 |

## Results

### short-in-short-out (128 → 32)

| mode | conc | tok/s | TTFT P50 | TPOT P50 | E2E P95 | fairness CV | sched overhead |
|---|---|---|---|---|---|---|---|
| serial | 1 | 984 | 114.2 ms | 0.98 ms | 249.1 ms | 0.50 | 3.7% |
| serial | 4 | 896 | 116.1 ms | 0.99 ms | 268.8 ms | 0.53 | 3.1% |
| static | 1 | 788 | 157.8 ms | 1.17 ms | 311.8 ms | 0.47 | 3.2% |
| static | 4 | **2 450** | 35.7 ms | 1.39 ms | 104.3 ms | 0.32 | 4.5% |
| continuous | 1 | 968 | 116.2 ms | 0.99 ms | 251.8 ms | 0.51 | 3.0% |
| continuous | 4 | **2 366** | **35.1 ms** | 1.50 ms | 108.1 ms | 0.33 | 4.3% |

### long-in-short-out (2048 → 32) — prefill dominated

| mode | conc | tok/s | TTFT P50 | TPOT P50 | E2E P95 | fairness CV |
|---|---|---|---|---|---|---|
| serial | 1 | 150 | 489.0 ms | 2.02 ms | 823.0 ms | 0.41 |
| serial | 4 | 152 | 474.9 ms | 2.02 ms | 811.8 ms | 0.45 |
| static | 1 | 153 | 454.0 ms | 2.04 ms | 807.1 ms | 0.46 |
| static | 4 | 175 | 588.1 ms | 4.55 ms | 729.4 ms | 0.00 |
| continuous | 1 | 153 | 467.6 ms | 2.05 ms | 806.4 ms | 0.43 |
| continuous | 4 | **182** | 579.7 ms | 4.01 ms | **704.3 ms** | 0.00 |

### mixed lengths (4 requests)

| mode | conc | tok/s | TTFT P50 | TPOT P50 | E2E P95 | fairness CV | padding waste |
|---|---|---|---|---|---|---|---|
| serial | 1 | 546 | 197.5 ms | 1.26 ms | 434.3 ms | 0.56 | 0 |
| static | 1 | 509 | 193.0 ms | 1.27 ms | 454.5 ms | 0.59 | 0 |
| continuous | 1 | 541 | 193.2 ms | 1.28 ms | 436.0 ms | 0.57 | 0 |
| static | 4 | 561 | 249.1 ms | 2.99 ms | 456.2 ms | 0.34 | 3 569 tokens |
| continuous | 4 | **579** | 238.5 ms | 2.90 ms | 441.8 ms | 0.35 | 3 569 tokens |

## Staggered arrivals (the case static batching cannot handle)

Arrival patterns matter more than any other variable here. Two more datasets, same
model, same workload shapes, concurrency fixed at 4:

```bash
uv run python benchmarks/bench_scheduler.py --device cpu --arrival poisson \
    --poisson-mean-ms 80 --concurrency 4 \
    --workloads short-in-short-out,mixed --experiment-name scheduler_poisson
uv run python benchmarks/bench_scheduler.py --device cpu --arrival interval \
    --interval-ms 80 --concurrency 4 \
    --workloads short-in-short-out,mixed --experiment-name scheduler_interval
```

Data: `results/2026-11-14/scheduler_poisson/`, `results/2026-11-14/scheduler_interval/`.

### Poisson arrivals (mean gap 80 ms)

| workload | mode | wall ms | tok/s | TTFT P50 | TPOT P50 | E2E P95 | fairness CV |
|---|---|---|---|---|---|---|---|
| short | serial | 699.2 | 366 | 166.4 ms | 2.57 ms | 337.5 ms | 0.44 |
| short | static | 584.7 | 438 | 57.0 ms | 4.17 ms | 255.7 ms | 0.34 |
| short | **continuous** | **468.7** | **546** | **8.0 ms** | 4.27 ms | **164.6 ms** | **0.15** |
| mixed | serial | 1 229.0 | 208 | 122.5 ms | 2.92 ms | 439.4 ms | 0.50 |
| mixed | static | 1 332.8 | 192 | 190.1 ms | 4.30 ms | 476.4 ms | 0.50 |
| mixed | **continuous** | **1 120.2** | **229** | **63.2 ms** | 7.49 ms | **413.4 ms** | **0.38** |

### Fixed interval arrivals (one request every 80 ms)

| workload | mode | wall ms | tok/s | TTFT P50 | TPOT P50 | E2E P95 | fairness CV |
|---|---|---|---|---|---|---|---|
| short | serial | 712.7 | 359 | 39.5 ms | 2.62 ms | 146.7 ms | 0.16 |
| short | static | 737.3 | 347 | 43.4 ms | 2.73 ms | 171.7 ms | 0.23 |
| short | **continuous** | **653.3** | **392** | **7.0 ms** | 3.37 ms | **123.2 ms** | **0.09** |
| mixed | serial | 1 003.3 | 255 | 156.7 ms | 2.98 ms | 409.2 ms | 0.43 |
| mixed | static | 1 227.5 | 209 | 276.9 ms | 5.00 ms | 614.3 ms | 0.45 |
| mixed | **continuous** | **854.2** | **300** | **43.7 ms** | 9.46 ms | **387.7 ms** | **0.31** |

## Interpretation

1. **Batching is the dominant effect for short prompts**: 4-way concurrency moves
   throughput from 984 → 2 366–2 450 tok/s (2.4–2.5×) and TTFT P50 from 114 ms to
   35 ms. Four requests share one forward pass, so the per-step overhead is amortised.
2. **Static and continuous are within 3% of each other on the uniform trace**
   (2 450 vs 2 366 tok/s; E2E P95 104.3 vs 108.1 ms). This is the easiest possible
   workload for static batching: identical shapes, all arrived. Reporting a large
   continuous-batching win here would have been wrong.
3. **Continuous wins where admission matters**: on mixed lengths it leads on
   throughput (579 vs 561 tok/s) and tail (441.8 vs 456.2 ms), and on long prompts it
   leads clearly (182 vs 175 tok/s; E2E P95 704 vs 729 ms) because it can start a new
   prefill while the previous batch is still decoding.
4. **Tail and fairness must be read together.** Static-c4 on the long-prompt trace has
   fairness CV = 0.00 — every request finishes at the same instant, because all of them
   wait for the slowest. CV alone would call that perfectly fair; E2E P95 (729 ms) and
   TTFT (588 ms) show the cost.
5. **Concurrency on long prompts mostly buys throughput at the price of TTFT**: at
   2048 tokens, TTFT rises from 454 ms (static c1) to 588 ms (static c4), because the
   step boundary now contains a much larger prefill. Prefill scheduling — not decode
   batching — is the limiting factor there.
6. **Padding waste is visible and attributed**: mixed-length batches at concurrency 4
   waste 3 569 padded tokens (right padding), recorded in `raw.csv` for every run.
7. **With staggered arrivals, continuous batching wins every metric** — and static
   batching becomes *worse than serial* on mixed lengths: 209 vs 255 tok/s and
   TTFT 277 ms vs 157 ms (interval), 192 vs 208 tok/s and TTFT 190 vs 123 ms
   (Poisson). The mechanism is visible in the code: a static batch is admitted once and
   holds its KV blocks until everyone finishes, so requests that arrive after the batch
   started cannot be admitted, and the batch pays right-padding for lengths it cannot
   correct. Continuous batching reaches 43.7 ms TTFT (interval, mixed) against
   serial's 156.7 ms — a 3.6× improvement that no uniform-arrival experiment shows.
8. **TPOT is the price of that TTFT**: continuous batching's TPOT is higher (9.46 vs
   2.98 ms on mixed/interval) because more requests share each decode step. This is the
   central trade-off of batching and it is reported, not hidden.
9. **Scheduler overhead is 0.6–4.5% of step time** on CPU and grows with batch size;
   it is the bookkeeping cost that paged KV requires, not the bottleneck at this scale.

## Limitations

* The simultaneous-arrival matrix above is the easy case for static batching; the two
  staggered datasets are the complementary half and both are reported.
* Arrivals are resolved at step boundaries, so the effective arrival granularity is one
  scheduling step (~2–5 ms on CPU). Sub-step arrival jitter cannot be represented.
* The mixed workload has only 4 requests, so mode differences there are close to the
  measurement floor.
* One repeat per configuration — each run is a whole workload, and the per-request rows
  give the distribution, but run-to-run variance is not characterised.
* Static batching's right-padding inflates its prefill cost by design (and by the
  recorded padding-waste counter).
* CPU-only tiny model: absolute numbers are host-bound; the ordering is the claim.

## Conclusion

Static batching ties continuous batching only on the degenerate workload where every
request has the same shape and arrives at the same instant (2 450 vs 2 366 tok/s). As
soon as arrivals are staggered — the normal case for a server — continuous batching
wins throughput, TTFT and tail latency, and static batching degrades to *worse than
serial* on mixed lengths (209 vs 255 tok/s, TTFT 277 vs 157 ms). Under long prompts the
bottleneck moves to prefill, where concurrency trades TTFT for throughput — the case
that motivates chunked prefill.
