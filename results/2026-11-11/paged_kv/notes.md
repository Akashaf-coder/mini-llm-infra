# Paged KV: allocation policy, fragmentation, capacity

## Question
With the same total KV capacity (8192 token slots), how many
concurrent requests can be admitted under contiguous reservation versus fixed-size
paging, and what does internal fragmentation look like?

## Method
Pure-CPU simulation over a real `BlockAllocator` + `BlockTable`. Requests are
admitted FCFS until either `max_num_seqs` (16) or the block pool
is exhausted; each virtual step appends one token per running request; completed
requests release their blocks. Block sizes [8, 16, 32, 64].

## Limitations
- Virtual time: the simulation measures memory management, not kernel latency.
- No preemption, no prefix sharing, no swap (version-1 constraints).
- `internal_fragmentation = (allocated_slots - used_slots) / allocated_slots`, so it
  is never zero for either policy -- paging reduces *reservation* waste, it does not
  eliminate block-internal waste.
- Allocation cost is measured on this CPU and does not transfer to another CPU/GPU host.

## Conclusion
Read `summary.csv`; contiguous reservation shows a capacity cliff (admitted concurrency
collapses once regions cannot be found) while paged keeps admitting until the pool is
genuinely exhausted. Fragmentation is reported per policy rather than assumed away.
