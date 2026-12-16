# Serval Streaming Competitor Benchmark & Reproducibility Harness

Isolated, fair-benchmarking harness comparing `serval` (`cheetah-rateless`) against state-of-the-art Mode 2 Causal Sliding-Window Streaming FEC baselines.

## Streaming Competitors Included

- `catid/siamese` (C++, `-O3 -DNDEBUG -march=native`, `SIAMESE_MAX_PACKETS=16000`)
- `catid/CauchyCaterpillar` (C++, `-O3 -DNDEBUG -march=native`, `CCAT_MAX_WINDOW_PACKETS=192`)
- `irtf-nwcrg/swif-codec` (C, IETF RFC 8681 sliding-window RLC reference, `-O3 -DNDEBUG -march=native`)

## Fair-Benchmarking Methodology

- Every competitor is built in `Release` with full native SIMD flags (`-O3 -DNDEBUG -march=native`).
- Lookup tables and reusable contexts/workspaces are pre-initialized outside timed loops.
- All buffers are 64-byte aligned and pre-faulted; threads are pinned via `sched_setaffinity` to discovered physical cores (`phys_cpus[0]` for 1-core; `phys_cpus[0..T-1]` for 8/32/64-core scaling).
- Deterministic SplitMix64/Xoshiro256** payload and loss traces live in [`common_traces.hpp`](common_traces.hpp) (`common/common_traces.hpp`) so `serval` executes on the **exact same bytes and drop patterns**.
- Bit-exact `memcmp` verification (`verify_memcmp_or_abort`) is enforced strictly outside timing across every timed `copy_staged` Mode 2 run (optional `ptr_only` runs verify calibration/warmup passes).

## Quick Reproduction

```bash
# Fetch streaming deps into gitignored build-competitors/deps, build, verify memcmp, run matrix:
./bench/competitors/scripts/run_all.sh

# Fast memcmp verification smoke gate only (< 10 seconds):
./bench/competitors/scripts/run_all.sh --verify-only
```
