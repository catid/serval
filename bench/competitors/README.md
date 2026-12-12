# Serval Competitor Benchmark & Reproducibility Harness

Isolated, fair-benchmarking harness comparing `serval` (`cheetah-rateless`) against state-of-the-art Mode 1 (Block Fountain), Mode 2 (Causal Sliding-Window Streaming), and Fixed-Rate MDS ceiling baselines.

## Competitors Included
1. **Mode 1 (Block Fountain):**
   - `catid/wirehair` (C++, built with `-DMARCH_NATIVE=ON`, Release; tests both legacy reuse API and V2 borrowed API)
   - `cberner/raptorq` (Rust 2.0.2+ with AVX-512/GFNI `octets_gfni.rs`, wrapped via `raptorq_ffi/` staticlib with `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"` and precomputed `SourceBlockEncodingPlan` reuse)
   - `catid/fecal` (C++, `-O3 -DNDEBUG -march=native`)
2. **Mode 2 (Causal Sliding-Window Streaming):**
   - `catid/siamese` (C++, `-O3 -DNDEBUG -march=native`, `SIAMESE_MAX_PACKETS=16000`)
   - `catid/CauchyCaterpillar` (C++, `-O3 -DNDEBUG -march=native`, `CCAT_MAX_WINDOW_PACKETS=192`)
   - `irtf-nwcrg/swif-codec` (C, IETF RFC 8681 sliding-window RLC reference, `-O3 -DNDEBUG -march=native`)
3. **Fixed-Rate MDS Ceiling ("Rateless Tax" Sanity Check):**
   - `catid/cheetah` (read-only from `/home/catid/cheetah`: `AVX512+GFNI`, `AVX2+GFNI`, and pure `AVX2`)
   - `catid/leopard` (read-only from `/home/catid/leopard`: `leopard2` `AUTO`, `GFNI`, `AVX512`)
   - System `libisal` (auto-detected via CMake; gracefully skipped with an explicit CSV note when absent)

## Fair-Benchmarking Methodology
- Every competitor is built in `Release` with full native SIMD flags (`-O3 -DNDEBUG -march=native` / `RUSTFLAGS="-C opt-level=3 -C target-cpu=native"`).
- Lookup tables and reusable plans/workspaces are pre-initialized outside timed loops; one-shot setup latency is reported separately from amortized steady-state throughput.
- All buffers are 64-byte aligned and pre-faulted; threads are pinned via `sched_setaffinity` to discovered physical cores (`phys_cpus[0]` for 1-core; `phys_cpus[0..T-1]` for 8/32/64-core scaling).
- Deterministic SplitMix64/Xoshiro256** payload and loss traces live in [`common_traces.hpp`](common_traces.hpp) (`common/common_traces.hpp`) so `serval` executes on the **exact same bytes and drop patterns**.
- Bit-exact `memcmp` verification (`verify_memcmp_or_abort`) is enforced strictly outside timing across every timed Mode 1 / Fixed-Rate decode sample (on pre-poisoned output buffers), every timed `copy_staged` Mode 2 run, and 100% of Monte Carlo trials (optional `ptr_only` Mode 2 runs verify calibration/warmup passes, and diode sender runs verify sampled first/mid/last batches per timed epoch).

## Quick Reproduction
```bash
# Fetch deps into gitignored build-competitors/deps, build, verify memcmp, run full matrix:
./bench/competitors/scripts/run_all.sh

# Fast memcmp verification smoke gate only (< 10 seconds):
./bench/competitors/scripts/run_all.sh --verify-only
```

## Plugging `serval` Into the Exact Same Harness
Include `bench/competitors/common_traces.hpp`, `bench/competitors/common/bench_harness.hpp`, and `bench/competitors/common/csv_schema.hpp`, then append `serval` (`AVX2+GFNI` and pure `AVX2`) rows to:
- `results/competitors/mode1_fountain.csv`
- `results/competitors/mode1_montecarlo.csv`
- `results/competitors/mode2_streaming.csv`
- `results/competitors/fixed_rate_mds.csv`

Re-run `python3 bench/competitors/scripts/summarize_results.py results/competitors results/competitors/SUMMARY.md` to regenerate all comparison tables apples-to-apples.
