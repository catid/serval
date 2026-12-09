# Serval

**Zero-dependency C++20 Artin–Schreier Tower-LCH exact-MDS rateless fountain & zero-delay causal sliding-window erasure coding library — the rateless & streaming counterpart to [`catid/cheetah`](https://github.com/catid/cheetah).**

Serval unites two complementary algebraic erasure codecs behind one clean C++20 API (`#include <serval.hpp>`, `namespace serval`, with zero-overhead `cheetah_rateless` compatibility aliases), zero exceptions (`-fno-exceptions`), zero RTTI (`-fno-rtti`), and zero hot-path heap allocations:

1. **Mode 1 — Exact-MDS Horizon-Free Block Fountain (`serval::FountainEncoder` / `serval::FountainDecoder`):**
   - **0.000% reception overhead across the full $2^{32}$ horizon:** Any `K` distinct packets (systematic or repair across the full `2^32 = 4,294,967,296` field coordinate horizon `0..0xFFFFFFFF`, supporting **all** `1 <= K <= 16,777,215` repairable source packets — up to `4,278,190,080` distinct repairs even at `K = 16,777,215` — and arbitrary payload lengths `S >= 1` bytes) reconstruct the source block bit-for-bit with **zero** probabilistic overhead (`0 / 10,000` exact-`K` decode failures).
   - **Zero-shuffle lazy field escalation (Theorem 1.1):** Starts in pure `GF(2^8)` (`0.50` muls/B/stage) and escalates lazily to `GF(2^16)` (`coord >= 256`) and `GF(2^32)` (`coord >= 65,536`, all the way to `coord = 4,294,967,295`) with **zero** byte shuffling and **zero** `IFFT_0` recomputation.
   - **Streaming online encoding & `w^1` micro-batched emission:** Incremental `ctz(idx + 1)` online tournament `IFFT_0` minimizes time-to-first-repair-packet, while `w^1` subtree-skipping emits aligned repair micro-batches in `O(T + B_emit log B_emit)`.
   - **Adaptive horizon-free decoding:** Automatically dispatches across Direct Tiled Cauchy (`e_0 <= tau_direct`), Forward Residual Subtraction (`tau_direct < e_0 <= 4*sqrt(K)`), `O(K log K)` Swap-Ratio Coset-FFT (`C_b^{-2}` dense-block absorption), and `O(k_s log^2 k_s)` frequency-cached subproduct-tree payload merges (handling >99.9% scattered loss out to `coord = 0xFFFFFFFF` with zero `O(max_packet_id)` state).

2. **Mode 2 — Zero-Delay Causal Sliding-Window Streaming FEC (`serval::StreamEncoder` / `serval::StreamDecoder`):**
   - **Zero block-buffering latency:** Protects infinite packet streams over a causal sliding window `16 <= W <= 16,384` (arbitrary `S >= 1` bytes), ingesting source packets and emitting repairs on demand without waiting for block boundaries.
   - **Origin-Translated Subspace-Cauchy chunk transforms (Theorem 2.1):** Commits aligned source chunks (`G <= 256`) strictly in **unshifted pure `GF(2^8)`** (`IFFT_{V_g}`), pairing collision-free keyed parity micro-cosets (`B_p = 16` in `GF(2^16)` default, `GF(2^32)` opt-in) with `< 16`-packet live Cauchy tails.
   - **3-stage causal staircase peeler + fast burst solver:** Stage 1/2 intact & damaged chunk batch cancellation feeds Stage 3a `O(S)` degree-1 peeling, Stage 3b `O(E^2)` / `O(E log^2 E)` closed-form Cauchy burst recovery, and Stage 3c 0-masked pivoted Gauss–Jordan & multi-block Schur-complement staircase elimination with mid-burst early causal recovery (`StreamRecoverCallback` & `pop_recovered()` FIFO).

> **Documentation:**
> - **[MATH.md](MATH.md):** Complete first-principles proofs (Artin–Schreier tower `0x11B` / `u^2+u+0x20` / `v^2+v+0x2000`, Theorems 1.0, 1.1, 1.2, 2.1, dense-block `C_b^{-2}` proof, golden regression vectors, and empirical dispatch thresholds).
> - **[BENCHMARKS.md](BENCHMARKS.md):** Head-to-head reproducible benchmarks against Wirehair, RaptorQ, Fecal, Siamese, CauchyCaterpillar, swif-codec, Cheetah-RS, and Leopard-RS.
> - **[bench/experiments/RESULTS.md](bench/experiments/RESULTS.md):** Isolated empirical microarchitecture calibration experiments (`exp1`–`exp6`, 13.8M Monte Carlo trials, Zen 5 1 KB stride-aliasing discovery, and 64-core Threadripper CCD scaling).

---

## Engineering Highlights

- **Strict Per-TU Multi-ISA Isolation & Runtime CPUID / Auxval Dispatch (8 ISAs):**
  - `AVX-512+GFNI` (`-mavx512f -mavx512bw -mavx512vl -mavx512dq -mgfni -mvpclmulqdq`, 512-bit ZMM `vgf2p8mulb` / `vgf2p8affineqb` + AVX-512 FWHT),
  - Pure `AVX-512` (`-mavx512f -mavx512bw -mavx512vl -mavx512dq`, 512-bit `vpshufb` split-nibble LUTs + AVX-512 FWHT, **0** GFNI),
  - `AVX2+GFNI` (`-mavx2 -mgfni -mvpclmulqdq`, VEX-only, **0** EVEX/ZMM instructions),
  - Pure `AVX2` (`-mavx2 -mssse3 -mpclmul`, 256-bit `vpshufb` split-nibble LUTs, **0** GFNI/EVEX),
  - `AVX-128` (`-mavx -mssse3 -mpclmul`, 128-bit VEX `vpshufb`, **0** AVX2/YMM),
  - `SSSE3` (`-mssse3 -mpclmul`, legacy 128-bit XMM `pshufb`, **0** VEX/AVX),
  - `ARM64 NEON` (`vtbl1q_u8` 128-bit split-nibble LUTs on AArch64 / Apple Silicon),
  - Portable `Scalar` C++20 (baseline x86-64 / any C++20 target).
  - Baseline TUs contain **0** SIMD instructions; SIMD leaf TUs emit **0** weak COMDAT symbols (Release `-O3` and Debug `-O0`) and **0** register stack spills in hot inner loops.
  - 100% bit-exact cross-ISA parity (`Scalar == SSSE3 == AVX-128 == AVX2 == AVX2+GFNI == AVX-512 == AVX-512+GFNI` on x86-64; `Scalar == NEON` on ARM64) across all packet sizes and thread counts.
- **Zero-Allocation Hot Paths (`serval::Workspace`):** All encoder/decoder state, subproduct trees, FWHT buffers, and transform scratch carve deterministically from reusable 64-byte-aligned bump arenas (owned or `Workspace::from_external`) with scoped RAII rewinds and Zen 5 1 KB alias-free row strides (`alias_free_row_stride`).
- **64-Core CCD-Aware Parallelism (`serval::ThreadPool`):** Lightweight zero-dependency C++20 thread pool with physical-core affinity pinning (`AffinityPolicy::PhysicalFirst`) and empirically calibrated CCD footprint caps (`< 256 KiB -> 1T`, `256 KiB..16 MiB -> 1 CCD <= 8T`, `16..48 MiB -> 2–4 CCDs <= 32T`, `>= 48 MiB -> 4–8 CCDs` zero-barrier column slabs).

---

## Benchmark Summary

<!-- BENCHMARK_SUMMARY_TABLE -->

See **[BENCHMARKS.md](BENCHMARKS.md)** for full single-core, 8/32/64-core, horizon-independence, exact-MDS Monte Carlo, and competitor comparison tables, and **[bench/experiments/RESULTS.md](bench/experiments/RESULTS.md)** for the isolated empirical threshold studies.

---

## Quick Start (C++20)

### Mode 1: Exact-MDS Horizon-Free Block Fountain (`#include <serval.hpp>`)

```cpp
#include <serval.hpp>

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 100;   // Any 1 <= K <= 16,777,215 (T = 128, repairs out to coord 0xFFFFFFFF)
    const size_t S = 1409;    // Arbitrary payload size (odd or aligned)

    std::vector<uint8_t> src(K * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* row = src.data() + static_cast<size_t>(i) * S;
        for (size_t b = 0; b < S; ++b) row[b] = static_cast<uint8_t>((i * 131u) ^ (b * 17u));
        src_ptrs[i] = row;
    }

    // 1. Streaming online source encoding (zero hot-path heap allocations).
    serval::Workspace enc_ws(serval::FountainEncoder::required_workspace_bytes(K, S));
    serval::Workspace enc_scratch(serval::FountainEncoder::required_emit_scratch_bytes(K, S));
    serval::FountainEncoder encoder;
    if (encoder.reset(K, S, enc_ws) != serval::Status::Ok) return 1;
    for (uint32_t i = 0; i < K; ++i) {
        if (encoder.add_source_packet(i, src_ptrs[i]) != serval::Status::Ok) return 1;
    }
    if (encoder.finalize_source() != serval::Status::Ok) return 1;

    // 2. Emit repairs across Tier 1 (GF8), Tier 2 (GF16), and Tier 3 (GF32) lazily.
    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(S);
    serval::Workspace dec_ws(serval::FountainDecoder::required_workspace_bytes(K, S));
    serval::FountainDecoder decoder;
    if (decoder.reset(K, S, dec_ws) != serval::Status::Ok) return 1;

    // Keep 40 source packets + 60 mixed-tier repairs (exact K = 100 packets, 0% overhead!).
    for (uint32_t i = 0; i < K; ++i) {
        if ((i % 5u) < 2u) (void)decoder.add_packet(i, src_ptrs[i], S);
    }
    std::vector<uint8_t> rep(max_wire);
    const uint32_t starts[3] = {0u, 128u, 100000u};  // Tier 1, Tier 2, Tier 3
    for (uint32_t base : starts) {
        for (uint32_t j = 0; j < 20u; ++j) {
            size_t written = 0;
            (void)encoder.emit_repair(base + j, rep.data(), enc_scratch, &written);
            const uint32_t pid = serval::FountainEncoder::repair_packet_id(K, base + j);
            (void)decoder.add_packet(pid, rep.data(), written);
        }
    }

    // 3. Reconstruct all K source packets bit-for-bit.
    std::vector<uint8_t> out(K * S);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
    if (decoder.decode(out_ptrs.data()) != serval::Status::Ok) return 1;
    return (std::memcmp(src.data(), out.data(), K * S) == 0) ? 0 : 1;
}
```

### Mode 2: Zero-Delay Causal Sliding-Window Streaming FEC (`#include <serval/stream.hpp>`)

```cpp
#include <serval/stream.hpp>

#include <vector>

void on_recover(void* ctx, uint64_t seq, const uint8_t* data, size_t len) noexcept {
    (void)ctx; (void)seq; (void)data; (void)len;
    // Invoked immediately in causal order as soon as each erased packet is determined.
}

int main() {
    serval::StreamConfig cfg{};
    cfg.window_size = 256;
    cfg.packet_bytes = 1409;
    cfg.parity_field = serval::StreamParityField::GF16;  // 2 half-planes, keyed bijection

    serval::Workspace enc_ws(serval::StreamEncoder::required_workspace_bytes(cfg));
    serval::Workspace enc_scr(serval::StreamEncoder::required_scratch_bytes(cfg));
    serval::Workspace dec_ws(serval::StreamDecoder::required_workspace_bytes(cfg));
    serval::Workspace dec_scr(serval::StreamDecoder::required_scratch_bytes(cfg));

    serval::StreamEncoder enc;
    serval::StreamDecoder dec;
    if (enc.reset(cfg, enc_ws) != serval::Status::Ok) return 1;
    if (dec.reset(cfg, dec_ws, {&on_recover, nullptr}) != serval::Status::Ok) return 1;

    std::vector<uint8_t> pkt(cfg.packet_bytes, 0x42u);
    std::vector<uint8_t> rep(enc.repair_wire_bytes());
    serval::RepairHeader hdr{};

    for (uint64_t seq = 0; seq < 64; ++seq) {
        (void)enc.add_source_packet(seq, pkt.data());
        if (seq < 10 || seq >= 14) {  // Drop a 4-packet burst [10..13]
            (void)dec.add_source_packet(seq, pkt.data(), dec_scr);
        }
        if (seq >= 14 && seq < 18) {  // Emit 4 causal repairs -> immediate recovery!
            (void)enc.emit_repair(rep.data(), &hdr, enc_scr);
            (void)dec.add_repair_packet(hdr, rep.data(), rep.size(), dec_scr);
        }
    }
    return 0;
}
```

See [examples/fountain_example.cpp](examples/fountain_example.cpp), [examples/stream_example.cpp](examples/stream_example.cpp), and [examples/multithreaded_example.cpp](examples/multithreaded_example.cpp) for complete runnable programs.

---

## Building, Testing & Installing

Requires **CMake >= 3.22** and a **C++20** compiler (GCC 12+, Clang 15+, or MSVC 2022+).

```bash
# Configure and build core library, unit tests, examples, and native benchmark
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run full unit, algebraic theorem, and differential ISA fuzz test suite
ctest --test-dir build --output-on-failure

# Run examples
./build/fountain_example
./build/stream_example
./build/multithreaded_example

# Quick verified benchmark smoke (<10s) or full 64-core sweep
./build/bench_rateless --quick
./build/bench_rateless --full --csv-dir results
```

### Installing & Consuming via CMake or `pkg-config`

```bash
cmake --install build --prefix /usr/local
```

```cmake
# Downstream CMakeLists.txt
find_package(serval CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE serval::serval)
# (Legacy alias `find_package(cheetah_rateless CONFIG)` / `cheetah_rateless::cheetah_rateless` also supported.)
```

```bash
# Or via pkg-config
c++ -std=c++20 my_app.cpp $(pkg-config --cflags --libs serval)
```

### Reproducible Competitor Benchmark Harness (Optional)

Third-party competitor libraries (Wirehair, RaptorQ, Fecal, Siamese, CauchyCaterpillar, swif-codec) are strictly opt-in and isolated under `bench/competitors/` (cloned into gitignored build directories):

```bash
# Fetch opt-in third-party dependencies into build/deps/ and build all competitor harnesses
./bench/competitors/scripts/fetch_deps.sh build/deps
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSERVAL_BUILD_COMPETITORS=ON
cmake --build build -j
```

---

## Repository Layout

```text
include/
  serval.hpp                 # Primary Serval umbrella header (namespace serval)
  serval/*.hpp               # Modular Serval headers (types, workspace, tower, dispatch, thread_pool, fountain, stream)
  cheetah_rateless.hpp       # Compatibility alias umbrella header (namespace cheetah / cheetah_rateless)
  cheetah_rateless/*.hpp     # Public type, arena, tower, fountain, and stream APIs
src/
  workspace.cpp              # 64B-aligned bump arena (strict baseline ISA)
  cheetah_rateless_cpu.cpp   # Runtime CPUID ISA detection & override
  internal/core/             # Full 32-dim Artin-Schreier tower tables, FWHT (Scalar/AVX2/AVX-512), thresholds.hpp
  internal/kernels/          # 8-ISA compute kernels (Scalar, NEON, SSSE3, AVX-128, AVX2, AVX2+GFNI, AVX-512, AVX-512+GFNI)
  internal/poly/             # Novel-basis subproduct trees, Swap-Ratio locators (2^32 horizon), Regime C merge, Cauchy weights
  internal/fountain/         # Mode 1 FountainEncoder & FountainDecoder
  internal/stream/           # Mode 2 StreamEncoder & StreamDecoder
tests/                       # Unit tests, algebraic theorem suite, differential multi-ISA fuzzing
examples/                    # Mode 1, Mode 2, and 64-core ThreadPool runnable examples
bench/
  bench_rateless.cpp         # Native Serval benchmark suite (1/8/32/64-core, MC, Cauchy baseline)
  experiments/               # Exp 1-6 empirical threshold calibration & RESULTS.md
  competitors/               # Opt-in isolated competitor reproducibility harnesses
MATH.md                      # First-principles mathematical proofs & golden regression vectors
BENCHMARKS.md                # Full benchmark analysis & head-to-head results
```

---

## Credits & License

Serval builds directly on the finite-field tower and subfield-collapsed additive FFT architecture of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work by Reed & Solomon (1960), Bentley & Saxe (1980), Cantor (1989), Bostan–Lecerf–Schost (2003), Gao & Mateer (2010), Lin–Chung–Han (2014/2016), and Tang–Han–Chen (2026).

Licensed under the **BSD-3-Clause License** — see [License.md](License.md).
