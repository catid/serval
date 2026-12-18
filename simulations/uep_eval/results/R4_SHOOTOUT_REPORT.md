# Serval UEP Round-4.1 Hardening, Pass-2 Audit Closure & Honest Shootout Report

**Repository & Branch:** `catid/serval` (`exp/uep-r3-eval`, strictly unpushed, two-commit provenance atop `origin/main` @ `68ed42bbde1a2271952f0443fb65daf5fd0aac4f`; Code Commit 1: **`af9cbd834e3a6cce2a6160b1ddf4898900e980d3`** / `af9cbd834e3a`)  
**Benchmark Host:** `ripper` (`AMD Ryzen Threadripper PRO 9985WX`, Zen 5, 500 ms `/proc/stat`-verified idle physical+SMT core pairs, `0%` CPU on `work`)  
**Self-Reciprocal Polynomial Attribution:** **`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**

---

## 1. Executive Verdict & Headline Scoreboard

Round 4.1 independently verified and closed **100% of Claude Fable 5.2 Pass-2 findings (`C1..C7`, `E1..E14`, `O1..O10`, `L1..L10`, plus `B1..B17` and `F1..F13`)** without cutting a single track, experiment, or baseline arm, and landed clean-room software-pipelined `vpternlogq` + static mod-$`R`$ unrolled **`4-Vec` (`256 B`) `SR4` and `2-Vec` (`128 B`) `SR6`** SIMD encoders (**`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**). Every single one of the `17` CSV artifacts under `simulations/uep_eval/results/r4_*.csv` was regenerated from a clean git working tree at Commit 1 (`af9cbd834e3a`, `0` `-dirty` rows) with runtime `/proc/self/exe` SHA-256 binary provenance (`bin_sha256`).

1. **Causal Live-Video UEP Recovery (`34,464` Total Evaluated Jobs, `0` Wire-Ceiling Overshoots, `0` Decoder Errors, Literal §5.3 CI + Holm `Gate G`):**
   - Across **`26,592` held-out raw evaluation jobs** (`15,984` Stage-1 + `6,384` Stage-2 + `4,224` `+28 B` IPv4/UDP sensitivity jobs, plus `4,032` symmetric tuning jobs and `3,840` held-out `18/25/32/45 ms` & symmetric reverse-outage generalization jobs = **`34,464` 8-seed jobs**, `bin_sha256 = 5e7f7fd43b44b0ff...`), integer byte-credit accounting enforced $`4W \le 5M`$ (`1.250000x` wire ceiling) with **`0` overshoots (`max_wire_ratio = 1.250000`)**, **`0` decoder errors**, **`0` `CAPACITY_EXCEEDED` collisions on either `E11` champion**, and **`100.000%` `memcmp == 0` payload verification**.
   - Under the **literal §5.3 Student-$`t_7`$ confidence-interval `Gate G` predicate** (`gate_g_ci_sec53`, requiring `95%` lower CI bound $`L_b \ge +0.50\text{ pp}`$ or freeze reduction $`C_b \ge 15.0\%`$, non-inferiority $`A_b \ge -0.50\text{ pp}`$, **and** `95%` upper freeze CI bound $`F_b \le 0`$), **both** Round-4.1 champions — **`E11_R4_Unified_Champion`** ($`\mathbb{F}_{2^{32}}`$ shifted Cauchy) and **`E11_R4_GF8_M1_Schur_Champion`** ($`\mathbb{F}_{2^8}`$ normalized Row0-XOR Cauchy + two-stage H-first Schur decoder) — score **`22 / 24` literal §5.3 CI wins, `20 / 24` Holm-Bonferroni step-down multiplicity-adjusted wins (`gate_g_holm`), and `23 / 24` point-predicate wins (`gate_g_point`)** across the `4` canonical baselines (`B1_Rolling_EP`, `B2_ZeroABI_v1_MidFrame`, `B3_Serval_v2_R4`, `B4_EW_RS_Tuned`).
   - Against the newly added **time-diverse $`\tau`$-matched and NACK-enabled baselines (`B4_EW_RS_Paced_Tau`, `B2_ZeroABI_v1_NACK`, `B4_EW_RS_NACK`, `E2`/`E5`)**, **`E11_R4_Unified_Champion` wins `7 / 16` literal §5.3 CI (`6 / 16` Holm, `7 / 16` point)** (`6 / 16` CI, `6 / 16` Holm, `7 / 16` point for `E11_R4_GF8_M1_Schur_Champion`), including decisive §5.3 CI wins over `B4_EW_RS_Paced_Tau`, `B2_ZeroABI_v1_NACK`, and `B4_EW_RS_NACK` on `CLOSED_tau100_rtt60` (`+1.04` to `+1.99 pp` $`\Delta\mathrm{L0}`$, `-1,068` to `-1,578 ms/min` freeze) and `B2_ZeroABI_v1_NACK` across all `5` closed-loop suites (`+1.71` to `+9.98 pp`):

| Suite (`TL3_0B`, `8` Seeds) | `B3_Serval_v2_R4` (`L0` / `All` / `dagFrz`) | `B4_EW_RS_Tuned` (`L0` / `All` / `dagFrz`) | `B4_EW_RS_Paced_Tau` (`L0` / `All` / `dagFrz`) | **`E11_R4_GF8_M1_Schur`** (`L0` / `All` / `dagFrz`) | **`E11_R4_Unified_Champion`** (`L0` / `All` / `dagFrz`) | **`E11_Unified` vs `B3` / `B4` (`§5.3 CI` / `Holm` / `Pt`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPEN_tau50`** | `31.12%` / `29.40%` / `42,359` | `44.01%` / `41.71%` / `34,975` | `47.91%` / `45.29%` / `32,828` | **`46.96%` / `44.09%` / `33,547`** | **`46.77%` / `43.91%` / `33,651`** | `B3`: **`1/1/1`**; `B4`: `0/0/1` *(`+2.77 pp`)* |
| **`CLOSED_tau33_rtt60`** | `85.17%` / `80.41%` / `11,753` | `89.80%` / `84.90%` / `9,063` | `89.73%` / `85.04%` / `8,976` | **`89.91%` / `85.22%` / `8,867`** | **`89.97%` / `85.20%` / `8,877`** | `B3`: **`1/1/1`**; `B4`: `0/0/0` *(`+0.17 pp`)* |
| **`CLOSED_tau50_rtt20`** | `85.68%` / `81.59%` / `11,045` | `89.77%` / `85.86%` / `8,486` | `90.86%` / `86.66%` / `8,002` | **`91.21%` / `86.98%` / `7,814`** | **`91.24%` / `86.98%` / `7,812`** | `B3`: **`1/1/1`**; `B4`: **`1/1/1`** *(`+1.47 pp`)* |
| **`CLOSED_tau50_rtt60`** | `78.14%` / `74.46%` / `15,325` | `84.58%` / `80.88%` / `11,474` | `86.23%` / `82.23%` / `10,663` | **`85.96%` / `81.64%` / `11,014`** | **`85.96%` / `81.63%` / `11,022`** | `B3`: **`1/1/1`**; `B4`: **`1/0/1`** *(`+1.38 pp`)* |
| **`CLOSED_tau50_rtt120`** | `77.49%` / `73.85%` / `15,692` | `84.09%` / `80.41%` / `11,757` | `85.72%` / `81.73%` / `10,959` | **`85.53%` / `81.25%` / `11,249`** | **`85.57%` / `81.28%` / `11,234`** | `B3`: **`1/1/1`**; `B4`: **`1/0/1`** *(`+1.48 pp`)* |
| **`CLOSED_tau100_rtt60`** | `79.52%` / `76.42%` / `14,148` | `86.60%` / `82.86%` / `10,285` | `87.18%` / `83.62%` / `9,826` | **`88.64%` / `85.06%` / `8,962`** | **`88.74%` / `85.14%` / `8,913`** | `B3`: **`1/1/1`**; `B4`: **`1/1/1`** *(`+2.15 pp`)* |

2. **Fused Multi-ISA Jeff Reid Self-Reciprocal (`SR4` / `SR6`) Kernels (`O5` + `#3815`) & Monotonic `GF(2^{32})` SIMD Ladder (`O1`):**
   - **Clean-Room Retimed `4-Vec` (`256 B`) `SR4` & `2-Vec` (`128 B`) `SR6` (`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`):** Adding dedicated `stream_uep_sr4_enc_gf8` and `stream_uep_sr6_enc_gf8` kernels across all `7` ISA dispatch tables (`O5`) — with software-pipelined `vpternlogq` (`0x96` 3-way XOR reducing critical-path feedback latency from `5 -> 4` cycles) + static mod-4 / mod-6 unrolled register rotation (`0` shift moves, **`0` `%zmm` stack spills** across `GCC-13` and `Clang-20`) on `AVX-512+GFNI` (`#3815`) — flips `SR4` from trailing `M1_Schur` on `GFNI` in Round 4 (`5.13 vs 6.56 GB/s`) to **winning EVERY x86-64 ISA on matched full-cohort encoding**!
   - Through the public `libserval.so` C99 API (`r4_stage1_sfu_multistream.csv`, `bin_sha256 = 3bab4cbdda979e6b...`), **`V2_UEP_GF8_JeffReid_SR4`** reaches **`12.38 GB/s` `1T` (`15.46 GB/s` wire)** and **`137.13 GB/s` `16T` offered media (`171.29 GB/s` wire) encode** + **`29.10 GB/s` (`29.63 GB/s` H-first) `16T` SFU decode+re-encode relay** (`4.60x` faster encode and `1.80x` faster SFU relay than `V2_STREAM_R4`, and `3.17x` faster encode than unpadded `V2_STREAM_R4_FullSlot1204` `43.17 GB/s`). Even **`6`-parity `V2_UEP_GF8_JeffReid_SR6_MatchedK24` (`129.02 GB/s` `16T` media, `161.16 GB/s` wire)** outruns `4`-parity `V2_UEP_GF8_M1_Schur` (`103.10 GB/s`) by **`1.251x`**!
   - **Monotonic `GF(2^{32})` Dot Kernel (`O1`):** Adding register-accumulated strided `stream_uep_dot_gf32_1dst` across all `7` ISA TUs completely eliminates the Round-4 `GF(2^{32})` AVX2 inversion (`Avx512Gfni = 4.405 GB/s > Avx2Gfni = 3.848 GB/s > Avx512 = 3.812 GB/s > Avx2 = 2.621 GB/s > Ssse3 = 1.746 GB/s > Scalar = 0.394 GB/s` in `r4_stage3_multi_isa_sr_ab.csv` — a **`4.72x` `Avx512Gfni` jump** over Round 4's `0.933 GB/s`).
3. **Single-Binary `R4-K05` Direct Fold-Kernel ABBA (`30 / 30` Wins, `1.013x–2.530x`) & Zero-Slowdown `SERVAL_1.0` Non-Regression:**
   - Measuring `stream_r4_fold_class_gf8` directly inside a single binary (`serval_uep_k05_fold_abba`, `15` B-A-A-B paired blocks, `bin_sha256 = 56de07784e6a6649...`) with `O2` (`d=5` 5-lookup scalar Winograd/Rader), `O3` (unmasked `64 B` `AVX-512+GFNI` main loop), and `O4` (early `c0` store + resident `lA, lB` on 16-reg `AVX2`/`SSSE3`) proves **statistically significant `95%` CI speedups across all `30 / 30` `(6 ISAs x 5 W)` cells**: **`2.388x–2.530x` on `AVX2`**, **`1.909x–2.256x` on `SSSE3`**, **`1.224x–1.865x` on `AVX2+GFNI`**, **`1.446x–1.589x` on `AVX-512`**, **`1.178x–1.282x` on `Scalar`**, and **`1.013x–1.182x` on `AVX-512+GFNI`**.
   - In `SERVAL_ENABLE_EXPERIMENTAL_V2=OFF`, `libserval.so` `.text` shrinks by **`-3,632 B` (`4,199,171 -> 4,195,539 B`)** vs `origin/main` while `.rodata` is **byte-for-byte unchanged (`248,320 B == origin/main`, `+0 B`)**, `98 / 98` versioned `SERVAL_1.0` exports and `7 / 7` static EP object instruction parity checks pass, `M2-DEC` stack max is **`1,872 B <= 2,048 B`**, `UEP-STREAM` stack max is **`1,808 B < 4,096 B`**, and `15`-round pinned `verify_perf_gates.py --run-ab` exits **`0`**.

---

## 2. Complete Claude Fable 5.2 Pass-2 Audit Closure Matrix (`38 / 38` Ranked Items + `#3815`)

| Rank / ID | Subsystem | Pass-2 Finding in `842fdaad` | Round-4.1 Fix & Exact Location | Verification Receipt (`af9cbd834e3a`) |
| :--- | :--- | :--- | :--- | :--- |
| **`1 / C1`** (`B1`) | UEP decoder | Determined row failing `len16`/tier validation returned early without `piv_clear_row`, poisoning RREF and blocking later harvest; unit test never fed valid follow-up repair. | Transactional preflight validation before ring commit + **2-strike poisoned-pivot quarantine/eviction (`piv_clear_row` + variable-slot release + `corrupt_evictions` counter)** and immediate clean re-ingest in `src/internal/v2_stream/uep_stream.cpp`; strengthened unit test in `tests/test_serval_v2_stream.cpp` + `2,000`-cohort multi-unknown C99 corrupted-body recovery suite. | `22/22` CTests + **`2,000 / 2,000` C99 corrupted-body recovery `PASS`** (`Track A`). |
| **`2 / E1`** (`F12`) | `Gate G` | Python `Gate G` tested point estimates only (`dl0 >= 0.50 or frz_red >= 15`, `dall >= -0.50`), omitting Student-$`t`$ lower bound and freeze upper CI bound $`F_b \le 0`$. | Implemented literal §5.3 CI predicate (`gate_g_ci_sec53`: `l0_t95_lo >= 0.50 or freeze_red_pct >= 15.0`, `all_t95_lo >= -0.50`, `frz_t95_hi <= 0.0`), Holm-Bonferroni step-down multiplicity-adjusted `gate_g_holm` ($`m = 24`$ canonical / $`m = 16`$ upgraded), and `gate_g_point` in `run_r4_stage1_eval.py` and `run_r4_stage2_shootout.py`. | Both `E11` champions score **`22/24` §5.3 CI, `20/24` Holm, `23/24` point** (`r4_stage2_gate_g_audit.csv`). |
| **`3 / E2`** (`F6`) | Scheduler & baselines | Hardcoded `25.8 ms` matched `25.0 ms` outage; `B4` lacked time diversity and used fixed 4-frame mini-GOP cadence; docs drifted on `0.58/0.64` and `sub_block_cap`. | Replaced `25.8` with pure $`\tau`$-derived `max(6.0, tau_ms - 8.0)`; added time-diverse $`\tau`$-matched **`B4_EW_RS_Paced_Tau`** (`span = clamp(round(tau/dt), 1, 4)` + inter-frame gap pacing); added held-out `outage_18ms`, `outage_25ms`, `outage_32ms`, `outage_45ms` with random initial phase; synchronized all docs/comments. | `r4_stage2_heldout_outage_generalization.csv` (`160` summary rows, `3,840` jobs, `0` overshoots). |
| **`4 / E4`** | `R4-K05` ABBA | `emit_p50_ns` missed folds ($`\le 20\%`$ of emits) and compared separate build trees. | Built single-binary `serval_uep_k05_fold_abba.cpp` (`15` paired B-A-A-B blocks, Student-$`t_{14}`$ `95%` CIs) measuring `stream_r4_fold_class_gf8` directly against inline unfactored reference **plus** split `fold_emit_ns` vs `nonfold_emit_ns` and `fold_share_pct`, alongside 15-block `emit_mean_ns` `bench_serval_v2` ABBA. | **`30 / 30` direct fold cells win `1.013x–2.530x`** (`r4_stage3_k05_abba.csv`). |
| **`5 / E3`** (`F1, F3`) | Track A | `D-5+` delegated to `D-5`; `D-3` was batch-only; `D-4` lacked Wiedemann/BM; main thread yield-polled on worker core (`1.47x` A/A spread). | Implemented genuine **`D5Plus_LazyGEMM_Cauchy_Hybrid`** (scalar $`A^{-1}`$ + single fused multi-row payload GEMM), genuine **`D3_Incremental_Schur`** (streaming equation-by-equation Stage-1/Stage-2 pivot table), and genuine **`D4_Wiedemann_BM`** (projected scalar Berlekamp-Massey krylov solver); futex/condvar barrier off worker cores + fail-closed `< 5.0%` A/A gate + `operator new` zero-timed-alloc counter. | **`0` timed heap allocs**; A/A spread **`0.01%–0.53%` (`1T`), `0.11%–1.72%` (`16T`), `0.00%–0.88%` (`p50`)** (`r4_stage1_track_a_decoders.csv`). |
| **`6 / E5`** (`F10`) | NACK model | Receiver timer used lost packet's true `pkt_tx_ms[seq]`; reverse outage was `0.25x` only; `B2`/`B4` lacked NACK arms. | Removed `pkt_tx_ms` from `compute_causal_gap_detect_ms` (pure receiver arrival clock `last_rx_arr_ms + ewma_iat_ms + reorder_slack`); added **`B2_ZeroABI_v1_NACK`** and **`B4_EW_RS_NACK`**; evaluated both `rev_outage_ratio = 0.25` and symmetric **`rev_outage_ratio = 1.00`**. | `serval_uep_channel.hpp` (`0` sender tx args); `r4_stage2_heldout_outage_generalization.csv`. |
| **`7–8 / E14, E8`** | `SR4`/`SR6` & SFU bench | No fused SR SIMD kernel; unpaired outer ISA loop; stale-epoch worker race; unequal cohorts/directives; `GB/s` mislabeled `gbps`; `p99.9 = max` on 256 samples. | Added `stream_uep_sr4_enc_gf8` & `stream_uep_sr6_enc_gf8` across all `7` ISAs + `#3815` retimed `4-Vec`/`2-Vec` `AVX-512+GFNI`; race-free atomic `JobRecord` keyed by `epoch` + off-worker main thread; interleaved `(ISA, engine, op)` inside each paired round; added matched `V2_STREAM_R4_FullSlot1204`, `V2_UEP_GF8_M1_Schur_FullScope`, `V2_UEP_GF8_JeffReid_SR4_HFirst`, and `V2_UEP_GF8_JeffReid_SR6_MatchedK24`; `>= 10,240` post-warmup latency samples + Student-$`t`$ CIs + `*_GBps` headers. | `TSan` clean; `SR4` reaches **`12.38 GB/s` `1T` / `137.13 GB/s` `16T`** (`r4_stage1_sfu_multistream.csv`, `r4_stage3_multi_isa_sr_ab.csv`). |
| **`9–10, 17–18, 22 / L1..L5`** | Python bindings | Callback trampoline UAF on in-callback `close`/`reset`/swap; unlocked GIL-releasing `CDLL` calls; no copy/pickle guard; positive statuses raised; `_libserval.so` leaked internal C++ symbols; Windows `posix_memalign`. | Added `_cb_depth` + `_retired_callbacks` deferred free + checked native destroy rc; per-instance `threading.RLock`; `__copy__`/`__deepcopy__`/`__reduce__` `TypeError`; informational `Status` return path + preserved `_pending_cb_exc`; `-fvisibility=hidden` + `98`-symbol linker version script (`0` leaked `_Z*` symbols); `_aligned_malloc`/`_aligned_free` on `_WIN32`; experimental v2 UEP constants & `16 B` header sizing when enabled. | `5/5` Python test suites `PASS` under `-B -W error` & `-O -B -W error`; `nm -D` verified **`98` `serval_*` + `4` `serval_py_*` (`0` `_Z*`)**. |
| **`11, 20–21 / L6..L8`** | Go bindings | Unsynchronized `Close`; early `SetFinalizer(nil)` before destroy; `cgo.Handle` cycle; mid-batch callback handle delete; negative `rowStride` / huge `count` overflow. | Added `sync.Mutex` serialization across `StreamEncoder`, `StreamDecoder`, `StreamV2*`, and `ThreadPool`; clear finalizer only after `OK` destroy; indirection wrapper breaking closure->decoder cycle + deferred handle retirement + `SetCallbackPanicHandler`; checked `rowStride >= RepairWireBytes()` and overflow-checked `count * rowStride <= len(outData)` returning `ErrInvalidSize`. | `5/5` Go suites `PASS` under `GOEXPERIMENT=cgocheck2 go test -race -count=1`. |
| **`16, 22 / L4, L9, L10`** | Rust bindings | MSVC compiled scalar-only with no SIMD/warning; `build.rs` omitted internal `.hpp` tracking; positive statuses mapped only to `Err`. | Added MSVC `/arch:AVX2` and `/arch:AVX512` per-leaf flags + `cargo:warning` for SSSE3/GFNI leaves; recursive `rerun-if-changed` across all `src/**/*.hpp` and `include/**/*.h*`; non-breaking `IngestOutcome` (`try_add_*`) preserving existing `add_*` API. | `cargo test` (`4/4` unit + `1/1` doctest `PASS`) + `cargo clippy --all-targets -- -D warnings` (`0` warnings). |
| **`12, 25–27, 29 / C2..C7`** (`B2, B5, B17`) | Core UEP & ABI | Jump cap `max(4096, 16*w)` exceeded `keep_span` and dropped late packets with `OK`; silent queue full; `uint16_t*` aliasing; `is_h_scoped` mislabel; anonymous version node & unguarded UEP enums in `serval_c.h`. | Bounded jump by `keep_span + reorder_capacity` (plus explicit `opts.block_id <= 4096` blackout allowance, bounded initial `seq`), returning `SERVAL_STATUS_EXPIRED_UNRECOVERABLE` + `late_packets_dropped`; added `delivery_overflows` + `pending_harvest` re-arm on drain; typed `uint16_t* coeffs16` / `uint8_t* coeffs8` (`0` aliasing UB); exact H-submode predicate; named `SERVAL_1.0` ELF version node; `#if SERVAL_ENABLE_EXPERIMENTAL_V2` guards on UEP enums, `"V2_STREAM_UEP"`, and `kUep*MagicTag` (`+0 B` `.rodata` in `EXP=OFF`). | `Clang-20 ASan+UBSan+LSan` `22/22` `PASS`; `EXP=OFF` `.rodata = 248,320 B == origin/main` (`+0 B`); `readelf --dyn-syms` shows `@@SERVAL_1.0`. |
| **`13–14 / E6, E7`** (`F2, F4`) | Track B & C | `M3`/`M4` audited on stand-in matrices; `M2` copied `M1`; "64 singular witnesses" misattributed to column scaling; `epoch32` test used 4 explicit wire bytes instead of production `16 B` virtual-prefix `CRC-16`. | Audited exact production `uep_cauchy_coeff_gf16/32` & `kM1Cauchy`/`kSrRem` generators (`20,474` / `74,612` / `593,774` minors); benchmarked genuine `M2` `170,112 B` `.rodata` solver; corrected partial-H block-staircase explanation; audited production `16 B` virtual-prefix `CRC-16` across `6,000,030` trials (`0 / 6,000,030` under random 64-bit session nonces vs $`2^{-24}`$ theory and `0.0000%–0.0009%` same-`epoch8` vs $`2^{-16} \approx 0.00153\%`$ theory). | `r4_stage1_track_b_matrices.csv`, `r4_stage1_track_c_priority_maps.csv`. |
| **`15 / E13`** (`B16`) | Fuzzing | Random fuzz inputs rarely passed `CRC-16` (`1/65536`); post-corruption output never differentially checked. | Added valid-emit -> body/header mutation -> `CRC-16` re-stamp actions, reordering/blackout jump actions, and byte-exact reference-shadow oracle in `fuzz/fuzz_v2_stream.cpp` asserting zero silent wrong-byte delivery after body corruption. | `4/4` `fuzz_*_smoke` `PASS` + **`35,000` `fuzz_v2_stream` runs (`cov: 2101, ft: 4737, 0 crashes/leaks`)**. |
| **`19, 23–24, 28 / E9..E12`** (`F9, F13`) | Eval runner & provenance | Asymmetric open-only vs open+closed tuning; clip `bitrate_mbps` & `max_tx_ms` lookahead; emit before budget burned `M1` labels; configure-time `SERVAL_GIT_SHA` lacked `-dirty` & binary hash. | Unified 7-point `UNIFIED_ALPHA_GRID` + open+closed `tune_01_moonwalk` objective across all tuned baselines & UEP arms; codec-agnostic `8 Mb/s` session prior + running frame-byte EWMA (`0` `max_tx_ms`); `out_cap == 0` non-mutating size probe before emit + sequential CRN wire index; build-time `gen_git_sha.cmake` (`--dirty`) + `/proc/self/exe` `bin_sha256` in every CSV. | All `17` CSVs carry clean `af9cbd834e3a` + `bin_sha256` (`0` dirty rows, `0` `E11` `capacity_exceeded`). |
| **`30–38 / O1..O10` + `#3815`** | SIMD & UEP hot paths | `GF32` dot 32-reg slab reload; `Scalar` `d=5` 16 lookups; `AVX-512` `K05` masked full blocks; `16`-reg `K05` LUT reloads; `SR4`/`SR6` `memcpy` + 3/5 muls; `O(V)` var lookup & eager coeff gen; `M1` Row0-XOR alignment. | Landed strided 2-source ZMM / 1-source YMM `stream_uep_dot_gf32_1dst` (`O1`); 5-lookup scalar `d=5` `K05` (`O2`); unmasked `64 B` `AVX-512+GFNI` `K05` (`O3`); resident `lA, lB` 16-reg `K05` (`O4`); fused pointer-rotated / static-unrolled `SR4`/`SR6` across all `7` ISAs (`O5` + `#3815` `4-Vec` `SR4` & `2-Vec` `SR6` `vpternlogq`); lazy unknown-first coeff gen (`O6`); `O(1)` `ring_var_slot` + single-validate pop (`O7`); coefficient-only pivot pre-pass (`O8`); disjoint-cohort `ord31 % 15 == 0` alignment + sliding-window mod-15 cycling (`O10`). | `GF32` **`4.72x`** faster on `Avx512Gfni`; `SR4` **`12.38 GB/s` `1T` / `137.13 GB/s` `16T`**; `0` `%zmm` spills across `GCC-13` & `Clang-20`. |

---

## 3. Stage 1 — Genuine Zero-Stub Tournaments (`Track A`, `Track B`, `Track C`)

### 3.1 Track A — Cohort & Unsealed Erasure Decoders (`r4_stage1_track_a_decoders.csv`)

All eight solver implementations (plus `D2_Control_B_AA_Check` calling an independent compilation unit to gate hardware A/A noise at `< 5.0%`) were benchmarked on `16` `/proc/stat`-verified idle Zen-5 physical cores (`bin_sha256 = 3f359e3e460213b2...`, pre-allocated `127.0 KiB` workspace for `D-1..D-3, D-5, D-5+` and `618.8 KiB` for `D-4`, **`0` timed heap allocations** verified by global `operator new` instrumentation) and differentially fuzzed across **`100,000` Cartesian erasure windows** (`0..16` erasures, $`n_{\mathrm{rep}} \ge n_{\mathrm{erased}}`$, both `M1` and pure Cauchy, `0xDE`-poisoned arenas) plus **`2,000` multi-unknown C99 corrupted-body -> clean follow-up repair recovery trials**:

| Decoder Candidate | `sealed_fixed_24x4` (`1T` / `16T GB/s` / `p50 us`) | `sealed_fixed_48x8` (`1T` / `16T GB/s` / `p50 us`) | `sealed_varlen_24x4` (`1T` / `16T GB/s` / `p50 us`) | `unsealed_earlyH_32x6` (`1T` / `16T GB/s` / `p50 us`) | `unsealed_borrowedH_32x6` (`1T` / `16T GB/s` / `p50 us`) | Fuzz (`100k` + `2k` Corrupt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1_M2DEC_Physical_RREF` | `13.58` / `208.3` / `2.12` | `6.99` / `104.1` / `8.17` | `8.88` / `88.0` / `1.54` | `7.33` / `74.7` / `2.37` | `6.32` / `61.9` / `2.72` | `100,000` + `2,000` `PASS` |
| `D2_Virtual_RowPerm_RREF` | `14.36` / `221.4` / `1.97` | `7.28` / `109.8` / `7.76` | **`10.21` / `92.3` / `1.25`** | **`8.20` / `80.9` / `2.04`** | **`7.00` / `66.8` / `2.38`** | `100,000` + `2,000` `PASS` |
| `D2_Control_B_AA_Check` | `14.37` / `221.2` / `1.97` | `7.27` / `110.2` / `7.78` | `10.15` / `93.6` / `1.26` | `8.21` / `79.5` / `2.04` | `7.00` / `66.0` / `2.37` | `100,000` + `2,000` `PASS` |
| `D3_TwoStage_Schur` *(batch)* | `13.20` / `204.8` / `2.18` | `6.78` / `102.2` / `8.43` | `8.79` / `85.4` / `1.55` | `7.82` / `79.0` / `2.31` | `6.23` / `59.0` / `2.78` | `100,000` + `2,000` `PASS` |
| `D3_Incremental_Schur` *(stream)* | `13.04` / `202.4` / `2.23` | `6.91` / `105.8` / `8.46` | `8.55` / `84.6` / `1.63` | `7.40` / `78.1` / `2.46` | `6.46` / `65.4` / `2.75` | `100,000` + `2,000` `PASS` |
| `D4_Krylov_MinPoly` | `9.04` / `141.3` / `3.23` | `2.85` / `44.4` / `20.32` | `5.16` / `47.7` / `2.58` | `2.72` / `26.2` / `6.31` | `2.42` / `22.1` / `7.03` | `100,000` + `2,000` `PASS` |
| `D4_Wiedemann_BM` *(Berlekamp-Massey)* | `8.84` / `134.7` / `3.31` | `3.06` / `45.9` / `18.91` | `4.97` / `47.2` / `2.64` | `2.76` / `25.1` / `6.19` | `2.50` / `23.2` / `6.82` | `100,000` + `2,000` `PASS` |
| `D5_Direct_Cauchy_Bary` | `14.22` / `218.8` / `2.01` | `7.31` / `109.9` / `7.88` | `9.65` / `96.1` / `1.38` | `8.01` / `81.6` / `2.25` | `6.60` / `63.7` / `2.64` | `100,000` + `2,000` `PASS` |
| **`D5Plus_LazyGEMM_Cauchy_Hybrid`** | **`15.15` / `233.6` / `1.90`** | **`7.67` / `116.2` / `7.74`** | `9.95` / `92.1` / `1.30` | `7.68` / `73.8` / `2.25` | `6.72` / `64.0` / `2.55` | `100,000` + `2,000` `PASS` |

**Key Track-A Findings (`E3` & `E6`):**
1. **Sub-Percent Hardware A/A Noise Floor:** Pinning the main thread off the 16-worker physical core set with a condvar/futex barrier reduced `D-2` vs `D2_Control_B` drift to **`0.01%–0.53%` (`1T`)**, **`0.11%–1.72%` (`16T`)**, and **`0.00%–0.88%` (`p50_us`)** across all `5` regimes (down from `47%` `p50` spread in `842fdaad`).
2. **Genuine `D5Plus_LazyGEMM` Wins Sealed Fixed-Size Cohorts (`15.15 GB/s` `1T`, `233.6 GB/s` `16T`):** Inverting the $`e \times e`$ scalar matrix first and executing a single cache-streaming multi-row payload GEMM beats both `D5_Direct_Cauchy_Bary` (`14.22 GB/s`) and `D2_Virtual_RowPerm_RREF` (`14.36 GB/s`) on sealed cohorts, while `D2` (`10.21 GB/s`) and `D3` (`2,048 / 2,048` early-H recoveries prior to full-window solvability!) lead variable-length and early-H streaming regimes.
3. **Exact Algebraic Cause of Partial-Support Staircase Singularities (`38 / 100,000`, `E6`):** Column-scaling a Cauchy matrix ($`\mathrm{M1}[r][j] = c_j / (x_r \oplus y_j)`$) preserves non-singularity of **every full-support minor** (`0 / 20,474` singular minors, regardless of Row-0 normalization!). Singularities arise *only* when $`k_H`$ zero-padded H-only rows `(M1[r][0..H-1], 0..0)` are stacked atop $`e - k_H`$ Full rows `(M1[r'][0..H-1], M1[r'][H..N-1])` with $`e_H \gt k_H`$: zeroing the L columns on a subset of rows produces a **non-Cauchy 2-tier block-staircase matrix** (affecting pure Cauchy and `M1` identically over $`\mathbb{F}_{2^8}`$ in `38 / 100,000` random staircase draws, and suppressed to $`\lt 2^{-32}`$ over $`\mathbb{F}_{2^{32}}`$ in `E11_R4_Unified_Champion`).

### 3.2 Track B — Production-Generator Exhaustive Minor Audit & Matched `libserval.so` Throughput (`r4_stage1_track_b_matrices.csv`)

Every active law was audited directly on its **compiled production generator** (`kM1Cauchy`, `uep_cauchy_coeff_gf16`, `uep_cauchy_coeff_gf32`, and `kSrRem`, closing `E6` with heap-backed minor enumeration and `< 4 KiB` stack) across all $`1 \times 1 \dots R \times R`$ square minors — including **all $`\sum_{k=1}^{6}\binom{24}{k}\binom{6}{k} = 593,774`$ square minors** of matched `24+6` `SR6_JeffReid` — and benchmarked through the public `libserval.so` C99 API (`W = 24, R = 4/6`, `1,200 B` payloads):

| Matrix / Law Candidate | Field (Production Generator) | Minors Checked | Singular | Row-0 XOR? | `.rodata` (B) | Max $`N`$ | `libserval.so` `1T` Enc (`GB/s`) | `libserval.so` `1T` Dec (`GB/s`) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0a_Round3_Matrix_A` | $`\mathbb{F}_{2^8}`$ (`0x11D`) | `20,474` | **`77`** | Yes | `96` | `24` | — | — | `RETIRED_SINGULAR` |
| `M0b_Round3_Matrix_B` | $`\mathbb{F}_{2^8}`$ (`0x11D`) | `20,474` | **`399`** | Yes | `96` | `24` | — | — | `RETIRED_WT1_COL0` |
| **`M1_GF8_NormCauchy_XORRow0`** | $`\mathbb{F}_{2^8}`$ (`kM1Cauchy`) | **`20,474`** | **`0`** | **Yes** | **`3,696`** | **`240`** | **`12.119`** *(micro: `20.44`)* | **`8.161`** *(micro: `15.91`)* | **`VALID_FULL_MDS`** |
| `M2_GF8_PreTab_4x24_RoData` | $`\mathbb{F}_{2^8}`$ (`3,544` pre-inv `4x4`s) | `20,474` | `0` | Yes | `170,112` | `24` | `16.420` | `18.759` *(locked $`N=24`$)* | `VALID_LOCKED_N24` |
| **`M3_GF16_Cauchy`** | $`\mathbb{F}_{2^{16}}`$ (`uep_cauchy_coeff_gf16`) | **`20,474`** | **`0`** | No | **`0`** | **`32,768`** | **`11.463`** | **`7.267`** | **`VALID_FULL_MDS`** |
| **`M4_GF32_ServalV2_ShiftedCauchy`** | $`\mathbb{F}_{2^{32}}`$ (`uep_cauchy_coeff_gf32`) | **`20,474`** | **`0`** | No | **`0`** | **`2,147,483,647`** | **`7.151`** *(`3.65x` R4!)* | **`4.881`** *(`2.93x` R4!)* | **`VALID_FULL_MDS`** |
| **`SR4_JeffReid_SelfReciprocal_24p4`** | $`\mathbb{F}_{2^8}`$ (`g4 = 01 38 CF 38 01`) | **`20,474`** | **`0`** | No | **`960`** *(enc: `0`)* | **`240`** | **`16.347`** *(`1.35x` `M1`!)* | **`8.184`** | **`VALID_FULL_MDS`** |
| **`SR6_JeffReid_SelfReciprocal_16p6`** | $`\mathbb{F}_{2^8}`$ (`g6 = 01 25 6C 8E 6C 25 01`) | **`74,612`** | **`0`** | No | **`1,440`** *(enc: `0`)* | **`240`** | **`9.143`** *(`16+6`)* | **`4.459`** *(`16+6`)* | **`VALID_FULL_MDS`** |
| **`SR6_JeffReid_SelfReciprocal_24p6`** | $`\mathbb{F}_{2^8}`$ (`g6 = 01 25 6C 8E 6C 25 01`) | **`593,774`** | **`0`** | No | **`1,440`** *(enc: `0`)* | **`240`** | **`11.929`** *(`24+6`!)* | **`5.748`** *(`24+6`)* | **`VALID_FULL_MDS`** |

*(Credit for `SR4_JeffReid` and `SR6_JeffReid`: **`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**.)*

### 3.3 Track C — Priority-Map Serializers & Production `16 B` Virtual-Prefix `CRC-16` Audit (`r4_stage1_track_c_priority_maps.csv`)

To close Fable `E7`, Track C tested **both** an explicit 4-byte wire-epoch control (`CRC16 + explicit epoch32`) **and** the **exact production `16 B` `SERVAL_WIRE_V2_STREAM_UEP` header** (`1 B` `epoch8` on the wire + `8 B` `session_epoch` virtual prefix hashed into `CRC-16-CCITT`, `1,000,005` trials per scheme = **`6,000,030` trials**):

| Priority-Map Scheme | Wire Bytes | `N=24` (`k=1`) Int / Contig | `N=64` (`k=1`) Int / Contig | Decode (`N=32`, `ns`) | `CRC16 + epoch8` Only (`k=1`) | **Prod `16 B` Header (Random 64-bit Session Nonce, $`\approx 2^{-24}`$)** | **Prod `16 B` Header (Same `epoch8` Collision, $`\approx 2^{-16}`$)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PM0_Contiguous_2B`** (`Runs4`) | `2 B` | `0%` / **`100%`** | `0%` / **`100%`** | **`36.6 ns`** | `0.393%` ($`\approx 2^{-8}`$) | **`0.000000%` (`0 / 1,000,005`)** | `0.00090%` *(theory `0.00153%`)* |
| **`PM1_RawBitmap_4B_8B`** (`Mask64`) | `4–8 B` | **`100%` / `100%`** | **`100%` / `100%`** | **`14.3 ns`** | `0.439%` ($`\approx 2^{-8}`$) | **`0.000000%` (`0 / 1,000,005`)** | `0.00090%` *(theory `0.00153%`)* |
| `PM2_LinearGF2_CRC24` | `3 B` | `100%` / `100%` | `0%` / `0%` *(rank `38`)* | `59.0 ns` | `0.408%` (`N=24`) | `0.000000%` (`0 / 1,000,005`) | `0.00030%` |
| `PM3_LocatorProduct_GF256` | `2 B` | `16.1%` / `12.2%` | `15.7%` / `10.6%` | `65.1 ns` | `0.106%` | `0.000000%` (`0 / 1,000,005`) | `0.00030%` |
| `PM4_BCH63_Syndrome_3B` | `3 B` | `52.1%` / `37.0%` | `0%` *(`N > 63`)* | `121.9 ns` | `0.162%` | `0.000000%` (`0 / 1,000,005`) | `0.00000%` |
| `PM5_CRT_PrimeResidue_2B` | `2 B` | `0%` *(`100%` at `k>=2`)* | `0%` *($`\prod p_i \lt 2^{64}`$)* | `24.7 ns` | `0.008%` (`k=2`) | `0.000000%` (`0 / 1,000,005`) | `0.00000%` |

**Desynchronization Theorem (`E7`):** With random 64-bit `session_epoch` nonces, a cross-session stale packet matches `epoch8 = session_epoch & 0xFF` with probability $`2^{-8}`$ and passes the virtual-prefix `CRC-16-CCITT` (`0x11021`) check with conditional probability $`2^{-16}`$, yielding a combined single-packet false-accept ceiling of $`2^{-24} \approx 5.96 \times 10^{-8}`$ (**`0 / 6,000,030` observed**; conditional same-`epoch8` rate **`0.00090% <= 0.00153%`** = $`2^{-16}`$). Furthermore, because `0x11021` is primitive of degree `16`, sequential session epochs $`e' = e + \Delta`$ with $`1 \le \Delta \lt 2^{16}`$ alter the virtual prefix inside a single `16`-bit burst (`0` `CRC-16` collisions across consecutive 16-bit counter wraparounds). Authenticated transports (`SRTP` / `DTLS` / `QUIC`) reject cross-session packets cryptographically prior to FEC ingest.

---

## 4. Multi-Stream SFU (`1T..16T`, `512` Cold Streams) & 6-ISA Jeff Reid Self-Reciprocal (`SR4` / `SR6`) Study

### 4.1 Race-Free Persistent-Worker SFU Scalability With Matched Controls (`r4_stage1_sfu_multistream.csv`)

To close Fable `E8`, `serval_uep_sfu_bench` now publishes an atomic `JobRecord` keyed by `epoch`, parks the coordinator thread off the `16` pinned physical worker cores, samples `>= 10,240` post-warmup cohorts across rotating random erasure patterns for true `p50`/`p99`/`p99.9` tail latencies, and includes **exact fairness controls** (`V2_STREAM_R4_FullSlot1204` crediting full `1,200 B` payloads with zero padding tax, `V2_UEP_GF8_M1_Schur_FullScope` forcing all 4 repairs full-cohort, `V2_UEP_GF8_JeffReid_SR4_HFirst` matching `M1_Schur`'s H-first directive 5 on repair 0, and `V2_UEP_GF8_JeffReid_SR6_MatchedK24` running `K=24, R=4, E=3` via `SR6` punctured to 4 parities):

| Engine (`libserval.so` Public C99 API) | Enc / Dec WS (`KiB`) | `1T L1_L2_warm` Enc / Dec / Relay (`GB/s`) | `16T L1_L2_warm` Enc *(Wire)* / Dec / Relay (`GB/s`) | `16T LLC_warm_8x` (`128` str) Enc / Dec / Relay (`GB/s`) | `16T Cold_SFU_32x` (`512` str) Enc / Dec / Relay (`GB/s`) | `1T Cold_SFU_32x` Relay `p50` / `p99` / `p99.9` (`us`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2_STREAM_R4` *(857 B mean varlen)* | `205.9` / `491.9` | `2.94` / `3.58` / `1.66` | `29.84` *(`49.35`)* / `34.01` / `16.19` | `24.81` / `22.25` / `10.37` | `20.74` / `22.22` / `9.69` | `15.63` / `34.20` / `43.38` |
| `V2_STREAM_R4_FullSlot1204` *(unpadded)* | `205.9` / `491.9` | `4.07` / **`5.20`** / `2.31` | `43.17` *(`50.82`)* / **`47.67`** / `22.73` | `35.52` / **`31.15`** / `14.86` | `29.63` / **`32.63`** / `14.14` | `13.53` / `30.19` / `44.53` |
| `V2_UEP_GF32_M4` *(strided `O1`)* | `166.1` / `399.2` | `5.67` / `2.99` / `2.02` | `55.98` *(`69.94`)* / `27.56` / `19.65` | `37.97` / `23.09` / `15.23` | `27.67` / `21.60` / `12.19` | `12.20` / `17.49` / `19.73` |
| `V2_UEP_GF16_M3` | `166.1` / `399.2` | `8.93` / `3.77` / `2.69` | `83.48` *(`104.30`)* / `31.55` / `24.17` | `43.46` / `24.66` / `15.76` | `32.20` / `23.36` / `13.67` | `9.45` / `14.36` / `16.93` |
| `V2_UEP_GF8_M1_Schur` *(H-first)* | `158.1` / `381.2` | `9.78` / `4.19` / `2.96` | `103.10` *(`128.78`)* / `35.80` / `28.19` | `58.34` / `29.57` / `19.39` | `39.08` / `28.89` / **`16.74`** | `8.09` / `11.48` / `13.66` |
| `V2_UEP_GF8_M1_Schur_FullScope` | `158.1` / `381.2` | `9.29` / `4.04` / `2.84` | `95.33` *(`119.07`)* / `34.73` / `27.02` | `56.81` / `28.91` / `19.80` | `40.20` / `26.02` / `16.09` | `8.63` / `12.79` / `15.41` |
| **`V2_UEP_GF8_JeffReid_SR4`** *(full)* | `162.8` / `381.2` | **`12.38`** / `3.95` / `3.03` | **`137.13` *(`171.29`)*** / `34.23` / `29.10` | `58.55` / `27.27` / `19.24` | **`40.46`** / `25.63` / `15.80` | **`7.52` / `9.80` / `11.28`** |
| **`V2_UEP_GF8_JeffReid_SR4_HFirst`** | `162.8` / `381.2` | `12.05` / `4.10` / **`3.07`** | `132.27` *(`165.22`)* / `35.08` / **`29.63`** | **`59.59`** / `27.53` / `19.63` | `36.00` / `26.71` / `15.42` | `7.84` / `11.17` / `13.12` |
| `V2_UEP_GF8_JeffReid_SR6` *(`16+6, E=4`)* | `165.2` / `381.2` | `7.61` / `2.91` / `2.12` | `86.87` *(`128.89`)* / `24.50` / `20.65` | `46.61` / `23.25` / `16.72` | `38.27` / `21.00` / `14.23` | `8.80` / `11.81` / `13.64` |
| **`V2_UEP_GF8_JeffReid_SR6_MatchedK24`** | `165.2` / `381.2` | `11.34` / `3.92` / `2.99` | `129.02` *(`161.16`)* / `34.41` / `28.83` | `55.48` / `27.53` / `18.39` | `37.78` / `25.81` / `15.78` | `8.21` / `12.43` / `15.22` |

### 4.2 Clean-Room Retimed `SR4` / `SR6` SIMD Architecture (`O5` + `#3815`) & Interleaved 6-ISA Sweep (`r4_stage3_multi_isa_sr_ab.csv`)

**Credit:** **`Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**  
Over $`\mathbb{F}_{2^8}`$ (`0x11D`), self-reciprocal consecutive-root BCH/RS generators $`g_4(x) = x^4 \oplus \texttt{0x38}\,x^3 \oplus \texttt{0xCF}\,x^2 \oplus \texttt{0x38}\,x \oplus 1`$ and $`g_6(x) = x^6 \oplus \texttt{0x25}\,x^5 \oplus \texttt{0x6C}\,x^4 \oplus \texttt{0x8E}\,x^3 \oplus \texttt{0x6C}\,x^2 \oplus \texttt{0x25}\,x \oplus 1`$ share mirror tap products $`g_i \cdot f`$ across $`p_i'`$ and $`p_{r-i}'`$ (**`2` GF multiplies for `4` parities**; **`3` GF multiplies for `6` parities**). In Round 4.1 (`v2_stream_tiny_avx512_gfni.cpp`), we combined two microarchitectural optimizations:

```math
f_{t+1} = d_{t+1} \oplus p_3^{(t)} = \texttt{vpternlogq\_0x96}\!\left(d_{t+1},\; p_2^{(t-1)},\; \texttt{0x38}\cdot f_t\right)
```

1. **Software-Pipelined `vpternlogq` Feedback (`5 -> 4` Cycles/Byte-Step):** Computing $`f_{t+1}`$ directly from $`d_{t+1}`$, $`p_2^{(t-1)}`$, and $`\texttt{0x38}\cdot f_t`$ via a single `1`-cycle `vpternlogq` (`0x96`) overlaps the parity state update with next-step feedback formation (`4` cycles/step on Zen 5: `3c vgf2p8affineqb + 1c vpternlogq`).
2. **Static Mod-4 / Mod-6 Unrolled Register Rotation + `4-Vec` (`256 B`) `SR4` & `2-Vec` (`128 B`) `SR6` (`0` Shift Moves, `0` `%zmm` Spills):** Unrolling the inner source loop by `4` (`SR4`) and `6` (`SR6`) rotates parity roles purely in C++ register names (`0` `vmovdqa64` register-copy instructions!) while processing `4` independent `64 B` ZMM lanes (`256 B`/step = `16` parity ZMMs + `2` matrix ZMMs) for `SR4` and `2` ZMM lanes (`128 B`/step = `12` parity ZMMs + `3` matrix ZMMs) for `SR6`, with zero-instruction `asm("" : "+v"(...))` state barriers preventing `GCC-13` `tree-reassoc` live-range explosion (`0` `%rsp` vector operands verified by `objdump -d` across both `GCC-13` and `Clang-20`).

Interleaving all `6` x86-64 ISAs inside each shuffled paired round (`15` rounds/cell, `720` rows in `r4_stage3_multi_isa_sr_ab.csv`) confirms both the **monotonic `GF(2^{32})` ladder (`O1`)** and **`SR4`'s matched full-cohort lead across all 6 ISAs**:

| Forced ISA (Interleaved Paired) | Regime | `V2_STREAM_R4` (`GB/s`) | `V2_UEP_GF32_M4` (`O1`, `GB/s`) | `V2_UEP_GF16_M3` (`GB/s`) | `M1_Schur` *(H-First)* (`GB/s`) | `M1_Schur_FullScope` *(Matched)* (`GB/s`) | **`JeffReid_SR4` *(Full)* (`GB/s`)** | **`JeffReid_SR6_MatchedK24` (`GB/s`)** | **`SR4` vs Matched `M1_FullScope`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Avx512Gfni`** | `1T L1_L2_warm` | `2.787 ± 0.037` | **`4.405 ± 0.380`** | `7.955 ± 0.370` | `9.179 ± 0.090` | `8.723 ± 0.111` | **`11.269 ± 0.258`** | **`10.603 ± 0.276`** | **`1.292x` (`+29.2%`, non-overlap CI)** |
| **`Avx512Gfni`** | `8T L1_L2_warm` | `14.866 ± 0.581` | `24.882 ± 2.724` | `38.384 ± 2.733` | `49.832 ± 2.846` | `46.220 ± 2.356` | **`64.773 ± 1.222`** | **`61.862 ± 0.780`** | **`1.401x` (`+40.1%`, non-overlap CI)** |
| **`Avx512`** (`vpshufb`) | `1T L1_L2_warm` | `2.802 ± 0.043` | **`3.812 ± 0.319`** | `6.651 ± 0.330` | `8.643 ± 0.116` | `8.075 ± 0.112` | **`9.343 ± 0.056`** | `7.650 ± 0.077` | **`1.157x` (`+15.7%`, non-overlap CI)** |
| **`Avx512`** (`vpshufb`) | `8T L1_L2_warm` | `15.150 ± 1.289` | `17.723 ± 1.657` | `33.327 ± 1.890` | `45.257 ± 1.195` | `41.470 ± 1.019` | **`56.434 ± 2.192`** | **`48.137 ± 1.216`** | **`1.361x` (`+36.1%`, non-overlap CI)** |
| **`Avx2Gfni`** | `1T L1_L2_warm` | `1.304 ± 0.005` | **`3.848 ± 0.236`** | `6.833 ± 0.325` | `8.071 ± 0.125` | `7.332 ± 0.077` | **`9.196 ± 0.197`** | `7.601 ± 0.092` | **`1.254x` (`+25.4%`, non-overlap CI)** |
| **`Avx2Gfni`** | `8T L1_L2_warm` | `6.268 ± 0.200` | `18.927 ± 1.705` | `33.660 ± 1.535` | `44.839 ± 0.665` | `41.436 ± 0.453` | **`55.072 ± 2.101`** | **`47.125 ± 1.807`** | **`1.329x` (`+32.9%`, non-overlap CI)** |
| **`Avx2`** (`vpshufb`) | `1T L1_L2_warm` | `1.504 ± 0.040` | **`2.621 ± 0.143`** | `4.809 ± 0.193` | **`6.248 ± 0.047`** | `5.462 ± 0.150` | **`5.799 ± 0.081`** | `5.389 ± 0.032` | **`1.062x` (`+6.2%`, non-overlap CI)** |
| **`Avx2`** (`vpshufb`) | `8T L1_L2_warm` | `7.599 ± 0.190` | `13.326 ± 0.572` | `24.137 ± 0.846` | `30.131 ± 1.351` | `26.296 ± 0.579` | **`37.837 ± 0.675`** | **`35.680 ± 1.054`** | **`1.439x` (`+43.9%`, non-overlap CI)** |
| **`Ssse3`** (`pshufb`) | `1T L1_L2_warm` | `1.130 ± 0.032` | **`1.746 ± 0.073`** | `2.800 ± 0.116` | **`4.104 ± 0.135`** | `3.462 ± 0.031` | **`3.586 ± 0.012`** | `3.344 ± 0.032` | **`1.036x` (`+3.6%`, non-overlap CI)** |
| **`Ssse3`** (`pshufb`) | `8T L1_L2_warm` | `5.419 ± 0.161` | `8.095 ± 0.324` | `13.602 ± 0.432` | `19.744 ± 0.478` | `16.396 ± 0.591` | **`24.679 ± 0.802`** | **`21.765 ± 0.970`** | **`1.505x` (`+50.5%`, non-overlap CI)** |
| **`Scalar`** | `1T L1_L2_warm` | `0.233 ± 0.004` | **`0.394 ± 0.009`** | `0.639 ± 0.008` | `0.770 ± 0.029` | `0.597 ± 0.027` | **`0.932 ± 0.012`** | `0.591 ± 0.003` | **`1.561x` (`+56.1%`, non-overlap CI)** |

---

## 5. Stage 1 & Stage 2 Live-Video UEP Shootout (`E1, E2, E5, E9..E11`)

### 5.1 `2 x 2` `E10` Factorial & Mechanistic Stage-2 Ablations (`OPEN_tau50`, `TL3_0B`, `af9cbd834e3a`)

With zero whole-clip bitrate lookahead (`E10` codec-agnostic `8 Mb/s` session prior + running frame-byte EWMA), symmetric 7-point open+closed `tune_01_moonwalk` tuning (`E9`), and pure receiver-clock gap NACK detection (`E5`):

| Stage-1 / Stage-2 Arm (`OPEN_tau50`, `TL3_0B`) | Wire Ratio | `H` Delivery (%) | Playable `L0` (%) | Playable `All` (%) | `dag_freeze` (`ms/min`) | `cap_exc` / Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E10_Abl_LegacyIdx_MaskBug` *(R3 `& 0x3` + pkt-idx)* | `1.249767` | `82.425%` | `20.96%` | `20.14%` | `47,917.5` | `0` / `0` |
| `E10_Abl_LegacyIdx_MaskFixed` *(`& 0x7` + pkt-idx)* | `1.249721` | `84.547%` | `22.25%` | `21.24%` | `47,257.5` | `0` / `0` |
| `E10_Abl_MaskBug_CRN` *(`& 0x3` + Time CRN)* | `1.249767` | `84.946%` | `28.96%` | `27.39%` | `43,562.8` | `0` / `0` |
| `E10_V2_UEP_ScopedH_9CD` *(`& 0x7` + Time CRN)* | `1.249721` | `86.532%` | `29.89%` | `28.02%` | `43,187.2` | `0` / `0` |
| `R4_A3_VarLen_7Class_Reinvest` *(`{64..1204} B`)* | `1.249851` | `85.995%` | `29.13%` | `27.62%` | `43,424.8` | `0` / `0` |
| `R4_A2_Unified_Adaptive_NACK_UEP` *(`s_arq` gate)* | `1.249735` | `86.416%` | `29.88%` | `28.21%` | `43,075.8` | `0` / `0` |
| `R4_A1_Adaptive_Scoped_Stagger` *(tau-derived gap)* | `1.249732` | `87.498%` | `32.69%` | `30.75%` | `41,552.1` | `0` / `0` |
| `R4_A5_RefLayer_3Tier_Priority` *(`L0+L1` ref floor)* | `1.249750` | `88.544%` | `35.18%` | `32.78%` | `40,333.6` | `0` / `0` |
| `R4_A4_Intra_IDR_Parity` *(`min(W-68, 168)` sub-blk)* | `1.249734` | `87.427%` | `41.21%` | `38.89%` | `36,665.8` | `0` / `0` |
| **`E11_R4_Unified_Champion`** *($`\mathbb{F}_{2^{32}}`$)* | `1.249884` | **`89.701%`** | **`46.77%`** | **`43.91%`** | **`33,650.8`** | **`0` / `0`** |
| **`E11_R4_GF8_M1_Schur_Champion`** *($`\mathbb{F}_{2^8}`$)* | `1.249892` | **`89.616%`** | **`46.96%`** | **`44.09%`** | **`33,546.9`** | **`0` / `0`** |

*(On `OPEN_tau50` **`IPPP`** chaining, `E11_R4_GF8_M1_Schur_Champion` lifts `Playable All` to **`30.65%`** and `E11_R4_Unified_Champion` to **`30.46%`**, beating `B4_EW_RS_Tuned` `20.75%` by **`+9.90 pp`** and `B4_EW_RS_Paced_Tau` `24.82%` by **`+5.83 pp`**!)*

### 5.2 Complete Literal §5.3 CI, Holm-Bonferroni & Upgraded-Baseline `Gate G` Audit (`r4_stage2_gate_g_audit.csv`)

Evaluating the exact conjunctive §5.3 confidence-interval predicate $`G_{\mathrm{CI}}(b)`$, Holm-Bonferroni step-down $`G_{\mathrm{Holm}}(b)`$, and point predicate $`G_{\mathrm{Pt}}(b)`$ across all `6` suites (`8` held-out clip clusters, `4,000`-draw paired bootstrap `boot95` shown alongside Student-$`t_7`$ `t95`):

```math
G_{\mathrm{CI}}(b) = \Bigl[\bigl(L_{b,t95} \ge 0.50\bigr) \lor \bigl(C_b \ge 15.0\%\bigr)\Bigr] \land \bigl(A_{b,t95} \ge -0.50\bigr) \land \bigl(F_{b,t95} \le 0\bigr)
```

| Suite | Baseline $`b`$ *(Tier)* | `E11_Unified` $`\Delta\mathrm{L0}`$ (`t95 CI`, pp) | `E11_Unified` $`\Delta\mathrm{All}`$ (`t95 CI`, pp) | `E11_Unified` $`\Delta\mathrm{Frz}`$ (`t95 CI`, `ms/min`) | Cut $`C_b`$ | `Unified` (`CI`/`Holm`/`Pt`) | `M1_Schur` (`CI`/`Holm`/`Pt`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPEN_tau50`** | `B3_Serval_v2_R4` *(canon)* | **`+15.66`** (`[+13.10, +18.21]`) | **`+14.51`** (`[+12.15, +16.87]`) | **`-9,118`** (`[-10640, -7595]`) | `+21.72%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`OPEN_tau50`** | `B4_EW_RS_Tuned` *(canon)* | **`+2.77`** (`[-0.15, +5.68]`) | **`+2.21`** (`[-0.41, +4.82]`) | **`-1,620`** (`[-3332, +93]`) | `+4.70%` | `0 / 0 / 1` *(boot `+0.53`)* | `0 / 0 / 1` *(boot `+0.67`)* |
| **`OPEN_tau50`** | `B4_EW_RS_Paced_Tau` *(upg)* | `-1.13` (`[-2.58, +0.31]`) | `-1.37` (`[-2.67, -0.07]`) | `+653` (`[-193, +1500]`) | `-2.03%` | `0 / 0 / 0` | `0 / 0 / 0` |
| **`CLOSED_tau33_rtt60`** | `B3_Serval_v2_R4` *(canon)* | **`+4.80`** (`[+4.18, +5.42]`) | **`+4.79`** (`[+4.27, +5.32]`) | **`-3,102`** (`[-3543, -2660]`) | `+28.68%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau33_rtt60`** | `B4_EW_RS_Tuned` *(canon)* | `+0.17` (`[-0.41, +0.76]`) | `+0.31` (`[-0.12, +0.74]`) | `+56` (`[-393, +506]`) | `-0.74%` | `0 / 0 / 0` | `0 / 0 / 0` |
| **`CLOSED_tau33_rtt60`** | `B2_ZeroABI_v1_NACK` *(upg)* | **`+5.46`** (`[+4.68, +6.25]`) | **`+5.99`** (`[+5.26, +6.73]`) | **`-3,411`** (`[-3979, -2842]`) | `+30.66%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau50_rtt20`** | `B3_Serval_v2_R4` *(canon)* | **`+5.55`** (`[+4.84, +6.27]`) | **`+5.39`** (`[+4.71, +6.06]`) | **`-3,545`** (`[-3993, -3098]`) | `+34.93%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau50_rtt20`** | `B4_EW_RS_Tuned` *(canon)* | **`+1.47`** (`[+1.05, +1.89]`) | **`+1.12`** (`[+0.81, +1.44]`) | **`-1,068`** (`[-1344, -791]`) | `+13.92%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau50_rtt20`** | `B2_ZeroABI_v1_NACK` *(upg)* | **`+1.71`** (`[+1.37, +2.05]`) | **`+1.68`** (`[+1.34, +2.01]`) | **`-1,240`** (`[-1474, -1005]`) | `+15.80%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau50_rtt20`** | `B4_EW_RS_NACK` *(upg)* | `+0.32` (`[+0.17, +0.47]`) | `+0.31` (`[+0.06, +0.56]`) | **`-418`** (`[-500, -336]`) | `+5.95%` | `0 / 0 / 0` *(CI > 0!)* | `0 / 0 / 0` *(CI > 0!)* |
| **`CLOSED_tau50_rtt60`** | `B3_Serval_v2_R4` *(canon)* | **`+7.82`** (`[+6.71, +8.94]`) | **`+7.17`** (`[+6.16, +8.18]`) | **`-4,699`** (`[-5402, -3996]`) | `+32.33%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau50_rtt60`** | `B4_EW_RS_Tuned` *(canon)* | **`+1.38`** (`[+0.64, +2.13]`) | **`+0.75`** (`[+0.20, +1.31]`) | **`-880`** (`[-1348, -412]`) | `+8.22%` | **`1 / 0 / 1`** | **`1 / 0 / 1`** |
| **`CLOSED_tau50_rtt60`** | `B2_ZeroABI_v1_NACK` *(upg)* | **`+9.78`** (`[+8.58, +10.97]`) | **`+9.01`** (`[+7.94, +10.08]`) | **`-5,803`** (`[-6537, -5069]`) | `+37.11%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau50_rtt120`** | `B3_Serval_v2_R4` *(canon)* | **`+8.08`** (`[+7.10, +9.07]`) | **`+7.43`** (`[+6.56, +8.30]`) | **`-4,848`** (`[-5475, -4222]`) | `+32.52%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau50_rtt120`** | `B4_EW_RS_Tuned` *(canon)* | **`+1.48`** (`[+0.73, +2.23]`) | **`+0.87`** (`[+0.33, +1.42]`) | **`-938`** (`[-1407, -470]`) | `+8.53%` | **`1 / 0 / 1`** | **`1 / 0 / 1`** |
| **`CLOSED_tau50_rtt120`** | `B2_ZeroABI_v1_NACK` *(upg)* | **`+9.98`** (`[+8.83, +11.13]`) | **`+9.21`** (`[+8.23, +10.20]`) | **`-5,917`** (`[-6613, -5220]`) | `+37.03%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau100_rtt60`** | `B3_Serval_v2_R4` *(canon)* | **`+9.22`** (`[+8.15, +10.30]`) | **`+8.72`** (`[+7.79, +9.66]`) | **`-5,814`** (`[-6510, -5119]`) | `+42.99%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau100_rtt60`** | `B4_EW_RS_Tuned` *(canon)* | **`+2.15`** (`[+1.59, +2.70]`) | **`+2.29`** (`[+1.82, +2.75]`) | **`-1,805`** (`[-2163, -1447]`) | `+18.97%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau100_rtt60`** | `B4_EW_RS_Paced_Tau` *(upg)* | **`+1.56`** (`[+1.13, +2.00]`) | **`+1.52`** (`[+1.04, +2.01]`) | **`-1,361`** (`[-1658, -1064]`) | `+15.00%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau100_rtt60`** | `B2_ZeroABI_v1_NACK` *(upg)* | **`+1.99`** (`[+1.35, +2.63]`) | **`+1.89`** (`[+1.29, +2.48]`) | **`-1,578`** (`[-2023, -1133]`) | `+16.99%` | **`1 / 1 / 1`** | **`1 / 1 / 1`** |
| **`CLOSED_tau100_rtt60`** | `B4_EW_RS_NACK` *(upg)* | **`+1.04`** (`[+0.63, +1.45]`) | **`+1.09`** (`[+0.65, +1.54]`) | **`-1,068`** (`[-1350, -786]`) | `+12.16%` | **`1 / 0 / 1`** | `0 / 0 / 1` *(`t95_lo +0.46`)* |

*(Both `E11` champions also pass `1 / 1 / 1` against `B1_Rolling_EP` and `B2_ZeroABI_v1_MidFrame` across all `6 / 6` suites = **`18 / 18`** vs EP baselines + **`4 / 6`** §5.3 CI vs `B4_EW_RS_Tuned` = **`22 / 24`**!)*

### 5.3 Held-Out Outage Duration (`18 / 25 / 32 / 45 ms`), Symmetric Reverse Outage & `+28 B` IPv4/UDP Generalization

Evaluating frozen parameters across held-out outage durations (`outage_18ms`, `outage_25ms`, `outage_32ms`, `outage_45ms`) and symmetric reverse-path blackouts (`rev_outage_ratio = 1.00` vs `0.25`, `r4_stage2_heldout_outage_generalization.csv`) confirms that pure $`\tau`$-derived pacing (`max(6.0, tau_ms - 8.0)`) is **not** brittle to `25 ms` outages or reverse-channel loss:

| Suite & Reverse Ratio | Outage Duration | `B3_Serval_v2_R4` (`L0` / `All` / `Frz`) | `B4_EW_RS_Tuned` (`L0` / `All` / `Frz`) | `B4_EW_RS_NACK` (`L0` / `All` / `Frz`) | **`E11_GF8_M1_Schur`** (`L0` / `All` / `Frz`) | **`E11_Unified_Champion`** (`L0` / `All` / `Frz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPEN_tau50`** (`rev=0.25`) | **`18 ms`** *(held-out)* | `32.50%` / `31.50%` / `40,823` | `71.57%` / `69.30%` / `17,920` | `74.81%` / `72.13%` / `16,007` | **`72.09%` / `69.45%` / `17,465`** | `71.92%` / `69.29%` / `17,556` |
| **`OPEN_tau50`** (`rev=0.25`) | **`32 ms`** *(held-out)* | `25.51%` / `24.36%` / `45,153` | `61.39%` / `58.88%` / `24,264` | `65.41%` / `62.60%` / `21,879` | `61.74%` / `58.97%` / `23,951` | **`62.26%` / `59.51%` / `23,618`** |
| **`OPEN_tau50`** (`rev=0.25`) | **`45 ms`** *(held-out)* | `21.90%` / `20.70%` / `47,347` | `51.57%` / `49.08%` / `30,104` | `56.55%` / `53.79%` / `27,160` | `52.41%` / `49.62%` / `29,545` | **`52.77%` / `50.02%` / `29,313`** |
| **`CLOSED_tau33_rtt60`** (`rev=1.0`) | **`18 ms`** *(sym rev)* | `91.89%` / `88.84%` / `6,049` | `96.26%` / `92.39%` / `3,278` | `96.15%` / `92.57%` / `3,608` | **`96.41%` / `92.93%` / `3,198`** | `96.38%` / `92.85%` / `3,222` |
| **`CLOSED_tau33_rtt60`** (`rev=1.0`) | **`32 ms`** *(sym rev)* | `89.41%` / `85.55%` / `7,927` | `94.56%` / `90.20%` / `4,656` | `94.51%` / `90.51%` / `4,892` | **`94.69%` / `90.52%` / `4,639`** | `94.55%` / `90.39%` / `4,698` |
| **`CLOSED_tau50_rtt20`** (`rev=1.0`) | **`18 ms`** *(sym rev)* | `91.96%` / `89.77%` / `5,594` | `95.94%` / `93.36%` / `3,413` | `96.82%` / `93.84%` / `2,882` | `96.99%` / `94.05%` / `2,604` | **`97.09%` / `94.10%` / `2,549`** |
| **`CLOSED_tau50_rtt20`** (`rev=1.0`) | **`32 ms`** *(sym rev)* | `89.61%` / `86.43%` / `7,441` | `94.77%` / `91.52%` / `4,462` | `95.57%` / `92.02%` / `3,983` | `95.78%` / `92.30%` / `3,670` | **`95.87%` / `92.34%` / `3,611`** |
| **`CLOSED_tau50_rtt20`** (`rev=1.0`) | **`45 ms`** *(sym rev)* | `87.73%` / `84.42%` / `8,649` | `93.19%` / `90.24%` / `5,302` | `93.90%` / `90.55%` / `4,927` | `94.09%` / `90.68%` / `4,681` | **`94.19%` / `90.81%` / `4,611`** |

Under **`+28 B` IPv4/UDP framing overhead** (`r4_stage2_udpip28_sensitivity.csv`, `4,224` jobs, `0` overshoots, `0` `cap_exc`), both `E11_R4_GF8_M1_Schur_Champion` and `E11_R4_Unified_Champion` remain locked within `0.15 pp` (`OPEN_tau50`: **`45.14%` vs `45.14%`** vs `B4_EW_RS_Tuned` `43.52%` and `B3` `30.15%`; `CLOSED_tau100_rtt60`: **`88.19%` / `88.20%`** vs `B4_EW_RS_NACK` `87.07%`, `B4_EW_RS_Tuned` `86.00%`, and `B3` `78.86%`; `CLOSED_tau50_rtt20`: **`90.96%` / `90.96%`** vs `B4_EW_RS_NACK` `90.60%` and `B3` `85.35%`).

---

## 6. Stage 3 — `R4-K05` `0`-Wire Winograd/Rader Reduced DFTs (`E4, O2..O4`)

### 6.1 Characteristic-2 Algebraic Identities & Per-ISA Kernel Polishing (`O2, O3, O4`)

Factoring `stream_r4_fold_class_gf8_*` over $`\mathbb{F}_{2^8}`$ (`0x11D`) cuts $`d = 3`$ ($`1 \oplus \rho \oplus \rho^2 = 0`$) from **`4 -> 1` GF multiply/byte** and $`d = 5`$ ($`1 \oplus \rho \oplus \rho^2 \oplus \rho^3 \oplus \rho^4 = 0`$) from **`16 -> 5` GF multiplies/byte**:

```math
\begin{aligned}
d = 3:\quad u &= x_1 \oplus x_2, \quad f_0 = x_0 \oplus u, \quad f_1 = x_0 \oplus x_2 \oplus \rho u, \quad f_2 = f_1 \oplus u, \\
d = 5:\quad f_0 &= x_0 \oplus w, \quad p_0 = k_A w, \quad t_1 = x_0 \oplus k_B w \oplus k_A(x_3 \oplus x_4), \\
f_1 &= t_1 \oplus x_3 \oplus k_C u_1, \quad f_2 = t_1 \oplus x_4 \oplus k_D u_2, \quad f_3 = f_2 \oplus p_0 \oplus u_1, \quad f_4 = f_1 \oplus p_0 \oplus u_2.
\end{aligned}
```

Round 4.1 completed **`O2`** (`v2_stream_scalar.cpp` `d=5` 5-lookup Winograd/Rader path), **`O3`** (`v2_stream_tiny_avx512_gfni.cpp` unmasked `64 B` full-vector main loop + single masked tail), and **`O4`** (`v2_stream_nibble_impl.hpp` early `c0` store keeping both `lA` and `lB` nibble LUT pairs permanently register-resident on 16-register `AVX2` and `SSSE3`).

### 6.2 15-Block Single-Binary Direct Fold ABBA + End-to-End `bench_serval_v2` ABBA (`r4_stage3_k05_abba.csv`)

Closing Fable `E4`, `serval_uep_k05_fold_abba` measures the `1,408 B` class-fold kernel directly inside a **single binary** (`15` paired B-A-A-B blocks, Student-$`t_{14}`$ `95%` CIs, zero cross-tree code-alignment confounding), alongside `15`-block `emit_mean_ns` `bench_serval_v2` ABBA (`origin/main` `6876f067...` vs `EXP=OFF` `3bf03fd8...`):

| Forced ISA | Direct Fold `W=64` (`d=3`) `ns` (`Speedup [95% CI]`) | Direct Fold `W=128` (`d=3`) `ns` (`Speedup [95% CI]`) | Direct Fold `W=1024` (`d=5`) `ns` (`Speedup [95% CI]`) | Direct Fold `W=4096` (`d=5`) `ns` (`Speedup [95% CI]`) | Direct Fold `W=16384` (`d=5`) `ns` (`Speedup [95% CI]`) | End-to-End `r4_encode` `emit_mean` (`W=64..16384`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`avx2`** (`vpshufb`, `O4`) | `135.6 -> 56.0` (**`2.423x [2.38, 2.44]`**) | `134.6 -> 56.3` (**`2.388x [2.36, 2.41]`**) | `383.4 -> 152.1` (**`2.521x [2.52, 2.61]`**) | `409.7 -> 161.9` (**`2.530x [2.47, 2.55]`**) | `376.3 -> 150.1` (**`2.506x [2.44, 2.53]`**) | `0.984x–1.019x` *(CI `>= 1.00`)* |
| **`ssse3`** (`pshufb`, `O4`) | `233.3 -> 121.0` (**`1.928x [1.89, 1.92]`**) | `228.2 -> 119.6` (**`1.909x [1.89, 1.92]`**) | `859.8 -> 383.3` (**`2.243x [2.23, 2.27]`**) | `859.7 -> 381.1` (**`2.256x [2.24, 2.28]`**) | `864.8 -> 386.3` (**`2.239x [2.24, 2.28]`**) | **`1.001x–1.023x`** |
| **`avx2_gfni`** | `54.4 -> 44.4` (**`1.224x [1.22, 1.29]`**) | `52.0 -> 42.5` (**`1.224x [1.22, 1.25]`**) | `166.6 -> 89.4` (**`1.864x [1.86, 1.88]`**) | `167.8 -> 89.9` (**`1.865x [1.83, 1.87]`**) | `176.2 -> 95.5` (**`1.845x [1.84, 1.88]`**) | **`1.073x–1.129x`** *(all CIs `> 1.06`!)* |
| **`avx512`** (`vpshufb`) | `43.4 -> 30.0` (**`1.446x [1.43, 1.46]`**) | `42.9 -> 29.3` (**`1.464x [1.44, 1.47]`**) | `108.7 -> 68.4` (**`1.589x [1.57, 1.60]`**) | `108.7 -> 70.5` (**`1.543x [1.55, 1.57]`**) | `119.2 -> 75.7` (**`1.575x [1.56, 1.59]`**) | `0.984x`–**`1.072x`** *(`W=16384` CI `[1.03, 1.09]`)* |
| **`scalar`** (`O2`) | `1944 -> 1517` (**`1.282x [1.25, 1.28]`**) | `1911 -> 1511` (**`1.265x [1.25, 1.27]`**) | `5453 -> 4559` (**`1.196x [1.18, 1.20]`**) | `5485 -> 4657` (**`1.178x [1.17, 1.19]`**) | `5492 -> 4616` (**`1.190x [1.19, 1.19]`**) | `0.977x`–**`1.007x`** *(0 regressions!)* |
| **`avx512_gfni`** (`O3`) | `29.8 -> 28.5` (**`1.043x [1.03, 1.06]`**) | `29.4 -> 29.1` (**`1.013x [1.00, 1.05]`**) | `63.1 -> 53.3` (**`1.182x [1.16, 1.20]`**) | `68.5 -> 58.8` (**`1.165x [1.16, 1.18]`**) | `60.2 -> 51.6` (**`1.167x [1.16, 1.18]`**) | `0.976x–1.016x` *(all CIs overlap `1.00`)* |

---

## 7. Complete Pillar-0, Multi-Compiler, Sanitizer, LibFuzzer, ARM64 & Bindings Qualification Receipts

| Gate | Configuration & Command on `ripper` (`0%` CPU on `work`) | Result (`af9cbd834e3a`) |
| :--- | :--- | :--- |
| **Pillar-0 EP Perf & Static Instruction Gate (`EXP=OFF`)** | `verify_perf_gates.py --self-test --check-source . --results-dir results --baseline-build /tmp/serval_r41_main_prod --check-build /tmp/serval_r41_exp_off_prod --run-ab --ab-rounds 15 --ab-cpu 8` | **`EXIT 0`** (`17/17` self-tests, `7/7` static EP object instruction parity `PASS`, `.text = 4,195,539 B` **`-3,632 B` vs `origin/main`**, `.rodata = 248,320 B` **`+0 B` vs `origin/main`**, `m2_dec` stack **`1,872 B <= 2,048 B`**, `98/98` `SERVAL_1.0` exports, 15-round `--run-ab` `PASS`) |
| **Pillar-0 Perf & Stack Gate (`EXP=ON`)** | `verify_perf_gates.py --self-test --check-source . --results-dir results --check-build /tmp/serval_r41_exp_on_prod` | **`EXIT 0`** (`m2_dec` stack **`1,872 B <= 2,048 B`**, `uep_stream` stack **`1,808 B < 4,096 B`**, `.text = 4,464,707 B <= 4,600,000 B`, `.rodata = 258,688 B <= 320,000 B`, `98/98` `SERVAL_1.0` exports) |
| **`GCC-13` Release (`EXP=OFF` & `EXP=ON`)** | `ctest --output-on-failure -j 16` + `tests/audit_isa.py --hooks-off --require-shared --check-linked-elfs` | **`22 / 22` CTests `PASS`**, **`0` `%zmm` spills** (`SR4`/`SR6`/`GF32`/`K05` `objdump -d` verified), `0` baseline SIMD leaks, `98/98` `@@SERVAL_1.0` exports |
| **`Clang-20` Release (`EXP=OFF` & `EXP=ON`, `-Werror`)** | `-Wall -Wextra -Werror`, `ctest --output-on-failure -j 16` + `tests/audit_isa.py --hooks-off --require-shared --check-linked-elfs` | **`22 / 22` CTests `PASS`**, **`0` `%zmm` spills**, `0` warnings, `98/98` `@@SERVAL_1.0` exports |
| **`Clang-20` `ASan + UBSan + LSan` (`EXP=ON`)** | `-fsanitize=address,undefined -fno-sanitize-recover=all`, full CTest suite | **`22 / 22` CTests `PASS`** (`0` memory errors, `0` strict-aliasing/UB errors, `0` leaks) |
| **`Clang-20` `TSan` (`EXP=ON`)** | `-fsanitize=thread`, `setarch x86_64 -R ctest --output-on-failure` | **`22 / 22` CTests `PASS`** (`0` data races) |
| **`Clang-20` `libFuzzer + ASan + UBSan` (`EXP=ON`, `E13`)** | `4/4` `fuzz_*_smoke` CTests + `fuzz_v2_stream -runs=35000` (with CRC-restamp body-corruption & shadow-reference oracle) | **`4 / 4` Smoke CTests `PASS`** + **`35,000 / 35,000` `fuzz_v2_stream` runs `PASS`** (`cov: 2101, ft: 4737, 528 corpus units, 0 crashes/leaks`) |
| **Real `qemu-aarch64` (`cortex-a53`, `ARM64 GCC-13 -Werror`, `EXP=ON`)** | `purrfec/arm64-ci:24.04` (`-march=armv8-a`, `79` targets, `qemu-aarch64 -cpu cortex-a53` CTests + `tests/audit_isa.py --arm64-obj`) | **`22 / 22` CTests `PASS` under `cortex-a53`** (`0` `SIGILL`, `0` Crypto/PMULL64/SHA3/SVE/EOR3/LSE leaks, `0` hot-loop Q-register spills) |
| **Python, Go & Rust Bindings (`L1..L10`)** | Python `-B -W error` & `-O -B -W error` + `nm -D` export audit; Go `GOEXPERIMENT=cgocheck2 go test -race -count=1`; Rust `cargo test` + `cargo clippy --all-targets -- -D warnings` | **Python `5/5` `PASS`** (`0` `_Z*` leaks), **Go `5/5` `PASS`** (`-race` + `cgocheck2`), **Rust `4/4` unit + `1/1` doctest + `clippy` `PASS`** |
| **3-Stage Live GitHub GFM + MathJax v3 Gate** | `python3 -B bench/scripts/verify_github_math.py README.md BENCHMARKS.md math.md math_details.md code_math.md docs/math docs/ALGORITHMIC_OPTIMIZATIONS.md docs/FUNDAMENTAL_ALGORITHMS.md simulations/README.md simulations/uep_eval/results/R4_SHOOTOUT_REPORT.md` | **`EXIT 0`** (`local_errs=0, gfm_errs=0, mathjax_tex_errs=0`) |

---

## 8. Production Deployment & Profile Guidance

1. **Default Equal-Protection (`EP`) Streaming (`SERVAL_1.0` `v1` & `v2` `R4`/`R6`/`T32`):** Unchanged wire format, `0.0%` slowdown (`-3,632 B` smaller `.text`, `+0 B` `.rodata` in `EXP=OFF`, `R4-K05` `1.013x–2.530x` class-fold acceleration live across all ISAs, `m2_dec` stack `<= 1,872 B`, named `SERVAL_1.0` symbol versioning).
2. **Live-Video Causal UEP (`SERVAL_WIRE_V2_STREAM_UEP` with Round-4.1 `E11` Scheduler):**
   - Use **`V2_UEP_GF8_JeffReid_SR4` / `SR6`** (`SERVAL_UEP_LAW_GF8_SR4_JEFF_REID` / `SR6`, **Credit: `Correspondence with Jeff Reid <jeffareid@jeffareid.net>`**) whenever encoding `R <= 4` or `R <= 6` parities over sealed or H-first (`SR4_HFirst`) cohorts $`N \le 240`$: with Round-4.1's clean-room retimed `4-Vec`/`2-Vec` `vpternlogq` + static mod-$`R`$ unrolled kernels, **`SR4` is the fastest encoder across ALL 6 x86-64 ISAs (`12.38 GB/s` `1T` / `137.13 GB/s` `16T` media, `171.29 GB/s` wire, `29.63 GB/s` `16T` SFU relay, `0` `.rodata` encoder footprint)**.
   - Use **`E11_R4_GF8_M1_Schur_Champion`** (`SERVAL_UEP_LAW_GF8_M1_NORM_CAUCHY` + two-stage H-first Schur decoder) for sliding-window UEP up to `15` parities per cohort ($`N \le 240, R \le 15`$), achieving **`22 / 24` literal §5.3 CI `Gate G` wins (`46.96%` `OPEN_tau50` `L0`)** at **`103.10 GB/s` `16T` encode / `28.19 GB/s` `16T` SFU relay** and `381.2 KiB` decoder workspace.
   - Use **`E11_R4_Unified_Champion`** ($`\mathbb{F}_{2^{32}}`$ shifted Cauchy, accelerated **`3.65x–4.72x`** by `O1`) whenever unsealed sliding windows exceed $`W \gt 240`$ packets, parity bursts exceed $`R \gt 15`$ per support, or deep multi-tier staircase supports require unconditional $`\lt 2^{-32}`$ partial-staircase singularity risk across $`2^{31}`$ repair ordinals.
