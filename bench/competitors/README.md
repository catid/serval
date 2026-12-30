# How fast can another sender make a repair?

Suppose the sender has already seen 1,024 packets. Four more arrive. You want to know how long the **next repair** takes. A timer that starts with an empty window and ends after thousands of packets answers a different question.

The harness has both timers. It builds three separate executables so each library can use its own field arithmetic and memory management. Serval has its [own benchmark driver](../bench_serval.cpp).

| Executable | Library | Boundary in this harness |
| --- | --- | --- |
| `bench_siamese` | [Siamese](https://github.com/catid/siamese) | Maximum window 16,000. The burst test marks more than 255 missing sources unsupported. |
| `bench_ccat` | [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar) | Maximum window 192. Only 128 fits the main grid. |
| `bench_swif` | [SWiF-Codec](https://github.com/irtf-nwcrg/swif-codec) | Some large cases record only an encode probe. The progressive suite covers the other two libraries. |

[Read the recorded results](../../results/competitors/SUMMARY.md) · [Compare with Serval](../../BENCHMARKS.md)

## How do I run it?

Start in the repository root on Linux with Git, CMake 3.22 or newer, Ninja and C/C++ compilers. The [driver](scripts/run_all.sh) fetches missing dependencies into `build-competitors/deps`, builds Release targets with `-O3 -DNDEBUG -march=native` and runs a byte comparison for all three executables.

```bash
bash bench/competitors/scripts/run_all.sh --verify-only
bash bench/competitors/scripts/run_all.sh --skip-build \
  --results-dir build-competitors/results
python3 -B bench/competitors/scripts/summarize_results.py \
  build-competitors/results build-competitors/matrix.md
```

Use a quiet host. These commands put new results under the build directory. Omitting `--results-dir` from a full run replaces the corresponding files in `results/competitors/`. The Python report expands the main CSV into a table and checks its schema and arithmetic. Give it an explicit output path to keep the written [summary](../../results/competitors/SUMMARY.md).

<details>
<summary>How do I match a recorded revision or repeat the Siamese timing alone?</summary>

[fetch_deps.sh](scripts/fetch_deps.sh) makes shallow clones of the default upstream branches and reuses existing directories. To repeat a particular run, fetch the required history and select the commits in [environment.txt](../../results/competitors/environment.txt) in those clones **before building**. Compare the new environment record with the saved one.

The full driver writes `mode2_streaming.csv`, `competitor_progressive_m2.csv` and `environment.txt`. For a separate Siamese progressive file, the standalone CMake build above places the executable under `mode2/`.

```bash
./build-competitors/mode2/bench_siamese --progressive-only \
  --progressive-out build-competitors/siamese_progressive_fresh.csv
```

</details>

## What happens in a run?

The [shared traces](common/common_traces.hpp) specify sources, repairs and losses. The [matrix](mode2/mode2_common.hpp) uses 1,408 or 65,536 bytes per source and windows of 128, 1,024, 4,096 or 16,384 packets. Keep the payload size in your filter. Two rows with the same window and different packet sizes can have very different latencies.

* **Uniform loss.** Send one repair per ten sources with 5% source loss, or one per four with 15% loss. Protect the last two cadence intervals from source drops. Different libraries can use different trace lengths.
* **Burst.** Deliver a full window, then drop a run of sources and the repairs issued during that run. Check `notes` for extra repairs. A row marked `burst_tail_repairs_at_window_W` stops the source stream and sends repairs at a fixed endpoint.
* **Progressive.** Fill the window before collecting steady-state call latencies. The single-loss and three-burst tests measure time to **first** recovery. `burst3_e` gives the size of each of the three bursts.

In the main table, `encode_gbps` and `decode_gbps` are decimal **GB/s** of source payload. The default `copy_staged` path copies recovered packets into output buffers during decode and checks their contents outside the timer. Multi-worker rows aggregate independent streams. Compare the same placement, payload, window and copy policy.

Start with `status == ok` and `verified == 1`. A skipped encode probe can contain a positive number even though no decoder result exists. Serval's [source-loss schedule](../../BENCHMARKS.md#what-does-the-decoder-time) also differs from this harness, so matching a loss percentage alone does not match the packet trace.
