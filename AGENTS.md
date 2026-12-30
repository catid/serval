# Agent Instructions (`catid/serval`)

## 1. Documentation, Benchmarks & Math Update Policy

### When to Update Docs
Update `README.md`, `BENCHMARKS.md`, `docs/charts/*.png`, `math.md`, `math_details.md`, and `docs/math/*.md` **together** before landing any milestone or performance/algorithm wave on `main`:
- Re-run quiet pinned benchmarks for both `results/*.csv` and `simulations/uep_eval/results/*.csv`. Regenerate both chart sets from the repository root. Inspect the PNGs in `build-bench/charts` for label overlap or clipping before updating `docs/charts`. Use verified CSVs for `README.md` and `BENCHMARKS.md`.

  ```bash
  python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py --out-dir build-bench/charts
  python3 -B -W error::UserWarning bench/scripts/plot_uep_benchmarks.py --out-dir build-bench/charts
  ```

- For algorithm or proof changes, update `math.md` (a five-minute overview under 18 KiB), `math_details.md` (chapter index) and the relevant chapter under `docs/math/` (each under 22 KiB). Keep the **29 advertised theorems** synchronized with the [Lean proof ledger](proofs/serval_v2_bounds/README.md). Update `code_math.md` when wire formats or kernel layouts change.
- **README tone:** Keep `README.md` crisp and product-facing. Never leak internal workflow jargon (`"Wave 2"`, `"Cycle 1"`, `"Phase 3"`, internal ticket IDs) into `README.md`.

### README Editorial Standard (Chris's Policy)
- **95% of visitors only read `README.md`:** Keep it welcoming, fun, educational, and immediately clear to an engineer discovering the project for the first time, showcasing the full breadth of what the library does and *why* the core idea works.
- **Short paragraphs & clean tables:** Use 2–3 sentence paragraphs, generous whitespace, compact scannable tables, and a working Quick Start — never walls of text, number-blasts, or nested parentheticals (move exhaustive benchmarks and API knobs to `BENCHMARKS.md` / `docs/USAGE.md` / `math.md`).
- **Zero math-decorator `$` tokens in `README.md` and `docs/USAGE.md`:** Never use LaTeX math delimiters or `math` code blocks in `README.md` or `docs/USAGE.md`; use plain Unicode and inline code (`k`, `K`, `→`, `GF(2⁶⁴)`, `2⁻¹²⁶`, `A △ B`, `O(N·d)`) so GitHub Mobile, editors, package registries, and terminals render cleanly (reserve MathJax for `math.md`, `docs/math/*.md`, and `BENCHMARKS.md`).
- **Zero internal workflow jargon:** Never leak internal wave/phase/cycle labels, ticket IDs, or invariant tags (`Wave 4`, `Phase 3`, `Cycle 1`, `INV-*`) into `README.md` or `docs/USAGE.md`.

### Mandatory GitHub GFM + MathJax v3 Formatting Rules
GitHub runs `cmark-gfm` **before** MathJax. Plain `$...$` and `$$...$$` repeatedly break on GitHub even when regex linters pass. Follow these rules on **every** `.md` file in this repo:

1. **Inline math MUST use GitHub's backtick-protected syntax `` $`...`$ ``** (never plain `$...$`).
   - Plain `$...$` allows `cmark-gfm` to eat matching `_` subscripts (e.g., `$\mathbb{F}_{2^8}$ to $\mathbb{F}_{2^{16}}$` -> broken `<em>`), `*` superscripts (`i^*`), escaped braces `\{` / `\}`, and hyphen-prefixed math (`degree-$\le 3$`).
2. **Never place a single italic `*` directly touching `` $` `` or `` `$ ``.**
   - The adjacent single-asterisk patterns below break into literal `$<code>x</code>$` on GitHub:

```text
BAD: *$`x`$*   and   1. *$`x`$ ...*
```

   - For bold, write `` **$`x`$** ``. Separate a closing `` `$ `` from a single `*` with punctuation, as in `` ... $`x`$.* ``. If an item starts with math, begin the italics after it, as in `` 1. $`x`$ *is positive.* ``.
3. **Display math MUST use flush-left (column-0) fenced ` ```math ` blocks** (never raw `$$ ... $$`, and **never indent ` ```math ` inside a list item**!).
   - Inside `$$ ... $$`, `cmark-gfm` strips `\\` -> `\` (breaking `\begin{aligned}`, `\begin{pmatrix}`, `\begin{cases}`) and strips `\&` -> `&` (causing MathJax `Misplaced &` errors on `\mathbin{\&}`). Indented ` ```math ` inside list items fails to convert to `<math-renderer>` on GitHub and renders as a raw `<pre lang="math">` code block.
4. **Never put raw `<` or `>` inside `` $`...`$ `` inline math — ALWAYS use `\lt` and `\gt`!**
   - `cmark-gfm` double-escapes `<`/`>` in backtick inline math to `&amp;lt;`/`&amp;gt;`, which browser DOM `textContent` unescapes once to literal `&lt;`/`&gt;`, causing MathJax `Misplaced &` errors on GitHub.
5. **Strict MathJax v3 TeX hygiene:**
   - Never use `\[...\]` or `\(...\)` delimiters (unsupported on GitHub).
   - Never put `\textbackslash` inside `\text{...}` or `\texttt{...}` (`\textbackslash is only supported in math mode`); exit text mode for `\backslash`.
   - Always escape bitwise AND as `\mathbin{\&}` (never bare `&` outside matrix/alignment environments).
   - Stick strictly to GitHub's supported MathJax v3 packages (`base`, `ams`, `newcommand`, `boldsymbol`, `braket`, `cancel`, `color`, `enclose`, `extpfeil`, `html`, `mhchem`, `unicode`, `verb`, `mathtools`, `cases` — never `physics`).
   - Inside GFM tables, avoid raw `|` inside math (use `\mid`, `\lvert`/`\rvert`, `\lVert`/`\rVert`).

### Mandatory Verification Gate Before Every Push (No Exceptions)
Before committing or pushing **any** edit to `README.md`, `BENCHMARKS.md`, `math.md`, `math_details.md`, `code_math.md`, `docs/math/*.md`, `docs/ALGORITHMIC_OPTIMIZATIONS.md`, `docs/FUNDAMENTAL_ALGORITHMS.md`, or `simulations/README.md`, run the 3-stage live-GitHub + real-MathJax-v3 verifier and require **0 errors across all 3 stages**:

```bash
python3 -B bench/scripts/verify_github_math.py \
  README.md BENCHMARKS.md math.md math_details.md code_math.md \
  docs/math docs/ALGORITHMIC_OPTIMIZATIONS.md docs/FUNDAMENTAL_ALGORITHMS.md simulations/README.md
```

This checks:
1. **Stage 1 (Live GitHub GFM API `POST https://api.github.com/markdown`):** `0` unrendered `$`, `0` broken `$<code>...</code>$`, `0` HTML tags leaked inside `<math-renderer>`.
2. **Stage 2 (Real MathJax v3 `mathjax-full` TeX-to-SVG compiler, strict GitHub packages with `noerrors`/`noundefined` OFF):** `0` TeX compile errors across every extracted equation.
3. **Stage 3 (Local syntax & links):** `0` raw `$$` fences, `0` single-`*` touching `` $`...`$ ``, `0` broken local links/images.

Do **not** declare a documentation update complete until this command exits `0` with `local_errs=0, gfm_errs=0, mathjax_tex_errs=0`.

## 2. Build, ISA Isolation & Push Hygiene
- **Non-interactive shell commands:** Always pass `-f` / `-rf` for `cp`/`mv`/`rm` and `-o BatchMode=yes` for `ssh`/`scp`.
- **Strict ISA & ABI audit:** After code edits, run `ctest --test-dir build --output-on-failure` and verify per-TU SIMD isolation (`0` baseline SIMD leaks, `-fno-exceptions -fno-rtti -fno-lto`, `21` C99 ABI exports, `0` hot-path allocations). Keep PGO OFF by default.
- **Forwarded SSH agent for GitHub push:** If the inherited `SSH_AUTH_SOCK` is stale, locate the live agent under `/tmp/ssh-*/agent.*`, validate with `ssh-add -l` and `ssh -o BatchMode=yes -T git@github.com`, and export it only for the push command.

## 3. Spec Fidelity, Performance Non-Regression & Release Gates

### Repo Spec Anchor (Compaction-Proof — Edit Only on Explicit User Instruction)
- **Core Invariants:** 100% pure unified streaming FEC over primitive RS `0x11D` (Hybrid Rolling `R4` + deterministic `GF(2^32)` Cauchy tail/overflow + `M2-DEC` incremental solver + built-in 3-tier Priority `UEP` + automatic `67 B` `T32` tiny-packet framing across 9 ISAs incl. baseline `ARMv8.0-A` NEON and `WASM SIMD128`; historical `v1` split archived on `archive/serval-v1`); block-fountain modes live strictly in `Wirehair V3` (`archive/mode1-fountain` historical only).
- **Banned Regressions:** Zero block-fountain reintroduction, zero legacy `v1`/`cheetah_rateless` split reintroduction, zero hot-path heap allocations, zero `%zmm` or ARM64 Q-register spills in hot loops, zero SVE/Crypto-PMULL64/SHA3 leaks in baseline `ARMv8.0-A` NEON TUs, zero exceptions/RTTI/LTO.
- **Primary Floors:** Streaming `1T` & `MT` encode/decode `>=` pinned `results/*.csv` and `simulations/uep_eval/results/*.csv` `main` floors across `R4`, `M2-DEC`, `T32`, and `UEP`. Require the exact `21`-symbol `SERVAL_1.0` C99 ABI. For the [shared build with hooks disabled](.github/workflows/ci.yml), require `python3 -B tests/audit_isa.py --hooks-off --require-shared --check-linked-elfs --build-dir build-hooks-off` to exit 0.

### Mandatory Anti-Regression Rules (No Exceptions)
1. **Machine-Checked Spec Anchor:** Keep the `Repo Spec Anchor` above synchronized in `AGENTS.md` (auto-loaded across `/compact` and all subagents) and mechanically enforced via `scripts/verify_perf_gates.py --check-source` (`0` banned symbols, `0` dead kernel-table slots, `>= 1` non-test production caller for every documented algorithm or fastpath). Never document an algorithm without verifying it is called in the compiled binary.
2. **Fail-Closed Pre-Push Gates (`exit != 0` Blocks Push) + Post-Push SHA Check:**
   - **Performance Gate (`scripts/verify_perf_gates.py`):** Must exit `0` on idle pinned-core CSVs across the **full** `(K, payload, loss/erasure, 1T & MT, cold & warm)` matrix before any `main`/`master` push (if missing for a touched engine, add it first — never skip). Requires `>= 1.00x` `max(incumbents)` on new-engine primary cells, `<= 5%` noise band strictly vs the pinned `main`/`master` CSV (never cumulative commit-to-commit drift), and no tail/loss cliff (`L99 >= 0.70x L10`).
   - **Math & Live GitHub HTML Gate:** Require `verify_github_math.py` `exit 0` (`local_errs=0, gfm_errs=0, mathjax_tex_errs=0`) **before** push, then fetch `https://github.com/catid/serval/blob/<pushed-sha>/README.md` (and touched math pages) immediately post-push to confirm `0` `<pre lang="math">` blocks and `0` unrendered math tokens (hotfix/revert immediately if non-zero).
3. **No Zero-Payload Pivots or Extreme-Scale Bleed:** Never replace a working engine or freeze a wire format from `0`-payload symbolic simulations. Win a real-payload shootout at core operating points first, and never let extreme-scale regimes degrade core-regime algorithms, strip widths (`>= 64 B` on AVX-512), or hot-path caches.
4. **Separation of Powers & Self-Activating Pillar 0 Review:**
   - **Ratchet-Only Harness:** Engine authors may run — **never loosen floors, delete grid rows, or re-pair `warm` vs `cold` metrics in** — `bench/*` or `scripts/verify_perf_gates.py`; harness/floor edits belong to independent QA/reviewers and require explicit user approval to loosen.
   - **Pillar 0 First (Even If Omitted From Brief):** Every review (`Astra` / `Carbon` / `#613`) must enforce **Pillar 0 (Spec Anchor Fidelity in Hot-Path Code + Full-Matrix `verify_perf_gates.py` `exit == 0`)** even if the review prompt omitted it. Any unapproved spec drift or red cell is an automatic **`P0 HOLD`**.
5. **Hard Stop-and-Ask on Tradeoffs (Overrides Any "Push to Finish" Rule):** Secondary goals (RAM caps, wider `W`, new ISAs, stack limits) must **never** regress primary `1T` or `MT` throughput below incumbent or `> 5%` below pinned `main`. If a tradeoff seems unavoidable, **STOP unpushed and ask the user with the exact before/after table** — never rationalize a slowdown as an "honest tradeoff" in docs or push without explicit user sign-off (`User-Approved-Tradeoff: <delta>` in commit message).
