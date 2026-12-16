# Agent Instructions (`catid/serval`)

## 1. Documentation, Benchmarks & Math Update Policy

### When to Update Docs
Update `README.md`, `BENCHMARKS.md`, `docs/charts/*.png`, `math.md`, `math_details.md`, and `docs/math/*.md` **together** before landing any milestone or performance/algorithm wave on `main`:
- **Benchmark refreshes:** Re-run quiet pinned benchmarks (`results/*.csv`), regenerate all charts via `python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py`, **visually inspect** updated PNGs for label overlap or clipping, and update `README.md` + `BENCHMARKS.md` strictly from verified CSVs.
- **Algorithm / proof changes:** Update `math.md` (short ~5-minute human overview, keep `< 18 KiB`), `math_details.md` (chapter index), and the relevant split chapter under `docs/math/` (keep each chapter `< 22 KiB` so GitHub MathJax never times out on giant pages). Keep Lean theorem counts synchronized with `proofs/serval_v2_bounds/README.md` (currently 27 advertised theorems). Update `code_math.md` when wire formats or kernel layouts change.
- **README tone:** Keep `README.md` crisp and product-facing. Never leak internal workflow jargon (`"Wave 2"`, `"Cycle 1"`, `"Phase 3"`, internal ticket IDs) into `README.md`.

### Mandatory GitHub GFM + MathJax v3 Formatting Rules
GitHub runs `cmark-gfm` **before** MathJax. Plain `$...$` and `$$...$$` repeatedly break on GitHub even when regex linters pass. Follow these rules on **every** `.md` file in this repo:

1. **Inline math MUST use GitHub's backtick-protected syntax `` $`...`$ ``** (never plain `$...$`).
   - Plain `$...$` allows `cmark-gfm` to eat matching `_` subscripts (e.g., `$\mathbb{F}_{2^8}$ to $\mathbb{F}_{2^{16}}$` -> broken `<em>`), `*` superscripts (`i^*`), escaped braces `\{` / `\}`, and hyphen-prefixed math (`degree-$\le 3$`).
2. **Never place a single italic `*` directly touching `` $` `` or `` `$ ``.**
   - `*$`x`$*` and `1. *$`x`$ ...*` break into literal `$<code>x</code>$` on GitHub.
   - Bold `**$`x`$**` is safe, and punctuation between `` `$ `` and `*` (e.g. `... $`x`$.*`) is safe. When starting an italicized theorem/list item with math, start `*` after the leading expression (e.g., `1. $`M_{\mathrm{log}}(i+1) \le M_{\mathrm{log}}(i)`$ *(monotonically non-increasing);*`).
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
- **Strict ISA & ABI audit:** After code edits, run `ctest --test-dir build --output-on-failure` and verify per-TU SIMD isolation (`0` baseline SIMD leaks, `-fno-exceptions -fno-rtti -fno-lto`, `219` C99 ABI exports when fountain+streaming are enabled, `0` hot-path allocations). Keep PGO OFF by default.
- **Forwarded SSH agent for GitHub push:** If the inherited `SSH_AUTH_SOCK` is stale, locate the live agent under `/tmp/ssh-*/agent.*`, validate with `ssh-add -l` and `ssh -o BatchMode=yes -T git@github.com`, and export it only for the push command.
