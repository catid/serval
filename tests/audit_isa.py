#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Zero-dependency ELF x86-64 ISA purity, COMDAT/init_array, Hooks-OFF & C99 ABI auditor.

Verifies Serval (cheetah-rateless) x86-64 ELF build artifacts against the repository's
strict zero-SIGILL per-TU ISA isolation and C99 ABI export contracts:

1. Manifest-driven classification of every library object under
   ``CMakeFiles/{cheetah_rateless,serval_c,serval_shared}.dir`` using
   ``cheetah_rateless_add_sources(ISA ...)`` from ``CMakeLists.txt`` and ``cmake/*.cmake``
   (zero unclassified object files; supports single-config and ``Ninja Multi-Config``).
2. Strict x86-64 baseline purity across all baseline TUs (13/13):
   - Literal 0 ``tzcnt`` instructions and 0 ``f3 [66] [REX] 0f bc`` raw encodings.
   - 0 VEX (``0xC4``/``0xC5``), 0 EVEX (``0x62``), 0 ``0F 38`` / ``0F 3A`` escape opcodes.
   - 0 SSSE3/SSE3/SSE4/SSE4a/AVX/AVX2/FMA/F16C/GFNI/AVX-512/BMI/BMI2/LZCNT/POPCNT/
     MOVBE/AES/VAES/SHA/ADX/RDRND/RDSEED/CMPXCHG16B/LAHF/SAHF/FSGSBASE/MONITOR/MWAIT
     instructions or YMM/ZMM/k-mask registers.
   - Rejects slim LTO (``.gnu.lto_*`` / ``.llvm.lto``) and zero-instruction objects.
3. Strict per-tier ISA isolation across every x86-64 SIMD leaf TU
   (``SSSE3``, ``AVX128``, ``AVX2``, ``AVX2_GFNI``, ``AVX512``, ``AVX512_GFNI``):
   - Zero cross-tier instruction leakage (raw VEX/EVEX prefix + mnemonic checks,
     including register-source ``vbroadcastss``/``vbroadcastsd`` on ``AVX128``,
     EVEX.128 ``vpclmulqdq`` on ``AVX512``, and AVX-VNNI/IFMA/FP16/VBMI/etc. across all tiers).
   - Zero executable ``.text`` COMDAT groups and zero defined ``WEAK``/``UNIQUE`` ``FUNC``
     symbols in SIMD leaf objects.
4. Zero ``.init_array`` / ``.ctors`` static constructors across all library objects.
5. Production Hooks-OFF symbol hygiene (``--hooks-off``, or auto-detected from
   ``CMakeCache.txt`` when ``CHEETAH_RATELESS_BUILD_TESTS=OFF`` / ``BUILD_TESTING=OFF``):
   - Zero test-hook / whitebox / diagnostic symbols across all ``.o``, ``.a``, and ``.so`` artifacts.
6. C99 ABI export & runtime-import verification on ``libserval.so``:
   - Dynamic defined exports match ``include/serval/serval_c.h`` AND ``cmake/c_api.cmake``
     1-to-1 (zero missing, zero extra, zero non-``serval_*`` leaks, zero GNU IFUNC).
   - Zero C++ exception / RTTI / ``atomic_wait`` / static-guard dynamic runtime imports.
7. Optional linked-ELF verification (``--check-linked-elfs``) ensuring no SIMD/EVEX
   instruction leaks into non-SIMD-leaf functions in ``libserval.so`` (requiring > 0 decoded insns).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# x86-64 Instruction & Raw-Byte Decoding Helpers
# ---------------------------------------------------------------------------

INSN_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\t([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.*)$"
)
SYM_HDR_RE = re.compile(r"^[0-9a-fA-F]+ <(.+)>:$")

ASM_PREFIXES = frozenset({
    "lock", "rep", "repe", "repz", "repne", "repnz",
    "data16", "data32", "addr32", "addr16",
    "rex", "rex.w", "rex.r", "rex.x", "rex.b",
    "rex.wr", "rex.wx", "rex.wb", "rex.rx", "rex.rb", "rex.xb",
    "rex.wrx", "rex.wrb", "rex.wxb", "rex.rxb", "rex.wrxb",
    "bnd", "notrack", "{vex}", "{vex2}", "{vex3}", "{evex}",
    "{disp8}", "{disp32}", "cs", "ds", "es", "fs", "gs", "ss",
})

SEG_ADDR_PREFIXES = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67})
LEGACY_PREFIXES = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3})

EVEX_OPERAND_RE = re.compile(
    r"%zmm\d+|%k[0-7]\b|\{k[0-7]\}|\{z\}|\{evex\}|%[xy]mm(?:1[6-9]|2\d|3[01])\b"
)
YMM_OPERAND_RE = re.compile(r"%ymm\d+")

BMI_NO_TZCNT_RE = re.compile(
    r"^(?:lzcnt|andn|bextr|blsi|blsmsk|blsr|bzhi|"
    r"mulx|pdep|pext|rorx|sarx|shlx|shrx)[bwlq]?$"
)
TZCNT_RE = re.compile(r"^tzcnt[wlq]?$")
POPCNT_RE = re.compile(r"^popcnt[wlq]?$")

# Extensions never probed or enabled on any Serval x86-64 tier
MISC_NON_BASELINE_RE = re.compile(
    r"^(?:movbe[wlq]?|adcx[lq]?|adox[lq]?|rdrand[wlq]?|rdseed[wlq]?|"
    r"cmpxchg16b|sha[0-9a-z]+|v?aes[a-z0-9]+|"
    r"extrq|insertq|movntss|movntsd|"
    r"rdfsbase[lq]?|rdgsbase[lq]?|wrfsbase[lq]?|wrgsbase[lq]?|"
    r"clflushopt|clwb|clzero|cldemote|rdpid|rdpru|invpcid|"
    r"xbegin|xend|xtest|xabort|movdiri|movdir64b|"
    r"prefetchwt1|prefetchw|pconfig|enclu|encls|enclv|"
    r"wbnoinvd|tpause|umwait|umonitor|serialize|enqcmd|enqcmds|"
    r"rdssp[dq]|incssp[dq]|monitorx|mwaitx)$"
)

# Extra instructions forbidden specifically on strict x86-64 BASELINE (matching cheetah_rateless_cpu.cpp)
BASELINE_EXTRA_FORBIDDEN_RE = re.compile(r"^(?:lahf|sahf|monitor|mwait)$")

SSE3_RE = re.compile(
    r"^(?:movddup|movshdup|movsldup|addsubp[sd]|haddp[sd]|hsubp[sd]|"
    r"lddqu|fisttp(?:s|l|ll|q)?|monitor|mwait)$"
)
SSSE3_RE = re.compile(
    r"^(?:pshufb|palignr|phadd(?:w|d|sw)|phsub(?:w|d|sw)|"
    r"pmaddubsw|pmulhrsw|psign[bwd]|pabs[bwd])$"
)
PCLMUL_RE = re.compile(r"^v?pclmul[a-z0-9]*$")
SSE4_RE = re.compile(
    r"^(?:movntdqa|pblendvb|pblendw|blendp[sd]|blendvp[sd]|ptest|pcmpeqq|pcmpgtq|packusdw|"
    r"pmov[sz]x(?:bw|bd|bq|wd|wq|dq)|pextr[bdq]|pinsr[bdq]|"
    r"pmax(?:sb|sd|uw|ud)|pmin(?:sb|sd|uw|ud)|pmuldq|pmulld|phminposuw|mpsadbw|"
    r"dpp[sd]|round[ps][sd]|insertps|extractps|crc32[bwlq]?|pcmp[ei]str[im])$"
)
GFNI_RE = re.compile(r"^v?gf2p8(?:mulb|affineqb|affineinvqb)$")
FMA_F16C_RE = re.compile(
    r"^(?:v?fmadd[0-9a-z]*|v?fmsub[0-9a-z]*|v?fnmadd[0-9a-z]*|v?fnmsub[0-9a-z]*|"
    r"v?fmaddsub[0-9a-z]*|v?fmsubadd[0-9a-z]*|vcvtph2ps|vcvtps2ph)$"
)

# True AVX2-only instructions (even when using 128-bit XMM operands; valid AVX1 XMM ops excluded)
AVX2_ONLY_128_RE = re.compile(
    r"^(?:vpbroadcast[bwdq]|vbroadcasti128|vextracti128|vinserti128|"
    r"vperm(?:q|d|2i128)|vpmaskmov[dq]|vpsllv[dq]|vpsrlv[dq]|vpsravd|"
    r"vpgather[dq][dq]|vgather[dq]p[sd]|vpblendd)$"
)

# Unauthorized AVX/AVX-512 subsets outside F+BW+VL+DQ (+GFNI+VPCLMULQDQ where enabled):
# VBMI, VBMI2, BITALG, VNNI / AVX-VNNI / VNNI-INT8/16, IFMA / AVX-IFMA, BF16,
# AVX-NE-CONVERT, VP2INTERSECT, VPOPCNTDQ, VAES, and AVX512-FP16
# (legacy F16C vcvtps2ph / vcvtph2ps remain handled by FMA_F16C_RE).
FORBIDDEN_EXTENDED_SIMD_RE = re.compile(
    r"^(?:vperm[ti]2b|vpermb|vpmultishiftqb|vpshufbitqmb|vpcompress[bw]|vpexpand[bw]|"
    r"vpshld[wdq]?|vpshrd[wdq]?|vpshldv[wdq]|vpshrdv[wdq]|"
    r"vpdp(?:busd|wssd|bsud|buud|bssd|wusd|wsud|wuud)s?|"
    r"vdpbf16ps|vcvtne[a-z0-9]*|vbcstne[a-z0-9]*|vpmadd52[hl]uq|"
    r"vp2intersect[dq]|vpopcnt[bwdq]|vaes[a-z0-9]*|"
    r"vmov(?:w|sh)|"
    r"v(?:add|sub|mul|div|sqrt|min|max|cmp|comi|ucomi|"
    r"rcp|rsqrt|reduce|rndscale|scalef|getexp|getmant|fpclass)[ps]h|"
    r"v(?:fmadd|fmsub|fnmadd|fnmsub|fmaddsub|fmsubadd)(?:132|213|231)[ps]h|"
    r"vf(?:c|nc)?(?:madd|mul)c[ps]h|"
    r"vcvt(?:t?ph2(?:u?w|u?dq|u?qq|pd|psx)|t?sh2[a-z0-9]+|"
    r"(?:u?w|u?dq|u?qq|pd)2ph|[a-z0-9]+2phx|(?:sd|ss|si|usi)2sh))$"
)

# Production Hooks-OFF forbidden symbols (matches every CHEETAH_RATELESS_ENABLE_TEST_HOOKS symbol)
HOOK_SYMBOL_RE = re.compile(
    r"(?:"
    r"AlignedAllocTestHooks|set_aligned_alloc_test_hooks|"
    r"g_alloc_fail_hook|g_advise_hook|"
    r"g_fountain_diag_|fountain_diag_|g_enc_diag_|enc_diag_|"
    r"g_test_residual_step3_cap_bytes|g_test_cauchy_matmul_cap_bytes|"
    r"fountain_set_test_|"
    r"stream_encoder_test_|stream_decoder_diag|g_stream_diag_|"
    r"fountain_decoder_test_|fountain_encoder_test_|"
    r"serval_c_test_|g_test_pool_|g_test_dispatch_|TestDispatchObserverFn|"
    r"test_build_gf16_log_exp_tables|test_eval_multipoint_bostan_limit_gf32|"
    r"ScopedIsaOverride|set_isa_override|test_hook"
    r")"
)

ALLOWED_CXA_UNDEF = frozenset({
    "__cxa_finalize",
    "__cxa_atexit",
    "__cxa_thread_atexit",
})
FORBIDDEN_SHARED_UNDEF_EXACT = frozenset({
    "__throw_system_error",
    "__gxx_personality_v0",
    "__dynamic_cast",
})
FORBIDDEN_SHARED_UNDEF_PREFIXES = (
    "_ZTI",
    "_ZTVN10__cxxabiv1",
)
FORBIDDEN_SHARED_UNDEF_SUBSTRINGS = (
    "atomic_wait",
    "__throw_",
)

IGNORED_LINKER_DYNSYMS = frozenset({"_init", "_fini", "_edata", "_end", "__bss_start"})

VALID_TIERS = frozenset({
    "BASELINE", "SSSE3", "AVX128", "AVX2", "AVX2_GFNI", "AVX512", "AVX512_GFNI", "NEON",
})


def run_cmd(cmd: Sequence[str]) -> str:
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)


def parse_mnemonic(code_str: str) -> str:
    toks = code_str.split()
    i = 0
    while i < len(toks) and toks[i].lower() in ASM_PREFIXES:
        i += 1
    return toks[i].lower() if i < len(toks) else ""


def strip_seg_addr(raw: List[int]) -> int:
    i = 0
    while i < len(raw) and raw[i] in SEG_ADDR_PREFIXES:
        i += 1
    return i


def has_vex_prefix(raw: List[int]) -> bool:
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] in (0xC4, 0xC5)


def has_evex_prefix(raw: List[int]) -> bool:
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] == 0x62


def has_three_byte_escape(raw: List[int]) -> bool:
    """Detect legacy 0F 38 / 0F 3A opcodes (all SSSE3 or newer, never SSE2)."""
    if has_vex_prefix(raw) or has_evex_prefix(raw):
        return False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] in (0x38, 0x3A)


def has_raw_f3_0f_opcode(raw: List[int], opcode: int) -> bool:
    """Match F3 [66] [REX] 0F <opcode> (e.g. 0xBC=tzcnt, 0xBD=lzcnt, 0xB8=popcnt)."""
    has_f3 = False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        if raw[i] == 0xF3:
            has_f3 = True
        i += 1
    if not has_f3:
        return False
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] == opcode


def is_sse4_pextrw(raw: List[int]) -> bool:
    """SSE4.1 memory-destination pextrw is 66 [REX] 0F 3A 15; SSE2 reg-dest is 66 [REX] 0F C5."""
    if has_vex_prefix(raw) or has_evex_prefix(raw):
        return False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 2) < len(raw) and raw[i] == 0x0F and raw[i + 1] == 0x3A and raw[i + 2] == 0x15


# ---------------------------------------------------------------------------
# Manifest Extraction (CMakeLists.txt + cmake/*.cmake + serval_c.h)
# ---------------------------------------------------------------------------

def parse_tu_manifest(source_dir: Path) -> Dict[str, str]:
    """Return mapping of source basename (e.g. 'fountain_decoder.cpp') -> ISA tier."""
    cmake_files = [source_dir / "CMakeLists.txt"] + sorted((source_dir / "cmake").glob("*.cmake"))
    call_re = re.compile(r"cheetah_rateless_add_sources\s*\(([^)]*)\)", re.S)
    manifest: Dict[str, str] = {"serval_c.cpp": "BASELINE"}

    for cf in cmake_files:
        if not cf.is_file():
            continue
        cleaned_lines = [re.sub(r"#.*$", "", ln) for ln in cf.read_text(encoding="utf-8").splitlines()]
        text = "\n".join(cleaned_lines)
        for m in call_re.finditer(text):
            tokens = m.group(1).split()
            if not tokens:
                continue
            tier = "BASELINE"
            idx = 0
            if len(tokens) >= 2 and tokens[0] == "ISA":
                tier = tokens[1]
                idx = 2
            if tier not in VALID_TIERS:
                continue
            for tok in tokens[idx:]:
                tok = tok.strip('"').strip("'")
                if not tok or tok.startswith("$") or not tok.endswith((".cpp", ".cc", ".c")):
                    continue
                bn = os.path.basename(tok)
                if bn in manifest and manifest[bn] != tier:
                    raise RuntimeError(f"Conflicting ISA tier for {bn}: {manifest[bn]} vs {tier}")
                manifest[bn] = tier
    return manifest


def parse_header_c_exports(header_path: Path) -> List[str]:
    text = header_path.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    syms = re.findall(
        r"\bSERVAL_C_API\b[^;{}]*?\bSERVAL_CALL\s+(serval_[A-Za-z0-9_]+)\s*\(",
        text,
        flags=re.S,
    )
    if len(syms) != len(set(syms)):
        dups = sorted(s for s in set(syms) if syms.count(s) > 1)
        raise RuntimeError(f"Duplicate SERVAL_C_API declarations in {header_path}: {dups}")
    return sorted(syms)


def parse_cmake_c_manifest(cmake_path: Path) -> List[str]:
    text = cmake_path.read_text(encoding="utf-8")
    text = re.sub(r"#.*$", "", text, flags=re.M)
    syms: Set[str] = set()
    found_any = False

    for m in re.finditer(r"set\s*\(\s*_serval_c_exported_symbols\b(.*?)\)", text, flags=re.S):
        found_any = True
        syms.update(re.findall(r"\b(serval_[A-Za-z0-9_]+)\b", m.group(1)))

    for m in re.finditer(
        r"list\s*\(\s*APPEND\s+_serval_c_exported_symbols\b(.*?)\)", text, flags=re.S
    ):
        found_any = True
        syms.update(re.findall(r"\b(serval_[A-Za-z0-9_]+)\b", m.group(1)))

    if not found_any:
        raise RuntimeError(f"Could not find _serval_c_exported_symbols in {cmake_path}")
    return sorted(syms)


def detect_hooks_off_from_cache(build_dir: Path) -> Optional[bool]:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    text = cache.read_text(encoding="utf-8", errors="replace")
    m_tests = re.search(r"^CHEETAH_RATELESS_BUILD_TESTS:BOOL=(\w+)\s*$", text, re.M)
    m_bt = re.search(r"^BUILD_TESTING:BOOL=(\w+)\s*$", text, re.M)
    off_vals = {"OFF", "FALSE", "0", "NO"}
    if m_tests and m_tests.group(1).upper() in off_vals:
        return True
    if m_bt and m_bt.group(1).upper() in off_vals:
        return True
    if m_tests:
        return False
    return None


def find_artifact(build_dir: Path, name: str, config: Optional[str]) -> Optional[Path]:
    """Locate a built library artifact in single-config or Ninja Multi-Config build trees."""
    if config:
        cand = build_dir / config / name
        return cand if cand.is_file() else None
    cand = build_dir / name
    if cand.is_file():
        return cand
    matches = sorted(p for p in build_dir.glob(f"*/{name}") if p.is_file())
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple multi-config copies of {name} found under {build_dir}: "
            f"{[str(m.relative_to(build_dir)) for m in matches]}; pass --config <CFG>"
        )
    return None


def discover_objects(build_dir: Path, config: Optional[str]) -> List[Path]:
    """Discover library .o files for single-config or Ninja Multi-Config build trees."""
    target_dirs = [
        build_dir / "CMakeFiles" / "cheetah_rateless.dir",
        build_dir / "CMakeFiles" / "serval_c.dir",
        build_dir / "CMakeFiles" / "serval_shared.dir",
    ]
    objs: List[Path] = []
    found_config_dir = False
    for td in target_dirs:
        if not td.is_dir():
            continue
        if config:
            cfg_dir = td / config
            if cfg_dir.is_dir():
                found_config_dir = True
                objs.extend(sorted(cfg_dir.rglob("*.o")))
        else:
            objs.extend(sorted(td.rglob("*.o")))
    if config and not found_config_dir:
        raise RuntimeError(
            f"Requested --config '{config}' not found under {build_dir}/CMakeFiles/*.dir/{config}"
        )
    return objs


def verify_x86_64_elf(path: Path) -> bool:
    hdr = run_cmd(["readelf", "-h", str(path)])
    return "Advanced Micro Devices X86-64" in hdr or "X86-64" in hdr


# ---------------------------------------------------------------------------
# Per-Instruction Tier Validator
# ---------------------------------------------------------------------------

def check_instruction(tier: str, raw: List[int], mnem: str, code: str) -> Optional[str]:
    is_vex = has_vex_prefix(raw)
    is_evex = has_evex_prefix(raw) or bool(EVEX_OPERAND_RE.search(code))
    has_ymm = bool(YMM_OPERAND_RE.search(code))
    has_tzcnt_raw = has_raw_f3_0f_opcode(raw, 0xBC)
    has_lzcnt_raw = has_raw_f3_0f_opcode(raw, 0xBD)
    has_popcnt_raw = has_raw_f3_0f_opcode(raw, 0xB8)

    # All tiers forbid BMI1(non-rep-bsf)/BMI2/LZCNT/MOVBE/AES/VAES/SHA/ADX/RDRND/RDSEED/
    # CMPXCHG16B/SSE4a/FSGSBASE and unauthorized AVX/AVX-512 subsets (VNNI/IFMA/FP16/VBMI/etc.).
    if BMI_NO_TZCNT_RE.match(mnem) or has_lzcnt_raw:
        return f"forbidden BMI/LZCNT instruction '{mnem}'"
    if MISC_NON_BASELINE_RE.match(mnem):
        return f"forbidden non-baseline extension '{mnem}'"
    if FORBIDDEN_EXTENDED_SIMD_RE.match(mnem):
        return f"forbidden unauthorized SIMD extension '{mnem}' in {tier} TU"

    if tier == "BASELINE":
        if has_tzcnt_raw or TZCNT_RE.match(mnem):
            return "forbidden literal tzcnt (f3 0f bc) in BASELINE TU"
        if has_popcnt_raw or POPCNT_RE.match(mnem):
            return f"forbidden popcnt in BASELINE TU ('{mnem}')"
        if BASELINE_EXTRA_FORBIDDEN_RE.match(mnem):
            return f"forbidden non-baseline instruction '{mnem}' in BASELINE TU"
        if is_evex:
            return "forbidden EVEX/AVX-512 instruction in BASELINE TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction in BASELINE TU ('{mnem}')"
        if has_three_byte_escape(raw):
            return f"forbidden 0F 38/0F 3A (SSSE3+) opcode in BASELINE TU ('{mnem}')"
        if (
            SSE3_RE.match(mnem)
            or SSSE3_RE.match(mnem)
            or SSE4_RE.match(mnem)
            or PCLMUL_RE.match(mnem)
            or GFNI_RE.match(mnem)
            or FMA_F16C_RE.match(mnem)
            or (mnem == "pextrw" and is_sse4_pextrw(raw))
        ):
            return f"forbidden SSE3+ instruction in BASELINE TU ('{mnem}')"
        return None

    if tier == "SSSE3":
        if has_tzcnt_raw or TZCNT_RE.match(mnem):
            return "forbidden tzcnt/rep-bsf in SSSE3 TU"
        if has_popcnt_raw or POPCNT_RE.match(mnem):
            return "forbidden popcnt in SSSE3 TU"
        if is_evex:
            return "forbidden EVEX instruction in SSSE3 TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction in SSSE3 TU ('{mnem}')"
        if GFNI_RE.match(mnem) or SSE4_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden SSE4+/GFNI/FMA instruction in SSSE3 TU ('{mnem}')"
        if mnem == "pextrw" and is_sse4_pextrw(raw):
            return "forbidden SSE4.1 pextrw in SSSE3 TU"
        return None

    if tier == "AVX128":
        if has_tzcnt_raw or TZCNT_RE.match(mnem):
            return "forbidden tzcnt/rep-bsf in AVX128 TU"
        if is_evex:
            return "forbidden EVEX instruction in AVX128 TU"
        if has_ymm:
            return "forbidden 256-bit YMM register in AVX128 TU"
        if GFNI_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden GFNI/FMA/F16C instruction in AVX128 TU ('{mnem}')"
        if AVX2_ONLY_128_RE.match(mnem):
            return f"forbidden AVX2-only instruction in AVX128 TU ('{mnem}')"
        # Register-source vbroadcastss/vbroadcastsd requires AVX2; AVX1 only supports memory source.
        if mnem in ("vbroadcastss", "vbroadcastsd") and "(" not in code:
            return f"forbidden AVX2 register-source '{mnem}' in AVX128 TU"
        if PCLMUL_RE.match(mnem) and (has_ymm or is_evex):
            return "forbidden VPCLMULQDQ in AVX128 TU"
        return None

    if tier == "AVX2":
        if is_evex:
            return "forbidden EVEX instruction in AVX2 TU"
        if GFNI_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden GFNI/FMA/F16C instruction in AVX2 TU ('{mnem}')"
        if PCLMUL_RE.match(mnem) and (has_ymm or is_evex):
            return "forbidden 256-bit/EVEX vpclmulqdq in AVX2 TU"
        # Note: CPUID gates AVX2+ on has_bmi1 (src/cheetah_rateless_cpu.cpp) and Clang -mtune=znver5
        # emits `rep bsf` (f3 [66] [REX] 0f bc, disassembled as tzcnt) in AVX2+ leaf TUs.
        return None

    if tier == "AVX2_GFNI":
        if is_evex:
            return "forbidden EVEX instruction in AVX2_GFNI TU"
        if FMA_F16C_RE.match(mnem):
            return f"forbidden FMA/F16C instruction in AVX2_GFNI TU ('{mnem}')"
        return None

    if tier == "AVX512":
        if GFNI_RE.match(mnem):
            return f"forbidden GFNI instruction in AVX512 TU ('{mnem}')"
        # Both 256/512-bit AND EVEX.128 vpclmulqdq require VPCLMULQDQ (only VEX.128 is PCLMULQDQ).
        if PCLMUL_RE.match(mnem) and (has_ymm or is_evex):
            return "forbidden VPCLMULQDQ (wide or EVEX.128) in AVX512 TU"
        return None

    if tier == "AVX512_GFNI":
        return None

    return f"unsupported audit tier '{tier}'"


# ---------------------------------------------------------------------------
# Main Audit Pipeline
# ---------------------------------------------------------------------------

def object_source_basename(obj_path: Path) -> str:
    name = obj_path.name
    if name.endswith(".o"):
        name = name[:-2]
    return name


def audit_object(obj_path: Path, tier: str, errors: List[str], verbose: bool) -> Tuple[int, int]:
    """Audit one ELF .o file for LTO/section hygiene and per-tier instruction purity."""
    rel_label = f"{obj_path.parent.name}/{obj_path.name}"
    if not verify_x86_64_elf(obj_path):
        errors.append(f"{rel_label}: expected x86-64 ELF object")
        return 0, 0

    # 1. Reject slim LTO bitcode objects & static constructors (.init_array/.ctors)
    sec = run_cmd(["readelf", "-SW", str(obj_path)])
    if re.search(r"\.(?:gnu\.lto_|llvm\.lto)\S*", sec):
        errors.append(f"{rel_label} ({tier}): contains LTO bitcode section (.gnu.lto_/.llvm.lto)")
    if re.search(r"\.(?:init_array|ctors)\b", sec):
        errors.append(f"{rel_label} ({tier}): contains static constructor (.init_array/.ctors)")

    # 2. SIMD leaves: zero executable .text COMDAT groups & zero WEAK/UNIQUE defined FUNC
    if tier != "BASELINE":
        grp = run_cmd(["readelf", "-gW", str(obj_path)])
        for line in grp.splitlines():
            if ".text" in line:
                errors.append(f"{rel_label} ({tier}): executable .text COMDAT group: {line.strip()}")
                break
        syms = run_cmd(["readelf", "-Ws", str(obj_path)])
        for line in syms.splitlines():
            parts = line.split()
            if len(parts) >= 8 and parts[3] == "FUNC" and parts[4] in ("WEAK", "UNIQUE") and parts[6] != "UND":
                errors.append(f"{rel_label} ({tier}): weak/unique FUNC symbol: {line.strip()}")
                break

    # 3. Full disassembly instruction + raw-byte purity check
    dis = run_cmd(["objdump", "-d", "--show-raw-insn", "--insn-width=16", str(obj_path)])
    insn_count = 0
    bad_count = 0
    for line in dis.splitlines():
        m = INSN_RE.match(line)
        if not m:
            continue
        raw = [int(b, 16) for b in m.group(1).split()]
        code = m.group(2).split("#")[0].split("<")[0].strip()
        mnem = parse_mnemonic(code)
        if not mnem:
            continue
        if mnem in ("(bad)", ".byte"):
            bad_count += 1
            if bad_count <= 5:
                errors.append(f"{rel_label} ({tier}): unrecognized/bad instruction encoding '{mnem}': {line.strip()}")
            continue
        insn_count += 1
        reason = check_instruction(tier, raw, mnem, code)
        if reason is not None:
            bad_count += 1
            if bad_count <= 5:
                errors.append(f"{rel_label} ({tier}): {reason}: {line.strip()}")

    if insn_count == 0:
        errors.append(f"{rel_label} ({tier}): decoded 0 machine instructions (empty/corrupt/slim-LTO object?)")

    if verbose:
        print(f"  [{tier:11s}] {obj_path.name:32s} insns={insn_count:7d} violations={bad_count}")
    return insn_count, bad_count


def audit_hooks_off_symbols(artifacts: Iterable[Path], errors: List[str]) -> int:
    checked = 0
    for art in artifacts:
        if not art.is_file():
            continue
        checked += 1
        out = run_cmd(["nm", "-C", str(art)])
        if art.suffix == ".so" or ".so." in art.name:
            out += "\n" + run_cmd(["nm", "-D", "-C", str(art)])
        hits = [ln.strip() for ln in out.splitlines() if HOOK_SYMBOL_RE.search(ln)]
        for h in hits[:5]:
            errors.append(f"Hooks-OFF violation in {art.name}: {h}")
    return checked


def audit_shared_library(
    so_path: Path,
    header_exports: List[str],
    cmake_exports: List[str],
    errors: List[str],
    verbose: bool,
) -> int:
    if header_exports != cmake_exports:
        only_hdr = sorted(set(header_exports) - set(cmake_exports))
        only_cm = sorted(set(cmake_exports) - set(header_exports))
        errors.append(
            f"serval_c.h ({len(header_exports)}) vs cmake/c_api.cmake ({len(cmake_exports)}) "
            f"manifest drift! only_hdr={only_hdr[:5]} only_cmake={only_cm[:5]}"
        )

    nm_dyn = run_cmd(["nm", "-D", "--defined-only", str(so_path)])
    defined_serval: List[str] = []
    non_serval: List[str] = []
    for line in nm_dyn.splitlines():
        cols = line.split()
        if len(cols) >= 3 and cols[1] in ("T", "W", "D", "R", "B", "V", "u", "i", "I"):
            sym = cols[2].split("@")[0]
            if cols[1] in ("i", "I"):
                non_serval.append(f"{cols[1]} {sym}")
                continue
            if sym in IGNORED_LINKER_DYNSYMS:
                continue
            if cols[1] == "T" and sym.startswith("serval_"):
                defined_serval.append(sym)
            else:
                non_serval.append(f"{cols[1]} {sym}")

    defined_serval.sort()
    if defined_serval != header_exports:
        missing = sorted(set(header_exports) - set(defined_serval))
        extra = sorted(set(defined_serval) - set(header_exports))
        errors.append(
            f"{so_path.name}: export mismatch (got {len(defined_serval)}, expected {len(header_exports)}); "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    if non_serval:
        errors.append(f"{so_path.name}: unexpected non-serval/IFUNC dynamic exports: {non_serval[:10]}")

    nm_undef = run_cmd(["nm", "-D", "-u", str(so_path)])
    bad_undef: List[str] = []
    for line in nm_undef.splitlines():
        cols = line.split()
        if not cols:
            continue
        sym = cols[-1].split("@")[0]
        if (
            (sym.startswith("__cxa_") and sym not in ALLOWED_CXA_UNDEF)
            or sym in FORBIDDEN_SHARED_UNDEF_EXACT
            or any(sym.startswith(pfx) for pfx in FORBIDDEN_SHARED_UNDEF_PREFIXES)
            or any(sub in sym for sub in FORBIDDEN_SHARED_UNDEF_SUBSTRINGS)
        ):
            bad_undef.append(sym)
    for bad in sorted(set(bad_undef)):
        errors.append(f"{so_path.name}: forbidden dynamic C++ runtime/RTTI import '{bad}'")

    if verbose:
        print(
            f"  [SHARED ABI ] {so_path.name:32s} exports={len(defined_serval)}/{len(header_exports)} "
            f"non_serval={len(non_serval)} bad_undef={len(bad_undef)}"
        )
    return len(defined_serval)


def audit_linked_elf(
    elf_path: Path,
    simd_objs_by_tier: Dict[str, List[Path]],
    errors: List[str],
    verbose: bool,
) -> int:
    """Verify no SIMD/EVEX instructions leaked into non-SIMD-leaf functions in a linked ELF."""
    allowed_simd_syms: Set[str] = set()
    allowed_evex_syms: Set[str] = set()
    for tier, objs in simd_objs_by_tier.items():
        for obj in objs:
            nm_out = run_cmd(["nm", "-C", "--defined-only", str(obj)])
            for line in nm_out.splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                    allowed_simd_syms.add(parts[2])
                    if tier in ("AVX512", "AVX512_GFNI"):
                        allowed_evex_syms.add(parts[2])

    dis = run_cmd(["objdump", "-d", "-C", "--show-raw-insn", "--insn-width=16", str(elf_path)])
    cur_sym = ""
    insn_count = 0
    leaks = 0
    for line in dis.splitlines():
        mh = SYM_HDR_RE.match(line)
        if mh:
            cur_sym = mh.group(1)
            continue
        if cur_sym.endswith("@plt") or cur_sym in (
            "_init", "_fini", "_start",
            "deregister_tm_clones", "register_tm_clones", "__do_global_dtors_aux", "frame_dummy",
        ):
            continue
        m = INSN_RE.match(line)
        if not m:
            continue
        raw = [int(b, 16) for b in m.group(1).split()]
        code = m.group(2).split("#")[0].split("<")[0].strip()
        mnem = parse_mnemonic(code)
        if not mnem:
            continue
        if mnem in ("(bad)", ".byte"):
            leaks += 1
            if leaks <= 5:
                errors.append(f"{elf_path.name}: unrecognized/bad instruction encoding '{mnem}' in <{cur_sym}>: {line.strip()}")
            continue
        insn_count += 1
        base_sym = re.sub(r"\.(?:cold|part|isra|constprop).*$", "", cur_sym)
        if has_evex_prefix(raw) or EVEX_OPERAND_RE.search(code):
            if cur_sym not in allowed_evex_syms and base_sym not in allowed_evex_syms:
                leaks += 1
                if leaks <= 5:
                    errors.append(f"{elf_path.name}: EVEX leaked outside AVX-512 leaf in <{cur_sym}>: {line.strip()}")
            continue
        if cur_sym in allowed_simd_syms or base_sym in allowed_simd_syms:
            continue
        reason = check_instruction("BASELINE", raw, mnem, code)
        if reason is not None:
            leaks += 1
            if leaks <= 5:
                errors.append(f"{elf_path.name}: {reason} in <{cur_sym}>: {line.strip()}")

    if insn_count == 0:
        errors.append(f"{elf_path.name}: decoded 0 machine instructions in linked ELF")
    if verbose:
        print(f"  [LINKED ELF ] {elf_path.name:32s} insns={insn_count:7d} leaks={leaks}")
    return insn_count


def run_audit(args: argparse.Namespace) -> int:
    for tool in ("objdump", "readelf", "nm"):
        if shutil.which(tool) is None:
            print(f"ERROR: required binutils tool '{tool}' not found on PATH", file=sys.stderr)
            return 2

    build_dir = args.build_dir.resolve()
    source_dir = args.source_dir.resolve()
    if not build_dir.is_dir():
        print(f"ERROR: build directory does not exist: {build_dir}", file=sys.stderr)
        return 2

    manifest = parse_tu_manifest(source_dir)
    expected_baseline = sorted(k for k, v in manifest.items() if v == "BASELINE")
    expected_x86_simd = sorted(k for k, v in manifest.items() if v not in ("BASELINE", "NEON"))
    if len(expected_baseline) < 13:
        print(
            f"ERROR: expected >=13 baseline TUs in CMake manifest, parsed {len(expected_baseline)}: {expected_baseline}",
            file=sys.stderr,
        )
        return 2
    if len(expected_x86_simd) < 8:
        print(
            f"ERROR: expected >=8 x86-64 SIMD TUs in CMake manifest, parsed {len(expected_x86_simd)}: {expected_x86_simd}",
            file=sys.stderr,
        )
        return 2

    objs = discover_objects(build_dir, args.config)
    if not objs:
        print(
            f"ERROR: no library .o files found under {build_dir}/CMakeFiles/{{cheetah_rateless,serval_c,serval_shared}}.dir",
            file=sys.stderr,
        )
        return 2

    errors: List[str] = []
    seen_baseline_sources: Set[str] = set()
    seen_simd_sources: Set[str] = set()
    simd_objs_by_tier: Dict[str, List[Path]] = {}
    baseline_obj_count = 0
    simd_obj_count = 0
    total_insns = 0

    for obj in objs:
        src_bn = object_source_basename(obj)
        tier = manifest.get(src_bn)
        if tier is None:
            errors.append(f"Unclassified library object file (update CMake manifest): {obj}")
            continue
        if tier == "NEON":
            errors.append(f"Unexpected NEON object in x86-64 build: {obj}")
            continue
        insns, _ = audit_object(obj, tier, errors, args.verbose)
        total_insns += insns
        if tier == "BASELINE":
            baseline_obj_count += 1
            seen_baseline_sources.add(src_bn)
        else:
            simd_obj_count += 1
            seen_simd_sources.add(src_bn)
            simd_objs_by_tier.setdefault(tier, []).append(obj)

    missing_baseline = sorted(set(expected_baseline) - seen_baseline_sources)
    if missing_baseline:
        errors.append(f"Missing expected baseline TUs in {build_dir}: {missing_baseline}")
    missing_simd = sorted(set(expected_x86_simd) - seen_simd_sources)
    if missing_simd:
        errors.append(f"Missing expected x86-64 SIMD leaf TUs in {build_dir}: {missing_simd}")

    # Hooks-OFF check (explicit flag OR auto-detected from CMakeCache.txt)
    cache_hooks_off = detect_hooks_off_from_cache(build_dir)
    check_hooks_off = args.hooks_off or (cache_hooks_off is True)
    hooks_checked_count = 0
    so_path = find_artifact(build_dir, "libserval.so", args.config)
    if check_hooks_off:
        artifacts: List[Path] = list(objs)
        for extra_name in ("libcheetah_rateless.a", "libserval.a", "libserval.so"):
            p = find_artifact(build_dir, extra_name, args.config)
            if p is not None:
                artifacts.append(p)
        hooks_checked_count = audit_hooks_off_symbols(artifacts, errors)

    # Shared library C99 ABI audit
    header_exports = parse_header_c_exports(source_dir / "include" / "serval" / "serval_c.h")
    cmake_exports = parse_cmake_c_manifest(source_dir / "cmake" / "c_api.cmake")
    shared_export_count = 0
    if so_path is not None:
        shared_export_count = audit_shared_library(
            so_path, header_exports, cmake_exports, errors, args.verbose
        )
        if args.check_linked_elfs:
            audit_linked_elf(so_path, simd_objs_by_tier, errors, args.verbose)
    elif args.require_shared:
        errors.append(f"Required shared library libserval.so not found under {build_dir}")

    if errors:
        print(f"FAIL: Serval ELF ISA audit found {len(errors)} violation(s) in {build_dir}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    hooks_msg = f"hooks_off=verified({hooks_checked_count} artifacts)" if check_hooks_off else "hooks_off=skipped(tests_enabled)"
    abi_msg = f"libserval.so={shared_export_count}/{len(header_exports)} exports" if so_path is not None else "libserval.so=not_built"
    print(
        f"PASS: Serval x86-64 ELF ISA audit clean ({build_dir}) — "
        f"baseline_TUs={len(seen_baseline_sources)}/{len(expected_baseline)} "
        f"({baseline_obj_count} objs, 0 tzcnt/f3-0f-bc, 0 VEX/EVEX/BMI/SIMD), "
        f"simd_leaves={simd_obj_count}/{len(expected_x86_simd)} (0 .text COMDAT, 0 weak FUNC), "
        f"0 .init_array, {hooks_msg}, {abi_msg}, {total_insns:,} insns scanned."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Serval x86-64 ELF baseline/SIMD ISA purity, Hooks-OFF hygiene & C99 ABI."
    )
    parser.add_argument("--build-dir", required=True, type=Path, help="CMake build directory to audit.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of tests/).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional configuration name (e.g. Release, Debug) for Ninja Multi-Config builds.",
    )
    parser.add_argument(
        "--hooks-off",
        action="store_true",
        help="Require zero test-hook/diag symbols across all .o/.a/.so artifacts.",
    )
    parser.add_argument(
        "--require-shared",
        action="store_true",
        help="Fail if libserval.so is not present in --build-dir.",
    )
    parser.add_argument(
        "--check-linked-elfs",
        action="store_true",
        help="Also disassemble libserval.so to verify zero SIMD leakage outside leaf functions.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-object details.")
    args = parser.parse_args(argv)

    try:
        return run_audit(args)
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: command failed ({exc.returncode}): {' '.join(exc.cmd)}", file=sys.stderr)
        if exc.output:
            print(exc.output.strip(), file=sys.stderr)
        return 2
    except (RuntimeError, OSError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
