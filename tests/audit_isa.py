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
import platform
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
    r"ScopedIsaOverride|set_isa_override|test_hook|uep_test_get_pivot_meta"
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
    "BASELINE", "SSSE3", "AVX128", "AVX2", "AVX2_GFNI", "AVX512", "AVX512_GFNI",
    "NEON", "NEON_SHA3",
})
ARM64_SHA3_MNEMONICS = frozenset({"eor3", "bcax", "rax1", "xar"})


# ARMv8.0-A baseline NEON forbidden extensions:
# SHA3 / Crypto (AES, SHA, SM3/4, 64-bit PMULL.1q/.2d) / CRC32 / RCpc / FP16 / SVE / DotProd / I8MM / BF16 / LSE.
# Note: 8-bit AdvSIMD `pmull v*.8h, v*.8b, v*.8b` and `pmull2 v*.8h, v*.16b, v*.16b` ARE mandatory ARMv8.0-A baseline.
ARM64_FORBIDDEN_MNEMONIC_RE = re.compile(
    r"^(?:eor3|bcax|rax1|xar|"
    r"aese|aesd|aesmc|aesimc|"
    r"sha1[a-z0-9]*|sha256[a-z0-9]*|sha512[a-z0-9]*|sm3[a-z0-9]*|sm4[a-z0-9]*|"
    r"crc32c?[bhwx]?|ldapu?r(?:s?[bhw])?|stlur[bh]?|"
    r"sdot|udot|usdot|sudot|smmla|ummla|usmmla|bfdot|bfmmla|bfmlal[bt]?|bfcvt|"
    r"while(?:lo|ls|lt|le|hi|hs|gt|ge)|ptrue|pfalse|rdvl|cnt[bhwdp]|addvl|addpl|"
    r"(?:sq|uq)?(?:inc|dec)[bhwd]|setffr|wrffr|rdffr|ptest|punpk(?:hi|lo)|brk[abnp][as]?|"
    r"cterm(?:eq|ne)|smstart|smstop|zero|[fsub]mop[as]|"
    r"ld(?:add|clr|eor|set|smax|smin|umax|umin)(?:al|a|l)?[bh]?|"
    r"st(?:add|clr|eor|set|smax|smin|umax|umin)l?[bh]?|"
    r"swp(?:al|a|l)?[bh]?|casp?(?:al|a|l)?[bh]?)$"
)
ARM64_SVE_REG_RE = re.compile(
    r"\b(?:z(?:[0-9]|[12][0-9]|3[01])(?:\.[bhsdq])?|p(?:[0-9]|1[0-5])(?:\.[bhsdq])?|"
    r"za[0-9]*[hv]?(?:\.[bhsdq])?|zt0)\b"
)
ARM64_CRYPTO_PMULL_RE = re.compile(r"\.(?:1q|2d)\b")
ARM64_BASE_PMULL_RE = re.compile(r"\.8h\b")
ARM64_FP16_VEC_RE = re.compile(r"\.[48]h\b")
ARM64_FP16_SCALAR_RE = re.compile(r"\bh(?:[0-9]|[12][0-9]|3[01])\b")
ARM64_FP16_BASE_CVT = frozenset({"fcvtl", "fcvtl2", "fcvtn", "fcvtn2"})
ARM64_COMMENT_STRIP_RE = re.compile(r"<[^>]*>|//.*|;.*")
ARM64_INSN_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+[0-9a-fA-F]{2}(?:\s*[0-9a-fA-F]{2}){3}\s+([A-Za-z.<][A-Za-z0-9_.<>]*)(.*)$")
ARM64_LIBGCC_OUTLINE_ATOMICS_RE = re.compile(
    r"^__aarch64_(?:cas|swp|ldadd|ldclr|ldeor|ldset)(?:1|2|4|8|16)?_(?:relax|acq|rel|acq_rel)$"
)


def find_arm64_objdump() -> Optional[str]:
    cands: List[str] = ["llvm-objdump-20", "llvm-objdump", "aarch64-linux-gnu-objdump"]
    if platform.machine().lower() in ("aarch64", "arm64"):
        cands.append("objdump")
    for cand in cands:
        found = shutil.which(cand)
        if found:
            return found
    return None


def audit_arm64_neon_object(
    obj_path: Path,
    errors: List[str],
    verbose: bool,
    allow_sha3: bool = False,
    is_simd_leaf: bool = True,
    allow_target_specific: bool = False,
) -> int:
    """Audit a single AArch64 baseline/NEON/NEON_SHA3 ELF object for ARMv8.0-A (+ optional FEAT_SHA3)
    purity, zero Crypto/PMULL64/SVE/LSE extensions, zero .init_array, and zero COMDAT/weak FUNC."""
    tier_lbl = (
        "NEON_TARGET"
        if allow_target_specific
        else ("NEON_SHA3" if allow_sha3 else ("NEON" if is_simd_leaf else "BASELINE"))
    )
    if not obj_path.is_file():
        errors.append(f"Requested ARM64 object does not exist: {obj_path}")
        return 0
    is_macho = obj_path.read_bytes()[:4] in (
        b"\xcf\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    )
    if is_macho:
        hv = run_cmd(["otool", "-hv", str(obj_path)])
        if "ARM64" not in hv:
            errors.append(f"Requested ARM64 object is not an ARM64 Mach-O object: {obj_path}")
            return 0
        lc = run_cmd(["otool", "-l", str(obj_path)])
        if "__LLVM" in lc and "__bitcode" in lc:
            errors.append(f"Bitcode/LTO section found in ARM64 {tier_lbl} Mach-O object: {obj_path}")
        if "__mod_init_func" in lc:
            errors.append(f"Forbidden __mod_init_func initializer in ARM64 {tier_lbl} Mach-O object: {obj_path}")
        if is_simd_leaf:
            nm_m = run_cmd(["nm", "-m", str(obj_path)])
            for line in nm_m.splitlines():
                if "(__TEXT,__text)" in line and "weak external" in line:
                    errors.append(f"Defined weak external __text symbol in ARM64 {tier_lbl} Mach-O object: {obj_path} ({line.strip()})")
    else:
        hdr = run_cmd(["readelf", "-h", str(obj_path)])
        if "AArch64" not in hdr:
            errors.append(f"Requested ARM64 object is not an AArch64 ELF object: {obj_path}")
            return 0
        sec = run_cmd(["readelf", "-W", "-S", str(obj_path)])
        if ".gnu.lto" in sec or ".llvm.lto" in sec:
            errors.append(f"LTO IR section found in ARM64 {tier_lbl} object: {obj_path}")
        if re.search(r"\.(?:init_array|ctors)\b", sec):
            errors.append(f"Forbidden .init_array/.ctors section in ARM64 {tier_lbl} object: {obj_path}")
        if is_simd_leaf:
            grp = run_cmd(["readelf", "-W", "-g", str(obj_path)])
            if re.search(r"COMDAT group section.*\n(?:[^\n]*\n)*?[^\n]*\.text", grp):
                errors.append(f"Executable .text COMDAT group in ARM64 {tier_lbl} object: {obj_path}")
            syms = run_cmd(["readelf", "-W", "-s", str(obj_path)])
            for line in syms.splitlines():
                toks = line.split()
                if len(toks) >= 8 and toks[3] == "FUNC" and toks[4] in ("WEAK", "UNIQUE") and toks[6] != "UND":
                    errors.append(f"Defined {toks[4]} FUNC '{toks[7]}' in ARM64 {tier_lbl} object: {obj_path}")

    od = find_arm64_objdump()
    if od is None:
        errors.append("No AArch64 disassembler found (need llvm-objdump-20, llvm-objdump, aarch64-linux-gnu-objdump, or native objdump)")
        return 0
    od_flag = "--show-all-symbols" if "llvm-objdump" in Path(od).name else "--special-syms"
    dis = run_cmd([od, "-d", od_flag, str(obj_path)])
    cur_fn = "<unknown>"
    in_data_pool = False
    insn_count = 0
    bad_count = 0
    for line in dis.splitlines():
        if line.startswith("Disassembly of section "):
            in_data_pool = False
            continue
        sm = SYM_HDR_RE.match(line.strip())
        if sm:
            sym = sm.group(1)
            if sym == "$d" or sym.startswith("$d."):
                in_data_pool = True
            elif sym == "$x" or sym.startswith("$x."):
                in_data_pool = False
            else:
                cur_fn = sym
            continue
        im = ARM64_INSN_RE.match(line)
        if not im:
            continue
        mnem = im.group(1).lower()
        if in_data_pool and mnem in (".byte", ".short", ".hword", ".word", ".long", ".quad", ".xword"):
            continue
        insn_count += 1
        if allow_target_specific:
            continue
        rest = im.group(2).lower()
        operands = ARM64_COMMENT_STRIP_RE.sub("", rest)
        bad_pmull = (
            mnem in ("pmull", "pmull2")
            and (ARM64_CRYPTO_PMULL_RE.search(operands) or not ARM64_BASE_PMULL_RE.search(operands))
        )
        bad_fp16 = (mnem.startswith("f") or mnem in ("scvtf", "ucvtf")) and (
            (mnem not in ARM64_FP16_BASE_CVT and bool(ARM64_FP16_VEC_RE.search(operands)))
            or (mnem != "fcvt" and bool(ARM64_FP16_SCALAR_RE.search(operands)))
        )
        bad_unknown = mnem in ("<unknown>", ".inst", ".word") or mnem.startswith("<")
        bad_mnem = bool(ARM64_FORBIDDEN_MNEMONIC_RE.match(mnem)) and not (
            allow_sha3 and mnem in ARM64_SHA3_MNEMONICS
        )
        if bad_unknown or bad_mnem or ARM64_SVE_REG_RE.search(operands) or bad_pmull or bad_fp16:
            if bad_count < 10:
                errors.append(
                    f"ARM64 {tier_lbl} ISA violation in {obj_path} ({cur_fn}): '{mnem}{rest.rstrip()}'"
                )
            bad_count += 1
    if insn_count == 0:
        errors.append(f"ARM64 {tier_lbl} object decoded 0 instructions: {obj_path}")
    elif verbose:
        sha3_note = (
            "target-specific flags enabled"
            if allow_target_specific
            else (
                "FEAT_SHA3 allowed, 0 AES/SHA2/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE"
                if allow_sha3
                else "0 EOR3/SHA3/AES/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE"
            )
        )
        print(f"  [ARM64-{tier_lbl:9s}] {obj_path}: {insn_count:,} insns clean ({sha3_note})")
    return insn_count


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
    """Return normalized_source_relpath -> ISA tier for all streaming library TUs."""
    cmake_files = [source_dir / "CMakeLists.txt"] + sorted((source_dir / "cmake").glob("*.cmake"))
    call_re = re.compile(r"cheetah_rateless_add_sources\s*\(([^)]*)\)", re.S)
    manifest: Dict[str, str] = {
        "src/serval_c.cpp": "BASELINE",
        "src/serval_c_stream.cpp": "BASELINE",
        "src/serval_v2_c.cpp": "BASELINE",
    }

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
                tok = tok.strip('"').strip("'").replace("\\", "/")
                if not tok or tok.startswith("$") or not tok.endswith((".cpp", ".cc", ".c")):
                    continue
                rel = os.path.normpath(tok).replace("\\", "/")
                if rel in manifest and manifest[rel] != tier:
                    raise RuntimeError(f"Conflicting ISA tier for {rel}: {manifest[rel]} vs {tier}")
                manifest[rel] = tier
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
    """Parse _serval_c_v1_exported_symbols (83), _serval_c_v2_exported_symbols (18),
    and _serval_c_exported_symbols (101 union) in a single global source-order pass over
    set() and list(APPEND ...) statements, rejecting unknown tokens, missing lists, or
    duplicate entries before set() conversion."""
    text = cmake_path.read_text(encoding="utf-8")
    text = re.sub(r"#.*$", "", text, flags=re.M)

    tracked = (
        "_serval_c_v1_exported_symbols",
        "_serval_c_v2_exported_symbols",
        "_serval_c_exported_symbols",
    )
    tracked_alt = "|".join(re.escape(v) for v in tracked)
    stmt_re = re.compile(
        rf"\b(?:(set)\s*\(\s*({tracked_alt})\b|(list)\s*\(\s*APPEND\s+({tracked_alt})\b)(.*?)\)",
        flags=re.S,
    )
    var_ref_re = re.compile(r"^\$\{\s*([A-Za-z0-9_]+)\s*\}$")
    sym_tok_re = re.compile(r"^serval_[A-Za-z0-9_]+$")

    vars_map: Dict[str, List[str]] = {}
    for m in stmt_re.finditer(text):
        is_set = m.group(1) is not None
        var_name = m.group(2) if is_set else m.group(4)
        body = m.group(5)
        expanded: List[str] = []
        for raw_tok in body.split():
            tok = raw_tok.strip('"')
            if not tok:
                continue
            vm = var_ref_re.match(tok)
            if vm:
                ref_name = vm.group(1)
                if var_name != "_serval_c_exported_symbols":
                    raise RuntimeError(
                        f"Unexpected variable indirection '${{{ref_name}}}' in {var_name} in {cmake_path}"
                    )
                if ref_name not in vars_map:
                    raise RuntimeError(
                        f"Undefined variable reference '${{{ref_name}}}' in {var_name} in {cmake_path}"
                    )
                expanded.extend(vars_map[ref_name])
            elif sym_tok_re.match(tok):
                expanded.append(tok)
            else:
                raise RuntimeError(
                    f"Unexpected non-serval token '{raw_tok}' in {var_name} in {cmake_path}"
                )
        if is_set or var_name not in vars_map:
            vars_map[var_name] = expanded
        else:
            vars_map[var_name].extend(expanded)

    missing_vars = [v for v in tracked if v not in vars_map]
    if missing_vars:
        raise RuntimeError(
            f"Missing required C ABI export manifest(s) in {cmake_path}: {missing_vars}"
        )

    def check_no_dups(var_name: str, items: List[str]) -> Set[str]:
        seen: Set[str] = set()
        dups: List[str] = []
        for sym in items:
            if sym in seen:
                dups.append(sym)
            seen.add(sym)
        if dups:
            raise RuntimeError(f"Duplicate symbols in {var_name} in {cmake_path}: {sorted(set(dups))}")
        return seen

    v1_syms = check_no_dups("_serval_c_v1_exported_symbols", vars_map["_serval_c_v1_exported_symbols"])
    v2_syms = check_no_dups("_serval_c_v2_exported_symbols", vars_map["_serval_c_v2_exported_symbols"])
    resolved = check_no_dups("_serval_c_exported_symbols", vars_map["_serval_c_exported_symbols"])

    if len(v1_syms) != 83:
        raise RuntimeError(
            f"Expected exact 83 streaming v1 symbols in _serval_c_v1_exported_symbols "
            f"(found {len(v1_syms)}) in {cmake_path}"
        )
    if len(v2_syms) != 18:
        raise RuntimeError(
            f"Expected exact 18 v2 streaming symbols in _serval_c_v2_exported_symbols "
            f"(found {len(v2_syms)}) in {cmake_path}"
        )
    if v1_syms & v2_syms:
        raise RuntimeError(
            f"Overlap between v1 and v2 C ABI manifests: {sorted(v1_syms & v2_syms)}"
        )

    expected_union = v1_syms | v2_syms
    if resolved != expected_union or len(resolved) != 101:
        only_exp = sorted(expected_union - resolved)
        only_got = sorted(resolved - expected_union)
        raise RuntimeError(
            f"_serval_c_exported_symbols must equal exact 101-symbol streaming v1|v2 union "
            f"(found {len(resolved)}, missing={only_exp[:5]}, extra={only_got[:5]}) in {cmake_path}"
        )
    return sorted(resolved)


def detect_cmake_bool_from_cache(build_dir: Path, var_name: str) -> Optional[bool]:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    text = cache.read_text(encoding="utf-8", errors="replace")
    m = re.search(rf"^{re.escape(var_name)}:(?:BOOL|INTERNAL|UNINITIALIZED|STRING)=(.*?)\s*$", text, re.M)
    if not m:
        return None
    val = m.group(1).strip().upper()
    if val in {"ON", "TRUE", "1", "YES", "Y"}:
        return True
    if val in {"", "OFF", "FALSE", "0", "NO", "N"} or val.endswith("-NOTFOUND"):
        return False
    return None


def detect_hooks_off_from_cache(build_dir: Path) -> Optional[bool]:
    bt_tests = detect_cmake_bool_from_cache(build_dir, "CHEETAH_RATELESS_BUILD_TESTS")
    bt_global = detect_cmake_bool_from_cache(build_dir, "BUILD_TESTING")
    if bt_tests is False or bt_global is False:
        return True
    if bt_tests is True:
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


def verify_x86_64_linked_elf(path: Path) -> bool:
    hdr = run_cmd(["readelf", "-h", str(path)])
    is_x86_64 = ("Advanced Micro Devices X86-64" in hdr) or ("X86-64" in hdr)
    is_linked = bool(re.search(r"^\s*Type:\s+(?:EXEC|DYN)\b", hdr, re.M))
    return is_x86_64 and is_linked


def is_macho_file(path: Path) -> bool:
    return path.is_file() and path.read_bytes()[:4] in (
        b"\xcf\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    )


def verify_arm64_linked_elf(path: Path) -> bool:
    if is_macho_file(path):
        hv = run_cmd(["otool", "-hv", str(path)])
        return ("ARM64" in hv) and bool(re.search(r"\b(?:EXECUTE|DYLIB|BUNDLE)\b", hv))
    hdr = run_cmd(["readelf", "-h", str(path)])
    is_arm64 = "AArch64" in hdr
    is_linked = bool(re.search(r"^\s*Type:\s+(?:EXEC|DYN)\b", hdr, re.M))
    return is_arm64 and is_linked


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


VERDEF_SECTION_HDR_RE = re.compile(r"^Version definition section '([^']+)'\s+contains\b")


def parse_verdef_readelf_output(ver_info: str) -> Tuple[bool, int, List[str]]:
    """Parse `readelf -V -W` output strictly for exact `Version definition section '.gnu.version_d'`.

    Rejects suffix/non-canonical version-definition section names (e.g. `.gnu.version_d.extra`),
    non-definition headings (e.g. `Version symbols section`), and unexpected non-BASE version names.
    Returns `(has_serval_verdef, verdef_section_count, bad_verdefs)`.
    """
    in_verdef = False
    verdef_section_count = 0
    has_serval_verdef = False
    bad_verdefs: List[str] = []
    for vline in ver_info.splitlines():
        sline = vline.strip()
        if sline.startswith("Version ") and " section " in sline:
            in_verdef = False
            m_vdef = VERDEF_SECTION_HDR_RE.match(sline)
            if m_vdef is not None:
                sec_name = m_vdef.group(1)
                if sec_name == ".gnu.version_d":
                    in_verdef = True
                    verdef_section_count += 1
                else:
                    bad_verdefs.append(f"section:{sec_name}")
            elif sline.startswith("Version definition section"):
                bad_verdefs.append(f"malformed_section:{sline}")
            continue
        if in_verdef:
            m_name = re.search(r"\bName:\s+(\S+)", sline)
            if m_name:
                vname = m_name.group(1)
                is_base = bool(re.search(r"\bFlags:\s+BASE\b", sline))
                if vname == "SERVAL_1.0" and not is_base:
                    has_serval_verdef = True
                elif not is_base:
                    bad_verdefs.append(vname)
    return has_serval_verdef, verdef_section_count, bad_verdefs


def audit_shared_library(
    so_path: Path,
    header_exports: List[str],
    errors: List[str],
    verbose: bool,
) -> int:
    if is_macho_file(so_path):
        lc_mach = run_cmd(["otool", "-l", str(so_path)])
        if "__mod_init_func" in lc_mach:
            errors.append(f"{so_path.name}: forbidden __mod_init_func initializer in linked Mach-O library")
        nm_mach = run_cmd(["nm", "-gU", str(so_path)])
        defined_serval: List[str] = []
        non_serval: List[str] = []
        for line in nm_mach.splitlines():
            cols = line.split()
            if len(cols) >= 3 and cols[1] in ("T", "D", "S", "B"):
                raw_sym = cols[2]
                sym = raw_sym[1:] if raw_sym.startswith("_") else raw_sym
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
                f"{so_path.name}: Mach-O export mismatch (got {len(defined_serval)}, expected {len(header_exports)}); "
                f"missing={missing[:5]} extra={extra[:5]}"
            )
        if non_serval:
            errors.append(f"{so_path.name}: unexpected non-serval Mach-O dynamic exports: {non_serval[:10]}")
        return len(defined_serval)

    nm_dyn = run_cmd(["nm", "-D", "--defined-only", str(so_path)])
    defined_serval: List[str] = []
    non_serval: List[str] = []
    for line in nm_dyn.splitlines():
        cols = line.split()
        if len(cols) >= 3 and cols[1] in ("T", "W", "D", "R", "B", "V", "u", "i", "I", "A"):
            raw_sym = cols[2]
            sym = raw_sym.split("@")[0]
            if cols[1] == "A" and raw_sym in ("SERVAL_1.0", "SERVAL_1.0@@SERVAL_1.0"):
                continue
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

    # Enforce zero project static constructors on linked libserval.so:
    # .ctors must be absent/0B, and .init_array must be absent or <= 8B pointing strictly to CRT frame_dummy.
    if so_path.is_file() and so_path.read_bytes()[:4] == b"\x7fELF":
        sec_so = run_cmd(["readelf", "-S", "-W", str(so_path)])
        sec_re = re.compile(
            r"^\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)"
        )
        for sline in sec_so.splitlines():
            sm = sec_re.match(sline)
            if not sm:
                continue
            sname, _stype, svma_s, soff_s, ssz_s = sm.groups()
            ssz = int(ssz_s, 16)
            if sname == ".ctors" and ssz > 0:
                errors.append(f"{so_path.name}: forbidden .ctors section of size {ssz} B")
            elif sname == ".init_array" and ssz > 0:
                # x86-64 CRT emits 1 entry (frame_dummy, 8 B); AArch64 CRT + libgcc outline-atomics
                # emits up to 2 entries (frame_dummy + init_have_lse_atomics, <= 16 B).
                allowed_crt_inits = {"frame_dummy", "init_have_lse_atomics"}
                if (ssz % 8) != 0 or ssz > 16:
                    errors.append(
                        f"{so_path.name}: .init_array size {ssz} B exceeds toolchain CRT bound (project constructor leaked!)"
                    )
                else:
                    svma = int(svma_s, 16)
                    soff = int(soff_s, 16)
                    raw_bytes = so_path.read_bytes()
                    nm_all = run_cmd(["nm", "-n", str(so_path)])
                    crt_addrs: Set[int] = set()
                    has_symtab = False
                    for nline in nm_all.splitlines():
                        parts = nline.split()
                        if len(parts) >= 3 and re.fullmatch(r"[0-9a-fA-F]+", parts[0]):
                            has_symtab = True
                            if parts[2].split("@")[0] in allowed_crt_inits:
                                crt_addrs.add(int(parts[0], 16))
                    if not has_symtab or not crt_addrs:
                        errors.append(
                            f"{so_path.name}: non-empty .init_array ({ssz} B) cannot be verified against CRT allowlist "
                            f"(has_symtab={has_symtab}, crt_symbols={len(crt_addrs)}; stripped shared library rejected fail-closed)"
                        )
                    else:
                        rel_out = run_cmd(["readelf", "-r", "-W", str(so_path)])
                        rel_by_vma: Dict[int, int] = {}
                        for rline in rel_out.splitlines():
                            rparts = rline.split()
                            if len(rparts) >= 4 and re.fullmatch(r"[0-9a-fA-F]+", rparts[0]):
                                if "RELATIVE" in rparts[2]:
                                    try:
                                        rel_by_vma[int(rparts[0], 16)] = int(rparts[-1], 16)
                                    except ValueError:
                                        pass
                        n_slots = ssz // 8
                        for slot_idx in range(n_slots):
                            slot_vma = svma + 8 * slot_idx
                            slot_off = soff + 8 * slot_idx
                            raw_ptr = (
                                int.from_bytes(raw_bytes[slot_off : slot_off + 8], "little")
                                if slot_off + 8 <= len(raw_bytes)
                                else 0
                            )
                            target_addr = rel_by_vma.get(slot_vma, raw_ptr)
                            if target_addr == 0 or target_addr not in crt_addrs:
                                errors.append(
                                    f"{so_path.name}: .init_array[{slot_idx}] target {hex(target_addr)} "
                                    f"is not in toolchain CRT allowlist {sorted(hex(x) for x in crt_addrs)}"
                                )

    # Enforce named SERVAL_1.0 ELF symbol versioning (.gnu.version_d + @@SERVAL_1.0 on all 101 exports)
    if so_path.is_file() and so_path.read_bytes()[:4] == b"\x7fELF":
        ver_info = run_cmd(["readelf", "-V", "-W", str(so_path)])
        has_serval_verdef, verdef_sec_count, bad_verdefs = parse_verdef_readelf_output(ver_info)
        if verdef_sec_count != 1 or not has_serval_verdef or bad_verdefs:
            errors.append(
                f"{so_path.name}: invalid .gnu.version_d version definitions "
                f"(sections={verdef_sec_count}, has_SERVAL_1.0={has_serval_verdef}, unexpected={bad_verdefs})"
            )
        dynsyms = run_cmd(["readelf", "--dyn-syms", "-W", str(so_path)])
        versioned_serval: List[str] = []
        bad_ver_serval: List[str] = []
        for line in dynsyms.splitlines():
            parts = line.split()
            if len(parts) < 8 or parts[6] == "UND":
                continue
            raw_name = parts[7]
            base_name = raw_name.split("@")[0]
            if base_name == "SERVAL_1.0" and parts[3] == "OBJECT":
                continue
            if base_name in IGNORED_LINKER_DYNSYMS:
                continue
            if base_name.startswith("serval_"):
                if raw_name == f"{base_name}@@SERVAL_1.0" and parts[3] == "FUNC" and parts[4] == "GLOBAL":
                    versioned_serval.append(base_name)
                else:
                    bad_ver_serval.append(raw_name)
        versioned_serval.sort()
        if bad_ver_serval or versioned_serval != header_exports:
            errors.append(
                f"{so_path.name}: @@SERVAL_1.0 versioned export mismatch "
                f"(versioned={len(versioned_serval)}/{len(header_exports)}, bad={bad_ver_serval[:5]})"
            )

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


def audit_arm64_linked_elf(
    elf_path: Path,
    simd_objs_by_tier: Dict[str, List[Path]],
    errors: List[str],
    verbose: bool,
    allow_target_specific: bool = False,
) -> int:
    """Verify zero non-ARMv8.0-A instructions leaked outside NEON_SHA3 leaf functions in a linked AArch64 ELF."""
    allowed_sha3_syms: Set[str] = set()
    allowed_target_syms: Set[str] = set()
    for tier, tier_objs in simd_objs_by_tier.items():
        for obj in tier_objs:
            nm_out = run_cmd(["nm", "--defined-only", str(obj)])
            for line in nm_out.splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                    sym_name = parts[2].split("@")[0]
                    if tier == "NEON_SHA3":
                        allowed_sha3_syms.add(sym_name)
                    elif tier == "NEON" and allow_target_specific:
                        allowed_target_syms.add(sym_name)

    od = find_arm64_objdump()
    if od is None:
        errors.append("No AArch64 disassembler found for linked ELF audit")
        return 0
    od_flag = "--show-all-symbols" if "llvm-objdump" in Path(od).name else "--special-syms"
    dis = run_cmd([od, "-d", od_flag, str(elf_path)])
    cur_sym = "<unknown>"
    in_data_pool = False
    insn_count = 0
    leaks = 0
    ignored_crt_syms = {
        "_init", "_fini", "_start", "call_weak_fn",
        "deregister_tm_clones", "register_tm_clones",
        "__do_global_dtors_aux", "frame_dummy", "init_have_lse_atomics",
    }
    for line in dis.splitlines():
        if line.startswith("Disassembly of section "):
            in_data_pool = False
            continue
        sm = SYM_HDR_RE.match(line.strip())
        if sm:
            sym = sm.group(1)
            if sym == "$d" or sym.startswith("$d."):
                in_data_pool = True
            elif sym == "$x" or sym.startswith("$x."):
                in_data_pool = False
            else:
                cur_sym = sym.split("@")[0] if not sym.endswith("@plt") else sym
            continue
        if (
            cur_sym.endswith("@plt")
            or cur_sym in ignored_crt_syms
            or ARM64_LIBGCC_OUTLINE_ATOMICS_RE.match(cur_sym)
        ):
            continue
        im = ARM64_INSN_RE.match(line)
        if not im:
            continue
        mnem = im.group(1).lower()
        if in_data_pool and mnem in (".byte", ".short", ".hword", ".word", ".long", ".quad", ".xword"):
            continue
        insn_count += 1
        base_sym = re.sub(r"\.(?:cold|part|isra|constprop).*$", "", cur_sym)
        if allow_target_specific and (cur_sym in allowed_target_syms or base_sym in allowed_target_syms):
            continue
        allow_sha3_here = (cur_sym in allowed_sha3_syms) or (base_sym in allowed_sha3_syms)
        rest = im.group(2).lower()
        operands = ARM64_COMMENT_STRIP_RE.sub("", rest)
        bad_pmull = (
            mnem in ("pmull", "pmull2")
            and (ARM64_CRYPTO_PMULL_RE.search(operands) or not ARM64_BASE_PMULL_RE.search(operands))
        )
        bad_fp16 = (mnem.startswith("f") or mnem in ("scvtf", "ucvtf")) and (
            (mnem not in ARM64_FP16_BASE_CVT and bool(ARM64_FP16_VEC_RE.search(operands)))
            or (mnem != "fcvt" and bool(ARM64_FP16_SCALAR_RE.search(operands)))
        )
        bad_unknown = mnem in ("<unknown>", ".inst", ".word") or mnem.startswith("<")
        bad_mnem = bool(ARM64_FORBIDDEN_MNEMONIC_RE.match(mnem)) and not (
            allow_sha3_here and mnem in ARM64_SHA3_MNEMONICS
        )
        if bad_unknown or bad_mnem or ARM64_SVE_REG_RE.search(operands) or bad_pmull or bad_fp16:
            leaks += 1
            if leaks <= 5:
                errors.append(
                    f"{elf_path.name}: ARM64 ISA leak in <{cur_sym}>: '{mnem}{rest.rstrip()}'"
                )

    if insn_count == 0:
        errors.append(f"{elf_path.name}: decoded 0 machine instructions in linked AArch64 ELF")
    if verbose:
        print(f"  [ARM64 LINKED] {elf_path.name:32s} insns={insn_count:7d} leaks={leaks}")
    return insn_count


def run_audit(args: argparse.Namespace) -> int:
    req_tools = ("otool", "nm") if sys.platform == "darwin" else ("objdump", "readelf", "nm")
    for tool in req_tools:
        if shutil.which(tool) is None:
            print(f"ERROR: required binary inspection tool '{tool}' not found on PATH", file=sys.stderr)
            return 2

    build_dir = args.build_dir.resolve()
    source_dir = args.source_dir.resolve()
    if not build_dir.is_dir():
        print(f"ERROR: build directory does not exist: {build_dir}", file=sys.stderr)
        return 2

    active_manifest = parse_tu_manifest(source_dir)
    expected_baseline = sorted(k for k, v in active_manifest.items() if v == "BASELINE")
    expected_x86_simd = sorted(
        k for k, v in active_manifest.items() if v not in ("BASELINE", "NEON", "NEON_SHA3")
    )
    arm64_target_specific = (
        detect_cmake_bool_from_cache(build_dir, "CHEETAH_RATELESS_NEON_TARGET_SPECIFIC") is True
    )
    arm64_has_sha3_cache = detect_cmake_bool_from_cache(build_dir, "_cr_has_arm64_sha3")
    arm64_expect_sha3 = (not arm64_target_specific) and (arm64_has_sha3_cache is not False)
    expected_arm64_simd = sorted(
        k
        for k, v in active_manifest.items()
        if v == "NEON" or (v == "NEON_SHA3" and arm64_expect_sha3)
    )
    min_baseline = 13
    min_x86_simd = 10
    if len(expected_baseline) < min_baseline:
        print(
            f"ERROR: expected >={min_baseline} baseline TUs in CMake manifest, parsed {len(expected_baseline)}: {expected_baseline}",
            file=sys.stderr,
        )
        return 2
    if len(expected_x86_simd) < min_x86_simd:
        print(
            f"ERROR: expected >={min_x86_simd} x86-64 SIMD TUs in CMake manifest, parsed {len(expected_x86_simd)}: {expected_x86_simd}",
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
    is_arm64_build = "AArch64" in run_cmd(["readelf", "-h", str(objs[0])])

    errors: List[str] = []
    seen_baseline_sources: Set[str] = set()
    seen_simd_sources: Set[str] = set()
    simd_objs_by_tier: Dict[str, List[Path]] = {}
    baseline_obj_count = 0
    simd_obj_count = 0
    total_insns = 0

    def object_source_relpath(obj: Path) -> str:
        rel_parts = list(obj.relative_to(build_dir).parts)
        # Strip leading CMakeFiles/<target>.dir/[<config>/]
        if len(rel_parts) >= 2 and rel_parts[0] == "CMakeFiles" and rel_parts[1].endswith(".dir"):
            rel_parts = rel_parts[2:]
        if args.config and rel_parts and rel_parts[0] == args.config:
            rel_parts = rel_parts[1:]
        rel_str = "/".join(rel_parts)
        if rel_str.endswith(".o"):
            rel_str = rel_str[:-2]
        elif rel_str.endswith(".obj"):
            rel_str = rel_str[:-4]
        return os.path.normpath(rel_str).replace("\\", "/")

    cr_archive = find_artifact(build_dir, "libcheetah_rateless.a", args.config)
    cr_archive_members: Optional[Set[str]] = None
    if cr_archive is not None and shutil.which("ar") is not None:
        cr_archive_members = {
            os.path.basename(ln.strip())
            for ln in run_cmd(["ar", "t", str(cr_archive)]).splitlines()
            if ln.strip()
        }

    seen_obj_paths: Set[Path] = set()
    for obj in objs:
        seen_obj_paths.add(obj.resolve())
        src_rel = object_source_relpath(obj)
        src_bn = os.path.basename(src_rel)
        if (
            src_bn.startswith("fountain_")
            or src_bn.startswith("v2_fountain_")
            or src_bn == "serval_c_fountain.cpp"
            or "/fountain/" in f"/{src_rel}/"
            or "/v2_fountain/" in f"/{src_rel}/"
        ):
            errors.append(
                f"Unexpected removed fountain object file present (clean/reconfigure build dir): {obj}"
            )
            continue
        tier = active_manifest.get(src_rel)
        if tier is None:
            errors.append(f"Unclassified library object file (update CMake manifest): {obj} (rel={src_rel})")
            continue
        if is_arm64_build:
            if tier not in ("BASELINE", "NEON", "NEON_SHA3"):
                errors.append(f"Unexpected x86-64 SIMD object ({tier}) in AArch64 build: {obj}")
                continue
            if tier == "NEON_SHA3" and not arm64_expect_sha3:
                if cr_archive_members is not None and obj.name not in cr_archive_members:
                    continue
                errors.append(
                    f"Unexpected linked NEON_SHA3 object when NEON_SHA3 is disabled: {obj}"
                )
                continue
            insns = audit_arm64_neon_object(
                obj,
                errors,
                args.verbose,
                allow_sha3=(tier == "NEON_SHA3"),
                is_simd_leaf=(tier != "BASELINE"),
                allow_target_specific=(tier == "NEON" and arm64_target_specific),
            )
        else:
            if tier in ("NEON", "NEON_SHA3"):
                errors.append(f"Unexpected {tier} object in x86-64 build: {obj}")
                continue
            insns, _ = audit_object(obj, tier, errors, args.verbose)
        total_insns += insns
        if tier == "BASELINE":
            baseline_obj_count += 1
            seen_baseline_sources.add(src_rel)
        else:
            simd_obj_count += 1
            seen_simd_sources.add(src_rel)
            simd_objs_by_tier.setdefault(tier, []).append(obj)

    for tgt_dir_name in ("cheetah_rateless.dir", "serval_c.dir", "serval_shared.dir"):
        cr_dir = build_dir / "CMakeFiles" / tgt_dir_name
        if not cr_dir.is_dir():
            continue
        for cand in sorted(cr_dir.rglob("*.o")):
            if cand.resolve() in seen_obj_paths:
                continue
            cand_rel = object_source_relpath(cand)
            cand_bn = os.path.basename(cand_rel)
            if (
                cand_bn.startswith("fountain_")
                or cand_bn.startswith("v2_fountain_")
                or cand_bn == "serval_c_fountain.cpp"
                or "/fountain/" in f"/{cand_rel}/"
                or "/v2_fountain/" in f"/{cand_rel}/"
            ):
                errors.append(
                    f"Stale removed fountain object file present (clean/reconfigure build dir): {cand}"
                )

    missing_baseline = sorted(set(expected_baseline) - seen_baseline_sources)
    if missing_baseline:
        errors.append(f"Missing expected baseline TUs in {build_dir}: {missing_baseline}")
    expected_simd_for_arch = expected_arm64_simd if is_arm64_build else expected_x86_simd
    missing_simd = sorted(set(expected_simd_for_arch) - seen_simd_sources)
    if missing_simd:
        errors.append(f"Missing expected SIMD leaf TUs in {build_dir}: {missing_simd}")

    # Hooks-OFF check (explicit flag OR auto-detected from CMakeCache.txt)
    cache_hooks_off = detect_hooks_off_from_cache(build_dir)
    check_hooks_off = args.hooks_off or (cache_hooks_off is True)
    hooks_checked_count = 0
    so_path = find_artifact(build_dir, "libserval.so", args.config)
    if so_path is None:
        so_path = find_artifact(build_dir, "libserval.dylib", args.config)
    extra_linked_elfs: List[Path] = [Path(p).resolve() for p in (args.linked_elf or [])]
    if check_hooks_off:
        artifacts: List[Path] = list(objs)
        for extra_name in ("libcheetah_rateless.a", "libserval.a", "libserval.so", "libserval.dylib"):
            p = find_artifact(build_dir, extra_name, args.config)
            if p is not None:
                artifacts.append(p)
        for elf_p in extra_linked_elfs:
            if elf_p.is_file():
                artifacts.append(elf_p)
        hooks_checked_count = audit_hooks_off_symbols(artifacts, errors)

    # Shared library C99 ABI audit (check header vs CMake manifest drift unconditionally!)
    header_exports = parse_header_c_exports(source_dir / "include" / "serval" / "serval_c.h")
    cmake_exports = parse_cmake_c_manifest(source_dir / "cmake" / "c_api.cmake")
    if header_exports != cmake_exports:
        only_hdr = sorted(set(header_exports) - set(cmake_exports))
        only_cm = sorted(set(cmake_exports) - set(header_exports))
        errors.append(
            f"serval_c.h ({len(header_exports)}) vs cmake/c_api.cmake ({len(cmake_exports)}) "
            f"manifest drift! only_hdr={only_hdr[:5]} only_cmake={only_cm[:5]}"
        )
    expected_so_exports = header_exports
    shared_export_count = 0
    linked_elfs_checked = 0
    if so_path is not None:
        shared_export_count = audit_shared_library(
            so_path, expected_so_exports, errors, args.verbose
        )
    elif args.require_shared:
        errors.append(f"Required shared library libserval.so not found under {build_dir}")

    # Deduplicate libserval.so against explicit --linked-elf targets so combining
    # --check-linked-elfs with --linked-elf <exe> audits BOTH libserval.so and <exe>!
    linked_targets: List[Path] = []
    seen_linked: Set[Path] = set()
    if so_path is not None and args.check_linked_elfs:
        so_resolved = so_path.resolve()
        linked_targets.append(so_resolved)
        seen_linked.add(so_resolved)
    for elf_p in extra_linked_elfs:
        if elf_p not in seen_linked:
            linked_targets.append(elf_p)
            seen_linked.add(elf_p)

    for elf_p in linked_targets:
        if not elf_p.is_file():
            errors.append(f"Requested --linked-elf does not exist: {elf_p}")
            continue
        if is_arm64_build:
            if not verify_arm64_linked_elf(elf_p):
                errors.append(
                    f"Requested --linked-elf is not an AArch64 linked ELF (ET_EXEC/ET_DYN): {elf_p}"
                )
                continue
            audit_arm64_linked_elf(
                elf_p,
                simd_objs_by_tier,
                errors,
                args.verbose,
                allow_target_specific=arm64_target_specific,
            )
            linked_elfs_checked += 1
            continue
        if not verify_x86_64_linked_elf(elf_p):
            errors.append(f"Requested --linked-elf is not an x86-64 linked ELF (ET_EXEC/ET_DYN): {elf_p}")
            continue
        audit_linked_elf(elf_p, simd_objs_by_tier, errors, args.verbose)
        linked_elfs_checked += 1

    if errors:
        print(f"FAIL: Serval ELF ISA audit found {len(errors)} violation(s) in {build_dir}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    hooks_msg = f"hooks_off=verified({hooks_checked_count} artifacts)" if check_hooks_off else "hooks_off=skipped(tests_enabled)"
    abi_msg = f"libserval.so={shared_export_count}/{len(expected_so_exports)} exports" if so_path is not None else "libserval.so=not_built"
    linked_msg = f", linked_elfs={linked_elfs_checked}" if linked_elfs_checked > 0 else ""
    arch_lbl = "AArch64" if is_arm64_build else "x86-64"
    base_detail = (
        "0 EOR3/SHA3/AES/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE"
        if is_arm64_build
        else "0 tzcnt/f3-0f-bc, 0 VEX/EVEX/BMI/SIMD"
    )
    print(
        f"PASS: Serval {arch_lbl} ELF ISA audit clean ({build_dir}) — "
        f"baseline_TUs={len(seen_baseline_sources)}/{len(expected_baseline)} "
        f"({baseline_obj_count} objs, {base_detail}), "
        f"simd_leaves={simd_obj_count}/{len(expected_simd_for_arch)} (0 .text COMDAT, 0 weak FUNC), "
        f"0 project .init_array (CRT-only), {hooks_msg}, {abi_msg}{linked_msg}, {total_insns:,} insns scanned."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Serval x86-64 ELF baseline/SIMD ISA purity, Hooks-OFF hygiene & C99 ABI."
    )
    parser.add_argument(
        "--build-dir",
        required=False,
        type=Path,
        default=None,
        help="CMake build directory to audit (required unless only --arm64-obj is passed).",
    )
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
    parser.add_argument(
        "--linked-elf",
        action="append",
        type=Path,
        default=[],
        help="Additional linked x86-64 ELF executable/shared object to audit for SIMD leakage.",
    )
    parser.add_argument(
        "--arm64-obj",
        action="append",
        type=Path,
        default=[],
        help="Optional AArch64 baseline NEON ELF object (.o) to audit for ARMv8.0-A purity.",
    )
    parser.add_argument(
        "--arm64-sha3-obj",
        action="append",
        type=Path,
        default=[],
        help="Optional AArch64 NEON_SHA3 ELF object (.o) to audit for ARMv8.0-A + FEAT_SHA3 purity.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run internal negative/positive audit self-tests.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-object details.")
    args = parser.parse_args(argv)

    try:
        if args.self_test:
            import tempfile
            with tempfile.TemporaryDirectory(prefix="serval_audit_selftest_") as td:
                td_p = Path(td)
                src_c = td_p / "synth.c"
                ver_map = td_p / "synth.map"
                so_ok = td_p / "libsynth_ok.so"
                so_ctor = td_p / "libsynth_ctor.so"
                so_strip = td_p / "libsynth_ctor_stripped.so"
                src_c.write_text(
                    "#ifdef ADD_CTOR\n"
                    "__attribute__((constructor)) static void bad_ctor(void) {}\n"
                    "#endif\n"
                    "int serval_abi_version(void) { return 1; }\n"
                )
                ver_map.write_text("SERVAL_1.0 { global: serval_abi_version; local: *; };\n")
                subprocess.run(
                    ["cc", "-shared", "-fPIC", str(src_c), f"-Wl,--version-script={ver_map}", "-o", str(so_ok)],
                    check=True,
                )
                subprocess.run(
                    ["cc", "-shared", "-fPIC", "-DADD_CTOR=1", str(src_c), f"-Wl,--version-script={ver_map}", "-o", str(so_ctor)],
                    check=True,
                )
                subprocess.run(["strip", "--strip-all", str(so_ctor), "-o", str(so_strip)], check=True)
                e_ok: List[str] = []
                e_ctor: List[str] = []
                e_strip: List[str] = []
                audit_shared_library(so_ok, ["serval_abi_version"], e_ok, False)
                audit_shared_library(so_ctor, ["serval_abi_version"], e_ctor, False)
                audit_shared_library(so_strip, ["serval_abi_version"], e_strip, False)
                if e_ok:
                    raise RuntimeError(f"self-test CRT-only .so unexpectedly failed: {e_ok}")
                if not any(".init_array" in x for x in e_ctor):
                    raise RuntimeError(f"self-test unstripped constructor .so was not caught: {e_ctor}")
                if not any(".init_array" in x for x in e_strip):
                    raise RuntimeError(f"self-test stripped constructor .so failed open: {e_strip}")
            print("PASS: audit_isa.py --self-test (CRT-only .so accepted; unstripped & stripped .init_array constructors rejected fail-closed).")
            return 0
        if args.build_dir is None:
            if not args.arm64_obj and not args.arm64_sha3_obj:
                parser.error("either --build-dir, --arm64-obj, or --arm64-sha3-obj is required")
            arm_errors: List[str] = []
            arm_insns = 0
            for obj_p in args.arm64_obj:
                arm_insns += audit_arm64_neon_object(obj_p.resolve(), arm_errors, args.verbose, allow_sha3=False)
            for obj_p in args.arm64_sha3_obj:
                arm_insns += audit_arm64_neon_object(obj_p.resolve(), arm_errors, args.verbose, allow_sha3=True)
            if arm_errors:
                print(f"FAIL: Serval ARM64 NEON audit found {len(arm_errors)} violation(s):", file=sys.stderr)
                for err in arm_errors:
                    print(f"  - {err}", file=sys.stderr)
                return 1
            total_objs = len(args.arm64_obj) + len(args.arm64_sha3_obj)
            print(
                f"PASS: Serval ARM64 NEON/NEON_SHA3 audit clean "
                f"({total_objs} obj(s), 0 AES/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE, 0 COMDAT/weak/.init_array, "
                f"{arm_insns:,} insns scanned)."
            )
            return 0
        rc = run_audit(args)
        if rc != 0:
            return rc
        if args.arm64_obj or args.arm64_sha3_obj:
            arm_errors = []
            arm_insns = 0
            for obj_p in args.arm64_obj:
                arm_insns += audit_arm64_neon_object(obj_p.resolve(), arm_errors, args.verbose, allow_sha3=False)
            for obj_p in args.arm64_sha3_obj:
                arm_insns += audit_arm64_neon_object(obj_p.resolve(), arm_errors, args.verbose, allow_sha3=True)
            if arm_errors:
                print(f"FAIL: Serval ARM64 NEON audit found {len(arm_errors)} violation(s):", file=sys.stderr)
                for err in arm_errors:
                    print(f"  - {err}", file=sys.stderr)
                return 1
            total_objs = len(args.arm64_obj) + len(args.arm64_sha3_obj)
            print(
                f"PASS: Serval ARM64 NEON/NEON_SHA3 audit clean "
                f"({total_objs} obj(s), 0 AES/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE, 0 COMDAT/weak/.init_array, "
                f"{arm_insns:,} insns scanned)."
            )
        return 0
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
