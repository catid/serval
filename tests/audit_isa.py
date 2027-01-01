#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Zero-dependency ELF x86-64 ISA purity, COMDAT/init_array, Hooks-OFF & C99 ABI auditor.

Verifies Unified Serval x86-64 ELF build artifacts against the repository's
strict zero-SIGILL per-TU ISA isolation and C99 ABI export contracts:

1. Manifest-driven classification of every library object under
   ``CMakeFiles/{serval,serval_shared}.dir`` using
   ``serval_add_sources(ISA ...)`` from ``CMakeLists.txt`` and ``cmake/*.cmake``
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
   ``CMakeCache.txt`` when ``SERVAL_BUILD_TESTS=OFF`` / ``BUILD_TESTING=OFF``):
   - Zero test-hook / whitebox / diagnostic symbols across all ``.o``, ``.a``, and ``.so`` artifacts.
6. C99 ABI export & runtime-import verification on ``libserval.so``:
   - Dynamic defined exports match ``include/serval/serval.h`` AND ``cmake/c_api.cmake``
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

# Extra instructions forbidden specifically on strict x86-64 BASELINE (matching serval_cpuid.cpp)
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

# Production Hooks-OFF forbidden symbols (matches every SERVAL_ENABLE_TEST_HOOKS symbol)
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
    "NEON", "NEON_PMULL", "NEON_SHA3", "WASM_SIMD128",
})

WASM_SIMD_MNEM_RE = re.compile(
    r"^(?:v128\.|i8x16\.|u8x16\.|i16x8\.|u16x8\.|i32x4\.|u32x4\.|i64x2\.|u64x2\.|f32x4\.|f64x2\.)"
)
WASM_FLOAT_MNEM_RE = re.compile(
    r"^(?:f32\.|f64\.|f32x4\.|f64x2\.|i32\.trunc_.*f(?:32|64)|i64\.trunc_.*f(?:32|64)|"
    r"i32\.reinterpret_f32|i64\.reinterpret_f64|f32\.reinterpret_i32|f64\.reinterpret_i64)"
)
WASM_DISASM_INSN_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s+(<unknown>|[A-Za-z0-9_.]+)"
)


def find_llvm_tool(base: str) -> str:
    for cand in (f"{base}-20", f"{base}-19", f"{base}-18", base):
        if shutil.which(cand) is not None:
            return cand
    raise RuntimeError(f"Required LLVM WASM inspection tool {base!r} not found on PATH")


def _read_uleb128(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise RuntimeError("Truncated LEB128 in WebAssembly binary")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def parse_wasm_imports_and_exports(wasm_path: Path) -> Tuple[List[Tuple[str, str, int]], Dict[str, int]]:
    data = wasm_path.read_bytes()
    if len(data) < 8 or data[:8] != b"\x00asm\x01\x00\x00\x00":
        raise RuntimeError(f"Invalid WebAssembly binary magic/version in {wasm_path}")
    pos = 8
    imports: List[Tuple[str, str, int]] = []
    exports: Dict[str, int] = {}
    while pos < len(data):
        sec_id = data[pos]
        pos += 1
        sec_len, pos = _read_uleb128(data, pos)
        sec_end = pos + sec_len
        if sec_end > len(data):
            raise RuntimeError(f"Truncated section {sec_id} in {wasm_path}")
        p = pos
        if sec_id == 2:  # IMPORT
            cnt, p = _read_uleb128(data, p)
            for _ in range(cnt):
                mlen, p = _read_uleb128(data, p)
                mod_name = data[p:p + mlen].decode("utf-8", errors="replace")
                p += mlen
                flen, p = _read_uleb128(data, p)
                field_name = data[p:p + flen].decode("utf-8", errors="replace")
                p += flen
                kind = data[p]
                p += 1
                if kind == 0:
                    _, p = _read_uleb128(data, p)
                elif kind == 1:
                    p += 1
                    flags, p = _read_uleb128(data, p)
                    _, p = _read_uleb128(data, p)
                    if flags & 1:
                        _, p = _read_uleb128(data, p)
                elif kind == 2:
                    flags, p = _read_uleb128(data, p)
                    _, p = _read_uleb128(data, p)
                    if flags & 1:
                        _, p = _read_uleb128(data, p)
                elif kind == 3:
                    p += 2
                imports.append((mod_name, field_name, kind))
        elif sec_id == 7:  # EXPORT
            cnt, p = _read_uleb128(data, p)
            for _ in range(cnt):
                nlen, p = _read_uleb128(data, p)
                name = data[p:p + nlen].decode("utf-8", errors="replace")
                p += nlen
                kind = data[p]
                p += 1
                _, p = _read_uleb128(data, p)
                exports[name] = kind
        pos = sec_end
    return imports, exports


def parse_wasm_linking_init_funcs(data: bytes) -> int:
    pos = 8
    init_count = 0
    while pos < len(data):
        sec_id = data[pos]
        pos += 1
        sec_len, pos = _read_uleb128(data, pos)
        sec_end = pos + sec_len
        if sec_id == 0:
            p = pos
            nlen, p = _read_uleb128(data, p)
            name = data[p:p + nlen].decode("utf-8", errors="replace")
            p += nlen
            if name == "linking" and p < sec_end:
                _ver, p = _read_uleb128(data, p)
                while p < sec_end:
                    sub_id = data[p]
                    p += 1
                    sub_len, p = _read_uleb128(data, p)
                    sub_end = p + sub_len
                    if sub_id == 6:  # WASM_INIT_FUNCS
                        cnt, _ = _read_uleb128(data, p)
                        init_count += cnt
                    p = sub_end
        pos = sec_end
    return init_count


def _try_wasm_fd_subop(raw_hex: str) -> Optional[int]:
    bs = [int(x, 16) for x in raw_hex.split()]
    if not bs or bs[0] != 0xFD or len(bs) < 2:
        return None
    val = 0
    shift = 0
    for b in bs[1:]:
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val
        shift += 7
    return None


def _is_wasm_swizzle(raw_hex: str, mnem: str) -> bool:
    if mnem in ("i8x16.swizzle", "i8x16.relaxed_swizzle"):
        return True
    return _try_wasm_fd_subop(raw_hex) in (0x0E, 0x100)


def _is_wasm_relaxed_simd(raw_hex: str, mnem: str) -> bool:
    if "relaxed" in mnem:
        return True
    subop = _try_wasm_fd_subop(raw_hex)
    return subop is not None and (0x100 <= subop <= 0x11F)


def audit_wasm_object(obj_path: Path, tier: str, errors: List[str], verbose: bool, allow_relaxed: bool = False) -> int:
    raw_bytes = obj_path.read_bytes()
    raw_head = raw_bytes[:8]
    if raw_head != b"\x00asm\x01\x00\x00\x00":
        errors.append(f"WASM {tier} object is not a non-LTO WebAssembly object (LTO bitcode?): {obj_path}")
        return 0
    n_init = parse_wasm_linking_init_funcs(raw_bytes)
    if n_init > 0:
        errors.append(f"Forbidden WASM_INIT_FUNCS ({n_init}) in WASM {tier} object {obj_path.name}")
    objdump = find_llvm_tool("llvm-objdump")
    ht_out = run_cmd([objdump, "-h", "-t", str(obj_path)])
    for ln in ht_out.splitlines():
        if ".init_array" in ln or "__wasm_call_ctors" in ln:
            errors.append(f"Forbidden static constructor in WASM {tier} object {obj_path.name}: {ln.strip()}")
        if tier != "BASELINE":
            m_sym = re.match(r"^[0-9a-fA-F]+\s+([lwg! ])([w ])\s+([A-Za-z ]*F)\s+CODE\s+[0-9a-fA-F]+\s+(\S+)", ln)
            if m_sym and ("w" in (m_sym.group(1) + m_sym.group(2))):
                errors.append(f"Weak/COMDAT FUNC {m_sym.group(4)!r} in WASM {tier} object {obj_path.name}")
    dis_out = run_cmd([objdump, "-d", str(obj_path)])
    insn_count = 0
    simd_count = 0
    swizzle_count = 0
    float_violations = 0
    simd_leaks = 0
    cur_fn = "<unknown>"
    for ln in dis_out.splitlines():
        m_fn = SYM_HDR_RE.match(ln.strip())
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        m_in = WASM_DISASM_INSN_RE.match(ln)
        if not m_in:
            continue
        raw_hex, mnem = m_in.group(1), m_in.group(2)
        first_byte = int(raw_hex.split()[0], 16)
        insn_count += 1
        if first_byte != 0x1B and WASM_FLOAT_MNEM_RE.match(mnem):
            float_violations += 1
            if float_violations <= 5:
                errors.append(f"Unexpected float instruction {mnem!r} in integer-only WASM {tier} object {obj_path.name} ({cur_fn})")
        is_simd = (first_byte == 0xFD) or bool(WASM_SIMD_MNEM_RE.match(mnem))
        if is_simd:
            simd_count += 1
            if _is_wasm_swizzle(raw_hex, mnem):
                swizzle_count += 1
            if (not allow_relaxed) and _is_wasm_relaxed_simd(raw_hex, mnem):
                errors.append(f"Unexpected Relaxed-SIMD opcode {mnem!r} ({raw_hex}) in default WASM {tier} object {obj_path.name} ({cur_fn})")
            if tier == "BASELINE":
                simd_leaks += 1
                if simd_leaks <= 5:
                    errors.append(f"WASM BASELINE SIMD128 leak {mnem!r} in {obj_path.name} ({cur_fn})")
    if insn_count == 0:
        errors.append(f"WASM {tier} object decoded 0 instructions: {obj_path}")
    if tier == "WASM_SIMD128" and (simd_count == 0 or swizzle_count == 0):
        errors.append(
            f"WASM_SIMD128 leaf {obj_path.name} missing SIMD128/swizzle instructions (simd={simd_count}, swizzle={swizzle_count})"
        )
    if verbose:
        print(f"  [WASM-{tier:12s}] {obj_path.name:36s} insns={insn_count:6d} simd={simd_count:5d} swizzle={swizzle_count:4d}")
    return insn_count


def audit_wasm_linked_module(
    wasm_path: Path,
    expected_c_exports: Sequence[str],
    expect_simd: bool,
    errors: List[str],
    verbose: bool,
    allow_relaxed: bool = False,
) -> int:
    if not wasm_path.is_file():
        errors.append(f"WASM module does not exist: {wasm_path}")
        return 0
    imports, exports = parse_wasm_imports_and_exports(wasm_path)
    if imports:
        errors.append(f"{wasm_path.name}: expected 0 host imports, found {len(imports)}: {imports[:5]}")
    fn_exports = sorted(k for k, kind in exports.items() if kind == 0)
    allowed_aux = {"malloc", "free", "_initialize"}
    serval_fn_exports = sorted(k for k in fn_exports if k not in allowed_aux)
    exp_sorted = sorted(expected_c_exports)
    if serval_fn_exports != exp_sorted:
        missing = sorted(set(exp_sorted) - set(serval_fn_exports))
        extra = sorted(set(serval_fn_exports) - set(exp_sorted))
        errors.append(
            f"{wasm_path.name}: C99 ABI export mismatch (got {len(serval_fn_exports)}, expected {len(exp_sorted)}; "
            f"missing={missing[:5]}, extra={extra[:5]})"
        )
    for req_mem_fn in ("malloc", "free"):
        if exports.get(req_mem_fn) != 0:
            errors.append(f"{wasm_path.name}: missing required exported allocator function {req_mem_fn!r}")
    if exports.get("memory") != 2:
        errors.append(f"{wasm_path.name}: missing exported linear memory 'memory'")
    objdump = find_llvm_tool("llvm-objdump")
    dis_out = run_cmd([objdump, "-d", str(wasm_path)])
    insn_count = 0
    simd_count = 0
    swizzle_count = 0
    relaxed_count = 0
    float_count = 0
    for ln in dis_out.splitlines():
        m_in = WASM_DISASM_INSN_RE.match(ln)
        if not m_in:
            continue
        raw_hex, mnem = m_in.group(1), m_in.group(2)
        first_byte = int(raw_hex.split()[0], 16)
        insn_count += 1
        if first_byte != 0x1B and WASM_FLOAT_MNEM_RE.match(mnem):
            float_count += 1
            if float_count <= 5:
                errors.append(f"{wasm_path.name}: unexpected float instruction {mnem!r}")
        if (first_byte == 0xFD) or WASM_SIMD_MNEM_RE.match(mnem):
            simd_count += 1
            if _is_wasm_swizzle(raw_hex, mnem):
                swizzle_count += 1
            if _is_wasm_relaxed_simd(raw_hex, mnem):
                relaxed_count += 1
                if not allow_relaxed:
                    errors.append(f"{wasm_path.name}: unexpected Relaxed-SIMD opcode {mnem!r} ({raw_hex}) in baseline SIMD128 module")
    if insn_count == 0:
        errors.append(f"{wasm_path.name}: decoded 0 instructions")
    if expect_simd and (simd_count == 0 or swizzle_count == 0):
        errors.append(f"{wasm_path.name}: expected SIMD128+swizzle instructions, got simd={simd_count}, swizzle={swizzle_count}")
    if allow_relaxed and relaxed_count == 0:
        errors.append(f"{wasm_path.name}: expected Relaxed-SIMD instructions in relaxed module, got 0")
    if (not expect_simd) and simd_count != 0:
        errors.append(f"{wasm_path.name}: scalar WASM module leaked {simd_count} SIMD128 instructions!")
    if verbose:
        print(f"  [WASM-MODULE ] {wasm_path.name:36s} size={wasm_path.stat().st_size}B imports={len(imports)} c_exports={len(serval_fn_exports)} insns={insn_count} simd={simd_count} swizzle={swizzle_count} relaxed={relaxed_count}")
    return insn_count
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
    allow_pmull: bool = False,
) -> int:
    """Audit a single AArch64 baseline/NEON/NEON_PMULL/NEON_SHA3 ELF object for ARMv8.0-A (+ optional FEAT_PMULL/FEAT_SHA3)
    purity, zero unprobed extensions, zero .init_array, and zero COMDAT/weak FUNC."""
    tier_lbl = "NEON_SHA3" if allow_sha3 else ("NEON_PMULL" if allow_pmull else ("NEON" if is_simd_leaf else "BASELINE"))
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
        rest = im.group(2).lower()
        operands = ARM64_COMMENT_STRIP_RE.sub("", rest)
        fn_allows_pmull64 = is_simd_leaf and allow_pmull and (not allow_sha3) and ("neon_pmull" in cur_fn)
        bad_pmull = (
            mnem in ("pmull", "pmull2")
            and (ARM64_CRYPTO_PMULL_RE.search(operands) or not ARM64_BASE_PMULL_RE.search(operands))
            and not (fn_allows_pmull64 and bool(ARM64_CRYPTO_PMULL_RE.search(operands)))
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
            "FEAT_SHA3 allowed, 0 AES/SHA2/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE"
            if allow_sha3
            else "0 EOR3/SHA3/AES/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE"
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
# Manifest Extraction (CMakeLists.txt + cmake/*.cmake + serval.h + serval.map)
# ---------------------------------------------------------------------------

EXPECTED_SERVAL_ABI_COUNT = 21
FORBIDDEN_LEGACY_EXPORT_RE = re.compile(
    r"^(?:serval_stream_|serval_v2_|serval_abi_version$|serval_thread_pool_)"
)
RETIRED_OBJECT_BASENAMES = frozenset({
    "serval_c_fountain.cpp",
    "serval_c_stream.cpp",
    "serval_v2_c.cpp",
    "stream_encoder.cpp",
    "stream_decoder.cpp",
    "t64_stream.cpp",
    "poly_trees.cpp",
})



# ---------------------------------------------------------------------------
# Hot-Loop SIMD Vector Stack-Spill Detector (AVX-512 %zmm & ARM64 NEON Q/Z/P)
# ---------------------------------------------------------------------------

SPILL_FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
# Restrict raw instruction-byte token widths to exact 2-hex-digit bytes (x86/ARM64 bytes)
# or a single 8-hex-digit AArch64 word so 3/4-char hex-looking mnemonics like `add`, `dec`,
# `adc`, or `fadd` are never consumed as hex bytes.
SPILL_INSN_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(?:(?:[0-9a-fA-F]{8}\s+)|(?:[0-9a-fA-F]{2}\s+)+)\s*([a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)
SPILL_INSN_NOHEX_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$")
SPILL_RELOC_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(R_(?:X86_64|AARCH64)_[A-Z0-9_]+)\s+(.*)$"
)
SPILL_EXT_BRANCH_RELOCS = frozenset({
    "R_X86_64_PLT32", "R_X86_64_PC32", "R_X86_64_PC64",
    "R_X86_64_GOTPCREL", "R_X86_64_GOTPCRELX", "R_X86_64_REX_GOTPCRELX",
    "R_AARCH64_JUMP26", "R_AARCH64_CALL26", "R_AARCH64_CONDBR19", "R_AARCH64_TSTBR14",
})
SPILL_X86_BR_RE = re.compile(r"(?:^|[\s,])(?:0x)?([0-9a-fA-F]+)\s+<")
SPILL_ARM64_BR_RE = re.compile(r"(?:^|[\s,])(?:0x)?([0-9a-fA-F]+)\s*<")
SPILL_X86_VEC_REG_RE = re.compile(r"(?:^|[^a-zA-Z0-9_])%?[xyz]mm\d+\b", re.IGNORECASE)
SlotKey = Tuple[str, int, str, int]

SPILL_X86_ATT_SLOT_RE = re.compile(
    r"(-?0x[0-9a-fA-F]+|-?\d+)?\(\s*(%rsp|%rbp)(?:\s*,\s*(%[a-zA-Z][a-zA-Z0-9]*)(?:\s*,\s*([1248]))?)?\s*\)"
)
SPILL_X86_INTEL_SLOT_RE = re.compile(
    r"\[\s*(rsp|rbp)(?:\s*\+\s*([a-zA-Z][a-zA-Z0-9]*)(?:\s*\*\s*([1248]))?)?\s*(?:([+-])\s*(0x[0-9a-fA-F]+|\d+))?\s*\]",
    re.IGNORECASE,
)
SPILL_ARM64_SLOT_RE = re.compile(
    r"\[\s*(sp|x29|fp)\s*(?:,\s*(?:#?(-?0x[0-9a-fA-F]+|-?\d+)(\s*,\s*mul\s+vl)?|([xw](?:[0-9]|[12][0-9]|30))(?:\s*,\s*(?:lsl|uxtw|sxtw|sxtx)\s*#?(\d+))?))?\s*\]",
    re.IGNORECASE,
)
SPILL_ARM64_QREG_RE = re.compile(r"\bq(?:[0-9]|[12][0-9]|3[01])\b", re.IGNORECASE)
SPILL_ARM64_ZREG_RE = re.compile(r"\bz(?:[0-9]|[12][0-9]|3[01])(?:\.[bhsdq])?\b", re.IGNORECASE)
SPILL_ARM64_PREG_RE = re.compile(r"\bp(?:[0-9]|1[0-5])(?:/[zm]|\.[bhsdq])?\b", re.IGNORECASE)


def _parse_spill_offset(raw: Optional[str], sign: str = "+") -> int:
    if not raw:
        return 0
    s = raw.strip()
    val = int(s, 16) if s.lower().startswith(("-0x", "+0x", "0x")) else int(s, 10)
    return -val if sign == "-" else val


def _fn_uses_frame_ptr(arch: str, fn_insns: Sequence[Tuple[int, str, str]]) -> bool:
    if arch == "x86_64":
        for _, mnem, ops in fn_insns:
            lm = mnem.lower()
            if lm == "enter":
                return True
            if lm in ("mov", "movq"):
                if re.search(r"^\s*%rsp\s*,\s*%rbp\s*$", ops, re.IGNORECASE):
                    return True
                if re.search(r"^\s*rbp\s*,\s*rsp\s*$", ops, re.IGNORECASE):
                    return True
            if lm in ("lea", "leaq"):
                if re.search(r"\(\s*%rsp\b[^)]*\)\s*,\s*%rbp\s*$", ops, re.IGNORECASE):
                    return True
                if re.search(r"^\s*rbp\s*,\s*\[\s*rsp\b", ops, re.IGNORECASE):
                    return True
        return False
    for _, mnem, ops in fn_insns:
        lm = mnem.lower()
        if lm in ("mov", "add", "sub"):
            if re.search(r"^\s*(?:x29|fp)\s*,\s*sp\b", ops, re.IGNORECASE):
                return True
    return False


def _split_top_level_operands(ops: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in ops:
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


X86_VEC_STORE_PREFIXES = (
    "vmovdqa", "vmovdqu", "vmovaps", "vmovups", "vmovapd", "vmovupd",
    "movdqa", "movdqu", "movaps", "movups", "movapd", "movupd",
    "vmovq", "movq", "vmovd", "movd", "vmovsd", "movsd", "vmovss", "movss",
    "vmovhps", "vmovlps", "vmovhpd", "vmovlpd",
    "vextracti", "vextractf", "vextractps", "extractps",
    "vpextr", "pextr", "vpcompress", "vcompress", "vmovnt", "movnt",
)

X86_PURE_STORE_PREFIXES = X86_VEC_STORE_PREFIXES + (
    "mov", "set", "stos", "xsave", "fxsave", "fst", "fist",
)

X86_NON_READ_PREFIXES = (
    "lea", "nop", "prefetch", "clflush", "clwb",
)


def _format_slot_key(sl: SlotKey) -> str:
    br, dp, idx, sc = sl
    if idx:
        return f"{br}+{idx}*{sc}{dp:+d}"
    return f"{br}{dp:+d}"


def _extract_x86_stack_slot(ops: str, allow_rbp: bool) -> Optional[Tuple[SlotKey, bool]]:
    """Return (slot_key, is_dest_operand) for an x86 stack memory operand, or None."""
    att_m = SPILL_X86_ATT_SLOT_RE.search(ops)
    if att_m:
        base = att_m.group(2).lower().lstrip("%")
        if base == "rbp" and not allow_rbp:
            return None
        disp = _parse_spill_offset(att_m.group(1))
        idx_reg = (att_m.group(3) or "").lower().lstrip("%")
        scale = int(att_m.group(4)) if (idx_reg and att_m.group(4)) else (1 if idx_reg else 0)
        slot: SlotKey = (base, disp, idx_reg, scale)
        parts = _split_top_level_operands(ops)
        is_dest = bool(parts and SPILL_X86_ATT_SLOT_RE.search(parts[-1]))
        return (slot, is_dest)
    intel_m = SPILL_X86_INTEL_SLOT_RE.search(ops)
    if intel_m:
        base = intel_m.group(1).lower()
        if base == "rbp" and not allow_rbp:
            return None
        idx_reg = (intel_m.group(2) or "").lower()
        scale = int(intel_m.group(3)) if (idx_reg and intel_m.group(3)) else (1 if idx_reg else 0)
        sign = intel_m.group(4) or "+"
        disp = _parse_spill_offset(intel_m.group(5), sign)
        slot = (base, disp, idx_reg, scale)
        parts = _split_top_level_operands(ops)
        is_dest = bool(parts and SPILL_X86_INTEL_SLOT_RE.search(parts[0]))
        return (slot, is_dest)
    return None


def _x86_vec_store_width(low_mnem: str, ops: str) -> int:
    if low_mnem.startswith(("vpextrb", "pextrb")):
        return 1
    if low_mnem.startswith(("vpextrw", "pextrw")):
        return 2
    if low_mnem.startswith(("vmovd", "movd", "vmovss", "movss", "vextractps", "extractps", "vpextrd", "pextrd")) and not low_mnem.startswith(("vmovdq", "movdq")):
        return 4
    if low_mnem.startswith(("vmovq", "movq", "vmovsd", "movsd", "vmovhps", "vmovlps", "vmovhpd", "vmovlpd", "vpextrq", "pextrq")):
        return 8
    if low_mnem.startswith(("vextracti128", "vextractf128", "vextracti32x4", "vextracti64x2", "vextractf32x4", "vextractf64x2")):
        return 16
    if low_mnem.startswith(("vextracti32x8", "vextracti64x4", "vextractf32x8", "vextractf64x4")):
        return 32
    lo_ops = ops.lower()
    if "zmm" in lo_ops:
        return 64
    if "ymm" in lo_ops:
        return 32
    return 16


def _extract_x86_simd_stack_write(
    mnem: str, ops: str, allow_rbp: bool
) -> Optional[Tuple[SlotKey, int]]:
    if not SPILL_X86_VEC_REG_RE.search(ops):
        return None
    low_mnem = mnem.lower()
    if not low_mnem.startswith(X86_VEC_STORE_PREFIXES):
        return None
    res = _extract_x86_stack_slot(ops, allow_rbp)
    if res is None:
        return None
    slot, is_dest = res
    if not is_dest:
        return None
    return (slot, _x86_vec_store_width(low_mnem, ops))


def _x86_reg_num(tok: str) -> Optional[int]:
    m = re.search(r"[xyz]mm(\d+)\b", tok, re.IGNORECASE)
    return int(m.group(1)) if m else None


_X86_GPR8_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9_])%?(?:[abcd][hl]|sil|dil|bpl|spl|r(?:[89]|1[0-5])b)\b",
    re.IGNORECASE,
)
_X86_GPR16_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9_])%?(?:[abcd]x|si|di|bp|sp|r(?:[89]|1[0-5])w)\b",
    re.IGNORECASE,
)
_X86_GPR32_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9_])%?(?:e(?:[abcd]x|si|di|bp|sp)|r(?:[89]|1[0-5])d)\b",
    re.IGNORECASE,
)
_X86_GPR64_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9_])%?(?:r(?:[abcd]x|si|di|bp|sp|[89]|1[0-5]))\b",
    re.IGNORECASE,
)
_X86_SUFFIXED_SCALAR_STEMS = (
    "mov", "add", "sub", "xor", "and", "or", "cmp", "test", "adc", "sbb",
    "inc", "dec", "not", "neg", "shl", "shr", "sal", "sar", "rol", "ror",
    "bt", "bts", "btr", "btc", "push", "pop", "xchg", "xadd", "cmpxchg",
)


def _x86_mem_access_width(low_mnem: str, ops: str, is_kill: bool) -> int:
    lo_ops = ops.lower()
    if SPILL_X86_VEC_REG_RE.search(ops):
        if low_mnem.startswith(("vpbroadcastb", "vpextrb", "pextrb", "vpinsrb", "pinsrb")):
            return 1
        if low_mnem.startswith(("vpbroadcastw", "vpextrw", "pextrw", "vpinsrw", "pinsrw")):
            return 2
        if low_mnem.startswith(("vmovddup", "movddup")):
            return 64 if "zmm" in lo_ops else (32 if "ymm" in lo_ops else 8)
        if low_mnem.startswith((
            "vpbroadcastq", "vbroadcastsd", "vmovq", "movq", "vmovsd", "movsd",
            "vmovhps", "vmovlps", "vmovhpd", "vmovlpd", "vpextrq", "pextrq", "vpinsrq", "pinsrq",
        )):
            return 8
        if (
            low_mnem.startswith((
                "vpbroadcastd", "vbroadcastss", "vmovd", "movd", "vmovss", "movss",
                "vextractps", "extractps", "vpextrd", "pextrd", "vpinsrd", "pinsrd",
            ))
            and not low_mnem.startswith(("vmovdq", "movdq", "vmovddup", "movddup"))
        ):
            return 4
        m_bcast = re.search(r"\{1to(\d+)\}", lo_ops)
        if m_bcast:
            bcast_n = int(m_bcast.group(1))
            vec_bytes = 64 if "zmm" in lo_ops else (32 if "ymm" in lo_ops else 16)
            by_vec = max(1, vec_bytes // bcast_n) if bcast_n > 0 else 8
            if (
                "gf2p8" in low_mnem
                or re.search(r"(?:pd2|qq2|uq2|q2|64|pd$|q$)", low_mnem)
            ):
                return max(8, by_vec)
            return max(4, by_vec) if not re.search(r"(?:ph2|ph$)", low_mnem) else by_vec
        if low_mnem.startswith((
            "vbroadcasti128", "vbroadcastf128", "vbroadcasti32x4", "vbroadcasti64x2",
            "vbroadcastf32x4", "vbroadcastf64x2",
            "vextracti128", "vextractf128", "vextracti32x4", "vextracti64x2",
            "vextractf32x4", "vextractf64x2",
        )):
            return 16
        if low_mnem.startswith((
            "vbroadcasti32x8", "vbroadcasti64x4", "vbroadcastf32x8", "vbroadcastf64x4",
            "vextracti32x8", "vextracti64x4", "vextractf32x8", "vextractf64x4",
        )):
            return 32
        if low_mnem.startswith(("vpmovzxbw", "vpmovsxbw", "pmovzxbw", "pmovsxbw")):
            return 32 if "zmm" in lo_ops else (16 if "ymm" in lo_ops else 8)
        if low_mnem.startswith(("vpmovzxbd", "vpmovsxbd", "pmovzxbd", "pmovsxbd")):
            return 16 if "zmm" in lo_ops else (8 if "ymm" in lo_ops else 4)
        if low_mnem.startswith(("vpmovzxbq", "vpmovsxbq", "pmovzxbq", "pmovsxbq")):
            return 8 if "zmm" in lo_ops else (4 if "ymm" in lo_ops else 2)
        if low_mnem.startswith(("vpmovzxwd", "vpmovsxwd", "pmovzxwd", "pmovsxwd")):
            return 32 if "zmm" in lo_ops else (16 if "ymm" in lo_ops else 8)
        if low_mnem.startswith(("vpmovzxwq", "vpmovsxwq", "pmovzxwq", "pmovsxwq")):
            return 16 if "zmm" in lo_ops else (8 if "ymm" in lo_ops else 4)
        if low_mnem.startswith(("vpmovzxdq", "vpmovsxdq", "pmovzxdq", "pmovsxdq")):
            return 32 if "zmm" in lo_ops else (16 if "ymm" in lo_ops else 8)
        if "zmm" in lo_ops:
            return 64
        if "ymm" in lo_ops:
            return 32
        return 16

    if low_mnem in ("movzbl", "movsbl", "movzbw", "movsbw", "movzbq", "movsbq"):
        return 1
    if low_mnem in ("movzwl", "movswl", "movzwq", "movswq"):
        return 2
    if low_mnem == "movslq":
        return 4
    if low_mnem.startswith("set"):
        return 1

    if "zmmword ptr" in lo_ops:
        return 64
    if "ymmword ptr" in lo_ops:
        return 32
    if "xmmword ptr" in lo_ops:
        return 16
    if "qword ptr" in lo_ops:
        return 8
    if "dword ptr" in lo_ops:
        return 4
    if "word ptr" in lo_ops:
        return 2
    if "byte ptr" in lo_ops:
        return 1

    # Inspect non-memory GPR operand width (unambiguous for unsuffixed AT&T and Intel scalar ops).
    non_mem_ops = [
        pt for pt in _split_top_level_operands(ops)
        if not SPILL_X86_ATT_SLOT_RE.search(pt) and not SPILL_X86_INTEL_SLOT_RE.search(pt)
    ]
    for pt in non_mem_ops:
        if _X86_GPR8_RE.search(pt):
            return 1
        if _X86_GPR16_RE.search(pt):
            return 2
        if _X86_GPR32_RE.search(pt):
            return 4
        if _X86_GPR64_RE.search(pt):
            return 8

    # Explicit AT&T immediate-to-memory suffixes (e.g. movb $0, 0x40(%rsp); cmpq $1, 0x40(%rsp)).
    if len(low_mnem) >= 3 and low_mnem[-1] in ("b", "w", "l", "q"):
        stem = low_mnem[:-1]
        if stem in _X86_SUFFIXED_SCALAR_STEMS:
            return {"b": 1, "w": 2, "l": 4, "q": 8}[low_mnem[-1]]

    return 1 if is_kill else 8


def _trace_x86_reg_trivial(
    fn_insns: Sequence[Tuple[int, str, str]],
    preds: Sequence[Sequence[int]],
    start_idx: int,
    target_reg: int,
    w_ops: str,
    depth: int = 0,
    vis: Optional[Set[Tuple[int, int]]] = None,
    check_start: bool = False,
) -> bool:
    """Return True iff target_reg at start_idx provably originates from zero, GPR, or plain memory load on ALL paths."""
    if depth > 5:
        return False
    if vis is None:
        vis = set()
    cur = start_idx
    src_reg = target_reg
    inspect_cur = check_start
    for _ in range(48):
        if not inspect_cur:
            ps = preds[cur]
            if not ps:
                return False
            if len(ps) > 1:
                if len(ps) > 4:
                    return False
                return all(
                    _trace_x86_reg_trivial(fn_insns, preds, p, src_reg, w_ops, depth + 1, set(vis), check_start=True)
                    for p in ps
                )
            cur = ps[0]
        inspect_cur = False
        key = (cur, src_reg)
        if key in vis:
            return False
        vis.add(key)
        _, mn, ops = fn_insns[cur]
        lm = mn.lower()
        parts = _split_top_level_operands(ops)
        if not parts:
            continue
        is_att = "%" in ops
        att_dst = _x86_reg_num(parts[-1]) if is_att else None
        intel_dst = _x86_reg_num(parts[0]) if not is_att else None
        dst_reg = att_dst if att_dst is not None else intel_dst
        if dst_reg != src_reg:
            continue
        src_parts = parts[:-1] if is_att else parts[1:]
        # Zero idiom: pxor/vpxor/xorps/vxorps/xorpd/vxorpd with identical source regs
        if lm in ("pxor", "vpxor", "vpxord", "vpxorq", "xorps", "vxorps", "xorpd", "vxorpd"):
            src_regs = [_x86_reg_num(p) for p in src_parts]
            if len(src_regs) >= 2 and all(r == src_regs[0] and r is not None for r in src_regs):
                return True
            if len(src_regs) == 1 and src_regs[0] == dst_reg:
                return True
            return False
        # GPR/mem-to-XMM move (if copying from another XMM reg, keep tracing provenance!)
        if lm.startswith(("vmovq", "movq", "vmovd", "movd")) and not lm.startswith(("vmovdq", "movdq")):
            vec_srcs = [r for r in (_x86_reg_num(p) for p in src_parts) if r is not None]
            if not vec_srcs:
                return True
            src_reg = vec_srcs[0]
            continue
        # GPR/mem lane insert into XMM: trace base vector reg (including implicit dst_reg in legacy 2-op SSE!)
        if lm.startswith(("vpinsrq", "pinsrq", "vpinsrd", "pinsrd", "vpinsrw", "pinsrw", "vpinsrb", "pinsrb")):
            vec_srcs = [r for r in (_x86_reg_num(p) for p in src_parts) if r is not None]
            if not lm.startswith("v") and dst_reg not in vec_srcs:
                vec_srcs.append(dst_reg)
            if not vec_srcs:
                return False
            return all(
                _trace_x86_reg_trivial(fn_insns, preds, cur, r, w_ops, depth + 1, set(vis), check_start=False)
                for r in vec_srcs
            )
        # Lane-pack / extract / shuffle forwarding: MUST trace ALL source vector regs (incl. legacy 2-op implicit dst!)
        if lm in (
            "vpunpcklqdq", "punpcklqdq", "punpckhqdq", "vpunpckhqdq",
            "pshufd", "vpshufd", "movhlps", "vmovhlps", "movlhps", "vmovlhps",
        ):
            vec_srcs = [r for r in (_x86_reg_num(p) for p in src_parts) if r is not None]
            if (not lm.startswith("v")) and lm != "pshufd" and dst_reg not in vec_srcs:
                vec_srcs.append(dst_reg)
            if not vec_srcs:
                return False
            if len(vec_srcs) == 1:
                src_reg = vec_srcs[0]
                continue
            return all(
                _trace_x86_reg_trivial(fn_insns, preds, cur, r, w_ops, depth + 1, set(vis), check_start=False)
                for r in vec_srcs
            )
        # Plain memory load into vector reg (16B/32B struct memcpy) or 64-bit pointer-array offset add (vpaddq)
        if lm.startswith(("vmovdqa", "vmovdqu", "vmovaps", "vmovups", "movdqa", "movdqu", "movaps", "movups")) and ("(" in ops or "[" in ops):
            return True
        if lm in ("vpaddq", "paddq") and ("(" in w_ops or "[" in w_ops) and (",8)" in w_ops or "*8" in w_ops):
            return True
        return False
    return False


def _is_x86_trivial_non_simd_copy(
    fn_insns: Sequence[Tuple[int, str, str]],
    preds: Sequence[Sequence[int]],
    w_idx: int,
    w_ops: str,
) -> bool:
    """Return True iff preheader XMM/YMM store writes a zero-idiom, plain mem-copy, or GPR-to-XMM stash."""
    w_parts = _split_top_level_operands(w_ops)
    if not w_parts:
        return False
    src_reg = _x86_reg_num(w_parts[0])
    if src_reg is None:
        src_reg = _x86_reg_num(w_parts[-1])
    if src_reg is None:
        return False
    return _trace_x86_reg_trivial(fn_insns, preds, w_idx, src_reg, w_ops, depth=0)


def _extract_x86_scalar_stack_kill(
    mnem: str, ops: str, allow_rbp: bool
) -> Optional[Tuple[SlotKey, int]]:
    """Return (slot, byte_width) overwritten by a non-SIMD pure store (kills earlier SIMD writes to those bytes)."""
    if SPILL_X86_VEC_REG_RE.search(ops):
        return None
    low_mnem = mnem.lower()
    if not (low_mnem.startswith(X86_PURE_STORE_PREFIXES) and not low_mnem.startswith(("movs", "cmov"))):
        return None
    res = _extract_x86_stack_slot(ops, allow_rbp)
    if res is None:
        return None
    slot, is_dest = res
    if not is_dest:
        return None
    return (slot, _x86_mem_access_width(low_mnem, ops, is_kill=True))


def _arm64_mem_access_width(low_mnem: str, ops: str, is_kill: bool) -> int:
    if low_mnem in ("strb", "sturb", "ldrb", "ldurb", "ldrsb", "ldursb"):
        return 1
    if low_mnem in ("strh", "sturh", "ldrh", "ldurh", "ldrsh", "ldursh"):
        return 2
    if low_mnem in ("ldrsw", "ldursw"):
        return 4
    non_bracket = re.sub(r"\[[^\]]*\]", "", ops).lower()
    if low_mnem == "ld1r":
        if re.search(r"\.(?:16|8)b\b", non_bracket):
            return 1
        if re.search(r"\.(?:8|4)h\b", non_bracket):
            return 2
        if re.search(r"\.(?:4|2)s\b", non_bracket):
            return 4
        if re.search(r"\.2d\b", non_bracket):
            return 8
        return 16
    if low_mnem == "ld1":
        return 16
    if SPILL_ARM64_QREG_RE.search(non_bracket):
        return 16
    if SPILL_ARM64_ZREG_RE.search(non_bracket) or SPILL_ARM64_PREG_RE.search(non_bracket):
        return 0
    is_pair = low_mnem in ("stp", "ldp")
    if re.search(r"\b(?:x(?:[0-9]|[12][0-9]|30|zr)|d(?:[0-9]|[12][0-9]|3[01]))\b", non_bracket):
        return 16 if is_pair else 8
    if re.search(r"\b(?:w(?:[0-9]|[12][0-9]|30|zr)|s(?:[0-9]|[12][0-9]|3[01]))\b", non_bracket):
        return 8 if is_pair else 4
    if re.search(r"\bh(?:[0-9]|[12][0-9]|3[01])\b", non_bracket):
        return 2
    if re.search(r"\bb(?:[0-9]|[12][0-9]|3[01])\b", non_bracket):
        return 1
    return 1 if is_kill else 8


def _extract_arm64_scalar_stack_kill(
    mnem: str, ops: str, allow_fp: bool
) -> Optional[List[Tuple[SlotKey, int]]]:
    low_mnem = mnem.lower()
    if low_mnem not in ("str", "stur", "stp", "strb", "sturb", "strh", "sturh"):
        return None
    if SPILL_ARM64_QREG_RE.search(ops) or SPILL_ARM64_ZREG_RE.search(ops) or SPILL_ARM64_PREG_RE.search(ops):
        return None
    slots = _extract_arm64_stack_slots(mnem, ops, allow_fp)
    if not slots:
        return None
    width = _arm64_mem_access_width(low_mnem, ops, is_kill=True)
    return [(sl, width) for sl in slots]


def _extract_x86_any_stack_read(
    mnem: str, ops: str, allow_rbp: bool
) -> Optional[Tuple[SlotKey, int]]:
    """Extract ANY stack read (SIMD, broadcast, or scalar) with exact byte width."""
    low_mnem = mnem.lower()
    if low_mnem.startswith(X86_NON_READ_PREFIXES):
        return None
    res = _extract_x86_stack_slot(ops, allow_rbp)
    if res is None:
        return None
    slot, is_dest = res
    if is_dest:
        # Pure writes (mov/vmov/set/etc.) do not read the slot; RMW ALU ops (xor/add/or/and/...) do.
        if low_mnem.startswith(X86_PURE_STORE_PREFIXES) and not low_mnem.startswith(("movs", "cmov")):
            return None
    return (slot, _x86_mem_access_width(low_mnem, ops, is_kill=False))


def _extract_arm64_stack_slots(
    mnem: str, ops: str, allow_fp: bool, is_pair_q: bool = False, is_p: bool = False, is_z: bool = False
) -> Optional[List[SlotKey]]:
    sm = SPILL_ARM64_SLOT_RE.search(ops)
    if not sm:
        return None
    base = sm.group(1).lower()
    if base == "fp":
        base = "x29"
    if base == "x29" and not allow_fp:
        return None
    idx_reg = (sm.group(4) or "").lower()
    if idx_reg:
        sh = int(sm.group(5)) if sm.group(5) else 0
        return [(base, 0, idx_reg, 1 << sh)]
    disp = _parse_spill_offset(sm.group(2))
    is_mul_vl = bool(sm.group(3))
    if is_p:
        slot_base = f"{base}_pl" if (is_mul_vl and disp != 0) else f"{base}_p"
        return [(slot_base, disp, "", 0)]
    if is_z and is_mul_vl and disp != 0:
        return [(f"{base}_vl", disp, "", 0)]
    if is_pair_q:
        return [(base, disp, "", 0), (base, disp + 16, "", 0)]
    return [(base, disp, "", 0)]


def _extract_arm64_q_stack_write(
    mnem: str, ops: str, allow_fp: bool
) -> Optional[List[Tuple[SlotKey, int]]]:
    low_mnem = mnem.lower()
    if low_mnem not in ("str", "stur", "stp"):
        return None
    has_q = bool(SPILL_ARM64_QREG_RE.search(ops))
    has_z = bool(SPILL_ARM64_ZREG_RE.search(ops))
    has_p = (not has_z) and (not has_q) and low_mnem == "str" and bool(SPILL_ARM64_PREG_RE.search(ops))
    if not (has_q or has_z or has_p):
        return None
    is_pair_q = has_q and low_mnem == "stp" and len(SPILL_ARM64_QREG_RE.findall(ops)) >= 2
    slots = _extract_arm64_stack_slots(mnem, ops, allow_fp, is_pair_q=is_pair_q, is_p=has_p, is_z=has_z)
    if not slots:
        return None
    width = 16 if has_q else 0
    return [(sl, width) for sl in slots]


def _extract_arm64_any_stack_read(
    mnem: str, ops: str, allow_fp: bool
) -> Optional[List[Tuple[SlotKey, int]]]:
    low_mnem = mnem.lower()
    if low_mnem not in (
        "ldr", "ldur", "ldp",
        "ldrb", "ldurb", "ldrh", "ldurh",
        "ldrsb", "ldursb", "ldrsh", "ldursh", "ldrsw", "ldursw",
        "ld1", "ld1r",
    ):
        return None
    has_q = bool(SPILL_ARM64_QREG_RE.search(ops))
    has_z = bool(SPILL_ARM64_ZREG_RE.search(ops))
    has_p = (not has_z) and (not has_q) and low_mnem == "ldr" and bool(SPILL_ARM64_PREG_RE.search(ops))
    is_pair_q = has_q and low_mnem == "ldp" and len(SPILL_ARM64_QREG_RE.findall(ops)) >= 2
    slots = _extract_arm64_stack_slots(mnem, ops, allow_fp, is_pair_q=is_pair_q, is_p=has_p, is_z=has_z)
    if not slots:
        return None
    width = 16 if has_q else _arm64_mem_access_width(low_mnem, ops, is_kill=False)
    return [(sl, width) for sl in slots]


def _interval_overlap_mask(lo: int, hi: int, r_lo: int, r_hi: int) -> int:
    ov_lo = max(lo, r_lo)
    ov_hi = min(hi, r_hi)
    if ov_lo >= ov_hi:
        return 0
    return ((1 << (ov_hi - ov_lo)) - 1) << (ov_lo - r_lo)


def detect_hot_loop_simd_spills_in_asm(asm_text: str, obj_label: str, arch: str, *, check_cold_call_innermost: bool = True) -> List[str]:
    """Return list of hot-loop vector register stack-spill diagnostics (empty if clean)."""
    findings: List[str] = []
    cur_func: Optional[str] = None
    fn_insns: List[Tuple[int, str, str]] = []
    fn_ext_branch_reloc: Set[int] = set()

    def flush_fn() -> None:
        if not cur_func or not fn_insns:
            return
        n_insns = len(fn_insns)
        uses_fp = _fn_uses_frame_ptr(arch, fn_insns)
        idx_by_addr = {a: idx for idx, (a, _, _) in enumerate(fn_insns)}

        # Build exact relocation-aware instruction-level CFG so unresolved .o tail-calls
        # (e.g. `jmp <next_insn>` + R_X86_64_PLT32 memset-0x4) never forge false local edges.
        succs: List[List[int]] = [[] for _ in range(n_insns)]
        preds: List[List[int]] = [[] for _ in range(n_insns)]
        back_edges: List[Tuple[int, int]] = []  # (header_idx, latch_idx)

        def _add_edge(u: int, v: int) -> None:
            succs[u].append(v)
            preds[v].append(u)

        for i, (_, mnem, ops) in enumerate(fn_insns):
            lm = mnem.lower()
            eff_lm = lm
            eff_ops = ops
            has_ext_reloc = i in fn_ext_branch_reloc
            if arch == "x86_64" and lm in ("rep", "repz", "repe", "repne", "repnz", "bnd", "notrack"):
                toks = ops.split(None, 1)
                if toks:
                    eff_lm = toks[0].lower()
                    eff_ops = toks[1].strip() if len(toks) > 1 else ""
            if arch == "x86_64":
                if eff_lm in ("ret", "retq", "retn", "ud2", "hlt", "int3"):
                    continue
                if eff_lm in ("jmp", "jmpq"):
                    if (not has_ext_reloc) and (not eff_ops.startswith("*")):
                        m = SPILL_X86_BR_RE.search(eff_ops)
                        if m:
                            ti = idx_by_addr.get(int(m.group(1), 16))
                            if ti is not None:
                                _add_edge(i, ti)
                                if ti < i:
                                    back_edges.append((ti, i))
                    continue
                if (not has_ext_reloc) and (eff_lm.startswith("j") or eff_lm in ("loop", "loope", "loopne", "loopz", "loopnz")) and not eff_ops.startswith("*"):
                    m = SPILL_X86_BR_RE.search(eff_ops)
                    if m:
                        ti = idx_by_addr.get(int(m.group(1), 16))
                        if ti is not None:
                            _add_edge(i, ti)
                            if ti < i:
                                back_edges.append((ti, i))
                if i + 1 < n_insns:
                    _add_edge(i, i + 1)
            else:
                if eff_lm in ("ret", "retaa", "retab", "udf", "brk", "br"):
                    continue
                if eff_lm == "b":
                    if not has_ext_reloc:
                        m = SPILL_ARM64_BR_RE.search(eff_ops)
                        if m:
                            ti = idx_by_addr.get(int(m.group(1), 16))
                            if ti is not None:
                                _add_edge(i, ti)
                                if ti < i:
                                    back_edges.append((ti, i))
                    continue
                if (not has_ext_reloc) and (eff_lm.startswith("b.") or eff_lm in ("cbz", "cbnz", "tbz", "tbnz")):
                    m = SPILL_ARM64_BR_RE.search(eff_ops)
                    if m:
                        ti = idx_by_addr.get(int(m.group(1), 16))
                        if ti is not None:
                            _add_edge(i, ti)
                            if ti < i:
                                back_edges.append((ti, i))
                if i + 1 < n_insns:
                    _add_edge(i, i + 1)

        # Build basic blocks and compute exact Cooper-Harvey-Kennedy dominators so ALL true
        # natural loops (including GCC rotated loops with fallthrough back-edges and out-of-line
        # tail blocks, while excluding non-dominating continue jumps inside call-containing loops)
        # are identified with 100% precision.
        leaders: Set[int] = {0}
        for i in range(n_insns):
            if len(succs[i]) != 1 or succs[i][0] != i + 1:
                if i + 1 < n_insns:
                    leaders.add(i + 1)
                for s_i in succs[i]:
                    leaders.add(s_i)
        sorted_leaders = sorted(leaders)
        bb_of_insn = [0] * n_insns
        bb_ranges: List[Tuple[int, int]] = []  # (start_insn, end_insn_exclusive)
        for bi, st in enumerate(sorted_leaders):
            en = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else n_insns
            bb_ranges.append((st, en))
            for ii in range(st, en):
                bb_of_insn[ii] = bi

        num_bb = len(bb_ranges)
        bb_succs: List[List[int]] = [[] for _ in range(num_bb)]
        bb_preds: List[List[int]] = [[] for _ in range(num_bb)]
        for bi, (_, en) in enumerate(bb_ranges):
            last_i = en - 1
            seen_s: Set[int] = set()
            for si in succs[last_i]:
                sb = bb_of_insn[si]
                if sb not in seen_s:
                    seen_s.add(sb)
                    bb_succs[bi].append(sb)
                    bb_preds[sb].append(bi)

        # Iterative postorder DFS from BB 0 to compute RPO numbering for CHK dominators
        rpo_post: List[int] = []
        vis_bb = [False] * num_bb
        dfs_stk: List[Tuple[int, int]] = [(0, 0)]
        vis_bb[0] = True
        while dfs_stk:
            u_bb, ch_i = dfs_stk[-1]
            if ch_i < len(bb_succs[u_bb]):
                dfs_stk[-1] = (u_bb, ch_i + 1)
                v_bb = bb_succs[u_bb][ch_i]
                if not vis_bb[v_bb]:
                    vis_bb[v_bb] = True
                    dfs_stk.append((v_bb, 0))
            else:
                dfs_stk.pop()
                rpo_post.append(u_bb)
        rpo_order = list(reversed(rpo_post))
        rpo_idx = {b: idx for idx, b in enumerate(rpo_order)}

        idom: Dict[int, int] = {0: 0}

        def _intersect_dom(b1: int, b2: int) -> int:
            f1, f2 = b1, b2
            while f1 != f2:
                while rpo_idx[f1] > rpo_idx[f2]:
                    f1 = idom[f1]
                while rpo_idx[f2] > rpo_idx[f1]:
                    f2 = idom[f2]
            return f1

        changed = True
        while changed:
            changed = False
            for b in rpo_order[1:]:
                new_idom: Optional[int] = None
                for p_b in bb_preds[b]:
                    if p_b in idom:
                        new_idom = p_b if new_idom is None else _intersect_dom(p_b, new_idom)
                if new_idom is not None and idom.get(b) != new_idom:
                    idom[b] = new_idom
                    changed = True

        def _bb_dominates(a: int, b: int) -> bool:
            cur = b
            while cur != a:
                nxt = idom.get(cur)
                if nxt is None or nxt == cur:
                    return False
                cur = nxt
            return True

        # Collect ALL true natural-loop back-edges (latch_bb -> header_bb where header dominates latch),
        # grouped by header_bb, plus unreachable jump-table backward edges as fail-closed fallback.
        latches_by_header: Dict[int, List[int]] = {}
        for u_bb in rpo_order:
            for v_bb in bb_succs[u_bb]:
                if _bb_dominates(v_bb, u_bb):
                    latches_by_header.setdefault(v_bb, []).append(u_bb)
        for h_i, l_i in set(back_edges):
            hb = bb_of_insn[h_i]
            lb = bb_of_insn[l_i]
            if lb not in idom:
                latches_by_header.setdefault(hb, []).append(lb)

        nat_loops: List[Tuple[int, int, Set[int], int, List[int], Set[int]]] = []
        for hb in sorted(latches_by_header.keys()):
            latches = latches_by_header[hb]
            loop_bbs: Set[int] = {hb}
            stk_bb: List[int] = []
            for lb in latches:
                if lb not in loop_bbs:
                    loop_bbs.add(lb)
                    stk_bb.append(lb)
            while stk_bb:
                u_bb = stk_bb.pop()
                for p_bb in bb_preds[u_bb]:
                    if p_bb not in loop_bbs:
                        loop_bbs.add(p_bb)
                        stk_bb.append(p_bb)
            if hb not in idom:
                fwd_bb: Set[int] = {hb}
                fstk = [hb]
                while fstk:
                    u_bb = fstk.pop()
                    for v_bb in bb_succs[u_bb]:
                        if v_bb in loop_bbs and v_bb not in fwd_bb:
                            fwd_bb.add(v_bb)
                            fstk.append(v_bb)
                if not any(lb in fwd_bb for lb in latches):
                    continue
                loop_bbs = fwd_bb
            loop_nodes: Set[int] = set()
            for b in loop_bbs:
                st, en = bb_ranges[b]
                loop_nodes.update(range(st, en))
            lo_addr = fn_insns[bb_ranges[hb][0]][0]
            hi_addr = max(fn_insns[bb_ranges[lb][1] - 1][0] for lb in latches)
            nat_loops.append((lo_addr, hi_addr, loop_nodes, hb, latches, loop_bbs))
        if not nat_loops:
            return

        # Pass 1: Record ALL SIMD-written stack slots function-wide with exact byte intervals [disp, disp+w)
        # keyed by address family (base, idx_reg, scale) so BOTH constant-disp and indexed slots get byte accuracy.
        fn_writes_by_slot: Dict[SlotKey, List[Tuple[int, int, str, str, int]]] = {}
        fn_interval_writes_by_fam: Dict[Tuple[str, str, int], List[Tuple[int, int, int, int, str, str, SlotKey]]] = {}
        fn_write_insns: List[Tuple[int, int, str, str, List[SlotKey]]] = []
        for idx, (a, mn, ops) in enumerate(fn_insns):
            if arch == "x86_64":
                w_res = _extract_x86_simd_stack_write(mn, ops, allow_rbp=uses_fp)
                if w_res is not None:
                    sl, w_bytes = w_res
                    fn_write_insns.append((idx, a, mn, ops, [sl]))
                    fn_writes_by_slot.setdefault(sl, []).append((idx, a, mn, ops, w_bytes))
                    if w_bytes > 0:
                        fam = (sl[0], sl[2], sl[3])
                        fn_interval_writes_by_fam.setdefault(fam, []).append((sl[1], w_bytes, idx, a, mn, ops, sl))
            else:
                w_arm = _extract_arm64_q_stack_write(mn, ops, allow_fp=uses_fp)
                if w_arm is not None:
                    sls = [sl for sl, _ in w_arm]
                    fn_write_insns.append((idx, a, mn, ops, sls))
                    for sl, w_bytes in w_arm:
                        fn_writes_by_slot.setdefault(sl, []).append((idx, a, mn, ops, w_bytes))
                        if w_bytes > 0:
                            fam = (sl[0], sl[2], sl[3])
                            fn_interval_writes_by_fam.setdefault(fam, []).append((sl[1], w_bytes, idx, a, mn, ops, sl))

        if not fn_writes_by_slot:
            return

        # Pass 1b: Record non-SIMD pure stack stores (scalar kills) with exact byte intervals [disp, disp+w).
        # Sound conservative rule: never kill indexed stack slots (k_sl[2] != "") because the index register
        # may differ between store and read.
        fn_kills_by_slot: Dict[SlotKey, Set[int]] = {}
        fn_interval_kills_by_fam: Dict[Tuple[str, str, int], List[Tuple[int, int, int]]] = {}
        for idx, (_, mn, ops) in enumerate(fn_insns):
            if arch == "x86_64":
                k_res = _extract_x86_scalar_stack_kill(mn, ops, allow_rbp=uses_fp)
                if k_res is not None:
                    k_sl, k_bytes = k_res
                    if k_sl[2]:
                        continue
                    fn_kills_by_slot.setdefault(k_sl, set()).add(idx)
                    if k_bytes > 0:
                        fam = (k_sl[0], k_sl[2], k_sl[3])
                        fn_interval_kills_by_fam.setdefault(fam, []).append((k_sl[1], k_bytes, idx))
            else:
                k_arm = _extract_arm64_scalar_stack_kill(mn, ops, allow_fp=uses_fp)
                if k_arm:
                    for k_sl, k_bytes in k_arm:
                        if k_sl[2]:
                            continue
                        fn_kills_by_slot.setdefault(k_sl, set()).add(idx)
                        if k_bytes > 0:
                            fam = (k_sl[0], k_sl[2], k_sl[3])
                            fn_interval_kills_by_fam.setdefault(fam, []).append((k_sl[1], k_bytes, idx))

        def _has_overlapping_simd_write(r_sl: SlotKey, r_bytes: int) -> bool:
            if r_sl in fn_writes_by_slot:
                return True
            if r_bytes > 0:
                r_lo = r_sl[1]
                r_hi = r_lo + r_bytes
                fam = (r_sl[0], r_sl[2], r_sl[3])
                for w_disp, w_bytes, *_ in fn_interval_writes_by_fam.get(fam, ()):
                    if r_lo < w_disp + w_bytes and w_disp < r_hi:
                        return True
            return False

        def _reaching_simd_writes(r_idx: int, r_sl: SlotKey, r_bytes: int) -> List[Tuple[SlotKey, int, int, str, str]]:
            reached_by_widx: Dict[int, Tuple[SlotKey, int, int, str, str]] = {}

            # 1. Exact byte-interval bitmask dataflow for all fixed-width slots (constant-disp AND indexed!)
            if r_bytes > 0:
                r_lo = r_sl[1]
                r_hi = r_lo + r_bytes
                fam = (r_sl[0], r_sl[2], r_sl[3])
                w_map: Dict[int, Tuple[int, SlotKey, int, str, str]] = {}
                for w_disp, w_bytes, w_idx, aw, mnw, opsw, w_sl in fn_interval_writes_by_fam.get(fam, ()):
                    wm = _interval_overlap_mask(w_disp, w_disp + w_bytes, r_lo, r_hi)
                    if wm:
                        if w_idx in w_map:
                            prev_wm, prev_sl, prev_aw, prev_mn, prev_ops = w_map[w_idx]
                            w_map[w_idx] = (prev_wm | wm, prev_sl, prev_aw, prev_mn, prev_ops)
                        else:
                            w_map[w_idx] = (wm, w_sl, aw, mnw, opsw)
                if w_map:
                    k_map: Dict[int, int] = {}
                    for k_disp, k_bytes, k_idx in fn_interval_kills_by_fam.get(fam, ()):
                        km = _interval_overlap_mask(k_disp, k_disp + k_bytes, r_lo, r_hi)
                        if km:
                            k_map[k_idx] = k_map.get(k_idx, 0) | km
                    init_mask = (1 << r_bytes) - 1
                    seen_mask: Dict[int, int] = {}
                    stk: List[Tuple[int, int]] = [(p_idx, init_mask) for p_idx in preds[r_idx]]
                    while stk:
                        u, m = stk.pop()
                        prev_m = seen_mask.get(u, 0)
                        new_m = m & ~prev_m
                        if new_m == 0:
                            continue
                        seen_mask[u] = prev_m | new_m
                        if u in w_map:
                            w_mask, w_sl, aw, mnw, opsw = w_map[u]
                            if new_m & w_mask:
                                reached_by_widx[u] = (w_sl, u, aw, mnw, opsw)
                                new_m &= ~w_mask
                        if u in k_map:
                            new_m &= ~k_map[u]
                        if new_m:
                            for p_idx in preds[u]:
                                if new_m & ~seen_mask.get(p_idx, 0):
                                    stk.append((p_idx, new_m))

            # 2. Exact SlotKey fallback strictly for variable-length SVE slots (w_bytes == 0 / r_bytes == 0)
            exact_writes = [
                (w_idx, aw, mnw, opsw)
                for (w_idx, aw, mnw, opsw, w_bytes) in fn_writes_by_slot.get(r_sl, ())
                if r_bytes <= 0 or w_bytes <= 0
            ]
            if exact_writes:
                target_w = {w_idx: (r_sl, aw, mnw, opsw) for w_idx, aw, mnw, opsw in exact_writes}
                kills = fn_kills_by_slot.get(r_sl, set())
                vis: Set[int] = set()
                stack = list(preds[r_idx])
                while stack:
                    u = stack.pop()
                    if u in vis:
                        continue
                    vis.add(u)
                    if u in target_w:
                        w_sl, aw, mnw, opsw = target_w[u]
                        reached_by_widx[u] = (w_sl, u, aw, mnw, opsw)
                        continue
                    if u in kills:
                        continue
                    for p_idx in preds[u]:
                        if p_idx not in vis:
                            stack.append(p_idx)

            return list(reached_by_widx.values())

        # Pass 2: Record ALL stack reads (regardless of consumer register class) overlapping a SIMD-written interval.
        fn_reads: List[Tuple[int, int, str, str, List[Tuple[SlotKey, int]]]] = []
        for idx, (a, mn, ops) in enumerate(fn_insns):
            if arch == "x86_64":
                r_res = _extract_x86_any_stack_read(mn, ops, allow_rbp=uses_fp)
                if r_res is not None:
                    r_sl, r_bytes = r_res
                    if _has_overlapping_simd_write(r_sl, r_bytes):
                        fn_reads.append((idx, a, mn, ops, [(r_sl, r_bytes)]))
            else:
                r_arm = _extract_arm64_any_stack_read(mn, ops, allow_fp=uses_fp)
                if r_arm:
                    ov = [(r_sl, r_bytes) for r_sl, r_bytes in r_arm if _has_overlapping_simd_write(r_sl, r_bytes)]
                    if ov:
                        fn_reads.append((idx, a, mn, ops, ov))

        seen: Set[Tuple[int, str]] = set()
        def _is_call_insn(ni: int) -> bool:
            mn_l = fn_insns[ni][1].lower()
            if arch == "x86_64":
                return mn_l in ("call", "callq")
            return mn_l in ("bl", "blr")

        all_loop_node_sets = [ln for _, _, ln, _, _, _ in nat_loops]
        for lo, hi, loop_nodes, hb, latches, loop_bbs in nat_loops:
            loop_call_nodes: Set[int] = {ni for ni in loop_nodes if _is_call_insn(ni)}
            active_read_nodes: Set[int] = loop_nodes
            if loop_call_nodes:
                is_innermost = not any(other < loop_nodes for other in all_loop_node_sets)
                if not (check_cold_call_innermost and is_innermost):
                    continue
                call_bbs: Set[int] = {bb_of_insn[ni] for ni in loop_call_nodes}
                # In innermost SIMD leaf loops, compute the exact set of basic blocks lying on
                # at least one call-free cycle from header `hb` to `latches` inside `loop_bbs - call_bbs`
                # (forward reachability from hb intersected with backward reachability from reachable latches).
                # Audits ONLY reads on call-free cycle blocks (preventing false positives on cold-only
                # call-branch reloads) while keeping reaching-write analysis unblocked (catching
                # loop-carried hot reloads written in a first-iteration cold branch before a call).
                cf_cycle_bbs: Set[int] = set()
                if hb not in call_bbs:
                    fwd_cf: Set[int] = {hb}
                    f_stk: List[int] = [hb]
                    while f_stk:
                        u_bb = f_stk.pop()
                        for v_bb in bb_succs[u_bb]:
                            if v_bb in loop_bbs and v_bb not in call_bbs and v_bb not in fwd_cf:
                                fwd_cf.add(v_bb)
                                f_stk.append(v_bb)
                    reach_latches = [lb for lb in latches if lb in fwd_cf]
                    if reach_latches:
                        bwd_cf: Set[int] = set(reach_latches)
                        b_stk: List[int] = list(reach_latches)
                        while b_stk:
                            u_bb = b_stk.pop()
                            if u_bb == hb:
                                continue
                            for p_bb in bb_preds[u_bb]:
                                if p_bb in fwd_cf and p_bb not in bwd_cf:
                                    bwd_cf.add(p_bb)
                                    b_stk.append(p_bb)
                        cf_cycle_bbs = fwd_cf & bwd_cf
                if not cf_cycle_bbs:
                    continue
                active_read_nodes = set()
                for b in cf_cycle_bbs:
                    st_i, en_i = bb_ranges[b]
                    active_read_nodes.update(range(st_i, en_i))
            spilled: Set[SlotKey] = set()
            reached_outer_writes: List[Tuple[SlotKey, int, str, str]] = []
            loop_reads: List[Tuple[int, int, str, str, List[SlotKey]]] = []
            for idx, a, mn, ops, r_specs in fn_reads:
                if idx not in active_read_nodes:
                    continue
                hit_slots: List[SlotKey] = []
                r_is_vec = bool(SPILL_X86_VEC_REG_RE.search(ops)) if arch == "x86_64" else bool(
                    SPILL_ARM64_QREG_RE.search(ops) or SPILL_ARM64_ZREG_RE.search(ops) or SPILL_ARM64_PREG_RE.search(ops)
                )
                for r_sl, r_bytes in r_specs:
                    rw_hits = _reaching_simd_writes(idx, r_sl, r_bytes)
                    for w_sl, w_idx, aw, mnw, opsw in rw_hits:
                        if arch == "x86_64" and (not r_is_vec) and (w_idx not in loop_nodes) and _is_x86_trivial_non_simd_copy(fn_insns, preds, w_idx, opsw):
                            continue
                        spilled.add(w_sl)
                        if w_sl not in hit_slots:
                            hit_slots.append(w_sl)
                        if w_idx not in loop_nodes:
                            reached_outer_writes.append((w_sl, aw, mnw, opsw))
                if hit_slots:
                    loop_reads.append((idx, a, mn, ops, hit_slots))
            if not spilled:
                continue
            for sl, aw, mnw, opsw in reached_outer_writes:
                if (aw, "W") not in seen:
                    seen.add((aw, "W"))
                    findings.append(
                        f"{obj_label}:{cur_func} preheader/outer-spill for hot-loop [0x{lo:x}..0x{hi:x}] "
                        f"{arch} SIMD spill W [{_format_slot_key(sl)}] at 0x{aw:x}: {mnw} {opsw}"
                    )
            for idx, a, mn, ops, sls in fn_write_insns:
                if idx in loop_nodes:
                    hit = [sl for sl in sls if sl in spilled]
                    if hit and (a, "W") not in seen:
                        seen.add((a, "W"))
                        findings.append(
                            f"{obj_label}:{cur_func} hot-loop [0x{lo:x}..0x{hi:x}] {arch} SIMD spill "
                            f"W [{_format_slot_key(hit[0])}] at 0x{a:x}: {mn} {ops}"
                        )
            for idx, a, mn, ops, matched in loop_reads:
                hit = [sl for sl in matched if sl in spilled]
                if hit and (a, "R") not in seen:
                    seen.add((a, "R"))
                    findings.append(
                        f"{obj_label}:{cur_func} hot-loop [0x{lo:x}..0x{hi:x}] {arch} SIMD spill "
                        f"R [{_format_slot_key(hit[0])}] at 0x{a:x}: {mn} {ops}"
                    )

    for raw_ln in asm_text.splitlines():
        line = raw_ln.rstrip()
        if not line:
            continue
        fh = SPILL_FUNC_HDR_RE.match(line)
        if fh:
            flush_fn()
            cur_func = fh.group(2)
            fn_insns = []
            fn_ext_branch_reloc = set()
            continue
        rm = SPILL_RELOC_RE.match(line)
        if rm and cur_func is not None:
            if fn_insns and rm.group(2) in SPILL_EXT_BRANCH_RELOCS:
                fn_ext_branch_reloc.add(len(fn_insns) - 1)
            continue
        im = SPILL_INSN_RE.match(line) or SPILL_INSN_NOHEX_RE.match(line)
        if im and cur_func is not None:
            fn_insns.append((int(im.group(1), 16), im.group(2), (im.group(3) or "").strip()))
    flush_fn()
    return findings

def audit_simd_hot_loop_spills(obj_path: Path, arch: str, errors: List[str], *, is_simd_leaf: bool = True) -> None:
    objdump_bin = (find_arm64_objdump() or "objdump") if arch == "arm64" else (shutil.which("objdump") or "objdump")
    asm = run_cmd([objdump_bin, "-d", "-r", "-C", str(obj_path)])
    for sp in detect_hot_loop_simd_spills_in_asm(asm, obj_path.name, arch, check_cold_call_innermost=is_simd_leaf):
        errors.append(f"Hot-loop SIMD vector stack spill: {sp}")


def parse_tu_manifest(source_dir: Path) -> Dict[str, str]:
    """Return normalized_source_relpath -> ISA tier from canonical cmake/native_sources.manifest."""
    cmake_files = [source_dir / "CMakeLists.txt"] + sorted((source_dir / "cmake").glob("*.cmake"))
    legacy_re = re.compile(r"\bcheetah_rateless_add_sources\s*\(")
    for cf in cmake_files:
        if not cf.is_file():
            continue
        cleaned_lines = [re.sub(r"#.*$", "", ln) for ln in cf.read_text(encoding="utf-8").splitlines()]
        if legacy_re.search("\n".join(cleaned_lines)):
            raise RuntimeError(f"Forbidden legacy cheetah_rateless_add_sources() call in {cf}")

    manifest_file = source_dir / "cmake" / "native_sources.manifest"
    if not manifest_file.is_file():
        raise RuntimeError(f"Missing canonical native source manifest: {manifest_file}")
    manifest: Dict[str, str] = {}
    for lineno, raw in enumerate(manifest_file.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" not in line:
            raise RuntimeError(f"Malformed manifest line {manifest_file}:{lineno}: {raw!r}")
        tier_raw, rel_raw = line.split("|", 1)
        tier = tier_raw.strip()
        rel = os.path.normpath(rel_raw.strip().replace("\\", "/")).replace("\\", "/")
        if tier not in VALID_TIERS:
            raise RuntimeError(f"Unknown ISA tier '{tier}' in {manifest_file}:{lineno}")
        if not rel.endswith((".cpp", ".cc", ".c")) or not (source_dir / rel).is_file():
            raise RuntimeError(f"Missing or invalid source path '{rel}' in {manifest_file}:{lineno}")
        if rel in manifest and manifest[rel] != tier:
            raise RuntimeError(f"Conflicting ISA tier for {rel}: {manifest[rel]} vs {tier}")
        manifest[rel] = tier
    return manifest


def _validate_serval_export_list(syms: Sequence[str], label: str) -> List[str]:
    seen: Set[str] = set()
    dups: List[str] = []
    legacy: List[str] = []
    for sym in syms:
        if sym in seen:
            dups.append(sym)
        seen.add(sym)
        if FORBIDDEN_LEGACY_EXPORT_RE.search(sym):
            legacy.append(sym)
    if dups:
        raise RuntimeError(f"Duplicate SERVAL_1.0 symbols in {label}: {sorted(set(dups))}")
    if legacy:
        raise RuntimeError(f"Forbidden legacy v1/v2 symbol(s) in {label}: {sorted(set(legacy))}")
    if len(seen) != EXPECTED_SERVAL_ABI_COUNT:
        raise RuntimeError(
            f"Expected exact {EXPECTED_SERVAL_ABI_COUNT} SERVAL_1.0 symbols in {label} (found {len(seen)})"
        )
    return sorted(seen)


def parse_header_c_exports(header_path: Path) -> List[str]:
    if not header_path.is_file():
        raise RuntimeError(f"Missing public C99 header: {header_path}")
    text = header_path.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    if re.search(r"\bSERVAL_C_API\b", text):
        raise RuntimeError(f"Forbidden legacy SERVAL_C_API macro in {header_path}")
    syms = re.findall(
        r"\bSERVAL_API\b[^;{}]*?\bSERVAL_CALL\s+(serval_[A-Za-z0-9_]+)\s*\(",
        text,
        flags=re.S,
    )
    return _validate_serval_export_list(syms, str(header_path))


def parse_cmake_c_manifest(cmake_path: Path) -> List[str]:
    """Parse exact 21-symbol `_serval_exported_symbols` in cmake/c_api.cmake, rejecting legacy
    v1/v2 symbol lists, variable indirection, unknown tokens, or duplicate entries."""
    if not cmake_path.is_file():
        raise RuntimeError(f"Missing CMake C ABI manifest: {cmake_path}")
    text = cmake_path.read_text(encoding="utf-8")
    text = re.sub(r"#.*$", "", text, flags=re.M)

    if re.search(r"\b_serval_c_(?:v1_|v2_)?exported_symbols\b", text):
        raise RuntimeError(f"Forbidden legacy _serval_c_*_exported_symbols manifest in {cmake_path}")

    stmt_re = re.compile(
        r"\b(?:(set)\s*\(\s*(_serval_exported_symbols)\b|(list)\s*\(\s*APPEND\s+(_serval_exported_symbols)\b)(.*?)\)",
        flags=re.S,
    )
    sym_tok_re = re.compile(r"^serval_[A-Za-z0-9_]+$")

    items: Optional[List[str]] = None
    for m in stmt_re.finditer(text):
        is_set = m.group(1) is not None
        body = m.group(5)
        expanded: List[str] = []
        for raw_tok in body.split():
            tok = raw_tok.strip('"')
            if not tok:
                continue
            if tok.startswith("${"):
                raise RuntimeError(
                    f"Forbidden variable indirection '{raw_tok}' in _serval_exported_symbols in {cmake_path}"
                )
            if not sym_tok_re.match(tok):
                raise RuntimeError(
                    f"Unexpected non-serval token '{raw_tok}' in _serval_exported_symbols in {cmake_path}"
                )
            expanded.append(tok)
        if is_set or items is None:
            items = expanded
        else:
            items.extend(expanded)

    if items is None:
        raise RuntimeError(f"Missing required _serval_exported_symbols manifest in {cmake_path}")
    return _validate_serval_export_list(items, str(cmake_path))


def parse_version_script_manifest(map_path: Path) -> List[str]:
    """Parse `src/serval.map` strictly as a SINGLE standalone `SERVAL_1.0 { global: ...; local: *; };`
    version block, rejecting multiple blocks, parent inheritance, wildcards in global:, or extra tokens."""
    if not map_path.is_file():
        raise RuntimeError(f"Missing linker version script: {map_path}")
    text = map_path.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"#.*$", "", text, flags=re.M).strip()

    block_m = re.fullmatch(
        r"SERVAL_1\.0\s*\{\s*global\s*:(.*?)\blocal\s*:\s*\*\s*;\s*\}\s*;",
        text,
        flags=re.S,
    )
    if block_m is None:
        raise RuntimeError(
            f"{map_path} must contain exactly one standalone 'SERVAL_1.0 {{ global: ...; local: *; }};' block "
            f"(no extra version blocks, no parent-node inheritance, no extra trailing tokens)"
        )
    global_body = block_m.group(1)
    if "{" in global_body or "}" in global_body or ":" in global_body:
        raise RuntimeError(f"Malformed tokens/nested block inside global: section of {map_path}")
    raw_entries = [e.strip() for e in global_body.split(";")]
    if not raw_entries or raw_entries[-1] != "":
        raise RuntimeError(f"Missing trailing semicolon in global: section of {map_path}")
    syms: List[str] = []
    sym_tok_re = re.compile(r"^serval_[A-Za-z0-9_]+$")
    for ent in raw_entries[:-1]:
        if not ent or not sym_tok_re.match(ent):
            raise RuntimeError(f"Invalid symbol entry '{ent}' in global: section of {map_path}")
        syms.append(ent)
    return _validate_serval_export_list(syms, str(map_path))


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
    bt_serval = detect_cmake_bool_from_cache(build_dir, "SERVAL_BUILD_TESTS")
    bt_global = detect_cmake_bool_from_cache(build_dir, "BUILD_TESTING")
    if bt_serval is False or bt_global is False:
        return True
    if bt_serval is True:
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
        build_dir / "CMakeFiles" / "serval.dir",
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
                objs.extend(sorted([*cfg_dir.rglob("*.o"), *cfg_dir.rglob("*.obj")]))
        else:
            objs.extend(sorted([*td.rglob("*.o"), *td.rglob("*.obj")]))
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
    if PCLMUL_RE.match(mnem):
        return f"forbidden PCLMUL/VPCLMULQDQ instruction '{mnem}' in {tier} TU"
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
        return None

    if tier == "AVX2":
        if is_evex:
            return "forbidden EVEX instruction in AVX2 TU"
        if GFNI_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden GFNI/FMA/F16C instruction in AVX2 TU ('{mnem}')"
        # PCLMUL/VPCLMULQDQ is unconditionally rejected across all x86 tiers above.
        # Note: CPUID gates AVX2+ on has_bmi1 (src/serval_cpuid.cpp) and Clang -mtune=znver5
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
        # PCLMUL/VPCLMULQDQ is unconditionally rejected across all x86 tiers above.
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
        is_wasm_art = (art.read_bytes()[:4] == b"\x00asm") or (
            art.suffix == ".a" and b"\x00asm" in art.read_bytes()[:512]
        )
        nm_bin = find_llvm_tool("llvm-nm") if is_wasm_art else "nm"
        out = run_cmd([nm_bin, "-C", str(art)])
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

    # Enforce named SERVAL_1.0 ELF symbol versioning (.gnu.version_d + @@SERVAL_1.0 on all 21 exports)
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


SVE2_LEAF_ALLOWED_MNEMONICS = frozenset((
    "add adds and b b.eq b.ne b.lo b.cc b.hs b.cs b.hi b.le b.lt b.ge b.gt b.ls "
    "cbz cbnz cmp cmplt cset eor eor3 eorv fmov incb inch incd index ld1b ld1h "
    "ld1d ld1rqb ldp ldr ldrb ldrh lsl lsr mov movprfx neg nop orr orv ptest ptrue "
    "ret smin sqsub st1b st1d st2b stp str sub subs sxtb sxtw tbl tbnz tbz trn1 trn2 "
    "whilelo cntb cnth cntd addvl rdvl ubfx uxtb uxth"
).split())


def audit_arm64_linked_elf(
    elf_path: Path,
    simd_objs_by_tier: Dict[str, List[Path]],
    errors: List[str],
    verbose: bool,
    sve2_leaf_obj: Optional[Path] = None,
) -> int:
    """Verify zero non-ARMv8.0-A instructions leaked outside NEON_SHA3/SVE2 leaf functions in a linked AArch64 ELF."""
    allowed_sha3_syms: Set[str] = set()
    allowed_sve2_syms: Set[str] = set()
    for tier, tier_objs in simd_objs_by_tier.items():
        for obj in tier_objs:
            nm_out = run_cmd(["nm", "--defined-only", str(obj)])
            for line in nm_out.splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                    sym_name = parts[2].split("@")[0]
                    if tier == "NEON_SHA3":
                        allowed_sha3_syms.add(sym_name)
    if sve2_leaf_obj is not None and sve2_leaf_obj.is_file():
        nm_out = run_cmd(["nm", "--defined-only", str(sve2_leaf_obj)])
        for line in nm_out.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                allowed_sve2_syms.add(parts[2].split("@")[0])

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
        allow_sve2_here = (cur_sym in allowed_sve2_syms) or (base_sym in allowed_sve2_syms)
        if allow_sve2_here:
            rest = im.group(2).lower()
            operands = ARM64_COMMENT_STRIP_RE.sub("", rest)
            if mnem not in SVE2_LEAF_ALLOWED_MNEMONICS or re.search(r"\b(?:w?sp|fp|x29|za|zt0)\b", operands):
                leaks += 1
                if leaks <= 5:
                    errors.append(
                        f"{elf_path.name}: forbidden SVE2 leaf instruction or stack access in <{cur_sym}>: '{mnem}{rest.rstrip()}'"
                    )
            continue
        allow_sha3_here = (cur_sym in allowed_sha3_syms) or (base_sym in allowed_sha3_syms)
        allow_pmull64_here = ("neon_pmull" in cur_sym) and not allow_sha3_here
        rest = im.group(2).lower()
        operands = ARM64_COMMENT_STRIP_RE.sub("", rest)
        bad_pmull = (
            mnem in ("pmull", "pmull2")
            and (ARM64_CRYPTO_PMULL_RE.search(operands) or not ARM64_BASE_PMULL_RE.search(operands))
            and not (allow_pmull64_here and bool(ARM64_CRYPTO_PMULL_RE.search(operands)))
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
        k for k, v in active_manifest.items() if v not in ("BASELINE", "NEON", "NEON_PMULL", "NEON_SHA3", "WASM_SIMD128")
    )
    wasm_simd_enabled = detect_cmake_bool_from_cache(build_dir, "SERVAL_ENABLE_WASM_SIMD128") is not False
    wasm_relaxed_enabled = detect_cmake_bool_from_cache(build_dir, "SERVAL_WASM_RELAXED_SIMD") is True
    expected_wasm_simd = (
        sorted(k for k, v in active_manifest.items() if v == "WASM_SIMD128")
        if wasm_simd_enabled
        else []
    )
    if detect_cmake_bool_from_cache(build_dir, "SERVAL_NEON_TARGET_SPECIFIC") is True:
        print(
            f"ERROR: forbidden SERVAL_NEON_TARGET_SPECIFIC=ON in {build_dir}/CMakeCache.txt (ARMv8.0-A baseline required)",
            file=sys.stderr,
        )
        return 2
    arm64_has_sha3_cache = detect_cmake_bool_from_cache(build_dir, "_sv_has_arm64_sha3")
    arm64_expect_sha3 = arm64_has_sha3_cache is not False
    arm64_has_pmull_cache = detect_cmake_bool_from_cache(build_dir, "_sv_has_arm64_pmull")
    arm64_expect_pmull = arm64_has_pmull_cache is not False
    expected_arm64_simd = sorted(
        k
        for k, v in active_manifest.items()
        if v == "NEON"
        or (v == "NEON_PMULL" and arm64_expect_pmull)
        or (v == "NEON_SHA3" and arm64_expect_sha3)
    )
    for req_avx128 in (
        "src/internal/kernels/kernels_avx128.cpp",
        "src/internal/v2_stream/v2_stream_avx128.cpp",
    ):
        if active_manifest.get(req_avx128) != "AVX128":
            print(
                f"ERROR: required AVX128 TU {req_avx128} missing or misclassified in CMake manifest: {active_manifest.get(req_avx128)!r}",
                file=sys.stderr,
            )
            return 2
    min_baseline = 11
    min_x86_simd = 14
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
    is_wasm_build = objs[0].read_bytes()[:4] == b"\x00asm"
    is_arm64_build = (not is_wasm_build) and ("AArch64" in run_cmd(["readelf", "-h", str(objs[0])]))

    errors: List[str] = []
    archive = build_dir / "libserval.a"
    has_leaf = is_arm64_build and archive.is_file() and "serval_sve2.cpp.o" in run_cmd(["ar", "t", str(archive)]).splitlines()
    if is_arm64_build and detect_cmake_bool_from_cache(build_dir, "SERVAL_SVE2") and not has_leaf:
        errors.append("Missing SVE2 object in libserval.a")
    if has_leaf:
        leaf = build_dir / "CMakeFiles/serval_sve2.dir/src/serval_sve2.cpp.o"
        if not leaf.is_file() or subprocess.check_output(["ar", "p", str(archive), leaf.name]) != leaf.read_bytes():
            errors.append(f"SVE2 archive member does not match {leaf}")
        else:
            errors.extend(audit_sve2_leaf(leaf))
    seen_baseline_sources: Set[str] = set()
    seen_simd_sources: Set[str] = set()
    seen_sources_by_target: Dict[str, Set[str]] = {}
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

    cr_archive = find_artifact(build_dir, "libserval.a", args.config)
    cr_archive_members: Optional[Set[str]] = None
    ar_tool = find_llvm_tool("llvm-ar") if is_wasm_build else ("ar" if shutil.which("ar") else None)
    if cr_archive is not None and ar_tool is not None:
        cr_archive_members = {
            os.path.basename(ln.strip())
            for ln in run_cmd([ar_tool, "t", str(cr_archive)]).splitlines()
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
            or src_bn.startswith("fwht_")
            or src_bn in RETIRED_OBJECT_BASENAMES
            or "/fountain/" in f"/{src_rel}/"
            or "/v2_fountain/" in f"/{src_rel}/"
            or "/stream/" in f"/{src_rel}/"
            or "/poly_trees/" in f"/{src_rel}/"
        ):
            errors.append(
                f"Unexpected retired legacy object file present (clean/reconfigure build dir): {obj}"
            )
            continue
        tier = active_manifest.get(src_rel)
        if tier is None:
            errors.append(f"Unclassified library object file (update CMake manifest): {obj} (rel={src_rel})")
            continue
        if is_wasm_build:
            if tier not in ("BASELINE", "WASM_SIMD128"):
                errors.append(f"Unexpected non-WASM SIMD object ({tier}) in wasm32 build: {obj}")
                continue
            if tier == "WASM_SIMD128" and not wasm_simd_enabled:
                errors.append(f"Unexpected WASM_SIMD128 object when SERVAL_ENABLE_WASM_SIMD128=OFF: {obj}")
                continue
            insns = audit_wasm_object(
                obj, tier, errors, args.verbose, allow_relaxed=(tier == "WASM_SIMD128" and wasm_relaxed_enabled)
            )
        elif is_arm64_build:
            if tier not in ("BASELINE", "NEON", "NEON_PMULL", "NEON_SHA3"):
                errors.append(f"Unexpected x86-64 SIMD object ({tier}) in AArch64 build: {obj}")
                continue
            if tier == "NEON_PMULL" and not arm64_expect_pmull:
                if cr_archive_members is not None and obj.name not in cr_archive_members:
                    continue
                errors.append(
                    f"Unexpected linked NEON_PMULL object when NEON_PMULL is disabled: {obj}"
                )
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
                allow_pmull=(tier == "NEON_PMULL"),
            )
            audit_simd_hot_loop_spills(obj, "arm64", errors, is_simd_leaf=(tier != "BASELINE"))
        else:
            if tier in ("NEON", "NEON_PMULL", "NEON_SHA3", "WASM_SIMD128"):
                errors.append(f"Unexpected {tier} object in x86-64 build: {obj}")
                continue
            insns, _ = audit_object(obj, tier, errors, args.verbose)
            audit_simd_hot_loop_spills(obj, "x86_64", errors, is_simd_leaf=(tier != "BASELINE"))
        total_insns += insns
        rel_obj_parts = obj.relative_to(build_dir).parts
        if len(rel_obj_parts) >= 2 and rel_obj_parts[0] == "CMakeFiles" and rel_obj_parts[1].endswith(".dir"):
            seen_sources_by_target.setdefault(rel_obj_parts[1], set()).add(src_rel)
        if tier == "BASELINE":
            baseline_obj_count += 1
            seen_baseline_sources.add(src_rel)
        else:
            simd_obj_count += 1
            seen_simd_sources.add(src_rel)
            simd_objs_by_tier.setdefault(tier, []).append(obj)

    for legacy_dir_name in ("cheetah_rateless.dir", "serval_c.dir"):
        leg_dir = build_dir / "CMakeFiles" / legacy_dir_name
        if leg_dir.is_dir():
            errors.append(f"Forbidden legacy CMake target directory present in {build_dir}: {leg_dir}")
    if find_artifact(build_dir, "libcheetah_rateless.a", args.config) is not None:
        errors.append(f"Forbidden legacy static archive libcheetah_rateless.a present in {build_dir}")

    for legacy_hdr in (
        source_dir / "include" / "serval" / "serval_c.h",
        source_dir / "include" / "cheetah_rateless.hpp",
        source_dir / "include" / "cheetah_rateless",
    ):
        if legacy_hdr.exists():
            errors.append(f"Forbidden legacy header path present in source tree: {legacy_hdr}")

    # Require complete native static archive libserval.a containing all expected baseline + arch SIMD objects
    if cr_archive is None:
        errors.append(f"Required complete static library libserval.a not found under {build_dir}")
    elif cr_archive_members is not None:
        expected_arch_simd = (
            expected_wasm_simd if is_wasm_build else (expected_arm64_simd if is_arm64_build else expected_x86_simd)
        )
        expected_all_tus = list(expected_baseline) + list(expected_arch_simd)
        missing_in_ar = sorted(
            tu for tu in expected_all_tus if (f"{os.path.basename(tu)}.o" not in cr_archive_members and f"{os.path.basename(tu)}.obj" not in cr_archive_members)
        )
        if missing_in_ar:
            errors.append(
                f"Incomplete static archive {cr_archive.name}: missing {len(missing_in_ar)} object(s): {missing_in_ar}"
            )

    missing_baseline = sorted(set(expected_baseline) - seen_baseline_sources)
    if missing_baseline:
        errors.append(f"Missing expected baseline TUs in {build_dir}: {missing_baseline}")
    expected_simd_for_arch = (
        expected_wasm_simd if is_wasm_build else (expected_arm64_simd if is_arm64_build else expected_x86_simd)
    )
    missing_simd = sorted(set(expected_simd_for_arch) - seen_simd_sources)
    if missing_simd:
        errors.append(f"Missing expected SIMD leaf TUs in {build_dir}: {missing_simd}")

    expected_target_sources = set(expected_baseline) | set(expected_simd_for_arch)
    required_target_dirs = ["serval.dir"]
    if args.require_shared or (build_dir / "CMakeFiles" / "serval_shared.dir").is_dir():
        required_target_dirs.append("serval_shared.dir")
    for tdir in required_target_dirs:
        t_seen = seen_sources_by_target.get(tdir, set())
        t_missing = sorted(expected_target_sources - t_seen)
        if t_missing:
            errors.append(f"Target {tdir} missing {len(t_missing)} expected TU(s): {t_missing}")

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
        for extra_name in ("libserval.a", "libserval.so", "libserval.dylib"):
            p = find_artifact(build_dir, extra_name, args.config)
            if p is not None:
                artifacts.append(p)
        for elf_p in extra_linked_elfs:
            if elf_p.is_file():
                artifacts.append(elf_p)
        hooks_checked_count = audit_hooks_off_symbols(artifacts, errors)

    # Shared library C99 ABI audit (check serval.h vs cmake/c_api.cmake vs src/serval.map drift unconditionally!)
    header_exports = parse_header_c_exports(source_dir / "include" / "serval" / "serval.h")
    cmake_exports = parse_cmake_c_manifest(source_dir / "cmake" / "c_api.cmake")
    map_exports = parse_version_script_manifest(source_dir / "src" / "serval.map")
    if header_exports != cmake_exports:
        only_hdr = sorted(set(header_exports) - set(cmake_exports))
        only_cm = sorted(set(cmake_exports) - set(header_exports))
        errors.append(
            f"serval.h ({len(header_exports)}) vs cmake/c_api.cmake ({len(cmake_exports)}) "
            f"manifest drift! only_hdr={only_hdr[:5]} only_cmake={only_cm[:5]}"
        )
    if header_exports != map_exports:
        only_hdr = sorted(set(header_exports) - set(map_exports))
        only_mp = sorted(set(map_exports) - set(header_exports))
        errors.append(
            f"serval.h ({len(header_exports)}) vs src/serval.map ({len(map_exports)}) "
            f"manifest drift! only_hdr={only_hdr[:5]} only_map={only_mp[:5]}"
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
                sve2_leaf_obj=(build_dir / "CMakeFiles/serval_sve2.dir/src/serval_sve2.cpp.o") if has_leaf else None,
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
    for wasm_mod, exp_simd, allow_rel in [
        *((m, True, False) for m in getattr(args, "wasm_simd_module", [])),
        *((m, True, True) for m in getattr(args, "wasm_relaxed_module", [])),
        *((m, False, False) for m in getattr(args, "wasm_scalar_module", [])),
    ]:
        total_insns += audit_wasm_linked_module(
            Path(wasm_mod).resolve(), expected_so_exports, exp_simd, errors, args.verbose, allow_relaxed=allow_rel
        )
        if errors:
            print(f"FAIL: Serval WASM module audit found {len(errors)} violation(s):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

    arch_lbl = "wasm32" if is_wasm_build else ("AArch64" if is_arm64_build else "x86-64")
    base_detail = (
        "0 SIMD128 leaks, 0 float ops"
        if is_wasm_build
        else (
            "0 EOR3/SHA3/AES/Crypto-PMULL64/CRC/RCpc/FP16/SVE/LSE"
            if is_arm64_build
            else "0 tzcnt/f3-0f-bc, 0 VEX/EVEX/BMI/SIMD"
        )
    )
    print(
        f"PASS: Serval {arch_lbl} ELF ISA audit clean ({build_dir}) — "
        f"baseline_TUs={len(seen_baseline_sources)}/{len(expected_baseline)} "
        f"({baseline_obj_count} objs, {base_detail}), "
        f"simd_leaves={simd_obj_count}/{len(expected_simd_for_arch)} (0 .text COMDAT, 0 weak FUNC, 0 hot-loop ZMM/Q spills), "
        f"0 project .init_array (CRT-only), {hooks_msg}, {abi_msg}{linked_msg}, {total_insns:,} insns scanned."
    )
    return 0


def audit_sve2_leaf(obj: Path) -> List[str]:
    """Small Linux leaf only. Reject calls, stack traffic, unknown opcodes and SME."""
    allowed = SVE2_LEAF_ALLOWED_MNEMONICS
    text = subprocess.check_output(["objdump", "-d", str(obj)], text=True)
    if "file format elf64-littleaarch64" not in text:
        return [f"{obj}: expected Linux AArch64 object"]
    seen = set()
    for row in text.splitlines():
        match = re.match(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+(\S+)(.*)", row)
        if not match:
            continue
        op, args = match[2], match[3].split("<", 1)[0]
        if op not in allowed or re.search(r"\b(?:w?sp|fp|x29|za|zt0)\b", args):
            return [f"{obj}: forbidden SVE2 leaf instruction or stack access: {row.strip()}"]
        seen.add(op)
    required = set("eor3 ret tbl".split())
    return [] if required <= seen else [f"{obj}: missing SVE2 operations {sorted(required - seen)}"]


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
    parser.add_argument(
        "--wasm-simd-module",
        action="append",
        type=Path,
        default=[],
        help="Optional linked Serval SIMD128 .wasm reactor module to audit (0 imports, 21 exports, SIMD128+swizzle, 0 relaxed ops, 0 floats).",
    )
    parser.add_argument(
        "--wasm-relaxed-module",
        action="append",
        type=Path,
        default=[],
        help="Optional linked Serval Relaxed-SIMD128 .wasm reactor module to audit (0 imports, 21 exports, Relaxed SIMD128, 0 floats).",
    )
    parser.add_argument(
        "--wasm-scalar-module",
        action="append",
        type=Path,
        default=[],
        help="Optional linked Serval Scalar .wasm reactor module to audit (0 imports, 21 exports, 0 SIMD128, 0 floats).",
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
                # Verify live 21-symbol SERVAL_1.0 manifest parity + fail-closed negative manifest tests
                src_root = args.source_dir.resolve()
                live_hdr = parse_header_c_exports(src_root / "include" / "serval" / "serval.h")
                live_cm = parse_cmake_c_manifest(src_root / "cmake" / "c_api.cmake")
                live_mp = parse_version_script_manifest(src_root / "src" / "serval.map")
                if not (len(live_hdr) == EXPECTED_SERVAL_ABI_COUNT and live_hdr == live_cm == live_mp):
                    raise RuntimeError(f"Live 21-symbol SERVAL_1.0 manifest mismatch: {len(live_hdr)}/{len(live_cm)}/{len(live_mp)}")

                def _expect_rt_err(lbl: str, fn) -> None:
                    try:
                        fn()
                    except RuntimeError:
                        return
                    raise RuntimeError(f"Self-test {lbl} failed open!")

                bad_hdr = td_p / "bad_serval.h"
                bad_hdr.write_text("\n".join(f"SERVAL_API void SERVAL_CALL {s}(void);" for s in live_hdr[:-1]))
                _expect_rt_err("missing_export_21", lambda: parse_header_c_exports(bad_hdr))
                bad_hdr.write_text("\n".join(f"SERVAL_API void SERVAL_CALL {s}(void);" for s in (live_hdr + ["serval_extra_fn"])))
                _expect_rt_err("extra_export_23", lambda: parse_header_c_exports(bad_hdr))
                bad_hdr.write_text("\n".join(f"SERVAL_API void SERVAL_CALL {s}(void);" for s in (live_hdr + [live_hdr[0]])))
                _expect_rt_err("dup_export", lambda: parse_header_c_exports(bad_hdr))
                # Positive & negative hot-loop SIMD spill self-tests (x86-64 ZMM + ARM64 NEON Q)
                zmm_clean_asm = (
                    "0000000000000000 <kern_ok>:\n"
                    "   0: 55                    push   %rbp\n"
                    "   1: 48 89 e5              mov    %rsp,%rbp\n"
                    "   4: 62 f1 7f 48 7f 45 c0  vmovdqu8 %zmm0,-0x100(%rbp)\n"
                    "  10: 62 f1 fd 48 ef c1     vpxorq %zmm1,%zmm0,%zmm0\n"
                    "  16: 48 ff c8              dec    %rax\n"
                    "  19: 75 f5                 jne    10 <kern_ok+0x10>\n"
                    "  1b: c3                    ret\n"
                )
                zmm_spill_asm = (
                    "0000000000000000 <kern_spill>:\n"
                    "  10: 62 f1 fd 48 7f 44 24 01 vmovdqa64 %zmm0,0x40(%rsp)\n"
                    "  18: 62 f1 fd 48 6f 4c 24 01 vmovdqa64 0x40(%rsp),%zmm1\n"
                    "  20: 48 ff c8              dec    %rax\n"
                    "  23: 75 eb                 jne    10 <kern_spill+0x10>\n"
                    "  25: c3                    ret\n"
                )
                arm_clean_asm = (
                    "0000000000000000 <neon_ok>:\n"
                    "   0: 6d be 27 e8           stp    q8, q9, [sp, #-32]!\n"
                    "  10: 4e 21 1c 00           eor    v0.16b, v0.16b, v1.16b\n"
                    "  14: f1 00 04 00           subs   x0, x0, #0x1\n"
                    "  18: 54 ff ff c1           b.ne   10 <neon_ok+0x10>\n"
                    "  1c: d6 5f 03 c0           ret\n"
                )
                arm_spill_asm = (
                    "0000000000000000 <neon_spill>:\n"
                    "  10: 3d 80 13 f2           str    q18, [sp, #64]\n"
                    "  14: 3d c0 13 f2           ldr    q18, [sp, #64]\n"
                    "  18: f1 00 04 00           subs   x0, x0, #0x1\n"
                    "  1c: 54 ff ff a1           b.ne   10 <neon_spill+0x10>\n"
                    "  20: d6 5f 03 c0           ret\n"
                )
                zmm_idx_spill_asm = (
                    "0000000000000000 <kern_idx_spill>:\n"
                    "  10: 62 f3 dd 48 50 6c 14 06 vpternlogq $0x96,0x180(%rsp,%r10,1),%zmm4,%zmm5\n"
                    "  1a: 62 f1 fd 48 7f 6c 14 06 vmovdqa64 %zmm5,0x180(%rsp,%r10,1)\n"
                    "  24: 48 ff c8              dec    %rax\n"
                    "  27: 75 e7                 jne    10 <kern_idx_spill+0x10>\n"
                    "  29: c3                    ret\n"
                )
                xmm_spill_asm = (
                    "0000000000000000 <kern_xmm_spill>:\n"
                    "  10: c5 f9 7f 44 24 10     vmovdqa %xmm0,0x10(%rsp)\n"
                    "  16: c5 f1 ef 4c 24 10     vpxor  0x10(%rsp),%xmm1,%xmm1\n"
                    "  1c: 48 ff c8              dec    %rax\n"
                    "  1f: 75 ef                 jne    10 <kern_xmm_spill+0x10>\n"
                    "  21: c3                    ret\n"
                )
                if detect_hot_loop_simd_spills_in_asm(zmm_clean_asm, "zmm_ok.o", "x86_64"):
                    raise RuntimeError("zmm_clean_asm falsely flagged as spill")
                if not detect_hot_loop_simd_spills_in_asm(zmm_spill_asm, "zmm_bad.o", "x86_64"):
                    raise RuntimeError("zmm_spill_asm failed open!")
                if not detect_hot_loop_simd_spills_in_asm(zmm_idx_spill_asm, "zmm_idx_bad.o", "x86_64"):
                    raise RuntimeError("zmm_idx_spill_asm (indexed %rsp) failed open!")
                if not detect_hot_loop_simd_spills_in_asm(xmm_spill_asm, "xmm_bad.o", "x86_64"):
                    raise RuntimeError("xmm_spill_asm (16-reg XMM) failed open!")
                prehdr_lea_rbp_spill_asm = (
                    "0000000000000000 <kern_prehdr_lea_rbp>:\n"
                    "   0: 48 8d a4 24 80 00 00 00 lea    0x80(%rsp),%rbp\n"
                    "   8: c5 f9 7f 95 80 fb ff ff vmovdqa %xmm2,-0x480(%rbp)\n"
                    "  10: c4 e2 71 00 8d 80 fb ff ff vpshufb -0x480(%rbp),%xmm1,%xmm1\n"
                    "  19: 48 ff c8              dec    %rax\n"
                    "  1c: 75 f2                 jne    10 <kern_prehdr_lea_rbp+0x10>\n"
                    "  1e: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(prehdr_lea_rbp_spill_asm, "prehdr_bad.o", "x86_64"):
                    raise RuntimeError("prehdr_lea_rbp_spill_asm (preheader store + lea %rbp + loop reload) failed open!")
                intel_distinct_disp_clean_asm = (
                    "0000000000000000 <kern_intel_disjoint>:\n"
                    "   0: c5 f9 7f 44 24 40     vmovdqa [rsp + 0x40],xmm0\n"
                    "  10: c5 f1 ef 4c 24 80     vpxor  xmm1,xmm1,[rsp + 0x80]\n"
                    "  16: 48 ff c8              dec    rax\n"
                    "  19: 75 f5                 jne    10 <kern_intel_disjoint+0x10>\n"
                    "  1b: c3                    ret\n"
                )
                if detect_hot_loop_simd_spills_in_asm(intel_distinct_disp_clean_asm, "intel_ok.o", "x86_64"):
                    raise RuntimeError("intel_distinct_disp_clean_asm falsely collided [rsp + 0x40] with [rsp + 0x80]!")
                intel_prehdr_spill_asm = (
                    "0000000000000000 <kern_intel_prehdr>:\n"
                    "   0: c5 f9 7f 44 24 40     vmovdqa [rsp + 0x40],xmm0\n"
                    "  10: c5 f1 ef 4c 24 40     vpxor  xmm1,xmm1,[rsp + 0x40]\n"
                    "  16: 48 ff c8              dec    rax\n"
                    "  19: 75 f5                 jne    10 <kern_intel_prehdr+0x10>\n"
                    "  1b: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(intel_prehdr_spill_asm, "intel_bad.o", "x86_64"):
                    raise RuntimeError("intel_prehdr_spill_asm failed open on [rsp + 0x40]!")
                idx_distinct_clean_asm = (
                    "0000000000000000 <kern_idx_disjoint>:\n"
                    "   0: c5 f9 7f 44 c4 40     vmovdqa %xmm0,0x40(%rsp,%rax,8)\n"
                    "  10: c5 f1 ef 4c cc 40     vpxor  0x40(%rsp,%rcx,8),%xmm1,%xmm1\n"
                    "  16: 48 ff c8              dec    %rax\n"
                    "  19: 75 f5                 jne    10 <kern_idx_disjoint+0x10>\n"
                    "  1b: c3                    ret\n"
                )
                if detect_hot_loop_simd_spills_in_asm(idx_distinct_clean_asm, "idx_ok.o", "x86_64"):
                    raise RuntimeError("idx_distinct_clean_asm falsely collided distinct index registers!")
                for x_tier in ("BASELINE", "SSSE3", "AVX128", "AVX2", "AVX2_GFNI", "AVX512", "AVX512_GFNI"):
                    if check_instruction(x_tier, [0x66, 0x0F, 0x3A, 0x44, 0xC1, 0x00], "pclmulqdq", "pclmulqdq $0x0,%xmm1,%xmm0") is None:
                        raise RuntimeError(f"check_instruction({x_tier}) failed open on pclmulqdq!")
                    if check_instruction(x_tier, [0xC4, 0xE3, 0x79, 0x44, 0xC1, 0x00], "vpclmulqdq", "vpclmulqdq $0x0,%xmm1,%xmm0,%xmm0") is None:
                        raise RuntimeError(f"check_instruction({x_tier}) failed open on vpclmulqdq!")
                if detect_hot_loop_simd_spills_in_asm(arm_clean_asm, "arm_ok.o", "arm64"):
                    raise RuntimeError("arm_clean_asm falsely flagged as spill")
                if not detect_hot_loop_simd_spills_in_asm(arm_spill_asm, "arm_bad.o", "arm64"):
                    raise RuntimeError("arm_spill_asm failed open!")
                # R3-B1 P1-1: Out-of-line CFG natural-loop block (spill outside numeric [header..latch] range)
                ool_loop_spill_asm = (
                    "0000000000000000 <kern_ool_loop_spill>:\n"
                    "   0: 55                    push   %rbp\n"
                    "   1: 48 89 e5              mov    %rsp,%rbp\n"
                    "  10: 48 85 c0              test   %rax,%rax\n"
                    "  13: 75 1b                 jne    30 <kern_ool_loop_spill+0x30>\n"
                    "  15: 48 ff c9              dec    %rcx\n"
                    "  18: 75 f6                 jne    10 <kern_ool_loop_spill+0x10>\n"
                    "  1a: c3                    ret\n"
                    "  30: c5 fd 7f 6d 90        vmovdqa %ymm5,-0x70(%rbp)\n"
                    "  35: c5 fd 6f 75 90        vmovdqa -0x70(%rbp),%ymm6\n"
                    "  3a: eb d9                 jmp    15 <kern_ool_loop_spill+0x15>\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(ool_loop_spill_asm, "ool_bad.o", "x86_64"):
                    raise RuntimeError("ool_loop_spill_asm (out-of-line CFG loop block) failed open!")
                # Non-loop cold out-of-line block jumping back to post-diamond return (must NOT flag)
                ool_nonloop_clean_asm = (
                    "0000000000000000 <kern_ool_nonloop>:\n"
                    "   0: 48 85 c0              test   %rax,%rax\n"
                    "   3: 75 0b                 jne    10 <kern_ool_nonloop+0x10>\n"
                    "   5: c3                    ret\n"
                    "  10: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "  16: c5 fd 6f 4c 24 40     vmovdqa 0x40(%rsp),%ymm1\n"
                    "  1c: eb e7                 jmp    5 <kern_ool_nonloop+0x5>\n"
                )
                if detect_hot_loop_simd_spills_in_asm(ool_nonloop_clean_asm, "ool_clean.o", "x86_64"):
                    raise RuntimeError("ool_nonloop_clean_asm falsely flagged non-loop out-of-line jump!")
                # R3-B1 P1-2: Mixed-width scalar-consumer reload (vmovd -> xor) and vector-to-broadcast reload
                mixed_scalar_spill_asm = (
                    "0000000000000000 <kern_mixed_scalar_spill>:\n"
                    "  10: c5 f9 7e 44 24 6c     vmovd  %xmm0,0x6c(%rsp)\n"
                    "  16: 32 4c 24 6c           xor    0x6c(%rsp),%cl\n"
                    "  1a: 48 ff c8              dec    %rax\n"
                    "  1d: 75 f1                 jne    10 <kern_mixed_scalar_spill+0x10>\n"
                    "  1f: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(mixed_scalar_spill_asm, "mixed_bad.o", "x86_64"):
                    raise RuntimeError("mixed_scalar_spill_asm (vmovd -> scalar xor) failed open!")
                vec_to_bcast_spill_asm = (
                    "0000000000000000 <kern_vec_bcast_spill>:\n"
                    "   0: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "  10: c4 e2 7d 59 4c 24 48  vpbroadcastq 0x48(%rsp),%ymm1\n"
                    "  17: 48 ff c8              dec    %rax\n"
                    "  1a: 75 f4                 jne    10 <kern_vec_bcast_spill+0x10>\n"
                    "  1c: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(vec_to_bcast_spill_asm, "bcast_bad.o", "x86_64"):
                    raise RuntimeError("vec_to_bcast_spill_asm (vector store -> vpbroadcastq) failed open!")
                scalar_to_bcast_clean_asm = (
                    "0000000000000000 <kern_scalar_bcast_ok>:\n"
                    "   0: 48 89 44 24 40        mov    %rax,0x40(%rsp)\n"
                    "  10: c4 e2 7d 59 4c 24 40  vpbroadcastq 0x40(%rsp),%ymm1\n"
                    "  17: 48 ff c8              dec    %rcx\n"
                    "  1a: 75 f4                 jne    10 <kern_scalar_bcast_ok+0x10>\n"
                    "  1c: c3                    ret\n"
                )
                if detect_hot_loop_simd_spills_in_asm(scalar_to_bcast_clean_asm, "bcast_ok.o", "x86_64"):
                    raise RuntimeError("scalar_to_bcast_clean_asm falsely flagged scalar-written broadcast!")
                # R3-B1 P2-1: ARM64 8-hex-digit word + `add x29, sp, #0x40` frame pointer + Q spill via x29
                arm_fp_spill_asm = (
                    "0000000000000000 <neon_fp_spill>:\n"
                    "3fb0: 910103fd              add    x29, sp, #0x40\n"
                    "3fb4: 3c9e03b2              stur   q18, [x29, #-32]\n"
                    "3fb8: 3cde03b2              ldur   q18, [x29, #-32]\n"
                    "3fbc: f1000400              subs   x0, x0, #0x1\n"
                    "3fc0: 54ffffa1              b.ne   3fb4 <neon_fp_spill+0x4>\n"
                    "3fc4: d65f03c0              ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(arm_fp_spill_asm, "arm_fp_bad.o", "arm64"):
                    raise RuntimeError("arm_fp_spill_asm (ARM64 add x29, sp + x29 Q spill) failed open!")
                # Positive check: scalar overwrite kills dead SIMD stack slot before scalar loop reads it
                scalar_kill_reuse_clean_asm = (
                    "0000000000000000 <kern_slot_reuse_ok>:\n"
                    "   0: c5 fd 7f 7c 24 c0     vmovdqa %ymm7,-0x40(%rsp)\n"
                    "   6: 4c 89 6c 24 c0        mov    %r13,-0x40(%rsp)\n"
                    "  10: 48 8b 74 24 c0        mov    -0x40(%rsp),%rsi\n"
                    "  15: 48 ff c8              dec    %rax\n"
                    "  18: 75 f6                 jne    10 <kern_slot_reuse_ok+0x10>\n"
                    "  1a: c3                    ret\n"
                )
                if detect_hot_loop_simd_spills_in_asm(scalar_kill_reuse_clean_asm, "reuse_ok.o", "x86_64"):
                    raise RuntimeError("scalar_kill_reuse_clean_asm falsely flagged scalar-killed slot reuse!")
                prehdr_computed_scalar_spill_asm = (
                    "0000000000000000 <kern_prehdr_computed_scalar>:\n"
                    "   0: c4 e3 e9 ce c0 00     vgf2p8affineqb $0x0,%xmm0,%xmm2,%xmm0\n"
                    "   6: c5 f9 7e 44 24 6c     vmovd  %xmm0,0x6c(%rsp)\n"
                    "  10: 32 4c 24 6c           xor    0x6c(%rsp),%cl\n"
                    "  14: 48 ff c8              dec    %rax\n"
                    "  17: 75 f7                 jne    10 <kern_prehdr_computed_scalar+0x10>\n"
                    "  19: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(prehdr_computed_scalar_spill_asm, "prehdr_sc_bad.o", "x86_64"):
                    raise RuntimeError("prehdr_computed_scalar_spill_asm failed open!")
                # R4-P1-1: Unresolved .o tail-call relocation (e.g. `jmp <next_insn>` + R_X86_64_PLT32 memset-0x4)
                # must terminate the tail-call block instead of creating a fake fallthrough path bypassing loop header.
                reloc_tailcall_ool_spill_asm = (
                    "0000000000000000 <kern_reloc_tailcall>:\n"
                    "   0: 48 85 ff              test   %rdi,%rdi\n"
                    "   3: 74 2b                 je     30 <kern_reloc_tailcall+0x30>\n"
                    "  10: 48 85 f6              test   %rsi,%rsi\n"
                    "  13: 75 2b                 jne    40 <kern_reloc_tailcall+0x40>\n"
                    "  15: 48 ff c9              dec    %rcx\n"
                    "  18: 75 f6                 jne    10 <kern_reloc_tailcall+0x10>\n"
                    "  1a: c3                    ret\n"
                    "  30: e9 00 00 00 00        jmp    35 <kern_reloc_tailcall+0x35>\n"
                    "\t\t\t31: R_X86_64_PLT32\tmemset-0x4\n"
                    "  35: eb de                 jmp    15 <kern_reloc_tailcall+0x15>\n"
                    "  40: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "  46: c5 fd 6f 4c 24 40     vmovdqa 0x40(%rsp),%ymm1\n"
                    "  4c: eb c7                 jmp    15 <kern_reloc_tailcall+0x15>\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(reloc_tailcall_ool_spill_asm, "reloc_bad.o", "x86_64"):
                    raise RuntimeError("reloc_tailcall_ool_spill_asm (unresolved PLT32 tail-call) failed open!")
                arm64_reloc_tailcall_ool_spill_asm = (
                    "0000000000000000 <neon_reloc_tailcall>:\n"
                    "   0: b4000100              cbz    x0, 20 <neon_reloc_tailcall+0x20>\n"
                    "   4: b5000141              cbnz   x1, 2c <neon_reloc_tailcall+0x2c>\n"
                    "   8: f1000442              subs   x2, x2, #0x1\n"
                    "   c: 54ffffc1              b.ne   4 <neon_reloc_tailcall+0x4>\n"
                    "  10: d65f03c0              ret\n"
                    "  20: 14000001              b      24 <neon_reloc_tailcall+0x24>\n"
                    "\t\t\t20: R_AARCH64_JUMP26\tmemset\n"
                    "  24: 17fffff9              b      8 <neon_reloc_tailcall+0x8>\n"
                    "  2c: 3d8013f2              str    q18, [sp, #64]\n"
                    "  30: 3dc013f2              ldr    q18, [sp, #64]\n"
                    "  34: 17fffff5              b      8 <neon_reloc_tailcall+0x8>\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(arm64_reloc_tailcall_ool_spill_asm, "arm_reloc_bad.o", "arm64"):
                    raise RuntimeError("arm64_reloc_tailcall_ool_spill_asm (unresolved JUMP26 tail-call) failed open!")
                # Verify fixture genuinely requires JUMP26 handling (without reloc, 0x20->0x24->0x8 breaks dominance!)
                arm64_no_reloc_asm = arm64_reloc_tailcall_ool_spill_asm.replace("\t\t\t20: R_AARCH64_JUMP26\tmemset\n", "")
                if detect_hot_loop_simd_spills_in_asm(arm64_no_reloc_asm, "arm_noreloc_check.o", "arm64"):
                    raise RuntimeError("arm64_reloc_tailcall_ool_spill_asm did not exercise JUMP26 dominance restoration!")
                # R4-P1-2: 1-byte scalar store only kills its 1 byte, NOT the remaining 7 bytes of an 8-byte broadcast!
                partial_byte_kill_bcast_spill_asm = (
                    "0000000000000000 <kern_partial_kill>:\n"
                    "   0: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "   6: c6 44 24 40 00        movb   $0x0,0x40(%rsp)\n"
                    "  10: c4 e2 7d 59 4c 24 40  vpbroadcastq 0x40(%rsp),%ymm1\n"
                    "  17: 48 ff c8              dec    %rax\n"
                    "  1a: 75 f4                 jne    10 <kern_partial_kill+0x10>\n"
                    "  1c: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(partial_byte_kill_bcast_spill_asm, "partial_kill_bad.o", "x86_64"):
                    raise RuntimeError("partial_byte_kill_bcast_spill_asm (1B scalar kill masking 8B broadcast) failed open!")
                # R4-P1-2: Overlapping read starting BEFORE SIMD-written interval ([0x40,0x48) vs [0x44,0x48))
                overlap_before_start_spill_asm = (
                    "0000000000000000 <kern_overlap_before>:\n"
                    "   0: c4 e3 e9 ce c0 00     vgf2p8affineqb $0x0,%xmm0,%xmm2,%xmm0\n"
                    "   6: c5 f9 7e 44 24 44     vmovd  %xmm0,0x44(%rsp)\n"
                    "  10: 48 8b 44 24 40        mov    0x40(%rsp),%rax\n"
                    "  15: 48 ff c9              dec    %rcx\n"
                    "  18: 75 f6                 jne    10 <kern_overlap_before+0x10>\n"
                    "  1a: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(overlap_before_start_spill_asm, "ov_before_bad.o", "x86_64"):
                    raise RuntimeError("overlap_before_start_spill_asm (read starting before SIMD interval) failed open!")
                # R4-P1-2: ARM64 ldurb reading from a Q-written stack slot
                arm64_ldurb_spill_asm = (
                    "0000000000000000 <neon_ldurb_spill>:\n"
                    "   0: 3d8013f2              str    q18, [sp, #64]\n"
                    "  10: 384433e8              ldurb  w8, [sp, #67]\n"
                    "  14: f1000400              subs   x0, x0, #0x1\n"
                    "  18: 54ffffc1              b.ne   10 <neon_ldurb_spill+0x10>\n"
                    "  1c: d65f03c0              ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(arm64_ldurb_spill_asm, "arm_ldurb_bad.o", "arm64"):
                    raise RuntimeError("arm64_ldurb_spill_asm (ARM64 ldurb reading Q slot) failed open!")
                # R4-P1-2: Computed SIMD pack via vpunpcklqdq must NOT be exempted as a trivial GPR copy
                computed_punpcklqdq_spill_asm = (
                    "0000000000000000 <kern_computed_pack>:\n"
                    "   0: c4 e3 e9 ce c0 00     vgf2p8affineqb $0x0,%xmm0,%xmm2,%xmm0\n"
                    "   6: c5 f9 6c c1           vpunpcklqdq %xmm1,%xmm0,%xmm0\n"
                    "   a: c5 f9 7f 44 24 40     vmovdqa %xmm0,0x40(%rsp)\n"
                    "  10: 48 8b 44 24 40        mov    0x40(%rsp),%rax\n"
                    "  15: 48 ff c9              dec    %rcx\n"
                    "  18: 75 f6                 jne    10 <kern_computed_pack+0x10>\n"
                    "  1a: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(computed_punpcklqdq_spill_asm, "pack_bad.o", "x86_64"):
                    raise RuntimeError("computed_punpcklqdq_spill_asm (computed SIMD vpunpcklqdq) failed open!")
                # R8-P0-4: A cold-branch call inside a natural loop must NOT hide hot-path SIMD spills!
                cold_call_hot_spill_asm = (
                    "0000000000000000 <kern_cold_call_hot_spill>:\n"
                    "   0: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "  10: 48 85 f6              test   %rsi,%rsi\n"
                    "  13: 74 13                 je     28 <kern_cold_call_hot_spill+0x28>\n"
                    "  15: c5 fd 6f 44 24 40     vmovdqa 0x40(%rsp),%ymm1\n"
                    "  1b: c5 f5 ef c9           vpxor  %ymm1,%ymm1,%ymm1\n"
                    "  1f: 48 ff c8              dec    %rax\n"
                    "  22: 75 ec                 jne    10 <kern_cold_call_hot_spill+0x10>\n"
                    "  24: c3                    ret\n"
                    "  28: e8 00 00 00 00        call   2d <kern_cold_call_hot_spill+0x2d>\n"
                    "  2d: eb f0                 jmp    1f <kern_cold_call_hot_spill+0x1f>\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(cold_call_hot_spill_asm, "cold_call_bad.o", "x86_64"):
                    raise RuntimeError("cold_call_hot_spill_asm (cold-branch call hiding hot-path spill) failed open!")
                # Positive counterpart: every-iteration call-clobber save/restore across call must remain clean.
                every_iter_call_save_asm = (
                    "0000000000000000 <kern_every_iter_call_ok>:\n"
                    "  10: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "  16: e8 00 00 00 00        call   1b <kern_every_iter_call_ok+0x1b>\n"
                    "  1b: c5 fd 6f 44 24 40     vmovdqa 0x40(%rsp),%ymm0\n"
                    "  21: 48 ff c8              dec    %rax\n"
                    "  24: 75 ea                 jne    10 <kern_every_iter_call_ok+0x10>\n"
                    "  26: c3                    ret\n"
                )
                if detect_hot_loop_simd_spills_in_asm(every_iter_call_save_asm, "call_save_ok.o", "x86_64"):
                    raise RuntimeError("every_iter_call_save_asm (legitimate call-clobber save) false-positived!")
                # R9-P1-2: First-iteration cold branch saves YMM, calls helper, rejoins latch;
                # subsequent call-free hot iterations reload that stack slot -> MUST be caught!
                cold_store_hot_reload_asm = (
                    "0000000000000000 <kern_cold_store_hot_reload>:\n"
                    "  10: 48 85 f6              test   %rsi,%rsi\n"
                    "  13: 74 13                 je     28 <kern_cold_store_hot_reload+0x28>\n"
                    "  15: c5 fd 6f 44 24 40     vmovdqa 0x40(%rsp),%ymm1\n"
                    "  1b: c5 f5 ef c9           vpxor  %ymm1,%ymm1,%ymm1\n"
                    "  1f: 48 ff c8              dec    %rax\n"
                    "  22: 75 ec                 jne    10 <kern_cold_store_hot_reload+0x10>\n"
                    "  24: c3                    ret\n"
                    "  28: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "  2e: e8 00 00 00 00        call   33 <kern_cold_store_hot_reload+0x33>\n"
                    "  33: eb ea                 jmp    1f <kern_cold_store_hot_reload+0x1f>\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(cold_store_hot_reload_asm, "cold_store_hot_bad.o", "x86_64"):
                    raise RuntimeError("cold_store_hot_reload_asm (R9-P1-2 loop-carried hot reload across cold call) failed open!")
                # R9-P1-3: Preheader SIMD store reloaded ONLY inside a cold call-containing branch
                # (never on any call-free cycle) -> MUST NOT false-positive!
                cold_only_prehdr_reload_asm = (
                    "0000000000000000 <kern_cold_only_reload_ok>:\n"
                    "   0: c5 fd 7f 44 24 40     vmovdqa %ymm0,0x40(%rsp)\n"
                    "  10: 48 85 f6              test   %rsi,%rsi\n"
                    "  13: 74 0d                 je     22 <kern_cold_only_reload_ok+0x22>\n"
                    "  15: c5 f5 ef c9           vpxor  %ymm1,%ymm1,%ymm1\n"
                    "  19: 48 ff c8              dec    %rax\n"
                    "  1c: 75 f2                 jne    10 <kern_cold_only_reload_ok+0x10>\n"
                    "  1e: c3                    ret\n"
                    "  22: c5 fd 6f 44 24 40     vmovdqa 0x40(%rsp),%ymm1\n"
                    "  28: e8 00 00 00 00        call   2d <kern_cold_only_reload_ok+0x2d>\n"
                    "  2d: eb ea                 jmp    19 <kern_cold_only_reload_ok+0x19>\n"
                )
                if detect_hot_loop_simd_spills_in_asm(cold_only_prehdr_reload_asm, "cold_only_ok.o", "x86_64"):
                    raise RuntimeError("cold_only_prehdr_reload_asm (R9-P1-3 cold-only reload outside call-free cycle) false-positived!")
                gpr_punpcklqdq_clean_asm = (
                    "0000000000000000 <kern_gpr_pack_ok>:\n"
                    "   0: c4 e1 f9 6e c0        vmovq  %rax,%xmm0\n"
                    "   5: c4 e1 f9 6e ca        vmovq  %rdx,%xmm1\n"
                    "   a: c5 f9 6c c1           vpunpcklqdq %xmm1,%xmm0,%xmm0\n"
                    "   e: c5 f9 7f 44 24 40     vmovdqa %xmm0,0x40(%rsp)\n"
                    "  14: 48 8b 74 24 40        mov    0x40(%rsp),%rsi\n"
                    "  19: 48 ff c9              dec    %rcx\n"
                    "  1c: 75 f6                 jne    14 <kern_gpr_pack_ok+0x14>\n"
                    "  1e: c3                    ret\n"
                )
                if detect_hot_loop_simd_spills_in_asm(gpr_punpcklqdq_clean_asm, "pack_ok.o", "x86_64"):
                    raise RuntimeError("gpr_punpcklqdq_clean_asm falsely flagged GPR pointer-pair pack!")
                # R5-B1 P1-1: vmovddup (8B) and GFNI {1to8} (8B) catching upper-4B SIMD write [0x44,0x48)
                vmovddup_upper_spill_asm = (
                    "0000000000000000 <kern_vmovddup_upper>:\n"
                    "   0: c5 f9 7e 44 24 44     vmovd  %xmm0,0x44(%rsp)\n"
                    "  10: c5 fb 12 4c 24 40     vmovddup 0x40(%rsp),%xmm1\n"
                    "  16: 48 ff c8              dec    %rax\n"
                    "  19: 75 f5                 jne    10 <kern_vmovddup_upper+0x10>\n"
                    "  1b: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(vmovddup_upper_spill_asm, "vmovddup_bad.o", "x86_64"):
                    raise RuntimeError("vmovddup_upper_spill_asm (8B vmovddup vs [0x44,0x48)) failed open!")
                gfni_bcast8_upper_spill_asm = (
                    "0000000000000000 <kern_gfni_1to8_upper>:\n"
                    "   0: c5 f9 7e 44 24 44     vmovd  %xmm0,0x44(%rsp)\n"
                    "  10: 62 f3 fd 58 ce 4c 24 08 00 vgf2p8affineqb $0x0,0x40(%rsp){1to8},%zmm0,%zmm1\n"
                    "  19: 48 ff c8              dec    %rax\n"
                    "  1c: 75 f2                 jne    10 <kern_gfni_1to8_upper+0x10>\n"
                    "  1e: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(gfni_bcast8_upper_spill_asm, "gfni_1to8_bad.o", "x86_64"):
                    raise RuntimeError("gfni_bcast8_upper_spill_asm (GFNI {1to8}=8B vs [0x44,0x48)) failed open!")
                # R5-B1 P1-2: Indexed slot 1-byte scalar overwrite must NOT kill remaining 7 bytes of 8B broadcast!
                indexed_partial_kill_spill_asm = (
                    "0000000000000000 <kern_idx_partial_kill>:\n"
                    "   0: c5 fd 7f 44 14 40     vmovdqa %ymm0,0x40(%rsp,%rdx,1)\n"
                    "   6: c6 44 14 40 00        movb   $0x0,0x40(%rsp,%rdx,1)\n"
                    "  10: c4 e2 7d 59 4c 14 40  vpbroadcastq 0x40(%rsp,%rdx,1),%ymm1\n"
                    "  17: 48 ff c8              dec    %rax\n"
                    "  1a: 75 f4                 jne    10 <kern_idx_partial_kill+0x10>\n"
                    "  1c: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(indexed_partial_kill_spill_asm, "idx_pkill_bad.o", "x86_64"):
                    raise RuntimeError("indexed_partial_kill_spill_asm (indexed 1B kill masking 8B bcast) failed open!")
                # R5-B1 P1-3: Legacy 2-operand pinsrw / punpcklqdq must trace implicit destination vector input!
                legacy_pinsrw_spill_asm = (
                    "0000000000000000 <kern_legacy_pinsrw>:\n"
                    "   0: c4 e3 e9 ce c0 00     vgf2p8affineqb $0x0,%xmm0,%xmm2,%xmm0\n"
                    "   6: 66 0f c4 c0 07        pinsrw $0x7,%eax,%xmm0\n"
                    "   b: 66 0f 7f 44 24 40     movdqa %xmm0,0x40(%rsp)\n"
                    "  11: 48 8b 44 24 40        mov    0x40(%rsp),%rax\n"
                    "  16: 48 ff c9              dec    %rcx\n"
                    "  19: 75 f6                 jne    11 <kern_legacy_pinsrw+0x11>\n"
                    "  1b: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(legacy_pinsrw_spill_asm, "pinsrw_bad.o", "x86_64"):
                    raise RuntimeError("legacy_pinsrw_spill_asm (2-op pinsrw implicit dst) failed open!")
                legacy_punpcklqdq_spill_asm = (
                    "0000000000000000 <kern_legacy_punpck>:\n"
                    "   0: c4 e3 e9 ce c0 00     vgf2p8affineqb $0x0,%xmm0,%xmm2,%xmm0\n"
                    "   6: 66 48 0f 6e c8        movq   %rax,%xmm1\n"
                    "   b: 66 0f 6c c1           punpcklqdq %xmm1,%xmm0\n"
                    "   f: 66 0f 7f 44 24 40     movdqa %xmm0,0x40(%rsp)\n"
                    "  15: 48 8b 44 24 40        mov    0x40(%rsp),%rax\n"
                    "  1a: 48 ff c9              dec    %rcx\n"
                    "  1d: 75 f6                 jne    15 <kern_legacy_punpck+0x15>\n"
                    "  1f: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(legacy_punpcklqdq_spill_asm, "punpck_bad.o", "x86_64"):
                    raise RuntimeError("legacy_punpcklqdq_spill_asm (2-op punpcklqdq implicit dst) failed open!")
                # R6 micro-checks: YMM vmovddup (32B), narrowing vcvtpd2dq {1to8} -> %ymm (8B), conservative indexed no-kill
                ymm_vmovddup_spill_asm = (
                    "0000000000000000 <kern_ymm_vmovddup>:\n"
                    "   0: c5 f9 7e 44 24 58     vmovd  %xmm0,0x58(%rsp)\n"
                    "  10: c5 ff 12 4c 24 40     vmovddup 0x40(%rsp),%ymm1\n"
                    "  16: 48 ff c8              dec    %rax\n"
                    "  19: 75 f5                 jne    10 <kern_ymm_vmovddup+0x10>\n"
                    "  1b: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(ymm_vmovddup_spill_asm, "ymm_ddup_bad.o", "x86_64"):
                    raise RuntimeError("ymm_vmovddup_spill_asm (32B YMM vmovddup vs [0x58,0x5c)) failed open!")
                narrow_bcast_pd_spill_asm = (
                    "0000000000000000 <kern_vcvtpd2dq_bcast>:\n"
                    "   0: c5 f9 7e 44 24 44     vmovd  %xmm0,0x44(%rsp)\n"
                    "  10: 62 f1 ff 58 e6 4c 24 08 vcvtpd2dq 0x40(%rsp){1to8},%ymm1\n"
                    "  18: 48 ff c8              dec    %rax\n"
                    "  1b: 75 f3                 jne    10 <kern_vcvtpd2dq_bcast+0x10>\n"
                    "  1d: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(narrow_bcast_pd_spill_asm, "cvtpd_bad.o", "x86_64"):
                    raise RuntimeError("narrow_bcast_pd_spill_asm (vcvtpd2dq {1to8}=8B vs [0x44,0x48)) failed open!")
                indexed_full_scalar_nokill_asm = (
                    "0000000000000000 <kern_idx_nokill>:\n"
                    "   0: c5 fd 7f 44 14 40     vmovdqa %ymm0,0x40(%rsp,%rdx,1)\n"
                    "   6: 48 89 44 14 40        mov    %rax,0x40(%rsp,%rdx,1)\n"
                    "  10: c4 e2 7d 59 4c 14 40  vpbroadcastq 0x40(%rsp,%rdx,1),%ymm1\n"
                    "  17: 48 ff c8              dec    %rcx\n"
                    "  1a: 75 f4                 jne    10 <kern_idx_nokill+0x10>\n"
                    "  1c: c3                    ret\n"
                )
                if not detect_hot_loop_simd_spills_in_asm(indexed_full_scalar_nokill_asm, "idx_nokill_bad.o", "x86_64"):
                    raise RuntimeError("indexed_full_scalar_nokill_asm (indexed scalar store must not kill SIMD slot) failed open!")

                bad_hdr.write_text("\n".join(f"SERVAL_API void SERVAL_CALL {s}(void);" for s in (live_hdr[:-1] + ["serval_stream_v2_encoder_create"])))
                _expect_rt_err("legacy_v2_export", lambda: parse_header_c_exports(bad_hdr))

                bad_cm = td_p / "bad_c_api.cmake"
                bad_cm.write_text("set(_serval_c_v1_exported_symbols serval_version)\n")
                _expect_rt_err("legacy_cmake_var", lambda: parse_cmake_c_manifest(bad_cm))

                bad_map = td_p / "bad.map"
                good_map_body = "; ".join(live_hdr) + ";"
                bad_map.write_text(
                    f"SERVAL_1.0 {{ global: {good_map_body} local: *; }};\n"
                    f"SERVAL_2.0 {{ global: serval_version; }};\n"
                )
                _expect_rt_err("multi_ver_block", lambda: parse_version_script_manifest(bad_map))
                bad_map.write_text(f"SERVAL_1.0 {{ global: {good_map_body} local: *; }} SERVAL_0.9;\n")
                _expect_rt_err("parent_ver_inherit", lambda: parse_version_script_manifest(bad_map))
                bad_map.write_text(f"SERVAL_1.0 {{ global: {good_map_body} }};\n")
                _expect_rt_err("missing_local_wildcard", lambda: parse_version_script_manifest(bad_map))

            print("PASS: audit_isa.py --self-test (CRT-only .so, .init_array fail-closed, and 21-symbol SERVAL_1.0 header/CMake/map negative gates verified).")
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
