"""Zero-CMake setuptools build for Serval (SERVAL_1.0, 101 C99 exports) Python bindings.

Compiles Serval's C++20 core and per-TU SIMD leaves with strict baseline ISA isolation
(-std=c++20 -fno-exceptions -fno-rtti -fno-lto) into serval/_libserval<ext>.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def find_serval_root() -> Path:
    env_dir = os.environ.get("SERVAL_SRC_DIR")
    if env_dir:
        p = Path(env_dir).resolve()
        if (p / "include/serval/serval_c.h").is_file() and (p / "src/serval_c.cpp").is_file():
            return p
        raise RuntimeError(
            f"SERVAL_SRC_DIR={p} does not contain include/serval/serval_c.h and src/serval_c.cpp"
        )

    here = Path(__file__).resolve().parent
    for parent in (here.parent.parent, here.parent, here):
        if (parent / "include/serval/serval_c.h").is_file() and (
            parent / "src/serval_c.cpp"
        ).is_file():
            return parent

    raise RuntimeError(
        "Could not locate Serval source root. Set SERVAL_SRC_DIR to the repository root."
    )


def supports_flags(cxx: str, flags: list[str]) -> bool:
    res = subprocess.run(
        [cxx, "-std=c++20", "-x", "c++", "-fsyntax-only", *flags, "-"],
        input="int main(){return 0;}\n",
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def filter_supported(cxx: str, flags: list[str]) -> list[str]:
    return [f for f in flags if supports_flags(cxx, [f])]


def parse_exported_c_symbols(serval_c_h: Path) -> list[str]:
    text = serval_c_h.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    text = re.sub(r"//[^\r\n]*", "", text)
    text = re.sub(r"(?m)^[ \t]*#[^\n]*", "", text)
    syms = re.findall(r"\bSERVAL_CALL\s+(serval_[A-Za-z0-9_]+)\s*\(", text)
    unique = sorted(set(syms))
    if len(unique) != 101:
        raise RuntimeError(f"Expected 101 SERVAL_1.0 symbols in {serval_c_h}, parsed {len(unique)}")
    unique.extend(["serval_py_aligned_alloc", "serval_py_aligned_free"])
    return unique


class ServalBuildExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        if ext.name != "serval._libserval":
            super().build_extension(ext)
            return

        src_root = find_serval_root()
        pkg_root = Path(__file__).resolve().parent
        out_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        obj_dir = Path(self.build_temp).resolve() / "serval_objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        cxx = os.environ.get("CXX", "c++")
        arch = platform.machine().lower()

        common_flags = [
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-fno-exceptions",
            "-fno-rtti",
            "-fno-lto",
            "-Wall",
            "-Wextra",
            "-DSERVAL_C_BUILDING_SHARED",
            "-DSERVAL_ENABLE_EXPERIMENTAL_V2=0",
            f"-I{src_root / 'include'}",
            f"-I{src_root / 'src'}",
            f"-I{src_root / 'src/internal'}",
        ]
        common_flags.extend(
            filter_supported(cxx, ["-fvisibility=hidden", "-fvisibility-inlines-hidden"])
        )

        baseline_flags: list[str] = []
        core_defs: list[str] = []
        leaf_jobs: list[tuple[str, Path, list[str]]] = []

        if arch in ("x86_64", "amd64"):
            core_defs.append("-DCHEETAH_RATELESS_HAS_X86_SIMD=1")
            baseline_flags = filter_supported(
                cxx,
                [
                    "-march=x86-64",
                    "-mtune=generic",
                    "-mno-sse3",
                    "-mno-ssse3",
                    "-mno-sse4.1",
                    "-mno-sse4.2",
                    "-mno-pclmul",
                    "-mno-vpclmulqdq",
                    "-mno-aes",
                    "-mno-vaes",
                    "-mno-sha",
                    "-mno-adx",
                    "-mno-rdrnd",
                    "-mno-rdseed",
                    "-mno-avx",
                    "-mno-avx2",
                    "-mno-avx512f",
                    "-mno-avx512vl",
                    "-mno-avx512bw",
                    "-mno-avx512dq",
                    "-mno-avx512cd",
                    "-mno-avx512vbmi",
                    "-mno-avx512vbmi2",
                    "-mno-gfni",
                    "-mno-bmi",
                    "-mno-bmi2",
                    "-mno-lzcnt",
                    "-mno-movbe",
                    "-mno-popcnt",
                    "-mno-fma",
                    "-mno-f16c",
                    "-mno-cx16",
                    "-mno-sse2avx",
                ],
            )
            simd_neg = filter_supported(
                cxx,
                [
                    "-mno-bmi",
                    "-mno-bmi2",
                    "-mno-lzcnt",
                    "-mno-movbe",
                    "-mno-aes",
                    "-mno-vaes",
                    "-mno-sha",
                    "-mno-adx",
                    "-mno-rdrnd",
                    "-mno-rdseed",
                    "-mno-cx16",
                ],
            )
            has_no_sse2avx = supports_flags(cxx, ["-mno-sse2avx"])

            if supports_flags(cxx, ["-mssse3", "-mpclmul"]):
                core_defs.append("-DCHEETAH_RATELESS_HAS_SSSE3_KERNELS=1")
                fl = [
                    "-DCHEETAH_RATELESS_TU_SSSE3=1",
                    "-march=x86-64",
                    "-mssse3",
                    "-mpclmul",
                    "-mno-sse4.1",
                    "-mno-sse4.2",
                    "-mno-avx",
                    "-mno-avx2",
                    "-mno-avx512f",
                    "-mno-gfni",
                    "-mno-vpclmulqdq",
                    "-mno-popcnt",
                    "-mno-fma",
                    "-mno-f16c",
                    *simd_neg,
                ]
                if has_no_sse2avx:
                    fl.append("-mno-sse2avx")
                leaf_jobs.append(("ssse3_k", src_root / "src/internal/kernels/kernels_ssse3.cpp", fl))
                leaf_jobs.append(("ssse3_v2", src_root / "src/internal/v2_stream/v2_stream_ssse3.cpp", fl))

            if supports_flags(cxx, ["-mavx", "-mssse3", "-mpclmul"]):
                core_defs.append("-DCHEETAH_RATELESS_HAS_AVX128_KERNELS=1")
                fl = [
                    "-DCHEETAH_RATELESS_TU_AVX128=1",
                    "-march=x86-64",
                    "-mavx",
                    "-mssse3",
                    "-mpclmul",
                    "-mprefer-vector-width=128",
                    "-mno-avx2",
                    "-mno-avx512f",
                    "-mno-gfni",
                    "-mno-vpclmulqdq",
                    "-mno-fma",
                    "-mno-f16c",
                    *simd_neg,
                ]
                if supports_flags(cxx, ["-fno-tree-loop-vectorize"]):
                    fl.extend(["-fno-tree-loop-vectorize", "-fno-tree-slp-vectorize"])
                elif supports_flags(cxx, ["-fno-vectorize"]):
                    fl.extend(["-fno-vectorize", "-fno-slp-vectorize"])
                leaf_jobs.append(("avx128_k", src_root / "src/internal/kernels/kernels_avx128.cpp", fl))

            if supports_flags(cxx, ["-mavx2", "-mssse3", "-mpclmul"]):
                core_defs.append("-DCHEETAH_RATELESS_HAS_AVX2_KERNELS=1")
                fl = [
                    "-DCHEETAH_RATELESS_TU_AVX2=1",
                    "-march=x86-64",
                    "-mavx2",
                    "-mssse3",
                    "-mpclmul",
                    "-mno-gfni",
                    "-mno-vpclmulqdq",
                    "-mno-avx512f",
                    "-mno-fma",
                    "-mno-f16c",
                    *simd_neg,
                ]
                leaf_jobs.append(("avx2_fwht", src_root / "src/internal/core/fwht_avx2.cpp", fl))
                leaf_jobs.append(("avx2_k", src_root / "src/internal/kernels/kernels_avx2.cpp", fl))
                leaf_jobs.append(("avx2_v2", src_root / "src/internal/v2_stream/v2_stream_avx2.cpp", fl))

            if supports_flags(cxx, ["-mavx2", "-mgfni", "-mvpclmulqdq"]):
                core_defs.append("-DCHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS=1")
                fl = [
                    "-DCHEETAH_RATELESS_TU_AVX2_GFNI=1",
                    "-DCHEETAH_ENABLE_GFNI=1",
                    "-march=x86-64",
                    "-mavx2",
                    "-mgfni",
                    "-mvpclmulqdq",
                    "-mno-avx512f",
                    "-mno-fma",
                    "-mno-f16c",
                    *simd_neg,
                ]
                leaf_jobs.append(("avx2g_k", src_root / "src/internal/kernels/kernels_avx2_gfni.cpp", fl))
                leaf_jobs.append(("avx2g_v2", src_root / "src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp", fl))
                leaf_jobs.append(("avx2g_uep", src_root / "src/internal/v2_stream/v2_stream_uep_avx2_gfni.cpp", fl))

            if supports_flags(cxx, ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"]):
                core_defs.extend([
                    "-DCHEETAH_RATELESS_HAS_AVX512_KERNELS=1",
                    "-DCHEETAH_RATELESS_HAS_FWHT_AVX512=1",
                ])
                fl = [
                    "-DCHEETAH_RATELESS_TU_AVX512=1",
                    "-march=x86-64",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512dq",
                    "-mprefer-vector-width=512",
                    "-mno-gfni",
                    "-mno-vpclmulqdq",
                    "-mno-avx512vbmi",
                    "-mno-avx512vbmi2",
                    *simd_neg,
                ]
                leaf_jobs.append(("avx512_fwht", src_root / "src/internal/core/fwht_avx512.cpp", fl))
                leaf_jobs.append(("avx512_k", src_root / "src/internal/kernels/kernels_avx512.cpp", fl))
                leaf_jobs.append(("avx512_v2", src_root / "src/internal/v2_stream/v2_stream_avx512.cpp", fl))

            if supports_flags(
                cxx, ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mgfni", "-mvpclmulqdq"]
            ):
                core_defs.append("-DCHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS=1")
                fl = [
                    "-DCHEETAH_RATELESS_TU_AVX512_GFNI=1",
                    "-DCHEETAH_ENABLE_GFNI=1",
                    "-march=x86-64",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512dq",
                    "-mgfni",
                    "-mvpclmulqdq",
                    "-mprefer-vector-width=512",
                    "-mno-avx512vbmi",
                    "-mno-avx512vbmi2",
                    *simd_neg,
                ]
                leaf_jobs.append(("avx512g_k", src_root / "src/internal/kernels/kernels_avx512_gfni.cpp", fl))
                leaf_jobs.append(("avx512g_v2", src_root / "src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp", fl))
                leaf_jobs.append(("avx512g_uep", src_root / "src/internal/v2_stream/v2_stream_uep_avx512_gfni.cpp", fl))
        elif arch in ("aarch64", "arm64"):
            arm64_prefix = ["-mcpu=generic"] if sys.platform == "darwin" else []
            baseline_flags = filter_supported(cxx, [*arm64_prefix, "-march=armv8-a"])
            core_defs.extend(
                [
                    "-DCHEETAH_RATELESS_HAS_NEON=1",
                    "-DCHEETAH_RATELESS_HAS_NEON_KERNELS=1",
                    "-DCHEETAH_RATELESS_HAS_FWHT_NEON=1",
                ]
            )
            fl = ["-DCHEETAH_RATELESS_TU_NEON=1", *baseline_flags]
            leaf_jobs.append(("neon_fwht", src_root / "src/internal/core/fwht_neon.cpp", fl))
            leaf_jobs.append(("neon_k", src_root / "src/internal/kernels/kernels_neon.cpp", fl))
            leaf_jobs.append(("neon_v2", src_root / "src/internal/v2_stream/v2_stream_neon.cpp", fl))
            sha3_req = [*arm64_prefix, "-march=armv8-a+sha3"]
            if supports_flags(cxx, sha3_req):
                core_defs.append("-DCHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS=1")
                fl_sha3 = ["-DCHEETAH_RATELESS_TU_NEON_SHA3=1", *sha3_req]
                leaf_jobs.append(
                    ("neon_sha3_k", src_root / "src/internal/kernels/kernels_neon_sha3.cpp", fl_sha3)
                )
                leaf_jobs.append(
                    ("neon_sha3_v2", src_root / "src/internal/v2_stream/v2_stream_neon_sha3.cpp", fl_sha3)
                )

        baseline_sources = [
            src_root / "src/workspace.cpp",
            src_root / "src/cheetah_rateless_cpu.cpp",
            src_root / "src/internal/core/tower_tables.cpp",
            src_root / "src/internal/core/fwht_scalar.cpp",
            src_root / "src/internal/kernels/kernels_dispatch.cpp",
            src_root / "src/internal/kernels/kernels_scalar.cpp",
            src_root / "src/internal/poly/poly_trees.cpp",
            src_root / "src/internal/poly/locators.cpp",
            src_root / "src/internal/stream/stream_encoder.cpp",
            src_root / "src/internal/stream/stream_decoder.cpp",
            src_root / "src/internal/v2_common/v2_primitives.cpp",
            src_root / "src/internal/v2_stream/m2_dec.cpp",
            src_root / "src/internal/v2_stream/r4_stream.cpp",
            src_root / "src/internal/v2_stream/t32_stream.cpp",
            src_root / "src/internal/v2_stream/t64_stream.cpp",
            src_root / "src/internal/v2_stream/uep_stream.cpp",
            src_root / "src/internal/v2_stream/v2_stream_scalar.cpp",
            src_root / "src/internal/v2_stream/v2_stream_dispatch.cpp",
            src_root / "src/serval_c.cpp",
            src_root / "src/serval_c_stream.cpp",
            src_root / "src/serval_v2_c.cpp",
            pkg_root / "native_src/serval_py_helper.cpp",
        ]

        compile_jobs: list[tuple[list[str], Path]] = []
        for src in baseline_sources:
            obj = obj_dir / f"base_{src.stem}.o"
            cmd = [cxx, *common_flags, *baseline_flags, *core_defs, "-c", str(src), "-o", str(obj)]
            compile_jobs.append((cmd, obj))

        for name, src, fl in leaf_jobs:
            obj = obj_dir / f"leaf_{name}.o"
            cmd = [cxx, *common_flags, *core_defs, *fl, "-c", str(src), "-o", str(obj)]
            compile_jobs.append((cmd, obj))

        def run_compile(job: tuple[list[str], Path]) -> Path:
            cmd, obj = job
            subprocess.run(cmd, check=True)
            return obj

        max_workers = min(16, max(1, os.cpu_count() or 1), len(compile_jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            objs = list(ex.map(run_compile, compile_jobs))

        exported_syms = parse_exported_c_symbols(src_root / "include/serval/serval_c.h")
        link_cmd = [cxx, "-shared", "-fno-lto", "-o", str(out_path), *[str(o) for o in objs]]
        if sys.platform.startswith("linux"):
            ver_file = obj_dir / "serval_py.ver"
            ver_lines = ["SERVAL_1.0 {", "  global:"] + [f"    {s};" for s in exported_syms] + ["  local:", "    *;", "};", ""]
            ver_file.write_text("\n".join(ver_lines), encoding="utf-8")
            link_cmd.extend([
                f"-Wl,--version-script={ver_file}",
                "-Wl,--exclude-libs,ALL",
                "-lpthread",
            ])
        elif sys.platform == "darwin":
            exp_file = obj_dir / "serval_py.exp"
            exp_file.write_text("".join(f"_{s}\n" for s in exported_syms), encoding="utf-8")
            link_cmd.extend(["-Wl,-exported_symbols_list", f"-Wl,{exp_file}"])
        subprocess.run(link_cmd, check=True)


setup(
    ext_modules=[Extension("serval._libserval", sources=[])],
    cmdclass={"build_ext": ServalBuildExt},
)
