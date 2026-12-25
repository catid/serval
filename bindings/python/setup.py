"""Zero-CMake setuptools build for Serval (SERVAL_1.0, exact 21 C99 exports) Python bindings."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist as _sdist


def find_serval_root() -> Path:
    env_dir = os.environ.get("SERVAL_SRC_DIR")
    if env_dir:
        p = Path(env_dir).resolve()
        if (p / "include/serval/serval.h").is_file() and (p / "src/serval_c.cpp").is_file():
            return p
        raise RuntimeError(
            f"SERVAL_SRC_DIR={p} does not contain include/serval/serval.h and src/serval_c.cpp"
        )

    here = Path(__file__).resolve().parent
    for parent in (here / "_csrc", here.parent.parent, here.parent, here):
        if (parent / "include/serval/serval.h").is_file() and (
            parent / "src/serval_c.cpp"
        ).is_file():
            return parent

    raise RuntimeError(
        "Could not locate Serval source root. Set SERVAL_SRC_DIR to the repository root."
    )


def parse_native_manifest(src_root: Path) -> dict[str, list[Path]]:
    manifest = src_root / "cmake/native_sources.manifest"
    if not manifest.is_file():
        raise RuntimeError(f"Missing native source manifest: {manifest}")
    by_tier: dict[str, list[Path]] = {}
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tier, rel = line.split("|", 1)
        by_tier.setdefault(tier.strip(), []).append(src_root / rel.strip())
    return by_tier


def supports_flags(cxx: str, flags: list[str], code: str = "int main(){return 0;}\n") -> bool:
    res = subprocess.run(
        [cxx, "-std=c++20", "-x", "c++", "-fsyntax-only", *flags, "-"],
        input=code,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def filter_supported(cxx: str, flags: list[str]) -> list[str]:
    return [f for f in flags if supports_flags(cxx, [f])]


def is_non_apple_clang_lt19(cxx: str) -> bool:
    probe = (
        "#if defined(__clang__) && !defined(__apple_build_version__) && (__clang_major__ < 19)\n"
        "int main(){return 0;}\n"
        "#else\n"
        "#error not clang_lt19\n"
        "#endif\n"
    )
    return supports_flags(cxx, [], code=probe)


def parse_exported_c_symbols(serval_h: Path) -> list[str]:
    text = serval_h.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    text = re.sub(r"//[^\r\n]*", "", text)
    text = re.sub(r"(?m)^[ \t]*#[^\n]*", "", text)
    syms = re.findall(r"\bSERVAL_CALL\s+(serval_[A-Za-z0-9_]+)\s*\(", text)
    unique = sorted(set(syms))
    if len(unique) != 21:
        raise RuntimeError(f"Expected 21 SERVAL_1.0 symbols in {serval_h}, parsed {len(unique)}")
    return unique


class ServalBuildExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        if ext.name != "serval._libserval":
            super().build_extension(ext)
            return

        src_root = find_serval_root()
        manifest_by_tier = parse_native_manifest(src_root)
        out_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        obj_dir = Path(self.build_temp).resolve() / "serval_objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        cxx = os.environ.get("CXX", "c++")
        arch = platform.machine().lower()
        darwin_arch_flags: list[str] = []
        archflags_env = os.environ.get("ARCHFLAGS", "")
        arch_matches = re.findall(r"-arch\s+(\S+)", archflags_env)
        host_plat = os.environ.get("_PYTHON_HOST_PLATFORM", "").lower()
        if len(set(arch_matches)) == 1:
            arch = arch_matches[0].lower()
            if sys.platform == "darwin":
                darwin_arch_flags = ["-arch", arch_matches[0]]
        elif host_plat:
            if "arm64" in host_plat or "aarch64" in host_plat:
                arch = "arm64"
                if sys.platform == "darwin":
                    darwin_arch_flags = ["-arch", "arm64"]
            elif "x86_64" in host_plat or "amd64" in host_plat:
                arch = "x86_64"
                if sys.platform == "darwin":
                    darwin_arch_flags = ["-arch", "x86_64"]

        common_flags = [
            *darwin_arch_flags,
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-fno-exceptions",
            "-fno-rtti",
            "-fno-lto",
            "-Wall",
            "-Wextra",
            "-DSERVAL_BUILDING=1",
            "-DSERVAL_SHARED=1",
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
            core_defs.append("-DSERVAL_HAS_X86_SIMD=1")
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
                    "-mno-pclmul",
                    "-mno-vpclmulqdq",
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
            tune_flags = filter_supported(
                cxx,
                ["-mtune=znver5", "-mtune=znver4", "-mtune=znver3", "-mtune=generic"],
            )[:1]
            clang18_flags = (
                ["-mllvm", "-unroll-runtime=false"]
                if is_non_apple_clang_lt19(cxx)
                and supports_flags(cxx, ["-mllvm", "-unroll-runtime=false"])
                else []
            )

            def add_tier(tier: str, fl: list[str]) -> None:
                for idx, src in enumerate(manifest_by_tier.get(tier, [])):
                    leaf_jobs.append((f"{tier.lower()}_{idx}_{src.stem}", src, fl))

            if supports_flags(cxx, ["-mssse3"]):
                core_defs.append("-DSERVAL_HAS_SSSE3_KERNELS=1")
                fl = [
                    "-DSERVAL_TU_SSSE3=1",
                    "-march=x86-64",
                    "-mssse3",
                    *filter_supported(
                        cxx,
                        [
                            "-mno-sse4.1",
                            "-mno-sse4.2",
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
                            "-mno-popcnt",
                            "-mno-fma",
                            "-mno-f16c",
                            "-mno-sse2avx",
                        ],
                    ),
                    *tune_flags,
                    *simd_neg,
                    *clang18_flags,
                ]
                add_tier("SSSE3", fl)

            if supports_flags(cxx, ["-mavx", "-mssse3"]):
                core_defs.append("-DSERVAL_HAS_AVX128_KERNELS=1")
                vec_off = (
                    ["-fno-tree-loop-vectorize", "-fno-tree-slp-vectorize"]
                    if supports_flags(cxx, ["-fno-tree-loop-vectorize"])
                    else filter_supported(cxx, ["-fno-vectorize", "-fno-slp-vectorize"])
                )
                fl = [
                    "-DSERVAL_TU_AVX128=1",
                    "-march=x86-64",
                    "-mavx",
                    "-mssse3",
                    *filter_supported(
                        cxx,
                        [
                            "-mprefer-vector-width=128",
                            "-mno-avx2",
                            "-mno-avx512f",
                            "-mno-avx512vl",
                            "-mno-avx512bw",
                            "-mno-avx512dq",
                            "-mno-avx512cd",
                            "-mno-avx512vbmi",
                            "-mno-avx512vbmi2",
                            "-mno-gfni",
                            "-mno-fma",
                            "-mno-f16c",
                        ],
                    ),
                    *vec_off,
                    *tune_flags,
                    *simd_neg,
                    *clang18_flags,
                ]
                add_tier("AVX128", fl)

            if supports_flags(cxx, ["-mavx2", "-mssse3"]):
                core_defs.append("-DSERVAL_HAS_AVX2_KERNELS=1")
                fl = [
                    "-DSERVAL_TU_AVX2=1",
                    "-march=x86-64",
                    "-mavx2",
                    "-mssse3",
                    *filter_supported(
                        cxx,
                        [
                            "-mno-gfni",
                            "-mno-avx512f",
                            "-mno-avx512vl",
                            "-mno-avx512bw",
                            "-mno-avx512dq",
                            "-mno-avx512cd",
                            "-mno-avx512vbmi",
                            "-mno-avx512vbmi2",
                            "-mno-fma",
                            "-mno-f16c",
                        ],
                    ),
                    *tune_flags,
                    *simd_neg,
                    *clang18_flags,
                ]
                add_tier("AVX2", fl)

            if supports_flags(cxx, ["-mavx2", "-mgfni"]):
                core_defs.append("-DSERVAL_HAS_AVX2_GFNI_KERNELS=1")
                fl = [
                    "-DSERVAL_TU_AVX2_GFNI=1",
                    "-DSERVAL_ENABLE_GFNI=1",
                    "-march=x86-64",
                    "-mavx2",
                    "-mgfni",
                    *filter_supported(
                        cxx,
                        [
                            "-mno-avx512f",
                            "-mno-avx512vl",
                            "-mno-avx512bw",
                            "-mno-avx512dq",
                            "-mno-avx512cd",
                            "-mno-avx512vbmi",
                            "-mno-avx512vbmi2",
                            "-mno-fma",
                            "-mno-f16c",
                        ],
                    ),
                    *tune_flags,
                    *simd_neg,
                    *clang18_flags,
                ]
                add_tier("AVX2_GFNI", fl)

            if supports_flags(cxx, ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"]):
                core_defs.append("-DSERVAL_HAS_AVX512_KERNELS=1")
                fl = [
                    "-DSERVAL_TU_AVX512=1",
                    "-march=x86-64",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512dq",
                    *filter_supported(
                        cxx,
                        [
                            "-mprefer-vector-width=512",
                            "-mno-gfni",
                            "-mno-avx512vbmi",
                            "-mno-avx512vbmi2",
                        ],
                    ),
                    *tune_flags,
                    *simd_neg,
                    *clang18_flags,
                ]
                add_tier("AVX512", fl)

            if supports_flags(
                cxx,
                ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mgfni"],
            ):
                core_defs.append("-DSERVAL_HAS_AVX512_GFNI_KERNELS=1")
                fl = [
                    "-DSERVAL_TU_AVX512_GFNI=1",
                    "-DSERVAL_ENABLE_GFNI=1",
                    "-march=x86-64",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512dq",
                    "-mgfni",
                    *filter_supported(
                        cxx,
                        ["-mprefer-vector-width=512", "-mno-avx512vbmi", "-mno-avx512vbmi2"],
                    ),
                    *tune_flags,
                    *simd_neg,
                    *clang18_flags,
                ]
                add_tier("AVX512_GFNI", fl)
        elif arch in ("aarch64", "arm64"):
            arm64_prefix = ["-mcpu=generic"] if sys.platform == "darwin" else []
            baseline_flags = filter_supported(cxx, [*arm64_prefix, "-march=armv8-a"])
            core_defs.extend(["-DSERVAL_HAS_NEON=1", "-DSERVAL_HAS_NEON_KERNELS=1"])
            pmull_probe = (
                "#include <arm_neon.h>\n"
                "#if defined(__clang__)\n"
                "__attribute__((target(\"aes,pmull\")))\n"
                "#else\n"
                "__attribute__((target(\"+crypto\")))\n"
                "#endif\n"
                "poly128_t f(poly64_t a, poly64_t b) { return vmull_p64(a, b); }\n"
                "int main() { return (int)f(1, 2); }\n"
            )
            if supports_flags(cxx, [*darwin_arch_flags, *baseline_flags], code=pmull_probe):
                core_defs.append("-DSERVAL_HAS_NEON_PMULL_KERNELS=1")
                fl_pmull = ["-DSERVAL_TU_NEON_PMULL=1", "-DSERVAL_HAS_NEON_PMULL_KERNELS=1", *baseline_flags]
                for idx, src in enumerate(manifest_by_tier.get("NEON_PMULL", [])):
                    leaf_jobs.append((f"neon_pmull_{idx}_{src.stem}", src, fl_pmull))
            fl = ["-DSERVAL_TU_NEON=1", *baseline_flags]
            for idx, src in enumerate(manifest_by_tier.get("NEON", [])):
                leaf_jobs.append((f"neon_{idx}_{src.stem}", src, fl))
            sha3_req = [*arm64_prefix, "-march=armv8-a+sha3"]
            if supports_flags(cxx, sha3_req):
                core_defs.append("-DSERVAL_HAS_NEON_SHA3_KERNELS=1")
                fl_sha3 = ["-DSERVAL_TU_NEON_SHA3=1", *sha3_req]
                for idx, src in enumerate(manifest_by_tier.get("NEON_SHA3", [])):
                    leaf_jobs.append((f"neon_sha3_{idx}_{src.stem}", src, fl_sha3))

        baseline_sources = manifest_by_tier.get("BASELINE", [])
        if not baseline_sources:
            raise RuntimeError("No BASELINE sources parsed from cmake/native_sources.manifest")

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

        max_workers = min(8, max(1, os.cpu_count() or 1), len(compile_jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            objs = list(ex.map(run_compile, compile_jobs))

        exported_syms = parse_exported_c_symbols(src_root / "include/serval/serval.h")
        link_cmd = [cxx, *darwin_arch_flags, "-shared", "-fno-lto", "-o", str(out_path), *[str(o) for o in objs]]
        if sys.platform.startswith("linux"):
            ver_file = obj_dir / "serval_py.ver"
            ver_lines = (
                ["SERVAL_1.0 {", "  global:"]
                + [f"    {s};" for s in exported_syms]
                + ["  local:", "    *;", "};", ""]
            )
            ver_file.write_text("\n".join(ver_lines), encoding="utf-8")
            link_cmd.extend(
                [
                    f"-Wl,--version-script={ver_file}",
                    "-Wl,--exclude-libs,ALL",
                    "-lpthread",
                ]
            )
        elif sys.platform == "darwin":
            exp_file = obj_dir / "serval_py.exp"
            exp_file.write_text("".join(f"_{s}\n" for s in exported_syms), encoding="utf-8")
            link_cmd.extend(["-Wl,-exported_symbols_list", f"-Wl,{exp_file}"])
        subprocess.run(link_cmd, check=True)


def _stage_serval_csrc(src_root: Path, stage_dir: Path) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns(
        "*.o", "*.obj", "*.a", "*.so", "*.dylib", "*.dll", "*.pyd", "*.pyc", "__pycache__"
    )
    shutil.copytree(src_root / "include" / "serval", stage_dir / "include" / "serval", ignore=ignore)
    shutil.copytree(src_root / "src", stage_dir / "src", ignore=ignore)
    (stage_dir / "cmake").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        src_root / "cmake" / "native_sources.manifest",
        stage_dir / "cmake" / "native_sources.manifest",
    )


class ServalSdist(_sdist):
    def run(self) -> None:
        here = Path(__file__).resolve().parent
        stage_dir = here / "_csrc"
        created = False
        if not (stage_dir / "include" / "serval" / "serval.h").is_file():
            root = find_serval_root()
            if root != stage_dir:
                _stage_serval_csrc(root, stage_dir)
                created = True
        try:
            super().run()
        finally:
            if created and stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)


setup(
    ext_modules=[Extension("serval._libserval", sources=[])],
    cmdclass={"build_ext": ServalBuildExt, "sdist": ServalSdist},
)
