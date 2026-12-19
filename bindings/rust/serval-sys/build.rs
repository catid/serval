use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn emit_rerun_if_changed_headers(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            emit_rerun_if_changed_headers(&p);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            if matches!(ext, "h" | "hpp") {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
}

fn is_serval_root(p: &Path) -> bool {
    p.join("include/serval/serval_c.h").is_file()
        && p.join("src/serval_c.cpp").is_file()
        && p.join("src/serval_v2_c.cpp").is_file()
}

fn find_serval_root() -> PathBuf {
    if let Some(dir) = env::var_os("SERVAL_SRC_DIR") {
        let p = PathBuf::from(dir);
        if is_serval_root(&p) {
            return p;
        }
        panic!(
            "SERVAL_SRC_DIR={} does not contain include/serval/serval_c.h and src/serval_c.cpp",
            p.display()
        );
    }

    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"),
    );

    // <repo>/bindings/rust/serval-sys -> <repo> (3 levels up)
    for up in [3usize, 2, 4, 1] {
        let mut candidate = manifest_dir.clone();
        let mut ok = true;
        for _ in 0..up {
            if !candidate.pop() {
                ok = false;
                break;
            }
        }
        if ok && is_serval_root(&candidate) {
            return candidate;
        }
    }

    panic!(
        "Could not locate Serval source root from {}. Set SERVAL_SRC_DIR to the repository root.",
        manifest_dir.display()
    );
}

fn base_cpp_build(root: &Path, is_msvc: bool) -> cc::Build {
    let mut b = cc::Build::new();
    b.cpp(true)
        .include(root.join("include"))
        .include(root.join("src"))
        .include(root.join("src/internal"))
        .define("SERVAL_C_STATIC", None)
        .define("SERVAL_ENABLE_EXPERIMENTAL_V2", "0")
        .warnings(true);

    // Keep debug test runs fast while preserving release -O3.
    if env::var("OPT_LEVEL").as_deref() == Ok("0") {
        b.opt_level(2);
    }

    if is_msvc {
        b.flag("/std:c++20")
            .flag("/W4")
            .flag("/wd4324")
            .flag("/GR-")
            .flag("/EHs-c-");
    } else {
        b.std("c++20")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-fno-exceptions")
            .flag("-fno-rtti")
            .flag("-fno-lto");
    }
    b
}

fn filter_supported(root: &Path, is_msvc: bool, flags: &[&str]) -> Vec<String> {
    let probe = base_cpp_build(root, is_msvc);
    flags
        .iter()
        .filter(|&&f| probe.is_flag_supported(f).unwrap_or(false))
        .map(|&f| f.to_string())
        .collect()
}

fn all_supported(root: &Path, is_msvc: bool, flags: &[&str]) -> bool {
    let probe = base_cpp_build(root, is_msvc);
    flags
        .iter()
        .all(|&f| probe.is_flag_supported(f).unwrap_or(false))
}

fn main() {
    println!("cargo:rerun-if-env-changed=SERVAL_SRC_DIR");

    let root = find_serval_root();
    emit_rerun_if_changed_headers(&root.join("include"));
    emit_rerun_if_changed_headers(&root.join("src"));

    let baseline_sources = [
        "src/workspace.cpp",
        "src/cheetah_rateless_cpu.cpp",
        "src/internal/core/tower_tables.cpp",
        "src/internal/core/fwht_scalar.cpp",
        "src/internal/kernels/kernels_dispatch.cpp",
        "src/internal/kernels/kernels_scalar.cpp",
        "src/internal/poly/poly_trees.cpp",
        "src/internal/poly/locators.cpp",
        "src/internal/stream/stream_encoder.cpp",
        "src/internal/stream/stream_decoder.cpp",
        "src/internal/v2_common/v2_primitives.cpp",
        "src/internal/v2_stream/m2_dec.cpp",
        "src/internal/v2_stream/r4_stream.cpp",
        "src/internal/v2_stream/t32_stream.cpp",
        "src/internal/v2_stream/t64_stream.cpp",
        "src/internal/v2_stream/uep_stream.cpp",
        "src/internal/v2_stream/v2_stream_scalar.cpp",
        "src/internal/v2_stream/v2_stream_dispatch.cpp",
        "src/serval_c.cpp",
        "src/serval_c_stream.cpp",
        "src/serval_v2_c.cpp",
    ];
    for rel in baseline_sources {
        println!("cargo:rerun-if-changed={}", root.join(rel).display());
    }
    for rel in [
        "src/internal/kernels/kernels_neon_impl.hpp",
        "src/internal/v2_stream/v2_stream_arm64_impl.hpp",
        "src/internal/v2_stream/v2_stream_nibble_impl.hpp",
        "src/internal/v2_stream/v2_stream_kernels_dispatch.hpp",
    ] {
        let p = root.join(rel);
        if p.is_file() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let compiler = cc::Build::new().cpp(true).get_compiler();
    let is_msvc = target_env == "msvc" || compiler.is_like_msvc();
    let is_gnu = compiler.is_like_gnu();
    let is_clang = compiler.is_like_clang();

    let mut x86_baseline_flags: Vec<String> = Vec::new();
    let mut arm64_baseline_flags: Vec<String> = Vec::new();

    if !is_msvc && target_arch == "x86_64" {
        let mut raw = vec![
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
        ];
        if is_gnu {
            raw.push("-mno-sse2avx");
        }
        x86_baseline_flags = filter_supported(&root, is_msvc, &raw);
    } else if !is_msvc && target_arch == "aarch64" {
        let raw_arm: &[&str] = if target_os == "macos" {
            &["-mcpu=generic", "-march=armv8-a"]
        } else {
            &["-march=armv8-a"]
        };
        arm64_baseline_flags = filter_supported(&root, is_msvc, raw_arm);
    }

    struct LeafGroup {
        lib_name: &'static str,
        core_defs: &'static [&'static str],
        tu_defs: &'static [&'static str],
        files: &'static [&'static str],
        req_flags: &'static [&'static str],
        extra_flags: Vec<String>,
    }

    let mut core_global_defs: Vec<&'static str> = Vec::new();
    let mut leaves: Vec<LeafGroup> = Vec::new();

    if !is_msvc && target_arch == "x86_64" {
        core_global_defs.push("CHEETAH_RATELESS_HAS_X86_SIMD");
        let simd_neg = filter_supported(
            &root,
            is_msvc,
            &[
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
        );

        let mk_extra = |base: &[&str]| -> Vec<String> {
            let mut v = filter_supported(&root, is_msvc, base);
            v.extend(simd_neg.iter().cloned());
            v
        };

        // 1. SSSE3
        if all_supported(&root, is_msvc, &["-mssse3", "-mpclmul"]) {
            let mut extra = mk_extra(&[
                "-march=x86-64",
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
                "-mno-vpclmulqdq",
                "-mno-popcnt",
                "-mno-fma",
                "-mno-f16c",
            ]);
            if is_gnu {
                extra.extend(filter_supported(&root, is_msvc, &["-mno-sse2avx"]));
            }
            leaves.push(LeafGroup {
                lib_name: "serval_isa_ssse3",
                core_defs: &["CHEETAH_RATELESS_HAS_SSSE3_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_SSSE3"],
                files: &[
                    "src/internal/kernels/kernels_ssse3.cpp",
                    "src/internal/v2_stream/v2_stream_ssse3.cpp",
                ],
                req_flags: &["-mssse3", "-mpclmul"],
                extra_flags: extra,
            });
        }

        // 2. AVX128
        if all_supported(&root, is_msvc, &["-mavx", "-mssse3", "-mpclmul"]) {
            let mut extra = mk_extra(&[
                "-march=x86-64",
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
                "-mno-vpclmulqdq",
                "-mno-fma",
                "-mno-f16c",
            ]);
            if is_gnu {
                extra.extend(filter_supported(
                    &root,
                    is_msvc,
                    &["-fno-tree-loop-vectorize", "-fno-tree-slp-vectorize"],
                ));
            } else if is_clang {
                extra.extend(filter_supported(
                    &root,
                    is_msvc,
                    &["-fno-vectorize", "-fno-slp-vectorize"],
                ));
            }
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx128",
                core_defs: &["CHEETAH_RATELESS_HAS_AVX128_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_AVX128"],
                files: &["src/internal/kernels/kernels_avx128.cpp"],
                req_flags: &["-mavx", "-mssse3", "-mpclmul"],
                extra_flags: extra,
            });
        }

        // 3. AVX2
        if all_supported(&root, is_msvc, &["-mavx2", "-mssse3", "-mpclmul"]) {
            let extra = mk_extra(&[
                "-march=x86-64",
                "-mno-gfni",
                "-mno-vpclmulqdq",
                "-mno-avx512f",
                "-mno-avx512vl",
                "-mno-avx512bw",
                "-mno-avx512dq",
                "-mno-avx512cd",
                "-mno-avx512vbmi",
                "-mno-avx512vbmi2",
                "-mno-fma",
                "-mno-f16c",
            ]);
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx2",
                core_defs: &["CHEETAH_RATELESS_HAS_AVX2_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_AVX2"],
                files: &[
                    "src/internal/core/fwht_avx2.cpp",
                    "src/internal/kernels/kernels_avx2.cpp",
                    "src/internal/v2_stream/v2_stream_avx2.cpp",
                ],
                req_flags: &["-mavx2", "-mssse3", "-mpclmul"],
                extra_flags: extra,
            });
        }

        // 4. AVX2 + GFNI
        if all_supported(&root, is_msvc, &["-mavx2", "-mgfni", "-mvpclmulqdq"]) {
            let extra = mk_extra(&[
                "-march=x86-64",
                "-mno-avx512f",
                "-mno-avx512vl",
                "-mno-avx512bw",
                "-mno-avx512dq",
                "-mno-avx512cd",
                "-mno-avx512vbmi",
                "-mno-avx512vbmi2",
                "-mno-fma",
                "-mno-f16c",
            ]);
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx2_gfni",
                core_defs: &["CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_AVX2_GFNI", "CHEETAH_ENABLE_GFNI"],
                files: &[
                    "src/internal/kernels/kernels_avx2_gfni.cpp",
                    "src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp",
                    "src/internal/v2_stream/v2_stream_uep_avx2_gfni.cpp",
                ],
                req_flags: &["-mavx2", "-mgfni", "-mvpclmulqdq"],
                extra_flags: extra,
            });
        }

        // 5. AVX512
        if all_supported(
            &root,
            is_msvc,
            &["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"],
        ) {
            let extra = mk_extra(&[
                "-march=x86-64",
                "-mprefer-vector-width=512",
                "-mno-gfni",
                "-mno-vpclmulqdq",
                "-mno-avx512vbmi",
                "-mno-avx512vbmi2",
            ]);
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx512",
                core_defs: &[
                    "CHEETAH_RATELESS_HAS_AVX512_KERNELS",
                    "CHEETAH_RATELESS_HAS_FWHT_AVX512",
                ],
                tu_defs: &["CHEETAH_RATELESS_TU_AVX512"],
                files: &[
                    "src/internal/core/fwht_avx512.cpp",
                    "src/internal/kernels/kernels_avx512.cpp",
                    "src/internal/v2_stream/v2_stream_avx512.cpp",
                ],
                req_flags: &["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"],
                extra_flags: extra,
            });
        }

        // 6. AVX512 + GFNI
        if all_supported(
            &root,
            is_msvc,
            &[
                "-mavx512f",
                "-mavx512bw",
                "-mavx512vl",
                "-mavx512dq",
                "-mgfni",
                "-mvpclmulqdq",
            ],
        ) {
            let extra = mk_extra(&[
                "-march=x86-64",
                "-mprefer-vector-width=512",
                "-mno-avx512vbmi",
                "-mno-avx512vbmi2",
            ]);
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx512_gfni",
                core_defs: &["CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_AVX512_GFNI", "CHEETAH_ENABLE_GFNI"],
                files: &[
                    "src/internal/kernels/kernels_avx512_gfni.cpp",
                    "src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp",
                    "src/internal/v2_stream/v2_stream_uep_avx512_gfni.cpp",
                ],
                req_flags: &[
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512dq",
                    "-mgfni",
                    "-mvpclmulqdq",
                ],
                extra_flags: extra,
            });
        }
    } else if is_msvc && target_arch == "x86_64" {
        core_global_defs.push("CHEETAH_RATELESS_HAS_X86_SIMD");
        let is_clang_cl = all_supported(&root, is_msvc, &["/clang:-mssse3", "/clang:-mpclmul"]);
        if is_clang_cl {
            let wrap = |flags: &[&str]| -> Vec<String> {
                flags.iter().map(|f| format!("/clang:{f}")).collect()
            };
            x86_baseline_flags = filter_supported(
                &root,
                is_msvc,
                &[
                    "/clang:-march=x86-64",
                    "/clang:-mno-sse3",
                    "/clang:-mno-ssse3",
                    "/clang:-mno-sse4.1",
                    "/clang:-mno-sse4.2",
                    "/clang:-mno-pclmul",
                    "/clang:-mno-avx",
                    "/clang:-mno-avx2",
                    "/clang:-mno-avx512f",
                    "/clang:-mno-gfni",
                    "/clang:-mno-vpclmulqdq",
                ],
            );
            leaves.push(LeafGroup {
                lib_name: "serval_isa_ssse3",
                core_defs: &["CHEETAH_RATELESS_HAS_SSSE3_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_SSSE3"],
                files: &[
                    "src/internal/kernels/kernels_ssse3.cpp",
                    "src/internal/v2_stream/v2_stream_ssse3.cpp",
                ],
                req_flags: &["/clang:-mssse3", "/clang:-mpclmul"],
                extra_flags: wrap(&["-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-gfni"]),
            });
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx2",
                core_defs: &["CHEETAH_RATELESS_HAS_AVX2_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_AVX2"],
                files: &[
                    "src/internal/core/fwht_avx2.cpp",
                    "src/internal/kernels/kernels_avx2.cpp",
                    "src/internal/v2_stream/v2_stream_avx2.cpp",
                ],
                req_flags: &["/clang:-mavx2", "/clang:-mssse3", "/clang:-mpclmul"],
                extra_flags: wrap(&["-march=x86-64", "-mno-avx512f", "-mno-gfni", "-mno-vpclmulqdq"]),
            });
            if all_supported(&root, is_msvc, &["/clang:-mavx2", "/clang:-mgfni", "/clang:-mvpclmulqdq"]) {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx2_gfni",
                    core_defs: &["CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS"],
                    tu_defs: &["CHEETAH_RATELESS_TU_AVX2_GFNI", "CHEETAH_ENABLE_GFNI"],
                    files: &[
                        "src/internal/kernels/kernels_avx2_gfni.cpp",
                        "src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp",
                    "src/internal/v2_stream/v2_stream_uep_avx2_gfni.cpp",
                    ],
                    req_flags: &["/clang:-mavx2", "/clang:-mgfni", "/clang:-mvpclmulqdq"],
                    extra_flags: wrap(&["-march=x86-64", "-mno-avx512f"]),
                });
            }
            if all_supported(&root, is_msvc, &["/clang:-mavx512f", "/clang:-mavx512bw", "/clang:-mavx512vl", "/clang:-mavx512dq"]) {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx512",
                    core_defs: &["CHEETAH_RATELESS_HAS_AVX512_KERNELS", "CHEETAH_RATELESS_HAS_FWHT_AVX512"],
                    tu_defs: &["CHEETAH_RATELESS_TU_AVX512"],
                    files: &[
                        "src/internal/core/fwht_avx512.cpp",
                        "src/internal/kernels/kernels_avx512.cpp",
                        "src/internal/v2_stream/v2_stream_avx512.cpp",
                    ],
                    req_flags: &["/clang:-mavx512f", "/clang:-mavx512bw", "/clang:-mavx512vl", "/clang:-mavx512dq"],
                    extra_flags: wrap(&["-march=x86-64", "-mno-gfni", "-mno-vpclmulqdq"]),
                });
            }
            if all_supported(&root, is_msvc, &["/clang:-mavx512f", "/clang:-mavx512bw", "/clang:-mavx512vl", "/clang:-mavx512dq", "/clang:-mgfni", "/clang:-mvpclmulqdq"]) {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx512_gfni",
                    core_defs: &["CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS"],
                    tu_defs: &["CHEETAH_RATELESS_TU_AVX512_GFNI", "CHEETAH_ENABLE_GFNI"],
                    files: &[
                        "src/internal/kernels/kernels_avx512_gfni.cpp",
                        "src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp",
                    "src/internal/v2_stream/v2_stream_uep_avx512_gfni.cpp",
                    ],
                    req_flags: &["/clang:-mavx512f", "/clang:-mavx512bw", "/clang:-mavx512vl", "/clang:-mavx512dq", "/clang:-mgfni", "/clang:-mvpclmulqdq"],
                    extra_flags: wrap(&["-march=x86-64"]),
                });
            }
        } else {
            if all_supported(&root, is_msvc, &["/arch:AVX"]) {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx128",
                    core_defs: &["CHEETAH_RATELESS_HAS_AVX128_KERNELS"],
                    tu_defs: &["CHEETAH_RATELESS_TU_AVX128"],
                    files: &["src/internal/kernels/kernels_avx128.cpp"],
                    req_flags: &["/arch:AVX"],
                    extra_flags: Vec::new(),
                });
            }
            if all_supported(&root, is_msvc, &["/arch:AVX2"]) {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx2",
                    core_defs: &["CHEETAH_RATELESS_HAS_AVX2_KERNELS"],
                    tu_defs: &["CHEETAH_RATELESS_TU_AVX2"],
                    files: &[
                        "src/internal/core/fwht_avx2.cpp",
                        "src/internal/kernels/kernels_avx2.cpp",
                        "src/internal/v2_stream/v2_stream_avx2.cpp",
                    ],
                    req_flags: &["/arch:AVX2"],
                    extra_flags: Vec::new(),
                });
            }
            if all_supported(&root, is_msvc, &["/arch:AVX512"]) {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx512",
                    core_defs: &[
                        "CHEETAH_RATELESS_HAS_AVX512_KERNELS",
                        "CHEETAH_RATELESS_HAS_FWHT_AVX512",
                    ],
                    tu_defs: &["CHEETAH_RATELESS_TU_AVX512"],
                    files: &[
                        "src/internal/core/fwht_avx512.cpp",
                        "src/internal/kernels/kernels_avx512.cpp",
                        "src/internal/v2_stream/v2_stream_avx512.cpp",
                    ],
                    req_flags: &["/arch:AVX512"],
                    extra_flags: Vec::new(),
                });
            }
            println!(
                "cargo:warning=serval-sys: native cl.exe enables /arch:AVX,/arch:AVX2,/arch:AVX512 leaves without GFNI/SSSE3; set CXX=clang-cl for full GFNI/SSSE3 SIMD tiers"
            );
        }
    } else if target_arch == "aarch64" {
        if is_msvc {
            arm64_baseline_flags = filter_supported(&root, is_msvc, &["/arch:armv8.0"]);
        }
        core_global_defs.push("CHEETAH_RATELESS_HAS_NEON");
        leaves.push(LeafGroup {
            lib_name: "serval_isa_neon",
            core_defs: &[
                "CHEETAH_RATELESS_HAS_NEON_KERNELS",
                "CHEETAH_RATELESS_HAS_FWHT_NEON",
            ],
            tu_defs: &["CHEETAH_RATELESS_TU_NEON"],
            files: &[
                "src/internal/core/fwht_neon.cpp",
                "src/internal/kernels/kernels_neon.cpp",
                "src/internal/v2_stream/v2_stream_neon.cpp",
            ],
            req_flags: &[],
            extra_flags: arm64_baseline_flags.clone(),
        });
        let sha3_flags: &[&str] = if target_os == "macos" {
            &["-mcpu=generic", "-march=armv8-a+sha3"]
        } else {
            &["-march=armv8-a+sha3"]
        };
        if all_supported(&root, is_msvc, sha3_flags) {
            leaves.push(LeafGroup {
                lib_name: "serval_isa_neon_sha3",
                core_defs: &["CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS"],
                tu_defs: &["CHEETAH_RATELESS_TU_NEON_SHA3"],
                files: &[
                    "src/internal/kernels/kernels_neon_sha3.cpp",
                    "src/internal/v2_stream/v2_stream_neon_sha3.cpp",
                ],
                req_flags: sha3_flags,
                extra_flags: Vec::new(),
            });
        }
    }

    // 1. Compile baseline core archive FIRST so GNU ld resolves references to leaf archives.
    let mut core = base_cpp_build(&root, is_msvc);
    for rel in baseline_sources {
        core.file(root.join(rel));
    }
    for f in &x86_baseline_flags {
        core.flag(f);
    }
    for f in &arm64_baseline_flags {
        core.flag(f);
    }
    for &d in &core_global_defs {
        core.define(d, "1");
    }
    for leaf in &leaves {
        for &d in leaf.core_defs {
            core.define(d, "1");
        }
    }
    core.compile("serval_core");

    // 2. Compile each SIMD leaf group in its own isolated archive.
    for leaf in &leaves {
        let mut lb = base_cpp_build(&root, is_msvc);
        for &d in &core_global_defs {
            lb.define(d, "1");
        }
        for &d in leaf.core_defs {
            lb.define(d, "1");
        }
        for &d in leaf.tu_defs {
            lb.define(d, "1");
        }
        for f in &leaf.extra_flags {
            lb.flag(f);
        }
        for &f in leaf.req_flags {
            lb.flag(f);
        }
        for &rel in leaf.files {
            let p = root.join(rel);
            if p.is_file() {
                println!("cargo:rerun-if-changed={}", p.display());
                lb.file(p);
            }
        }
        lb.compile(leaf.lib_name);
    }

    // Re-emit serval_core AFTER leaves too if any leaf references core symbols (e.g., tower tables / helpers).
    println!("cargo:rustc-link-lib=static=serval_core");

    if target_os == "linux" {
        println!("cargo:rustc-link-lib=pthread");
    }
}
