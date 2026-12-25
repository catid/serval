use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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
    p.join("include/serval/serval.h").is_file()
        && p.join("src/serval_c.cpp").is_file()
        && p.join("cmake/native_sources.manifest").is_file()
}

fn find_serval_root() -> PathBuf {
    if let Some(dir) = env::var_os("SERVAL_SRC_DIR") {
        let p = PathBuf::from(dir);
        if is_serval_root(&p) {
            return p;
        }
        panic!(
            "SERVAL_SRC_DIR={} does not contain include/serval/serval.h, src/serval_c.cpp, and cmake/native_sources.manifest",
            p.display()
        );
    }

    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"),
    );

    let staged = manifest_dir.join("_csrc");
    if is_serval_root(&staged) {
        return staged;
    }
    if manifest_dir.parent().and_then(|p| p.file_name()) == Some(std::ffi::OsStr::new("package")) {
        panic!(
            "Bundled _csrc not found under {} during cargo package/publish verification. Run bindings/rust/stage_csrc.sh first.",
            manifest_dir.display()
        );
    }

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

fn parse_native_manifest(root: &Path) -> BTreeMap<String, Vec<String>> {
    let manifest_path = root.join("cmake/native_sources.manifest");
    println!("cargo:rerun-if-changed={}", manifest_path.display());
    let content = fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", manifest_path.display(), e));
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for raw in content.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (tier, rel) = line
            .split_once('|')
            .unwrap_or_else(|| panic!("malformed manifest line: {}", line));
        let rel_s = rel.trim().to_string();
        println!("cargo:rerun-if-changed={}", root.join(&rel_s).display());
        map.entry(tier.trim().to_string()).or_default().push(rel_s);
    }
    map
}

fn base_cpp_build(root: &Path, is_msvc: bool) -> cc::Build {
    let mut b = cc::Build::new();
    b.cpp(true)
        .include(root.join("include"))
        .include(root.join("src"))
        .include(root.join("src/internal"))
        .define("SERVAL_BUILDING", "1")
        .warnings(true);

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

fn is_non_apple_clang_lt19(compiler_path: &Path) -> bool {
    let probe = b"#if defined(__clang__) && !defined(__apple_build_version__) && (__clang_major__ < 19)
int main(){return 0;}
#else
#error not clang_lt19
#endif
";
    let Ok(mut child) = Command::new(compiler_path)
        .args(["-std=c++20", "-x", "c++", "-fsyntax-only", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(probe);
    }
    child.wait().map(|s| s.success()).unwrap_or(false)
}

fn msvc_probe_compiles(root: &Path, extra_args: &[&str], probe_name: &str, probe_src: &str) -> bool {
    let Ok(out_dir) = env::var("OUT_DIR") else {
        return false;
    };
    let probe_file = PathBuf::from(&out_dir).join(format!("{probe_name}.cpp"));
    let probe_obj = PathBuf::from(&out_dir).join(format!("{probe_name}.obj"));
    if fs::write(&probe_file, probe_src).is_err() {
        return false;
    }
    let compiler = base_cpp_build(root, true).get_compiler();
    let mut cmd = compiler.to_command();
    let status = cmd
        .args(["/nologo", "/c", "/std:c++20"])
        .args(extra_args)
        .arg(&probe_file)
        .arg(format!("/Fo{}", probe_obj.display()))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = fs::remove_file(&probe_file);
    let _ = fs::remove_file(&probe_obj);
    status.map(|s| s.success()).unwrap_or(false)
}

fn msvc_supports_gfni(root: &Path, arch_flag: &str) -> bool {
    let probe_src = "#include <immintrin.h>\nint main(){ __m128i x = _mm_setzero_si128(); x = _mm_gf2p8affine_epi64_epi8(x, x, 0); return _mm_cvtsi128_si32(x); }\n";
    msvc_probe_compiles(root, &[arch_flag], "msvc_gfni_probe", probe_src)
}

fn msvc_is_clang_cl(root: &Path, compiler: &cc::Tool) -> bool {
    if compiler.is_like_clang() {
        return true;
    }
    if let Some(stem) = compiler.path().file_stem().and_then(|s| s.to_str()) {
        if stem.to_ascii_lowercase().contains("clang-cl") {
            return true;
        }
    }
    let probe_src = "#if defined(__clang__)\nint main(){return 0;}\n#else\n#error not clang-cl\n#endif\n";
    msvc_probe_compiles(root, &[], "msvc_clang_cl_probe", probe_src)
}

fn compiler_supports_arm64_pmull(compiler: &cc::Tool, is_msvc: bool, extra_flags: &[String]) -> bool {
    let probe_src = "#include <arm_neon.h>\n#if defined(__clang__)\n__attribute__((target(\"aes,pmull\")))\n#else\n__attribute__((target(\"+crypto\")))\n#endif\npoly128_t f(poly64_t a, poly64_t b) { return vmull_p64(a, b); }\nint main() { return (int)f(1, 2); }\n";
    let Ok(out_dir) = env::var("OUT_DIR") else {
        return false;
    };
    let probe_file = PathBuf::from(&out_dir).join("arm64_pmull_probe.cpp");
    let probe_obj = PathBuf::from(&out_dir).join("arm64_pmull_probe.o");
    if fs::write(&probe_file, probe_src).is_err() {
        return false;
    }
    let mut cmd = compiler.to_command();
    if is_msvc {
        cmd.args(["/nologo", "/c", "/std:c++20"]);
        for f in extra_flags {
            cmd.arg(f);
        }
        cmd.arg(&probe_file).arg(format!("/Fo{}", probe_obj.display()));
    } else {
        cmd.args(["-std=c++20", "-c"]);
        for f in extra_flags {
            cmd.arg(f);
        }
        cmd.arg(&probe_file).arg("-o").arg(&probe_obj);
    }
    let status = cmd.stdout(Stdio::null()).stderr(Stdio::null()).status();
    let _ = fs::remove_file(&probe_file);
    let _ = fs::remove_file(&probe_obj);
    status.map(|s| s.success()).unwrap_or(false)
}

fn msvc_clang_cl_lt19(root: &Path) -> bool {
    let probe_src = "#if defined(__clang__) && (__clang_major__ < 19)\nint main(){return 0;}\n#else\n#error not clang_lt19\n#endif\n";
    msvc_probe_compiles(root, &[], "msvc_clang_lt19_probe", probe_src)
}

fn main() {
    println!("cargo:rerun-if-env-changed=SERVAL_SRC_DIR");

    let root = find_serval_root();
    emit_rerun_if_changed_headers(&root.join("include"));
    emit_rerun_if_changed_headers(&root.join("src"));
    let manifest_by_tier = parse_native_manifest(&root);
    let baseline_sources = manifest_by_tier
        .get("BASELINE")
        .expect("cmake/native_sources.manifest missing BASELINE tier");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let compiler = base_cpp_build(&root, target_env == "msvc").get_compiler();
    let is_msvc = target_env == "msvc" || compiler.is_like_msvc();
    let is_clang_cl = is_msvc && msvc_is_clang_cl(&root, &compiler);
    let is_gnu = compiler.is_like_gnu();
    let is_clang = compiler.is_like_clang() || is_clang_cl;

    let wrap_clang_flags = |flags: &[&str]| -> Vec<String> {
        flags
            .iter()
            .map(|f| {
                if is_clang_cl {
                    format!("/clang:{f}")
                } else {
                    (*f).to_string()
                }
            })
            .collect()
    };
    let filter_wrapped = |flags: &[&str]| -> Vec<String> {
        let wrapped = wrap_clang_flags(flags);
        let refs: Vec<&str> = wrapped.iter().map(String::as_str).collect();
        filter_supported(&root, is_msvc, &refs)
    };
    let all_wrapped_supported = |flags: &[&str]| -> bool {
        let wrapped = wrap_clang_flags(flags);
        let refs: Vec<&str> = wrapped.iter().map(String::as_str).collect();
        all_supported(&root, is_msvc, &refs)
    };

    let mut x86_baseline_flags: Vec<String> = Vec::new();
    let mut arm64_baseline_flags: Vec<String> = Vec::new();

    if (!is_msvc || is_clang_cl) && target_arch == "x86_64" {
        let mut raw = vec![
            "-march=x86-64",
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
        if !is_clang_cl {
            raw.insert(1, "-mtune=generic");
        }
        if is_gnu {
            raw.push("-mno-sse2avx");
        }
        x86_baseline_flags = filter_wrapped(&raw);
        if is_clang_cl {
            x86_baseline_flags.extend(filter_supported(
                &root,
                is_msvc,
                &["-Wno-error=unused-command-line-argument"],
            ));
        }
    } else if (!is_msvc || is_clang_cl) && target_arch == "aarch64" {
        let raw_arm: &[&str] = if target_os == "macos" {
            &["-mcpu=generic", "-march=armv8-a"]
        } else {
            &["-march=armv8-a"]
        };
        arm64_baseline_flags = filter_wrapped(raw_arm);
        if is_clang_cl {
            arm64_baseline_flags.extend(filter_supported(
                &root,
                is_msvc,
                &["-Wno-error=unused-command-line-argument"],
            ));
        }
    }

    struct LeafGroup {
        lib_name: &'static str,
        tier: &'static str,
        core_defs: &'static [&'static str],
        tu_defs: &'static [&'static str],
        req_flags: Vec<String>,
        extra_flags: Vec<String>,
    }

    let mut core_global_defs: Vec<&'static str> = Vec::new();
    let mut leaves: Vec<LeafGroup> = Vec::new();

    if (!is_msvc || is_clang_cl) && target_arch == "x86_64" {
        core_global_defs.push("SERVAL_HAS_X86_SIMD");
        let simd_neg = filter_wrapped(&[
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
            "-mno-pclmul",
            "-mno-vpclmulqdq",
        ]);
        let tune_flag: Option<String> = if !is_msvc {
            ["-mtune=znver5", "-mtune=znver4", "-mtune=znver3", "-mtune=generic"]
                .into_iter()
                .find(|f| all_supported(&root, is_msvc, &[f]))
                .map(str::to_string)
        } else {
            None
        };

        let is_lt19 = if is_clang_cl {
            msvc_clang_cl_lt19(&root)
        } else {
            is_clang && is_non_apple_clang_lt19(compiler.path())
        };
        let clang18_unroll: Vec<String> = if is_lt19 {
            wrap_clang_flags(&["-mllvm", "-unroll-runtime=false"])
        } else {
            Vec::new()
        };

        let mk_extra = |base: &[&str]| -> Vec<String> {
            let mut v = filter_wrapped(base);
            if let Some(ref tf) = tune_flag {
                v.push(tf.clone());
            }
            v.extend(simd_neg.iter().cloned());
            v.extend(clang18_unroll.iter().cloned());
            v
        };

        if all_wrapped_supported(&["-mssse3"]) {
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
                extra.extend(filter_wrapped(&["-mno-sse2avx"]));
            }
            leaves.push(LeafGroup {
                lib_name: "serval_isa_ssse3",
                tier: "SSSE3",
                core_defs: &["SERVAL_HAS_SSSE3_KERNELS"],
                tu_defs: &["SERVAL_TU_SSSE3"],
                req_flags: wrap_clang_flags(&["-mssse3"]),
                extra_flags: extra,
            });
        }

        if all_wrapped_supported(&["-mavx", "-mssse3"]) {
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
                extra.extend(filter_wrapped(&[
                    "-fno-tree-loop-vectorize",
                    "-fno-tree-slp-vectorize",
                ]));
            } else if is_clang {
                extra.extend(filter_wrapped(&["-fno-vectorize", "-fno-slp-vectorize"]));
            }
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx128",
                tier: "AVX128",
                core_defs: &["SERVAL_HAS_AVX128_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX128"],
                req_flags: wrap_clang_flags(&["-mavx", "-mssse3"]),
                extra_flags: extra,
            });
        }

        if all_wrapped_supported(&["-mavx2", "-mssse3"]) {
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
                tier: "AVX2",
                core_defs: &["SERVAL_HAS_AVX2_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX2"],
                req_flags: wrap_clang_flags(&["-mavx2", "-mssse3"]),
                extra_flags: extra,
            });
        }

        if all_wrapped_supported(&["-mavx2", "-mgfni"]) {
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
                tier: "AVX2_GFNI",
                core_defs: &["SERVAL_HAS_AVX2_GFNI_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX2_GFNI", "SERVAL_ENABLE_GFNI"],
                req_flags: wrap_clang_flags(&["-mavx2", "-mgfni"]),
                extra_flags: extra,
            });
        }

        if all_wrapped_supported(&["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"]) {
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
                tier: "AVX512",
                core_defs: &["SERVAL_HAS_AVX512_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX512"],
                req_flags: wrap_clang_flags(&["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"]),
                extra_flags: extra,
            });
        }

        if all_wrapped_supported(&[
            "-mavx512f",
            "-mavx512bw",
            "-mavx512vl",
            "-mavx512dq",
            "-mgfni",
        ]) {
            let extra = mk_extra(&[
                "-march=x86-64",
                "-mprefer-vector-width=512",
                "-mno-avx512vbmi",
                "-mno-avx512vbmi2",
            ]);
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx512_gfni",
                tier: "AVX512_GFNI",
                core_defs: &["SERVAL_HAS_AVX512_GFNI_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX512_GFNI", "SERVAL_ENABLE_GFNI"],
                req_flags: wrap_clang_flags(&[
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512dq",
                    "-mgfni",
                ]),
                extra_flags: extra,
            });
        }
    } else if is_msvc && target_arch == "x86_64" {
        core_global_defs.push("SERVAL_HAS_X86_SIMD");
        leaves.push(LeafGroup {
            lib_name: "serval_isa_ssse3",
            tier: "SSSE3",
            core_defs: &["SERVAL_HAS_SSSE3_KERNELS"],
            tu_defs: &["SERVAL_TU_SSSE3"],
            req_flags: Vec::new(),
            extra_flags: Vec::new(),
        });
        if all_supported(&root, is_msvc, &["/arch:AVX"]) {
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx128",
                tier: "AVX128",
                core_defs: &["SERVAL_HAS_AVX128_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX128"],
                req_flags: vec!["/arch:AVX".to_string()],
                extra_flags: Vec::new(),
            });
        }
        if all_supported(&root, is_msvc, &["/arch:AVX2"]) {
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx2",
                tier: "AVX2",
                core_defs: &["SERVAL_HAS_AVX2_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX2"],
                req_flags: vec!["/arch:AVX2".to_string()],
                extra_flags: Vec::new(),
            });
            if msvc_supports_gfni(&root, "/arch:AVX2") {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx2_gfni",
                    tier: "AVX2_GFNI",
                    core_defs: &["SERVAL_HAS_AVX2_GFNI_KERNELS"],
                    tu_defs: &["SERVAL_TU_AVX2_GFNI", "SERVAL_ENABLE_GFNI"],
                    req_flags: vec!["/arch:AVX2".to_string()],
                    extra_flags: Vec::new(),
                });
            }
        }
        if all_supported(&root, is_msvc, &["/arch:AVX512"]) {
            leaves.push(LeafGroup {
                lib_name: "serval_isa_avx512",
                tier: "AVX512",
                core_defs: &["SERVAL_HAS_AVX512_KERNELS"],
                tu_defs: &["SERVAL_TU_AVX512"],
                req_flags: vec!["/arch:AVX512".to_string()],
                extra_flags: Vec::new(),
            });
            if msvc_supports_gfni(&root, "/arch:AVX512") {
                leaves.push(LeafGroup {
                    lib_name: "serval_isa_avx512_gfni",
                    tier: "AVX512_GFNI",
                    core_defs: &["SERVAL_HAS_AVX512_GFNI_KERNELS"],
                    tu_defs: &["SERVAL_TU_AVX512_GFNI", "SERVAL_ENABLE_GFNI"],
                    req_flags: vec!["/arch:AVX512".to_string()],
                    extra_flags: Vec::new(),
                });
            }
        }
    } else if target_arch == "aarch64" {
        if is_msvc && !is_clang_cl {
            arm64_baseline_flags = filter_supported(&root, is_msvc, &["/arch:armv8.0"]);
        }
        core_global_defs.push("SERVAL_HAS_NEON");
        if (!is_msvc || is_clang_cl)
            && compiler_supports_arm64_pmull(&compiler, is_msvc, &arm64_baseline_flags)
        {
            core_global_defs.push("SERVAL_HAS_NEON_PMULL_KERNELS");
            leaves.push(LeafGroup {
                lib_name: "serval_isa_neon_pmull",
                tier: "NEON_PMULL",
                core_defs: &["SERVAL_HAS_NEON_PMULL_KERNELS"],
                tu_defs: &["SERVAL_TU_NEON_PMULL", "SERVAL_HAS_NEON_PMULL_KERNELS"],
                req_flags: Vec::new(),
                extra_flags: arm64_baseline_flags.clone(),
            });
        }
        leaves.push(LeafGroup {
            lib_name: "serval_isa_neon",
            tier: "NEON",
            core_defs: &["SERVAL_HAS_NEON_KERNELS"],
            tu_defs: &["SERVAL_TU_NEON"],
            req_flags: Vec::new(),
            extra_flags: arm64_baseline_flags.clone(),
        });
        let sha3_raw: &[&str] = if target_os == "macos" {
            &["-mcpu=generic", "-march=armv8-a+sha3"]
        } else {
            &["-march=armv8-a+sha3"]
        };
        if all_wrapped_supported(sha3_raw) {
            leaves.push(LeafGroup {
                lib_name: "serval_isa_neon_sha3",
                tier: "NEON_SHA3",
                core_defs: &["SERVAL_HAS_NEON_SHA3_KERNELS"],
                tu_defs: &["SERVAL_TU_NEON_SHA3"],
                req_flags: wrap_clang_flags(sha3_raw),
                extra_flags: Vec::new(),
            });
        }
    } else if target_arch == "wasm32" {
        println!("cargo:rerun-if-env-changed=SERVAL_ENABLE_WASM_SIMD128");
        arm64_baseline_flags = filter_wrapped(&["-mno-simd128", "-mno-relaxed-simd"]);
        let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let has_simd128_feat = target_features.split(',').any(|f| f.trim() == "simd128");
        let simd_env = env::var("SERVAL_ENABLE_WASM_SIMD128").ok();
        let enable_wasm_simd = match simd_env.as_deref() {
            Some("0") | Some("OFF") | Some("false") => false,
            Some("1") | Some("ON") | Some("true") => true,
            _ => has_simd128_feat,
        };
        if enable_wasm_simd && all_wrapped_supported(&["-msimd128"]) {
            leaves.push(LeafGroup {
                lib_name: "serval_isa_wasm_simd128",
                tier: "WASM_SIMD128",
                core_defs: &["SERVAL_HAS_WASM_SIMD128_KERNELS"],
                tu_defs: &["SERVAL_TU_WASM_SIMD128"],
                req_flags: wrap_clang_flags(&["-msimd128"]),
                extra_flags: filter_wrapped(&["-mno-relaxed-simd"]),
            });
        }
    }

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
        for f in &leaf.req_flags {
            lb.flag(f);
        }
        let files = manifest_by_tier
            .get(leaf.tier)
            .unwrap_or_else(|| panic!("manifest missing tier {}", leaf.tier));
        for rel in files {
            lb.file(root.join(rel));
        }
        lb.compile(leaf.lib_name);
    }

    println!("cargo:rustc-link-lib=static=serval_core");
    if target_os == "linux" {
        println!("cargo:rustc-link-lib=pthread");
    }
}
