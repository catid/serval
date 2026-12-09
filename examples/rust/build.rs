// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Zero-dependency Cargo build script (MSRV 1.75): a thin, filename-based locator for libserval.
// All discovery and link planning lives in `build_support.rs` (pure functions with regression
// fixtures in `tests/build_support.rs`); this file reads the environment and prints directives.
// Binary validity (format, architecture, runtime identity) is left to the linker and loader.
//
// Environment variables (all watched via `rerun-if-env-changed`; values are used verbatim):
//   SERVAL_LIB_DIR          : Explicit directory containing the Serval artifacts (relative paths
//                             resolve against CARGO_MANIFEST_DIR). Never falls back.
//   SERVAL_STATIC           : 1/true/yes/on forces static linkage; 0/false/no/off/"" = dynamic-first.
//   SERVAL_LINK_ONLY        : Accepted for compatibility (validated boolean); no effect, since
//                             runtime files are never pre-checked.
//   SERVAL_CXX_STDLIB       : Literal C++ runtime library name for static mode (replaces metadata's).
//   SERVAL_EXTRA_LIBS       : Extra literal library names for static mode (comma/space separated).
//   SERVAL_SHARED_LIB_NAME / SERVAL_STATIC_LIB_NAME / SERVAL_CORE_LIB_NAME : artifact base names.
//   SERVAL_STATIC_DEPS_FILE : Explicit static dependency sidecar (static mode only).

#[allow(dead_code)]
#[path = "build_support.rs"]
mod build_support;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use build_support::{LibNames, LinkMode, PlanItem, TargetInfo};

const ENV_VARS: [&str; 9] = [
    "SERVAL_LIB_DIR",
    "SERVAL_STATIC",
    "SERVAL_LINK_ONLY",
    "SERVAL_CXX_STDLIB",
    "SERVAL_EXTRA_LIBS",
    "SERVAL_SHARED_LIB_NAME",
    "SERVAL_STATIC_LIB_NAME",
    "SERVAL_CORE_LIB_NAME",
    "SERVAL_STATIC_DEPS_FILE",
];

fn fail(msg: &str) -> ! {
    panic!("{msg}");
}

fn ok_or_fail<T>(r: Result<T, String>) -> T {
    r.unwrap_or_else(|e| fail(&e))
}

fn env_raw(name: &str) -> Option<String> {
    let raw = env::var_os(name)?;
    Some(raw.into_string().unwrap_or_else(|_| {
        fail(&format!(
            "Environment variable {name} contains invalid UTF-8."
        ))
    }))
}

fn warn(msg: &str) {
    println!("cargo:warning={}", build_support::escape_single_line(msg));
}

/// Watches a regular file (and its symlink target). Never watches directories (Cargo scans them
/// recursively) or missing paths (Cargo treats them as always stale).
fn watch(path: &Path, emitted: &mut Vec<PathBuf>) {
    let mut paths = vec![path.to_path_buf()];
    if let Ok(canon) = fs::canonicalize(path) {
        paths.push(canon);
    }
    for p in paths {
        if p.is_file() && !emitted.contains(&p) {
            let v = ok_or_fail(build_support::directive_path(&p, false));
            println!("cargo:rerun-if-changed={v}");
            emitted.push(p);
        }
    }
}

fn fail_discovery(
    t: &TargetInfo,
    diagnostics: &[String],
    notes: &[String],
    explicit: bool,
    force_static: bool,
) -> ! {
    let mode = if force_static {
        "static (SERVAL_STATIC=1)"
    } else {
        "shared (or static fallback)"
    };
    let mut msg = format!(
        "Could not find a complete Serval C library for `{}` (mode: {mode}).\nSearched:\n{}\n",
        t.describe(),
        diagnostics.join("\n")
    );
    for n in notes {
        msg.push_str(n);
        msg.push('\n');
    }
    if explicit {
        msg.push_str("SERVAL_LIB_DIR was explicitly set, so only that directory was checked.\n");
    }
    msg.push_str("Build libserval first (e.g. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target serval_shared serval_c`) or set SERVAL_LIB_DIR=/path/to/libserval.\n");
    fail(&msg);
}

fn main() {
    for v in ENV_VARS {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let var = |k: &str| env::var(k).unwrap_or_default();
    let t = TargetInfo {
        triple: var("TARGET"),
        host: var("HOST"),
        os: env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| env::consts::OS.into()),
        env: var("CARGO_CFG_TARGET_ENV"),
        family: env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_else(|_| env::consts::FAMILY.into()),
        vendor: var("CARGO_CFG_TARGET_VENDOR"),
    };
    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set by Cargo"),
    );
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set by Cargo"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.clone());

    let mut emitted = Vec::new();
    watch(
        &repo_root.join("include").join("serval").join("serval_c.h"),
        &mut emitted,
    );

    let bool_env = |k: &str| {
        ok_or_fail(build_support::parse_bool_value(
            k,
            &env_raw(k).unwrap_or_default(),
        ))
    };
    let name_env =
        |k: &str| build_support::parse_lib_name_value(k, &env_raw(k).unwrap_or_default(), &t);
    let force_static = bool_env("SERVAL_STATIC");
    let _link_only_accepted_for_compat = bool_env("SERVAL_LINK_ONLY");
    let shared = ok_or_fail(name_env("SERVAL_SHARED_LIB_NAME"))
        .unwrap_or_else(build_support::default_shared_name);
    // Static names are validated lazily: an invalid override only matters if static archives
    // are actually considered (it then becomes that directory's diagnostic).
    let statics = name_env("SERVAL_STATIC_LIB_NAME").and_then(|w| {
        name_env("SERVAL_CORE_LIB_NAME").map(|c| {
            (
                w.unwrap_or_else(|| build_support::default_wrapper_name(&t)),
                c.unwrap_or_else(build_support::default_core_name),
            )
        })
    });
    let names = LibNames { shared, statics };
    let explicit_dir = env_raw("SERVAL_LIB_DIR").map(|raw| {
        ok_or_fail(build_support::resolve_path_value(
            "SERVAL_LIB_DIR",
            &raw,
            &manifest_dir,
        ))
    });

    let (candidates, notes) =
        build_support::candidate_dirs(&repo_root, &t, explicit_dir.as_deref());
    let (lib_dir, selection) = match build_support::discover(&candidates, &t, &names, force_static)
    {
        Ok(found) => found,
        Err(diagnostics) => fail_discovery(
            &t,
            &diagnostics,
            &notes,
            explicit_dir.is_some(),
            force_static,
        ),
    };
    for w in &selection.warnings {
        warn(w);
    }
    // Incremental invalidation watches only the selected artifact files (and symlink targets)
    // plus the dependency metadata. After adding or removing artifacts, run `touch build.rs`.
    for f in &selection.watched {
        watch(f, &mut emitted);
    }

    let lib_dir_str = ok_or_fail(build_support::directive_path(&lib_dir, true));

    match selection.mode {
        LinkMode::Dynamic => {
            println!("cargo:rustc-link-search=native={lib_dir_str}");
            println!("cargo:rustc-link-lib=dylib={}", names.shared);
            match build_support::plan_rpath_args(&t, &lib_dir_str) {
                Ok(args) => {
                    // Applies to this crate's tests and examples; downstream binaries should
                    // configure their own rpath or install libserval system-wide.
                    for a in args {
                        println!("cargo:rustc-link-arg={a}");
                    }
                }
                Err(w) => warn(&w),
            }
        }
        LinkMode::Static => {
            let (wrapper, core) = ok_or_fail(names.statics.clone());
            // Static-only inputs are validated only now that static mode is selected.
            let cxx_override = ok_or_fail(name_env("SERVAL_CXX_STDLIB"));
            let extra_libs = ok_or_fail(build_support::parse_lib_list_value(
                "SERVAL_EXTRA_LIBS",
                &env_raw("SERVAL_EXTRA_LIBS").unwrap_or_default(),
                &t,
            ));
            let explicit_sidecar = env_raw("SERVAL_STATIC_DEPS_FILE").map(|raw| {
                let p = ok_or_fail(build_support::resolve_path_value(
                    "SERVAL_STATIC_DEPS_FILE",
                    &raw,
                    &manifest_dir,
                ));
                if !p.is_file() {
                    fail(&format!(
                        "SERVAL_STATIC_DEPS_FILE points to `{}`, which is not an existing file.",
                        p.display()
                    ));
                }
                p
            });
            let sidecar = explicit_sidecar.or_else(|| {
                [
                    format!("{wrapper}_static_deps.txt"),
                    "serval_c_static_deps.txt".to_string(),
                ]
                .iter()
                .map(|n| lib_dir.join(n))
                .find(|p| p.is_file())
            });
            let plan = match &sidecar {
                Some(sc) => {
                    watch(sc, &mut emitted);
                    let text = fs::read_to_string(sc).unwrap_or_else(|e| {
                        fail(&format!(
                            "Cannot read static dependency sidecar `{}`: {e}",
                            sc.display()
                        ))
                    });
                    Some(ok_or_fail(build_support::plan_sidecar(
                        &build_support::sidecar_items(&text),
                        sc,
                        &t,
                        &wrapper,
                        &core,
                        cxx_override.as_deref(),
                    )))
                }
                None => None,
            };

            // Private staging directory (generated script / staged exact files), cleaned on every
            // run and searched FIRST so no other directory can shadow its unique names.
            let staging = out_dir.join("serval-native-deps");
            reset_staging_dir(&staging);
            println!(
                "cargo:rustc-link-search=native={}",
                ok_or_fail(build_support::directive_path(&staging, true))
            );
            println!("cargo:rustc-link-search=native={lib_dir_str}");
            // Exact dependency order: wrapper -> core -> runtime deps (sidecar / fallback).
            println!("cargo:rustc-link-lib=static={wrapper}");
            println!("cargo:rustc-link-lib=static={core}");
            // One ordered plan: sidecar (or target fallback), then SERVAL_EXTRA_LIBS, rendered
            // together so order and repetitions survive (Rust would otherwise dedupe/reorder).
            let mut plan = match plan {
                Some(plan) => plan,
                None => ok_or_fail(build_support::plan_fallback_libs(
                    &t,
                    cxx_override.as_deref(),
                ))
                .into_iter()
                .map(PlanItem::Lib)
                .collect(),
            };
            plan.extend(extra_libs.into_iter().map(PlanItem::Lib));
            let wrapper_path = selection.watched[0].clone();
            let core_path = selection.watched[1].clone();
            emit_plan(
                &plan,
                &t,
                &[
                    (wrapper.as_str(), wrapper_path.as_path()),
                    (core.as_str(), core_path.as_path()),
                ],
                &staging,
                &mut emitted,
            );
        }
    }
}

/// Empties (or creates) the build-owned staging directory, clearing read-only attributes
/// (Windows `fs::copy` preserves them) and propagating every error except `NotFound`.
fn reset_staging_dir(dir: &Path) {
    match fs::read_dir(dir) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry
                    .unwrap_or_else(|e| fail(&format!("Cannot list `{}`: {e}", dir.display())));
                let p = entry.path();
                clear_readonly(&p);
                if let Err(e) = fs::remove_file(&p) {
                    if e.kind() != std::io::ErrorKind::NotFound {
                        fail(&format!("Cannot remove stale `{}`: {e}", p.display()));
                    }
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => fail(&format!("Cannot list `{}`: {e}", dir.display())),
    }
    fs::create_dir_all(dir)
        .unwrap_or_else(|e| fail(&format!("Cannot create `{}`: {e}", dir.display())));
}

#[cfg(windows)]
fn clear_readonly(p: &Path) {
    if let Ok(meta) = fs::metadata(p) {
        let mut perm = meta.permissions();
        if perm.readonly() {
            perm.set_readonly(false);
            let _ = fs::set_permissions(p, perm);
        }
    }
}

#[cfg(not(windows))]
fn clear_readonly(_p: &Path) {
    // Unix removal depends on the directory's permissions, not the file's.
}

/// Emits the ordered static dependency plan.
///
/// * GNU-script targets (GNU ld / ELF lld / GNU MinGW): one generated GNU linker script
///   (`INPUT(...)`) carries the exact order, repetitions (cyclic rescans, wrapper/core rescans as
///   their exact selected archives), and original exact file paths. Search directories are
///   emitted independently of the script.
/// * Other targets (Apple ld64, MSVC link.exe, LLD MinGW, wasm-ld; order-independent archive
///   resolution): directives in order; wrapper/core rescans dropped; exact files staged under
///   unique names.
fn emit_plan(
    plan: &[PlanItem],
    t: &TargetInfo,
    own_archives: &[(&str, &Path)],
    staging: &Path,
    emitted: &mut Vec<PathBuf>,
) {
    for item in plan {
        if let PlanItem::File(src, _) = item {
            watch(src, emitted);
        }
    }
    if build_support::uses_gnu_link_script(t) {
        let (search_dirs, script) =
            ok_or_fail(build_support::gnu_link_script(plan, t, own_archives));
        for d in &search_dirs {
            println!(
                "cargo:rustc-link-search=native={}",
                ok_or_fail(build_support::directive_path(d, true))
            );
        }
        if let Some(script) = script {
            let path = staging.join(&script.file_name);
            fs::write(&path, &script.text)
                .unwrap_or_else(|e| fail(&format!("Cannot write `{}`: {e}", path.display())));
            println!("cargo:rustc-link-lib={}", script.link_value);
        }
        return;
    }
    let mut file_idx = 0usize;
    let own_names: Vec<&str> = own_archives.iter().map(|(n, _)| *n).collect();
    for item in build_support::native_directive_items(plan, &own_names) {
        match item {
            PlanItem::SearchNative(d) => println!(
                "cargo:rustc-link-search=native={}",
                ok_or_fail(build_support::directive_path(d, true))
            ),
            PlanItem::SearchFramework(d) => println!(
                "cargo:rustc-link-search=framework={}",
                ok_or_fail(build_support::directive_path(d, true))
            ),
            PlanItem::Lib(n) => println!("cargo:rustc-link-lib={n}"),
            PlanItem::Framework(n) => println!("cargo:rustc-link-lib=framework={n}"),
            PlanItem::File(src, class) => {
                let (file_name, link_value) =
                    ok_or_fail(build_support::staged_name(file_idx, src, *class, t));
                file_idx += 1;
                let dst = staging.join(&file_name);
                fs::copy(src, &dst).unwrap_or_else(|e| {
                    fail(&format!(
                        "Cannot stage static dependency `{}` as `{}`: {e}",
                        src.display(),
                        dst.display()
                    ))
                });
                clear_readonly(&dst);
                println!("cargo:rustc-link-lib={link_value}");
            }
        }
    }
}
