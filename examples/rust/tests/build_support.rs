// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Regression fixtures for the thin, filename-based build-script locator (`build_support.rs`, the
// exact module `build.rs` includes). Fixtures are synthetic files under a unique per-process temp
// directory, so they run on any host.

#[allow(dead_code)]
#[path = "../build_support.rs"]
mod build_support;

use std::fs;
use std::path::{Path, PathBuf};

use build_support::*;

/// Unique per-process fixture directory, removed again when the guard drops.
struct Fixture(PathBuf);

impl std::ops::Deref for Fixture {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture(name: &str) -> Fixture {
    let d = std::env::temp_dir().join(format!(
        "serval_build_support_{}_{name}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    Fixture(d)
}

fn mkdir(p: PathBuf) -> PathBuf {
    fs::create_dir_all(&p).unwrap();
    p
}

fn linux() -> TargetInfo {
    target(
        "x86_64-unknown-linux-gnu",
        "linux",
        "gnu",
        "unix",
        "unknown",
    )
}

fn target(triple: &str, os: &str, env: &str, family: &str, vendor: &str) -> TargetInfo {
    TargetInfo {
        triple: triple.into(),
        host: "x86_64-unknown-linux-gnu".into(),
        os: os.into(),
        env: env.into(),
        family: family.into(),
        vendor: vendor.into(),
    }
}

fn touch(dir: &Path, name: &str) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, b"x").unwrap();
    p
}

fn checkout(name: &str) -> Fixture {
    let repo = fixture(name);
    touch(&mkdir(repo.join("include").join("serval")), "serval_c.h");
    repo
}

fn static_pair(dir: &Path, t: &TargetInfo) {
    let (w, c) = LibNames::defaults(t).statics.unwrap();
    touch(dir, &LibNames::static_file(t, &w));
    touch(dir, &LibNames::static_file(t, &c));
}

#[test]
fn discovery_precedence_configs_and_checkout_marker() {
    let t = linux();
    let names = LibNames::defaults(&t);
    let repo = checkout("precedence");
    let msr = mkdir(repo.join("build").join("MinSizeRel"));
    static_pair(&msr, &t);
    let (cands, notes) = candidate_dirs(&repo, &t, None);
    assert!(notes.is_empty());
    let (dir, sel) = discover(&cands, &t, &names, false).unwrap();
    assert_eq!(dir, msr);
    assert_eq!(sel.mode, LinkMode::Static);
    // build-verify precedes build; a shared library wins inside a directory.
    let bv = mkdir(repo.join("build-verify"));
    static_pair(&bv, &t);
    touch(&bv, "libserval.so");
    let (dir, sel) = discover(&cands, &t, &names, false).unwrap();
    assert_eq!(dir, bv);
    assert_eq!(sel.mode, LinkMode::Dynamic);
    assert_eq!(
        discover(&cands, &t, &names, true).unwrap().1.mode,
        LinkMode::Static
    );
    // Without the checkout marker, implicit discovery is skipped entirely.
    let not_repo = fixture("not_repo");
    let (cands, notes) = candidate_dirs(&not_repo, &t, None);
    assert!(cands.is_empty());
    assert!(notes[0].contains("not a Serval checkout"));
    // An explicit directory is the only candidate.
    let (only, _) = candidate_dirs(&repo, &t, Some(Path::new("/explicit")));
    assert_eq!(only, vec![PathBuf::from("/explicit")]);
}

#[test]
fn cross_builds_fail_closed_to_target_qualified_dirs() {
    let host = linux();
    let repo = checkout("cross");
    static_pair(&mkdir(repo.join("build")), &host);
    let t = target(
        "aarch64-unknown-linux-musl",
        "linux",
        "musl",
        "unix",
        "unknown",
    );
    let names = LibNames::defaults(&t);
    let (cands, notes) = candidate_dirs(&repo, &t, None);
    assert!(cands
        .iter()
        .all(|c| !c.ends_with("build") && !c.ends_with("build-verify")));
    assert!(notes[0].contains("host artifacts"));
    assert!(discover(&cands, &t, &names, false).is_err());
    let q = mkdir(
        repo.join("build-aarch64-unknown-linux-musl")
            .join("Release"),
    );
    static_pair(&q, &t);
    assert_eq!(discover(&cands, &t, &names, false).unwrap().0, q);
}

#[test]
fn filename_based_selection_and_diagnostics() {
    let t = linux();
    let names = LibNames::defaults(&t);
    let d = fixture("selection");
    // Half a static pair is diagnosed.
    touch(&d, "libcheetah_rateless.a");
    assert!(inspect_dir(&d, &t, &names, false)
        .unwrap_err()
        .contains("missing `libserval.a`"));
    // Invalid static-name override is a per-directory diagnostic, not fatal for shared builds.
    let bad = LibNames {
        shared: "serval".into(),
        statics: Err("bad static name".into()),
    };
    touch(&d, "libserval.so");
    assert_eq!(
        inspect_dir(&d, &t, &bad, false).unwrap().unwrap().mode,
        LinkMode::Dynamic
    );
    assert!(inspect_dir(&d, &t, &bad, true)
        .unwrap_err()
        .contains("bad static name"));
    // Windows / MinGW / Apple artifact names.
    let msvc = target("x86_64-pc-windows-msvc", "windows", "msvc", "windows", "pc");
    let w = fixture("selection_msvc");
    touch(&w, "serval.lib");
    assert_eq!(
        inspect_dir(&w, &msvc, &LibNames::defaults(&msvc), false)
            .unwrap()
            .unwrap()
            .mode,
        LinkMode::Dynamic
    );
    let mingw = target("x86_64-pc-windows-gnu", "windows", "gnu", "windows", "pc");
    let g = fixture("selection_mingw");
    touch(&g, "libserval.dll.a");
    assert!(inspect_dir(&g, &mingw, &LibNames::defaults(&mingw), false)
        .unwrap()
        .is_some());
    static_pair(&g, &mingw);
    assert!(g.join("libserval_static.a").is_file());
    let apple = target("aarch64-apple-darwin", "macos", "", "unix", "apple");
    let a = fixture("selection_apple");
    touch(&a, "libserval.dylib");
    assert!(inspect_dir(&a, &apple, &LibNames::defaults(&apple), false)
        .unwrap()
        .is_some());
    // Custom CMake (Debug-postfix) names.
    let custom = LibNames {
        shared: "serval_d".into(),
        statics: Ok(("serval_d".into(), "cheetah_rateless_d".into())),
    };
    assert!(inspect_dir(&a, &apple, &custom, false).unwrap().is_none());
}

#[cfg(unix)]
#[test]
fn dangling_shared_symlink_falls_back_with_warning() {
    let t = linux();
    let names = LibNames::defaults(&t);
    let d = fixture("dangling");
    std::os::unix::fs::symlink(d.join("nowhere.so"), d.join("libserval.so")).unwrap();
    assert!(inspect_dir(&d, &t, &names, false)
        .unwrap_err()
        .contains("dangling symlink"));
    static_pair(&d, &t);
    let sel = inspect_dir(&d, &t, &names, false).unwrap().unwrap();
    assert_eq!(sel.mode, LinkMode::Static);
    assert!(sel.warnings[0].contains("dangling symlink"));
}

#[test]
fn sidecar_is_producer_compatible() {
    let t = linux();
    let d = fixture("sidecar");
    let origin = d.join("serval_static_deps.txt");
    let atomic = touch(&d, "libatomic.a");
    let libcxx = touch(&d, "libstdc++.so.6");
    let items = |s: &str| sidecar_items(s);
    let plan = plan_sidecar(
        &items(&format!(
            "serval\ncheetah_rateless\n-L{dir}\n-Ffw\n-framework\nCoreFoundation\n-framework Security\n{atomic}\nlibatomic.a\n-lm\nm\n-pthread\n{libcxx}\nserval\ncheetah_rateless\n",
            dir = d.display(),
            atomic = atomic.display(),
            libcxx = libcxx.display()
        )),
        &origin,
        &t,
        "serval",
        "cheetah_rateless",
        None,
    )
    .unwrap();
    assert_eq!(
        plan,
        vec![
            PlanItem::SearchNative(d.to_path_buf()),
            // Relative directories resolve against the sidecar's directory.
            PlanItem::SearchFramework(d.join("fw")),
            PlanItem::Framework("CoreFoundation".into()),
            // Single-item `-framework X` form (one CMake list item).
            PlanItem::Framework("Security".into()),
            PlanItem::File(atomic.clone(), FileClass::StaticArchive),
            PlanItem::File(d.join("libatomic.a"), FileClass::StaticArchive),
            PlanItem::Lib("m".into()),
            PlanItem::Lib("m".into()),
            PlanItem::Lib("pthread".into()),
            PlanItem::File(libcxx.clone(), FileClass::SharedObject),
            // Wrapper/core rescans are preserved in order.
            PlanItem::Lib("serval".into()),
            PlanItem::Lib("cheetah_rateless".into()),
        ]
    );
    // Override replaces the primary runtime once, in place (incl. path-valued runtimes).
    let plan = plan_sidecar(
        &items(&format!(
            "serval\ncheetah_rateless\n{}\n-lm\n-lstdc++\nc++abi\n",
            libcxx.display()
        )),
        &origin,
        &t,
        "serval",
        "cheetah_rateless",
        Some("c++"),
    )
    .unwrap();
    assert_eq!(
        plan,
        vec![
            PlanItem::Lib("c++".into()),
            PlanItem::Lib("m".into()),
            PlanItem::Lib("c++abi".into()),
        ]
    );
    // Override decided from the spelling before any existence check (producer paths).
    let plan = plan_sidecar(
        &items("serval\ncheetah_rateless\n/sdk/usr/lib/libc++.1.tbd\n-lm\n"),
        &origin,
        &target("aarch64-apple-darwin", "macos", "", "unix", "apple"),
        "serval",
        "cheetah_rateless",
        Some("c++"),
    )
    .unwrap();
    assert_eq!(
        plan,
        vec![PlanItem::Lib("c++".into()), PlanItem::Lib("m".into())]
    );
    // Wrong configuration, missing files, and unrepresentable flags fail loudly.
    let fails = |text: &str| {
        plan_sidecar(
            &items(text),
            &origin,
            &t,
            "serval",
            "cheetah_rateless",
            None,
        )
        .unwrap_err()
    };
    assert!(
        fails("serval_d\ncheetah_rateless\n").contains("does not describe the selected archives")
    );
    assert!(fails("serval\ncheetah_rateless\n/nope/libx.a\n").contains("does not exist"));
    assert!(fails("serval\ncheetah_rateless\n-Wl,--weird\n").contains("linker flag"));
    // Android: -pthread is integrated into bionic; NDK runtimes are recognized.
    let android = target("aarch64-linux-android", "android", "", "unix", "unknown");
    assert_eq!(
        plan_sidecar(
            &items("serval\ncheetah_rateless\n-pthread\nc++_shared\n"),
            &origin,
            &android,
            "serval",
            "cheetah_rateless",
            Some("c++_static")
        ),
        Ok(vec![PlanItem::Lib("c++_static".into())])
    );
    // MinGW accepts exact COFF `.lib` files.
    let mingw = target("x86_64-pc-windows-gnu", "windows", "gnu", "windows", "pc");
    let coff = touch(&d, "libatomic.lib");
    assert_eq!(
        plan_sidecar(
            &items(&format!(
                "serval_static\ncheetah_rateless\n{}\n",
                coff.display()
            )),
            &origin,
            &mingw,
            "serval_static",
            "cheetah_rateless",
            None
        ),
        Ok(vec![PlanItem::File(coff, FileClass::CoffLib)])
    );
}

#[test]
fn gnu_link_script_preserves_order_repeats_and_exact_paths() {
    let t = linux();
    let plan = vec![
        PlanItem::SearchNative(PathBuf::from("/sdk/lib")),
        PlanItem::Lib("A".into()),
        PlanItem::File(PathBuf::from("/sdk/lib/libB.a"), FileClass::StaticArchive),
        PlanItem::Lib("A".into()),
        PlanItem::Lib("serval".into()),
        PlanItem::Lib("cheetah_rateless".into()),
        PlanItem::File(
            PathBuf::from("/opt/gcc/lib/libstdc++.so.6"),
            FileClass::SharedObject,
        ),
        PlanItem::Lib("extra".into()),
        PlanItem::Lib("extra".into()),
    ];
    let own = [
        ("serval", Path::new("/bv/libserval.a")),
        ("cheetah_rateless", Path::new("/bv/libcheetah_rateless.a")),
    ];
    let (dirs, s) = gnu_link_script(&plan, &t, &own).unwrap();
    let s = s.unwrap();
    assert_eq!(dirs, vec![PathBuf::from("/sdk/lib")]);
    // Wrapper/core rescans bind the exact selected archives (never a sibling shared library);
    // repetitions (incl. SERVAL_EXTRA_LIBS appended to the plan) are kept in order.
    assert!(s.text.contains(
        "INPUT(-lA \"/sdk/lib/libB.a\" -lA \"/bv/libserval.a\" \"/bv/libcheetah_rateless.a\" \"/opt/gcc/lib/libstdc++.so.6\" -lextra -lextra)"
    ), "{}", s.text);
    // `.a` file name + unspecified kind (rustc keeps its static/dynamic lookup mode).
    assert!(s.file_name.starts_with("libservaldeps_") && s.file_name.ends_with(".a"));
    assert_eq!(s.link_value, s.file_name[3..s.file_name.len() - 2]);
    assert!(!s.link_value.contains('='));
    // Content-addressed name.
    let (_, s2) = gnu_link_script(&plan[..3], &t, &own).unwrap();
    assert_ne!(s.file_name, s2.unwrap().file_name);
    // Search dirs survive even when there are no link inputs.
    let (dirs, none) =
        gnu_link_script(&[PlanItem::SearchNative(PathBuf::from("/x"))], &t, &own).unwrap();
    assert_eq!(dirs, vec![PathBuf::from("/x")]);
    assert!(none.is_none());
    assert!(gnu_link_script(&[PlanItem::Framework("X".into())], &t, &own).is_err());

    // Backend selection is positive: ELF Unix/BSD/Android and GNU-ld MinGW only.
    let mingw = target("x86_64-pc-windows-gnu", "windows", "gnu", "windows", "pc");
    let gnullvm = target(
        "x86_64-pc-windows-gnullvm",
        "windows",
        "gnu",
        "windows",
        "pc",
    );
    let wasi = target("wasm32-wasip1", "wasi", "p1", "wasm", "unknown");
    let emscripten = target(
        "wasm32-unknown-emscripten",
        "emscripten",
        "",
        "unix",
        "unknown",
    );
    let android = target("aarch64-linux-android", "android", "", "unix", "unknown");
    let freebsd = target("x86_64-unknown-freebsd", "freebsd", "", "unix", "unknown");
    let apple = target("aarch64-apple-darwin", "macos", "", "unix", "apple");
    let msvc = target("x86_64-pc-windows-msvc", "windows", "msvc", "windows", "pc");
    for yes in [&t, &mingw, &android, &freebsd] {
        assert!(uses_gnu_link_script(yes), "{}", yes.triple);
    }
    let aix = target("powerpc64-ibm-aix", "aix", "", "unix", "ibm");
    for no in [&gnullvm, &wasi, &emscripten, &apple, &msvc, &aix] {
        assert!(!uses_gnu_link_script(no), "{}", no.triple);
    }
    // Non-script targets: keep-first dedup of repeated libs, wrapper/core rescans dropped.
    let native = native_directive_items(&plan, &["serval", "cheetah_rateless"]);
    assert_eq!(
        native,
        vec![
            &PlanItem::SearchNative(PathBuf::from("/sdk/lib")),
            &PlanItem::Lib("A".into()),
            &PlanItem::File(PathBuf::from("/sdk/lib/libB.a"), FileClass::StaticArchive),
            &PlanItem::File(
                PathBuf::from("/opt/gcc/lib/libstdc++.so.6"),
                FileClass::SharedObject
            ),
            &PlanItem::Lib("extra".into()),
        ]
    );
    // Staging names for non-script targets: unique per occurrence and source.
    let a = staged_name(
        0,
        Path::new("/sdk/libB.a"),
        FileClass::StaticArchive,
        &apple,
    )
    .unwrap();
    let b = staged_name(
        1,
        Path::new("/sdk/libB.a"),
        FileClass::StaticArchive,
        &apple,
    )
    .unwrap();
    assert_ne!(a.0, b.0);
    assert!(a.1.starts_with("static:-bundle=servaldep0_"));
    assert!(
        staged_name(0, Path::new("C:/x/foo.lib"), FileClass::CoffLib, &msvc)
            .unwrap()
            .0
            .ends_with(".lib")
    );
    assert!(staged_name(
        0,
        Path::new("C:/x/libfoo.dll.a"),
        FileClass::ImportLib,
        &gnullvm
    )
    .is_ok());
    assert!(staged_name(0, Path::new("/x/libz.a"), FileClass::StaticArchive, &wasi).is_ok());
    assert!(staged_name(0, Path::new("/x/libz.so"), FileClass::SharedObject, &apple).is_err());
}

#[test]
fn runtime_recognition_per_target() {
    let linux = linux();
    let msvc = target("x86_64-pc-windows-msvc", "windows", "msvc", "windows", "pc");
    let mingw = target("x86_64-pc-windows-gnu", "windows", "gnu", "windows", "pc");
    let android = target("aarch64-linux-android", "android", "", "unix", "unknown");
    let apple = target("aarch64-apple-darwin", "macos", "", "unix", "apple");
    for item in [
        "stdc++",
        "-lstdc++",
        "c++",
        "/x/libstdc++.so.6",
        "/x/libc++.tbd",
        "/x/libstdc++.a",
    ] {
        assert!(is_cxx_runtime_item(item, &linux), "{item}");
    }
    for item in [
        "m",
        "-lm",
        "c++abi",
        "soap",
        "/x/libsoap.a",
        "/x/libstdc++x.so",
        "libsoap.so.1",
    ] {
        assert!(!is_cxx_runtime_item(item, &linux), "{item}");
    }
    for item in ["/sdk/libcpmt.lib", "MSVCPRT.LIB", "-lmsvcprtd", "libcpmtd"] {
        assert!(is_cxx_runtime_item(item, &msvc), "{item}");
    }
    assert!(!is_cxx_runtime_item("kernel32.lib", &msvc));
    assert!(is_cxx_runtime_item("/mingw/lib/libstdc++.dll.a", &mingw));
    assert!(is_cxx_runtime_item("/sdk/stdc++.dll.a", &mingw));
    assert!(is_cxx_runtime_item("/sdk/usr/lib/libc++.1.tbd", &apple));
    assert!(is_cxx_runtime_item("/sdk/usr/lib/libc++.1.dylib", &apple));
    assert!(is_cxx_runtime_item("c++_shared", &android));
    assert!(!is_cxx_runtime_item("c++_shared", &linux));
    assert_eq!(
        classify_lib_file("libstdc++.dll.a", &mingw),
        Some((FileClass::ImportLib, "libstdc++".into()))
    );
    assert_eq!(
        classify_lib_file("libz.so.1.2.13", &linux),
        Some((FileClass::SharedObject, "libz".into()))
    );
    assert_eq!(
        classify_lib_file("libfoo.so.plugin.so.1", &linux),
        Some((FileClass::SharedObject, "libfoo.so.plugin".into()))
    );
    assert_eq!(classify_lib_file(".so.1", &linux), None);
    assert_eq!(classify_lib_file("libsoap.so.x", &linux), None);
    assert_eq!(classify_lib_file("libatomic.lib", &linux), None);

    // Sidecar accepts versioned ELF library whose stem itself contains `.so.`.
    let f = fixture("versioned_so_rfind");
    let lib_so = touch(&f, "libfoo.so.plugin.so.1");
    let sc = f.join("serval_static_deps.txt");
    let items = sidecar_items(&format!("serval\ncheetah_rateless\n{}\n", lib_so.display()));
    let plan = plan_sidecar(&items, &sc, &linux, "serval", "cheetah_rateless", None).unwrap();
    assert_eq!(plan, vec![PlanItem::File(lib_so, FileClass::SharedObject)]);
}

#[test]
fn name_path_and_directive_validation() {
    let t = linux();
    for bad in [
        "+bundle", " stdc++", "stdc++ ", "static=m", "a:b", "-lm", ".x", "a/b", "a\nb", "abcéxyz",
    ] {
        assert!(
            parse_lib_name_value("V", bad, &t).is_err(),
            "{bad:?} must be rejected"
        );
    }
    let msvc = target("x86_64-pc-windows-msvc", "windows", "msvc", "windows", "pc");
    // Multi-byte input never panics in suffix handling.
    assert!(parse_lib_name_value("V", "abcéxyz", &msvc).is_err());
    assert_eq!(
        parse_lib_name_value("V", "foo.LIB", &msvc),
        Ok(Some("foo".into()))
    );
    assert_eq!(parse_lib_name_value("V", "", &t), Ok(None));
    assert_eq!(
        parse_lib_list_value("V", "atomic, m  dl", &t),
        Ok(vec!["atomic".into(), "m".into(), "dl".into()])
    );
    assert_eq!(parse_bool_value("V", "On"), Ok(true));
    assert!(parse_bool_value("V", "tru").is_err());
    assert_eq!(
        resolve_path_value("V", "/a/b ", Path::new("/m")),
        Ok(PathBuf::from("/a/b "))
    );
    assert!(resolve_path_value("V", "   ", Path::new("/m")).is_err());
    assert!(resolve_path_value("V", "/a\tb", Path::new("/m")).is_err());
    assert_eq!(
        directive_path(Path::new("/x/sdk "), true),
        Ok("/x/sdk /.".into())
    );
    assert!(directive_path(Path::new("/x/f "), false).is_err());
    assert!(directive_path(Path::new("/x/a\u{1b}b"), true).is_err());
    assert_eq!(escape_single_line("a\nb\tc"), "a\\nb\\tc");

    // Non-UTF-8 static-only library name env vars must remain deferred inside LibNames::statics
    // so dynamic discovery succeeds when a valid shared library is present (a63-4 P1-RS1).
    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let bad_os = OsString::from_vec(vec![0xff]);
        let bad_static = parse_lib_name_os("SERVAL_STATIC_LIB_NAME", Some(bad_os.clone()), &t);
        assert!(
            bad_static
                .as_ref()
                .unwrap_err()
                .contains("SERVAL_STATIC_LIB_NAME contains invalid UTF-8"),
            "unexpected error: {bad_static:?}"
        );
        let statics = bad_static.and_then(|w| {
            parse_lib_name_os("SERVAL_CORE_LIB_NAME", None, &t).map(|c| {
                (
                    w.unwrap_or_else(|| default_wrapper_name(&t)),
                    c.unwrap_or_else(default_core_name),
                )
            })
        });
        let names = LibNames {
            shared: default_shared_name(),
            statics,
        };
        let f = fixture("non_utf8_static_env_dynamic_ok");
        touch(&f, "libserval.so");
        let (_, sel) = discover(&[f.to_path_buf()], &t, &names, false).unwrap();
        assert_eq!(sel.mode, LinkMode::Dynamic);

        let err = discover(&[f.to_path_buf()], &t, &names, true).unwrap_err();
        assert!(
            err.iter()
                .any(|d| d.contains("SERVAL_STATIC_LIB_NAME contains invalid UTF-8")),
            "expected deferred UTF-8 diagnostic in static mode, got {err:?}"
        );

        let bad_core_statics =
            parse_lib_name_os("SERVAL_STATIC_LIB_NAME", None, &t).and_then(|w| {
                parse_lib_name_os("SERVAL_CORE_LIB_NAME", Some(bad_os), &t).map(|c| {
                    (
                        w.unwrap_or_else(|| default_wrapper_name(&t)),
                        c.unwrap_or_else(default_core_name),
                    )
                })
            });
        let core_names = LibNames {
            shared: default_shared_name(),
            statics: bad_core_statics,
        };
        let (_, sel2) = discover(&[f.to_path_buf()], &t, &core_names, false).unwrap();
        assert_eq!(sel2.mode, LinkMode::Dynamic);
        let err2 = discover(&[f.to_path_buf()], &t, &core_names, true).unwrap_err();
        assert!(
            err2.iter()
                .any(|d| d.contains("SERVAL_CORE_LIB_NAME contains invalid UTF-8")),
            "expected deferred core UTF-8 diagnostic in static mode, got {err2:?}"
        );
    }
}

#[test]
fn fallback_and_rpath_planning() {
    let android = target("aarch64-linux-android", "android", "", "unix", "unknown");
    assert!(plan_fallback_libs(&android, None).is_err());
    assert_eq!(
        plan_fallback_libs(&android, Some("c++_static")),
        Ok(vec!["c++_static".into()])
    );
    assert_eq!(
        plan_fallback_libs(&linux(), None),
        Ok(vec!["stdc++".into(), "pthread".into(), "m".into()])
    );
    let msvc = target("x86_64-pc-windows-msvc", "windows", "msvc", "windows", "pc");
    assert_eq!(
        plan_fallback_libs(&msvc, Some("msvcprt")),
        Ok(vec!["msvcprt".into()])
    );
    let t = linux();
    assert_eq!(plan_rpath_args(&t, "/x/a,b").unwrap()[3], "/x/a,b");
    assert!(plan_rpath_args(&t, "/x/a:b").is_err());
    let apple = target("aarch64-apple-darwin", "macos", "", "unix", "apple");
    assert!(plan_rpath_args(&apple, "/x/a:b").is_ok());
    assert_eq!(plan_rpath_args(&msvc, "C:/x"), Ok(vec![]));
}
