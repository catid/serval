// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure, side-effect-free discovery and link-planning logic shared by `build.rs` (via
// `#[path = "build_support.rs"] mod build_support;`) and the regression fixtures in
// `tests/build_support.rs`. Zero dependencies (Rust `std` only, MSRV 1.75).
//
// Thin filename-based locator contract (coordinator ruling #611):
//   * Locates a complete Serval artifact set in ONE directory by CMake's artifact FILE NAMES.
//   * Performs NO binary parsing: object format, architecture, ABI, runtime identity (SONAME /
//     install name / DLL), and archive integrity are verified by the native linker and the OS
//     loader, which are authoritative and fail loudly with the toolchain's own diagnostics.
//   * Cross builds (TARGET != HOST) fail closed: unqualified checkout dirs are host artifacts and
//     are never considered; only an explicit SERVAL_LIB_DIR or `build[-verify]-<TARGET>`.
//   * Static runtime dependencies come from CMake's link-ordered sidecar (producer-compatible:
//     `-l`, bare names, `-L`, `-F`, `-framework`, `-pthread`, exact library files), else a small
//     target-aware fallback; every item becomes a transitive Cargo directive.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

pub const CONFIGS: [&str; 4] = ["Release", "RelWithDebInfo", "MinSizeRel", "Debug"];

// ============================================================================================
// Target & names
// ============================================================================================

#[derive(Debug, Clone, Default)]
pub struct TargetInfo {
    pub triple: String,
    pub host: String,
    pub os: String,
    pub env: String,
    pub family: String,
    pub vendor: String,
}

impl TargetInfo {
    pub fn is_cross(&self) -> bool {
        !self.triple.is_empty() && !self.host.is_empty() && self.triple != self.host
    }
    pub fn is_windows(&self) -> bool {
        self.os == "windows"
    }
    pub fn is_msvc(&self) -> bool {
        self.is_windows() && self.env == "msvc"
    }
    pub fn is_windows_gnu(&self) -> bool {
        self.is_windows() && self.env == "gnu"
    }
    pub fn is_android(&self) -> bool {
        self.os == "android"
    }
    pub fn is_apple(&self) -> bool {
        self.vendor == "apple"
            || matches!(
                self.os.as_str(),
                "macos" | "ios" | "tvos" | "watchos" | "visionos"
            )
    }
    pub fn describe(&self) -> String {
        if self.triple.is_empty() {
            format!("{}-{}", self.os, self.env)
        } else {
            self.triple.clone()
        }
    }
}

/// Artifact base names (CMake `$<TARGET_LINKER_FILE_BASE_NAME:...>`). Static names are only
/// needed when static archives are actually considered, so an invalid static-name override is a
/// per-directory diagnostic rather than a fatal error for shared builds.
#[derive(Debug, Clone)]
pub struct LibNames {
    pub shared: String,
    pub statics: Result<(String, String), String>,
}

pub fn default_shared_name() -> String {
    "serval".into()
}
pub fn default_wrapper_name(t: &TargetInfo) -> String {
    if t.is_windows() {
        "serval_static".into()
    } else {
        "serval".into()
    }
}
pub fn default_core_name() -> String {
    "cheetah_rateless".into()
}

impl LibNames {
    pub fn defaults(t: &TargetInfo) -> Self {
        Self {
            shared: default_shared_name(),
            statics: Ok((default_wrapper_name(t), default_core_name())),
        }
    }
    pub fn dynamic_link_files(&self, t: &TargetInfo) -> Vec<String> {
        let n = &self.shared;
        if t.is_msvc() {
            vec![format!("{n}.lib")]
        } else if t.is_windows_gnu() {
            vec![format!("lib{n}.dll.a"), format!("{n}.dll.a")]
        } else if t.is_apple() {
            vec![format!("lib{n}.dylib")]
        } else {
            vec![format!("lib{n}.so")]
        }
    }
    pub fn static_file(t: &TargetInfo, base: &str) -> String {
        if t.is_msvc() {
            format!("{base}.lib")
        } else {
            format!("lib{base}.a")
        }
    }
}

// ============================================================================================
// Input validation
// ============================================================================================

/// Literal native library name: `[A-Za-z0-9_][A-Za-z0-9_.+-]*` (ASCII only; no rustc `kind=`,
/// `:modifiers`, leading `+`/`-`/`.`, paths, whitespace, or control characters).
pub fn is_literal_lib_name(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphanumeric() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '+'))
}

/// ASCII case-insensitive suffix strip that never slices inside a multi-byte character.
pub fn strip_suffix_ci<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let cut = s.len().checked_sub(suffix.len())?;
    if cut == 0 || !s.is_char_boundary(cut) {
        return None;
    }
    s[cut..].eq_ignore_ascii_case(suffix).then(|| &s[..cut])
}

/// Strips a trailing `.lib` (ASCII case-insensitive) on MSVC targets, where rustc appends it.
pub fn normalize_lib_name<'a>(name: &'a str, t: &TargetInfo) -> &'a str {
    if t.is_msvc() {
        strip_suffix_ci(name, ".lib").unwrap_or(name)
    } else {
        name
    }
}

/// Decodes an optional OS environment variable as UTF-8, returning a descriptive error instead of
/// panicking on invalid UTF-8.
pub fn decode_env_os(var: &str, raw: Option<OsString>) -> Result<Option<String>, String> {
    match raw {
        None => Ok(None),
        Some(v) => v
            .into_string()
            .map(Some)
            .map_err(|_| format!("Environment variable {var} contains invalid UTF-8.")),
    }
}

/// Decodes and validates an optional single-library-name OS environment variable without panicking
/// on invalid UTF-8 (allowing static-only overrides to defer errors until static mode is used).
pub fn parse_lib_name_os(
    var: &str,
    raw: Option<OsString>,
    t: &TargetInfo,
) -> Result<Option<String>, String> {
    let text = decode_env_os(var, raw)?.unwrap_or_default();
    parse_lib_name_value(var, &text, t)
}

/// Validates an optional single-library-name value (verbatim, never trimmed).
pub fn parse_lib_name_value(
    var: &str,
    raw: &str,
    t: &TargetInfo,
) -> Result<Option<String>, String> {
    if raw.is_empty() {
        return Ok(None);
    }
    let n = normalize_lib_name(raw, t);
    if !is_literal_lib_name(n) {
        return Err(format!(
            "Invalid library name {raw:?} in {var}: expected a literal ASCII name of [A-Za-z0-9_.+-] starting with a letter, digit, or `_` (no surrounding whitespace, `kind=`, `:modifiers`, or paths)."
        ));
    }
    Ok(Some(n.to_string()))
}

/// Validates a comma/whitespace separated list of literal library names.
pub fn parse_lib_list_value(var: &str, raw: &str, t: &TargetInfo) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for tok in raw.split(|c: char| c == ',' || c.is_whitespace()) {
        if let Some(n) = parse_lib_name_value(var, tok, t)? {
            out.push(n);
        }
    }
    Ok(out)
}

/// Parses a strict boolean environment value.
pub fn parse_bool_value(var: &str, raw: &str) -> Result<bool, String> {
    let v = raw.trim();
    if v.is_empty()
        || v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("no")
        || v.eq_ignore_ascii_case("off")
    {
        Ok(false)
    } else if v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
        || v.eq_ignore_ascii_case("on")
    {
        Ok(true)
    } else {
        Err(format!(
            "Invalid boolean value for {var}: {raw:?} (expected 1/true/yes/on or 0/false/no/off)."
        ))
    }
}

fn has_control(s: &str) -> bool {
    s.chars().any(char::is_control)
}

/// Resolves an explicit path value verbatim (trimming only detects a blank value); relative
/// paths resolve against `base`.
pub fn resolve_path_value(var: &str, raw: &str, base: &Path) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err(format!(
            "{var} was set to a blank value; provide a path or unset {var}."
        ));
    }
    if has_control(raw) {
        return Err(format!("{var} contains a control character: {raw:?}"));
    }
    let p = PathBuf::from(raw);
    Ok(if p.is_absolute() { p } else { base.join(p) })
}

/// Escapes control characters so a message can never break a single-line Cargo directive.
pub fn escape_single_line(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    for c in msg.chars() {
        if c.is_control() {
            out.extend(c.escape_default());
        } else {
            out.push(c);
        }
    }
    out
}

/// Converts a path into a Cargo directive value: UTF-8, no control characters. Cargo trims
/// trailing whitespace from directive values, so a directory whose name ends in whitespace is
/// emitted as `<dir>/.`; such file paths are rejected.
pub fn directive_path(p: &Path, is_dir: bool) -> Result<String, String> {
    let s = p
        .to_str()
        .ok_or_else(|| format!("Path `{}` is not valid UTF-8.", p.display()))?;
    if has_control(s) {
        return Err(format!("Path {s:?} contains a control character."));
    }
    if s.ends_with(char::is_whitespace) {
        if is_dir {
            let sep = if s.contains('\\') && !s.contains('/') {
                "\\"
            } else {
                "/"
            };
            return Ok(format!("{s}{sep}."));
        }
        return Err(format!(
            "File path {s:?} ends with whitespace, which Cargo directives cannot carry."
        ));
    }
    Ok(s.to_string())
}

// ============================================================================================
// Candidate directories & filename-based discovery
// ============================================================================================

fn push_with_configs(base: PathBuf, out: &mut Vec<PathBuf>) {
    out.push(base.clone());
    for cfg in CONFIGS {
        out.push(base.join(cfg));
    }
}

/// Returns candidate directories in precedence order, plus notes about skipped locations.
/// Implicit checkout discovery requires the expected checkout marker
/// (`<repo_root>/include/serval/serval_c.h`); an explicit directory is the only candidate.
pub fn candidate_dirs(
    repo_root: &Path,
    t: &TargetInfo,
    explicit: Option<&Path>,
) -> (Vec<PathBuf>, Vec<String>) {
    if let Some(d) = explicit {
        return (vec![d.to_path_buf()], Vec::new());
    }
    let mut dirs = Vec::new();
    let mut notes = Vec::new();
    let marker = repo_root.join("include").join("serval").join("serval_c.h");
    if !marker.is_file() {
        notes.push(format!(
            "`{}` is not a Serval checkout (missing `{}`), so implicit checkout discovery was skipped; set SERVAL_LIB_DIR.",
            repo_root.display(),
            marker.display()
        ));
        return (dirs, notes);
    }
    if !t.triple.is_empty() {
        push_with_configs(
            repo_root.join(format!("build-verify-{}", t.triple)),
            &mut dirs,
        );
        push_with_configs(repo_root.join(format!("build-{}", t.triple)), &mut dirs);
    }
    if t.is_cross() {
        notes.push(format!(
            "Cross-compiling for `{}` on `{}`: unqualified `build-verify/` and `build/` are host artifacts and were not considered (use SERVAL_LIB_DIR or build-{}/).",
            t.triple, t.host, t.triple
        ));
    } else {
        // Checkout precedence frozen across all bindings: build-verify/ before build/.
        push_with_configs(repo_root.join("build-verify"), &mut dirs);
        push_with_configs(repo_root.join("build"), &mut dirs);
    }
    (dirs, notes)
}

/// `Some(path)` if `dir/name` is a regular file (following symlinks); `Err` for a dangling
/// symlink or a non-file entry with that name.
fn present(dir: &Path, name: &str) -> Result<Option<PathBuf>, String> {
    let p = dir.join(name);
    match std::fs::symlink_metadata(&p) {
        Err(_) => Ok(None),
        Ok(_) if p.is_file() => Ok(Some(p)),
        Ok(m) if m.file_type().is_symlink() => Err(format!("`{name}` is a dangling symlink")),
        Ok(_) => Err(format!("`{name}` is not a regular file")),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkMode {
    Dynamic,
    Static,
}

#[derive(Debug, Clone)]
pub struct Selection {
    pub mode: LinkMode,
    /// Regular files whose modification must re-run the build script.
    pub watched: Vec<PathBuf>,
    pub warnings: Vec<String>,
}

/// Filename-based selection for one directory: the shared link library if present, else the
/// complete static pair. Binary validity is left to the linker / loader.
pub fn inspect_dir(
    dir: &Path,
    t: &TargetInfo,
    names: &LibNames,
    force_static: bool,
) -> Result<Option<Selection>, String> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let mut reasons = Vec::new();
    if !force_static {
        for n in names.dynamic_link_files(t) {
            match present(dir, &n) {
                Ok(Some(p)) => {
                    return Ok(Some(Selection {
                        mode: LinkMode::Dynamic,
                        watched: vec![p],
                        warnings: Vec::new(),
                    }))
                }
                Ok(None) => {}
                Err(e) => reasons.push(format!("shared: {e}")),
            }
        }
    }
    let statics = match &names.statics {
        Ok(s) => s,
        Err(e) => {
            reasons.push(format!("static: {e}"));
            return Err(reasons.join("; "));
        }
    };
    let wname = LibNames::static_file(t, &statics.0);
    let cname = LibNames::static_file(t, &statics.1);
    let pair = match (present(dir, &wname), present(dir, &cname)) {
        (Ok(Some(w)), Ok(Some(c))) => Ok(Some((w, c))),
        (Ok(None), Ok(None)) => Ok(None),
        (Ok(Some(_)), Ok(None)) => Err(format!("found `{wname}` but missing `{cname}`")),
        (Ok(None), Ok(Some(_))) => Err(format!("found `{cname}` but missing `{wname}`")),
        (Err(e), _) | (_, Err(e)) => Err(e),
    };
    match pair {
        Ok(Some((w, c))) => Ok(Some(Selection {
            mode: LinkMode::Static,
            watched: vec![w, c],
            warnings: reasons
                .into_iter()
                .map(|r| {
                    format!(
                        "Serval: ignoring unusable shared library entry in `{}` ({r}); using static archives instead.",
                        dir.display()
                    )
                })
                .collect(),
        })),
        Ok(None) if reasons.is_empty() => Ok(None),
        Ok(None) => Err(reasons.join("; ")),
        Err(e) => {
            reasons.push(format!("static: {e}"));
            Err(reasons.join("; "))
        }
    }
}

/// Inspects `candidates` in order and returns the first directory with an artifact set, or every
/// per-directory diagnostic when none qualifies.
pub fn discover(
    candidates: &[PathBuf],
    t: &TargetInfo,
    names: &LibNames,
    force_static: bool,
) -> Result<(PathBuf, Selection), Vec<String>> {
    let mut diagnostics = Vec::new();
    for dir in candidates {
        match inspect_dir(dir, t, names, force_static) {
            Ok(Some(sel)) => return Ok((dir.clone(), sel)),
            Ok(None) => diagnostics.push(format!(
                "  - {} ({})",
                dir.display(),
                if dir.is_dir() {
                    "no Serval artifacts"
                } else {
                    "does not exist"
                }
            )),
            Err(e) => diagnostics.push(format!("  - {} ({e})", dir.display())),
        }
    }
    Err(diagnostics)
}

// ============================================================================================
// Static runtime dependency planning
// ============================================================================================

/// Splits sidecar text into items (one per line; blank lines and `#` comments ignored).
pub fn sidecar_items(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(ToString::to_string)
        .collect()
}

/// Kind of an exact library file listed in the sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileClass {
    /// Static archive (`.a`).
    StaticArchive,
    /// ELF shared object (`.so`, `.so.N...`).
    SharedObject,
    /// Mach-O dylib (`.dylib`).
    Dylib,
    /// Apple text-based stub (`.tbd`).
    TextStub,
    /// MinGW import library (`.dll.a`).
    ImportLib,
    /// COFF library (`.lib`, static or import; MSVC and MinGW).
    CoffLib,
}

/// Classifies a library file name (longest suffix first). Returns `(class, stem)` where `stem`
/// is the name without directory and suffix.
pub fn classify_lib_file(file_name: &str, t: &TargetInfo) -> Option<(FileClass, String)> {
    if t.is_msvc() {
        return strip_suffix_ci(file_name, ".lib").map(|s| (FileClass::CoffLib, s.to_string()));
    }
    let mut table = vec![
        (".dll.a", FileClass::ImportLib),
        (".dylib", FileClass::Dylib),
        (".tbd", FileClass::TextStub),
        (".a", FileClass::StaticArchive),
        (".so", FileClass::SharedObject),
    ];
    if t.is_windows_gnu() {
        table.push((".lib", FileClass::CoffLib));
    }
    for (suffix, class) in table {
        if let Some(stem) = strip_suffix_ci(file_name, suffix) {
            return Some((class, stem.to_string()));
        }
    }
    // Versioned ELF shared object: `<stem>.so.<digits>[.<digits>...]`.
    let idx = file_name.rfind(".so.")?;
    let ver = &file_name[idx + 4..];
    let numeric = idx > 0
        && !ver.is_empty()
        && ver
            .split('.')
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()));
    numeric.then(|| (FileClass::SharedObject, file_name[..idx].to_string()))
}

/// Strips trailing numeric version components (`c++.1` -> `c++`, `foo.1.2` -> `foo`).
fn strip_numeric_versions(mut stem: &str) -> &str {
    while let Some(dot) = stem.rfind('.') {
        let tail = &stem[dot + 1..];
        if dot == 0 || tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
            break;
        }
        stem = &stem[..dot];
    }
    stem
}

/// Primary C++ runtime library names per target (compared ASCII case-insensitively on MSVC).
fn is_cxx_runtime_name(name: &str, t: &TargetInfo) -> bool {
    if t.is_msvc() {
        let l = name.to_ascii_lowercase();
        return matches!(l.as_str(), "msvcprt" | "msvcprtd" | "libcpmt" | "libcpmtd");
    }
    matches!(name, "stdc++" | "c++")
        || (t.is_android() && matches!(name, "c++_shared" | "c++_static"))
}

/// Returns `true` if a sidecar item names the target's primary C++ runtime (as `-l<n>`, a bare
/// name, or an exact library file path / file name, with optional `lib` prefix on non-MSVC
/// targets and optional numeric versions such as Apple `libc++.1.tbd`). Decided purely from the
/// spelling, before any existence check.
pub fn is_cxx_runtime_item(item: &str, t: &TargetInfo) -> bool {
    if let Some(n) = item.strip_prefix("-l") {
        return is_cxx_runtime_name(normalize_lib_name(n, t), t);
    }
    if item.starts_with('-') {
        return false;
    }
    let base = item.rsplit(['/', '\\']).next().unwrap_or(item);
    let classified = classify_lib_file(base, t);
    let file_like = item.contains(['/', '\\']) || (classified.is_some() && !t.is_msvc());
    if !file_like {
        return is_cxx_runtime_name(normalize_lib_name(item, t), t);
    }
    let Some((_, stem)) = classified else {
        return false;
    };
    let mut candidates = vec![stem.as_str()];
    if !t.is_msvc() {
        if let Some(s) = stem.strip_prefix("lib") {
            candidates.push(s);
        }
    }
    candidates
        .into_iter()
        .any(|c| is_cxx_runtime_name(c, t) || is_cxx_runtime_name(strip_numeric_versions(c), t))
}

/// One step of the static dependency link plan (kept in sidecar order, repetitions preserved).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanItem {
    /// Native library search directory.
    SearchNative(PathBuf),
    /// Apple framework search directory.
    SearchFramework(PathBuf),
    /// Library by name (`-l<name>`), including wrapper/core rescans.
    Lib(String),
    /// Apple framework.
    Framework(String),
    /// Exact library file (resolved path).
    File(PathBuf, FileClass),
}

fn resolve_item_path(item: &str, origin: &Path) -> PathBuf {
    let p = PathBuf::from(item);
    if p.is_absolute() {
        p
    } else {
        origin.parent().unwrap_or(Path::new(".")).join(p)
    }
}

/// Plans the ordered static-mode link items from sidecar items (repetitions preserved).
///
/// The first two items must name the selected wrapper and core archives (CMake writes them
/// first), proving the sidecar describes the selected configuration.
pub fn plan_sidecar(
    items: &[String],
    origin: &Path,
    t: &TargetInfo,
    wrapper: &str,
    core: &str,
    cxx_override: Option<&str>,
) -> Result<Vec<PlanItem>, String> {
    let o = origin.display();
    let same = |a: &str, b: &str| {
        if t.is_msvc() {
            a.eq_ignore_ascii_case(b)
        } else {
            a == b
        }
    };
    let head: Vec<&str> = items
        .iter()
        .take(2)
        .map(|s| normalize_lib_name(s, t))
        .collect();
    if head.len() != 2 || !same(head[0], wrapper) || !same(head[1], core) {
        return Err(format!(
            "Static dependency sidecar `{o}` does not describe the selected archives: expected its first entries to be `{wrapper}` and `{core}` (base names), found {head:?}. Rebuild with CMake or point SERVAL_STATIC_DEPS_FILE at the matching configuration's sidecar."
        ));
    }
    let mut out = Vec::new();
    let mut runtime_done = false;
    let mut it = items[2..].iter();
    while let Some(item) = it.next() {
        if has_control(item) {
            return Err(format!(
                "Static dependency sidecar `{o}` contains a control character."
            ));
        }
        if let Some(ov) = cxx_override {
            if is_cxx_runtime_item(item, t) {
                if !runtime_done {
                    out.push(PlanItem::Lib(ov.to_string()));
                    runtime_done = true;
                }
                continue;
            }
        }
        if item == "-pthread" {
            if !t.is_apple() && !t.is_msvc() && !t.is_android() {
                out.push(PlanItem::Lib("pthread".into()));
            }
            continue;
        }
        // `-framework X` as one CMake list item, or as two consecutive items.
        if let Some(rest) = item.strip_prefix("-framework") {
            let fw = if rest.is_empty() {
                it.next().map(String::as_str)
            } else if rest.starts_with(char::is_whitespace) {
                Some(rest.trim())
            } else {
                None
            };
            match fw {
                Some(fw) if is_literal_lib_name(fw) => {
                    out.push(PlanItem::Framework(fw.to_string()));
                    continue;
                }
                Some(fw) => {
                    return Err(format!(
                        "Static dependency sidecar `{o}`: invalid framework name `{fw}`."
                    ))
                }
                None if rest.is_empty() => {
                    return Err(format!(
                        "Static dependency sidecar `{o}`: `-framework` without a name."
                    ))
                }
                None => {}
            }
        }
        if let Some(d) = item.strip_prefix("-L") {
            if d.is_empty() {
                return Err(format!(
                    "Static dependency sidecar `{o}`: `-L` without a directory."
                ));
            }
            out.push(PlanItem::SearchNative(resolve_item_path(d, origin)));
            continue;
        }
        if let Some(d) = item.strip_prefix("-F") {
            if d.is_empty() {
                return Err(format!(
                    "Static dependency sidecar `{o}`: `-F` without a directory."
                ));
            }
            out.push(PlanItem::SearchFramework(resolve_item_path(d, origin)));
            continue;
        }
        if let Some(n) = item.strip_prefix("-l") {
            let n = normalize_lib_name(n, t);
            if !is_literal_lib_name(n) {
                return Err(format!(
                    "Static dependency sidecar `{o}` lists the invalid library `{item}`."
                ));
            }
            runtime_done |= is_cxx_runtime_name(n, t);
            out.push(PlanItem::Lib(n.to_string()));
            continue;
        }
        if item.starts_with('-') {
            return Err(format!(
                "Static dependency sidecar `{o}` lists the linker flag `{item}`, which has no transitive Cargo representation; provide an equivalent through SERVAL_EXTRA_LIBS / SERVAL_CXX_STDLIB with an edited sidecar (SERVAL_STATIC_DEPS_FILE)."
            ));
        }
        let file_like = item.contains(['/', '\\'])
            || Path::new(item).is_absolute()
            || (!t.is_msvc() && classify_lib_file(item, t).is_some());
        if file_like {
            let p = resolve_item_path(item, origin);
            let base = p.file_name().and_then(|b| b.to_str()).unwrap_or_default();
            let Some((class, _)) = classify_lib_file(base, t) else {
                return Err(format!(
                    "Static dependency sidecar `{o}` lists `{item}`, which is not a recognized library file for `{}`.",
                    t.describe()
                ));
            };
            if !p.is_file() {
                return Err(format!(
                    "Static dependency sidecar `{o}` lists `{item}`, which does not exist."
                ));
            }
            runtime_done |= is_cxx_runtime_item(item, t);
            out.push(PlanItem::File(p, class));
            continue;
        }
        let n = normalize_lib_name(item, t);
        if !is_literal_lib_name(n) {
            return Err(format!(
                "Static dependency sidecar `{o}` lists the invalid library name `{item}`."
            ));
        }
        runtime_done |= is_cxx_runtime_name(n, t);
        out.push(PlanItem::Lib(n.to_string()));
    }
    if let (Some(ov), false) = (cxx_override, runtime_done) {
        out.push(PlanItem::Lib(ov.to_string()));
    }
    Ok(out)
}

/// Targets whose linker reads GNU linker scripts (GNU ld / ELF lld on ELF Unix, BSD, Android; GNU
/// ld MinGW): the dependency tail is linked through one generated GNU linker script so order,
/// repetitions (cyclic archive rescans), and exact file identities are preserved verbatim across
/// the rlib boundary. Excluded (native directives instead): Apple ld64, MSVC link.exe, LLVM MinGW
/// (`*-gnullvm`, LLD/COFF), and WebAssembly (`wasm-ld`) -- all LLD-style or order-independent.
pub fn uses_gnu_link_script(t: &TargetInfo) -> bool {
    let wasm = t.triple.starts_with("wasm") || t.family == "wasm";
    // Positive allowlist of ELF operating systems whose default linkers read GNU scripts (AIX's
    // XCOFF linker, Apple, Windows and Wasm are not on it).
    let elf_os = matches!(
        t.os.as_str(),
        "linux"
            | "android"
            | "freebsd"
            | "netbsd"
            | "openbsd"
            | "dragonfly"
            | "illumos"
            | "solaris"
            | "fuchsia"
            | "haiku"
            | "redox"
            | "hurd"
            | "nto"
    );
    let gnu_mingw = t.is_windows_gnu() && !t.triple.ends_with("gnullvm");
    (elf_os && !wasm) || gnu_mingw
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A generated GNU linker script for the dependency tail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GnuLinkScript {
    /// Script text: `INPUT(...)` with items in exact sidecar order.
    pub text: String,
    /// Script file name (unique per content) and the `rustc-link-lib` value that loads it.
    pub file_name: String,
    pub link_value: String,
}

/// Builds the GNU linker script for `plan`, or `None` if the plan has no link inputs.
///
/// `own_archives` maps the wrapper/core base names to their selected archive paths: rescans are
/// emitted as those exact archives (never `-l<name>`, which could bind a sibling shared library).
/// Search directories are returned separately and must be emitted regardless of the script.
pub fn gnu_link_script(
    plan: &[PlanItem],
    t: &TargetInfo,
    own_archives: &[(&str, &Path)],
) -> Result<(Vec<PathBuf>, Option<GnuLinkScript>), String> {
    let quote = |p: &Path| -> Result<String, String> {
        let s = p
            .to_str()
            .ok_or_else(|| format!("Path `{}` is not valid UTF-8.", p.display()))?;
        if s.contains('"') || has_control(s) {
            return Err(format!(
                "Library path {s:?} cannot be quoted in a GNU linker script."
            ));
        }
        Ok(format!("\"{s}\""))
    };
    let mut search_dirs = Vec::new();
    let mut inputs = Vec::new();
    for item in plan {
        match item {
            PlanItem::SearchNative(d) => search_dirs.push(d.clone()),
            PlanItem::Lib(n) => match own_archives.iter().find(|(name, _)| name == n) {
                Some((_, path)) => inputs.push(quote(path)?),
                None => inputs.push(format!("-l{n}")),
            },
            PlanItem::File(p, _) => inputs.push(quote(p)?),
            PlanItem::Framework(_) | PlanItem::SearchFramework(_) => {
                return Err(format!(
                    "Apple frameworks in the static dependency sidecar are not valid for `{}`.",
                    t.describe()
                ));
            }
        }
    }
    if inputs.is_empty() {
        return Ok((search_dirs, None));
    }
    let text = format!(
        "/* Generated by serval build.rs: static dependency tail in exact sidecar order. */\nINPUT({})\n",
        inputs.join(" ")
    );
    let stem = format!("servaldeps_{:016x}", fnv1a64(text.as_bytes()));
    // `.a` name + unspecified link kind: rustc keeps its own static/dynamic lookup mode (static
    // for `+crt-static` / static-PIE executables, dynamic otherwise), and GNU ld / ELF lld accept
    // a GNU linker script wherever a library is found, so `-l` entries inside the script resolve
    // exactly as they would on the command line.
    Ok((
        search_dirs,
        Some(GnuLinkScript {
            text,
            file_name: format!("lib{stem}.a"),
            link_value: stem,
        }),
    ))
}

/// Items to emit as native directives on non-GNU-script targets, in plan order: wrapper/core
/// rescans are dropped, and each repeated library name keeps only its FIRST occurrence (Rust 1.75
/// moves a repeated `rustc-link-lib` to its last occurrence, `A B A` -> `B A`, which would flip
/// first-provider order; repetitions are unnecessary on these order-independent linkers).
pub fn native_directive_items<'a>(plan: &'a [PlanItem], own_names: &[&str]) -> Vec<&'a PlanItem> {
    let mut seen: Vec<&str> = Vec::new();
    let mut out = Vec::new();
    for item in plan {
        if let PlanItem::Lib(n) = item {
            if own_names.contains(&n.as_str()) || seen.contains(&n.as_str()) {
                continue;
            }
            seen.push(n.as_str());
        }
        out.push(item);
    }
    out
}

/// Non-script targets (Apple ld64, MSVC link.exe, LLD-based MinGW `*-gnullvm`, `wasm-ld`):
/// archives are resolved order-independently, so wrapper/core rescans are dropped and exact files
/// are staged under unique names in a private directory searched first. Returns
/// `(staged_file_name, rustc_link_lib_value)`.
pub fn staged_name(
    idx: usize,
    src: &Path,
    class: FileClass,
    t: &TargetInfo,
) -> Result<(String, String), String> {
    let u = format!(
        "servaldep{idx}_{:08x}",
        fnv1a64(src.to_string_lossy().as_bytes()) as u32
    );
    match class {
        FileClass::CoffLib if t.is_windows() => Ok((format!("{u}.lib"), u)),
        FileClass::ImportLib if t.is_windows() => {
            Ok((format!("lib{u}.dll.a"), format!("dylib={u}")))
        }
        FileClass::StaticArchive if !t.is_msvc() => {
            Ok((format!("lib{u}.a"), format!("static:-bundle={u}")))
        }
        FileClass::Dylib if t.is_apple() => Ok((format!("lib{u}.dylib"), format!("dylib={u}"))),
        FileClass::TextStub if t.is_apple() => Ok((format!("lib{u}.tbd"), format!("dylib={u}"))),
        _ => Err(format!(
            "Library file `{}` ({class:?}) is not linkable on `{}`.",
            src.display(),
            t.describe()
        )),
    }
}

/// Target-aware runtime libraries when no sidecar exists.
pub fn plan_fallback_libs(
    t: &TargetInfo,
    cxx_override: Option<&str>,
) -> Result<Vec<String>, String> {
    let with = |default: &str, rest: &[&str]| -> Vec<String> {
        std::iter::once(cxx_override.unwrap_or(default))
            .chain(rest.iter().copied())
            .map(ToString::to_string)
            .collect()
    };
    if t.is_msvc() {
        return Ok(cxx_override
            .map(|o| vec![o.to_string()])
            .unwrap_or_default());
    }
    if t.is_apple() {
        return Ok(with("c++", &[]));
    }
    if t.is_windows_gnu() {
        return Ok(with("stdc++", &["m"]));
    }
    match t.os.as_str() {
        "linux" => Ok(with("stdc++", &["pthread", "m"])),
        "freebsd" | "netbsd" | "openbsd" | "dragonfly" => Ok(with("c++", &["pthread", "m"])),
        _ => match cxx_override {
            Some(o) => Ok(vec![o.to_string()]),
            None => Err(format!(
                "No static runtime dependency metadata for target `{}`: build libserval with CMake (which writes `<static-base>_static_deps.txt`), set SERVAL_STATIC_DEPS_FILE, or set SERVAL_CXX_STDLIB (plus SERVAL_EXTRA_LIBS).",
                t.describe()
            )),
        },
    }
}

/// Plans rpath linker arguments for a dynamic build: `Ok(args)` or `Err(warning)` when the path
/// cannot be encoded in the target's rpath format.
pub fn plan_rpath_args(t: &TargetInfo, lib_dir: &str) -> Result<Vec<String>, String> {
    if t.family != "unix" {
        return Ok(Vec::new());
    }
    if !t.is_apple() && (lib_dir.contains(':') || lib_dir.contains('$')) {
        return Err(format!(
            "Serval library path `{lib_dir}` contains `:` or `$`, which an ELF rpath cannot encode literally; omitting rpath. Use a symlink/alias path without those characters (it is used verbatim) or install libserval into a system library directory."
        ));
    }
    // Separate operands keep commas intact (no `-Wl,` splitting); assumes a cc-style linker
    // driver (rustc's default on Unix targets).
    Ok(vec![
        "-Xlinker".into(),
        "-rpath".into(),
        "-Xlinker".into(),
        lib_dir.to_string(),
    ])
}
