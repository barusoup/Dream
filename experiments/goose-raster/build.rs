//! Builds the Goose kernel and links it into the bench.
//!
//! 1. `goose -O2 --standalone --header $OUT/raster.h -o $OUT/raster.c goose/raster.goose`
//!    emits C with the Goose runtime inside (no `main`).
//! 2. vcvars64 + `cl /O2 /MD /c` + `lib` make `raster.lib`, linked statically.
//!
//! Overrides: `GOOSE_EXE` (default: the installed goose.exe),
//! `GOOSE_VCVARS` (default: the Build Tools vcvars64.bat).
//!
//! `GOOSE_PATCH_MATH=1` is a diagnostic build, not the default. The generated C
//! redeclares `truncf`/`copysignf` without the UCRT's dllimport, and every
//! `trunc`/`copysign` in the kernel becomes a real CRT call. The patch swaps
//! those two calls for exact inline equivalents (see `INLINE_MATH`); the bench
//! still checks every output bit against the Rust reference.

use std::env;
use std::path::PathBuf;
use std::process::Command;

const DEFAULT_GOOSE: &str = r"C:\Users\barus\Tools\goose\goose-v2026.6-windows-x64\goose.exe";
const DEFAULT_VCVARS: &str = r"C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat";

/// Exact replacements for the CRT `truncf` and `copysignf` calls.
/// trunc: |x| >= 2^23, NaN and inf are already integral (returned as-is);
/// |x| < 1 gives a zero with x's sign; otherwise the int conversion is exact.
const INLINE_MATH: &str = "static inline float gs_trunc_inl(float x) {
    float ax = x < 0.0f ? -x : x;
    if (!(ax < 8388608.0f)) return x;
    if (ax < 1.0f) return x * 0.0f;
    return (float)(int)x;
}
static inline float gs_copysign_inl(float x, float y) {
    union { float f; unsigned int u; } a, b;
    a.f = x; b.f = y;
    a.u = (a.u & 0x7fffffffu) | (b.u & 0x80000000u);
    return a.f;
}
";

fn main() {
    println!("cargo:rerun-if-changed=goose/raster.goose");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=GOOSE_EXE");
    println!("cargo:rerun-if-env-changed=GOOSE_VCVARS");
    println!("cargo:rerun-if-env-changed=GOOSE_PATCH_MATH");
    println!("cargo:rerun-if-env-changed=GOOSE_PATCH_CAST");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        panic!("goose-raster is a Windows (MSVC) experiment");
    }

    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let goose = env::var("GOOSE_EXE").unwrap_or_else(|_| DEFAULT_GOOSE.to_string());
    let vcvars = env::var("GOOSE_VCVARS").unwrap_or_else(|_| DEFAULT_VCVARS.to_string());
    let h_file = out.join("raster.h");
    let mut c_file = out.join("raster.c");
    let obj = out.join("raster.obj");
    let lib = out.join("raster.lib");

    let status = Command::new(&goose)
        .args(["-O2", "--standalone", "--header"])
        .arg(&h_file)
        .arg("-o")
        .arg(&c_file)
        .arg("goose/raster.goose")
        .status()
        .unwrap_or_else(|e| panic!("cannot run goose at {goose}: {e}"));
    assert!(status.success(), "goose failed to compile goose/raster.goose");

    let patch_math = env::var("GOOSE_PATCH_MATH").is_ok_and(|v| v == "1");
    let patch_cast = env::var("GOOSE_PATCH_CAST").is_ok_and(|v| v == "1");
    if patch_math || patch_cast {
        let mut body = std::fs::read_to_string(&c_file).expect("read raster.c");
        let mut prefix = String::new();
        if patch_math {
            body = body
                .replace("gs_f32 truncf(gs_f32);", "")
                .replace("gs_f32 copysignf(gs_f32, gs_f32);", "")
                .replace("truncf(", "gs_trunc_inl(")
                .replace("copysignf(", "gs_copysign_inl(");
            prefix.push_str(INLINE_MATH);
        }
        if patch_cast {
            // Diagnostic only: `as i64` of an in-range float without the wrap check.
            // The harness's bit-exact comparison is what makes this admissible.
            body = body
                .replace("static int64_t gs_f2iwrap(double d) {", "static int64_t gs_f2iwrap_def(double d) {")
                .replace("gs_f2iwrap(", "gs_f2i_inl(");
            // Prepended before the includes, so spell the type out (long long is int64_t on MSVC).
            prefix.push_str("static inline long long gs_f2i_inl(double d) { return (long long)d; }\n");
        }
        c_file = out.join("raster_patched.c");
        std::fs::write(&c_file, format!("{prefix}{body}")).expect("write patched C");
    }

    // cmd needs the whole command as one raw string: Rust's quoting would
    // escape the inner quotes in a way cmd does not understand.
    use std::os::windows::process::CommandExt;
    let script = format!(
        "\"call \"{vcvars}\" >nul 2>&1 && cl /nologo /O2 /MD /c \"{c}\" /Fo\"{o}\" && lib /nologo /OUT:\"{l}\" \"{o}\"\"",
        c = c_file.display(),
        o = obj.display(),
        l = lib.display(),
    );
    let status = Command::new("cmd")
        .raw_arg("/C")
        .raw_arg(&script)
        .status()
        .expect("cannot run cmd.exe");
    assert!(status.success(), "MSVC failed to build the Goose C (check GOOSE_VCVARS)");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=raster");
}
