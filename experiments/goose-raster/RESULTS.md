# Goose vs Rust on the Dream glyph coverage kernel

Kernel: `rasterize_compiled` in `src/bedframe/font/lazy_raster.rs` (signed-area
accumulation, then prefix sum into 8-bit coverage). Input: every printable
ASCII glyph of `assets/fonts/Roboto-Regular.ttf` at 12, 16, 24 and 48 px
(95 glyphs x 4 sizes = 380 jobs, 4538 line segments, 95,860 output bytes,
48,891 of them nonzero). Sub-pixel `shift_x` is cycled through 0, 0.25, 0.5,
0.75 so the path the text layout uses is exercised.

## Verdict

Goose computes the same bits, but it is slower here. In the default build it
runs 1.5x slower than Dream's own allocating Rust code and 1.7x slower than the
same Rust arithmetic with caller-owned buffers. Two causes account for part of
the gap, and I measured each (see "Diagnosis"). The rest is generated-code
quality that I did not chase further.

Not worth wiring into Dream's build for this kernel. The FFI boundary is cheap
(about 25 ns per call), and the bit-exact port works, but the Goose route adds
about 1.6 s to each incremental build on Windows, and the speed is the wrong
way round.

Separately from Goose, the experiment shows that Dream's per-glyph `Vec`
allocations cost about 13-15% (variant (a) vs (a')). Reusing scratch and output
buffers is worth doing regardless of language.

## Method

* Inputs are built at run time with ttf-parser 0.20 from the font file, using a
  verbatim copy of `GeometryBuilder` (`src/original.rs`). Nothing is dumped.
* `src/original.rs` is `lazy_raster.rs` from the start of the file through the
  end of `rasterize_compiled`, copied verbatim (unused imports dropped, items the
  harness needs made `pub`). It is the reference for every comparison. It is
  the working-tree version of the file at the time of the run, which includes an
  uncommitted `shift_x` parameter on `rasterize_compiled` (one `+=` in the bounds
  setup; the kernel loops are the same as in git HEAD).
* Variants:
  * **(a)** Rust, original code path: allocates `acc` and `out` per call.
  * **(a')** Rust, same arithmetic over caller-owned buffers (`rasterize_into`).
    This is the apples-to-apples Rust baseline for Goose.
  * **(b)** Goose via FFI, one call per glyph (`gr_glyph`).
  * **(c)** Goose via FFI, one call for all 380 jobs (`gr_batch`).
* Goose kernel: `goose/raster.goose`, same operations in the same order as the
  Rust. Buffers are caller-owned and nothing allocates. Goose's `as i64` and
  `as u8` are used where Rust uses `as`; all indices are in range.
* Timing: release profile with fat LTO and codegen-units = 1. Each variant does
  2000 passes over the 380 jobs. Reported time is the median of 7 runs, per
  glyph (median run time / 760,000 calls), with min and max across the 7 runs.
  The bench runs one warm-up pass before timing.
* Machine: Windows 11, Rust 1.100.0 (MSVC), MSVC 19.44 (Build Tools), Goose
  v2026.6 (`goose toolchain` picked the Build Tools `cl.exe`).

## Correctness

| Check | Result |
|---|---|
| (a') Rust caller-buffer port vs verbatim kernel | 0 mismatched jobs, 0 differing bytes |
| (b) Goose per glyph vs verbatim kernel | 0 mismatched jobs, 0 differing bytes, 0 dims mismatches |
| (c) Goose batch vs verbatim kernel | 0 mismatched jobs, 0 differing bytes, 0 dims mismatches |
| **Total mismatched jobs (Rust port, Goose per glyph, Goose batch)** | **0** |
| Negative control: `shift_x` perturbed by 0.125 | 377 of 380 jobs differ (must be > 0) |
| Reference is not trivial | 48,891 of 95,860 bytes nonzero |
| Goose float-only `sub_nudge` domain (see below) | 0 violations |

Float differences: none observed. Every output byte and every dimension agrees
bit for bit across all 380 jobs, so no FMA contraction or other float
difference showed up on this input.

## Results

Default build (`cargo build --release --bin bench`), two full runs.
Times are ns per glyph (median of 7 runs, each run 2000 passes x 380 jobs).

| Variant | Run 1 ns/glyph | Run 2 ns/glyph | Run 2 min..max | vs (a), run 2 | vs (a'), run 2 |
|---|---:|---:|---|---:|---:|
| (a) Rust, original (allocating) | 1356.5 | 1347.3 | 1334.1..1361.2 | 1.00x | 0.89x |
| (a') Rust, caller buffers | 1181.7 | 1195.3 | 1192.1..1224.6 | 1.13x | 1.00x |
| (b) Goose, one FFI call per glyph | 2001.0 | 2032.4 | 2001.0..2544.1 | 0.66x | 0.59x |
| (c) Goose, one batched FFI call | 1973.8 | 2009.0 | 1984.9..2057.5 | 0.67x | 0.59x |

Run-to-run spread is about 1-2% for the Rust and Goose medians; run 2's (b)
maximum is one outlier run.

Ratios per run: Goose per glyph (b) vs Rust original (a) is 1.48x (run 1) and
1.51x (run 2). Goose per glyph (b) vs Rust caller buffers (a') is 1.69x (run 1)
and 1.70x (run 2).

FFI cost: (b) minus (c) is 27 ns per glyph (run 1) and 23 ns per glyph (run 2),
so the per-call boundary (slice structs, `Dims` out-pointer, the call) is about
25 ns. Batching saves about 1%.

### Diagnosis (single runs, same harness and checks, bit-exact in all three)

These are diagnostic builds, not the headline. They are selected with the
environment variables read by `build.rs`.

| Build | (a) ns/glyph | (a') ns/glyph | (b) ns/glyph | (c) ns/glyph | (b) vs (a') |
|---|---:|---:|---:|---:|---:|
| default | 1356.5 / 1347.3 | 1181.7 / 1195.3 | 2001.0 / 2032.4 | 1973.8 / 2009.0 | 1.69x / 1.70x |
| `GOOSE_PATCH_MATH=1` | 1395.5 | 1209.2 | 1656.9 | 1657.4 | 1.37x |
| `GOOSE_PATCH_MATH=1 GOOSE_PATCH_CAST=1` | 1378.4 | 1180.1 | 1497.1 | 1490.5 | 1.27x |

* **libm calls.** The generated C redeclares `truncf`, `copysignf`, `ceilf` and
  `floorf` without the UCRT's `dllimport`. MSVC reports `warning C4273:
  inconsistent dll linkage` and emits direct calls to the CRT (22 call sites in
  the kernel: `call truncf`, `call copysignf`). `GOOSE_PATCH_MATH=1` replaces
  those two calls with exact inline equivalents. This accounts for about 17% of
  the Goose per-glyph time (2001 to 1657).
* **Float to int casts.** Goose's `as i64` widens to `double` and range-checks
  each time (`gs_f2iwrap`). `GOOSE_PATCH_CAST=1` replaces it with a plain C
  cast. This accounts for another 10% (1657 to 1497). Every index in this kernel
  is in range, so the patch is safe for this input, and the bit-exact check
  confirms it.
* **Remaining gap (about 27% after both patches).** Not attributed. Likely
  candidates are the generated loop and bounds-check code and the per-iteration
  struct copies; I did not inspect the assembly further.

## Compile times and iteration cost

All measured on this machine, three runs each unless noted.

| Step | Time |
|---|---:|
| `goose check goose/raster.goose` | 24-38 ms (median ~25 ms) |
| `goose -O2 -o raster.c --standalone --header raster.h goose/raster.goose` | 28-38 ms |
| `goose run goose/probe/probe.goose` (in-process backend: compile the whole kernel, run a one-call probe) | 31-41 ms |
| `cl /O2 /MD /c raster.c` (MSVC, the 291 KB standalone C with the Goose runtime) | 1513-1564 ms |
| `goose build --shared` (DLL, including the cl step), one run | 396 ms |
| Incremental `cargo build --release --bin bench` after touching `src/lib.rs` (Rust kernel) | 3244-3266 ms |
| Incremental `cargo build --release --bin bench` after touching `goose/raster.goose` (goose + cl + lib + relink) | 4909-4919 ms |
| No-op `cargo build --release --bin bench` | 40-51 ms |

Iteration argument: editing the Goose kernel and rebuilding through the Rust
build costs about 1.6 s more than editing the Rust kernel (4.9 s vs 3.3 s). The
extra time is almost entirely the MSVC compile of the generated C, which
includes the whole `--standalone` runtime each time. The Goose front end itself
is tens of milliseconds, and `goose run` is about 30 ms end to end. That is a
real advantage for trying out kernel logic, but the `goose run` backend is not
the optimized path, and I did not benchmark its throughput.

## Sizes

| Artifact | Size |
|---|---:|
| `bench.exe`, Goose linked statically, default | 330,240 bytes |
| `bench.exe`, `GOOSE_PATCH_MATH=1` | 330,752 bytes |
| `raster.lib` (static, MSVC, `/MD`) | 83,412 bytes |
| `raster.obj` | 76,309 bytes |
| `raster.c` (standalone, runtime included) | 291,235 bytes |
| `raster.h` | 2,854 bytes |
| `raster.dll` (`goose build --shared`) | 175,616 bytes |
| `raster.lib` import library for the DLL | 2,202 bytes |

No Rust-only `bench.exe` was built for size comparison, so there is no size
delta to report.

## Build integration (what it took)

* `build.rs` runs `goose -O2 --standalone --header OUT/raster.h -o OUT/raster.c
  goose/raster.goose`, then `cmd /C "call vcvars64.bat && cl /nologo /O2 /MD /c
  raster.c && lib ..."`, and links `raster.lib` as a static library. There is no
  `cc` crate. Paths are overridable with `GOOSE_EXE` and `GOOSE_VCVARS`.
* `/MD` matters. Without it, `cl` defaults to the static CRT and the link warns
  `LNK4098: defaultlib 'LIBCMT' conflicts`.
* `cmd /C` must receive the whole command as one raw string (`CommandExt::raw_arg`).
  Ordinary Rust argument quoting breaks the inner quotes. Git Bash also rewrites
  `/nologo`-style flags unless `MSYS2_ARG_CONV_EXCL='*'` is set, and `cmd.exe //c`
  with a batch file hung when run from Bash. Both are avoided by running
  `cmd /c` from PowerShell or the build script.
* `cl` needs the vcvars environment (for `stdint.h`, `INCLUDE` and `LIB`), not
  just `cl.exe` on the path.
* ABI: slices cross as 16-byte `{data, len}` structs passed by value, and `Dims&`
  as a pointer. The `repr(C)` Rust mirrors matched on the first try and are
  confirmed by the bit-exact results. Goose's packed struct layout matched the
  56-byte `Line` and 60-byte `Job` (checked by the results, not by a size
  assertion).
* The Goose runtime must be initialized once (`goose_init(argc, argv)`) before
  any export is called. Exports are not thread-safe. Both are fine for a bench.
* The DLL route works too (`goose build --shared --header ... goose/raster.goose`
  built `raster.dll` and an import library in 0.4 s). It is not benchmarked here.

## Pitfalls hit

1. `import math;` puts `trunc`, `copysign`, `ceil`, `floor` in scope
   unqualified; `math::trunc` is "unknown function". `abs` needs `import std;`.
2. `copysign(1.0, x)` is ambiguous between the f32 and f64 overloads because the
   literal adapts to both. Write `1.0 as f32`, or type the variable.
3. Goose has no float bit reinterpretation (`to_bits`/`from_bits`). The stdlib
   `binary` module gets a float's bytes only by appending to a growable buffer,
   which this no-heap kernel cannot use. `sub_nudge(v, n)` = `f32::from_bits(bits(v) - n).trunc()` was
   rewritten with floats only:
   * `n = 0`: `trunc(v)`.
   * `n = 1`, `v > 0` (the kernel's domain): `trunc(v) - 1` if `v` is an integer,
     otherwise `trunc(v)`. For a non-integer, the next float down keeps the same
     truncation. For a positive integer n <= 2^24, the next float down lies in
     (n-1, n] and truncates to n-1.
   * `is_negative_bits(x)` = `copysign(1.0, x) < 0`.
   The domain was checked on the real inputs (`nudge_domain_violations`: 0
   violations), and the outputs are bit-exact.
4. `as` from float to int in Goose is "truncate, then wrap into the target's
   width", which costs a `double` widening and a range check per cast (see the
   diagnosis above).
5. The generated C's libm redeclarations clash with the UCRT (C4273), and every
   `trunc` and `copysign` in the kernel becomes a real CRT call.
6. Goose's `export` wrapper for a slice of structs takes the slice by value. That
   works with a Rust `#[repr(C)]` struct of `{ptr, i64}`, but it is worth knowing
   when the layouts are checked.
7. A Dream file changed under the experiment: `src/bedframe/font/lazy_raster.rs`
   went from 832 to 843 lines during the session (an uncommitted `shift_x`
   change, not part of the session-start status). The copy in `src/original.rs`
   is the version the run used. Nothing in the Dream repo was modified.

## Reproduce

From `C:\Users\barus\Documents\projects\Dream\experiments\goose-raster`:

```powershell
# Verify and benchmark. build.rs runs goose and MSVC itself.
cargo build --release --bin bench
.\target\release\bench.exe

# Diagnostic variants (bit-exact checks still run)
$env:GOOSE_PATCH_MATH = '1'; cargo build --release --bin bench; .\target\release\bench.exe
$env:GOOSE_PATCH_CAST = '1'; cargo build --release --bin bench; .\target\release\bench.exe
Remove-Item Env:GOOSE_PATCH_MATH, Env:GOOSE_PATCH_CAST

# Goose standalone C, and compile it by hand
$goose = 'C:\Users\barus\Tools\goose\goose-v2026.6-windows-x64\goose.exe'
& $goose check goose\raster.goose
& $goose -O2 -o out\raster.c --standalone --header out\raster.h goose\raster.goose
cmd /c 'call "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cl /nologo /O2 /MD /c out\raster.c /Fo:out\raster.obj'

# Shared-library route
& $goose build --shared --header raster.h goose\raster.goose

# Goose iteration probe (in-process)
& $goose run goose\probe\probe.goose

# Incremental timings
(Get-Item src\lib.rs).LastWriteTime = Get-Date; cargo build --release --bin bench
(Get-Item goose\raster.goose).LastWriteTime = Get-Date; cargo build --release --bin bench
```

Note: the bench prints the verification block first (mismatch counts, negative
control, domain violations) and exits non-zero without timing if any mismatch
is found.

## Layout

* `src/original.rs`: verbatim `lazy_raster.rs` kernel, plus a `compile_glyph` harness helper.
* `src/lib.rs`: flat `repr(C)` types, the caller-buffer Rust port, the domain check, FFI.
* `src/bin/bench.rs`: verification and benchmark.
* `goose/raster.goose`: the Goose kernel and its two exports (`gr_glyph`, `gr_batch`).
* `goose/probe/probe.goose`: the kernel plus a `main` for the `goose run` timing.
* `build.rs`: Goose, then MSVC, then static link; `GOOSE_PATCH_MATH` and `GOOSE_PATCH_CAST` diagnostic switches.
* `Cargo.toml`: fat LTO, codegen-units = 1. ttf-parser 0.20 and fontdue 0.8 are harness-only dependencies.
