//! Verifies the Goose kernel against the verbatim Dream kernel (bit-exact),
//! then benchmarks four variants over every printable ASCII glyph at
//! 12, 16, 24 and 48 px.
//!
//!   (a) Rust, original code path: allocates scratch and output per call.
//!   (a') Rust, caller-owned buffers (same arithmetic as Goose).
//!   (b) Goose via FFI, one call per glyph.
//!   (c) Goose via FFI, one call for all 380 glyph-size jobs.

use std::hint::black_box;
use std::time::Instant;

use goose_raster::goose::{self, Job};
use goose_raster::original::{self, CompiledGlyph};
use goose_raster::{Dims, FlatLine, nudge_domain_violations, rasterize_into};
use ttf_parser::{Face, GlyphId};

const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/fonts/Roboto-Regular.ttf");
const PX_SIZES: [f32; 4] = [12.0, 16.0, 24.0, 48.0];
const PASSES: usize = 2000;
const RUNS: usize = 7;

struct GlyphData {
    orig: CompiledGlyph,
    v: Vec<FlatLine>,
    m: Vec<FlatLine>,
    bounds: [f32; 4],
    v_off: u32,
    m_off: u32,
}

#[derive(Clone, Copy)]
struct Spec {
    glyph: usize,
    scale: f32,
    shift_x: f32,
}

/// Sub-pixel bins, as text layout asks for them (`rasterize_shifted`).
const SHIFTS: [f32; 4] = [0.0, 0.25, 0.5, 0.75];

fn load() -> (Vec<GlyphData>, Vec<char>, f32, usize) {
    let bytes = std::fs::read(FONT).unwrap_or_else(|e| panic!("cannot read {FONT}: {e}"));
    let face = Face::parse(&bytes, 0).expect("parse font");
    let upem = f32::from(face.units_per_em().max(1));
    let mut glyphs = Vec::new();
    let mut chars = Vec::new();
    for code in 0x20u32..=0x7E {
        let ch = char::from_u32(code).unwrap();
        let gid = face.glyph_index(ch).unwrap_or(GlyphId(0));
        let orig = original::compile_glyph(&face, gid, upem);
        let v: Vec<FlatLine> = orig.v_lines.iter().map(FlatLine::from_original).collect();
        let m: Vec<FlatLine> = orig.m_lines.iter().map(FlatLine::from_original).collect();
        let bounds = [orig.bounds.xmin, orig.bounds.ymin, orig.bounds.width, orig.bounds.height];
        glyphs.push(GlyphData { orig, v, m, bounds, v_off: 0, m_off: 0 });
        chars.push(ch);
    }
    (glyphs, chars, upem, face.number_of_glyphs() as usize)
}

fn median_stats(mut f: impl FnMut() -> u64) -> (f64, f64, f64, u64) {
    let _ = f(); // warm-up
    let mut times = Vec::with_capacity(RUNS);
    let mut sink = 0u64;
    for _ in 0..RUNS {
        let t = Instant::now();
        sink = sink.wrapping_add(f());
        times.push(t.elapsed().as_nanos() as f64);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (times[RUNS / 2], times[0], times[RUNS - 1], sink)
}

fn main() {
    goose::init();
    let (mut glyphs, chars, upem, _) = load();
    let mut specs = Vec::new();
    for (gi, _) in chars.iter().enumerate() {
        for (si, &px) in PX_SIZES.iter().enumerate() {
            let shift_x = SHIFTS[(gi + si) % SHIFTS.len()];
            specs.push(Spec { glyph: gi, scale: px / upem, shift_x });
        }
    }
    let jobs_n = specs.len();
    let total_lines: usize = glyphs.iter().map(|g| g.v.len() + g.m.len()).sum();
    println!(
        "glyphs: {} printable ASCII, sizes {:?} px -> {} glyph-size jobs; upem {}; total lines {}",
        chars.len(),
        PX_SIZES,
        jobs_n,
        upem,
        total_lines
    );

    // Flat pools for the batched Goose call.
    let mut pool_v: Vec<FlatLine> = Vec::new();
    let mut pool_m: Vec<FlatLine> = Vec::new();
    for g in glyphs.iter_mut() {
        g.v_off = pool_v.len() as u32;
        g.m_off = pool_m.len() as u32;
        pool_v.extend_from_slice(&g.v);
        pool_m.extend_from_slice(&g.m);
    }

    // Reference: the verbatim Dream kernel (allocating).
    let reference: Vec<(Dims, Vec<u8>)> = specs
        .iter()
        .map(|s| {
            let (m, out) = original::rasterize_compiled(&glyphs[s.glyph].orig, s.scale, s.shift_x);
            let d = Dims { xmin: m.xmin, ymin: m.ymin, width: m.width as i32, height: m.height as i32 };
            (d, out)
        })
        .collect();
    let max_len = reference.iter().map(|(d, _)| (d.width * d.height) as usize).max().unwrap();
    let total_out: usize = reference.iter().map(|(d, _)| (d.width * d.height) as usize).sum();

    // Domain of the float-only sub_nudge.
    let domain_bad: usize = specs
        .iter()
        .map(|s| {
            let g = &glyphs[s.glyph];
            let [bx, by, bw, bh] = g.bounds;
            nudge_domain_violations(&g.v, &g.m, bx, by, bw, bh, s.scale, s.shift_x)
        })
        .sum();

    // ---- verification --------------------------------------------------
    let mut acc = vec![0.0f32; max_len + 3];
    let mut out = vec![0u8; max_len];

    let mut goose_mis = (0usize, 0usize);
    let mut batch_mis = (0usize, 0usize);
    let mut scratch_mis = (0usize, 0usize);
    let mut dims_mis_goose = 0usize;
    let mut dims_mis_batch = 0usize;

    // (a') Rust caller-buffer port.
    for (s, (rd, rb)) in specs.iter().zip(&reference) {
        let g = &glyphs[s.glyph];
        let [bx, by, bw, bh] = g.bounds;
        let d = rasterize_into(&g.v, &g.m, bx, by, bw, bh, s.scale, s.shift_x, &mut acc, &mut out);
        let len = (rd.width * rd.height) as usize;
        let bytes_diff = out[..len].iter().zip(rb).filter(|(a, b)| a != b).count();
        if d != *rd || bytes_diff > 0 {
            scratch_mis.0 += 1;
            scratch_mis.1 += bytes_diff;
        }
    }

    // (b) Goose per glyph.
    for (s, (rd, rb)) in specs.iter().zip(&reference) {
        let g = &glyphs[s.glyph];
        let [bx, by, bw, bh] = g.bounds;
        let d = goose::raster_glyph(&g.v, &g.m, bx, by, bw, bh, s.scale, s.shift_x, &mut acc, &mut out);
        let len = (rd.width * rd.height) as usize;
        let bytes_diff = out[..len].iter().zip(rb).filter(|(a, b)| a != b).count();
        if d != *rd {
            dims_mis_goose += 1;
        }
        if d != *rd || bytes_diff > 0 {
            goose_mis.0 += 1;
            goose_mis.1 += bytes_diff;
        }
    }

    // (c) Goose batch.
    let mut out_pool = vec![0u8; total_out];
    let mut jobs: Vec<Job> = Vec::with_capacity(jobs_n);
    let mut out_off = 0u32;
    let mut out_offs = Vec::with_capacity(jobs_n);
    for (s, (rd, _)) in specs.iter().zip(&reference) {
        let g = &glyphs[s.glyph];
        let [bx, by, bw, bh] = g.bounds;
        jobs.push(Job {
            bx,
            by,
            bw,
            bh,
            scale: s.scale,
            shift_x: s.shift_x,
            v_off: g.v_off,
            v_len: g.v.len() as u32,
            m_off: g.m_off,
            m_len: g.m.len() as u32,
            out_off,
            ..Job::default()
        });
        out_offs.push(out_off as usize);
        out_off += (rd.width * rd.height) as u32;
    }
    goose::raster_batch(&mut jobs, &pool_v, &pool_m, &mut acc, &mut out_pool);
    for (idx, (j, (rd, rb))) in jobs.iter().zip(&reference).enumerate() {
        let got = Dims { xmin: j.xmin, ymin: j.ymin, width: j.width, height: j.height };
        let len = (rd.width * rd.height) as usize;
        let o = out_offs[idx];
        let bytes_diff = out_pool[o..o + len].iter().zip(rb).filter(|(a, b)| a != b).count();
        if got != *rd {
            dims_mis_batch += 1;
        }
        if got != *rd || bytes_diff > 0 {
            batch_mis.0 += 1;
            batch_mis.1 += bytes_diff;
        }
    }

    // Sanity: the reference is not trivially zero, and a perturbed input must
    // fail the same comparison (negative control).
    let nonzero: usize = reference.iter().map(|(_, b)| b.iter().filter(|&&x| x != 0).count()).sum();
    let mut control_mis = 0usize;
    for (s, (rd, rb)) in specs.iter().zip(&reference) {
        let g = &glyphs[s.glyph];
        let [bx, by, bw, bh] = g.bounds;
        let shift = (s.shift_x + 0.125).fract();
        let d = goose::raster_glyph(&g.v, &g.m, bx, by, bw, bh, s.scale, shift, &mut acc, &mut out);
        let len = (rd.width * rd.height) as usize;
        if d != *rd || out[..len] != rb[..] {
            control_mis += 1;
        }
    }

    println!("\n== verification vs verbatim Dream kernel ({jobs_n} jobs, {total_out} output bytes) ==");
    println!("reference nonzero coverage bytes: {nonzero} of {total_out}");
    println!("negative control (shift_x perturbed by 0.125): {control_mis} of {jobs_n} jobs differ (must be > 0)");
    println!("nudge domain violations: {domain_bad}");
    println!("(a') Rust caller-buffer port: mismatched jobs {}, differing bytes {}", scratch_mis.0, scratch_mis.1);
    println!("(b)  Goose per glyph:         mismatched jobs {}, differing bytes {} (dims mismatches {})", goose_mis.0, goose_mis.1, dims_mis_goose);
    println!("(c)  Goose batch:             mismatched jobs {}, differing bytes {} (dims mismatches {})", batch_mis.0, batch_mis.1, dims_mis_batch);
    let total_mismatch = scratch_mis.0 + goose_mis.0 + batch_mis.0;
    println!("TOTAL MISMATCHED JOBS: {total_mismatch}");

    if total_mismatch > 0 || domain_bad > 0 {
        eprintln!("verification failed; not benchmarking");
        std::process::exit(1);
    }

    // ---- benchmark ---------------------------------------------------------
    let calls = (PASSES * jobs_n) as f64;
    let mut results: Vec<(&str, f64, f64, f64)> = Vec::new();

    let (med, lo, hi, _) = median_stats(|| {
        let mut sink = 0u64;
        for _ in 0..PASSES {
            for s in &specs {
                let (m, out) = original::rasterize_compiled(&glyphs[s.glyph].orig, s.scale, s.shift_x);
                sink = sink.wrapping_add(m.width as u64);
                black_box(out);
            }
        }
        sink
    });
    results.push(("(a) Rust, original (allocating)", med, lo, hi));

    let (med, lo, hi, _) = median_stats(|| {
        let mut sink = 0u64;
        for _ in 0..PASSES {
            for s in &specs {
                let g = &glyphs[s.glyph];
                let [bx, by, bw, bh] = g.bounds;
                let d = rasterize_into(&g.v, &g.m, bx, by, bw, bh, s.scale, s.shift_x, &mut acc, &mut out);
                sink = sink.wrapping_add(d.width as u64);
                black_box(&out);
            }
        }
        sink
    });
    results.push(("(a') Rust, caller buffers", med, lo, hi));

    let (med, lo, hi, _) = median_stats(|| {
        let mut sink = 0u64;
        for _ in 0..PASSES {
            for s in &specs {
                let g = &glyphs[s.glyph];
                let [bx, by, bw, bh] = g.bounds;
                let d = goose::raster_glyph(&g.v, &g.m, bx, by, bw, bh, s.scale, s.shift_x, &mut acc, &mut out);
                sink = sink.wrapping_add(d.width as u64);
                black_box(&out);
            }
        }
        sink
    });
    results.push(("(b) Goose, one FFI call per glyph", med, lo, hi));

    let (med, lo, hi, _) = median_stats(|| {
        let mut sink = 0u64;
        for _ in 0..PASSES {
            goose::raster_batch(&mut jobs, &pool_v, &pool_m, &mut acc, &mut out_pool);
            sink = sink.wrapping_add(jobs[0].width as u64);
            black_box(&out_pool);
        }
        sink
    });
    results.push(("(c) Goose, one batched FFI call", med, lo, hi));

    println!("\n== benchmark: {PASSES} passes x {jobs_n} glyph-size jobs, median of {RUNS} runs ==");
    println!("{:<38} {:>12} {:>12} {:>12} {:>14}", "variant", "ns/glyph", "min ns/g", "max ns/g", "median run ms");
    let base = results[0].1;
    for (name, med, lo, hi) in &results {
        println!(
            "{:<38} {:>12.1} {:>12.1} {:>12.1} {:>14.2}",
            name,
            med / calls,
            lo / calls,
            hi / calls,
            med / 1.0e6
        );
    }
    println!("\nspeedup vs (a): ");
    for (name, med, _, _) in &results {
        println!("  {:<38} {:.3}x", name, base / med);
    }
}
