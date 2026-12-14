//! Goose vs Rust experiment on the Dream glyph coverage kernel.
//!
//! * [`original`]: `lazy_raster.rs` copied verbatim (the reference).
//! * this module: the same arithmetic over caller-owned buffers and flat,
//!   `repr(C)` inputs, so Rust and Goose see identical data and do identical
//!   work with no allocation.
//! * [`goose`]: FFI bindings to the Goose build of the same kernel.

pub mod original;

/// `Line` with the same field order and widths as the Goose `Line` struct.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FlatLine {
    pub coords: [f32; 4],
    pub nudge: [u32; 4],
    pub adj: [f32; 2],
    pub params: [f32; 4],
}

impl FlatLine {
    pub fn from_original(l: &original::Line) -> Self {
        Self { coords: l.coords, nudge: l.nudge, adj: l.adj, params: l.params }
    }
}

/// Glyph metrics returned by the kernel (the fields the harness compares).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Dims {
    pub xmin: i32,
    pub ymin: i32,
    pub width: i32,
    pub height: i32,
}

/// Largest value whose predecessor float still truncates to `value - 1`.
pub const NUDGE_DOMAIN_MAX: f32 = 16_777_216.0; // 2^24

/// `f32::from_bits(val.to_bits().wrapping_sub(nudge)).trunc()`.
#[inline(always)]
pub fn sub_nudge(val: f32, nudge: u32) -> f32 {
    f32::from_bits(val.to_bits().wrapping_sub(nudge)).trunc()
}

#[inline(always)]
fn fract_signed(x: f32) -> f32 {
    x - x.trunc()
}

#[inline(always)]
fn is_negative_bits(x: f32) -> bool {
    x.to_bits() >= 0x8000_0000
}

/// Bounds scaled to pixels, then the offsets, width, height and metrics.
/// Mirrors the top of `rasterize_compiled`.
#[inline(always)]
fn layout(bx: f32, by: f32, bw: f32, bh: f32, scale: f32, shift_x: f32) -> (Dims, f32, f32, usize, usize) {
    let mut xmin = bx * scale;
    xmin += shift_x;
    let ymin = by * scale;
    let width = bw * scale;
    let height = bh * scale;
    let mut offset_x = fract_signed(xmin);
    let mut offset_y = fract_signed(1.0 - fract_signed(height) - fract_signed(ymin));
    if is_negative_bits(offset_x) {
        offset_x += 1.0;
    }
    if is_negative_bits(offset_y) {
        offset_y += 1.0;
    }
    let w = (width + offset_x).ceil() as i32 as usize;
    let h = (height + offset_y).ceil() as i32 as usize;
    let dims = Dims {
        xmin: xmin.floor() as i32,
        ymin: ymin.floor() as i32,
        width: w as i32,
        height: h as i32,
    };
    (dims, offset_x, offset_y, w, h)
}

/// Signed-area accumulation: the `for line in ...` loops of the original.
#[inline(always)]
fn accumulate(
    v_lines: &[FlatLine],
    m_lines: &[FlatLine],
    scale: f32,
    offset_x: f32,
    offset_y: f32,
    width: usize,
    a: &mut [f32],
) {
    let w_f = width as f32;
    let inv_scale = 1.0 / scale;

    for line in v_lines {
        let x0 = line.coords[0] * scale + offset_x;
        let y0 = line.coords[1] * scale + offset_y;
        let x1 = line.coords[2] * scale + offset_x;
        let y1 = line.coords[3] * scale + offset_y;
        let start_x = sub_nudge(x0, line.nudge[0]);
        let start_y = sub_nudge(y0, line.nudge[1]);
        let end_x = sub_nudge(x1, line.nudge[2]);
        let end_y = sub_nudge(y1, line.nudge[3]);
        let mut target_y = start_y + line.adj[1];
        let sy = 1.0f32.copysign(y1 - y0);
        let mut y_prev = y0;
        let mut index = (start_x + start_y * w_f) as i32;
        let index_y_inc = w_f.copysign(sy) as i32;
        let mut dist = (start_y - end_y).abs() as i32;
        let mid_x = fract_signed(x0);
        while dist > 0 {
            dist -= 1;
            let h = y_prev - target_y;
            let m = h * mid_x;
            let idx = index as usize;
            a[idx] += h - m;
            a[idx + 1] += m;
            index += index_y_inc;
            y_prev = target_y;
            target_y += sy;
        }
        let h = y_prev - y1;
        let m = h * mid_x;
        let idx = (end_x + end_y * w_f) as i32 as usize;
        a[idx] += h - m;
        a[idx + 1] += m;
    }

    for line in m_lines {
        let x0 = line.coords[0] * scale + offset_x;
        let y0 = line.coords[1] * scale + offset_y;
        let x1 = line.coords[2] * scale + offset_x;
        let y1 = line.coords[3] * scale + offset_y;
        let start_x = sub_nudge(x0, line.nudge[0]);
        let start_y = sub_nudge(y0, line.nudge[1]);
        let end_x = sub_nudge(x1, line.nudge[2]);
        let end_y = sub_nudge(y1, line.nudge[3]);
        let tdx_raw = line.params[0] * inv_scale;
        let tdy_raw = line.params[1] * inv_scale;
        let dx = line.params[2] * scale;
        let dy = line.params[3] * scale;
        let mut target_x = start_x + line.adj[0];
        let mut target_y = start_y + line.adj[1];
        let sx = 1.0f32.copysign(tdx_raw);
        let sy = 1.0f32.copysign(tdy_raw);
        let mut tmx = tdx_raw * (target_x - x0);
        let mut tmy = tdy_raw * (target_y - y0);
        let tdx = tdx_raw.abs();
        let tdy = tdy_raw.abs();
        let mut x_prev = x0;
        let mut y_prev = y0;
        let mut index = (start_x + start_y * w_f) as i32;
        let index_x_inc = sx as i32;
        let index_y_inc = w_f.copysign(sy) as i32;
        let mut dist = ((start_x - end_x).abs() + (start_y - end_y).abs()) as i32;
        while dist > 0 {
            dist -= 1;
            let prev_index = index as usize;
            let (x_next, y_next) = if tmx < tmy {
                let yn = tmx * dy + y0;
                let xn = target_x;
                tmx += tdx;
                target_x += sx;
                index += index_x_inc;
                (xn, yn)
            } else {
                let yn = target_y;
                let xn = tmy * dx + x0;
                tmy += tdy;
                target_y += sy;
                index += index_y_inc;
                (xn, yn)
            };
            let h = y_prev - y_next;
            let mid_x = fract_signed((x_prev + x_next) * 0.5);
            let m = h * mid_x;
            a[prev_index] += h - m;
            a[prev_index + 1] += m;
            x_prev = x_next;
            y_prev = y_next;
        }
        let h = y_prev - y1;
        let mid_x = fract_signed((x_prev + x1) * 0.5);
        let m = h * mid_x;
        let idx = (end_x + end_y * w_f) as i32 as usize;
        a[idx] += h - m;
        a[idx + 1] += m;
    }
}

/// Prefix sum into coverage bytes: the tail of the original kernel.
#[inline(always)]
fn prefix(a: &[f32], out: &mut [u8]) {
    let mut acc = 0.0f32;
    for i in 0..out.len() {
        acc += a[i];
        out[i] = (acc.abs() * 255.9).clamp(0.0, 255.0) as u8;
    }
}

/// Rasterize into caller-owned buffers. `acc` needs `width*height + 3` floats
/// and `out` needs `width*height` bytes; nothing is allocated.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_into(
    v_lines: &[FlatLine],
    m_lines: &[FlatLine],
    bx: f32,
    by: f32,
    bw: f32,
    bh: f32,
    scale: f32,
    shift_x: f32,
    acc: &mut [f32],
    out: &mut [u8],
) -> Dims {
    let (dims, offset_x, offset_y, w, h) = layout(bx, by, bw, bh, scale, shift_x);
    let len = w * h;
    if len == 0 {
        return dims;
    }
    let a = &mut acc[..len + 3];
    a.fill(0.0);
    accumulate(v_lines, m_lines, scale, offset_x, offset_y, w, a);
    prefix(a, &mut out[..len]);
    dims
}

/// Number of nudged coordinates outside the domain where `sub_nudge` equals
/// the Goose float-only form (`nudge == 1` needs `0 < v <= 2^24`), plus any
/// nudge flag other than 0 or 1. Zero means the Goose kernel is exact here.
#[allow(clippy::too_many_arguments)]
pub fn nudge_domain_violations(
    v_lines: &[FlatLine],
    m_lines: &[FlatLine],
    bx: f32,
    by: f32,
    bw: f32,
    bh: f32,
    scale: f32,
    shift_x: f32,
) -> usize {
    let (_, offset_x, offset_y, _, _) = layout(bx, by, bw, bh, scale, shift_x);
    let mut bad = 0;
    for line in v_lines.iter().chain(m_lines) {
        let vals = [
            line.coords[0] * scale + offset_x,
            line.coords[1] * scale + offset_y,
            line.coords[2] * scale + offset_x,
            line.coords[3] * scale + offset_y,
        ];
        for k in 0..4 {
            match line.nudge[k] {
                0 => {}
                1 if vals[k] > 0.0 && vals[k] <= NUDGE_DOMAIN_MAX => {}
                _ => bad += 1,
            }
        }
    }
    bad
}

/// FFI to the Goose build. `build.rs` compiles `goose/raster.goose` into a
/// static library that defines these symbols.
pub mod goose {
    use super::{Dims, FlatLine};
    use std::ffi::c_char;

    /// Goose `T[:]` argument: `{ data, len }`.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct SliceIn<T> {
        pub data: *const T,
        pub len: i64,
    }

    /// Goose `T[:]` argument that the kernel writes.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct SliceOut<T> {
        pub data: *mut T,
        pub len: i64,
    }

    /// Goose `Job`: inputs first, then the outputs `gr_batch` fills in.
    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default)]
    pub struct Job {
        pub bx: f32,
        pub by: f32,
        pub bw: f32,
        pub bh: f32,
        pub scale: f32,
        pub shift_x: f32,
        pub v_off: u32,
        pub v_len: u32,
        pub m_off: u32,
        pub m_len: u32,
        pub out_off: u32,
        pub xmin: i32,
        pub ymin: i32,
        pub width: i32,
        pub height: i32,
    }

    unsafe extern "C" {
        fn goose_init(argc: i32, argv: *mut *mut c_char);
        fn gr_glyph(
            vl: SliceIn<FlatLine>,
            ml: SliceIn<FlatLine>,
            bx: f32,
            by: f32,
            bw: f32,
            bh: f32,
            scale: f32,
            shift_x: f32,
            acc: SliceOut<f32>,
            out: SliceOut<u8>,
            dims: *mut Dims,
        );
        fn gr_batch(
            jobs: SliceOut<Job>,
            vl: SliceIn<FlatLine>,
            ml: SliceIn<FlatLine>,
            acc: SliceOut<f32>,
            out: SliceOut<u8>,
        );
    }

    /// Start the Goose runtime. Call once before any other function here.
    pub fn init() {
        let mut argv: [*mut c_char; 1] = [std::ptr::null_mut()];
        // SAFETY: the runtime takes argc and a NULL-terminated argv.
        unsafe { goose_init(0, argv.as_mut_ptr()) }
    }

    /// One glyph per call.
    #[allow(clippy::too_many_arguments)]
    pub fn raster_glyph(
        v: &[FlatLine],
        m: &[FlatLine],
        bx: f32,
        by: f32,
        bw: f32,
        bh: f32,
        scale: f32,
        shift_x: f32,
        acc: &mut [f32],
        out: &mut [u8],
    ) -> Dims {
        let mut dims = Dims::default();
        // SAFETY: each slice is valid for its length for the duration of the call;
        // the kernel writes only `acc[..len+3]` and `out[..len]` (checked by the
        // caller's buffer sizes) and `dims`.
        unsafe {
            gr_glyph(
                SliceIn { data: v.as_ptr(), len: v.len() as i64 },
                SliceIn { data: m.as_ptr(), len: m.len() as i64 },
                bx,
                by,
                bw,
                bh,
                scale,
                shift_x,
                SliceOut { data: acc.as_mut_ptr(), len: acc.len() as i64 },
                SliceOut { data: out.as_mut_ptr(), len: out.len() as i64 },
                &mut dims,
            );
        }
        dims
    }

    /// Every job in one call (see `gr_batch` in goose/raster.goose).
    pub fn raster_batch(jobs: &mut [Job], v: &[FlatLine], m: &[FlatLine], acc: &mut [f32], out: &mut [u8]) {
        // SAFETY: same contract as `raster_glyph`; the jobs' offsets are
        // built by the harness inside the pools it passes.
        unsafe {
            gr_batch(
                SliceOut { data: jobs.as_mut_ptr(), len: jobs.len() as i64 },
                SliceIn { data: v.as_ptr(), len: v.len() as i64 },
                SliceIn { data: m.as_ptr(), len: m.len() as i64 },
                SliceOut { data: acc.as_mut_ptr(), len: acc.len() as i64 },
                SliceOut { data: out.as_mut_ptr(), len: out.len() as i64 },
            );
        }
    }
}
