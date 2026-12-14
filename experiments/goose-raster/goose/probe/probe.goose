// Goose port of dream::bedframe::font::lazy_raster::rasterize_compiled
// (the signed-area accumulation and prefix-sum kernel, lines ~325-456).
//
// The Rust original allocates its scratch and output. Here the caller owns
// every buffer: `acc` must hold at least width*height + 3 floats and `out`
// at least width*height bytes. Nothing on this path allocates.
//
// Two Rust-only operations have no direct Goose form, so they are written
// as float operations proven equal for the inputs the kernel sees:
//  * `f32::from_bits(to_bits(v) - nudge).trunc()` (sub_nudge): see
//    `sub_nudge` below and the domain check in src/lib.rs.
//  * `to_bits() >= 0x8000_0000` (is_negative_bits): `copysign(1, x) < 0`.

import std;
import math;

// Same field order and widths as the Rust `Line`, packed as 56 bytes.
struct Line { coords: f32[4], nudge: u32[4], adj: f32[2], params: f32[4] }
struct Dims { xmin: i32, ymin: i32, width: i32, height: i32 }

// One glyph of a batch. Inputs first, then the outputs the kernel fills in.
struct Job {
    bx: f32, by: f32, bw: f32, bh: f32, scale: f32, shift_x: f32,
    v_off: u32, v_len: u32, m_off: u32, m_len: u32, out_off: u32,
    xmin: i32, ymin: i32, width: i32, height: i32,
}

fn fract_signed(x: f32) -> f32 {
    x - trunc(x)
}

// Equal to f32::from_bits(to_bits(val) - nudge).trunc() for nudge in {0, 1}
// and 0 < val <= 2^24 (the domain the kernel produces; src/lib.rs checks it).
//  nudge 0: trunc(val).
//  nudge 1: subtracting one ulp from a positive float moves it to the next
//    float below. For a non-integer val that float still has trunc(val); for
//    a positive integer n <= 2^24 it lies in (n-1, n] and truncates to n-1.
fn sub_nudge(val: f32, nudge: u32) -> f32 {
    let t = trunc(val);
    if nudge == 0 {
        return t;
    }
    if t == val {
        return t - 1.0;
    }
    return t;
}

fn is_negative(x: f32) -> bool {
    copysign(1.0 as f32, x) < 0.0
}

fn raster_one(vl: const Line[:], ml: const Line[:], bx: f32, by: f32, bw: f32, bh: f32, scale: f32, shift_x: f32, acc: f32[:], out: u8[:]) -> Dims {
    // Rust: bounds.scale(scale), then bounds.xmin += shift_x.
    let sbx = bx * scale + shift_x;
    let sby = by * scale;
    let sbw = bw * scale;
    let sbh = bh * scale;
    var offset_x = fract_signed(sbx);
    let one: f32 = 1.0;
    var offset_y = fract_signed(one - fract_signed(sbh) - fract_signed(sby));
    if is_negative(offset_x) {
        offset_x = offset_x + one;
    }
    if is_negative(offset_y) {
        offset_y = offset_y + one;
    }
    let width = ceil(sbw + offset_x) as i64;
    let height = ceil(sbh + offset_y) as i64;
    let result = Dims {
        xmin: floor(sbx) as i32,
        ymin: floor(sby) as i32,
        width: width as i32,
        height: height as i32,
    };
    let len = width * height;
    if len == 0 {
        return result;
    }

    let w_f = width as f32;
    let inv_scale = one / scale;
    var i: i64 = 0;
    while i < len + 3 {
        acc[i] = 0.0;
        i += 1;
    }

    // Vertical lines: the signed-area deposit along the column.
    for l in vl {
        let x0 = l.coords[0] * scale + offset_x;
        let y0 = l.coords[1] * scale + offset_y;
        let x1 = l.coords[2] * scale + offset_x;
        let y1 = l.coords[3] * scale + offset_y;
        let start_x = sub_nudge(x0, l.nudge[0]);
        let start_y = sub_nudge(y0, l.nudge[1]);
        let end_x = sub_nudge(x1, l.nudge[2]);
        let end_y = sub_nudge(y1, l.nudge[3]);
        var target_y = start_y + l.adj[1];
        let sy = copysign(one, y1 - y0);
        var y_prev = y0;
        var index = (start_x + start_y * w_f) as i64;
        let index_y_inc = copysign(w_f, sy) as i64;
        var dist = abs(start_y - end_y) as i64;
        let mid_x = fract_signed(x0);
        while dist > 0 {
            dist -= 1;
            let h = y_prev - target_y;
            let m = h * mid_x;
            acc[index] += h - m;
            acc[index + 1] += m;
            index += index_y_inc;
            y_prev = target_y;
            target_y += sy;
        }
        let h = y_prev - y1;
        let m = h * mid_x;
        let idx = (end_x + end_y * w_f) as i64;
        acc[idx] += h - m;
        acc[idx + 1] += m;
    }

    // Monotone lines: walk the crossings of the grid in x and y.
    for l in ml {
        let x0 = l.coords[0] * scale + offset_x;
        let y0 = l.coords[1] * scale + offset_y;
        let x1 = l.coords[2] * scale + offset_x;
        let y1 = l.coords[3] * scale + offset_y;
        let start_x = sub_nudge(x0, l.nudge[0]);
        let start_y = sub_nudge(y0, l.nudge[1]);
        let end_x = sub_nudge(x1, l.nudge[2]);
        let end_y = sub_nudge(y1, l.nudge[3]);
        let tdx_raw = l.params[0] * inv_scale;
        let tdy_raw = l.params[1] * inv_scale;
        let dx = l.params[2] * scale;
        let dy = l.params[3] * scale;
        var target_x = start_x + l.adj[0];
        var target_y = start_y + l.adj[1];
        let sx = copysign(one, tdx_raw);
        let sy = copysign(one, tdy_raw);
        var tmx = tdx_raw * (target_x - x0);
        var tmy = tdy_raw * (target_y - y0);
        let tdx = abs(tdx_raw);
        let tdy = abs(tdy_raw);
        var x_prev = x0;
        var y_prev = y0;
        var index = (start_x + start_y * w_f) as i64;
        let index_x_inc = sx as i64;
        let index_y_inc = copysign(w_f, sy) as i64;
        var dist = (abs(start_x - end_x) + abs(start_y - end_y)) as i64;
        while dist > 0 {
            dist -= 1;
            let prev_index = index;
            var x_next = 0.0 as f32;
            var y_next = 0.0 as f32;
            if tmx < tmy {
                y_next = tmx * dy + y0;
                x_next = target_x;
                tmx += tdx;
                target_x += sx;
                index += index_x_inc;
            } else {
                y_next = target_y;
                x_next = tmy * dx + x0;
                tmy += tdy;
                target_y += sy;
                index += index_y_inc;
            }
            let h = y_prev - y_next;
            let mid_x = fract_signed((x_prev + x_next) * 0.5);
            let m = h * mid_x;
            acc[prev_index] += h - m;
            acc[prev_index + 1] += m;
            x_prev = x_next;
            y_prev = y_next;
        }
        let h = y_prev - y1;
        let mid_x = fract_signed((x_prev + x1) * 0.5);
        let m = h * mid_x;
        let idx = (end_x + end_y * w_f) as i64;
        acc[idx] += h - m;
        acc[idx + 1] += m;
    }

    // Prefix sum into coverage bytes.
    let lo: f32 = 0.0;
    let hi: f32 = 255.0;
    let scale_out: f32 = 255.9;
    var running: f32 = 0.0;
    var k: i64 = 0;
    while k < len {
        running = running + acc[k];
        out[k] = clamp(abs(running) * scale_out, lo, hi) as u8;
        k += 1;
    }
    return result;
}

// One glyph per call. Returns the metrics; writes width*height coverage bytes.
export "gr_glyph" fn gr_glyph(vl: const Line[:], ml: const Line[:], bx: f32, by: f32, bw: f32, bh: f32, scale: f32, shift_x: f32, acc: f32[:], out: u8[:], dims: Dims&) {
    dims = raster_one(vl, ml, bx, by, bw, bh, scale, shift_x, acc, out);
}

// Every job in one call. Each job's lines are the slices [v_off, v_off+v_len)
// and [m_off, m_off+m_len) of the shared pools; its coverage goes at out_off.
// The job's xmin/ymin/width/height fields are filled in.
export "gr_batch" fn gr_batch(jobs: Job[:], vl: const Line[:], ml: const Line[:], acc: f32[:], out: u8[:]) {
    var j: i64 = 0;
    while j < jobs.len {
        let jb = jobs[j];
        let v_lo = jb.v_off as i64;
        let m_lo = jb.m_off as i64;
        let o_lo = jb.out_off as i64;
        let d = raster_one(vl[v_lo .. v_lo + jb.v_len], ml[m_lo .. m_lo + jb.m_len], jb.bx, jb.by, jb.bw, jb.bh, jb.scale, jb.shift_x, acc, out[o_lo ..]);
        jobs[j].xmin = d.xmin;
        jobs[j].ymin = d.ymin;
        jobs[j].width = d.width;
        jobs[j].height = d.height;
        j += 1;
    }
}

fn main() {
    var vl: Line[>..] = [];
    var ml: Line[>..] = [];
    var acc: f32[>..] = [];
    var out: u8[>..] = [];
    for i in 4096 { acc.push(0.0); out.push(0); }
    let d = raster_one(vl, ml, 0.0, 0.0, 10.0, 12.0, 0.01, 0.0, acc, out);
    print(d.width, " ", d.height);
}
