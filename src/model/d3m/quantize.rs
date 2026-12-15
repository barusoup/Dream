//! Vertex attribute quantisation: range-relative unorm16 for positions and
//! UVs, octahedral snorm16 for unit vectors, unorm16 for skin weights.

/// Octahedral encoding of a unit vector to two snorm16 values, choosing
/// among the four nearest codes the one that decodes closest to `n`.
pub(super) fn oct_encode(n: [f32; 3]) -> [i16; 2] {
    let len = n[0].abs() + n[1].abs() + n[2].abs();
    if len < 1e-20 || !len.is_finite() {
        return [0, 0];
    }
    let (mut x, mut y) = (n[0] / len, n[1] / len);
    if n[2] < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    let target = normalize(n);
    let (fx, fy) = (x * 32767.0, y * 32767.0);
    let mut best = ([0i16; 2], f32::MIN);
    for cx in [fx.floor(), fx.ceil()] {
        for cy in [fy.floor(), fy.ceil()] {
            let code = [
                cx.clamp(-32767.0, 32767.0) as i16,
                cy.clamp(-32767.0, 32767.0) as i16,
            ];
            let d = oct_decode(code);
            let dot = d[0] * target[0] + d[1] * target[1] + d[2] * target[2];
            if dot > best.1 {
                best = (code, dot);
            }
        }
    }
    best.0
}

pub(super) fn oct_decode(code: [i16; 2]) -> [f32; 3] {
    let x = f32::from(code[0]) / 32767.0;
    let y = f32::from(code[1]) / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    let (x, y) = if z < 0.0 {
        (
            (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 },
            (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 },
        )
    } else {
        (x, y)
    };
    normalize([x, y, z])
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-20 {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

/// Per-component bounds of `values`.
pub(super) fn bounds<const N: usize>(values: &[[f32; N]]) -> ([f32; N], [f32; N]) {
    let mut lo = [f32::MAX; N];
    let mut hi = [f32::MIN; N];
    for v in values {
        for c in 0..N {
            lo[c] = lo[c].min(v[c]);
            hi[c] = hi[c].max(v[c]);
        }
    }
    if values.is_empty() {
        return ([0.0; N], [0.0; N]);
    }
    (lo, hi)
}

/// Largest error unorm16 quantisation over `[lo, hi]` makes (half a step
/// on the widest axis).
pub(super) fn unorm16_error<const N: usize>(lo: &[f32; N], hi: &[f32; N]) -> f32 {
    (0..N)
        .map(|c| (hi[c] - lo[c]) / 65535.0 * 0.5)
        .fold(0.0, f32::max)
}

pub(super) fn unorm16_encode<const N: usize>(
    v: &[f32; N],
    lo: &[f32; N],
    hi: &[f32; N],
) -> [u16; N] {
    std::array::from_fn(|c| {
        let range = hi[c] - lo[c];
        if range <= 0.0 {
            0
        } else {
            ((v[c] - lo[c]) / range * 65535.0)
                .round()
                .clamp(0.0, 65535.0) as u16
        }
    })
}

pub(super) fn unorm16_decode<const N: usize>(
    q: &[u16; N],
    lo: &[f32; N],
    hi: &[f32; N],
) -> [f32; N] {
    std::array::from_fn(|c| lo[c] + (hi[c] - lo[c]) * (f32::from(q[c]) / 65535.0))
}

/// Skin weights as unorm16 summing to exactly 65535 (the rounding residue
/// goes to the largest weight), so decoded weights still sum to one.
pub(super) fn weights_encode(w: &[f32; 4]) -> [u16; 4] {
    let sum: f32 = w.iter().map(|v| v.max(0.0)).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return [65535, 0, 0, 0];
    }
    let mut q: [u16; 4] = std::array::from_fn(|c| (w[c].max(0.0) / sum * 65535.0).round() as u16);
    let total: i32 = q.iter().map(|&v| i32::from(v)).sum();
    let largest = (0..4).max_by_key(|&c| q[c]).unwrap_or(0);
    q[largest] = (i32::from(q[largest]) + 65535 - total).clamp(0, 65535) as u16;
    q
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Angle between unit vectors in degrees, exact near zero.
    pub(in crate::model::d3m) fn angle_degrees(a: [f32; 3], b: [f32; 3]) -> f64 {
        let a = a.map(f64::from);
        let b = b.map(f64::from);
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let sin = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        sin.atan2(cos).to_degrees()
    }

    #[test]
    fn d3m_octahedral_normals_are_precise() {
        let mut worst = 0.0f64;
        let mut seed = 7u32;
        for _ in 0..20_000 {
            let mut v = [0f32; 3];
            for c in &mut v {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *c = (seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0;
            }
            let n = normalize(v);
            worst = worst.max(angle_degrees(n, oct_decode(oct_encode(n))));
        }
        for n in [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ] {
            worst = worst.max(angle_degrees(n, oct_decode(oct_encode(n))));
        }
        // Under 0.01 degrees of error everywhere.
        assert!(worst < 0.01, "{worst}");
    }

    #[test]
    fn d3m_weights_keep_unit_sum() {
        for w in [
            [0.5, 0.5, 0.0, 0.0],
            [0.333, 0.333, 0.334, 0.0],
            [0.1, 0.2, 0.3, 0.4],
            [0.0; 4],
        ] {
            let q = weights_encode(&w);
            assert_eq!(q.iter().map(|&v| u32::from(v)).sum::<u32>(), 65535, "{w:?}");
        }
    }
}
