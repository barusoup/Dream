//! Supersampled / path-traced ground-truth references and quality metrics for
//! the temporal reconstruction modes (TAA, FSR 3.1, DSR, DRR).

use super::{
    AaMode, H, Lighting, ModelRenderer, Object, Renderer, SUN, Shot, W, mean_abs_diff,
    pt_reference, render_shot,
};

/// Which quality comparison group a case belongs to: (reference cache key,
/// whether the scene is path-traced, whether the shot changes over time).
pub(super) fn group(name: &str) -> Option<(&'static str, bool, bool)> {
    match name {
        "taa" | "fsr_quality" | "fsr_perf" | "fsr_ultra" | "dsr_quality" | "dsr_perf"
        | "dsr_ultra" => Some(("ssaa_raster", false, false)),
        "taa_motion" | "fsr_motion" | "fsr_motion_perf" | "fsr_motion_ultra" | "dsr_motion"
        | "dsr_motion_perf" | "dsr_motion_ultra" => Some(("ssaa_raster_motion", false, true)),
        "taa_slow" | "fsr_slow" | "fsr_slow_perf" | "fsr_slow_ultra" | "dsr_slow"
        | "dsr_slow_perf" | "dsr_slow_ultra" => Some(("ssaa_raster_slow", false, true)),
        "taa_disocc" | "fsr_disocc" | "fsr_disocc_perf" | "fsr_disocc_ultra" | "dsr_disocc"
        | "dsr_disocc_perf" | "dsr_disocc_ultra" => Some(("ssaa_raster_disocc", false, true)),
        "taa_sun" | "fsr_sun" | "fsr_sun_perf" | "fsr_sun_ultra" | "dsr_sun" | "dsr_sun_perf"
        | "dsr_sun_ultra" => Some(("ssaa_raster_sun", false, true)),
        "pt_fsr_quality" | "pt_fsr_perf" | "pt_fsr_ultra" | "drr_quality" | "drr_perf"
        | "drr_ultra" => Some(("pt_ref", true, false)),
        "drr_motion" | "drr_motion_perf" | "drr_motion_ultra" => {
            Some(("pt_ref_motion", true, true))
        }
        "drr_slow" | "pt_fsr_slow" => Some(("pt_ref_slow", true, true)),
        "drr_disocc" | "pt_fsr_disocc" => Some(("pt_ref_disocc", true, true)),
        "drr_sun" | "pt_fsr_sun" => Some(("pt_ref_sun", true, true)),
        _ => None,
    }
}

/// Ground-truth shot matching the final frame of `base`: same pose, object
/// pose and sun as the last case frame, frozen for reference accumulation.
fn reference_shot(base: &Shot, eye: Option<[f32; 3]>, pt: bool) -> Shot {
    let mut shot = base.clone();
    let last = base.frames.saturating_sub(1) as f32;
    if let Some((index, vel)) = base.object_motion {
        shot.object_pin = Some((index, [vel[0] * last, vel[1] * last, vel[2] * last]));
    }
    shot.object_motion = None;
    let (azimuth, elevation) = base.sun.unwrap_or((SUN.0, SUN.1));
    let step = base.sun_step.unwrap_or([0.0, 0.0]);
    shot.sun = Some((azimuth + step[0] * last, elevation + step[1] * last));
    shot.sun_step = None;
    shot.aa = AaMode::None;
    shot.upscale = None;
    shot.blend = None;
    shot.orbit_deg = 0.0;
    if let Some(eye) = eye {
        shot.eye = eye;
    }
    shot.jitter = None;
    shot.manual_rt = false;
    if pt {
        shot.frames = 140;
        shot.path_tracing = Some(pt_reference);
    } else {
        shot.frames = 1;
        shot.path_tracing = None;
    }
    shot
}

/// 4x4 jittered supersampled reference at native resolution: renders the same
/// scene and pose 16 times with fixed sub-pixel jitter and averages the frames.
pub(super) fn render_supersampled(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    objects: &mut [Object],
    base: &Shot,
    eye: Option<[f32; 3]>,
) -> Vec<u8> {
    let shot = reference_shot(base, eye, false);
    let pixels = (W * H) as usize;
    let mut sum = vec![0f32; pixels * 3];
    let mut jittered = shot.clone();
    for j in 0..4 {
        for i in 0..4 {
            jittered.jitter = Some([(i as f32 + 0.5) / 4.0 - 0.5, (j as f32 + 0.5) / 4.0 - 0.5]);
            let captured = render_shot(renderer, models, lighting, objects, &jittered);
            for (acc, px) in sum
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(captured.last.as_chunks::<4>().0)
            {
                acc[0] += f32::from(px[0]);
                acc[1] += f32::from(px[1]);
                acc[2] += f32::from(px[2]);
            }
        }
    }
    let mut out = vec![255u8; pixels * 4];
    for (px, acc) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(sum.as_chunks::<3>().0)
    {
        px[0] = (acc[0] / 16.0).round().clamp(0.0, 255.0) as u8;
        px[1] = (acc[1] / 16.0).round().clamp(0.0, 255.0) as u8;
        px[2] = (acc[2] / 16.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Converged path-traced reference at native resolution: 140 frames of
/// progressive path tracing with per-sample sub-pixel Halton jitter, so the
/// accumulation integrates over each pixel and antialiases geometry.
pub(super) fn render_pt(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    objects: &mut [Object],
    base: &Shot,
    eye: Option<[f32; 3]>,
) -> Vec<u8> {
    let shot = reference_shot(base, eye, true);
    render_shot(renderer, models, lighting, objects, &shot).last
}

#[derive(Clone, Copy)]
pub(super) struct Metrics {
    pub(super) edge_mae: f64,
    pub(super) edge_psnr: f64,
    pub(super) full_mae: f64,
    pub(super) grain: f64,
    pub(super) temporal: Option<f64>,
    /// Consecutive-frame difference for motion cases.
    pub(super) motion_diff: Option<f64>,
    /// Motion-ghosting metrics over pixels where the previous frame differs
    /// from the reference: (current MAE, previous MAE, adaptation fraction
    /// |cur-prev|/|gt-prev|, mask pixel count). A clean current frame has low
    /// current MAE and adaptation near 1; trails/freeze have adaptation -> 0.
    pub(super) ghost: Option<(f64, f64, f64, u64)>,
}

fn luma_at(rgba: &[u8], x: u32, y: u32) -> f64 {
    let i = ((y * W + x) * 4) as usize;
    0.2126 * f64::from(rgba[i]) + 0.7152 * f64::from(rgba[i + 1]) + 0.0722 * f64::from(rgba[i + 2])
}

/// Ghost/trail metric on moving content: in pixels where the previous frame
/// differs from the final ground truth (motion changed that area), measure how
/// far the current frame still is from the ground truth. Stale history trails
/// or a lighting freeze stay close to the previous frame and score high.
pub(super) fn ghost_error(previous: &[u8], current: &[u8], gt: &[u8]) -> (f64, f64, f64, u64) {
    let mut sum_cur = 0.0f64;
    let mut sum_prev = 0.0f64;
    let mut sum_change = 0.0f64;
    let mut sum_ideal = 0.0f64;
    let mut pixels = 0u64;
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            if (luma_at(previous, x, y) - luma_at(gt, x, y)).abs() <= 6.0 {
                continue;
            }
            let i = ((y * W + x) * 4) as usize;
            for c in 0..3 {
                sum_cur += f64::from(current[i + c].abs_diff(gt[i + c]));
                sum_prev += f64::from(previous[i + c].abs_diff(gt[i + c]));
                sum_change += f64::from(current[i + c].abs_diff(previous[i + c]));
                sum_ideal += f64::from(gt[i + c].abs_diff(previous[i + c]));
            }
            pixels += 1;
        }
    }
    let n = (pixels.max(1) * 3) as f64;
    (
        sum_cur / n,
        sum_prev / n,
        sum_change / sum_ideal.max(1e-6),
        pixels,
    )
}

/// Edge-domain error against a reference: mean abs RGB error and PSNR over
/// pixels where the reference luma gradient is strong, plus full-frame MAE and
/// smooth-region grain (mean abs luma Laplacian on non-edge pixels).
pub(super) fn measure(case: &[u8], gt: &[u8]) -> (f64, f64, f64, f64) {
    let mut edge_count = 0u64;
    let mut edge_abs = 0.0f64;
    let mut edge_sq = 0.0f64;
    let mut grain_sum = 0.0f64;
    let mut grain_count = 0u64;
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            let gx = luma_at(gt, x + 1, y) - luma_at(gt, x - 1, y);
            let gy = luma_at(gt, x, y + 1) - luma_at(gt, x, y - 1);
            let mag = (gx * gx + gy * gy).sqrt();
            let i = ((y * W + x) * 4) as usize;
            if mag > 14.0 {
                for c in 0..3 {
                    let d = f64::from(case[i + c].abs_diff(gt[i + c]));
                    edge_abs += d;
                    edge_sq += d * d;
                }
                edge_count += 1;
            } else if mag < 3.0 {
                let r = luma_at(case, x, y)
                    - 0.25
                        * (luma_at(case, x - 1, y)
                            + luma_at(case, x + 1, y)
                            + luma_at(case, x, y - 1)
                            + luma_at(case, x, y + 1));
                grain_sum += r.abs();
                grain_count += 1;
            }
        }
    }
    let samples = (edge_count * 3).max(1) as f64;
    let edge_mae = edge_abs / samples;
    let mse = edge_sq / samples;
    let edge_psnr = if mse > 1e-9 {
        10.0 * ((255.0 * 255.0) / mse).log10()
    } else {
        99.0
    };
    let full_mae = mean_abs_diff(case, gt);
    let grain = grain_sum / grain_count.max(1) as f64;
    (edge_mae, edge_psnr, full_mae, grain)
}
