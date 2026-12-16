// Dream Super Resolution, pass 1: reconstruct the display-resolution sample
// from the jittered render-resolution frame and the previous display-res
// history.
//
// The renderer draws with a sub-pixel jitter; each render texel is therefore a
// sample at `texel centre + jitter`. For every display pixel this pass gathers
// a 4x4 render-texel neighbourhood and weights the taps by a smooth Gaussian
// over their distance to the output pixel footprint. There is no spatial depth
// rejection: silhouette taps blend into coverage antialiasing and the sharpen
// pass restores crispness. The current colour is clamped to the local colour
// range, then blended with the reprojected display-resolution history. History
// is clipped to a YCoCg variance box of the current taps and rejected faster
// when it falls far outside that box (stale history, disocclusion or lighting
// change). On moving pixels agreeing history gets a modest current-sample
// weight, while mismatching history falls toward the current sample. Output
// alpha stores the linear depth for the next frame's disocclusion test.

struct DsrParams {
    size: vec4<f32>,    // display width, height, 1/w, 1/h
    render: vec4<f32>,  // render width, height, 1/w, 1/h
    jitter: vec4<f32>,  // xy: this frame's jitter in render texels; zw reserved
    blend: vec4<f32>,   // xz reserved; y: variance gamma; z: sharpness shared with sharpen pass; w reserved
    proj: vec4<f32>,    // xy: near and far; zw reserved
    flags: vec4<f32>,   // x: 1 when history is invalid; y: reconstructed noisy input (DRR)
};

@group(0) @binding(0) var<uniform> P: DsrParams;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;
@group(0) @binding(3) var scene_velocity: texture_2d<f32>;
@group(0) @binding(4) var scene_surface: texture_2d<f32>;
@group(0) @binding(5) var history_in: texture_2d<f32>;
@group(0) @binding(6) var history_sampler: sampler;
@group(0) @binding(7) var history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var count_in: texture_2d<f32>;
@group(0) @binding(9) var count_out: texture_storage_2d<r32float, write>;

const SKY_DEPTH: f32 = 65000.0;

fn linear_depth(raw: f32) -> f32 {
    if raw >= 1.0 {
        return SKY_DEPTH;
    }
    let n = P.proj.x;
    let f = P.proj.y;
    return n * f / (f - raw * (f - n));
}

fn decode_normal(s: vec4<f32>) -> vec3<f32> {
    let e = s.xy * 2.0 - vec2<f32>(1.0);
    var o = e;
    let folded = abs(e.x) + abs(e.y) > 1.0;
    if folded {
        o = (vec2<f32>(1.0) - abs(e.yx))
            * vec2<f32>(select(-1.0, 1.0, e.x >= 0.0), select(-1.0, 1.0, e.y >= 0.0));
    }
    return normalize(vec3<f32>(o.x, (1.0 - abs(o.x) - abs(o.y)) * select(1.0, -1.0, folded), o.y));
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let t = c.x - c.z;
    return vec3<f32>(t + c.y, c.x + c.z, t - c.y);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Catmull-Rom cubic kernel (support radius 2 texels).
fn catmull_rom(x: f32) -> f32 {
    let a = abs(x);
    if a < 1.0 {
        return (1.5 * a - 2.5) * a * a + 1.0;
    }
    if a < 2.0 {
        return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0;
    }
    return 0.0;
}

fn clip_to_box(q: vec3<f32>, centre: vec3<f32>, half_size: vec3<f32>) -> vec3<f32> {
    let v = q - centre;
    let u = abs(v) / max(half_size, vec3<f32>(1e-6));
    let m = max(u.x, max(u.y, u.z));
    if m > 1.0 {
        return centre + v / m;
    }
    return q;
}

// Catmull-Rom history filter in five bilinear fetches.
fn sample_history(uv: vec2<f32>) -> vec4<f32> {
    let size = P.size.xy;
    let inv = P.size.zw;
    let sample_pos = uv * size;
    let pos1 = floor(sample_pos - 0.5) + 0.5;
    let f = sample_pos - pos1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let off12 = w2 / w12;
    let p0 = (pos1 - 1.0) * inv;
    let p3 = (pos1 + 2.0) * inv;
    let p12 = (pos1 + off12) * inv;
    let c_x0 = textureSampleLevel(history_in, history_sampler, vec2<f32>(p12.x, p0.y), 0.0);
    let c_0y = textureSampleLevel(history_in, history_sampler, vec2<f32>(p0.x, p12.y), 0.0);
    let c_xy = textureSampleLevel(history_in, history_sampler, vec2<f32>(p12.x, p12.y), 0.0);
    let c_3y = textureSampleLevel(history_in, history_sampler, vec2<f32>(p3.x, p12.y), 0.0);
    let c_x3 = textureSampleLevel(history_in, history_sampler, vec2<f32>(p12.x, p3.y), 0.0);
    let wx0 = w12.x * w0.y;
    let w0y = w0.x * w12.y;
    let wxy = w12.x * w12.y;
    let w3y = w3.x * w12.y;
    let wx3 = w12.x * w3.y;
    let total = wx0 + w0y + wxy + w3y + wx3;
    let sum = c_x0 * wx0 + c_0y * w0y + c_xy * wxy + c_3y * w3y + c_x3 * wx3;
    return max(sum / total, vec4<f32>(0.0));
}

// Velocity of the render texel nearest the output pixel's depth in its 2x2
// render footprint. On a silhouette this avoids reprojecting with the
// neighbouring surface's velocity.
fn nearest_velocity(rpos: vec2<f32>, dc: f32, fallback: vec2<i32>) -> vec2<f32> {
    let rmax = vec2<i32>(P.render.xy) - vec2<i32>(1);
    let base = clamp(vec2<i32>(floor(rpos - vec2<f32>(0.5))), vec2<i32>(0), rmax);
    var best = fallback;
    var best_err = 1e30;
    let dc_sky = dc >= SKY_DEPTH * 0.5;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let q = clamp(base + vec2<i32>(i, j), vec2<i32>(0), rmax);
            let d = linear_depth(textureLoad(scene_depth, q, 0));
            let d_sky = d >= SKY_DEPTH * 0.5;
            let err = select(abs(d - dc), 0.0, d_sky && dc_sky);
            if err < best_err {
                best_err = err;
                best = q;
            }
        }
    }
    return textureLoad(scene_velocity, best, 0).xy;
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = P.size.xy;
    if f32(gid.x) >= size.x || f32(gid.y) >= size.y {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * P.size.zw;
    // Continuous render-pixel coordinate of this output pixel's centre.
    let rpos = uv * P.render.xy;
    let rmax = vec2<i32>(P.render.xy) - vec2<i32>(1);
    let centre_q = clamp(vec2<i32>(floor(rpos)), vec2<i32>(0), rmax);
    let centre_depth_raw = textureLoad(scene_depth, centre_q, 0);
    let dc = linear_depth(centre_depth_raw);
    let centre_col = textureLoad(scene_color, centre_q, 0).rgb;
    let vel = nearest_velocity(rpos, dc, centre_q);
    let speed = length(vel * P.size.xy);
    // Motion is in display pixels per frame: slow pans (0.5-4 px/frame) must
    // already raise the current-sample weight, or reprojected history smears.
    let motion = smoothstep(0.25, 2.0, speed);

    // Gather a 4x4 render-texel neighbourhood. The tap's sample sits at its
    // texel centre plus this frame's jitter, so the spatial kernel sees the
    // true sub-pixel sample position.
    let base = centre_q - vec2<i32>(1);
    let jitter = P.jitter.xy;
    var sum_w = 0.0;
    var recon_sum = vec3<f32>(0.0);
    var mean = vec3<f32>(0.0);
    var moment = vec3<f32>(0.0);
    var box_min = vec3<f32>(1e30);
    var box_max = vec3<f32>(-1e30);
    var stat_n = 0.0;
    // Spatial supersampling reconstruction: a smooth Gaussian over the 4x4
    // jittered taps with no depth rejection, so silhouette taps blend into
    // coverage antialiasing instead of keeping hard low-resolution steps.
    // Sharpen later restores edge crispness; temporal history accumulates the
    // jitter phases into a supersampled image.
    let ratio = max(P.size.x / max(P.render.x, 1.0), 1.0);
    // Gaussian sigma in display pixels, converted to render texels. Keeping
    // the kernel narrow at low presets stops one 3x render texel from smearing
    // across several display pixels; temporal jitter accumulation supplies
    // the antialiasing coverage.
    // On fast motion widen the kernel toward the render-texel footprint to
    // stabilise noisy samples; static reconstruction keeps the narrow kernel.
    let noisy = P.flags.y > 0.5;
    // Noisy reconstructed input (DRR) gets a wider footprint in render-texel
    // units proportional to the upscale ratio, so residual PT noise is low-
    // passed while raster DSR keeps its narrow reconstruction kernel.
    let sigma = mix(0.40, 0.52, clamp((ratio - 1.0) * 0.5, 0.0, 1.0)) / ratio
        * mix(1.0, 2.0, smoothstep(4.0, 24.0, speed))
        * select(1.0, 0.90 * ratio, noisy);
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let q = clamp(base + vec2<i32>(i, j), vec2<i32>(0), rmax);
            let c = textureLoad(scene_color, q, 0).rgb;
            // Sample position relative to the output footprint centre.
            let d = (vec2<f32>(q) + vec2<f32>(0.5) + jitter) - rpos;
            let bw = exp(-0.5 * dot(d, d) / (sigma * sigma));
            sum_w += bw;
            recon_sum += c * bw;
            // Statistics over the whole footprint so the history clip box can
            // represent the mixed edge colours of a silhouette.
            let ycc = rgb_to_ycocg(c);
            mean += ycc;
            moment += ycc * ycc;
            box_min = min(box_min, ycc);
            box_max = max(box_max, ycc);
            stat_n += 1.0;
        }
    }
    var current = centre_col;
    if abs(sum_w) > 1e-4 {
        // Clamp the reconstructed result to the local colour range to avoid
        // ringing on high-contrast silhouettes.
        let box_centre = 0.5 * (box_min + box_max);
        let box_half = max(0.5 * (box_max - box_min), vec3<f32>(1e-5));
        let clamped = clip_to_box(rgb_to_ycocg(max(recon_sum / sum_w, vec3<f32>(0.0))), box_centre, box_half);
        current = max(ycocg_to_rgb(clamped), vec3<f32>(0.0));
    }
    if stat_n < 1.0 {
        let ycc = rgb_to_ycocg(centre_col);
        mean = ycc;
        moment = ycc * ycc;
        box_min = ycc;
        box_max = ycc;
        stat_n = 1.0;
    }
    mean = mean / stat_n;
    let sigma_c = sqrt(max(moment / stat_n - mean * mean, vec3<f32>(0.0)));

    // Reprojection uses the velocity of the render texel nearest the output
    // pixel's depth (in the same bottom-up uv convention as scene velocity).
    let hist_uv = uv + vel;
    let inside = all(hist_uv >= vec2<f32>(0.0)) && all(hist_uv <= vec2<f32>(1.0));
    let reset = P.flags.x > 0.5;

    var out_rgb = current;
    var out_count = 1.0;
    // The first HOLD_FRAMES jittered reconstructions are averaged evenly
    // (running mean); after that the history only receives a slow update so
    // static pixels stop flickering between jitter phases.
    let HOLD_FRAMES: f32 = 22.0;
    if !reset && inside {
        let raw = sample_history(hist_uv);
        let raw_ycc = rgb_to_ycocg(raw.rgb);
        let hist_depth = raw.a;
        // On moving pixels, reject history that is much nearer than the
        // current surface (a disoccluded background) or a surface under sky.
        // Static silhouette pixels are left to the variance clip and mismatch
        // test so jitter-phase coverage changes do not reset their history.
        var depth_ok = hist_depth >= dc * 0.6 - 0.05;
        if dc >= SKY_DEPTH * 0.5 {
            depth_ok = hist_depth >= SKY_DEPTH * 0.5;
        }
        if motion < 0.05 {
            depth_ok = true;
        }
        if depth_ok {
            let count = clamp(textureLoad(count_in, px, 0).r, 1.0, 64.0);
            // Tighten the variance box on moving pixels so reprojected history
            // that no longer matches the current neighbourhood is rejected.
            let gamma = P.blend.y * mix(1.0, 0.6, motion);
            let lo = max(mean - gamma * sigma_c, box_min);
            let hi = min(mean + gamma * sigma_c, box_max);
            // Guard against an empty box when sigma is zero.
            let safe_hi = max(hi, lo + vec3<f32>(1e-5));
            let centre = 0.5 * (lo + safe_hi);
            let half_size = 0.5 * (safe_hi - lo);
            let clipped = clip_to_box(raw_ycc, centre, half_size);
            let hist_rgb = max(ycocg_to_rgb(clipped), vec3<f32>(0.0));
            // How far outside the neighbourhood box the history was: stale
            // history (disocclusion, lighting change) gets rejected faster.
            let raw_rgb = max(raw.rgb, vec3<f32>(0.0));
            let mismatch = luma(abs(hist_rgb - raw_rgb)) / (luma(raw_rgb) + 0.05);
            // fresh = 1 means the history had to be clipped hard and is stale.
            let fresh = smoothstep(0.20, 0.8, mismatch);
            var alpha_static = max(1.0 / (count + 1.0), 0.012);
            if count >= HOLD_FRAMES && !noisy {
                alpha_static = 0.002;
            }
            // Higher alpha means more weight on the current sample. Agreeing
            // history is kept through slow pans (alpha stays near the running
            // mean, rising to 0.35 once motion is >= 4 px/frame); stale history
            // falls toward the current sample so disocclusions do not ghost.
            // Noisy reconstructed input (DRR) keeps a little more history on
            // moving pixels for stability.
            let moving_alpha = select(0.35, 0.28, noisy);
            let alpha_good = mix(alpha_static, moving_alpha, motion);
            // Static mismatch keeps a soft current weight (so lighting changes
            // adapt); on moving pixels a mismatch is a disocclusion and falls
            // all the way to the current sample so it cannot ghost.
            let alpha_stale = mix(0.25, 1.0, motion);
            let alpha = mix(alpha_good, alpha_stale, fresh);
            let wc = alpha / (1.0 + luma(max(current, vec3<f32>(0.0))));
            let wh = (1.0 - alpha) / (1.0 + luma(hist_rgb));
            out_rgb = max((current * wc + hist_rgb * wh) / max(wc + wh, 1e-6), vec3<f32>(0.0));
            // A strongly rejected history restarts the running mean.
            let rejected = smoothstep(0.65, 0.95, fresh);
            out_count = clamp(mix(min(count + 1.0, 64.0), 1.0, rejected), 1.0, 64.0);
        }
    }
    textureStore(history_out, px, vec4<f32>(out_rgb, dc));
    textureStore(count_out, px, vec4<f32>(out_count, 0.0, 0.0, 1.0));
}
