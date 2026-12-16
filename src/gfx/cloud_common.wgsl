// Shared cloud maths. Prepended to every `cloud_*` pass and to `atmo_envmap.wgsl`
// by the Rust side and by build.rs. Mirrors `render::clouds` (the panorama
// mapping, the height profile, the coverage remap) and the noise generators.

const CLOUD_PI: f32 = 3.14159265358979;

// Panorama mapping: Lambert cylindrical equal-area projection of the upper
// hemisphere. u = azimuth / 2pi + 1/2 (azimuth atan2(z, x)); v = 1 - y, so v = 0
// is the zenith and v = 1 the horizon. Directions must have y >= 0.
fn cloud_panorama_uv(dir: vec3<f32>) -> vec2<f32> {
    let phi = atan2(dir.z, dir.x);
    return vec2<f32>(phi / (2.0 * CLOUD_PI) + 0.5, 1.0 - clamp(dir.y, 0.0, 1.0));
}

// Composite the cloud panorama over a sky radiance seen along `dir`: the sky is
// attenuated by the clouds' transmittance and the cloud radiance is added. Below
// the horizon there are no clouds and the sky is returned unchanged. Shared by
// the sky pass and the sky environment map.
fn cloud_composite(sky: vec3<f32>, dir: vec3<f32>, panorama: texture_2d<f32>,
    samp: sampler) -> vec3<f32> {
    var c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if dir.y >= 0.0 {
        let size = vec2<f32>(textureDimensions(panorama));
        var cuv = cloud_panorama_uv(dir);
        // Repeat in azimuth only; keep the zenith and horizon rows inside the image.
        cuv.y = clamp(cuv.y, 0.5 / size.y, 1.0 - 0.5 / size.y);
        c = textureSampleLevel(panorama, samp, cuv, 0.0);
    }
    return sky * c.a + c.rgb;
}

fn cloud_panorama_dir(uv: vec2<f32>) -> vec3<f32> {
    let phi = (uv.x - 0.5) * 2.0 * CLOUD_PI;
    let y = 1.0 - uv.y;
    let s = sqrt(max(1.0 - y * y, 0.0));
    return vec3<f32>(s * cos(phi), y, s * sin(phi));
}

// Remap x from [a, b] to [c, d], clamped to the output range.
fn cloud_remap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    if abs(b - a) < 1e-6 {
        return c;
    }
    return clamp(c + (x - a) * (d - c) / (b - a), min(c, d), max(c, d));
}

// Per-type height profile at height fraction h, column top `top` and cloud
// type `ty` (0 stratus, 0.5 cumulus, 1 cumulonimbus). Stratus is a thin sheet
// dense right above its base; cumulus is a dome ending at the column top;
// cumulonimbus is a dense column with a thin anvil shelf near the layer top.
fn cloud_profile(h: f32, top: f32, ty: f32) -> f32 {
    let p_stratus = smoothstep(0.0, 0.1, h) * (1.0 - smoothstep(0.55, 1.0, h));
    let p_cumulus = smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(top * 0.45, top, h));
    let body = smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.8, 1.0, h));
    let anvil = smoothstep(0.78, 0.9, h) * (1.0 - smoothstep(0.94, 1.0, h));
    let p_cb = max(body, anvil);
    let w_cb = smoothstep(0.62, 0.88, ty);
    let w_stratus = 1.0 - smoothstep(0.12, 0.38, ty);
    let w_cumulus = clamp(1.0 - w_cb - w_stratus, 0.0, 1.0);
    let sum = w_stratus + w_cumulus + w_cb;
    return clamp((p_stratus * w_stratus + p_cumulus * w_cumulus + p_cb * w_cb) / max(sum, 1e-6),
        0.0, 1.0);
}

// Coverage applied to the (equalised) base shape: the paper's remap, which
// keeps the part of the shape above `1 - coverage` and stretches it back to
// 0..1, so rising coverage grows clouds outward from their cores instead of
// fading them in. Thin coverage also thins the cloud (the 0.5..1 factor). The
// base volume's R channel is passed through a normal CDF when it is baked, so
// about `coverage` of the volume lies above the threshold.
fn cloud_coverage_remap(shape: f32, coverage: f32) -> f32 {
    if coverage <= 0.0 {
        return 0.0;
    }
    return cloud_remap(shape, 1.0 - coverage, 1.0, 0.0, 1.0) * mix(0.5, 1.0, coverage);
}

// Henyey-Greenstein phase function, normalised to 1 / (4 pi) at isotropy.
fn cloud_hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = max(1.0 + g2 - 2.0 * g * c, 1e-4);
    return (1.0 - g2) / (4.0 * CLOUD_PI * d * sqrt(d));
}

// Integer hash of a lattice cell (wrapping u32 arithmetic).
fn cloud_hash_u(v: vec3<u32>) -> u32 {
    var h = v.x * 374761393u + v.y * 668265263u + v.z * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

// Three hashed values in [0, 1) for a lattice cell, wrapped to `period` cells.
fn cloud_hash3(c: vec3<i32>, period: i32) -> vec3<f32> {
    let p = vec3<i32>(period);
    let w = ((c % p) + p) % p;
    let u = vec3<u32>(w);
    let k = 1.0 / 4294967295.0;
    return vec3<f32>(
        f32(cloud_hash_u(u)) * k,
        f32(cloud_hash_u(u + vec3<u32>(7919u, 104729u, 1299709u))) * k,
        f32(cloud_hash_u(u.zxy + vec3<u32>(31u, 65537u, 3u))) * k,
    );
}

// Tiling Worley (cellular) noise: 1 - F1 in [0, 1], with `period` cells per tile.
fn cloud_worley(p: vec3<f32>, period: i32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = p - vec3<f32>(i);
    var d = 1e9;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = i + vec3<i32>(dx, dy, dz);
                let feature = cloud_hash3(c, period);
                let r = vec3<f32>(f32(dx), f32(dy), f32(dz)) + feature - f;
                d = min(d, dot(r, r));
            }
        }
    }
    return clamp(1.0 - sqrt(d), 0.0, 1.0);
}

// Tiling gradient (Perlin) noise in about [-1, 1], with `period` cells per tile.
fn cloud_perlin(p: vec3<f32>, period: i32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let ii = vec3<i32>(i);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let o = vec3<i32>(vec3<u32>(k, k >> 1u, k >> 2u) & vec3<u32>(1u));
        let g = cloud_hash3(ii + o, period) * 2.0 - vec3<f32>(1.0);
        let d = f - vec3<f32>(o);
        let w = vec3<f32>(
            select(1.0 - u.x, u.x, o.x == 1),
            select(1.0 - u.y, u.y, o.y == 1),
            select(1.0 - u.z, u.z, o.z == 1),
        );
        acc += dot(g, d) * w.x * w.y * w.z;
    }
    return acc;
}

// Three octaves of tiling Worley noise (weights 0.625, 0.25, 0.125) at `cells`,
// 2 * `cells` and 4 * `cells` cells per unit of `p`, which is in [0, 1)^3. The
// fbm the paper layers "like the standard Perlin fbm approach".
fn cloud_worley_fbm(p: vec3<f32>, cells: i32) -> f32 {
    let c = f32(cells);
    return cloud_worley(p * c, cells) * 0.625
        + cloud_worley(p * (2.0 * c), cells * 2) * 0.25
        + cloud_worley(p * (4.0 * c), cells * 4) * 0.125;
}

// Tiling Perlin fbm in [0, 1]: `octaves` octaves from `cells` cells per unit
// of `p`, each octave twice the frequency at half the weight.
fn cloud_perlin_fbm(p: vec3<f32>, cells: i32, octaves: i32) -> f32 {
    var acc = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var c = cells;
    for (var o = 0; o < octaves; o++) {
        acc += cloud_perlin(p * f32(c), c) * amp;
        norm += amp;
        amp *= 0.5;
        c *= 2;
    }
    // The normalised sum mostly spans about [-0.36, 0.36]; centre and widen
    // it so the 5th to 95th percentiles land near 0.25 and 0.75.
    return clamp(0.5 + 1.4 * acc / norm, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Cloud march core, shared by the panorama march (cloud_march.wgsl), the
// per-pixel view march (cloud_view_march.wgsl) and the cloud shadow map
// (cloud_shadow.wgsl). Textures, samplers and parameter blocks are arguments,
// so this file declares no bindings.

// CPU mirror: `CloudParams` in gfx/clouds.rs (800 bytes): fifty vec4s.
// Layers are six vec4s each: 0 planet/base/thickness/max-dist, 1 coverage/
// density/scale/detail, 2 wind/evolution/time, 3 type/weather-scale/
// weather-amount/curl, 4 stretch/wetness, 5 tint. Cells are two vec4s each:
// (x, z, radius, falloff) and (coverage, type, density, weight).
struct CloudParams {
    // xyz: camera world position (m), w: sea level (m).
    cam: vec4<f32>,
    // x: silver lining, y: ambient scale, z: panorama view steps, w: light steps.
    look: vec4<f32>,
    // xyz: albedo tint, w: powder strength.
    albedo: vec4<f32>,
    // xyz: sun tint, w: storm darkening.
    sun_tint: vec4<f32>,
    // xyz: ambient tint, w: precipitation.
    ambient_tint: vec4<f32>,
    // x: forward g, y: back g, z: octave-2 weight, w: octave-3 weight.
    phase: vec4<f32>,
    // x: octave attenuation, yzw: padding.
    scatter: vec4<f32>,
    // x: weather texture enabled, y/z: its size, w: padding.
    weather_tex: vec4<f32>,
    layers: array<vec4<f32>, 24>,
    cells: array<vec4<f32>, 16>,
    // Panorama only. x: refresh stride, y and z: texel offset, w: frame seed.
    refresh: vec4<f32>,
    // Panorama only. x, y: panorama size, z: 1 for a full refresh.
    panorama: vec4<f32>,
};

// CPU mirror: `ViewParams` in gfx/cloud_view.rs (240 bytes).
struct ViewParams {
    // Unjittered world-from-clip, and the previous frame's clip-from-world.
    inv_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    // xyz: camera world position, w: sea level (m).
    cam: vec4<f32>,
    // xyz: camera forward (world, unit).
    fwd: vec4<f32>,
    // As `CloudParams.layer`.
    layer: vec4<f32>,
    // x, y: render size (pixels), z, w: their reciprocals.
    screen: vec4<f32>,
    // x, y: resolve history size (full render size), z, w: march grid size (half res).
    res: vec4<f32>,
    // x: frame index, y: 1 when the history is invalid.
    state: vec4<f32>,
    // x: view march steps, the cap of the step count per ray.
    // y: distance growth of the step size per metre along the ray.
    march: vec4<f32>,
};

const CLOUD_EXTINCTION: f32 = 0.03;
// Scale from unit-normalised phase to radiance from a unit-irradiance sun.
const CLOUD_SUN_GAIN: f32 = 3.2;
// Distance over which cloud radiance takes on the sky colour, metres.
const CLOUD_AERIAL_M: f32 = 40000.0;
// Distance stored where a ray met no cloud: beyond any march or scene distance.
const CLOUD_NO_HIT: f32 = 1.0e7;
// Linear depth (metres) at or beyond which a pixel holds no geometry (the depth
// pass stores 65000 for sky).
const CLOUD_SKY_DEPTH: f32 = 60000.0;

// Entry and exit distances of the ray with the sphere of radius r centred at o.
// (-1, -1) when there is no hit.
fn cloud_sphere(o: vec3<f32>, d: vec3<f32>, r: f32) -> vec2<f32> {
    let b = dot(o, d);
    let c = dot(o, o) - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return vec2<f32>(-1.0, -1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

// Planet centre in the march's frame: straight below the camera, so the camera
// sits at radius rp + (cam.y - sea).
fn cloud_planet_centre(cam: vec4<f32>, layer: vec4<f32>) -> vec3<f32> {
    return vec3<f32>(0.0, layer.x + (cam.y - cam.w), 0.0);
}

// The ray's segment [t0, t1] inside the cloud layer: outside the bottom sphere
// and the ground, inside the top sphere, within the max distance. Returns
// (-1, -1) when the ray misses the layer. Downward rays from above are kept.
fn cloud_layer_span(o: vec3<f32>, dir: vec3<f32>, layer: vec4<f32>) -> vec2<f32> {
    let rp = layer.x;
    let rb = rp + layer.y;
    let rt = rb + layer.z;
    let outer = cloud_sphere(o, dir, rt);
    if outer.y <= 0.0 {
        return vec2<f32>(-1.0, -1.0);
    }
    var t0 = max(outer.x, 0.0);
    var t1 = outer.y;
    let inner = cloud_sphere(o, dir, rb);
    if inner.y > 0.0 {
        if length(o) < rb {
            t0 = max(t0, inner.y);
        } else {
            t1 = min(t1, inner.x);
        }
    }
    let ground = cloud_sphere(o, dir, rp);
    if ground.y > 0.0 && ground.x > 0.0 {
        t1 = min(t1, ground.x);
    }
    t1 = min(t1, layer.w);
    if t1 <= t0 {
        return vec2<f32>(-1.0, -1.0);
    }
    return vec2<f32>(t0, t1);
}

// Unit world direction through the centre of render-target pixel px (continuous
// pixel coordinates), with the unjittered view. Row 0 is ndc y = -1, as the
// scene targets are laid out.
fn cloud_view_ray(vp: ViewParams, px: vec2<f32>) -> vec3<f32> {
    let ndc = px / vp.screen.xy * 2.0 - 1.0;
    let w = vp.inv_vp * vec4<f32>(ndc, 0.5, 1.0);
    return normalize(w.xyz / w.w - vp.cam.xyz);
}

// Interleaved gradient noise in [0, 1), per pixel.
fn cloud_ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}
