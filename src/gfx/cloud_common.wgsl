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

// Tiling 2D value noise for the weather map: hashed lattice, wrapped to
// `period` cells, so any offset tiles seamlessly.
fn cloud_hash2_u(v: vec2<u32>) -> u32 {
    // The additive seed matters: without it the hash of the origin lattice
    // point is exactly 0, which digs a 0-valued hole in the weather noise at
    // every tile corner (the test cameras live near one).
    var h = v.x * 374761393u + v.y * 668265263u + 2654435761u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn cloud_value2_corner(c: vec2<i32>, per: vec2<i32>) -> f32 {
    let w = ((c % per) + per) % per;
    return f32(cloud_hash2_u(vec2<u32>(w))) / 4294967295.0;
}

fn cloud_value2(p: vec2<f32>, period: i32) -> f32 {
    let ip = vec2<i32>(floor(p));
    let f = p - vec2<f32>(ip);
    let u = f * f * (3.0 - 2.0 * f);
    let per = vec2<i32>(period);
    let a = cloud_value2_corner(ip, per);
    let b = cloud_value2_corner(ip + vec2<i32>(1, 0), per);
    let c = cloud_value2_corner(ip + vec2<i32>(0, 1), per);
    let d = cloud_value2_corner(ip + vec2<i32>(1, 1), per);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Three-octave tileable 2D fbm in [0, 1] for tile coordinates `p` in [0, 1)^2.
fn cloud_weather_noise(p: vec2<f32>) -> f32 {
    return cloud_value2(p * 4.0, 4) * 0.55
        + cloud_value2(p * 8.0, 8) * 0.3
        + cloud_value2(p * 16.0, 16) * 0.15;
}

// Two-octave variant for the secondary weather channels (type, wetness, top):
// they vary slowly, so the finest octave is wasted work.
fn cloud_weather_noise2(p: vec2<f32>) -> f32 {
    return cloud_value2(p * 4.0, 4) * 0.65 + cloud_value2(p * 8.0, 8) * 0.35;
}

// Base shape remapped with a soft threshold so that `coverage` of the noise
// range is filled. The ramp is 0.25 wide, so there are no hard plateaus.
fn cloud_coverage_shape(shape: f32, coverage: f32) -> f32 {
    if coverage <= 0.0 {
        return 0.0;
    }
    let thr = (1.0 - coverage) * 0.8;
    return smoothstep(thr, min(thr + 0.25, 1.0), shape);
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

// Three octaves of Worley noise (weights 0.625, 0.25, 0.125) at cell counts
// 4, 8 and 16 per unit of `p`, which is in [0, 1)^3.
fn cloud_worley_fbm(p: vec3<f32>) -> f32 {
    return cloud_worley(p * 4.0, 4) * 0.625
        + cloud_worley(p * 8.0, 8) * 0.25
        + cloud_worley(p * 16.0, 16) * 0.125;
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

// One slot of layer `li` (0..3) of `cp`.
fn cloud_layer_slot(cp: CloudParams, li: i32, slot: i32) -> vec4<f32> {
    return cp.layers[li * 6 + slot];
}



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

// The base weather at a world XZ for one layer (the expensive procedural
// noise or the developer texture): effective coverage, cloud type, wetness
// multiplier and top variation, without weather cells. The map drifts with
// the layer wind and evolves. Marches evaluate this twice per ray (entry and
// exit) and lerp, because it varies over kilometres, not metres.
fn cloud_weather_base(cp: CloudParams, weather_tex: texture_2d<f32>, wsamp: sampler,
    li: i32, world: vec3<f32>) -> vec4<f32> {
    let style = cloud_layer_slot(cp, li, 3);
    let drift = cloud_layer_slot(cp, li, 2);
    let shape = cloud_layer_slot(cp, li, 1);
    let wamt = style.z;
    var cov_n = 0.5;
    var typ_n = style.x;
    var wet_n = 0.5;
    var top_n = 0.5;
    if style.y > 0.0 {
        let t = drift.w;
        let wp = world.xz / style.y + drift.xy * (t / style.y)
            + vec2<f32>(drift.z, drift.z * 0.6) * t * 0.02;
        if cp.weather_tex.x > 0.5 {
            let tex = textureSampleLevel(weather_tex, wsamp, fract(wp), 0.0);
            cov_n = tex.r;
            typ_n = tex.g;
            wet_n = tex.b;
            top_n = tex.a;
        } else {
            cov_n = cloud_weather_noise(wp);
            typ_n = cloud_weather_noise2(wp + vec2<f32>(0.37, 0.73));
            wet_n = cloud_weather_noise2(wp + vec2<f32>(0.61, 0.19));
            top_n = cloud_weather_noise2(wp + vec2<f32>(0.13, 0.47));
        }
    }
    let cov = mix(shape.x, clamp(shape.x * (0.32 + 1.2 * cov_n), 0.0, 1.0), wamt);
    let typ = mix(style.x, clamp(typ_n * 1.2 - 0.1, 0.0, 1.0), wamt * 0.75);
    let wet = mix(1.0, 0.35 + 1.3 * wet_n, wamt);
    let top_var = mix(1.0, 0.7 + 0.45 * top_n, wamt);
    return vec4<f32>(cov, typ, wet, top_var);
}

// Blend the weather cells over a base weather at a world XZ (cheap: distance
// tests only). Cells live in world space, so moving a cell moves its weather.
fn cloud_weather_cells(cp: CloudParams, xz: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    var cov = base.x;
    var typ = base.y;
    var wet = base.z;
    for (var ci = 0; ci < 8; ci++) {
        let ca = cp.cells[ci * 2];
        let cb = cp.cells[ci * 2 + 1];
        if cb.w <= 0.0 || ca.z <= 0.0 {
            continue;
        }
        let d = distance(xz, ca.xy);
        let infl = cb.w * (1.0 - smoothstep(ca.z * (1.0 - ca.w), ca.z, d));
        if infl <= 0.0 {
            continue;
        }
        cov = mix(cov, cb.x, infl);
        typ = mix(typ, cb.y, infl);
        wet *= mix(1.0, cb.z, infl);
    }
    return vec4<f32>(cov, typ, wet, base.w);
}

// The full weather at a world point: base map plus cells. Used where a march
// needs the weather at one point only (shadow map, cloud-on-cloud dimming).
fn cloud_weather(cp: CloudParams, weather_tex: texture_2d<f32>, wsamp: sampler,
    li: i32, world: vec3<f32>) -> vec4<f32> {
    return cloud_weather_cells(cp, world.xz,
        cloud_weather_base(cp, weather_tex, wsamp, li, world));
}

// The column-top signal at a world point: a horizontal slice of the base
// volume at period 2.5 * scale in the layer's stretched, drifted frame.
fn cloud_col_at(shape_tex: texture_3d<f32>, samp: sampler, shp: vec4<f32>,
    drf: vec4<f32>, stw: vec4<f32>, world: vec3<f32>) -> f32 {
    let q = vec2<f32>(world.x * stw.x + drf.x * drf.w, world.z * stw.y + drf.y * drf.w);
    return textureSampleLevel(shape_tex, samp, vec3<f32>(q / (shp.z * 2.5), 0.37), 0.0).r;
}

// Per-column cloud top, as a height fraction, for effective coverage `cov`,
// type `ty`, weather top variation and the column signal `col` (a horizontal
// slice of the base volume at period 2.5 * scale, sampled twice per ray by
// the caller and lerped, so tops vary across the sky). Sheets flatten toward
// the layer top, towers reach it.
fn cloud_column_top(col: f32, cov: f32, ty: f32, top_var: f32) -> f32 {
    let tall = smoothstep(0.35, 0.75, col);
    var top = mix(0.5 + 0.5 * tall, 1.0, 0.7 * smoothstep(0.5, 1.0, cov));
    top = mix(top, 1.0, (1.0 - smoothstep(0.12, 0.38, ty)) * 0.8);
    top = mix(top, 1.0, smoothstep(0.62, 0.88, ty) * 0.5);
    return clamp(top * top_var, 0.15, 1.0);
}

// Extinction density (per metre, before the layer density scale) at a world
// point and height fraction h of layer `li`, given the weather at that point
// (see `cloud_weather`). The weather decides coverage, type and wetness; the
// 3D volumes only carve detail inside it. Wind shifts x and z (through the
// layer stretch), evolution scrolls the noise along its y axis, and curl
// bends the detail samples. Erosion is height-aware: inverted-Worley billows
// carve cauliflower lobes near cumulus tops, fine noise wisps the bases.
fn cloud_density(cp: CloudParams, shape_tex: texture_3d<f32>, detail_tex: texture_3d<f32>,
    samp: sampler, world: vec3<f32>, h: f32, li: i32, weather: vec4<f32>, col: f32) -> f32 {
    if h <= 0.0 || h >= 1.0 {
        return 0.0;
    }
    let shape_p = cloud_layer_slot(cp, li, 1);
    let cov_layer = shape_p.x;
    if cov_layer <= 0.0 {
        return 0.0;
    }
    let drift = cloud_layer_slot(cp, li, 2);
    let style = cloud_layer_slot(cp, li, 3);
    let stretch_p = cloud_layer_slot(cp, li, 4);
    let t = drift.w;
    let scale = shape_p.z;
    let cov = weather.x;
    if cov <= 0.001 {
        return 0.0;
    }
    let ty = weather.y;
    let w_cb = smoothstep(0.62, 0.88, ty);
    let w_stratus = 1.0 - smoothstep(0.12, 0.38, ty);
    let w_cumulus = clamp(1.0 - w_cb - w_stratus, 0.0, 1.0);
    // Bases undulate by column (most for towers, least for sheets): a planar
    // base renders as a featureless ceiling from below, an undulating one
    // catches light and shadow per column.
    let base_var = w_cumulus * 0.12 + w_cb * 0.18 + w_stratus * 0.03;
    let he = clamp(h + (col - 0.5) * base_var, 0.0, 1.0);
    // A cumulonimbus anvil spreads at the top: coverage widens near the top.

    var p = vec3<f32>(world.x * stretch_p.x + drift.x * t, world.y,
        world.z * stretch_p.y + drift.y * t);
    let evo = vec3<f32>(0.0, drift.z * t, 0.0);
    // Low-frequency Perlin-Worley at period scale: the cloud map. The y axis
    // is stretched (features 2.2x taller than wide) so columns stay coherent
    // from base to top instead of slicing into floating chunks.
    let base_uv = vec3<f32>(p.x / scale, p.y / (scale * 2.2) + evo.y, p.z / scale);
    let base_v = textureSampleLevel(shape_tex, samp, base_uv, 0.0);
    // Cheap empty test: the remapped shape never exceeds the identity remap
    // plus the height-gradient boost, and the anvil coverage boost is bounded
    // by the full `cov + 0.3 * w_cb`, so below that low edge minus the margin
    // the density is exactly zero.
    let cov_early = mix(cov, min(cov + 0.3, 1.0), w_cb);
    if base_v.r + 0.22 <= (1.0 - cov_early) * 0.8 {
        return 0.0;
    }
    // Finer base undulation from the Worley channel (features at scale/4):
    // the broad column signal alone is near-constant across a frame of
    // overhead deck and would still read as a flat ceiling.
    let he2 = clamp(he + (base_v.g - 0.5) * base_var * 1.4, 0.0, 1.0);
    let cov_h2 = mix(cov, min(cov + 0.3, 1.0), w_cb * smoothstep(0.8, 0.95, he2));
    let top = cloud_column_top(col, cov, ty, weather.w);
    if he2 > top {
        return 0.0;
    }
    let prof = cloud_profile(he2, top, ty);
    if prof <= 0.0 {
        return 0.0;
    }
    // Curl bends only the detail samples (after the cheap empty tests, so
    // empty space never pays for it): the base shape stays put while the
    // billow and erosion detail writhes.
    if style.w > 0.0 {
        let curl_v = textureSampleLevel(detail_tex, samp, p * (2.0 / scale) + evo, 0.0);
        p.x += (curl_v.g - 0.5) * style.w * scale * 0.15;
        p.z += (curl_v.b - 0.5) * style.w * scale * 0.15;
    }
    // Billows: Worley fbm (detail R) at period scale / 2, so the lobes are
    // large relative to the cloud. The carve is strongest near cumulus tops
    // (cauliflower) and weakest in sheets.
    let billow = textureSampleLevel(detail_tex, samp, p * (2.0 / scale) + evo, 0.0).r;
    let billow_w = smoothstep(0.35, 0.85, he2) * (1.0 - w_stratus * 0.6)
        * (0.4 + 0.6 * (1.0 - w_stratus));
    let lo = (1.0 - billow) * mix(0.35, 0.15, clamp(billow_w, 0.0, 1.0));
    let shaped_raw = cloud_remap(base_v.r, lo, 1.0, 0.0, 1.0);
    // Height gradient (Nubis): the threshold rises with height, most for
    // cumulus, so clouds root at their base and only strong columns tower;
    // sheets stay uniform and towers keep their anvil through the coverage
    // boost above. This is what makes flat, solid bases.
    let grad = w_cumulus * 0.3 + w_cb * 0.1 + w_stratus * 0.05;
    let shaped = clamp(shaped_raw + (0.55 - he2) * grad, 0.0, 1.0);
    let d = cloud_coverage_shape(shaped, cov_h2) * prof;
    if d <= 0.0 {
        return 0.0;
    }
    // Fine erosion at period scale / 12: wispy at the base and edges, gentler
    // inside billowing tops so the lobes stay solid. (Finer than this reads
    // as speckle and fur at cloud scale.)
    let fine = textureSampleLevel(detail_tex, samp, p * (12.0 / scale) + evo, 0.0).r;
    let erode = shape_p.w * 0.38
        * (1.0 + 0.3 * (1.0 - smoothstep(0.0, 0.3, he2)) - 0.35 * billow_w * smoothstep(0.3, 0.9, he2));
    return cloud_remap(d, fine * clamp(erode, 0.0, 1.0), 1.0, 0.0, 1.0)
        * shape_p.y * weather.z * stretch_p.z;
}

// Optical depth toward the sun from a point (planet frame, metres) through the
// part of layer `li` still ahead on the sun ray, over `steps` uniform samples
// between the ray's entry and exit of the layer shell. Zero when the point is
// inside the layer past the entry bracket or the ray misses. Used for the
// cloud-on-cloud term: a sample in a low layer dims by the layers above it.
fn cloud_layer_sun_tau(cp: CloudParams, shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, samp: sampler, local: vec3<f32>, sun: vec3<f32>,
    o: vec3<f32>, cam: vec3<f32>, li: i32, steps: u32, weather: vec4<f32>) -> f32 {
    let layer = cloud_layer_slot(cp, li, 0);
    if cloud_layer_slot(cp, li, 1).x <= 0.0 || steps == 0u {
        return 0.0;
    }
    let rb = layer.x + layer.y;
    let rt = rb + layer.z;
    let outer = cloud_sphere(local, sun, rt);
    if outer.y <= 0.0 {
        return 0.0;
    }
    let inner = cloud_sphere(local, sun, rb);
    var t0 = max(outer.x, 0.0);
    var t1 = outer.y;
    if inner.y > 0.0 {
        if length(local) < rb {
            t0 = max(t0, inner.x);
        } else {
            t1 = min(t1, inner.y);
        }
    }
    if t1 <= t0 {
        return 0.0;
    }
    let dt = (t1 - t0) / f32(steps);
    // Column signal once per light march (it varies over tens of kilometres).
    let shp = cloud_layer_slot(cp, li, 1);
    let drf = cloud_layer_slot(cp, li, 2);
    let stw = cloud_layer_slot(cp, li, 4);
    let start_world = cam + (local - o);
    let col_p = vec2<f32>(start_world.x * stw.x + drf.x * drf.w,
        start_world.z * stw.y + drf.y * drf.w);
    let col = textureSampleLevel(shape_tex, samp,
        vec3<f32>(col_p / (shp.z * 2.5), 0.37), 0.0).r;
    var tau = 0.0;
    for (var j = 0u; j < steps; j++) {
        let q = local + sun * (t0 + (f32(j) + 0.5) * dt);
        let h = (length(q) - rb) / layer.z;
        tau += cloud_density(cp, shape_tex, detail_tex, samp, cam + (q - o), h, li,
            weather, col) * CLOUD_EXTINCTION * dt;
        if tau > 7.0 {
            break;
        }
    }
    return tau;
}

// Optical depth toward the sun from a point inside layer `li` (planet frame):
// its own geometric light march (60% of the thickness) plus the layers above
// it, so high decks shadow the low ones (cloud-on-cloud shadows).
fn cloud_light_depth(cp: CloudParams, shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, samp: sampler, local: vec3<f32>, sun: vec3<f32>,
    o: vec3<f32>, cam: vec3<f32>, li: i32, weather: vec4<f32>, col: f32,
    up_weather: array<vec4<f32>, 4>) -> f32 {
    let layer = cloud_layer_slot(cp, li, 0);
    let steps = u32(cp.look.w);
    let rb = layer.x + layer.y;
    var tau = 0.0;
    var s = 0.0;
    var dt = layer.z * 0.06;
    for (var j = 0u; j < steps; j++) {
        let q = local + sun * (s + 0.5 * dt);
        let h = (length(q) - rb) / layer.z;
        tau += cloud_density(cp, shape_tex, detail_tex, samp, cam + (q - o), h, li,
            weather, col) * CLOUD_EXTINCTION * dt;
        s += dt;
        dt *= 1.6;
    }
    for (var lj = 0; lj < 4; lj++) {
        if lj == li {
            continue;
        }
        let above = cloud_layer_slot(cp, lj, 0);
        if above.y <= layer.y + layer.z * 0.5 {
            continue;
        }
        let up_steps = select(2u, 3u, above.z >= 1500.0);
        tau += cloud_layer_sun_tau(cp, shape_tex, detail_tex, samp, local, sun, o, cam,
            lj, up_steps, up_weather[lj]);
    }
    return tau;
}

// Two Henyey-Greenstein lobes (forward and back) at anisotropies `fwd`/`back`,
// blurred toward isotropy by `s` for the higher octaves.
fn cloud_lobes(c: f32, s: f32, cp: CloudParams) -> f32 {
    return mix(cloud_hg(c, cp.phase.x * s), cloud_hg(c, cp.phase.y * s), 0.3);
}

// Phase of the three multiple-scattering octaves at view-sun cosine `c`:
// each octave is blurred toward isotropy, with the silver-lining highlight
// on the first. Constant along one ray, so the march computes it once.
fn cloud_sun_phases(c: f32, cp: CloudParams) -> vec3<f32> {
    return vec3<f32>(
        cloud_lobes(c, 1.0, cp) + cp.look.x * cloud_hg(c, 0.95),
        cloud_lobes(c, 0.5, cp),
        cloud_lobes(c, 0.25, cp),
    );
}

// Multiple-scattering sun term from the per-ray octave phases, with the
// octave weights and attenuation from the look knobs.
fn cloud_sun_scatter(tau: f32, phases: vec3<f32>, cp: CloudParams) -> f32 {
    let a = cp.scatter.x;
    let sum = exp(-tau) * phases.x
        + cp.phase.z * exp(-tau * a) * phases.y
        + cp.phase.w * exp(-tau * a * a) * phases.z;
    return sum * CLOUD_SUN_GAIN;
}

// Result of one march through one layer, before aerial perspective (the
// compositing step applies it once). `front` is the distance along the ray
// where the transmittance first drops below 0.99, `back` the distance of the
// last sample that met cloud. Both are CLOUD_NO_HIT when no sample met cloud.
// `mean_t` is the weight-averaged distance of the absorbed light.
struct CloudHit {
    light: vec3<f32>,
    trans: f32,
    front: f32,
    back: f32,
    mean_t: f32,
};

// Composite up to four layer hits front-to-back in ray-entry order (the sort
// is what makes a camera between or above layers composite correctly).
fn cloud_composite_layers(hits_in: array<CloudHit, 4>, entries_in: array<f32, 4>) -> CloudHit {
    var hits = hits_in;
    var entries = entries_in;
    for (var i = 0; i < 3; i++) {
        for (var j = 0; j < 3 - i; j++) {
            if entries[j] > entries[j + 1] {
                let th = hits[j];
                hits[j] = hits[j + 1];
                hits[j + 1] = th;
                let te = entries[j];
                entries[j] = entries[j + 1];
                entries[j + 1] = te;
            }
        }
    }
    var light = vec3<f32>(0.0);
    var trans = 1.0;
    var wsum = 0.0;
    var tsum = 0.0;
    var front = CLOUD_NO_HIT;
    var back = CLOUD_NO_HIT;
    for (var i = 0; i < 4; i++) {
        let h = hits[i];
        light += trans * h.light;
        let w = trans * (1.0 - h.trans);
        wsum += w;
        tsum += w * h.mean_t;
        trans *= h.trans;
        if h.front < CLOUD_NO_HIT * 0.5 {
            if front >= CLOUD_NO_HIT * 0.5 {
                front = h.front;
            }
            back = max(back, h.back);
        }
    }
    let mean_t = select(0.0, tsum / max(wsum, 1e-6), wsum > 0.0);
    return CloudHit(light, trans, front, back, mean_t);
}

// Aerial perspective and the max-distance fade, applied once to a composited
// raw hit: distant cloud radiance takes on the sky colour, and everything
// fades out at the horizon distance.
fn cloud_apply_aerial(cp: CloudParams, atmo: AtmoParams, skyview: texture_2d<f32>,
    lut_samp: sampler, dir: vec3<f32>, hit: CloudHit) -> CloudHit {
    if hit.mean_t <= 0.0 {
        return hit;
    }
    let sun = atmo.sun_dir.xyz;
    let aerial = exp(-hit.mean_t / CLOUD_AERIAL_M);
    let tint = textureSampleLevel(skyview, lut_samp, atmo_skyview_uv(atmo, dir, sun), 0.0).rgb
        * atmo.camera.w;
    let light = hit.light * aerial + tint * (1.0 - aerial) * (1.0 - hit.trans);
    let max_dist = cloud_layer_slot(cp, 0, 0).w;
    let fade = 1.0 - smoothstep(0.5, 1.0, hit.mean_t / max(max_dist, 1.0));
    return CloudHit(light * fade, mix(1.0, hit.trans, fade), hit.front, hit.back, hit.mean_t);
}

// March one layer (`li`) between t0 and t1 along dir. `fine` is the step
// inside cloud, `coarse` the step through empty space (equal to `fine` for a
// uniform march), `budget` the most samples taken, `jitter` in [0, 1) offsets
// the first sample. Returns raw radiance before aerial perspective; the
// caller composites the layers and applies it once.
fn cloud_integrate_layer(cp: CloudParams, atmo: AtmoParams, shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, weather_tex: texture_2d<f32>, samp: sampler,
    wsamp: sampler, tlut: texture_2d<f32>, skyview: texture_2d<f32>, lut_samp: sampler,
    dir: vec3<f32>, t0: f32, t1: f32, fine: f32, coarse: f32, budget: u32, jitter: f32,
    amb_zenith: vec3<f32>, dist_growth: f32, li: i32) -> CloudHit {
    let cam = cp.cam.xyz;
    let layer = cloud_layer_slot(cp, li, 0);
    let rb = layer.x + layer.y;
    let o = cloud_planet_centre(cp.cam, layer);
    let sun = atmo.sun_dir.xyz;
    // Weather is evaluated twice per ray (entry and exit base weather, then
    // lerped per sample with cells applied exactly) instead of per density
    // sample: it varies over kilometres and the procedural noise dominates
    // the march cost. The cloud-on-cloud dimming reuses each upper layer's
    // entry weather for the whole ray.
    let entry_world = cam + dir * t0;
    let w_entry = cloud_weather_base(cp, weather_tex, wsamp, li, entry_world);
    let w_exit = cloud_weather_base(cp, weather_tex, wsamp, li, cam + dir * t1);
    // Column-top signal at entry and exit (same lerp as the weather).
    let shp_p = cloud_layer_slot(cp, li, 1);
    let drf_p = cloud_layer_slot(cp, li, 2);
    let stw_p = cloud_layer_slot(cp, li, 4);
    let col_entry = cloud_col_at(shape_tex, samp, shp_p, drf_p, stw_p, entry_world);
    let col_exit = cloud_col_at(shape_tex, samp, shp_p, drf_p, stw_p, cam + dir * t1);
    // The cell distance loop runs per sample; skip it entirely when no cell
    // is live (the common case) by testing the eight weights once per ray.
    var has_cells = false;
    for (var ci = 0; ci < 8; ci++) {
        has_cells = has_cells || cp.cells[ci * 2 + 1].w > 0.0;
    }
    var up_weather: array<vec4<f32>, 4>;
    for (var lj = 0; lj < 4; lj++) {
        let above = cloud_layer_slot(cp, lj, 0);
        if lj != li && above.y > layer.y + layer.z * 0.5
            && cloud_layer_slot(cp, lj, 1).x > 0.0 {
            up_weather[lj] = cloud_weather(cp, weather_tex, wsamp, lj, entry_world);
        } else {
            up_weather[lj] = vec4<f32>(0.0);
        }
    }
    // Fine steps through the layer; coarse steps through empty space, with a
    // jittered rewind onto the entry bracket. When `dist_growth > 0`, step size
    // scales gently with distance `t` so near/inside views keep fine steps
    // while far rays reach the 60 km horizon within budget.
    let fine0 = fine * (1.0 + t0 * dist_growth);
    var t = t0 + jitter * min(fine0, max(t1 - t0, 0.0));
    var prev_t = t0;
    var trans = 1.0;
    var radiance = vec3<f32>(0.0);
    let adaptive = coarse > fine * 1.001;
    var fine_mode = !adaptive;
    var empty = 0u;
    var wsum = 0.0;
    var tsum = 0.0;
    var front = CLOUD_NO_HIT;
    var back = CLOUD_NO_HIT;
    let cos_sun = dot(dir, sun);
    // Sun phases are constant along the ray; computed at the first sample
    // worth lighting, so rays that miss the cloud never pay for them.
    var sun_phases = vec3<f32>(0.0);
    var have_phases = false;
    for (var i = 0u; i < budget; i++) {
        if t >= t1 || trans < 0.025 {
            break;
        }
        let dist_scale = 1.0 + t * dist_growth;
        let fine_t = fine * dist_scale;
        let coarse_t = coarse * dist_scale;
        let local = o + dir * t;
        let r = length(local);
        let h = (r - rb) / layer.z;
        let world = cam + dir * t;
        let wfrac = clamp((t - t0) / max(t1 - t0, 1.0), 0.0, 1.0);
        var weather = mix(w_entry, w_exit, wfrac);
        if (has_cells) {
            weather = cloud_weather_cells(cp, world.xz, weather);
        }
        let col = mix(col_entry, col_exit, wfrac);
        let d = cloud_density(cp, shape_tex, detail_tex, samp, world, h, li, weather, col);
        if !fine_mode {
            if d > 0.0 {
                fine_mode = true;
                if i > 0u {
                    t = max(prev_t + jitter * fine_t, t0);
                    continue;
                }
            } else {
                prev_t = t;
                t += coarse_t;
                continue;
            }
        }
        if d <= 0.0 {
            if adaptive {
                empty += 1u;
                if empty > 4u {
                    fine_mode = false;
                    empty = 0u;
                }
            }
            prev_t = t;
            t += fine_t;
            continue;
        }
        empty = 0u;
        let sig = d * CLOUD_EXTINCTION;
        let step = exp(-sig * fine_t);
        let w = trans * (1.0 - step);
        // The sun term is skipped where the sample carries almost no weight.
        var sun_l = vec3<f32>(0.0);
        let tint = cloud_layer_slot(cp, li, 5).rgb;
        let hc = clamp(h, 0.0, 1.0);
        // Precipitation darkens bases; storm darkening dims through the depth.
        let base_dark = 1.0 - cp.ambient_tint.w * 0.5 * (1.0 - smoothstep(0.0, 0.35, hc));
        let storm_f = 1.0 - cp.sun_tint.w * 0.45 * (1.0 - 0.6 * hc);
        if w > 0.008 {
            if !have_phases {
                sun_phases = cloud_sun_phases(cos_sun, cp);
                have_phases = true;
            }
            let tau_l = cloud_light_depth(cp, shape_tex, detail_tex, samp, local, sun,
                o, cam, li, weather, col, up_weather);
            let tr = atmo_transmittance(atmo, tlut, lut_samp, r * 0.001, dot(local, sun) / r);
            // Beer-powder: thin edges scatter more forward than they absorb.
            let powder = mix(1.0, 1.0 - exp(-2.0 * sig * fine_t), cp.albedo.w);
            sun_l = atmo.sun_irradiance.rgb * tr
                * cloud_sun_scatter(tau_l, sun_phases, cp) * powder
                * cp.sun_tint.rgb * cp.albedo.rgb * tint * base_dark * storm_f;
        }
        // Sky ambient, lifted at the base by a neutral ground-bounce term so
        // undersides read grey instead of navy-black (the zenith sky alone is
        // deep blue and dim), and shaded by local density so opaque decks
        // keep structure where the sun term is fully absorbed.
        let ambient = (amb_zenith * cp.look.y * mix(0.85, 1.0, hc)
                + vec3<f32>(0.35, 0.34, 0.32) * 0.22 * (1.0 - hc))
            * mix(1.25, 0.55, clamp(d * 0.8, 0.0, 1.0))
            * cp.ambient_tint.rgb * cp.albedo.rgb * tint * base_dark * storm_f;
        radiance += w * (sun_l + ambient);
        wsum += w;
        tsum += w * t;
        trans *= step;
        if front >= CLOUD_NO_HIT && trans < 0.99 {
            front = t;
        }
        back = t;
        prev_t = t;
        t += fine_t;
    }

    let mean_t = select(0.0, tsum / max(wsum, 1e-6), wsum > 0.0);
    return CloudHit(radiance, trans, front, back, mean_t);
}

// Sun transmittance through every cloud layer above a ground point (world
// space, on the sea-level plane): the product over layers of each layer's
// transmittance along the sun ray, so a high deck shadows through a low one.
// The lowest live layer gets `steps` samples; higher layers get half, since
// the shadow map only needs their dimming.
fn cloud_sun_transmittance(cp: CloudParams, shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, weather_tex: texture_2d<f32>, samp: sampler,
    wsamp: sampler, ground: vec3<f32>, sun: vec3<f32>, steps: u32) -> f32 {
    let o = cloud_planet_centre(cp.cam, cloud_layer_slot(cp, 0, 0));
    let local = o + (ground - cp.cam.xyz);
    var trans = 1.0;
    for (var li = 0; li < 4; li++) {
        let layer_steps = select(max(steps / 2u, 2u), steps, li == 0);
        let weather = cloud_weather(cp, weather_tex, wsamp, li, ground);
        let tau = cloud_layer_sun_tau(cp, shape_tex, detail_tex, samp, local, sun, o,
            cp.cam.xyz, li, layer_steps, weather);
        trans *= exp(-tau);
        if trans < 0.001 {
            break;
        }
    }
    return trans;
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
