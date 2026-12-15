// Cloud layer maths shared by the passes that march the layers (panorama
// march, view march, shadow map). Prepended after cloud_common.wgsl. Every
// function here reads the pass's `cp` uniform (`var<uniform> cp:
// CloudParams`) directly: the block holds dynamically indexed layer and cell
// arrays, and passing it by value copied all 800 bytes into local memory on
// every call, which made the march several times slower.

// Layers thinner than this (metres) render as a sheet (`cloud_sheet_layer`)
// instead of being marched.
const CLOUD_SHEET_M: f32 = 1500.0;

// One slot of layer `li` (0..3) of `cp`.
fn cloud_layer_slot(li: i32, slot: i32) -> vec4<f32> {
    return cp.layers[li * 6 + slot];
}

// The base weather at a world XZ for one layer: effective coverage, cloud
// type, wetness multiplier and top variation, without weather cells. One
// bilinear fetch of the weather texture (the developer map, or the
// procedural map baked once on the CPU, CloudWeatherMap::procedural), so
// marches evaluate it exactly at every sample. The map drifts with the layer
// wind and evolves.
fn cloud_weather_base(weather_tex: texture_2d<f32>, wsamp: sampler,
    li: i32, world: vec3<f32>) -> vec4<f32> {
    let style = cloud_layer_slot(li, 3);
    let drift = cloud_layer_slot(li, 2);
    let shape = cloud_layer_slot(li, 1);
    let wamt = style.z;
    var cov_n = 0.5;
    var typ_n = style.x;
    var wet_n = 0.5;
    var top_n = 0.5;
    if style.y > 0.0 {
        let t = drift.w;
        let wp = world.xz / style.y + drift.xy * (t / style.y)
            + vec2<f32>(drift.z, drift.z * 0.6) * t * 0.02;
        let tex = textureSampleLevel(weather_tex, wsamp, fract(wp), 0.0);
        cov_n = tex.r;
        typ_n = tex.g;
        wet_n = tex.b;
        top_n = tex.a;
    }
    let cov = mix(shape.x, clamp(shape.x * (0.32 + 1.2 * cov_n), 0.0, 1.0), wamt);
    let typ = mix(style.x, clamp(typ_n * 1.2 - 0.1, 0.0, 1.0), wamt * 0.75);
    let wet = mix(1.0, 0.35 + 1.3 * wet_n, wamt);
    let top_var = mix(1.0, 0.7 + 0.45 * top_n, wamt);
    return vec4<f32>(cov, typ, wet, top_var);
}

// Blend the weather cells over the base weather of layer `li` at a world XZ
// (cheap: distance tests only). Cells live in world space, so moving a cell
// moves its weather. A sheet layer (thinner than `CLOUD_SHEET_M`) takes only
// the coverage a cell clears: a storm cell would otherwise fill a cirrus
// sheet into a flat disc.
fn cloud_weather_cells(li: i32, xz: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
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
    if cloud_layer_slot(li, 0).z < CLOUD_SHEET_M {
        return vec4<f32>(min(cov, base.x), base.y, base.z, base.w);
    }
    return vec4<f32>(cov, typ, wet, base.w);
}

// The full weather at a world point: base map plus cells. Used where a march
// needs the weather at one point only (shadow map, cloud-on-cloud dimming).
fn cloud_weather(weather_tex: texture_2d<f32>, wsamp: sampler,
    li: i32, world: vec3<f32>) -> vec4<f32> {
    return cloud_weather_cells(li, world.xz,
        cloud_weather_base(weather_tex, wsamp, li, world));
}

// Per-column cloud top, as a height fraction, for effective coverage `cov`,
// type `ty`, weather top variation and the column signal `col` (a horizontal
// slice of the base volume at period 2.5 * scale, sampled twice per ray by
// the caller and lerped, so tops vary across the sky). Sheets flatten toward
// the layer top, towers reach it.
fn cloud_column_top(col: f32, cov: f32, ty: f32, top_var: f32) -> f32 {
    let tall = smoothstep(0.35, 0.75, col);
    var top = mix(0.5 + 0.5 * tall, 1.0, 0.35 * smoothstep(0.5, 1.0, cov));
    top = mix(top, 1.0, (1.0 - smoothstep(0.12, 0.38, ty)) * 0.8);
    top = mix(top, 1.0, smoothstep(0.62, 0.88, ty) * 0.5);
    return clamp(top * top_var, 0.15, 1.0);
}

// Extinction density (per metre, before the layer density scale) at a world
// point and height fraction h of layer `li`, given the weather at that point
// (see `cloud_weather`). The weather decides coverage, type and wetness; the
// 3D volumes only carve detail inside it. Wind shifts x and z (through the
// layer stretch), evolution scrolls the noise along its y axis, and curl
// bends the fine erosion samples. The noise frame is rotated off the world
// axes so the 4-cell base tile does not read as a square grid of blobs.
// Erosion is height-aware: inverted-Worley billows carve cauliflower lobes
// near cumulus tops, fine noise wisps the bases and edges.
//
// `fine_lod` scales the detail volume: the curl warp, the billows at period
// scale / 3 and the wispy erosion at period scale / 20. Marches fade it out
// as their step grows past the features' sampled size: distant samples then
// cost the base and column fetches only, stay temporally stable instead of
// aliasing into grit, and the march gets cheaper toward the horizon.
// `fine_lod <= 0` skips the detail volume entirely and uses the base volume's
// 8- and 16-cell Worley channels as free billows instead.
// Samples are ordered cheapest-exit first: the weather coverage, then one
// base fetch with an exact empty bound, and only then the column signal and
// the detail fetches, so empty space costs one or two fetches.
fn cloud_density(shape_tex: texture_3d<f32>, detail_tex: texture_3d<f32>,
    samp: sampler, world: vec3<f32>, h: f32, li: i32, weather: vec4<f32>,
    fine_lod: f32) -> f32 {
    if h <= 0.0 || h >= 1.0 {
        return 0.0;
    }
    let shape_p = cloud_layer_slot(li, 1);
    let cov = weather.x;
    if shape_p.x <= 0.0 || cov <= 0.001 {
        return 0.0;
    }
    let drift = cloud_layer_slot(li, 2);
    let style = cloud_layer_slot(li, 3);
    let stretch_p = cloud_layer_slot(li, 4);
    let t = drift.w;
    let scale = shape_p.z;
    let ty = weather.y;
    let w_cb = smoothstep(0.62, 0.88, ty);
    let w_stratus = 1.0 - smoothstep(0.12, 0.38, ty);
    let w_cumulus = clamp(1.0 - w_cb - w_stratus, 0.0, 1.0);
    let p0 = vec3<f32>(world.x * stretch_p.x + drift.x * t, world.y,
        world.z * stretch_p.y + drift.y * t);
    // Fixed rotation of the noise frame (cos/sin of 0.55 rad): breaks the
    // world-axis alignment of the tiled base cells without a fetch.
    let p = vec3<f32>(p0.x * 0.8525245 - p0.z * 0.5226872, p0.y,
        p0.x * 0.5226872 + p0.z * 0.8525245);
    let evo = vec3<f32>(0.0, drift.z * t, 0.0);
    // Low-frequency Perlin-Worley at period scale: the cloud map. The y axis
    // is stretched (features 2.2x taller than wide) so columns stay coherent
    // from base to top instead of slicing into floating chunks.
    let base_v = textureSampleLevel(shape_tex, samp,
        vec3<f32>(p.x / scale, p.y / (scale * 2.2) + evo.y, p.z / scale), 0.0);
    // Height gradient (Nubis): the threshold rises with height, most for
    // cumulus, so clouds root at their base and only strong columns tower.
    let grad = w_cumulus * 0.3 + w_cb * 0.1 + w_stratus * 0.05;
    // Exact empty bound: the shaped value never exceeds `base + 0.55 * grad`
    // (the billow remap only lowers it) and the coverage never exceeds the
    // anvil-boosted `cov_early`, so below this the density is exactly zero.
    let cov_early = mix(cov, min(cov + 0.3, 1.0), w_cb);
    if base_v.r + 0.55 * grad <= (1.0 - cov_early) * 0.8 {
        return 0.0;
    }
    // Column signal (a horizontal slice of the base volume at 2.5x the
    // period): per-column tops and base undulation.
    let col = textureSampleLevel(shape_tex, samp, vec3<f32>(p.xz / (scale * 2.5), 0.37), 0.0).r;
    // Bases undulate by column (most for towers, least for sheets), plus a
    // finer undulation from the Worley channel, so an overhead deck catches
    // light and shadow per column instead of reading as a flat ceiling.
    let base_var = w_cumulus * 0.12 + w_cb * 0.18 + w_stratus * 0.03;
    let he = clamp(h + (col - 0.5) * base_var + (base_v.g - 0.5) * base_var * 1.4, 0.0, 1.0);
    let top = cloud_column_top(col, cov, ty, weather.w);
    if he > top {
        return 0.0;
    }
    let prof = cloud_profile(he, top, ty);
    if prof <= 0.0 {
        return 0.0;
    }
    // A cumulonimbus anvil spreads at the top: coverage widens there.
    let cov_h = mix(cov, min(cov + 0.3, 1.0), w_cb * smoothstep(0.8, 0.95, he));
    let scale_out = shape_p.y * weather.z * stretch_p.z;
    // Billows: the detail volume's Worley fbm at period scale / 3 carves the
    // rounded cauliflower lobes. When detail LOD is off, the base volume's
    // 8- and 16-cell Worley channels blend into a free stand-in.
    let billow_w = smoothstep(0.3, 0.85, he) * (1.0 - 0.7 * w_stratus);
    var pd = p;
    var billow = clamp(base_v.b * 0.6 + base_v.a * 0.4, 0.0, 1.0);
    if fine_lod > 0.05 {
        let detail_w = smoothstep(0.05, 0.3, fine_lod);
        // Curl bends the detail samples: the base shape stays put while the
        // billows and wispy erosion writhe.
        if style.w > 0.0 && detail_w > 0.01 {
            let curl_v = textureSampleLevel(detail_tex, samp, p * (2.0 / scale) + evo, 0.0);
            let warp = style.w * scale * 0.12 * detail_w;
            pd.x += (curl_v.g - 0.5) * warp;
            pd.z += (curl_v.b - 0.5) * warp;
        }
        let billow_detail = textureSampleLevel(detail_tex, samp, pd * (3.0 / scale) + evo, 0.0).r;
        billow = mix(billow, billow_detail, detail_w);
    }
    let lo = (1.0 - billow) * mix(0.3, 0.18, billow_w);
    let shaped = clamp(cloud_remap(base_v.r, lo, 1.0, 0.0, 1.0) + (0.55 - he) * grad, 0.0, 1.0);
    let d = cloud_coverage_shape(shaped, cov_h) * prof;
    if d <= 0.0 {
        return 0.0;
    }
    // Fine erosion at period scale / 20: wispy at the base and the edges,
    // gentler inside billowing tops so the lobes stay crisp and solid.
    let erode = shape_p.w * 0.5 * fine_lod
        * (1.0 + 0.5 * (1.0 - smoothstep(0.0, 0.3, he)) - 0.4 * billow_w * smoothstep(0.3, 0.9, he));
    if erode <= 1e-4 {
        return d * scale_out;
    }
    let fine = textureSampleLevel(detail_tex, samp, pd * (20.0 / scale) + evo, 0.0).r;
    return cloud_remap(d, fine * clamp(erode, 0.0, 1.0), 1.0, 0.0, 1.0) * scale_out;
}
// Optical depth toward the sun from a point (planet frame, metres) through the
// part of layer `li` still ahead on the sun ray, over `steps` uniform samples
// between the ray's entry and exit of the layer shell. Zero when the point is
// inside the layer past the entry bracket or the ray misses. Used for the
// cloud-on-cloud term: a sample in a low layer dims by the layers above it.
fn cloud_layer_sun_tau(shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, samp: sampler, local: vec3<f32>, sun: vec3<f32>,
    o: vec3<f32>, cam: vec3<f32>, li: i32, steps: u32, weather: vec4<f32>, base_only: bool) -> f32 {
    let layer = cloud_layer_slot(li, 0);
    if cloud_layer_slot(li, 1).x <= 0.0 || steps == 0u {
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
    var tau = 0.0;
    for (var j = 0u; j < steps; j++) {
        let q = local + sun * (t0 + (f32(j) + 0.5) * dt);
        let h = (length(q) - rb) / layer.z;
        tau += cloud_density(shape_tex, detail_tex, samp, cam + (q - o), h, li,
            weather, select(1.0, 0.0, base_only)) * CLOUD_EXTINCTION * dt;
        if tau > 7.0 {
            break;
        }
    }
    return tau;
}

// Optical depth toward the sun from a point inside layer `li` (planet frame):
// its own geometric light march (60% of the thickness) plus the layers above
// it, so high decks shadow the low ones (cloud-on-cloud shadows).
fn cloud_light_depth(shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, samp: sampler, local: vec3<f32>, sun: vec3<f32>,
    o: vec3<f32>, cam: vec3<f32>, li: i32, weather: vec4<f32>,
    weather_tex: texture_2d<f32>, wsamp: sampler, has_cells: bool) -> f32 {
    let layer = cloud_layer_slot(li, 0);
    let steps = u32(cp.look.w);
    let rb = layer.x + layer.y;
    var tau = 0.0;
    var s = 0.0;
    var dt = layer.z * 0.06;
    for (var j = 0u; j < steps; j++) {
        let q = local + sun * (s + 0.5 * dt);
        let h = (length(q) - rb) / layer.z;
        // Full detail for the first two steps (the self-shadowing of the
        // billows next to the sample), base shape and free billows beyond:
        // the far light steps only need the cloud mass's optical depth.
        let fine_lod = select(1.0, 0.0, j >= 2u);
        tau += cloud_density(shape_tex, detail_tex, samp, cam + (q - o), h, li,
            weather, fine_lod) * CLOUD_EXTINCTION * dt;
        s += dt;
        dt *= 1.6;
    }
    for (var lj = 0; lj < 4; lj++) {
        if lj == li {
            continue;
        }
        let above = cloud_layer_slot(lj, 0);
        if above.y <= layer.y + layer.z * 0.5 || cloud_layer_slot(lj, 1).x <= 0.0 {
            continue;
        }
        // The upper layer's weather straight above this sample (along the sun
        // ray the upper deck is reached within a few kilometres, well inside
        // one weather feature).
        let world = cam + (local - o);
        var up_w = cloud_weather_base(weather_tex, wsamp, lj, world);
        if has_cells {
            up_w = cloud_weather_cells(lj, world.xz, up_w);
        }
        // A nearly clear upper layer would cost its march for almost no
        // extinction; skip it.
        if up_w.x <= 0.06 {
            continue;
        }
        let up_steps = select(1u, 2u, above.z >= 1500.0);
        tau += cloud_layer_sun_tau(shape_tex, detail_tex, samp, local, sun, o, cam,
            lj, up_steps, up_w, true);
    }
    return tau;
}

// Two Henyey-Greenstein lobes (forward and back) at anisotropies `fwd`/`back`,
// blurred toward isotropy by `s` for the higher octaves.
fn cloud_lobes(c: f32, s: f32) -> f32 {
    return mix(cloud_hg(c, cp.phase.x * s), cloud_hg(c, cp.phase.y * s), 0.3);
}

// Phase of the three multiple-scattering octaves at view-sun cosine `c`:
// each octave is blurred toward isotropy, with the silver-lining highlight
// on the first. Constant along one ray, so the march computes it once.
fn cloud_sun_phases(c: f32) -> vec3<f32> {
    return vec3<f32>(
        cloud_lobes(c, 1.0) + cp.look.x * cloud_hg(c, 0.95),
        cloud_lobes(c, 0.5),
        cloud_lobes(c, 0.25),
    );
}

// Multiple-scattering sun term from the per-ray octave phases, with the
// octave weights and attenuation from the look knobs. Deep inside a thick
// deck the octaves die out exponentially, but sunlight diffuses through it
// far more slowly: the two-stream diffuse transmission 1 / (1 + 0.75 (1 - g)
// tau), with g = 0.85, scattered isotropically, carries what the octaves
// miss. Without it an overcast base is lit only by the blue zenith sky.
fn cloud_sun_scatter(tau: f32, phases: vec3<f32>) -> f32 {
    let a = cp.scatter.x;
    let oct3 = exp(-tau * a * a);
    let diffuse = max(1.0 / (1.0 + 0.11 * tau) - oct3, 0.0) * (0.5 / (4.0 * CLOUD_PI));
    let sum = exp(-tau) * phases.x
        + cp.phase.z * exp(-tau * a) * phases.y
        + cp.phase.w * oct3 * phases.z
        + diffuse;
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
fn cloud_apply_aerial(atmo: AtmoParams, skyview: texture_2d<f32>,
    lut_samp: sampler, dir: vec3<f32>, hit: CloudHit) -> CloudHit {
    if hit.mean_t <= 0.0 {
        return hit;
    }
    let sun = atmo.sun_dir.xyz;
    let aerial = exp(-hit.mean_t / CLOUD_AERIAL_M);
    let tint = textureSampleLevel(skyview, lut_samp, atmo_skyview_uv(atmo, dir, sun), 0.0).rgb
        * atmo.camera.w;
    let light = hit.light * aerial + tint * (1.0 - aerial) * (1.0 - hit.trans);
    let max_dist = cloud_layer_slot(0, 0).w;
    let fade = 1.0 - smoothstep(0.5, 1.0, hit.mean_t / max(max_dist, 1.0));
    return CloudHit(light * fade, mix(1.0, hit.trans, fade), hit.front, hit.back, hit.mean_t);
}

// Radiance scattered toward the camera per unit opacity by one cloud sample
// of layer `li` at `local` (planet frame), height fraction `h`, density `d`
// and optical depth `step_tau` across the sample: the multiple-scattering sun
// term through the cloud above it (only when `lit`), plus sky ambient lifted
// at the base by a neutral ground-bounce term so undersides read grey rather
// than navy-black, and shaded by local density so opaque decks keep structure
// where the sun term is fully absorbed. Precipitation darkens bases; storm
// darkening dims through the depth.
fn cloud_shade(atmo: AtmoParams, shape_tex: texture_3d<f32>, detail_tex: texture_3d<f32>,
    weather_tex: texture_2d<f32>, samp: sampler, wsamp: sampler, tlut: texture_2d<f32>,
    lut_samp: sampler, local: vec3<f32>, o: vec3<f32>, h: f32, d: f32, step_tau: f32, li: i32,
    weather: vec4<f32>, has_cells: bool, sun_phases: vec3<f32>, amb_zenith: vec3<f32>,
    lit: bool) -> vec3<f32> {
    let cam = cp.cam.xyz;
    let sun = atmo.sun_dir.xyz;
    let tint = cloud_layer_slot(li, 5).rgb;
    let hc = clamp(h, 0.0, 1.0);
    let base_dark = 1.0 - cp.ambient_tint.w * 0.5 * (1.0 - smoothstep(0.0, 0.35, hc));
    let storm_f = 1.0 - cp.sun_tint.w * 0.45 * (1.0 - 0.6 * hc);
    let colour = cp.albedo.rgb * tint * base_dark * storm_f;
    var sun_l = vec3<f32>(0.0);
    if lit {
        let r = length(local);
        let tau_l = cloud_light_depth(shape_tex, detail_tex, samp, local, sun, o, cam, li,
            weather, weather_tex, wsamp, has_cells);
        let tr = atmo_transmittance(atmo, tlut, lut_samp, r * 0.001, dot(local, sun) / r);
        // Beer-powder: thin edges scatter more forward than they absorb.
        let powder = mix(1.0, 1.0 - exp(-2.0 * step_tau), cp.albedo.w);
        sun_l = atmo.sun_irradiance.rgb * tr * cloud_sun_scatter(tau_l, sun_phases) * powder
            * cp.sun_tint.rgb;
    }
    let ambient = (amb_zenith * cp.look.y * mix(0.85, 1.0, hc)
            + vec3<f32>(0.35, 0.34, 0.32) * 0.22 * (1.0 - hc))
        * mix(1.25, 0.55, clamp(d * 0.8, 0.0, 1.0)) * cp.ambient_tint.rgb;
    return (sun_l + ambient) * colour;
}

// Whether any weather cell is live (the per-sample cell loop is skipped
// otherwise, which is the common case).
fn cloud_has_cells() -> bool {
    var has_cells = false;
    for (var ci = 0; ci < 8; ci++) {
        has_cells = has_cells || cp.cells[ci * 2 + 1].w > 0.0;
    }
    return has_cells;
}

// A thin layer (thinner than `CLOUD_SHEET_M`: cirrus, altostratus, thin
// altocumulus) as a sheet: one density sample where the ray crosses the
// layer's mid-height shell, integrated over the path length through the layer
// at that angle. A thin layer's features are 2D at any distance, so this is
// what a full march would converge to, and it cannot alias into streaks at
// grazing angles, where a march over a 60 km span would need hundreds of
// samples. `t0`/`t1` bound the ray's span inside the layer.
fn cloud_sheet_layer(atmo: AtmoParams, shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, weather_tex: texture_2d<f32>, samp: sampler,
    wsamp: sampler, tlut: texture_2d<f32>, lut_samp: sampler, dir: vec3<f32>, t0: f32,
    t1: f32, amb_zenith: vec3<f32>, li: i32) -> CloudHit {
    let empty = CloudHit(vec3<f32>(0.0), 1.0, CLOUD_NO_HIT, CLOUD_NO_HIT, 0.0);
    let cam = cp.cam.xyz;
    let layer = cloud_layer_slot(li, 0);
    let o = cloud_planet_centre(cp.cam, layer);
    let mid = cloud_sphere(o, dir, layer.x + layer.y + 0.5 * layer.z);
    var tm = mid.x;
    if tm < t0 || tm > t1 {
        tm = mid.y;
    }
    if tm < t0 || tm > t1 {
        tm = 0.5 * (t0 + t1);
    }
    let local = o + dir * tm;
    let world = cam + dir * tm;
    let has_cells = cloud_has_cells();
    var weather = cloud_weather_base(weather_tex, wsamp, li, world);
    if has_cells {
        weather = cloud_weather_cells(li, world.xz, weather);
    }
    let d = cloud_density(shape_tex, detail_tex, samp, world, 0.5, li, weather, 1.0);
    if d <= 0.0 {
        return empty;
    }
    let cos_v = abs(dot(dir, normalize(local)));
    // Grazing paths are capped at about 6.7x the thickness: a real sheet is
    // not a perfect slab, and an uncapped path saturates its opacity into
    // hard, stair-stepped edges near the horizon.
    let path = min(t1 - t0, layer.z / max(cos_v, 0.15));
    let sig = d * CLOUD_EXTINCTION;
    let trans = exp(-sig * path);
    let w = 1.0 - trans;
    let phases = cloud_sun_phases(dot(dir, atmo.sun_dir.xyz));
    // The powder term sees the sheet's own thickness, not the grazing path.
    let light = w * cloud_shade(atmo, shape_tex, detail_tex, weather_tex, samp, wsamp, tlut,
        lut_samp, local, o, 0.5, d, sig * layer.z, li, weather, has_cells, phases, amb_zenith,
        true);
    return CloudHit(light, trans, tm, tm, tm);
}

// March one layer (`li`) between t0 and t1 along dir. `fine` is the step
// inside cloud, `coarse` the step through empty space (equal to `fine` for a
// uniform march), `budget` the most samples taken, `jitter` in [0, 1) offsets
// the first sample. Returns raw radiance before aerial perspective; the
// caller composites the layers and applies it once.
fn cloud_integrate_layer(atmo: AtmoParams, shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, weather_tex: texture_2d<f32>, samp: sampler,
    wsamp: sampler, tlut: texture_2d<f32>, skyview: texture_2d<f32>, lut_samp: sampler,
    dir: vec3<f32>, t0: f32, t1: f32, fine: f32, coarse: f32, budget: u32, jitter: f32,
    amb_zenith: vec3<f32>, dist_growth: f32, li: i32) -> CloudHit {
    let cam = cp.cam.xyz;
    let layer = cloud_layer_slot(li, 0);
    let rb = layer.x + layer.y;
    let o = cloud_planet_centre(cp.cam, layer);
    let sun = atmo.sun_dir.xyz;
    // The weather is fetched exactly at every sample (one bilinear lookup):
    // interpolating it along the ray invents the coverage in between and
    // smears features along grazing rays.
    // The cell distance loop runs per sample; skip it entirely when no cell
    // is live (the common case) by testing the eight weights once per ray.
    let has_cells = cloud_has_cells();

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
        var weather = cloud_weather_base(weather_tex, wsamp, li, world);
        if has_cells {
            weather = cloud_weather_cells(li, world.xz, weather);
        }
        // Detail LOD from the step length: the fine erosion is period scale
        // / 20 (cells about scale/80), so detail is kept below scale/165 and
        // faded out by scale/65. Far samples then drop to the base and column
        // fetches with free billows: clean and cheap.
        let layer_scale = cloud_layer_slot(li, 1).z;
        let fine_lod = 1.0 - smoothstep(layer_scale * 0.006, layer_scale * 0.015, fine_t);
        let d = cloud_density(shape_tex, detail_tex, samp, world, h, li, weather, fine_lod);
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
        if w > 0.008 && !have_phases {
            sun_phases = cloud_sun_phases(cos_sun);
            have_phases = true;
        }
        radiance += w * cloud_shade(atmo, shape_tex, detail_tex, weather_tex, samp, wsamp,
            tlut, lut_samp, local, o, h, d, sig * fine_t, li, weather, has_cells, sun_phases,
            amb_zenith, w > 0.008);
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
fn cloud_sun_transmittance(shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, weather_tex: texture_2d<f32>, samp: sampler,
    wsamp: sampler, ground: vec3<f32>, sun: vec3<f32>, steps: u32) -> f32 {
    let o = cloud_planet_centre(cp.cam, cloud_layer_slot(0, 0));
    let local = o + (ground - cp.cam.xyz);
    var trans = 1.0;
    for (var li = 0; li < 4; li++) {
        let layer_steps = select(max(steps / 2u, 2u), steps, li == 0);
        let weather = cloud_weather(weather_tex, wsamp, li, ground);
        let tau = cloud_layer_sun_tau(shape_tex, detail_tex, samp, local, sun, o,
            cp.cam.xyz, li, layer_steps, weather, li != 0);
        trans *= exp(-tau);
        if trans < 0.001 {
            break;
        }
    }
    return trans;
}

