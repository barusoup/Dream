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

// Depth of the last `cloud_density` sample inside its cloud's base shape,
// 0 at the uneroded boundary to 1 in the core (the coverage remap before
// erosion; Nubis's "dimensional profile"). The march reads it right after
// its own density call, before the light march overwrites it.
var<private> cloud_core: f32 = 0.0;
// Angle one output pixel spans (radians), set by the pass before it marches
// (0 where nothing is projected to pixels, e.g. the shadow map).
var<private> cloud_pix: f32 = 0.0;
// Width (metres) one pixel spans at the current view sample: the march sets
// it per sample, and the light march, which runs next to that sample, keeps
// it, so its detail matches what the view resolves there.
var<private> cloud_foot: f32 = 0.0;

// Detail-volume frequency of the erosion, in periods per base period: the
// erosion fbm's 2-, 4- and 8-cell octaves then have features of about
// scale / 80, / 160 and / 320 (110, 56 and 28 m at the cumulus scale), the
// size of the cauliflower lumps of real cumulus. Where a pixel spans more
// than about 1.5 detail texels the erosion switches to a copy at a quarter
// of the frequency (CLOUD_DETAIL_FAR), so distant clouds keep billows at a
// size the screen resolves instead of aliasing into moire.
const CLOUD_DETAIL_FREQ: f32 = 40.0;
const CLOUD_DETAIL_FAR: f32 = 0.25;
// Texels across the detail volume (DETAIL_SIZE in clouds.rs).
const CLOUD_DETAIL_TEXELS: f32 = 32.0;
// Curl-noise frequency in periods per base period (swirls about scale / 12).
const CLOUD_CURL_FREQ: f32 = 4.0;
// Mean of the erosion fbm: distant samples, which skip the detail fetch,
// erode by it so a cloud keeps its size and density as it recedes.
const CLOUD_ERODE_MEAN: f32 = 0.5;
// Density gain of marched layers over sheets (saturating at 1).
const CLOUD_MARCH_GAIN: f32 = 1.6;
// Vertical stretch of the base noise: features a little taller than wide, so
// towers stay coherent without extruding into walls.
const CLOUD_BASE_VSTRETCH: f32 = 1.3;

// Base altitudes (m) over which a sheet layer turns from water cloud
// (altostratus, altocumulus) to ice cloud (cirrus, cirrostratus): above about
// 4.5 km a thin layer is ice, and ice cloud looks nothing like water cloud.
const CLOUD_ICE_ALT: f32 = 4500.0;
// Extinction of ice cloud relative to water cloud of the same density
// setting. Cirrus has an optical depth of about 0.03 to 1 (a cumulus 10 to
// 100): a veil the sky shows through, not an opaque white sheet.
const CLOUD_ICE_THIN: f32 = 0.04;

// Whether layer `li` renders as ice cloud: a sheet (thinner than
// `CLOUD_SHEET_M`) based at or above `CLOUD_ICE_ALT`.
fn cloud_layer_is_ice(li: i32) -> bool {
    let layer = cloud_layer_slot(li, 0);
    return layer.z < CLOUD_SHEET_M && layer.y >= CLOUD_ICE_ALT;
}

// Density of an ice sheet (cirrus, cirrostratus) at a world point and height
// fraction `h`, already scaled by CLOUD_ICE_THIN. The paper renders its cirro
// and alto clouds not by marching but as tiling, scrolling 2D textures:
// continuous fields of soft haze laced with fine, crossing ice fibres and
// small brighter tufts, with no billowing outline. This builds such a field
// procedurally, in a frame along and across the wind (fall streaks of ice
// crystals are drawn out by wind shear into fibres):
//
// - bands: the base shape stretched along the wind, its edges broken up by
//   the smooth curl noise rather than the base's billows, through a wide
//   coverage ramp, so a band fades into a thin veil and then clear sky;
// - fields: a low-frequency read scales the local coverage, so cirrus
//   gathers in fields with clear sky between them;
// - fibres: the curl field's x component (a derivative of Perlin noise, with
//   none of Worley noise's rings, which a stretch turns into wood grain)
//   sampled about 8x longer along the wind than across it, in three octaves,
//   plus a second family turned off the wind so strands cross; all gently
//   bent so they curve together; the band is read at a point dragged along
//   the wind by the fibres, so its rim frays into trailing strands;
// - tufts: small unstretched puffs of the erosion fbm, the brighter heads
//   that cirrus strands trail from;
// - a soft vertical profile.
//
// The fibre octaves fade to their mean as a pixel grows wider than their
// texels across the wind (`cloud_foot`), so distant cirrus turns into a
// smooth veil instead of aliasing.
fn cloud_ice_density(shape_tex: texture_3d<f32>, detail_tex: texture_3d<f32>,
    samp: sampler, world: vec3<f32>, h: f32, li: i32, weather: vec4<f32>, fibres: bool) -> f32 {
    let layer = cloud_layer_slot(li, 0);
    let shape_p = cloud_layer_slot(li, 1);
    let drift = cloud_layer_slot(li, 2);
    let style = cloud_layer_slot(li, 3);
    let stretch_p = cloud_layer_slot(li, 4);
    let t = drift.w;
    let scale = shape_p.z;
    let cov = weather.x;
    let evo_y = drift.z * t;
    // Wind frame, advected with the wind.
    var wd = drift.xy;
    if dot(wd, wd) < 1e-6 {
        wd = vec2<f32>(1.0, 0.0);
    }
    wd = normalize(wd);
    let xz = world.xz + drift.xy * t;
    let along = dot(xz, wd);
    var across = dot(xz, vec2<f32>(-wd.y, wd.x));
    let fib_w = scale * 0.04;
    // A gentle bend that varies along the strands and only slowly across
    // them, so strands curve together like combed hair. The bend must change
    // by less than a metre per metre across the wind: faster, neighbouring
    // strands cross and fold into wood-grain swirls.
    let bend = textureSampleLevel(detail_tex, samp,
        vec3<f32>(along / (scale * 3.0), across / (scale * 5.0), 0.31 + evo_y * 0.5), 0.0).gb
        * 2.0 - 1.0;
    across += (bend.x + 0.5 * bend.y) * scale * 0.09 * (0.5 + style.w);
    let texel = fib_w / CLOUD_DETAIL_TEXELS;
    let foot = cloud_foot / texel;
    // Fibres, zero-mean. Without `fibres` (cloud-on-cloud dimming, the
    // shadow map) they take their mean: their shadow on the clouds below
    // would print the strands onto them.
    var fibc = 0.0;
    if fibres {
        var fib = 0.0;
        var wsum = 0.0;
        for (var k = 0; k < 3; k++) {
            let f = exp2(f32(k) * 1.3);
            // The fbm's cells are 4 to 16 texels wide: an octave fades once a
            // pixel spans a few texels across the fibres.
            let lod = 1.0 - smoothstep(3.0, 8.0, foot * f);
            let w = 1.0 / f;
            var n = 0.5;
            if lod > 0.0 {
                n = mix(0.5, textureSampleLevel(detail_tex, samp,
                    vec3<f32>(along * f / (fib_w * 8.0), across * f / fib_w,
                        0.6 + 0.29 * f32(k) + evo_y), 0.0).g, lod);
            }
            fib += n * w;
            wsum += w;
        }
        fibc = fib / wsum - 0.5;
        // A second, coarser family about 25 degrees off the wind.
        let lod_x = 1.0 - smoothstep(3.0, 8.0, foot * 0.7);
        if lod_x > 0.0 {
            let ca = along * 0.906 + across * 0.423;
            let cc = across * 0.906 - along * 0.423;
            let nx = textureSampleLevel(detail_tex, samp,
                vec3<f32>(ca / (fib_w * 1.4 * 10.0), cc / (fib_w * 1.4), 0.17 + evo_y), 0.0).g;
            fibc += (nx - 0.5) * 0.4 * lod_x;
        }
    }
    // Bands, read at a point dragged along the wind by the fibres:
    // neighbouring strands are dragged by different amounts, so a band's rim
    // frays into trailing strands of uneven length (mares' tails).
    let ea = along - fibc * scale * 0.2;
    // The layer's stretch (below 1 lengthens) lengthens the bands further.
    let lengthen = mix(1.0, min(stretch_p.x, stretch_p.y), 0.5);
    let band = textureSampleLevel(shape_tex, samp,
        vec3<f32>(ea * lengthen / (scale * 3.0), 0.41 + evo_y * 0.5 + h * 0.05,
            across / (scale * 1.1)), 0.0).r;
    // Smooth edge break-up: the curl noise has no billows.
    let edge = textureSampleLevel(detail_tex, samp,
        vec3<f32>(ea / (scale * 0.9), across / (scale * 0.45), 0.83 + evo_y), 0.0).gb - 0.5;
    // Fields: a low-frequency read scales the local coverage.
    let big = textureSampleLevel(shape_tex, samp,
        vec3<f32>(xz.x / (scale * 4.1) + 0.37, 0.53 + evo_y * 0.3, xz.y / (scale * 4.1)),
        0.0).r;
    let cov_l = cov * mix(0.35, 1.35, smoothstep(0.25, 0.8, big));
    let shape = band + (edge.x + 0.6 * edge.y) * 0.45;
    let env = smoothstep(1.0 - cov_l - 0.2, min(1.0 - cov_l + 0.6, 1.2), shape);
    if env <= 0.0 {
        return 0.0;
    }
    // Tufts: small puffs, unstretched.
    var tuft = 0.0;
    if fibres {
        let lod_t = 1.0 - smoothstep(2.0, 6.0, cloud_foot / (scale * 0.12 / CLOUD_DETAIL_TEXELS));
        if lod_t > 0.0 {
            let r = textureSampleLevel(detail_tex, samp,
                vec3<f32>(ea / (scale * 0.2), across / (scale * 0.12), 0.05 + evo_y), 0.0).r;
            tuft = smoothstep(0.55, 0.85, r) * lod_t;
        }
    }
    // Streaks of thicker ice with thinner ice between them, over a haze
    // that thickens toward a band's core.
    let streak = clamp(0.5 + fibc * 1.8, 0.0, 1.0);
    let haze = env * sqrt(env);
    let d = haze * (0.35 + 0.9 * streak) + 0.5 * env * tuft;
    let prof = smoothstep(0.0, 0.3, h) * (1.0 - smoothstep(0.6, 1.0, h));
    cloud_core = 0.0;
    return d * prof * shape_p.y * weather.z * stretch_p.z * CLOUD_ICE_THIN;
}

// Extinction density (per metre, before CLOUD_EXTINCTION) at a world point
// and height fraction h of layer `li`, given the weather at that point (see
// `cloud_weather`). The paper's sampler:
//
// 1. Base shape: the base volume's R, the Perlin-Worley noise dilated by its
//    low-frequency Worley fbm and equalised (cloud_noise_base.wgsl).
// 2. Height gradient: multiplied by the per-type height profile (stratus,
//    cumulus, cumulonimbus blended by the weather's cloud type), with
//    per-column tops and base undulation, so rounded tops come from the noise
//    rather than a cut.
// 3. Coverage: `remap(base, 1 - c, 1, 0, 1)` with `c` the coverage times the
//    height profile, so only the strongest `c` of the shape survives and
//    clouds taper into domes toward their tops; scaled down at low coverage
//    (`mix(0.5, 1, c)` rather than the paper's `c`, which left fair-weather
//    cumulus too thin): sparse fields grow smaller, softer clouds while dense
//    fields merge into thick ones.
// 4. Erosion: the detail fbm, bent by curl noise, is subtracted relative to
//    the peak density (`remap(d, erode * peak, peak, 0, peak)`); it is used
//    as is at the base (wispy strands) and inverted above (round billows).
// 5. Density over altitude: bases thin and wispy, tops dense.
//
// Wind shifts x and z (through the layer stretch), evolution scrolls the
// noise along its y axis, and the noise frame is rotated off the world axes.
// `fine_lod` in [0, 1] fades the detail fetches out as the march step grows
// past their features: distant samples then erode by the fbm's mean, stay
// temporally stable instead of aliasing into grit, and cost the base and
// column fetches only. Samples are ordered cheapest-exit first: the weather
// coverage, one base fetch with an exact empty bound (the coarse march's
// isosurface test), then the column signal and the detail fetches.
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
    if cloud_layer_is_ice(li) {
        return cloud_ice_density(shape_tex, detail_tex, samp, world, h, li, weather,
            fine_lod > 0.02);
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
    // The noise's vertical axis is altitude in the layer, not world y: the
    // layer is a shell around the planet, and sampling at world y would sweep
    // the noise vertically across a shell with distance (70 m at 30 km), which
    // draws rings around the zenith in a sheet and stretches distant clouds
    // into streaks.
    let layer0 = cloud_layer_slot(li, 0);
    let p0 = vec3<f32>(world.x * stretch_p.x + drift.x * t, layer0.y + h * layer0.z,
        world.z * stretch_p.y + drift.y * t);
    // Fixed rotation of the noise frame (cos/sin of 0.55 rad): breaks the
    // world-axis alignment of the tiled base cells without a fetch.
    let p = vec3<f32>(p0.x * 0.8525245 - p0.z * 0.5226872, p0.y,
        p0.x * 0.5226872 + p0.z * 0.8525245);
    let evo = vec3<f32>(0.0, drift.z * t, 0.0);
    // The vertical period follows the layer depth as well as the scale: a
    // period much taller than the layer leaves the noise nearly constant with
    // height inside it, so a deck reads as a 2D pattern extruded upward
    // (vertical walls at every gap, pillars at grazing views).
    let y_period = min(scale * CLOUD_BASE_VSTRETCH, layer0.z * 2.0);
    let base_v = textureSampleLevel(shape_tex, samp,
        vec3<f32>(p.x / scale, p.y / y_period + evo.y, p.z / scale), 0.0);
    // A cumulonimbus anvil spreads at the top: coverage widens there.
    let cov_max = mix(cov, min(cov + 0.3, 1.0), w_cb);
    // Exact empty bound: the profile never exceeds 1, so a base at or below
    // the widest coverage threshold is empty at every height.
    if base_v.r <= 1.0 - cov_max {
        return 0.0;
    }
    // Column signal (a horizontal slice of the base volume at 2.5x the
    // period): per-column tops and base undulation.
    let col = textureSampleLevel(shape_tex, samp, vec3<f32>(p.xz / (scale * 2.5), 0.37), 0.0).r;
    // Bases undulate a little by column (most for towers, least for sheets)
    // and with the 8-cell Worley channel, so an overhead deck catches light
    // per cell while the condensation level stays visibly flat.
    let base_var = w_cumulus * 0.06 + w_cb * 0.1 + w_stratus * 0.02;
    let he = clamp(h + (col - 0.5) * base_var + (base_v.b - 0.5) * base_var, 0.0, 1.0);
    let top = cloud_column_top(col, cov, ty, weather.w);
    if he > top {
        return 0.0;
    }
    let prof = cloud_profile(he, top, ty);
    if prof <= 0.0 {
        return 0.0;
    }
    let cov_h = mix(cov, cov_max, smoothstep(0.75, 0.92, he));
    // The profile scales the coverage rather than the shape: at a height
    // where the profile is p, the strongest `cov * p` of the (equalised)
    // base survives, so each cloud's cross-section tapers toward its top and
    // base into lumpy domes. Scaling the shape instead leaves a dense deck
    // filled to just below its column top: flat plateaus with vertical walls.
    let cov_p = cov_h * prof;
    var d = cloud_coverage_remap(base_v.r, cov_p);
    if d <= 0.0 {
        return 0.0;
    }
    cloud_core = d / mix(0.5, 1.0, cov_p);
    // Erosion. Above the base the fbm is inverted, so it eats the gaps
    // between Worley cells and leaves packed round billows; at the base it is
    // used as is, which leaves wispy strands.
    let invert = smoothstep(0.0, 0.12, he);
    var hf = CLOUD_ERODE_MEAN;
    if fine_lod > 0.02 {
        var pd = p;
        // Curl bends the erosion samples (strongest at the base, where
        // turbulence shreds the cloud): the base shape stays put while the
        // edges swirl.
        if style.w > 0.0 {
            let curl_v = textureSampleLevel(detail_tex, samp, p * (CLOUD_CURL_FREQ / scale) + evo,
                0.0).gb * 2.0 - 1.0;
            let warp = style.w * scale * 0.03 * (1.3 - 0.6 * he);
            pd.x += curl_v.x * warp;
            pd.z += curl_v.y * warp;
        }
        // Pixel footprint in near-detail texels picks the frequency: near,
        // a blend, then the far copy, which fades to the mean once even its
        // texels are under a pixel.
        let texel = scale / (CLOUD_DETAIL_FREQ * CLOUD_DETAIL_TEXELS);
        let foot = cloud_foot / texel;
        let far_w = smoothstep(1.5, 2.5, foot);
        var fine = 0.0;
        if far_w < 1.0 {
            fine = textureSampleLevel(detail_tex, samp, pd * (CLOUD_DETAIL_FREQ / scale) + evo,
                0.0).r;
        }
        if far_w > 0.0 {
            let far = textureSampleLevel(detail_tex, samp,
                pd * (CLOUD_DETAIL_FREQ * CLOUD_DETAIL_FAR / scale) + evo, 0.0).r;
            fine = mix(fine, far, far_w);
        }
        let lod = fine_lod * (1.0 - smoothstep(6.0, 12.0, foot));
        hf = mix(CLOUD_ERODE_MEAN, fine, lod);
    }
    let hf_mod = mix(hf, 1.0 - hf, invert);
    // The erosion threshold is relative to the cloud's peak density, as in
    // the paper (which erodes the shape before scaling it by coverage), so
    // the detail carves the whole body into billows rather than a thin outer
    // shell. Stratus erodes more gently (a sheet with soft texture).
    let peak = mix(0.5, 1.0, cov_p);
    let erode = hf_mod * shape_p.w * mix(0.6, 1.0, 1.0 - w_stratus) * peak;
    d = cloud_remap(d, erode, peak, 0.0, peak);
    // The ramp is not steepened further: a saturated interior shades like a
    // solid (smooth plaster-like light with a hard terminator), while the
    // density varying through the body is what gives real cloud its soft,
    // mottled light.
    if layer0.z >= CLOUD_SHEET_M {
        d = min(d * CLOUD_MARCH_GAIN, 1.0);
    }
    // Density over altitude (the paper's "density increases over altitude"):
    // wispy bottoms, dense tops.
    let dens_h = mix(0.45, 1.0, smoothstep(0.0, 0.45, he));
    return d * dens_h * shape_p.y * weather.z * stretch_p.z;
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

// Fixed lateral offsets of the light cone samples (unit-length directions;
// their components along the sun ray only shift a sample a little along it).
const CLOUD_CONE: array<vec3<f32>, 6> = array<vec3<f32>, 6>(
    vec3<f32>(0.38, -0.62, 0.69),
    vec3<f32>(-0.85, 0.21, 0.48),
    vec3<f32>(0.12, 0.93, -0.35),
    vec3<f32>(0.71, 0.14, -0.69),
    vec3<f32>(-0.41, -0.77, -0.49),
    vec3<f32>(-0.23, 0.48, 0.85),
);
// Half-width of the light cone per metre along the sun ray.
const CLOUD_CONE_SPREAD: f32 = 0.3;

// Optical depth toward the sun from a point inside layer `li` (planet frame),
// sampled as in the paper: `cp.look.w` samples in a cone toward the sun, the
// spacing doubling per step and the lateral offset widening with
// distance, which smooths the banding of a few samples and weights the
// lighting with neighbouring density (a soft ambient-occlusion look); then
// one long sample far along the ray to catch the shadow of distant cloud.
// The first two samples carry full detail (the billows shadowing their
// neighbours) unless `cheap` is set, which the view march sets once the ray's
// opacity passes 0.15 (light behind that is mostly hidden) and the panorama
// always. The layers above
// add their extinction along the sun ray (cloud-on-cloud shadows). Rain
// clouds absorb more (the weather's wetness times the precipitation).
fn cloud_light_depth(shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, samp: sampler, local: vec3<f32>, sun: vec3<f32>,
    o: vec3<f32>, cam: vec3<f32>, li: i32, weather: vec4<f32>,
    weather_tex: texture_2d<f32>, wsamp: sampler, has_cells: bool, cheap: bool) -> f32 {
    let layer = cloud_layer_slot(li, 0);
    // A thin ice sheet barely shades itself: one sample stands for its depth.
    let ice = cloud_layer_is_ice(li);
    let steps = select(min(u32(cp.look.w), 6u), 1u, ice);
    let rb = layer.x + layer.y;
    var tau = 0.0;
    var s = 0.0;
    // Short first steps resolve billows shadowing their neighbours; with few
    // steps (the panorama's two) the first step stretches so the cone still
    // reaches about a quarter of the layer depth (the steps double, so n
    // steps span 2^n - 1 first steps).
    var dt = max(clamp(layer.z * 0.016, 25.0, 60.0),
        layer.z * 0.24 / (exp2(f32(steps)) - 1.0));
    for (var j = 0u; j < steps; j++) {
        let reach = s + 0.5 * dt;
        let q = local + sun * reach + CLOUD_CONE[j] * (reach * CLOUD_CONE_SPREAD);
        let h = (length(q) - rb) / layer.z;
        let fine_lod = select(0.0, 1.0, j < 2u && !cheap);
        tau += cloud_density(shape_tex, detail_tex, samp, cam + (q - o), h, li,
            weather, fine_lod) * CLOUD_EXTINCTION * dt;
        s += dt;
        dt *= 2.0;
    }
    // The long-distance sample: one base-shape sample standing for the
    // stretch from the cone's end out to three times its reach.
    if !ice {
        let far = s * 3.0;
        let qf = local + sun * (0.5 * (s + far));
        let hf = (length(qf) - rb) / layer.z;
        tau += cloud_density(shape_tex, detail_tex, samp, cam + (qf - o), hf, li, weather, 0.0)
            * CLOUD_EXTINCTION * (far - s);
    }
    tau *= 1.0 + 1.5 * cp.ambient_tint.w * clamp(weather.z - 0.5, 0.0, 1.5);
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
// miss. Without it an overcast base is lit only by the blue zenith sky. The
// two-stream result holds for a wide slab; an isolated cloud loses most of
// that diffuse light through its sides, so its bases stay grey. `slab` in
// [0, 1] weights the term (from the coverage: 0.2 for scattered cumulus up
// to 1 for an overcast deck).
fn cloud_sun_scatter(tau: f32, phases: vec3<f32>, slab: f32) -> f32 {
    let a = cp.scatter.x;
    let oct3 = exp(-tau * a * a);
    let diffuse = max(1.0 / (1.0 + 0.11 * tau) - oct3, 0.0) * (0.5 / (4.0 * CLOUD_PI));
    let sum = exp(-tau) * phases.x
        + cp.phase.z * exp(-tau * a) * phases.y
        + cp.phase.w * oct3 * phases.z
        + diffuse * slab;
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

// Length over which a sample's own density sets its in-scatter probability
// (the powder term), metres.
const CLOUD_POWDER_M: f32 = 150.0;

// Radiance scattered toward the camera per unit opacity by one cloud sample
// of layer `li` at `local` (planet frame), height fraction `h` and density
// `d`, for a view ray at cosine `cos_vs` to the sun. The paper's model:
//
// - Beer's law through the cloud toward the sun (the cone light march), with
//   the multiple-scattering octaves carrying the light that a single Beer
//   term loses (only when `lit`; `cheap` lightens the light march).
// - Henyey-Greenstein forward and back lobes plus the silver-lining lobe
//   (per-ray `sun_phases`).
// - The powdered-sugar effect: a point deep in cloud gathers in-scattered
//   light from all around it, a point at a sunlit surface or a thin edge
//   does not, so the rims of billows darken and the crevices between them
//   glow. The probability follows the optical depth toward the sun (and the
//   sample's own density over CLOUD_POWDER_M for wisps), and the effect fades
//   as the view turns toward the sun, where forward scattering dominates.
//   `resolve` in [0, 1] scales it by how well the march step resolves a rim
//   (about 1 / extinction deep): with long steps the first sample inside a
//   cloud lands at the surface or well inside it in jumps across the image,
//   and the depth-keyed term would draw those jumps as contour bands.
// - Ambient sky light that grows with height in the layer (bases see less
//   sky, more so under a fuller deck), with a neutral ground bounce at the
//   base so undersides read grey rather than navy-black.
// - Precipitation darkens bases; storm darkening dims through the depth.
fn cloud_shade(atmo: AtmoParams, shape_tex: texture_3d<f32>, detail_tex: texture_3d<f32>,
    weather_tex: texture_2d<f32>, samp: sampler, wsamp: sampler, tlut: texture_2d<f32>,
    lut_samp: sampler, local: vec3<f32>, o: vec3<f32>, h: f32, d: f32, core: f32, cos_vs: f32,
    li: i32,
    weather: vec4<f32>, has_cells: bool, sun_phases: vec3<f32>, amb_zenith: vec3<f32>,
    lit: bool, cheap: bool, resolve: f32) -> vec3<f32> {
    let cam = cp.cam.xyz;
    let sun = atmo.sun_dir.xyz;
    let tint = cloud_layer_slot(li, 5).rgb;
    let hc = clamp(h, 0.0, 1.0);
    let base_dark = 1.0 - cp.ambient_tint.w * 0.5 * (1.0 - smoothstep(0.0, 0.35, hc));
    let storm_f = 1.0 - cp.sun_tint.w * 0.45 * (1.0 - 0.6 * hc);
    let colour = cp.albedo.rgb * tint * base_dark * storm_f;
    let powder_len = min(CLOUD_POWDER_M, cloud_layer_slot(li, 0).z * 0.5);
    let in_scatter = 1.0 - exp(-2.0 * d * CLOUD_EXTINCTION * powder_len);
    var sun_l = vec3<f32>(0.0);
    if lit {
        let r = length(local);
        let tau_l = cloud_light_depth(shape_tex, detail_tex, samp, local, sun, o, cam, li,
            weather, weather_tex, wsamp, has_cells, cheap);
        let tr = atmo_transmittance(atmo, tlut, lut_samp, r * 0.001, dot(local, sun) / r);
        // The paper's powder term, 1 - exp(-2 d), on the optical depth toward
        // the sun: a sample just inside a sunlit surface has gathered little
        // in-scattered light. The visible samples of a billow seen head-on lie
        // as deep toward the sun as toward the eye, so its centre stays bright,
        // while a view ray grazing its rim stays shallow: dark rims that model
        // the round lobes. Thin wisps (low local density) darken too.
        let view_w = clamp(cp.albedo.w * 1.6, 0.0, 1.0) * mix(0.3, 1.0, 0.5 - 0.5 * cos_vs)
            * resolve;
        let powder = mix(1.0, (1.0 - exp(-2.0 * tau_l)) * mix(0.5, 1.0, in_scatter), view_w);
        let slab = mix(0.2, 1.0, smoothstep(0.55, 0.95, weather.x));
        sun_l = atmo.sun_irradiance.rgb * tr * cloud_sun_scatter(tau_l, sun_phases, slab)
            * powder * cp.sun_tint.rgb;
    }
    let amb_floor = mix(0.55, 0.3, clamp(weather.x, 0.0, 1.0));
    let amb_h = mix(amb_floor, 1.0, pow(hc, 0.7));
    let ambient = (amb_zenith * cp.look.y * amb_h
            + vec3<f32>(0.35, 0.34, 0.32) * 0.22 * (1.0 - hc))
        * mix(0.7, 1.0, in_scatter) * mix(1.0, 0.3, smoothstep(0.0, 0.7, core))
        * cp.ambient_tint.rgb;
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
// altocumulus) as a sheet: the mean density of three heights where the ray
// crosses the layer's mid-height shell, integrated over the path length
// through the layer at that angle. A thin layer's features are 2D at any distance, so this is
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
    let ice = cloud_layer_is_ice(li);
    let cos_v = abs(dot(dir, normalize(local)));
    // A pixel's footprint on the shell grows by 1/cos toward the horizon;
    // ice fibres are fine enough to alias on that long axis.
    cloud_foot = tm * cloud_pix / select(1.0, sqrt(max(cos_v, 0.1)), ice);
    var weather = cloud_weather_base(weather_tex, wsamp, li, world);
    if has_cells {
        weather = cloud_weather_cells(li, world.xz, weather);
    }
    // Three heights through the sheet: the profile tapers each cloudlet's
    // cross-section toward its base and top, so the mean density (the column
    // depth over the thickness) is thickest at a cloudlet's middle and falls
    // off smoothly to its rim, where a single mid-height sample would jump
    // from clear to opaque and cut the cloudlets out flat.
    let d_mid = cloud_density(shape_tex, detail_tex, samp, world, 0.5, li, weather, 1.0);
    let core = select(0.0, cloud_core, d_mid > 0.0);
    var d = d_mid;
    // Ice sheets have no height structure to average (their fibres are 2D).
    if !ice {
        d = (d_mid
            + cloud_density(shape_tex, detail_tex, samp, world, 0.25, li, weather, 1.0)
            + cloud_density(shape_tex, detail_tex, samp, world, 0.75, li, weather, 1.0))
            * (1.0 / 3.0);
    }
    if d <= 0.0 {
        return empty;
    }
    // Grazing paths are capped at about 6.7x the thickness: a real sheet is
    // not a perfect slab, and an uncapped path saturates its opacity into
    // hard, stair-stepped edges near the horizon.
    let path = min(t1 - t0, layer.z / max(cos_v, 0.15));
    let sig = d * CLOUD_EXTINCTION;
    let trans = exp(-sig * path);
    let w = 1.0 - trans;
    let phases = cloud_sun_phases(dot(dir, atmo.sun_dir.xyz));
    let light = w * cloud_shade(atmo, shape_tex, detail_tex, weather_tex, samp, wsamp, tlut,
        lut_samp, local, o, 0.5, d, core, dot(dir, atmo.sun_dir.xyz), li, weather, has_cells,
        phases, amb_zenith, true, false, select(1.0, 0.0, ice));
    return CloudHit(light, trans, tm, tm, tm);
}

// March one layer (`li`) between t0 and t1 along dir. `fine` is the step
// inside cloud, `coarse` the step through empty space (equal to `fine` for a
// uniform march), `budget` the most samples taken, `jitter` in [0, 1) offsets
// the first sample. `crisp` allows the powder rims: only for a march whose
// jitter is integrated over frames (the view), since with a fixed sample grid
// the first sample inside a cloud lands at its surface or well inside it in
// jumps across the image, which the depth-keyed rims turn into contour bands. Returns raw radiance before aerial perspective;
// the caller composites the layers and applies it once.
fn cloud_integrate_layer(atmo: AtmoParams, shape_tex: texture_3d<f32>,
    detail_tex: texture_3d<f32>, weather_tex: texture_2d<f32>, samp: sampler,
    wsamp: sampler, tlut: texture_2d<f32>, skyview: texture_2d<f32>, lut_samp: sampler,
    dir: vec3<f32>, t0: f32, t1: f32, fine: f32, coarse: f32, budget: u32, jitter: f32,
    amb_zenith: vec3<f32>, dist_growth: f32, li: i32, crisp: bool) -> CloudHit {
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
    // The first sample is jittered over a whole first step, coarse when the
    // march starts coarse: jitter over only a fine step leaves the rest of
    // each coarse step unsampled at every frame, so a wisp thinner than a
    // coarse step is hit or missed per pixel row for good (horizontal teeth
    // that temporal accumulation cannot average away).
    let adaptive = coarse > fine * 1.001;
    let first = select(fine, coarse, adaptive) * (1.0 + t0 * dist_growth);
    var t = t0 + jitter * min(first, max(t1 - t0, 0.0));
    var prev_t = t0;
    var trans = 1.0;
    var radiance = vec3<f32>(0.0);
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
        if t >= t1 || trans < 0.05 {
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
        // Detail LOD from the step length: detail is kept until a step spans
        // most of the far erosion copy's coarsest feature (scale / 50 to
        // scale / 20); only then would the samples alias into grit. Far
        // samples erode by the fbm's mean. The pixel footprint (`cloud_foot`)
        // separately picks the detail frequency inside `cloud_density`.
        let layer_scale = cloud_layer_slot(li, 1).z;
        let fine_lod = 1.0 - smoothstep(layer_scale * 0.02, layer_scale * 0.05, fine_t);
        cloud_foot = t * cloud_pix;
        let d = cloud_density(shape_tex, detail_tex, samp, world, h, li, weather, fine_lod);
        let core = cloud_core;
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
        // Past an opacity of 0.15 the light march drops its detail samples
        // (the paper's 2x saving): what lies behind is mostly hidden. The
        // panorama (not `crisp`) never takes them: its texels are far wider
        // than a billow.
        radiance += w * cloud_shade(atmo, shape_tex, detail_tex, weather_tex, samp, wsamp,
            tlut, lut_samp, local, o, h, d, core, cos_sun, li, weather, has_cells, sun_phases,
            amb_zenith, w > 0.008, trans < 0.85 || !crisp,
            select(0.0, 1.0 - smoothstep(60.0, 200.0, fine_t), crisp));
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

