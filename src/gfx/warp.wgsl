// Frame warp: re-project a finished frame to a newer camera (late latch), and
// optionally extrapolate object motion (generated frames).
//
// Gather formulation (iterative image warping, Bowles et al. 2012): for every
// output pixel q seen by the destination camera, find the source pixel p whose
// surface lands on q. The search starts at the point at infinity (exact for a
// pure rotation and for the sky), then repeats p += q - warp(p), where
// warp(p) un-projects p with the source depth and projects the point with the
// destination camera. Two seeds are run, one from infinity and one from the
// nearest depth around the first guess; where both converge the nearer
// surface wins, so foreground stays in front.
//
// Pixels where neither converges are disocclusions: they take the background
// candidate (the farther of the two), blended with the previous warped output
// where that reprojects. Pixels whose source lies off screen (camera rotated
// toward unrendered space) read the previous output through a rotation-only
// reprojection, then fall back to the clamped edge.
//
// Conventions match the scene targets: uv.y = ndc.y * 0.5 + 0.5 (bottom-up),
// velocity is prev_uv - curr_uv, depth is 0 (near) .. 1 (far), and depth texel
// q shows the unjittered point q + 0.5 + jitter.

struct WarpParams {
    out_size: vec4<f32>,     // colour / output width, height, 1/width, 1/height
    depth_size: vec4<f32>,   // depth and velocity width, height, 1/width, 1/height
    jitter: vec4<f32>,       // xy: jitter of the depth texels, in depth texels
    src_clip_from_world: mat4x4<f32>,  // the rendered (unjittered) view-projection
    src_world_from_clip: mat4x4<f32>,
    src_prev_clip_from_world: mat4x4<f32>, // the view-projection velocity is relative to
    dst_clip_from_world: mat4x4<f32>,  // the latched view-projection
    dst_world_from_clip: mat4x4<f32>,
    hist_clip_from_world: mat4x4<f32>, // the view-projection the history was warped to
    // x: object-motion extrapolation in frames (0 = camera only), y: history
    // valid (0 or 1), z: fixed-point iterations, w: convergence tolerance (px).
    params: vec4<f32>,
    // x: history weight in disocclusions, y: debug view (1 = tint holes),
    // z: depth-search radius in depth texels, w: 1 = tint generated frame.
    fill: vec4<f32>,
};

@group(0) @binding(0) var<uniform> W: WarpParams;
@group(0) @binding(1) var src_color: texture_2d<f32>;
@group(0) @binding(2) var src_depth: texture_depth_2d;
@group(0) @binding(3) var src_velocity: texture_2d<f32>;
@group(0) @binding(4) var history: texture_2d<f32>;
@group(0) @binding(5) var lin: sampler;
@group(0) @binding(6) var out_tex: texture_storage_2d<rgba16float, write>;

struct Solve {
    p: vec2<f32>,       // source uv
    depth: f32,         // source ndc depth at p
    err: f32,           // final residual, in output pixels
};

fn depth_texel(uv: vec2<f32>) -> vec2<i32> {
    let t = uv * W.depth_size.xy - vec2<f32>(0.5) - W.jitter.xy;
    let max_t = vec2<i32>(W.depth_size.xy) - vec2<i32>(1);
    return clamp(vec2<i32>(round(t)), vec2<i32>(0), max_t);
}

fn depth_at(uv: vec2<f32>) -> f32 {
    return textureLoad(src_depth, depth_texel(uv), 0);
}

fn world_at(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let h = W.src_world_from_clip * vec4<f32>(uv * 2.0 - vec2<f32>(1.0), depth, 1.0);
    return h.xyz / h.w;
}

fn project_uv(m: mat4x4<f32>, world: vec3<f32>) -> vec3<f32> {
    let c = m * vec4<f32>(world, 1.0);
    let w = max(c.w, 1e-6);
    // z: 1 when the point is in front of the camera.
    return vec3<f32>(c.xy / w * 0.5 + vec2<f32>(0.5), select(0.0, 1.0, c.w > 1e-6));
}

// Screen-space motion of the surface itself (camera motion removed), in uv
// per frame, pointing forward in time.
fn object_motion(uv: vec2<f32>, world: vec3<f32>) -> vec2<f32> {
    if W.params.x == 0.0 {
        return vec2<f32>(0.0);
    }
    let v = textureLoad(src_velocity, depth_texel(uv), 0).xy; // prev_uv - curr_uv
    let cam_prev = project_uv(W.src_prev_clip_from_world, world).xy;
    let camera_v = cam_prev - uv;
    return -(v - camera_v);
}

// Destination uv of source uv p: un-project with the source depth, move the
// point by the extrapolated object motion, project with the latched camera.
fn warp(p: vec2<f32>) -> vec4<f32> {
    let d = depth_at(p);
    let world = world_at(p, d);
    var q = project_uv(W.dst_clip_from_world, world);
    let motion = object_motion(p, world) * W.params.x;
    return vec4<f32>(q.xy + motion, d, q.z);
}

fn solve(q: vec2<f32>, seed: vec2<f32>) -> Solve {
    var s: Solve;
    s.p = seed;
    s.depth = 1.0;
    s.err = 1e9;
    let iterations = u32(W.params.z);
    var done = false;
    for (var i = 0u; i < iterations; i++) {
        let r = warp(s.p);
        s.depth = r.z;
        if r.w < 0.5 {
            s.err = 1e9;
            done = true;
            break;
        }
        let e = q - r.xy;
        s.err = length(e * W.out_size.xy);
        if s.err < W.params.w * 0.25 {
            done = true;
            break;
        }
        // Damped step: the Jacobian of warp is close to identity for small
        // camera moves; damping keeps depth edges from oscillating.
        s.p = s.p + e * select(1.0, 0.7, i > 3u);
    }
    if !done {
        // The last step moved s.p past the last evaluated point; score the
        // point that will actually be sampled.
        let r = warp(s.p);
        s.depth = r.z;
        if r.w < 0.5 {
            s.err = 1e9;
        } else {
            s.err = length((q - r.xy) * W.out_size.xy);
        }
    }
    return s;
}

fn in_bounds(uv: vec2<f32>) -> bool {
    return all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
}

// Direction through output uv q, in world space, for the latched camera.
fn dst_direction(q: vec2<f32>) -> vec3<f32> {
    let ndc = q * 2.0 - vec2<f32>(1.0);
    let a = W.dst_world_from_clip * vec4<f32>(ndc, 0.0, 1.0);
    let b = W.dst_world_from_clip * vec4<f32>(ndc, 1.0, 1.0);
    return normalize(b.xyz / b.w - a.xyz / a.w);
}

fn infinity_uv(m: mat4x4<f32>, dir: vec3<f32>) -> vec3<f32> {
    let c = m * vec4<f32>(dir, 0.0);
    let w = max(c.w, 1e-6);
    return vec3<f32>(c.xy / w * 0.5 + vec2<f32>(0.5), select(0.0, 1.0, c.w > 1e-6));
}

fn history_at(dir: vec3<f32>) -> vec4<f32> {
    if W.params.y < 0.5 {
        return vec4<f32>(0.0);
    }
    let h = infinity_uv(W.hist_clip_from_world, dir);
    if h.z < 0.5 || !in_bounds(h.xy) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(textureSampleLevel(history, lin, h.xy, 0.0).rgb, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= W.out_size.x || f32(gid.y) >= W.out_size.y {
        return;
    }
    let q = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * W.out_size.zw;
    let dir = dst_direction(q);
    let inf = infinity_uv(W.src_clip_from_world, dir);

    // Seed 1: the point at infinity. Seed 2: the same ray against the nearest
    // depth in a small window around seed 1, so a foreground edge the first
    // seed slides off is still found.
    let a = solve(q, select(q, inf.xy, inf.z > 0.5));
    var near_d = 1.0;
    var near_uv = a.p;
    if W.params.x != 0.0 {
        // Extrapolation displaces silhouettes by the object motion, far
        // past the small camera-warp window: star-search around the
        // infinity seed (radii to 32 depth texels) for the foreground
        // surface seed 2 needs. Camera-only warps keep the 3x3 window.
        let centre = select(q, inf.xy, inf.z > 0.5);
        let radii = array<f32, 6>(1.0, 2.0, 4.0, 8.0, 16.0, 32.0);
        let dirs = array<vec2<f32>, 8>(
            vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
            vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 0.0), vec2<f32>(-1.0, -1.0),
            vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0),
        );
        near_d = depth_at(centre);
        near_uv = centre;
        for (var k = 0u; k < 6u; k++) {
            let step = radii[k] * W.depth_size.zw;
            for (var d = 0u; d < 8u; d++) {
                let uv = centre + dirs[d] * step;
                let dep = depth_at(uv);
                if dep < near_d {
                    near_d = dep;
                    near_uv = uv;
                }
            }
        }
    } else {
        let r = W.fill.z * W.depth_size.zw;
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                near_d = min(near_d, depth_at(a.p + vec2<f32>(f32(i), f32(j)) * r));
            }
        }
    }
    var seed_b = a.p;
    if W.params.x != 0.0 && near_d < 1.0 {
        // Extrapolated: seed 2 starts on the nearest surface found above
        // (its texel is on the surface by construction; the distance
        // guess below can land off it past a silhouette).
        seed_b = near_uv;
    } else if near_d < 1.0 {
        // The point at near_d along the latched ray, seen by the source camera.
        let ndc = q * 2.0 - vec2<f32>(1.0);
        let n0 = W.dst_world_from_clip * vec4<f32>(ndc, 0.0, 1.0);
        let origin = n0.xyz / n0.w;
        let guess_world = world_at(a.p, near_d);
        let dist = length(guess_world - origin);
        let s = project_uv(W.src_clip_from_world, origin + dir * dist);
        if s.z > 0.5 {
            seed_b = s.xy;
        }
    }
    let b = solve(q, seed_b);

    let tol = W.params.w;
    let a_ok = a.err < tol;
    let b_ok = b.err < tol;
    var chosen = a;
    var confidence = 1.0;
    if a_ok && b_ok {
        if b.depth < a.depth {
            chosen = b;
        }
    } else if b_ok {
        chosen = b;
    } else if !a_ok {
        // Disocclusion: show the background (the farther candidate).
        if b.depth > a.depth {
            chosen = b;
        }
        confidence = 0.0;
    }

    var color: vec3<f32>;
    if !in_bounds(chosen.p) {
        // Off the rendered frame: previous output, then the clamped edge.
        let h = history_at(dir);
        let edge = clamp(chosen.p, W.out_size.zw * 0.5, vec2<f32>(1.0) - W.out_size.zw * 0.5);
        let e = textureSampleLevel(src_color, lin, edge, 0.0).rgb;
        color = mix(e, h.rgb, h.a);
        confidence = 0.0;
    } else {
        color = textureSampleLevel(src_color, lin, chosen.p, 0.0).rgb;
        if confidence < 0.5 {
            let h = history_at(dir);
            color = mix(color, h.rgb, h.a * W.fill.x);
        }
    }
    if W.fill.y > 0.5 && confidence < 0.5 {
        color = mix(color, vec3<f32>(1.0, 0.0, 1.0), 0.5);
    }
    if W.fill.w > 0.5 {
        color = mix(color, vec3<f32>(0.1, 0.75, 0.85), 0.35);
    }
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(color, confidence));
}
