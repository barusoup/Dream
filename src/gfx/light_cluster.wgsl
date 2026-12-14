// Clustered local-light culling: one invocation per cluster of the
// 16 x 9 x 24 froxel grid (mirrors `CLUSTER_*` in lighting::lights). Each
// invocation builds its cluster's view-space AABB from the inverse
// projection (screen edges from the cluster's pixel rect, depth edges from
// the exponential slices between near and far), tests every light's
// bounding sphere against it, and writes the surviving light indices.
//
// Cluster buffer layout (array<u32>): entry `2 * id` / `2 * id + 1` hold
// (offset, count) for cluster `id`, where offset = 2 * CLUSTER_COUNT +
// id * 128; the 128 slots at offset hold the light indices. Spot lights
// test the cone's bounding sphere (centre on the axis at
// range / (2 * cos(outer)) from the apex, radius likewise to the apex and
// the rim circle) when the cone is narrower than 60 degrees; wider spots and
// point lights test the full range sphere.

struct ClusterParams {
    inv_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    screen: vec4<f32>, // render width, height (kept for parity with the CPU side)
    range: vec4<f32>,  // near, far, light count, frame
};
@group(0) @binding(0) var<uniform> params: ClusterParams;

struct LightRecord {
    pos_range: vec4<f32>, // xyz position (world), w range
    color: vec4<f32>,     // rgb colour * intensity, w source radius
    dir_cos: vec4<f32>,   // xyz direction, w cos(outer), -2 for point lights
    params: vec4<f32>,    // x cos(inner), y shadows, z volumetric, w unused
};
struct LightBuffer {
    lights: array<LightRecord>,
};
@group(0) @binding(1) var<storage, read> light_buf: LightBuffer;

struct ClusterBuffer {
    data: array<u32>,
};
@group(0) @binding(2) var<storage, read_write> cluster_buf: ClusterBuffer;

const GRID_X: u32 = 16u;
const GRID_Y: u32 = 9u;
const GRID_Z: u32 = 24u;
const CLUSTER_COUNT: u32 = 3456u;
const MAX_PER_CLUSTER: u32 = 128u;

// NDC z (0 at near, 1 at far, as `perspective_rh` produces) of view depth.
fn cluster_ndc_z(depth: f32, near: f32, far: f32) -> f32 {
    return far * (depth - near) / ((far - near) * depth);
}

fn cluster_corner(ndc_xy: vec2<f32>, depth: f32, near: f32, far: f32) -> vec3<f32> {
    let clip = params.inv_proj * vec4<f32>(ndc_xy, cluster_ndc_z(depth, near, far), 1.0);
    return clip.xyz / clip.w;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if id >= CLUSTER_COUNT {
        return;
    }
    let cx = id % GRID_X;
    let cy = (id / GRID_X) % GRID_Y;
    let cz = id / (GRID_X * GRID_Y);

    let near = params.range.x;
    let far = params.range.y;
    let log_ratio = log(far / near);
    let z0 = near * exp(log_ratio * f32(cz) / f32(GRID_Z));
    let z1 = near * exp(log_ratio * f32(cz + 1u) / f32(GRID_Z));
    let x0 = f32(cx) / f32(GRID_X) * 2.0 - 1.0;
    let x1 = f32(cx + 1u) / f32(GRID_X) * 2.0 - 1.0;
    let y0 = f32(cy) / f32(GRID_Y) * 2.0 - 1.0;
    let y1 = f32(cy + 1u) / f32(GRID_Y) * 2.0 - 1.0;

    var mn = vec3<f32>(1e30);
    var mx = vec3<f32>(-1e30);
    for (var i = 0u; i < 8u; i++) {
        let nx = select(x0, x1, (i & 1u) != 0u);
        let ny = select(y0, y1, (i & 2u) != 0u);
        let d = select(z0, z1, (i & 4u) != 0u);
        let p = cluster_corner(vec2<f32>(nx, ny), d, near, far);
        mn = min(mn, p);
        mx = max(mx, p);
    }

    let header = CLUSTER_COUNT * 2u;
    let base = header + id * MAX_PER_CLUSTER;
    var count = 0u;
    let light_count = u32(params.range.z + 0.5);
    for (var i = 0u; i < light_count; i++) {
        if count >= MAX_PER_CLUSTER {
            break;
        }
        let rec = light_buf.lights[i];
        var centre = rec.pos_range.xyz;
        var radius = rec.pos_range.w;
        // Cones narrower than 60 degrees: the cone's bounding sphere is
        // tighter than the range sphere. Wider cones keep the range sphere,
        // which always contains them.
        if rec.dir_cos.w > 0.5 {
            let t = radius / (2.0 * rec.dir_cos.w);
            centre += rec.dir_cos.xyz * t;
            radius = t;
        }
        let vc = (params.view * vec4<f32>(centre, 1.0)).xyz;
        let dv = vc - clamp(vc, mn, mx);
        if dot(dv, dv) <= radius * radius {
            cluster_buf.data[base + count] = i;
            count += 1u;
        }
    }
    cluster_buf.data[id * 2u] = base;
    cluster_buf.data[id * 2u + 1u] = count;
}
