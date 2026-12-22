// Nearest-hit ray–shape intersection, one invocation per ray, f32.
//
// Mirrors `echo_light::geometry` (CPU, f64) branch for branch: the sphere uses
// the perpendicular-distance discriminant, the triangle uses Möller–Trumbore,
// and the shapes are visited in order with `t_max` shrinking after each hit.
// Ties therefore resolve as in `Scene::intersect` (a later shape wins on an
// exact tie, because the interval is closed). The conformance test is
// `tests/gpu_intersect.rs`.
//
// Coordinates arrive relative to the batch frame (see `intersect.rs`), so
// magnitudes stay on the scale of the scene, not of the world origin.
//
// Buffers (all f32 except `params`):
//   rays:   2 vec4 per ray: (origin.xyz, t_min), (dir.xyz, t_max)
//   shapes: 4 vec4 per shape: slot0..2 geometry, slot3.x = kind
//           kind 0 sphere: slot0 = (centre, radius)
//           kind 1 plane:  slot0 = (point, _), slot1 = (normal, _)
//           kind 2 triangle: slot0..2 = (v0, _), (v1, _), (v2, _)
//   hits:   2 vec4 per ray: (normal.xyz, t), (object index or -1, 0, 0, 0)
//
// The object index is stored as f32 (exact for < 2^24 shapes), so no
// bit-casts of possibly NaN patterns cross the buffer.
//
// Terms: PH-30-037, PH-08-002

const KIND_SPHERE: u32 = 0u;
const KIND_PLANE: u32 = 1u;
const KIND_TRIANGLE: u32 = 2u;

struct Params {
    counts: vec4<u32>,
};

struct Hit {
    ok: bool,
    t: f32,
    n: vec3<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shapes: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> hits: array<vec4<f32>>;

fn miss() -> Hit {
    return Hit(false, 0.0, vec3<f32>(0.0));
}

fn in_range(t: f32, t_min: f32, t_max: f32) -> bool {
    return t >= t_min && t <= t_max;
}

fn hit_sphere(o: vec3<f32>, d: vec3<f32>, t_min: f32, t_max: f32, c: vec3<f32>, r: f32) -> Hit {
    let oc = o - c;
    let b = dot(oc, d);
    let perp = oc - d * b;
    let h2 = r * r - dot(perp, perp);
    if (h2 < 0.0) {
        return miss();
    }
    let h = sqrt(h2);
    let t_near = -b - h;
    let t_far = -b + h;
    var t = t_far;
    var ok = in_range(t_far, t_min, t_max);
    if (in_range(t_near, t_min, t_max)) {
        t = t_near;
        ok = true;
    }
    if (!ok) {
        return miss();
    }
    let p = o + d * t;
    return Hit(true, t, (p - c) * (1.0 / r));
}

fn hit_plane(o: vec3<f32>, d: vec3<f32>, t_min: f32, t_max: f32, p: vec3<f32>, n: vec3<f32>) -> Hit {
    let denom = dot(d, n);
    if (denom == 0.0) {
        return miss();
    }
    let t = dot(p - o, n) / denom;
    if (!in_range(t, t_min, t_max)) {
        return miss();
    }
    return Hit(true, t, n);
}

fn hit_triangle(o: vec3<f32>, d: vec3<f32>, t_min: f32, t_max: f32, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>) -> Hit {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if (det == 0.0) {
        return miss();
    }
    let inv_det = 1.0 / det;
    let s = o - v0;
    let u = dot(s, pv) * inv_det;
    if (!(u >= 0.0 && u <= 1.0)) {
        return miss();
    }
    let qv = cross(s, e1);
    let v = dot(d, qv) * inv_det;
    if (v < 0.0 || u + v > 1.0) {
        return miss();
    }
    let t = dot(e2, qv) * inv_det;
    if (!in_range(t, t_min, t_max)) {
        return miss();
    }
    return Hit(true, t, normalize(cross(e1, e2)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.counts.x) {
        return;
    }
    let r0 = rays[2u * i];
    let r1 = rays[2u * i + 1u];
    let o = r0.xyz;
    let t_min = r0.w;
    let d = r1.xyz;
    var best_t = r1.w;
    var best_n = vec3<f32>(0.0);
    var best_obj = -1.0;
    for (var j = 0u; j < params.counts.y; j = j + 1u) {
        let s0 = shapes[4u * j];
        let s1 = shapes[4u * j + 1u];
        let s2 = shapes[4u * j + 2u];
        let kind = u32(shapes[4u * j + 3u].x);
        var h = miss();
        if (kind == KIND_SPHERE) {
            h = hit_sphere(o, d, t_min, best_t, s0.xyz, s0.w);
        } else if (kind == KIND_PLANE) {
            h = hit_plane(o, d, t_min, best_t, s0.xyz, s1.xyz);
        } else if (kind == KIND_TRIANGLE) {
            h = hit_triangle(o, d, t_min, best_t, s0.xyz, s1.xyz, s2.xyz);
        }
        if (h.ok) {
            best_t = h.t;
            best_n = h.n;
            best_obj = f32(j);
        }
    }
    hits[2u * i] = vec4<f32>(best_n, best_t);
    hits[2u * i + 1u] = vec4<f32>(best_obj, 0.0, 0.0, 0.0);
}
