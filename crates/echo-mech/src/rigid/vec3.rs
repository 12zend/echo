//! Small `f64` vector and matrix helpers for the rigid-body kernels.
//!
//! Physical quantities cross the public API as `echo-core::units` types; these helpers
//! are only used inside the kernels, where all values are SI base units.

/// A three-component vector in SI base units.
pub type V3 = [f64; 3];

/// A 3×3 matrix, stored as rows.
pub type Mat3 = [V3; 3];

/// Component-wise sum.
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Component-wise difference `a − b`.
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scalar multiple.
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Dot product.
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product `a × b`.
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean norm.
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// Unit vector in the direction of `a`. The caller ensures `a` is not zero.
pub fn normalize(a: V3) -> V3 {
    scale(a, 1.0 / norm(a))
}

/// Matrix-vector product `M v`.
pub fn mat_vec(m: &Mat3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// Transposed matrix-vector product `Mᵀ v`.
pub fn mat_t_vec(m: &Mat3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}
