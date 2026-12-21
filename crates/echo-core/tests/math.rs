//! Tests for `echo_core::math`.
//!
//! Reference values come from independent formulas (Rodrigues' rotation formula,
//! elementary geometry), not from the quaternion code under test.
//! Terms: PH-01-002, PH-30-036

use echo_core::math::{Mat3, Quat, Real, RigidTransform, Vec3};
use std::f64::consts::PI;

const TOL: f64 = 1e-12;

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: {a} vs {b} (diff {})",
        (a - b).abs()
    );
}

fn assert_vec_close(a: Vec3<f64>, b: Vec3<f64>, tol: f64, what: &str) {
    assert_close(a.x, b.x, tol, &format!("{what}.x"));
    assert_close(a.y, b.y, tol, &format!("{what}.y"));
    assert_close(a.z, b.z, tol, &format!("{what}.z"));
}

fn assert_mat_close(a: Mat3<f64>, b: Mat3<f64>, tol: f64, what: &str) {
    for r in 0..3 {
        for c in 0..3 {
            assert_close(
                a.rows[r][c],
                b.rows[r][c],
                tol,
                &format!("{what}[{r}][{c}]"),
            );
        }
    }
}

fn assert_quat_close(a: Quat<f64>, b: Quat<f64>, tol: f64, what: &str) {
    assert_close(a.w, b.w, tol, &format!("{what}.w"));
    assert_close(a.x, b.x, tol, &format!("{what}.x"));
    assert_close(a.y, b.y, tol, &format!("{what}.y"));
    assert_close(a.z, b.z, tol, &format!("{what}.z"));
}

fn v(a: [f64; 3]) -> Vec3<f64> {
    Vec3::new(a[0], a[1], a[2])
}

/// Independent reference: Rodrigues' rotation formula
/// `R = cos(θ) I + sin(θ) [k]× + (1 − cos(θ)) k kᵀ`.
fn rodrigues(axis: [f64; 3], angle: f64) -> Mat3<f64> {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [kx, ky, kz] = [axis[0] / n, axis[1] / n, axis[2] / n];
    let (c, s) = (angle.cos(), angle.sin());
    let oc = 1.0 - c;
    Mat3::from_rows([
        [
            c + kx * kx * oc,
            kx * ky * oc - kz * s,
            kx * kz * oc + ky * s,
        ],
        [
            ky * kx * oc + kz * s,
            c + ky * ky * oc,
            ky * kz * oc - kx * s,
        ],
        [
            kz * kx * oc - ky * s,
            kz * ky * oc + kx * s,
            c + kz * kz * oc,
        ],
    ])
}

/// Axis-angle samples, including exact 180° rotations about each axis (the branch
/// points of Shepperd's method) and near-identity / near-π cases.
fn samples() -> Vec<([f64; 3], f64)> {
    vec![
        ([1.0, 0.0, 0.0], 0.3),
        ([0.0, 1.0, 0.0], 2.0),
        ([0.0, 0.0, 1.0], 3.0),
        ([1.0, 0.0, 0.0], PI),
        ([0.0, 1.0, 0.0], PI),
        ([0.0, 0.0, 1.0], PI),
        ([1.0, 1.0, 0.0], PI - 1e-3),
        ([-0.3, 0.5, 0.8], 2.9),
        ([0.2, -0.7, 0.1], -1.1),
        ([1.0, 2.0, 3.0], 1e-4),
    ]
}

fn probe_vectors() -> Vec<Vec3<f64>> {
    vec![
        v([1.0, 0.0, 0.0]),
        v([0.0, 1.0, 0.0]),
        v([0.0, 0.0, 1.0]),
        v([0.3, -2.0, 5.5]),
        v([-1e3, 4e2, 7.0]),
    ]
}

#[test]
fn vec3_dot_cross_norm() {
    let x = v([1.0, 0.0, 0.0]);
    let y = v([0.0, 1.0, 0.0]);
    assert_vec_close(x.cross(y), v([0.0, 0.0, 1.0]), TOL, "x cross y");
    assert_vec_close(y.cross(x), v([0.0, 0.0, -1.0]), TOL, "y cross x");
    assert_close(x.dot(y), 0.0, TOL, "x dot y");
    let a = v([3.0, 4.0, 0.0]);
    assert_close(a.norm(), 5.0, TOL, "norm of (3,4,0)");
    assert_close(a.normalized().norm(), 1.0, TOL, "normalized norm");
    // cross product is orthogonal to both operands
    let b = v([0.2, -1.3, 2.4]);
    let c = a.cross(b);
    assert_close(c.dot(a), 0.0, 1e-12, "cross . a");
    assert_close(c.dot(b), 0.0, 1e-12, "cross . b");
}

#[test]
fn quat_matrix_matches_rodrigues_formula() {
    for (axis, angle) in samples() {
        let q = Quat::from_axis_angle(v(axis), angle);
        let m = Mat3::from_quat(q);
        assert_mat_close(m, rodrigues(axis, angle), 1e-12, "R(q) vs Rodrigues");
    }
}

#[test]
fn quat_matrix_roundtrip_f64() {
    for (axis, angle) in samples() {
        let q = Quat::from_axis_angle(v(axis), angle);
        let m = Mat3::from_quat(q);
        let q2 = Quat::from_mat3(m);
        // canonical sign: w >= 0
        assert!(q2.w >= 0.0, "from_mat3 must return w >= 0");
        // same rotation (q and -q are equivalent); compare via matrix and via q itself
        assert_mat_close(Mat3::from_quat(q2), m, 1e-12, "R(from_mat3(R(q))) vs R(q)");
        let sign = if q.w < 0.0 { -1.0 } else { 1.0 };
        assert_quat_close(
            q2,
            Quat::new(q.w * sign, q.x * sign, q.y * sign, q.z * sign),
            1e-12,
            "from_mat3 roundtrip",
        );
    }
}

#[test]
fn quat_matrix_roundtrip_f32() {
    fn to_f32(q: Quat<f64>) -> Quat<f32> {
        q.cast::<f32>()
    }
    for (axis, angle) in samples() {
        let q64 = Quat::from_axis_angle(v(axis), angle);
        let q: Quat<f32> = to_f32(q64);
        let m: Mat3<f32> = Mat3::from_quat(q);
        let q2: Quat<f32> = Quat::from_mat3(m);
        let m2 = Mat3::from_quat(q2);
        let expected = rodrigues(axis, angle);
        for r in 0..3 {
            for c in 0..3 {
                assert_close(
                    m2.rows[r][c].to_f64(),
                    expected.rows[r][c],
                    1e-5,
                    &format!("f32 roundtrip [{r}][{c}]"),
                );
            }
        }
    }
}

#[test]
fn rotate_matches_matrix_and_known_result() {
    // 90° about z maps x to y
    let q = Quat::from_axis_angle(v([0.0, 0.0, 1.0]), PI / 2.0);
    assert_vec_close(
        q.rotate(v([1.0, 0.0, 0.0])),
        v([0.0, 1.0, 0.0]),
        1e-12,
        "z90 x",
    );
    for (axis, angle) in samples() {
        let q = Quat::from_axis_angle(v(axis), angle);
        let m = rodrigues(axis, angle);
        for p in probe_vectors() {
            assert_vec_close(q.rotate(p), m.mul_vec(p), 1e-9, "rotate vs Rodrigues");
        }
    }
}

#[test]
fn rotation_matrix_is_orthonormal_with_unit_determinant() {
    for (axis, angle) in samples() {
        let m = Mat3::from_quat(Quat::from_axis_angle(v(axis), angle));
        assert_mat_close(m * m.transpose(), Mat3::identity(), 1e-12, "R Rᵀ");
        assert_close(m.determinant(), 1.0, 1e-12, "det R");
    }
}

#[test]
fn quat_composition_matches_matrix_product() {
    let s = samples();
    for i in 0..s.len() {
        for j in 0..s.len() {
            let a = Quat::from_axis_angle(v(s[i].0), s[i].1);
            let b = Quat::from_axis_angle(v(s[j].0), s[j].1);
            let lhs = Mat3::from_quat(a * b);
            let rhs = Mat3::from_quat(a) * Mat3::from_quat(b);
            assert_mat_close(lhs, rhs, 1e-12, "R(a*b) vs R(a)R(b)");
        }
    }
}

#[test]
fn quat_composition_is_associative_and_inverse_works() {
    let s = samples();
    let a = Quat::from_axis_angle(v(s[1].0), s[1].1);
    let b = Quat::from_axis_angle(v(s[7].0), s[7].1);
    let c = Quat::from_axis_angle(v(s[8].0), s[8].1);
    assert_quat_close((a * b) * c, a * (b * c), 1e-12, "associativity");
    assert_quat_close(a * a.inverse(), Quat::identity(), 1e-12, "q q^-1");
    assert_quat_close(a.inverse() * a, Quat::identity(), 1e-12, "q^-1 q");
    assert_close(a.norm(), 1.0, 1e-12, "unit norm");
}

#[test]
fn slerp_endpoints_and_constant_angular_speed() {
    let a = Quat::from_axis_angle(v([0.0, 0.0, 1.0]), 0.2);
    let b = Quat::from_axis_angle(v([0.0, 1.0, 0.0]), 1.7);
    assert_quat_close(Quat::slerp(a, b, 0.0), a, 1e-12, "slerp t=0");
    assert_quat_close(Quat::slerp(a, b, 1.0), b, 1e-12, "slerp t=1");

    // angle between a and b
    let total = 2.0 * a.dot(b).abs().min(1.0).acos();
    for &t in &[0.1, 0.25, 0.5, 0.9] {
        let m = Quat::slerp(a, b, t);
        let angle = 2.0 * a.dot(m).abs().min(1.0).acos();
        assert_close(angle, t * total, 1e-9, &format!("slerp angle at t={t}"));
    }
}

#[test]
fn slerp_takes_shorter_arc() {
    let a = Quat::identity();
    // same rotation expressed with the opposite sign
    let b = -Quat::from_axis_angle(v([0.0, 0.0, 1.0]), 0.4);
    let mid = Quat::slerp(a, b, 0.5);
    let expected = Quat::from_axis_angle(v([0.0, 0.0, 1.0]), 0.2);
    assert_mat_close(
        Mat3::from_quat(mid),
        Mat3::from_quat(expected),
        1e-12,
        "slerp shorter arc",
    );
}

#[test]
fn transform_composition_is_associative_and_sequential() {
    let t1 = RigidTransform::new(
        Quat::from_axis_angle(v([0.3, 0.1, 1.0]), 0.9),
        v([1.0, -2.0, 3.5]),
    );
    let t2 = RigidTransform::new(
        Quat::from_axis_angle(v([-1.0, 0.4, 0.2]), -1.3),
        v([-0.5, 4.0, 0.25]),
    );
    let t3 = RigidTransform::new(
        Quat::from_axis_angle(v([0.0, 1.0, 0.0]), 2.2),
        v([7.0, 0.0, -1.0]),
    );
    for p in probe_vectors() {
        let lhs = ((t1 * t2) * t3).apply_point(p);
        let rhs = (t1 * (t2 * t3)).apply_point(p);
        assert_vec_close(lhs, rhs, 1e-9, "associativity");
        let seq = t1.apply_point(t2.apply_point(t3.apply_point(p)));
        assert_vec_close(lhs, seq, 1e-9, "sequential application");
    }
}

#[test]
fn transform_inverse_roundtrip() {
    let t = RigidTransform::new(
        Quat::from_axis_angle(v([0.6, -0.2, 0.9]), 2.4),
        v([123.0, -45.5, 0.001]),
    );
    let inv = t.inverse();
    for p in probe_vectors() {
        assert_vec_close((t * inv).apply_point(p), p, 1e-9, "T T^-1 p");
        assert_vec_close((inv * t).apply_point(p), p, 1e-9, "T^-1 T p");
        // inverse of a point transform is consistent with apply_point
        assert_vec_close(inv.apply_point(t.apply_point(p)), p, 1e-9, "inv(T(p)) == p");
    }
}

#[test]
fn transform_vector_ignores_translation() {
    let t = RigidTransform::new(
        Quat::from_axis_angle(v([0.0, 0.0, 1.0]), PI / 2.0),
        v([10.0, 20.0, 30.0]),
    );
    assert_vec_close(
        t.apply_vector(v([1.0, 0.0, 0.0])),
        v([0.0, 1.0, 0.0]),
        1e-12,
        "dir",
    );
    assert_vec_close(
        t.apply_point(v([0.0; 3])),
        v([10.0, 20.0, 30.0]),
        1e-12,
        "pt",
    );
}
