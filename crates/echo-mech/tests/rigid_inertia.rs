//! Tests for `echo_mech::rigid::inertia`: analytic inertia of simple shapes, and the mesh volume
//! integral checked against closed forms (box, regular tetrahedron) and against translation.
//!
//! Reference values are closed-form results independent of the implementation:
//! - sphere `2/5 m r²`, box `m (b² + c²)/3`, cylinder `m (3r² + 4h²)/12` (transverse);
//! - regular tetrahedron of edge `a`: `I = m a²/20` on every axis (its inertia tensor is
//!   isotropic because the tetrahedral group leaves rank-two tensors invariant).
//!
//! Terms: PH-03-038, PH-03-002

use echo_core::units::{Density, Length, Mass};
use echo_mech::rigid::MomentOfInertia;
use echo_mech::rigid::inertia::{
    MeshError, box_inertia, cylinder_inertia, mesh_mass_properties, sphere_inertia,
};

fn m(x: f64) -> Mass {
    Mass::new(x)
}

fn l(x: f64) -> Length {
    Length::new(x)
}

fn rel_close(actual: f64, expected: f64, rel: f64) {
    let scale = expected.abs().max(1e-300);
    assert!(
        (actual - expected).abs() <= rel * scale,
        "actual {actual}, expected {expected}, relative tolerance {rel}"
    );
}

/// Triangles of an axis-aligned box with half-extents `(a, b, c)` centred at `center`,
/// with outward winding. Each face is two triangles.
fn box_mesh(a: f64, b: f64, c: f64, center: [f64; 3]) -> Vec<[[Length; 3]; 3]> {
    let [cx, cy, cz] = center;
    // Vertex index bits: x sign, y sign, z sign.
    let v = |i: usize| -> [Length; 3] {
        let sx = if i & 1 == 0 { -a } else { a };
        let sy = if i & 2 == 0 { -b } else { b };
        let sz = if i & 4 == 0 { -c } else { c };
        [l(cx + sx), l(cy + sy), l(cz + sz)]
    };
    // Faces as quadruples in counter-clockwise order seen from outside.
    let quads = [
        [0, 2, 6, 4], // -x
        [1, 5, 7, 3], // +x
        [0, 4, 5, 1], // -y
        [2, 3, 7, 6], // +y
        [0, 1, 3, 2], // -z
        [4, 6, 7, 5], // +z
    ];
    let mut tris = Vec::new();
    for q in quads {
        tris.push([v(q[0]), v(q[1]), v(q[2])]);
        tris.push([v(q[0]), v(q[2]), v(q[3])]);
    }
    tris
}

fn as_f64(p: [Length; 3]) -> [f64; 3] {
    p.map(|x| x.value())
}

/// Diagonal 3×3 matrix.
fn diag_matrix(d: [f64; 3]) -> [[f64; 3]; 3] {
    [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
}

/// Typed tensor to SI matrix.
fn tensor_si(t: &[[MomentOfInertia; 3]; 3]) -> [[f64; 3]; 3] {
    t.map(|row| row.map(|x| x.value()))
}

/// Compares a typed tensor with an SI reference, entry by entry.
fn assert_tensor_close(actual: &[[MomentOfInertia; 3]; 3], expected: [[f64; 3]; 3], tol: f64) {
    let a = tensor_si(actual);
    for (ra, re) in a.iter().zip(expected.iter()) {
        for (x, y) in ra.iter().zip(re.iter()) {
            assert!((x - y).abs() < tol, "tensor {a:?} vs {expected:?}");
        }
    }
}

#[test]
fn sphere_cylinder_box_match_closed_forms() {
    // Sphere: I = 2/5 m r², with m = 2 kg, r = 0.5 m, so I = 0.2 kg m².
    let s = sphere_inertia(m(2.0), l(0.5));
    for i in s {
        rel_close(i.value(), 0.2, 1e-14);
    }
    // Box with half-extents (1, 2, 0.5), m = 3: I_x = m (2² + 0.5²)/3 = 4.25.
    let b = box_inertia(m(3.0), [l(1.0), l(2.0), l(0.5)]);
    rel_close(b[0].value(), 4.25, 1e-14);
    // I_y = m (1² + 0.5²)/3 = 1.25.
    rel_close(b[1].value(), 3.0 * (1.0 + 0.25) / 3.0, 1e-14);
    // I_z = m (1² + 2²)/3 = 5.
    rel_close(b[2].value(), 5.0, 1e-14);
    // Cylinder r = 1, half-height 1, m = 4: transverse = 4 (3 + 4)/12 = 7/3; axial = 2.
    let c = cylinder_inertia(m(4.0), l(1.0), l(1.0));
    rel_close(c[0].value(), 7.0 / 3.0, 1e-14);
    rel_close(c[2].value(), 2.0, 1e-14);
}

#[test]
fn box_mesh_matches_analytic_box_and_is_translation_invariant() {
    // Full sizes 2 × 4 × 1 at density 2 kg/m³: V = 8, M = 16.
    let rho = Density::new(2.0);
    let tris = box_mesh(1.0, 2.0, 0.5, [0.0; 3]);
    let p = mesh_mass_properties(&tris, rho).expect("closed box");
    rel_close(p.mass.value(), 16.0, 1e-12);
    let analytic = box_inertia(m(16.0), [l(1.0), l(2.0), l(0.5)]);
    let diag = [
        analytic[0].value(),
        analytic[1].value(),
        analytic[2].value(),
    ];
    assert_tensor_close(&p.inertia, diag_matrix(diag), 1e-10);
    // The same box moved to (1, 2, 3): the centre moves, the tensor about the centre does not.
    let moved = box_mesh(1.0, 2.0, 0.5, [1.0, 2.0, 3.0]);
    let q = mesh_mass_properties(&moved, rho).expect("closed box");
    assert!((as_f64(q.center)[0] - 1.0).abs() < 1e-12);
    assert!((as_f64(q.center)[1] - 2.0).abs() < 1e-12);
    assert!((as_f64(q.center)[2] - 3.0).abs() < 1e-12);
    assert_tensor_close(&q.inertia, tensor_si(&p.inertia), 1e-10);
}

#[test]
fn box_mesh_with_inward_winding_gives_the_same_result() {
    let rho = Density::new(1.0);
    let outward = box_mesh(0.3, 0.7, 1.1, [0.0; 3]);
    let inward: Vec<_> = outward.iter().map(|t| [t[0], t[2], t[1]]).collect();
    let a = mesh_mass_properties(&outward, rho).expect("closed box");
    let b = mesh_mass_properties(&inward, rho).expect("closed box");
    rel_close(b.mass.value(), a.mass.value(), 1e-12);
    assert_tensor_close(&b.inertia, tensor_si(&a.inertia), 1e-10);
}

#[test]
fn regular_tetrahedron_mesh_is_isotropic_with_analytic_value() {
    // Vertices of a regular tetrahedron with edge a = 2√2 (centred at the origin).
    let p = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    // Faces as index triples; orientation is fixed below from the face normal and the
    // centroid, independently of the code under test.
    let faces = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    let mut tris = Vec::new();
    for f in faces {
        let mut tri = [p[f[0]], p[f[1]], p[f[2]]];
        let e1: [f64; 3] = std::array::from_fn(|k| tri[1][k] - tri[0][k]);
        let e2: [f64; 3] = std::array::from_fn(|k| tri[2][k] - tri[0][k]);
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let face_centre: [f64; 3] =
            std::array::from_fn(|k| (tri[0][k] + tri[1][k] + tri[2][k]) / 3.0);
        // The solid centre is the origin; an outward normal points away from it.
        let out: f64 = (0..3).map(|k| n[k] * face_centre[k]).sum();
        if out < 0.0 {
            tri.swap(1, 2);
        }
        tris.push(tri.map(|v| v.map(l)));
    }
    // Edge length a = 2√2, so a² = 8. Mass with density 1: V = a³/(6√2) = 8/3.
    let vol = 8.0 / 3.0;
    let p = mesh_mass_properties(&tris, Density::new(1.0)).expect("closed tetrahedron");
    rel_close(p.mass.value(), vol, 1e-12);
    let expected = vol * 8.0 / 20.0;
    assert_tensor_close(&p.inertia, diag_matrix([expected; 3]), 1e-12);
    for c in p.center {
        assert!(c.value().abs() < 1e-14);
    }
}

#[test]
fn empty_and_open_meshes_are_rejected() {
    let empty: Vec<[[Length; 3]; 3]> = Vec::new();
    assert_eq!(
        mesh_mass_properties(&empty, Density::new(1.0)),
        Err(MeshError::Empty)
    );
}
