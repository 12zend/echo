//! Quadratic tetrahedron patch tests on an irregular mesh, load integration
//! (body force, traction, pressure), and rotated anisotropic invariance.
//!
//! Terms: PH-04-001, PH-04-028, PH-04-042

use echo_continuum::elastic::{
    QuadMesh, SolveOptions, Stiffness, Strain, TetMesh, assemble_consistent_mass,
    assemble_lumped_mass, body_force_loads, solve_quadratic_elasticity, surface_pressure_loads,
    surface_traction_loads,
};
use echo_core::math::{Quat, Vec3};
use echo_core::units::{Acceleration, Density, Pressure};

fn perturbed_cube_mesh() -> TetMesh {
    let original = TetMesh::box_grid(2, 2, 2, Vec3::new(2.0, 2.0, 2.0)).unwrap();
    let mut nodes = original.nodes().to_vec();
    for p in &mut nodes {
        let on_boundary = p.x <= 1e-12
            || p.x >= 2.0 - 1e-12
            || p.y <= 1e-12
            || p.y >= 2.0 - 1e-12
            || p.z <= 1e-12
            || p.z >= 2.0 - 1e-12;
        if !on_boundary {
            *p = Vec3::new(1.08, 0.94, 1.05);
        }
    }
    TetMesh::new(nodes, original.tets().to_vec()).unwrap()
}

fn is_boundary_point(p: Vec3<f64>) -> bool {
    p.x <= 1e-10
        || p.x >= 2.0 - 1e-10
        || p.y <= 1e-10
        || p.y >= 2.0 - 1e-10
        || p.z <= 1e-10
        || p.z >= 2.0 - 1e-10
}

fn linear_field(p: Vec3<f64>) -> Vec3<f64> {
    let a = [
        [1.0e-3, 4.0e-4, -2.0e-4],
        [4.0e-4, -3.0e-4, 1.5e-4],
        [-2.0e-4, 1.5e-4, 2.0e-4],
    ];
    Vec3::new(
        a[0][0] * p.x + a[0][1] * p.y + a[0][2] * p.z,
        a[1][0] * p.x + a[1][1] * p.y + a[1][2] * p.z,
        a[2][0] * p.x + a[2][1] * p.y + a[2][2] * p.z,
    )
}

fn quadratic_eval(coeffs: &[[f64; 10]; 3], p: Vec3<f64>) -> Vec3<f64> {
    let (x, y, z) = (p.x, p.y, p.z);
    let basis = [1.0, x, y, z, x * x, y * y, z * z, x * y, y * z, z * x];
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        for k in 0..10 {
            out[c] += coeffs[c][k] * basis[k];
        }
    }
    Vec3::new(out[0], out[1], out[2])
}

fn quadratic_strain(coeffs: &[[f64; 10]; 3], p: Vec3<f64>) -> Strain {
    let (x, y, z) = (p.x, p.y, p.z);
    let grad = |c: usize| -> [f64; 3] {
        let a = coeffs[c];
        [
            a[1] + 2.0 * a[4] * x + a[7] * y + a[9] * z,
            a[2] + a[7] * x + 2.0 * a[5] * y + a[8] * z,
            a[3] + a[9] * x + a[8] * y + 2.0 * a[6] * z,
        ]
    };
    let gx = grad(0);
    let gy = grad(1);
    let gz = grad(2);
    let exx = gx[0];
    let eyy = gy[1];
    let ezz = gz[2];
    let exy = 0.5 * (gx[1] + gy[0]);
    let eyz = 0.5 * (gy[2] + gz[1]);
    let ezx = 0.5 * (gz[0] + gx[2]);
    Strain::new(exx, eyy, ezz, eyz, ezx, exy)
}

fn quadratic_coeffs() -> [[f64; 10]; 3] {
    [
        [
            1.0e-4, 1.0e-3, 2.0e-4, -1.0e-4, 3.0e-4, -2.0e-4, 1.5e-4, 5.0e-4, -3.0e-4, 2.0e-4,
        ],
        [
            -2.0e-4, -4.0e-4, 8.0e-4, 3.0e-4, 1.0e-4, 2.5e-4, -1.5e-4, -2.0e-4, 4.0e-4, -1.0e-4,
        ],
        [
            3.0e-4, 2.0e-4, -3.0e-4, 6.0e-4, -2.0e-4, 1.0e-4, 3.0e-4, 3.0e-4, 2.0e-4, -2.5e-4,
        ],
    ]
}

#[test]
fn patch_test_reproduces_linear_displacement_field_on_irregular_quadratic_mesh() {
    let linear_mesh = perturbed_cube_mesh();
    let mesh = QuadMesh::from_linear(&linear_mesh).unwrap();
    assert_eq!(mesh.linear_node_count(), linear_mesh.node_count());
    assert!(mesh.node_count() > linear_mesh.node_count());
    let material = Stiffness::isotropic(Pressure::new(210.0e9), 0.3).unwrap();
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    let mut free_nodes = Vec::new();
    for (i, &p) in mesh.nodes().iter().enumerate() {
        let u = linear_field(p);
        if is_boundary_point(p) {
            prescribed[i] = [Some(u.x), Some(u.y), Some(u.z)];
        } else {
            free_nodes.push(i);
        }
    }
    assert!(
        !free_nodes.is_empty(),
        "irregular mesh needs interior nodes"
    );
    let loads = vec![Vec3::zero(); mesh.node_count()];
    let sol = solve_quadratic_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions::default(),
    )
    .unwrap();
    let a = [
        [1.0e-3, 4.0e-4, -2.0e-4],
        [4.0e-4, -3.0e-4, 1.5e-4],
        [-2.0e-4, 1.5e-4, 2.0e-4],
    ];
    let expected_strain = Strain::new(a[0][0], a[1][1], a[2][2], a[1][2], a[0][2], a[0][1]);
    let expected_stress = material.stress(&expected_strain);
    let scale = sol
        .displacement()
        .iter()
        .map(|u| u.norm())
        .fold(0.0f64, f64::max);
    for &node in &free_nodes {
        let u = sol.displacement()[node];
        let expected = linear_field(mesh.nodes()[node]);
        assert!(
            (u - expected).norm() <= 1e-10 * scale.max(1e-12),
            "patch linear node {node}: {u:?} vs {expected:?}"
        );
    }
    for e in 0..mesh.element_count() {
        for bary in [[0.25f64; 4], [1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]] {
            let strain = sol.element_strain(e, bary).unwrap();
            let stress = sol.element_stress(e, bary).unwrap();
            for (actual, expected, name) in [
                (strain.xx, expected_strain.xx, "exx"),
                (strain.yy, expected_strain.yy, "eyy"),
                (strain.zz, expected_strain.zz, "ezz"),
                (strain.yz, expected_strain.yz, "eyz"),
                (strain.zx, expected_strain.zx, "ezx"),
                (strain.xy, expected_strain.xy, "exy"),
            ] {
                assert!(
                    (actual - expected).abs() <= 1e-8 * expected.abs().max(1e-8),
                    "patch linear {name}: {actual} vs {expected}"
                );
            }
            let ref_mag = expected_stress.xx.value().abs().max(1.0);
            for (actual, expected, name) in [
                (stress.xx.value(), expected_stress.xx.value(), "sxx"),
                (stress.yy.value(), expected_stress.yy.value(), "syy"),
                (stress.zz.value(), expected_stress.zz.value(), "szz"),
                (stress.yz.value(), expected_stress.yz.value(), "syz"),
                (stress.zx.value(), expected_stress.zx.value(), "szx"),
                (stress.xy.value(), expected_stress.xy.value(), "sxy"),
            ] {
                assert!(
                    (actual - expected).abs() <= 1e-8 * ref_mag,
                    "patch linear {name}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn patch_test_reproduces_quadratic_displacement_field_on_irregular_mesh() {
    let linear_mesh = perturbed_cube_mesh();
    let mesh = QuadMesh::from_linear(&linear_mesh).unwrap();
    let material = Stiffness::orthotropic(
        [
            Pressure::new(120.0e9),
            Pressure::new(70.0e9),
            Pressure::new(45.0e9),
        ],
        [0.25, 0.18, 0.31],
        [
            Pressure::new(30.0e9),
            Pressure::new(22.0e9),
            Pressure::new(18.0e9),
        ],
    )
    .unwrap();
    let coeffs = quadratic_coeffs();
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    let mut free_nodes = Vec::new();
    for (i, &p) in mesh.nodes().iter().enumerate() {
        let u = quadratic_eval(&coeffs, p);
        if is_boundary_point(p) {
            prescribed[i] = [Some(u.x), Some(u.y), Some(u.z)];
        } else {
            free_nodes.push(i);
        }
    }
    assert!(
        free_nodes.len() >= 7,
        "expected many interior quadratic nodes"
    );
    let center = Vec3::new(1.0, 1.0, 1.0);
    let h = 1.0f64;
    let stress_at = |q: Vec3<f64>| {
        let st = material.stress(&quadratic_strain(&coeffs, q));
        [
            st.xx.value(),
            st.yy.value(),
            st.zz.value(),
            st.yz.value(),
            st.zx.value(),
            st.xy.value(),
        ]
    };
    let spx = stress_at(Vec3::new(center.x + h, center.y, center.z));
    let smx = stress_at(Vec3::new(center.x - h, center.y, center.z));
    let spy = stress_at(Vec3::new(center.x, center.y + h, center.z));
    let smy = stress_at(Vec3::new(center.x, center.y - h, center.z));
    let spz = stress_at(Vec3::new(center.x, center.y, center.z + h));
    let smz = stress_at(Vec3::new(center.x, center.y, center.z - h));
    let d = |p: [f64; 6], m: [f64; 6], k: usize| (p[k] - m[k]) / (2.0 * h);
    // Stress order: [xx, yy, zz, yz, zx, xy].
    let div_x = d(spx, smx, 0) + d(spy, smy, 5) + d(spz, smz, 4);
    let div_y = d(spx, smx, 5) + d(spy, smy, 1) + d(spz, smz, 3);
    let div_z = d(spx, smx, 4) + d(spy, smy, 3) + d(spz, smz, 2);
    let body = Vec3::new(-div_x, -div_y, -div_z);
    let loads = body_force_loads(
        &mesh,
        Density::new(1.0),
        [
            Acceleration::new(body.x),
            Acceleration::new(body.y),
            Acceleration::new(body.z),
        ],
    )
    .unwrap();
    let sol = solve_quadratic_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions::default(),
    )
    .unwrap();
    let scale = sol
        .displacement()
        .iter()
        .map(|u| u.norm())
        .fold(0.0f64, f64::max);
    for &node in &free_nodes {
        let u = sol.displacement()[node];
        let expected = quadratic_eval(&coeffs, mesh.nodes()[node]);
        assert!(
            (u - expected).norm() <= 1e-9 * scale,
            "patch quadratic node {node}: {u:?} vs {expected:?}"
        );
    }
    for e in 0..mesh.element_count() {
        let bary_list = [
            [0.25, 0.25, 0.25, 0.25],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.5],
        ];
        for bary in bary_list {
            let p = mesh.nodes()[mesh.tets()[e][0]] * bary[0]
                + mesh.nodes()[mesh.tets()[e][1]] * bary[1]
                + mesh.nodes()[mesh.tets()[e][2]] * bary[2]
                + mesh.nodes()[mesh.tets()[e][3]] * bary[3];
            let expected = quadratic_strain(&coeffs, p);
            let strain = sol.element_strain(e, bary).unwrap();
            let stress = sol.element_stress(e, bary).unwrap();
            let expected_stress = material.stress(&expected);
            for (actual, expected, name) in [
                (strain.xx, expected.xx, "exx"),
                (strain.yy, expected.yy, "eyy"),
                (strain.zz, expected.zz, "ezz"),
                (strain.yz, expected.yz, "eyz"),
                (strain.zx, expected.zx, "ezx"),
                (strain.xy, expected.xy, "exy"),
            ] {
                assert!(
                    (actual - expected).abs() <= 1e-8,
                    "patch quad {name}: {actual} vs {expected}"
                );
            }
            let ref_mag = expected_stress
                .xx
                .value()
                .abs()
                .max(expected_stress.yy.value().abs())
                .max(1.0);
            for (actual, expected, name) in [
                (stress.xx.value(), expected_stress.xx.value(), "sxx"),
                (stress.yy.value(), expected_stress.yy.value(), "syy"),
                (stress.zz.value(), expected_stress.zz.value(), "szz"),
                (stress.yz.value(), expected_stress.yz.value(), "syz"),
                (stress.zx.value(), expected_stress.zx.value(), "szx"),
                (stress.xy.value(), expected_stress.xy.value(), "sxy"),
            ] {
                assert!(
                    (actual - expected).abs() <= 1e-7 * ref_mag,
                    "patch quad {name}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn consistent_and_lumped_mass_preserve_total_mass_and_are_positive() {
    let linear_mesh = perturbed_cube_mesh();
    let mesh = QuadMesh::from_linear(&linear_mesh).unwrap();
    let rho = 2700.0;
    let density = Density::new(rho);
    let volume = mesh.volume().value();
    assert!((volume - 8.0).abs() < 1e-9, "volume {volume}");
    let consistent = assemble_consistent_mass(&mesh, density).unwrap();
    let lumped = assemble_lumped_mass(&mesh, density).unwrap();
    let ndof = 3 * mesh.node_count();
    let mut ones = vec![0.0f64; ndof];
    for comp in 0..3 {
        for i in (comp..ndof).step_by(3) {
            ones[i] = 1.0;
        }
    }
    let mut m_ones = vec![0.0f64; ndof];
    consistent.mul_vec(&ones, &mut m_ones);
    let total_consistent: f64 = ones
        .iter()
        .zip(m_ones.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / 3.0;
    let total_lumped: f64 = lumped.iter().sum::<f64>() / 3.0;
    let expected = rho * volume;
    assert!((total_consistent - expected).abs() / expected < 1e-12);
    assert!((total_lumped - expected).abs() / expected < 1e-12);
    assert!(lumped.iter().all(|&m| m > 0.0));
    let v = 2.5f64;
    let mut x = vec![0.0; ndof];
    for comp in 0..3 {
        for i in (comp..ndof).step_by(3) {
            x[i] = v;
        }
    }
    let mut mx = vec![0.0; ndof];
    consistent.mul_vec(&x, &mut mx);
    let ke_c: f64 = 0.5 * x.iter().zip(mx.iter()).map(|(a, b)| a * b).sum::<f64>();
    let ke_l: f64 = 0.5 * (0..ndof).map(|i| lumped[i] * x[i] * x[i]).sum::<f64>();
    let expected_ke = 0.5 * expected * 3.0 * v * v;
    assert!((ke_c - expected_ke).abs() / expected_ke < 1e-12);
    assert!((ke_l - expected_ke).abs() / expected_ke < 1e-12);
}

#[test]
fn body_force_and_surface_loads_have_exact_resultants() {
    let linear_mesh = perturbed_cube_mesh();
    let mesh = QuadMesh::from_linear(&linear_mesh).unwrap();
    let rho = 800.0;
    let a = [1.5f64, -0.75, 2.25];
    let loads = body_force_loads(
        &mesh,
        Density::new(rho),
        [
            Acceleration::new(a[0]),
            Acceleration::new(a[1]),
            Acceleration::new(a[2]),
        ],
    )
    .unwrap();
    let mut sum = Vec3::zero();
    for f in &loads {
        sum = sum + *f;
    }
    let mass = rho * mesh.volume().value();
    for (actual, expected, name) in [
        (sum.x, mass * a[0], "sum fx"),
        (sum.y, mass * a[1], "sum fy"),
        (sum.z, mass * a[2], "sum fz"),
    ] {
        assert!(
            (actual - expected).abs() <= 1e-10 * expected.abs(),
            "{name}"
        );
    }
    let faces = mesh.boundary_faces();
    let x_face: Vec<_> = faces
        .iter()
        .copied()
        .filter(|face| face.nodes.iter().all(|&n| mesh.nodes()[n].x >= 2.0 - 1e-9))
        .collect();
    let area: f64 = x_face
        .iter()
        .map(|face| {
            let pa = mesh.nodes()[face.nodes[0]];
            let pb = mesh.nodes()[face.nodes[1]];
            let pc = mesh.nodes()[face.nodes[2]];
            0.5 * (pb - pa).cross(pc - pa).norm()
        })
        .sum();
    assert!((area - 4.0).abs() < 1e-10, "face area {area}");
    let traction = [
        Pressure::new(50.0),
        Pressure::new(-20.0),
        Pressure::new(10.0),
    ];
    let tloads = surface_traction_loads(&mesh, &x_face, traction).unwrap();
    let mut tsum = Vec3::zero();
    for f in &tloads {
        tsum = tsum + *f;
    }
    assert!((tsum.x - 4.0 * 50.0).abs() < 1e-9);
    assert!((tsum.y - 4.0 * -20.0).abs() < 1e-9);
    assert!((tsum.z - 4.0 * 10.0).abs() < 1e-9);
    let ploads = surface_pressure_loads(&mesh, &x_face, Pressure::new(100.0)).unwrap();
    let mut psum = Vec3::zero();
    for f in &ploads {
        psum = psum + *f;
    }
    assert!(
        (psum.x + 100.0 * 4.0).abs() < 1e-9,
        "pressure resultant x {}",
        psum.x
    );
    assert!(psum.y.abs() < 1e-9 && psum.z.abs() < 1e-9);
}

#[test]
fn rotated_anisotropic_problem_gives_the_same_solution_rotated_back() {
    let linear_mesh = TetMesh::box_grid(2, 1, 1, Vec3::new(4.0, 1.0, 1.0)).unwrap();
    let mesh = QuadMesh::from_linear(&linear_mesh).unwrap();
    let material = Stiffness::orthotropic(
        [
            Pressure::new(60.0e9),
            Pressure::new(18.0e9),
            Pressure::new(25.0e9),
        ],
        [0.22, 0.31, 0.14],
        [
            Pressure::new(9.0e9),
            Pressure::new(12.0e9),
            Pressure::new(7.0e9),
        ],
    )
    .unwrap();
    let q = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0), 0.83);
    let rotated_material = material.rotated(q).unwrap();

    let n = mesh.node_count();
    let bc: Vec<[Option<f64>; 3]> = mesh
        .nodes()
        .iter()
        .map(|&p| {
            if p.x <= 1e-12 {
                [Some(0.0), Some(0.0), Some(0.0)]
            } else {
                [None, None, None]
            }
        })
        .collect();
    let faces = mesh.boundary_faces();
    let tip_faces: Vec<_> = faces
        .iter()
        .copied()
        .filter(|face| face.nodes.iter().all(|&i| mesh.nodes()[i].x >= 4.0 - 1e-9))
        .collect();
    let traction = [
        Pressure::new(0.0),
        Pressure::new(2.0e6),
        Pressure::new(-7.0e6),
    ];
    let loads = surface_traction_loads(&mesh, &tip_faces, traction).unwrap();
    let options = SolveOptions {
        tolerance: 1e-11,
        max_iterations: 20_000,
    };
    let sol = solve_quadratic_elasticity(&mesh, &material, &bc, &loads, &options).unwrap();

    let rot_lin = TetMesh::new(
        linear_mesh.nodes().iter().map(|&p| q.rotate(p)).collect(),
        linear_mesh.tets().to_vec(),
    )
    .unwrap();
    let rot_mesh = QuadMesh::from_linear(&rot_lin).unwrap();
    assert_eq!(rot_mesh.node_count(), n);
    let rot_faces: Vec<_> = rot_mesh
        .boundary_faces()
        .into_iter()
        .filter(|face| {
            let c = (rot_mesh.nodes()[face.nodes[0]]
                + rot_mesh.nodes()[face.nodes[1]]
                + rot_mesh.nodes()[face.nodes[2]])
                * (1.0 / 3.0);
            q.conjugate().rotate(c).x >= 4.0 - 1e-7
        })
        .collect();
    let t = Vec3::new(
        traction[0].value(),
        traction[1].value(),
        traction[2].value(),
    );
    let rt = q.rotate(t);
    let rot_loads = surface_traction_loads(
        &rot_mesh,
        &rot_faces,
        [
            Pressure::new(rt.x),
            Pressure::new(rt.y),
            Pressure::new(rt.z),
        ],
    )
    .unwrap();
    let rot_bc: Vec<[Option<f64>; 3]> = rot_mesh
        .nodes()
        .iter()
        .map(|&p| {
            if q.conjugate().rotate(p).x <= 1e-9 {
                [Some(0.0), Some(0.0), Some(0.0)]
            } else {
                [None, None, None]
            }
        })
        .collect();
    let sol_rot =
        solve_quadratic_elasticity(&rot_mesh, &rotated_material, &rot_bc, &rot_loads, &options)
            .unwrap();
    let mut max_diff = 0.0f64;
    let mut max_u = 0.0f64;
    for i in 0..n {
        let u_back = q.conjugate().rotate(sol_rot.displacement()[i]);
        let u = sol.displacement()[i];
        max_u = max_u.max(u.norm());
        max_diff = max_diff.max((u_back - u).norm());
    }
    assert!(
        max_diff <= 1e-8 * max_u,
        "rotation invariance: max diff {max_diff:e}, max u {max_u:e}"
    );
}
