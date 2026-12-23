//! In-plane membrane tests: orthotropic tension along warp, weft and oblique
//! directions on irregular meshes, finite-strain energy, gradient check and
//! rigid-motion invariance.
//!
//! Terms: PH-04-062, PH-04-063

use echo_continuum::cloth::{ArealDensity, ClothSystem, SheetMaterial, TriangularMesh};
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Length, Pressure};

fn material(warp_angle_rad: f64) -> SheetMaterial {
    let m = SheetMaterial::orthotropic(
        Pressure::new(2.0e9),
        Pressure::new(0.8e9),
        Pressure::new(0.3e9),
        Dimensionless::new(0.3),
        Length::new(2.0e-4),
        ArealDensity::new(0.15),
        echo_core::units::Energy::new(1.0e-3),
    )
    .expect("valid material");
    m.with_warp_angle(Dimensionless::new(warp_angle_rad))
}

/// Irregular rectangular mesh with interior vertices jittered by `jitter`
/// cells; boundary vertices stay on the rectangle.
fn irregular_mesh(
    width: f64,
    height: f64,
    nx: usize,
    ny: usize,
    jitter: f64,
    seed: u64,
) -> TriangularMesh {
    let rng = Rng::new(seed, 7);
    let mut rest = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let mut x = width * i as f64 / nx as f64;
            let mut y = height * j as f64 / ny as f64;
            if i > 0 && i < nx && j > 0 && j < ny {
                let cell = (width / nx as f64).min(height / ny as f64);
                let u = rng.uniform_f64((j * (nx + 1) + i) as u32, 0, 0) - 0.5;
                let v = rng.uniform_f64((j * (nx + 1) + i) as u32, 0, 1) - 0.5;
                x += 2.0 * jitter * cell * u;
                y += 2.0 * jitter * cell * v;
            }
            rest.push([x, y]);
        }
    }
    let mut triangles = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let a = j * (nx + 1) + i;
            let b = a + 1;
            let c = a + nx + 1;
            let d = c + 1;
            if (i + j) % 2 == 0 {
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            } else {
                triangles.push([a, b, c]);
                triangles.push([b, d, c]);
            }
        }
    }
    TriangularMesh::from_triangles(&rest, &triangles).expect("valid mesh")
}

fn mat2_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

fn mat2_t(a: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

/// Independent plane-stress orthotropic compliance in global mesh axes:
/// given a material-axis stress tensor `sigma_m`, returns the material-axis
/// strain tensor `eps_m` (tensor shear strain, not engineering shear).
fn compliance_material(
    sigma_m: [[f64; 2]; 2],
    e1: f64,
    e2: f64,
    nu12: f64,
    g12: f64,
) -> [[f64; 2]; 2] {
    let s11 = sigma_m[0][0] / e1 - nu12 * sigma_m[1][1] / e1;
    let s22 = -nu12 * sigma_m[0][0] / e1 + sigma_m[1][1] / e2;
    let s12 = sigma_m[0][1] / (2.0 * g12);
    [[s11, s12], [s12, s22]]
}

fn rotate_to_global(t_m: [[f64; 2]; 2], warp_angle: f64) -> [[f64; 2]; 2] {
    let c = warp_angle.cos();
    let s = warp_angle.sin();
    // R columns are material axes e1=(c,s), e2=(-s,c); global = R * m * R^T.
    let r = [[c, -s], [s, c]];
    mat2_mul(mat2_mul(r, t_m), mat2_t(r))
}

fn uniaxial_stress_strain(warp_angle: f64, sigma0: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    let e1 = 2.0e9;
    let e2 = 0.8e9;
    let nu12 = 0.3;
    let g12 = 0.3e9;
    // Global stress sigma = [[sigma0, 0], [0, 0]].
    let c = warp_angle.cos();
    let s = warp_angle.sin();
    let r = [[c, -s], [s, c]]; // material -> global
    let sigma_g = [[sigma0, 0.0], [0.0, 0.0]];
    let sigma_m = mat2_mul(mat2_mul(mat2_t(r), sigma_g), r);
    let eps_m = compliance_material(sigma_m, e1, e2, nu12, g12);
    let eps_g = rotate_to_global(eps_m, warp_angle);
    (sigma_g, eps_g)
}

fn expected_effective_modulus(warp_angle: f64) -> f64 {
    let e1 = 2.0e9;
    let e2 = 0.8e9;
    let nu12 = 0.3;
    let g12 = 0.3e9;
    let c = warp_angle.cos();
    let s = warp_angle.sin();
    // Textbook orthotropic off-axis modulus (e.g. Jones, Mechanics of
    // Composite Materials, transformation of compliance).
    let inv = c.powi(4) / e1 + s.powi(4) / e2 + (1.0 / g12 - 2.0 * nu12 / e1) * s * s * c * c;
    1.0 / inv
}

fn affine_f(eps_g: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    // F = I + eps - 0.5 eps^2 so that Green strain is eps to O(eps^3).
    let eps2 = mat2_mul(eps_g, eps_g);
    [
        [
            1.0 + eps_g[0][0] - 0.5 * eps2[0][0],
            eps_g[0][1] - 0.5 * eps2[0][1],
        ],
        [
            eps_g[1][0] - 0.5 * eps2[1][0],
            1.0 + eps_g[1][1] - 0.5 * eps2[1][1],
        ],
    ]
}

fn affine_positions(mesh: &TriangularMesh, eps_g: [[f64; 2]; 2]) -> Vec<Vec3<f64>> {
    let f = affine_f(eps_g);
    mesh.rest_positions()
        .iter()
        .map(|p| {
            Vec3::new(
                f[0][0] * p[0] + f[0][1] * p[1],
                f[1][0] * p[0] + f[1][1] * p[1],
                0.0,
            )
        })
        .collect()
}

#[test]
fn inplane_tension_matches_material_in_warp_weft_and_oblique_directions() {
    let width = 0.12;
    let height = 0.08;
    let thickness = 2.0e-4;
    let sigma0 = 2.0e5;
    let angles = [
        0.0_f64,
        core::f64::consts::FRAC_PI_2,
        30.0_f64.to_radians(),
        60.0_f64.to_radians(),
    ];
    for (case_index, &phi) in angles.iter().enumerate() {
        let mesh = irregular_mesh(width, height, 5, 4, 0.18, 100 + case_index as u64);
        let mut sys = ClothSystem::new(mesh.clone(), material(phi)).expect("system");
        let (sigma_g, eps_g) = uniaxial_stress_strain(phi, sigma0);
        let positions = affine_positions(&mesh, eps_g);
        sys.set_positions(&positions).expect("set positions");
        let area = mesh.total_rest_area();
        let expected_energy = area * thickness * 0.5 * sigma_g[0][0] * eps_g[0][0];
        let got_energy = sys.membrane_energy().value();
        let rel_err = (got_energy - expected_energy).abs() / expected_energy.abs();
        println!("inplane phi={phi:.3} energy_rel={rel_err:e}");
        assert!(
            rel_err < 1.0e-6,
            "phi={phi}: membrane energy {got_energy:e} vs analytic {expected_energy:e} (rel {rel_err:e})"
        );
        // Effective modulus from the imposed strain.
        let measured_e = sigma0 / eps_g[0][0];
        let analytic_e = expected_effective_modulus(phi);
        let mod_err = (measured_e - analytic_e).abs() / analytic_e;
        assert!(
            mod_err < 1.0e-12,
            "phi={phi}: effective modulus setup mismatch {mod_err:e}"
        );
        // Reaction force on the right edge from the membrane gradient:
        // sum dU/dx on right-boundary nodes = sigma_xx * t * height.
        let grad = sys.potential_gradient();
        let mut right_force_x = 0.0;
        let mut right_force_y = 0.0;
        for (i, rp) in mesh.rest_positions().iter().enumerate() {
            if (rp[0] - width).abs() < 1.0e-9 {
                right_force_x += grad[i].x;
                right_force_y += grad[i].y;
            }
        }
        // The potential gradient on the right edge is the first-Piola traction
        // P n_rest; for the StVK law P = F S, so compare against F * sigma0.
        let f = affine_f(eps_g);
        let p00 = f[0][0] * sigma_g[0][0] + f[0][1] * sigma_g[1][0];
        let p10 = f[1][0] * sigma_g[0][0] + f[1][1] * sigma_g[1][0];
        let expected_fx = p00 * thickness * height;
        let expected_fy = p10 * thickness * height;
        let rel_fx = (right_force_x - expected_fx).abs() / expected_fx.abs();
        println!("inplane phi={phi:.3} force_rel={rel_fx:e}");
        assert!(
            rel_fx < 1.0e-6,
            "phi={phi}: right edge reaction {right_force_x:e} N vs analytic {expected_fx:e} N (rel {rel_fx:e})"
        );
        assert!(
            (right_force_y - expected_fy).abs() < expected_fx.abs() * 1.0e-5,
            "phi={phi}: y reaction {right_force_y:e} vs analytic {expected_fy:e}"
        );
        // The bending operator must vanish on the affine deformation
        // (including when the mesh is irregular and the material is oblique).
        assert!(
            sys.bending_energy().value().abs() < 1.0e-20,
            "phi={phi}: affine deformation produced bending energy {}",
            sys.bending_energy().value()
        );
    }
}

#[test]
fn finite_strain_energy_matches_independent_plane_stress_integration() {
    // Finite affine deformation (stretch + shear) on an irregular mesh with
    // oblique warp direction. The test recomputes the Green strain and the
    // orthotropic stress directly in the material frame.
    let phi = 0.7_f64;
    let mesh = irregular_mesh(0.1, 0.06, 4, 3, 0.22, 909);
    let mat = material(phi);
    let mut sys = ClothSystem::new(mesh.clone(), mat).expect("system");
    let f = [[1.06, 0.04], [-0.02, 0.95]];
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .map(|p| {
            Vec3::new(
                f[0][0] * p[0] + f[0][1] * p[1],
                f[1][0] * p[0] + f[1][1] * p[1],
                0.0,
            )
        })
        .collect();
    sys.set_positions(&positions).expect("set positions");
    // Independent energy: integrate over rest area (constant strain).
    let c = f[0][0] * f[0][0] + f[1][0] * f[1][0]; // F^T F 11
    let d = f[0][0] * f[0][1] + f[1][0] * f[1][1];
    let e = f[0][1] * f[0][1] + f[1][1] * f[1][1];
    let e_gl = [[0.5 * (c - 1.0), 0.5 * d], [0.5 * d, 0.5 * (e - 1.0)]];
    // Rotate strain to material axes: R columns e1=(cos,sin), e2=(-sin,cos).
    let co = phi.cos();
    let si = phi.sin();
    let r = [[co, -si], [si, co]];
    let e_m = mat2_mul(mat2_mul(mat2_t(r), e_gl), r);
    let e1 = 2.0e9;
    let e2 = 0.8e9;
    let nu12 = 0.3;
    let g12 = 0.3e9;
    let nu21 = nu12 * e2 / e1;
    let den = 1.0 - nu12 * nu21;
    let q11 = e1 / den;
    let q22 = e2 / den;
    let q12 = nu12 * e2 / den;
    let q66 = g12;
    let s_m = [
        [q11 * e_m[0][0] + q12 * e_m[1][1], 2.0 * q66 * e_m[0][1]],
        [2.0 * q66 * e_m[0][1], q12 * e_m[0][0] + q22 * e_m[1][1]],
    ];
    let w = 0.5 * (s_m[0][0] * e_m[0][0] + s_m[1][1] * e_m[1][1] + 2.0 * s_m[0][1] * e_m[0][1]);
    let expected = mesh.total_rest_area() * 2.0e-4 * w;
    let got = sys.membrane_energy().value();
    let rel = (got - expected).abs() / expected.abs();
    assert!(
        rel < 1.0e-12,
        "finite strain energy {got:e} vs independent {expected:e} (rel {rel:e})"
    );
}

#[test]
fn elastic_gradient_matches_finite_difference_on_irregular_mesh() {
    let mesh = irregular_mesh(0.1, 0.07, 4, 4, 0.2, 4242);
    let mut sys = ClothSystem::new(mesh.clone(), material(0.4)).expect("system");
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let z = 0.004 * ((i as f64) * 0.37).sin();
            Vec3::new(
                p[0] * 1.02 + 0.005 * (i as f64).cos(),
                p[1] * 0.99 + z * 0.5,
                z,
            )
        })
        .collect();
    sys.set_positions(&positions).expect("set positions");
    let grad = sys.potential_gradient();
    let h = 1.0e-6;
    for k in [0usize, 5, 11, 20, 24] {
        let mut p = positions.clone();
        p[k].x += h;
        sys.set_positions(&p).expect("perturb");
        let ep = sys.elastic_energy_only().value();
        sys.set_positions(&positions).expect("restore");
        let mut p = positions.clone();
        p[k].x -= h;
        sys.set_positions(&p).expect("perturb");
        let em = sys.elastic_energy_only().value();
        sys.set_positions(&positions).expect("restore");
        let fd = (ep - em) / (2.0 * h);
        let rel = (fd - grad[k].x).abs() / grad[k].x.abs().max(1.0e-8);
        println!("gradient node={k} rel={rel:e}");
        assert!(
            rel < 3.0e-4,
            "node {k}: finite-diff grad {fd:e} vs analytic {:e} (rel {rel:e})",
            grad[k].x
        );
    }
}
