//! Tests for finite-deformation Neo-Hookean hyperelasticity and Gaussian
//! rubber elasticity.
//!
//! Independent references: numerical differentiation of the strain energy,
//! the incompressible uniaxial solution `P = μ(λ − λ⁻²)`,
//! `λ_t = λ⁻¹ᐟ²`, the small-strain limit `E = 3μ`, and the compressible
//! uniaxial equilibrium equation solved independently in the test.
//!
//! Terms: PH-04-044, PH-04-043, PH-04-013

use echo_continuum::elastic::{
    HyperelasticOptions, NeoHookean, SolveOptions, TetMesh, solve_neo_hookean,
    uniaxial_incompressible,
};
use echo_core::math::Vec3;
use echo_core::units::Pressure;

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn assert_rel(a: f64, b: f64, tol: f64, what: &str) {
    let e = rel_err(a, b);
    assert!(
        e <= tol,
        "{what}: actual {a:e}, expected {b:e}, rel err {e:e} > {tol:e}"
    );
}

fn diag(a: f64, b: f64, c: f64) -> [[f64; 3]; 3] {
    [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
}

#[test]
fn neo_hookean_energy_and_stress_are_consistent_at_reference_and_small_strain() {
    let mu = 2.0e6;
    let lambda = 5.0e6;
    let mat = NeoHookean::new(Pressure::new(mu), Pressure::new(lambda)).unwrap();
    // Reference state: W = 0, P = 0.
    let identity = diag(1.0, 1.0, 1.0);
    assert!(mat.strain_energy(identity).unwrap().value().abs() < 1e-9);
    let p0 = mat.first_piola(identity).unwrap();
    for row in &p0 {
        for v in row {
            assert!(v.abs() < 1e-9);
        }
    }

    // Small strain: P = lambda tr(eps) I + 2 mu eps + O(eps^2).
    let eps = 1e-7;
    let f = [
        [1.0 + eps, 2.0 * eps, 0.0],
        [0.0, 1.0 - 0.5 * eps, 0.0],
        [0.0, 0.0, 1.0 + 0.3 * eps],
    ];
    let p = mat.first_piola(f).unwrap();
    let tr = eps - 0.5 * eps + 0.3 * eps;
    let expected00 = lambda * tr + 2.0 * mu * eps;
    let expected11 = lambda * tr + 2.0 * mu * (-0.5 * eps);
    let expected01 = 2.0 * mu * (1.0 * eps); // symmetric small strain tensor eps_01 = eps
    assert_rel(p[0][0], expected00, 1e-5, "small strain P00");
    assert_rel(p[1][1], expected11, 1e-5, "small strain P11");
    assert_rel(p[0][1], expected01, 1e-5, "small strain P01");
    assert_rel(p[1][0], expected01, 1e-5, "small strain P10 (symmetric)");

    // Arbitrary deformation: P_ij = dW/dF_ij by central differences.
    let f = [[1.12, 0.08, -0.03], [0.02, 0.95, 0.05], [-0.01, 0.03, 1.05]];
    let p = mat.first_piola(f).unwrap();
    let h = 1e-7;
    for a in 0..3 {
        for b in 0..3 {
            let mut fp = f;
            let mut fm = f;
            fp[a][b] += h;
            fm[a][b] -= h;
            let wp = mat.strain_energy(fp).unwrap().value();
            let wm = mat.strain_energy(fm).unwrap().value();
            let numeric = (wp - wm) / (2.0 * h);
            assert_rel(p[a][b], numeric, 1e-6, "P = dW/dF finite difference");
        }
    }
    // Invalid F (inverted) is rejected.
    assert!(mat.strain_energy(diag(-1.0, 1.0, 1.0)).is_err());
    assert!(mat.first_piola(diag(1.0, -1.0, 1.0)).is_err());
}

#[test]
fn incompressible_uniaxial_rubber_matches_gaussian_network() {
    let mu = 1.5e6;
    for stretch in [1.001f64, 1.5, 2.0, 3.0] {
        let u = uniaxial_incompressible(Pressure::new(mu), stretch).unwrap();
        let expected_p = mu * (stretch - 1.0 / (stretch * stretch));
        let expected_lt = 1.0 / stretch.sqrt();
        let expected_w = 0.5 * mu * (stretch * stretch + 2.0 / stretch - 3.0);
        assert_rel(
            u.nominal_stress.value(),
            expected_p,
            1e-12,
            "P = mu(lambda-lambda^-2)",
        );
        assert_rel(
            u.transverse_stretch,
            expected_lt,
            1e-12,
            "lambda_t = lambda^-1/2",
        );
        assert_rel(u.energy_density.value(), expected_w, 1e-12, "W = mu/2(...)");
        // dW/dlambda = P by central difference of the energy formula.
        let h = 1e-6 * stretch;
        let w_plus = 0.5 * mu * ((stretch + h).powi(2) + 2.0 / (stretch + h) - 3.0);
        let w_minus = 0.5 * mu * ((stretch - h).powi(2) + 2.0 / (stretch - h) - 3.0);
        assert_rel(
            u.nominal_stress.value(),
            (w_plus - w_minus) / (2.0 * h),
            1e-7,
            "P = dW/dlambda",
        );
        // Engineering Poisson ratio in the incompressible limit.
        if stretch > 1.01 {
            let nu_eng = -(u.transverse_stretch - 1.0) / (stretch - 1.0);
            assert!(nu_eng > 0.2 && nu_eng < 0.4, "nu_eng = {nu_eng}");
        }
    }
    // Small-strain limit: P/(lambda-1) -> 3 mu.
    let eps = 1e-3;
    let u = uniaxial_incompressible(Pressure::new(mu), 1.0 + eps).unwrap();
    assert_rel(u.nominal_stress.value() / eps, 3.0 * mu, 2e-3, "E = 3 mu");
    // Stretch must be positive.
    assert!(uniaxial_incompressible(Pressure::new(mu), 0.0).is_err());
    assert!(uniaxial_incompressible(Pressure::new(mu), -1.0).is_err());
    assert!(uniaxial_incompressible(Pressure::new(-1.0), 1.5).is_err());
}

fn prescribed_uniaxial_cube(
    mesh: &TetMesh,
    length: f64,
    axial_stretch: f64,
) -> Vec<[Option<f64>; 3]> {
    let tol = 1e-12;
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    for (i, p) in mesh.nodes().iter().enumerate() {
        if p.x <= tol {
            prescribed[i][0] = Some(0.0);
        } else if (p.x - length).abs() <= tol {
            prescribed[i][0] = Some((axial_stretch - 1.0) * length);
        }
        if p.y <= tol {
            prescribed[i][1] = Some(0.0);
        }
        if p.z <= tol {
            prescribed[i][2] = Some(0.0);
        }
    }
    prescribed
}

/// Independent compressible uniaxial solve for the lateral stretch and stress
/// using a bisection on mu lt^2 + lambda ln(lambda lt^2) - mu = 0.
fn compressible_uniaxial_reference(mu: f64, lambda: f64, stretch: f64) -> (f64, f64) {
    let f = |lt: f64| mu * lt * lt + lambda * (stretch * lt * lt).ln() - mu;
    let (mut lo, mut hi) = (1e-8f64, 1.0f64);
    while f(hi) < 0.0 {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lt = 0.5 * (lo + hi);
    let stress = mu * stretch + (lambda * (stretch * lt * lt).ln() - mu) / stretch;
    (lt, stress)
}

#[test]
fn neo_hookean_fe_cube_uniaxial_tension_matches_analytic_homogeneous_state() {
    let mu = 1.0e6;
    let lambda = 1.5e6;
    let material = NeoHookean::new(Pressure::new(mu), Pressure::new(lambda)).unwrap();
    let length = 1.0;
    let mesh = TetMesh::box_grid(2, 2, 2, Vec3::new(length, length, length)).unwrap();
    let volume = length * length * length;
    for stretch in [1.5f64, 2.0] {
        let prescribed = prescribed_uniaxial_cube(&mesh, length, stretch);
        let loads = vec![Vec3::zero(); mesh.node_count()];
        let options = HyperelasticOptions {
            load_steps: 4,
            pcg: SolveOptions {
                tolerance: 1e-10,
                max_iterations: 20_000,
            },
            ..HyperelasticOptions::default()
        };
        let sol = solve_neo_hookean(&mesh, &material, &prescribed, &loads, &options).unwrap();
        let (lt, p_ref) = compressible_uniaxial_reference(mu, lambda, stretch);
        assert_rel(
            material.uniaxial_lateral_stretch(stretch).unwrap(),
            lt,
            1e-9,
            "material lateral stretch vs test bisection",
        );
        assert_rel(
            material.uniaxial_nominal_stress(stretch).unwrap().value(),
            p_ref,
            1e-9,
            "material nominal stress vs test bisection",
        );
        // Homogeneous deformation at every node.
        for (i, node) in mesh.nodes().iter().enumerate() {
            let u = sol.displacement()[i];
            let expected = Vec3::new(
                (stretch - 1.0) * node.x,
                (lt - 1.0) * node.y,
                (lt - 1.0) * node.z,
            );
            assert!(
                (u.x - expected.x).abs() < 1e-8,
                "node {i} u_x: {} vs {}",
                u.x,
                expected.x
            );
            assert!(
                (u.y - expected.y).abs() < 1e-8,
                "node {i} u_y: {} vs {}",
                u.y,
                expected.y
            );
            assert!(
                (u.z - expected.z).abs() < 1e-8,
                "node {i} u_z: {} vs {}",
                u.z,
                expected.z
            );
        }
        // Nominal stress from the reaction resultant on x = L.
        let force = sol.reaction_resultant_on_plane(0, length, 1e-12).value();
        assert_rel(
            force / (length * length),
            p_ref,
            1e-7,
            "reaction resultant / A0 = P11",
        );
        // Strain energy = V0 W(F).
        let f = diag(stretch, lt, lt);
        let w = material.strain_energy(f).unwrap().value();
        assert_rel(
            sol.total_energy().value(),
            volume * w,
            1e-7,
            "total hyperelastic energy",
        );
        assert!(
            sol.reaction_resultant_on_plane(1, 0.0, 1e-12).value().abs() < 1e-5 * p_ref,
            "lateral reaction free"
        );
        assert!(
            sol.reaction_resultant_on_plane(2, 0.0, 1e-12).value().abs() < 1e-5 * p_ref,
            "lateral reaction free z"
        );
        // Lateral stretch measured on the y = L face.
        let measured_lt = sol.plane_stretch(1, length, 1e-12).unwrap();
        assert_rel(measured_lt, lt, 1e-7, "plane stretch on y=L");
    }
}

#[test]
fn nearly_incompressible_neo_hookean_approaches_rubber_stretch() {
    let mu = 1.0e6;
    let poisson = 0.495;
    let young = 2.0 * mu * (1.0 + poisson);
    let material = NeoHookean::from_young_poisson(Pressure::new(young), poisson).unwrap();
    let length = 1.0;
    let mesh = TetMesh::box_grid(1, 1, 1, Vec3::new(1.0, 1.0, 1.0)).unwrap();
    let stretch = 1.5;
    let prescribed = prescribed_uniaxial_cube(&mesh, length, stretch);
    let loads = vec![Vec3::zero(); mesh.node_count()];
    let options = HyperelasticOptions {
        load_steps: 200,
        pcg: SolveOptions {
            tolerance: 1e-10,
            max_iterations: 50_000,
        },
        ..HyperelasticOptions::default()
    };
    let sol = solve_neo_hookean(&mesh, &material, &prescribed, &loads, &options).unwrap();
    let incomp = uniaxial_incompressible(Pressure::new(mu), stretch).unwrap();
    let p_fe = sol.reaction_resultant_on_plane(0, length, 1e-12).value();
    let err_p = rel_err(p_fe, incomp.nominal_stress.value());
    assert!(
        err_p < 0.03,
        "nearly incompressible stress {p_fe:e} vs rubber {} (rel {err_p:e})",
        incomp.nominal_stress.value()
    );
    let lt_fe = sol.plane_stretch(1, length, 1e-12).unwrap();
    let err_lt = rel_err(lt_fe, incomp.transverse_stretch);
    assert!(
        err_lt < 0.01,
        "nearly incompressible lambda_t {lt_fe} vs {} (rel {err_lt:e})",
        incomp.transverse_stretch
    );
}
