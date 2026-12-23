//! Finite element tests for linear tetrahedral elasticity: patch test,
//! uniaxial tension with Poisson contraction, energy/work balance, PCG and
//! mesh convergence of a 3D cantilever.
//!
//! Terms: PH-04-001, PH-04-043, PH-04-016

use echo_continuum::elastic::beam::{
    BeamSection, RECTANGULAR_SHEAR_CORRECTION, cantilever_timoshenko_deflection,
};
use echo_continuum::elastic::{
    ElasticError, SolveOptions, SparseMatrix, Stiffness, Strain, TetMesh,
    preconditioned_conjugate_gradient, solve_linear_elasticity,
};
use echo_core::math::Vec3;
use echo_core::units::{Force, Length, Pressure};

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

/// Patch test on a 3×3×3 node cube with one interior node. All boundary nodes
/// follow an exact linear displacement field u = A x; the interior node must
/// reproduce it and every element must have the same constant strain.
#[test]
fn patch_test_reproduces_linear_displacement_field() {
    let mesh = TetMesh::box_grid(2, 2, 2, Vec3::new(2.0, 2.0, 2.0)).unwrap();
    let material = Stiffness::isotropic(Pressure::new(210.0e9), 0.3).unwrap();
    // Symmetric displacement-gradient matrix A; diag/offdiag are tensor strains.
    let a = [
        [1.0e-3, 4.0e-4, -2.0e-4],
        [4.0e-4, -3.0e-4, 1.5e-4],
        [-2.0e-4, 1.5e-4, 2.0e-4],
    ];
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    let mut interior = Vec::new();
    for (i, p) in mesh.nodes().iter().enumerate() {
        let on_boundary = p.x <= 1e-12
            || p.x >= 2.0 - 1e-12
            || p.y <= 1e-12
            || p.y >= 2.0 - 1e-12
            || p.z <= 1e-12
            || p.z >= 2.0 - 1e-12;
        let u = [
            a[0][0] * p.x + a[0][1] * p.y + a[0][2] * p.z,
            a[1][0] * p.x + a[1][1] * p.y + a[1][2] * p.z,
            a[2][0] * p.x + a[2][1] * p.y + a[2][2] * p.z,
        ];
        if on_boundary {
            prescribed[i] = [Some(u[0]), Some(u[1]), Some(u[2])];
        } else {
            interior.push((i, p, u));
        }
    }
    assert_eq!(interior.len(), 1, "expected exactly one interior node");
    let loads = vec![Vec3::zero(); mesh.node_count()];
    let sol = solve_linear_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions::default(),
    )
    .unwrap();
    let (idx, p, expected_u) = interior[0];
    let u = sol.displacement()[idx];
    let scale = expected_u[0]
        .abs()
        .max(expected_u[1].abs())
        .max(expected_u[2].abs());
    assert!((u.x - expected_u[0]).abs() <= 1e-11 * scale, "u_x");
    assert!((u.y - expected_u[1]).abs() <= 1e-11 * scale, "u_y");
    assert!((u.z - expected_u[2]).abs() <= 1e-11 * scale, "u_z");
    let _ = p;

    let expected_strain = Strain::new(a[0][0], a[1][1], a[2][2], a[1][2], a[0][2], a[0][1]);
    let expected_stress = material.stress(&expected_strain);
    for e in 0..mesh.element_count() {
        let strain = sol.element_strain(e).unwrap();
        assert_rel(strain.xx, expected_strain.xx, 1e-10, "patch eps_xx");
        assert_rel(strain.yy, expected_strain.yy, 1e-10, "patch eps_yy");
        assert_rel(strain.zz, expected_strain.zz, 1e-10, "patch eps_zz");
        assert_rel(strain.yz, expected_strain.yz, 1e-10, "patch eps_yz");
        assert_rel(strain.zx, expected_strain.zx, 1e-10, "patch eps_zx");
        assert_rel(strain.xy, expected_strain.xy, 1e-10, "patch eps_xy");
        let stress = sol.element_stress(e).unwrap();
        let ref_mag = expected_stress
            .von_mises()
            .value()
            .max(expected_stress.xx.value().abs());
        for (actual, expected, name) in [
            (stress.xx, expected_stress.xx, "sigma_xx"),
            (stress.yy, expected_stress.yy, "sigma_yy"),
            (stress.zz, expected_stress.zz, "sigma_zz"),
            (stress.yz, expected_stress.yz, "tau_yz"),
            (stress.zx, expected_stress.zx, "tau_zx"),
            (stress.xy, expected_stress.xy, "tau_xy"),
        ] {
            assert!(
                (actual.value() - expected.value()).abs() <= 1e-9 * ref_mag,
                "patch {name}: actual {}, expected {}",
                actual.value(),
                expected.value()
            );
        }
    }
}

/// Uniaxial tension on a cube with symmetry planes: homogeneous strain
/// epsilon_xx = eps, epsilon_yy = epsilon_zz = -nu eps, sigma_xx = E eps.
#[test]
fn uniaxial_tension_has_poisson_contraction_and_energy_balance() {
    let e_mod = 100.0e9;
    let eps = 1.0e-3;
    for nu in [0.25, 0.4] {
        let mesh = TetMesh::box_grid(2, 2, 2, Vec3::new(1.0, 1.0, 1.0)).unwrap();
        let material = Stiffness::isotropic(Pressure::new(e_mod), nu).unwrap();
        let mut prescribed = vec![[None; 3]; mesh.node_count()];
        for (i, p) in mesh.nodes().iter().enumerate() {
            let tol = 1e-12;
            if p.x <= tol {
                prescribed[i][0] = Some(0.0);
            } else if (p.x - 1.0).abs() <= tol {
                prescribed[i][0] = Some(eps * 1.0);
            }
            if p.y <= tol {
                prescribed[i][1] = Some(0.0);
            }
            if p.z <= tol {
                prescribed[i][2] = Some(0.0);
            }
        }
        let loads = vec![Vec3::zero(); mesh.node_count()];
        let sol = solve_linear_elasticity(
            &mesh,
            &material,
            &prescribed,
            &loads,
            &SolveOptions::default(),
        )
        .unwrap();
        for (i, p) in mesh.nodes().iter().enumerate() {
            let u = sol.displacement()[i];
            let expected = Vec3::new(eps * p.x, -nu * eps * p.y, -nu * eps * p.z);
            assert!(
                (u.x - expected.x).abs() <= 1e-11,
                "node {i} u_x: {} vs {}",
                u.x,
                expected.x
            );
            assert!(
                (u.y - expected.y).abs() <= 1e-11,
                "node {i} u_y: {} vs {}",
                u.y,
                expected.y
            );
            assert!(
                (u.z - expected.z).abs() <= 1e-11,
                "node {i} u_z: {} vs {}",
                u.z,
                expected.z
            );
        }
        for e in 0..mesh.element_count() {
            let stress = sol.element_stress(e).unwrap();
            let scale = e_mod * eps;
            assert!(
                (stress.xx.value() - scale).abs() <= 1e-6 * scale,
                "sigma_xx"
            );
            assert!(stress.yy.value().abs() <= 1e-6 * scale, "sigma_yy = 0");
            assert!(stress.zz.value().abs() <= 1e-6 * scale, "sigma_zz = 0");
            assert!(stress.yz.value().abs() <= 1e-6 * scale, "tau_yz = 0");
            assert!(stress.zx.value().abs() <= 1e-6 * scale, "tau_zx = 0");
            assert!(stress.xy.value().abs() <= 1e-6 * scale, "tau_xy = 0");
        }
        // Energy density 1/2 E eps^2 integrated over volume 1 m^3.
        let expected_energy = 0.5 * e_mod * eps * eps;
        assert_rel(
            sol.elastic_energy().value(),
            expected_energy,
            1e-10,
            "elastic energy",
        );
        assert_rel(
            sol.strain_energy().unwrap().value(),
            expected_energy,
            1e-10,
            "element energy",
        );
        assert_rel(
            sol.external_work().value(),
            expected_energy,
            1e-10,
            "external work",
        );
        assert_rel(
            sol.support_work().value(),
            expected_energy,
            1e-10,
            "support work",
        );
        assert!(
            sol.applied_work().value().abs() <= 1e-12,
            "no applied nodal force work"
        );
        // Resultant reaction on x = 1 face equals sigma_xx * area.
        let rx = sol.reaction_resultant_on_plane(0, 1.0, 1e-12).value();
        assert_rel(rx, e_mod * eps * 1.0, 1e-6, "reaction resultant on x=1");
        // PCG converged with a non-trivial residual.
        assert!(sol.pcg_report().converged);
        assert!(sol.iterations() > 0);
    }
}

#[test]
fn pcg_solves_spd_system_and_rejects_indefinite_diagonal() {
    // 1D Dirichlet Laplacian on n interior points (SPD, known solution).
    let n = 24usize;
    let mut triplets = Vec::new();
    for i in 0..n {
        triplets.push((i, i, 2.0));
        if i > 0 {
            triplets.push((i, i - 1, -1.0));
        }
        if i + 1 < n {
            triplets.push((i, i + 1, -1.0));
        }
    }
    let a = SparseMatrix::from_triplets(n, &triplets);
    let x_true: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.37).sin()).collect();
    let mut b = vec![0.0; n];
    a.mul_vec(&x_true, &mut b);
    let mut x = vec![0.0; n];
    let report = preconditioned_conjugate_gradient(&a, &b, &mut x, 1e-12, 5000).unwrap();
    assert!(report.converged);
    for i in 0..n {
        assert!((x[i] - x_true[i]).abs() <= 1e-9, "x[{i}]");
    }
    // Matrix with a non-positive diagonal entry must error.
    let bad = SparseMatrix::from_triplets(2, &[(0, 0, 1.0), (1, 1, -1.0)]);
    let mut x = vec![0.0; 2];
    let err = preconditioned_conjugate_gradient(&bad, &[1.0, 1.0], &mut x, 1e-10, 10).unwrap_err();
    assert!(matches!(err, ElasticError::InvalidMaterial(_)));
}

/// Helper: 3D tetrahedral cantilever along +x, fixed at x = 0, tip shear force
/// in +z distributed over the end face. Returns the area-averaged tip deflection.
#[allow(clippy::too_many_arguments)]
fn cantilever_tip_deflection_fe(
    nx: usize,
    ny: usize,
    nz: usize,
    length: f64,
    width: f64,
    height: f64,
    young: f64,
    nu: f64,
    force: f64,
) -> (f64, usize) {
    let mesh = TetMesh::box_grid(nx, ny, nz, Vec3::new(length, width, height)).unwrap();
    let material = Stiffness::isotropic(Pressure::new(young), nu).unwrap();
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    let mut tip_nodes = Vec::new();
    for (i, p) in mesh.nodes().iter().enumerate() {
        if p.x <= 1e-12 {
            prescribed[i] = [Some(0.0), Some(0.0), Some(0.0)];
        }
        if (p.x - length).abs() <= 1e-12 * length.max(1.0) {
            tip_nodes.push(i);
        }
    }
    let mut loads = vec![Vec3::zero(); mesh.node_count()];
    let per_node = force / tip_nodes.len() as f64;
    for &i in &tip_nodes {
        loads[i] = Vec3::new(0.0, 0.0, per_node);
    }
    let sol = solve_linear_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions {
            tolerance: 1e-11,
            max_iterations: 50_000,
        },
    )
    .unwrap();
    let defl = tip_nodes
        .iter()
        .map(|&i| sol.displacement()[i].z)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    (defl, sol.iterations())
}

#[test]
fn three_d_cantilever_mesh_convergence_toward_timoshenko() {
    let young = 1.0e9;
    let nu = 0.3;
    let length = 10.0;
    let width = 1.0;
    let height = 1.0;
    let force = 1000.0;
    let section = BeamSection::rectangular(
        Pressure::new(young),
        nu,
        Length::new(width),
        Length::new(height),
    )
    .unwrap();
    let reference =
        cantilever_timoshenko_deflection(&section, Length::new(length), Force::new(force))
            .unwrap()
            .value();
    let mut errors = Vec::new();
    // Linear tetrahedra are stiff in bending; refine both the span and the
    // depth so the error falls monotonically toward the Timoshenko reference.
    for (nx, ny, nz) in [(8usize, 2usize, 2usize), (16, 2, 4), (32, 2, 8)] {
        let (d, iters) =
            cantilever_tip_deflection_fe(nx, ny, nz, length, width, height, young, nu, force);
        let rel = (d - reference).abs() / reference;
        errors.push(rel);
        println!(
            "mesh {nx}x{ny}x{nz}: deflection={d:e}, reference={reference:e}, rel={rel:e}, iters={iters}"
        );
        assert!(d > 0.0);
    }
    assert!(errors[0] > 0.5, "coarse mesh should be stiff: {errors:?}");
    assert!(
        errors[1] < 0.7 * errors[0] && errors[2] < 0.7 * errors[1],
        "errors should decrease substantially with refinement: {errors:?}"
    );
    assert!(
        errors[2] < 0.2,
        "finest 3D tetrahedral mesh should be within 20% of Timoshenko: {errors:?}"
    );
}

#[test]
fn rectangular_section_has_expected_area_and_moment() {
    let section = BeamSection::rectangular(
        Pressure::new(1.0e9),
        0.3,
        Length::new(0.2),
        Length::new(0.1),
    )
    .unwrap();
    assert_rel(section.area.value(), 0.02, 1e-12, "area");
    assert_rel(
        section.second_moment.value(),
        0.2 * 0.1f64.powi(3) / 12.0,
        1e-12,
        "I",
    );
    assert_rel(
        section.shear_correction,
        RECTANGULAR_SHEAR_CORRECTION,
        1e-12,
        "kappa",
    );
}
