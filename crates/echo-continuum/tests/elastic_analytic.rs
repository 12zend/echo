//! Analytic solution tests: Lamé thick-walled cylinder and Kirsch stress
//! concentration around a circular hole.
//!
//! Independent references: boundary traction conditions, the radial equilibrium
//! equation, a finite-difference solution of the axisymmetric displacement ODE,
//! numerical quadrature of the strain-energy density, and the far-field /
//! traction-free limits of the Kirsch field.
//!
//! Terms: PH-04-028, PH-04-001, PH-04-043

#![allow(clippy::needless_range_loop)]

use echo_continuum::elastic::{
    CylinderEndCondition, KirschHole, LameCylinder, elliptical_hole_stress_concentration,
};
use echo_core::units::{Length, Pressure};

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

fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        assert!(a[pivot][col].abs() > 1e-300, "singular test matrix");
        a.swap(col, pivot);
        b.swap(col, pivot);
        let d = a[col][col];
        for j in col..n {
            a[col][j] /= d;
        }
        b[col] /= d;
        for row in 0..n {
            if row != col {
                let f = a[row][col];
                if f != 0.0 {
                    for j in col..n {
                        a[row][j] -= f * a[col][j];
                    }
                    b[row] -= f * b[col];
                }
            }
        }
    }
    b
}

fn lame_cylinder(end_condition: CylinderEndCondition) -> LameCylinder {
    let a = Length::new(0.05);
    let b = Length::new(0.10);
    let pi = Pressure::new(80.0e6);
    let po = Pressure::new(10.0e6);
    let e = Pressure::new(200.0e9);
    let nu = 0.27;
    LameCylinder::new(a, b, pi, po, e, nu, end_condition).unwrap()
}

#[test]
fn lame_cylinder_plane_stress_satisfies_boundaries_equilibrium_and_fd_ode() {
    let cyl = lame_cylinder(CylinderEndCondition::PlaneStress);
    let a = cyl.inner_radius().value();
    let b = cyl.outer_radius().value();
    let pi = cyl.inner_pressure().value();
    let po = cyl.outer_pressure().value();
    let e = cyl.young().value();
    let nu = cyl.poisson();

    // Boundary tractions sigma_rr(a) = -p_i, sigma_rr(b) = -p_o.
    assert_rel(
        cyl.radial_stress(Length::new(a)).unwrap().value(),
        -pi,
        1e-12,
        "inner radial stress",
    );
    assert_rel(
        cyl.radial_stress(Length::new(b)).unwrap().value(),
        -po,
        1e-12,
        "outer radial stress",
    );
    // Hoop stress at r=a: p_i (a^2+b^2)/(b^2-a^2) - 2 p_o b^2/(b^2-a^2)
    // (plane stress does not change the stress field).
    let hoop_a_ref = (pi * (a * a + b * b) - 2.0 * po * b * b) / (b * b - a * a);
    assert_rel(
        cyl.hoop_stress(Length::new(a)).unwrap().value(),
        hoop_a_ref,
        1e-12,
        "hoop stress at inner wall",
    );
    assert_rel(
        cyl.axial_stress(Length::new(0.07)).unwrap().value(),
        0.0,
        1e-12,
        "plane stress sigma_zz",
    );

    // Equilibrium d sigma_rr/dr + (sigma_rr - sigma_theta)/r = 0.
    let r0 = 0.073;
    let h = 1e-7;
    let dsr = (cyl.radial_stress(Length::new(r0 + h)).unwrap().value()
        - cyl.radial_stress(Length::new(r0 - h)).unwrap().value())
        / (2.0 * h);
    let sr = cyl.radial_stress(Length::new(r0)).unwrap().value();
    let st = cyl.hoop_stress(Length::new(r0)).unwrap().value();
    let residual = dsr + (sr - st) / r0;
    assert!(
        residual.abs() < 1e-6 * (pi / a),
        "equilibrium residual {residual:e}"
    );

    // Independent finite-difference solve of u'' + u'/r - u/r^2 = 0 with
    // traction boundary conditions (plane stress).
    let n = 200usize;
    let hr = (b - a) / n as f64;
    let faces = n + 1;
    let mut mat = vec![vec![0.0f64; faces]; faces];
    let mut rhs = vec![0.0f64; faces];
    // Interior equations.
    for i in 1..n {
        let r = a + hr * i as f64;
        mat[i][i - 1] = 1.0 / (hr * hr) - 1.0 / (2.0 * hr * r);
        mat[i][i] = -2.0 / (hr * hr) - 1.0 / (r * r);
        mat[i][i + 1] = 1.0 / (hr * hr) + 1.0 / (2.0 * hr * r);
    }
    // Boundary r=a: sigma_rr = E/(1-nu^2) (u' + nu u/r) = -p_i.
    let fac = e / (1.0 - nu * nu);
    mat[0][0] = fac * (-3.0 / (2.0 * hr) + nu / a);
    mat[0][1] = fac * (4.0 / (2.0 * hr));
    mat[0][2] = fac * (-1.0 / (2.0 * hr));
    rhs[0] = -pi;
    // Boundary r=b.
    mat[n][n] = fac * (3.0 / (2.0 * hr) + nu / b);
    mat[n][n - 1] = fac * (-4.0 / (2.0 * hr));
    mat[n][n - 2] = fac * (1.0 / (2.0 * hr));
    rhs[n] = -po;
    let u_fd = solve_dense(mat, rhs);

    // Compare at several radii; second-order FD should be within ~1e-4 rel.
    for frac in [0.1f64, 0.25, 0.5, 0.75, 0.9] {
        let idx = (frac * n as f64).round() as usize;
        let r = a + hr * idx as f64;
        let u_ref = cyl.radial_displacement(Length::new(r)).unwrap().value();
        let err = rel_err(u_fd[idx], u_ref);
        assert!(
            err < 2e-4,
            "FD radial displacement at r={r}: {} vs {}, rel {err:e}",
            u_fd[idx],
            u_ref
        );
    }
    // Also check the Lamé hoop/radial stresses from FD strains at a midpoint.
    let i = n / 2;
    let r = a + hr * i as f64;
    let du = (u_fd[i + 1] - u_fd[i - 1]) / (2.0 * hr);
    let eps_r = du;
    let eps_theta = u_fd[i] / r;
    let sigma_r = fac * (eps_r + nu * eps_theta);
    let sigma_theta = fac * (eps_theta + nu * eps_r);
    assert!((sigma_r - cyl.radial_stress(Length::new(r)).unwrap().value()).abs() < 1e-3 * pi);
    assert!((sigma_theta - cyl.hoop_stress(Length::new(r)).unwrap().value()).abs() < 1e-3 * pi);
}

#[test]
fn lame_cylinder_plane_strain_and_energy_quadrature() {
    let cyl = lame_cylinder(CylinderEndCondition::PlaneStrain);
    let a = cyl.inner_radius().value();
    let b = cyl.outer_radius().value();
    let e = cyl.young().value();
    let nu = cyl.poisson();
    let pi = cyl.inner_pressure().value();
    let po = cyl.outer_pressure().value();
    assert_rel(
        cyl.radial_stress(Length::new(a)).unwrap().value(),
        -pi,
        1e-12,
        "inner traction",
    );
    assert_rel(
        cyl.radial_stress(Length::new(b)).unwrap().value(),
        -po,
        1e-12,
        "outer traction",
    );
    // Plane strain: sigma_zz = nu (sigma_rr + sigma_theta) = 2 nu A.
    for r in [a, 0.06, 0.08, b] {
        let sr = cyl.radial_stress(Length::new(r)).unwrap().value();
        let st = cyl.hoop_stress(Length::new(r)).unwrap().value();
        let sz = cyl.axial_stress(Length::new(r)).unwrap().value();
        assert_rel(sz, nu * (sr + st), 1e-12, "plane strain sigma_zz");
    }
    // Plane-strain boundary value of u_r at r=a and r=b compared with the
    // plane-stress-free closed form u = (1+nu)/E [(1-2nu) A r + B/r].
    let a_coeff = cyl.a_coefficient().value();
    let b_coeff = cyl.b_coefficient();
    for r in [a, 0.055, 0.07, 0.095, b] {
        let u_ref = (1.0 + nu) / e * ((1.0 - 2.0 * nu) * a_coeff * r + b_coeff / r);
        assert_rel(
            cyl.radial_displacement(Length::new(r)).unwrap().value(),
            u_ref,
            1e-12,
            "plane strain radial displacement",
        );
    }
    // Energy per unit length compared with numerical integration of the
    // plane-strain energy density over the annulus.
    let n = 10_000usize;
    let h = (b - a) / n as f64;
    let mut integral = 0.0;
    for i in 0..=n {
        let r = a + h * i as f64;
        let sr = cyl.radial_stress(Length::new(r)).unwrap().value();
        let st = cyl.hoop_stress(Length::new(r)).unwrap().value();
        let sz = cyl.axial_stress(Length::new(r)).unwrap().value();
        // Plane-strain energy density = 1/(2E)[(1+nu)(sr^2+st^2) - 2nu sr st ...]
        // using the general 3D isotropic density: 1/(2E)[sr^2+st^2+sz^2
        // - 2nu(sr st + st sz + sz sr)].
        let w =
            (sr * sr + st * st + sz * sz - 2.0 * nu * (sr * st + st * sz + sz * sr)) / (2.0 * e);
        let weight = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += weight * 2.0 * core::f64::consts::PI * r * w;
    }
    let energy_quad = integral * h / 3.0;
    let energy_analytic = cyl.strain_energy_per_length().unwrap();
    assert_rel(energy_analytic, energy_quad, 1e-6, "cylinder strain energy");
    assert!(energy_analytic > 0.0);
    // Plane stress energy quadrature with the plane-stress density
    // w = (sr^2 + st^2 - 2 nu sr st)/(2E).
    let cyl_ps = lame_cylinder(CylinderEndCondition::PlaneStress);
    let mut integral_ps = 0.0;
    for i in 0..=n {
        let r = a + h * i as f64;
        let sr = cyl_ps.radial_stress(Length::new(r)).unwrap().value();
        let st = cyl_ps.hoop_stress(Length::new(r)).unwrap().value();
        let w = (sr * sr + st * st - 2.0 * nu * sr * st) / (2.0 * e);
        let weight = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral_ps += weight * 2.0 * core::f64::consts::PI * r * w;
    }
    let energy_ps_quad = integral_ps * h / 3.0;
    assert_rel(
        cyl_ps.strain_energy_per_length().unwrap(),
        energy_ps_quad,
        1e-6,
        "plane stress cylinder strain energy",
    );
    assert!(energy_ps_quad > 0.0);
}

#[test]
fn kirsch_hole_has_kt_three_traction_free_edge_and_correct_far_field() {
    let sigma = 100.0e6;
    let a = 0.02;
    let hole = KirschHole::new(Pressure::new(sigma), Length::new(a)).unwrap();
    assert_eq!(hole.stress_concentration(), 3.0);

    // Edge stresses: sigma_theta(a, theta) = sigma (1 - 2 cos 2 theta),
    // maximum 3 sigma at theta = ±pi/2, minimum -sigma at theta = 0.
    for theta in [0.0f64, 0.3, 0.8, core::f64::consts::FRAC_PI_2, -0.7] {
        let s = hole.stress(Length::new(a), theta).unwrap();
        assert!(s.radial.value().abs() < 1e-9 * sigma, "edge sigma_rr = 0");
        assert!(s.shear.value().abs() < 1e-9 * sigma, "edge tau_rtheta = 0");
        let expected_hoop = sigma * (1.0 - 2.0 * (2.0 * theta).cos());
        assert_rel(s.hoop.value(), expected_hoop, 1e-12, "Kirsch edge hoop");
    }
    let max_hoop = hole
        .hoop_stress_at_edge(core::f64::consts::FRAC_PI_2)
        .unwrap()
        .value();
    assert_rel(
        max_hoop,
        3.0 * sigma,
        1e-12,
        "maximum hoop stress = 3 sigma",
    );
    let min_hoop = hole.hoop_stress_at_edge(0.0).unwrap().value();
    assert_rel(min_hoop, -sigma, 1e-12, "minimum hoop stress = -sigma");

    // Far field recovers uniaxial tension along x.
    let r_far = Length::new(1.0e6 * a);
    let s0 = hole.stress(r_far, 0.0).unwrap();
    assert_rel(
        s0.radial.value(),
        sigma,
        1e-6,
        "far field sigma_rr(theta=0)",
    );
    assert!(
        s0.hoop.value().abs() < 1e-6 * sigma,
        "far field sigma_theta(theta=0)=0"
    );
    let s90 = hole.stress(r_far, core::f64::consts::FRAC_PI_2).unwrap();
    assert!(
        s90.radial.value().abs() < 1e-6 * sigma,
        "far field sigma_rr(theta=90)=0"
    );
    assert_rel(
        s90.hoop.value(),
        sigma,
        1e-6,
        "far field sigma_theta(theta=90)=sigma",
    );
    // At 45 degrees the far-field uniaxial stress has equal normal components
    // and a shear component in polar coordinates: sr = st = sigma/2,
    // tau = -sigma/2.
    let s45 = hole.stress(r_far, core::f64::consts::FRAC_PI_4).unwrap();
    assert_rel(s45.radial.value(), 0.5 * sigma, 1e-5, "far field sr(45)");
    assert_rel(s45.hoop.value(), 0.5 * sigma, 1e-5, "far field st(45)");
    assert_rel(s45.shear.value(), -0.5 * sigma, 1e-5, "far field tau(45)");

    // Radius inside the hole is rejected.
    assert!(hole.stress(Length::new(0.5 * a), 0.0).is_err());

    // Inglis elliptical hole: a = b reduces to 3; a = 2, b = 1 gives 5.
    let kt_circle = elliptical_hole_stress_concentration(Length::new(a), Length::new(a)).unwrap();
    assert_rel(kt_circle, 3.0, 1e-12, "Inglis circle Kt");
    let kt_ellipse =
        elliptical_hole_stress_concentration(Length::new(2.0 * a), Length::new(a)).unwrap();
    assert_rel(kt_ellipse, 5.0, 1e-12, "Inglis ellipse Kt = 1 + 2a/b");
    assert!(elliptical_hole_stress_concentration(Length::new(0.0), Length::new(a)).is_err());
}
