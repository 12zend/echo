//! Dynamics tests: energy and momentum budgets, drag, contacts and friction.
//!
//! Terms: PH-04-063

use echo_continuum::cloth::{
    ArealDensity, ClothSystem, ContactSurface, ImplicitOptions, Integrator, SheetMaterial,
    TriangularMesh,
};
use echo_core::math::Vec3;
use echo_core::units::{
    Acceleration, Dimensionless, Energy, Frequency, InverseLength, Length, Pressure, Time,
};

fn material() -> SheetMaterial {
    SheetMaterial::isotropic(
        Pressure::new(1.0e6),
        Dimensionless::new(0.3),
        Length::new(2.0e-4),
        ArealDensity::new(0.1),
        Energy::new(1.0e-3),
    )
    .expect("material")
}

fn grid(width: f64, height: f64, nx: usize, ny: usize) -> TriangularMesh {
    TriangularMesh::rectangular_grid(Length::new(width), Length::new(height), nx, ny).expect("grid")
}

fn step_options() -> ImplicitOptions {
    ImplicitOptions {
        max_newton: 12,
        max_cg_iterations: 4000,
        cg_relative_tolerance: 1.0e-10,
        force_tolerance: 1.0e-9,
        regularization: 1.0e-10,
    }
}

#[test]
fn free_sheet_conserves_momentum_and_energy_budget_converges() {
    let mesh = grid(0.1, 0.08, 4, 4);
    let soft_material = SheetMaterial::isotropic(
        Pressure::new(2.0e4),
        Dimensionless::new(0.3),
        Length::new(2.0e-4),
        ArealDensity::new(0.1),
        Energy::new(1.0e-4),
    )
    .expect("material");
    let make_system = || {
        let mut sys = ClothSystem::new(mesh.clone(), soft_material.clone()).expect("system");
        let positions: Vec<Vec3<f64>> = mesh
            .rest_positions()
            .iter()
            .map(|p| {
                let z = 0.006
                    * (core::f64::consts::PI * p[0] / 0.1).sin()
                    * (core::f64::consts::PI * p[1] / 0.08).sin();
                Vec3::new(p[0], p[1], z)
            })
            .collect();
        let velocities: Vec<Vec3<f64>> = mesh
            .rest_positions()
            .iter()
            .map(|p| {
                let rigid = Vec3::new(0.5, 0.0, 0.0)
                    + Vec3::new(0.0, 0.0, 0.4).cross(Vec3::new(p[0], p[1], 0.0));
                rigid
                    + Vec3::new(
                        0.05 * (core::f64::consts::TAU * p[1] / 0.08).sin(),
                        0.03 * (core::f64::consts::TAU * p[0] / 0.1).cos(),
                        0.04 * (core::f64::consts::PI * p[0] / 0.1).sin()
                            * (core::f64::consts::PI * p[1] / 0.08).cos(),
                    )
            })
            .collect();
        sys.set_positions(&positions).expect("positions");
        sys.set_velocities(&velocities).expect("velocities");
        sys
    };
    let run = |dt: f64, steps: usize| -> (f64, f64, f64, f64) {
        let mut sys = make_system();
        let p0 = sys.linear_momentum();
        let l0 = sys.angular_momentum();
        let e0 = sys.total_energy().value();
        for _ in 0..steps {
            let stats = sys
                .step(Time::new(dt), Integrator::ImplicitMidpoint, &step_options())
                .expect("step");
            assert!(stats.converged, "step did not converge: {stats:?}");
        }
        let p1 = sys.linear_momentum();
        let l1 = sys.angular_momentum();
        let e1 = sys.total_energy().value();
        let p_scale = p0.norm().max(1.0e-30);
        let l_scale = l0.norm().max(1.0e-30);
        let e_scale = e0.abs().max(1.0e-30);
        let dp = (p1 - p0).norm() / p_scale;
        let dl = (l1 - l0).norm() / l_scale;
        let de = (e1 - e0).abs() / e_scale;
        (dp, dl, de, e_scale)
    };
    let (dp_coarse, dl_coarse, de_coarse, _) = run(0.0002, 50);
    let (dp_fine, dl_fine, de_fine, _) = run(0.0001, 100);
    println!(
        "free sheet coarse dp={dp_coarse:e} dl={dl_coarse:e} de={de_coarse:e}; fine dp={dp_fine:e} dl={dl_fine:e} de={de_fine:e}"
    );
    assert!(
        dp_coarse < 1.0e-8 && dp_fine < 1.0e-8,
        "linear momentum not conserved: {dp_coarse:e}, {dp_fine:e}"
    );
    assert!(
        dl_coarse < 1.0e-8 && dl_fine < 1.0e-8,
        "angular momentum not conserved: {dl_coarse:e}, {dl_fine:e}"
    );
    assert!(
        de_fine < 5.0e-4,
        "midpoint energy error too large: coarse {de_coarse:e}, fine {de_fine:e}"
    );
    assert!(
        de_fine < de_coarse * 0.5,
        "energy error did not decrease with refinement: coarse {de_coarse:e}, fine {de_fine:e}"
    );
}

#[test]
fn linear_drag_matches_rigid_translation_solution() {
    let mesh = grid(0.1, 0.08, 4, 4);
    let mut sys = ClothSystem::new(mesh.clone(), material()).expect("system");
    let c = 2.0_f64;
    sys.set_drag(Frequency::new(c), InverseLength::new(0.0));
    let v0 = 0.2_f64;
    let velocities: Vec<Vec3<f64>> = (0..mesh.vertex_count())
        .map(|_| Vec3::new(v0, 0.0, 0.0))
        .collect();
    sys.set_velocities(&velocities).expect("velocities");
    let dt = 0.01_f64;
    let steps = 10usize;
    let opts = step_options();
    for _ in 0..steps {
        let stats = sys
            .step(Time::new(dt), Integrator::ImplicitMidpoint, &opts)
            .expect("step");
        assert!(stats.converged);
    }
    // For rigid translation with linear drag, implicit midpoint gives
    // v_{n+1} = r v_n with r = (1 - c dt / 2) / (1 + c dt / 2).
    let ratio = (1.0 - 0.5 * c * dt) / (1.0 + 0.5 * c * dt);
    let expected = v0 * ratio.powi(steps as i32);
    let got = sys.velocities()[0].x;
    let rel = (got - expected).abs() / expected.abs();
    println!("linear drag rel={rel:e}");
    assert!(
        rel < 1.0e-9,
        "linear drag velocity {got:e} vs analytic {expected:e} (rel {rel:e})"
    );
    // The deformation energy must stay zero under uniform translation.
    assert!(sys.elastic_energy_only().value().abs() < 1.0e-18);
}

#[test]
fn quadratic_drag_reaches_analytic_terminal_speed() {
    let mesh = grid(0.1, 0.08, 4, 4);
    let mut sys = ClothSystem::new(mesh.clone(), material()).expect("system");
    let g = 9.81_f64;
    let c2 = 4.0_f64;
    sys.set_gravity(Acceleration::new(g));
    sys.set_drag(Frequency::new(0.0), InverseLength::new(c2));
    let dt = 0.02_f64;
    let steps = 30usize;
    let opts = ImplicitOptions {
        max_newton: 15,
        ..step_options()
    };
    for _ in 0..steps {
        let stats = sys
            .step(Time::new(dt), Integrator::ImplicitMidpoint, &opts)
            .expect("step");
        assert!(stats.converged);
    }
    let t = dt * steps as f64;
    let vt = (g / c2).sqrt();
    let expected = -vt * (g * t / vt).tanh();
    let got = sys.velocities()[0].z;
    let rel = (got - expected).abs() / expected.abs();
    println!("quadratic drag terminal rel={rel:e}");
    assert!(
        rel < 2.0e-2,
        "quadratic drag velocity {got:e} vs analytic {expected:e} (rel {rel:e})"
    );
    // Uniform vertical motion leaves the flat sheet strain-free.
    assert!(sys.elastic_energy_only().value().abs() < 1.0e-16);
    let p = sys.linear_momentum();
    assert!((p.x.abs() + p.y.abs()) < 1.0e-12);
}

fn drop_test(surface: ContactSurface, start_height: f64, steps: usize, dt: f64) {
    let mesh = grid(0.1, 0.08, 4, 4);
    let mut sys = ClothSystem::new(mesh.clone(), material()).expect("system");
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .map(|p| Vec3::new(p[0] - 0.05, p[1] - 0.04, start_height))
        .collect();
    sys.set_positions(&positions).expect("positions");
    sys.set_gravity(Acceleration::new(9.81));
    sys.set_contacts(vec![surface], Dimensionless::new(0.4));
    let opts = ImplicitOptions {
        max_newton: 15,
        ..step_options()
    };
    for step in 0..steps {
        let stats = sys
            .step(Time::new(dt), Integrator::BackwardEuler, &opts)
            .expect("step");
        assert!(stats.converged, "step {step} did not converge");
        for p in sys.positions() {
            let pen = surface.penetration(p).value();
            assert!(
                pen < 1.0e-9,
                "step {step}: vertex penetrated by {pen:e} m at {p:?}"
            );
        }
    }
    // The sheet must actually have reached the obstacle rather than staying
    // above it, otherwise the test would be vacuous.
    let min_z = sys.positions().iter().map(|p| p.z).fold(f64::MAX, f64::min);
    assert!(
        min_z < start_height - 0.005,
        "sheet did not fall: min_z={min_z}, start={start_height}"
    );
}

#[test]
fn contacts_keep_sheet_out_of_plane_sphere_and_cylinder() {
    let plane =
        ContactSurface::plane(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)).expect("plane");
    drop_test(plane, 0.03, 18, 0.01);

    let sphere =
        ContactSurface::sphere(Vec3::new(0.0, 0.0, 0.0), Length::new(0.05)).expect("sphere");
    drop_test(sphere, 0.09, 16, 0.01);

    let cylinder = ContactSurface::cylinder(
        Vec3::new(0.0, 0.0, 0.0),
        Length::new(0.05),
        Length::new(0.06),
    )
    .expect("cylinder");
    drop_test(cylinder, 0.10, 16, 0.01);
}

#[test]
fn friction_on_an_incline_follows_coulomb() {
    let theta = 30.0_f64.to_radians();
    let normal = Vec3::new(theta.sin(), 0.0, theta.cos());
    let plane = ContactSurface::plane(Vec3::new(0.0, 0.0, 0.0), normal).expect("plane");
    let e1 = Vec3::new(theta.cos(), 0.0, -theta.sin());
    let y_axis = Vec3::new(0.0, 1.0, 0.0);
    let run = |mu: f64| -> f64 {
        let mesh = grid(0.06, 0.05, 3, 3);
        let mut sys = ClothSystem::new(mesh.clone(), material()).expect("system");
        let positions: Vec<Vec3<f64>> = mesh
            .rest_positions()
            .iter()
            .map(|p| {
                let q = e1 * (p[0] - 0.03) + y_axis * (p[1] - 0.025);
                // Offset slightly along the normal to start just outside.
                q + normal * 1.0e-5
            })
            .collect();
        sys.set_positions(&positions).expect("positions");
        sys.set_gravity(Acceleration::new(9.81));
        sys.set_contacts(vec![plane], Dimensionless::new(mu));
        let opts = ImplicitOptions {
            max_newton: 15,
            ..step_options()
        };
        let dt = 0.01;
        let steps = 12;
        for _ in 0..steps {
            let stats = sys
                .step(Time::new(dt), Integrator::BackwardEuler, &opts)
                .expect("step");
            assert!(stats.converged);
            for p in sys.positions() {
                assert!(plane.penetration(p).value() < 1.0e-9);
            }
        }
        let positions = sys.positions();
        let mut center = Vec3::new(0.0, 0.0, 0.0);
        for p in &positions {
            center = center + *p;
        }
        center = center * (1.0 / positions.len() as f64);
        let initial_center = mesh
            .rest_positions()
            .iter()
            .fold(Vec3::new(0.0, 0.0, 0.0), |acc, p| {
                acc + e1 * (p[0] - 0.03) + y_axis * (p[1] - 0.025) + normal * 1.0e-5
            })
            * (1.0 / mesh.vertex_count() as f64);
        (center - initial_center).dot(e1)
    };
    // Rigid block on an incline: at rest for mu >= tan(theta), otherwise a = g (sin - mu cos). Backward
    // Euler from rest moves it by a dt^2 n (n + 1) / 2 in n steps.
    let expected = |mu: f64| {
        let a = (9.81 * (theta.sin() - mu * theta.cos())).max(0.0);
        a * 0.01 * 0.01 * 12.0 * 13.0 / 2.0
    };
    for mu in [0.0, 0.2, 0.4] {
        let (slide, reference) = (run(mu), expected(mu));
        assert!(
            (slide / reference - 1.0).abs() < 1.0e-3,
            "mu {mu}: slid {slide} m, expected {reference} m"
        );
    }
    // tan(30 deg) = 0.577.
    for mu in [0.6, 0.9] {
        let slide = run(mu);
        assert!(
            slide.abs() < 1.0e-6,
            "mu {mu}: a sticking sheet moved by {slide} m"
        );
    }
}
