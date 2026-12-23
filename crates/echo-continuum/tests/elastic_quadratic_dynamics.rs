//! Quadratic tetrahedron dynamics: Newmark average acceleration, mass
//! consistency, Rayleigh damping, energy conservation, and elastic waves.
//!
//! Terms: PH-04-001, PH-04-013

use echo_continuum::elastic::{
    DynamicState, MassKind, NewmarkIntegrator, NewmarkOptions, QuadMesh, RayleighDamping,
    Stiffness, TetMesh, body_force_loads,
};
use echo_core::math::Vec3;
use echo_core::units::{Acceleration, Density, Frequency, Pressure, Time};

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn free_fall_reproduces_constant_acceleration_with_consistent_mass() {
    let linear = TetMesh::box_grid(1, 1, 1, Vec3::new(0.4, 0.3, 0.5)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(1.0e6), 0.3).unwrap();
    let density = 1000.0;
    let a = Vec3::new(1.5, -2.0, 3.0);
    let body = body_force_loads(
        &mesh,
        Density::new(density),
        [
            Acceleration::new(a.x),
            Acceleration::new(a.y),
            Acceleration::new(a.z),
        ],
    )
    .unwrap();
    let prescribed = vec![[None; 3]; mesh.node_count()];
    let dt = 1.0e-3;
    let options = NewmarkOptions {
        time_step: Time::new(dt),
        mass_kind: MassKind::Consistent,
        damping: RayleighDamping::none(),
        tolerance: 1e-11,
        max_iterations: 10_000,
    };
    let initial = DynamicState::at_rest(mesh.node_count());
    let mut integ = NewmarkIntegrator::new(
        &mesh,
        &material,
        Density::new(density),
        &prescribed,
        &options,
        &initial,
    )
    .unwrap();
    integ.initialize_acceleration(&body).unwrap();
    let steps = 20usize;
    for _ in 0..steps {
        integ.step(&body).unwrap();
    }
    let t = steps as f64 * dt;
    let expected_u = a * (0.5 * t * t);
    let expected_v = a * t;
    let state = integ.state();
    let mut max_u_err = 0.0f64;
    let mut max_v_err = 0.0f64;
    for i in 0..mesh.node_count() {
        max_u_err = max_u_err.max((state.displacement()[i] - expected_u).norm());
        max_v_err = max_v_err.max((state.velocity()[i] - expected_v).norm());
    }
    let scale_u = expected_u.norm().max(1e-12);
    let scale_v = expected_v.norm().max(1e-12);
    assert!(
        max_u_err <= 1e-9 * scale_u,
        "displacement error {max_u_err:e}"
    );
    assert!(max_v_err <= 1e-9 * scale_v, "velocity error {max_v_err:e}");
}

#[test]
fn lumped_and_consistent_mass_translate_free_body_without_internal_forces() {
    let linear = TetMesh::box_grid(1, 1, 1, Vec3::new(0.4, 0.3, 0.5)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(1.0e6), 0.3).unwrap();
    let prescribed = vec![[None; 3]; mesh.node_count()];
    for mass_kind in [MassKind::Consistent, MassKind::Lumped] {
        let options = NewmarkOptions {
            time_step: Time::new(1.0e-3),
            mass_kind,
            damping: RayleighDamping::none(),
            tolerance: 1e-11,
            max_iterations: 10_000,
        };
        let v0 = Vec3::new(0.2, -0.1, 0.3);
        let initial = DynamicState::new(
            vec![Vec3::zero(); mesh.node_count()],
            vec![v0; mesh.node_count()],
            vec![Vec3::zero(); mesh.node_count()],
        )
        .unwrap();
        let mut integ = NewmarkIntegrator::new(
            &mesh,
            &material,
            Density::new(1000.0),
            &prescribed,
            &options,
            &initial,
        )
        .unwrap();
        let zero_load = vec![Vec3::zero(); mesh.node_count()];
        for _ in 0..10 {
            integ.step(&zero_load).unwrap();
        }
        let state = integ.state();
        for i in 0..mesh.node_count() {
            assert!((state.displacement()[i] - v0 * 0.01).norm() < 1e-10);
            assert!((state.velocity()[i] - v0).norm() < 1e-10);
        }
    }
}

#[test]
fn rayleigh_mass_damping_matches_exponential_decay_of_rigid_translation() {
    let linear = TetMesh::box_grid(1, 1, 1, Vec3::new(0.4, 0.3, 0.5)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(1.0e6), 0.3).unwrap();
    let prescribed = vec![[None; 3]; mesh.node_count()];
    let alpha = 20.0;
    let damping = RayleighDamping::new(Frequency::new(alpha), Time::new(0.0)).unwrap();
    let dt = 1.0e-3;
    let options = NewmarkOptions {
        time_step: Time::new(dt),
        mass_kind: MassKind::Consistent,
        damping,
        tolerance: 1e-11,
        max_iterations: 10_000,
    };
    let v0 = Vec3::new(1.0, 0.0, 0.0);
    let initial = DynamicState::new(
        vec![Vec3::zero(); mesh.node_count()],
        vec![v0; mesh.node_count()],
        vec![Vec3::zero(); mesh.node_count()],
    )
    .unwrap();
    let mut integ = NewmarkIntegrator::new(
        &mesh,
        &material,
        Density::new(1000.0),
        &prescribed,
        &options,
        &initial,
    )
    .unwrap();
    let zero_load = vec![Vec3::zero(); mesh.node_count()];
    integ.initialize_acceleration(&zero_load).unwrap();
    let steps = 100usize;
    for _ in 0..steps {
        integ.step(&zero_load).unwrap();
    }
    let t = steps as f64 * dt;
    let decay = (-alpha * t).exp();
    let state = integ.state();
    let expected_u = v0 * ((1.0 - decay) / alpha);
    let expected_v = v0 * decay;
    for i in 0..mesh.node_count() {
        assert!(rel_err(state.displacement()[i].x, expected_u.x) < 5e-3);
        assert!(rel_err(state.velocity()[i].x, expected_v.x) < 5e-3);
    }
    assert!(
        integ.kinetic_energy().value() < 0.2 * 0.5 * 1000.0 * mesh.volume().value() * v0.x * v0.x
    );
    // Negative damping coefficients are rejected.
    assert!(RayleighDamping::new(Frequency::new(-1.0), Time::new(0.0)).is_err());
    assert!(RayleighDamping::new(Frequency::new(0.0), Time::new(-1.0)).is_err());
}

#[test]
fn undamped_newmark_conserves_energy_with_bounded_oscillation() {
    let l = 4.0;
    let linear = TetMesh::box_grid(4, 1, 1, Vec3::new(l, 0.5, 0.5)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let e_mod = 1.0e6;
    let material = Stiffness::isotropic(Pressure::new(e_mod), 0.3).unwrap();
    let density = 1000.0;
    let amp = 1.0e-5;
    let mut initial_disp = vec![Vec3::zero(); mesh.node_count()];
    for (i, &p) in mesh.nodes().iter().enumerate() {
        let s = (core::f64::consts::FRAC_PI_2 * p.x / l).sin();
        initial_disp[i] = Vec3::new(amp * s, 0.0, 0.0);
    }
    let prescribed: Vec<[Option<f64>; 3]> = mesh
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
    let dt = 2.0e-3;
    let options = NewmarkOptions {
        time_step: Time::new(dt),
        mass_kind: MassKind::Consistent,
        damping: RayleighDamping::none(),
        tolerance: 1e-11,
        max_iterations: 10_000,
    };
    let initial = DynamicState::new(
        initial_disp.clone(),
        vec![Vec3::zero(); mesh.node_count()],
        vec![Vec3::zero(); mesh.node_count()],
    )
    .unwrap();
    let mut integ = NewmarkIntegrator::new(
        &mesh,
        &material,
        Density::new(density),
        &prescribed,
        &options,
        &initial,
    )
    .unwrap();
    let zero_load = vec![Vec3::zero(); mesh.node_count()];
    integ.initialize_acceleration(&zero_load).unwrap();
    let e0 = integ.total_energy().value();
    assert!(e0 > 0.0);
    let steps = 200usize;
    let mut e_min = e0;
    let mut e_max = e0;
    for _ in 0..steps {
        integ.step(&zero_load).unwrap();
        let e = integ.total_energy().value();
        e_min = e_min.min(e);
        e_max = e_max.max(e);
    }
    let variation = (e_max - e_min) / e0;
    println!("energy variation over {steps} steps: {variation:e}");
    assert!(
        variation < 1e-3,
        "energy variation {variation:e} exceeds 1e-3"
    );
    assert!((integ.total_energy().value() - e0).abs() / e0 < 1e-3);
}

#[test]
fn stiffness_proportional_damping_removes_energy() {
    let l = 4.0;
    let linear = TetMesh::box_grid(4, 1, 1, Vec3::new(l, 0.5, 0.5)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(1.0e6), 0.3).unwrap();
    let density = 1000.0;
    let amp = 1.0e-5;
    let mut initial_disp = vec![Vec3::zero(); mesh.node_count()];
    for (i, &p) in mesh.nodes().iter().enumerate() {
        let s = (core::f64::consts::FRAC_PI_2 * p.x / l).sin();
        initial_disp[i] = Vec3::new(amp * s, 0.0, 0.0);
    }
    let prescribed: Vec<[Option<f64>; 3]> = mesh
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
    let dt = 2.0e-3;
    let make_integrator = |beta: f64| {
        let damping = RayleighDamping::new(Frequency::new(0.0), Time::new(beta)).unwrap();
        let options = NewmarkOptions {
            time_step: Time::new(dt),
            mass_kind: MassKind::Consistent,
            damping,
            tolerance: 1e-11,
            max_iterations: 10_000,
        };
        let initial = DynamicState::new(
            initial_disp.clone(),
            vec![Vec3::zero(); mesh.node_count()],
            vec![Vec3::zero(); mesh.node_count()],
        )
        .unwrap();
        NewmarkIntegrator::new(
            &mesh,
            &material,
            Density::new(density),
            &prescribed,
            &options,
            &initial,
        )
        .unwrap()
    };
    let mut damped = make_integrator(2.0e-3);
    let mut undamped = make_integrator(0.0);
    let zero_load = vec![Vec3::zero(); mesh.node_count()];
    damped.initialize_acceleration(&zero_load).unwrap();
    undamped.initialize_acceleration(&zero_load).unwrap();
    let e_d0 = damped.total_energy().value();
    let e_u0 = undamped.total_energy().value();
    for _ in 0..100 {
        damped.step(&zero_load).unwrap();
        undamped.step(&zero_load).unwrap();
    }
    let e_d = damped.total_energy().value();
    let e_u = undamped.total_energy().value();
    println!("damped E/E0={} undamped E/E0={}", e_d / e_d0, e_u / e_u0);
    assert!(
        e_d < 0.85 * e_d0,
        "stiffness damping should remove energy: {}",
        e_d / e_d0
    );
    assert!((e_u - e_u0).abs() / e_u0 < 2e-3);
}

fn station_nodes(mesh: &QuadMesh, x: f64) -> Vec<usize> {
    mesh.nodes()
        .iter()
        .enumerate()
        .filter(|&(_, &p)| (p.x - x).abs() <= 1e-9)
        .map(|(i, _)| i)
        .collect()
}

fn station_average_ux(integ: &NewmarkIntegrator, nodes: &[usize]) -> f64 {
    let mut sum = 0.0;
    for &node in nodes {
        sum += integ.displacement_at(node).unwrap().x;
    }
    sum / nodes.len() as f64
}

fn peak_in_window(times: &[f64], values: &[f64], lo: f64, hi: f64, positive: bool) -> (f64, f64) {
    let mut best_idx = 0usize;
    let mut best_v = if positive {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    for (i, (&t, &v)) in times.iter().zip(values.iter()).enumerate() {
        if t >= lo && t <= hi && ((positive && v > best_v) || (!positive && v < best_v)) {
            best_v = v;
            best_idx = i;
        }
    }
    // Parabolic sub-step interpolation of the peak time.
    let mut best_t = times[best_idx];
    if best_idx > 0 && best_idx + 1 < times.len() {
        let y0 = values[best_idx - 1];
        let y1 = values[best_idx];
        let y2 = values[best_idx + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-30 {
            let delta = 0.5 * (y0 - y2) / denom;
            let h = times[best_idx + 1] - times[best_idx];
            best_t += delta * h;
        }
    }
    (best_t, best_v)
}

#[test]
fn longitudinal_wave_speed_and_end_reflections() {
    let l = 12.0;
    let linear = TetMesh::box_grid(24, 1, 1, Vec3::new(l, 0.5, 0.5)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let e_mod = 1.0e6;
    let rho = 1000.0;
    let material = Stiffness::isotropic(Pressure::new(e_mod), 0.3).unwrap();
    let density = Density::new(rho);
    let amp = 1.0e-4;
    let x0 = 5.0;
    let width = 1.5;
    let mut initial_disp = vec![Vec3::zero(); mesh.node_count()];
    for (i, &p) in mesh.nodes().iter().enumerate() {
        if p.x > 1e-9 {
            let s = ((p.x - x0) / width).powi(2);
            initial_disp[i] = Vec3::new(amp * (-s).exp(), 0.0, 0.0);
        }
    }
    let prescribed: Vec<[Option<f64>; 3]> = mesh
        .nodes()
        .iter()
        .map(|&p| {
            if p.x <= 1e-9 {
                [Some(0.0), Some(0.0), Some(0.0)]
            } else {
                [None, None, None]
            }
        })
        .collect();
    let dt = 2.0e-3;
    let options = NewmarkOptions {
        time_step: Time::new(dt),
        mass_kind: MassKind::Consistent,
        damping: RayleighDamping::none(),
        tolerance: 1e-10,
        max_iterations: 20_000,
    };
    let initial = DynamicState::new(
        initial_disp,
        vec![Vec3::zero(); mesh.node_count()],
        vec![Vec3::zero(); mesh.node_count()],
    )
    .unwrap();
    let mut integ =
        NewmarkIntegrator::new(&mesh, &material, density, &prescribed, &options, &initial).unwrap();
    let zero_load = vec![Vec3::zero(); mesh.node_count()];
    integ.initialize_acceleration(&zero_load).unwrap();
    let n2 = station_nodes(&mesh, 2.0);
    let n7 = station_nodes(&mesh, 7.0);
    let n10 = station_nodes(&mesh, 10.0);
    let steps = 170usize;
    let mut times = Vec::with_capacity(steps);
    let mut h2 = Vec::with_capacity(steps);
    let mut h7 = Vec::with_capacity(steps);
    let mut h10 = Vec::with_capacity(steps);
    for step in 0..steps {
        integ.step(&zero_load).unwrap();
        times.push((step + 1) as f64 * dt);
        h2.push(station_average_ux(&integ, &n2));
        h7.push(station_average_ux(&integ, &n7));
        h10.push(station_average_ux(&integ, &n10));
    }
    let c_ref = (e_mod / rho).sqrt();
    // Wave speed from the arrival time of the right-going pulse at x = 7 and x = 10.
    let (t7, p7) = peak_in_window(&times, &h7, 0.0, 0.12, true);
    let (t10, p10) = peak_in_window(&times, &h10, 0.0, 0.22, true);
    let measured = 3.0 / (t10 - t7);
    println!(
        "wave speed: measured {measured:.4} m/s, sqrt(E/rho) {c_ref:.4} m/s, rel err {:.3e}, peaks {p7:e} {p10:e} at {t7:.4} {t10:.4}",
        (measured - c_ref).abs() / c_ref
    );
    assert!(
        (measured - c_ref).abs() / c_ref < 0.03,
        "longitudinal wave speed mismatch"
    );

    // Fixed end at x = 0: the reflected displacement pulse has opposite sign.
    let (t_inc, v_inc) = peak_in_window(&times, &h2, 0.04, 0.14, true);
    let (t_ref, v_ref) = peak_in_window(&times, &h2, 0.17, 0.28, false);
    println!(
        "fixed reflection: incident {v_inc:e} at {t_inc:.4}, reflected min {v_ref:e} at {t_ref:.4}"
    );
    assert!(v_inc > 0.0);
    assert!(
        v_ref < -0.2 * v_inc,
        "fixed-end reflection should invert sign"
    );
    assert!((t_ref - 7.0 / c_ref).abs() < 0.025);

    // Free end at x = L: the reflected displacement pulse keeps its sign.
    let (t_finc, v_finc) = peak_in_window(&times, &h10, 0.10, 0.21, true);
    let (t_fref, v_fref) = peak_in_window(&times, &h10, 0.24, 0.33, true);
    println!(
        "free reflection: incident {v_finc:e} at {t_finc:.4}, reflected {v_fref:e} at {t_fref:.4}"
    );
    assert!(
        v_fref > 0.2 * v_finc,
        "free-end reflection should keep sign"
    );
    assert!((t_fref - 9.0 / c_ref).abs() < 0.03);
}
