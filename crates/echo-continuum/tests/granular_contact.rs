//! Contact-law, collision and conservation tests for the granular DEM.
//!
//! Terms: PH-04-023, PH-04-025, PH-04-057, PH-04-058, PH-04-060

use echo_continuum::granular::{
    Material, Particle, World, coulomb_critical_angle, coulomb_slope_stable, hertz_contact_time,
    hertz_elastic_force, jansen_saturation_stress, jansen_vertical_stress,
    mindlin_tangential_stiffness,
};
use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Mass, Pressure, Time, Velocity,
};

fn dim(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn len(x: f64) -> Length {
    Length::new(x)
}

fn vel(x: f64) -> Velocity {
    Velocity::new(x)
}

fn gravity_zero() -> [Acceleration; 3] {
    [Acceleration::new(0.0); 3]
}

fn material(e_mod: f64, nu: f64, rest: f64, mu: f64, roll: f64) -> Material {
    Material::new(Pressure::new(e_mod), dim(nu), dim(rest), dim(mu), dim(roll))
}

fn particle(r: f64, m: f64, pos: [f64; 3], v: [f64; 3]) -> Particle {
    Particle::new(
        len(r),
        Mass::new(m),
        [len(pos[0]), len(pos[1]), len(pos[2])],
        [vel(v[0]), vel(v[1]), vel(v[2])],
    )
}

type Spec = (f64, f64, [f64; 3], [f64; 3], [f64; 3]);

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[test]
fn analytic_hertz_jansen_and_coulomb_relations() {
    // Hertz force formula and exponent 3/2.
    let e_star = 1.2e6_f64;
    let r_star = 0.004_f64;
    let overlap = 1.5e-5_f64;
    let expected = (4.0 / 3.0) * e_star * r_star.sqrt() * overlap.powf(1.5);
    let f = hertz_elastic_force(len(overlap), Pressure::new(e_star), len(r_star)).unwrap();
    assert!(rel_err(f.value(), expected) < 1e-12);

    let f_16 =
        hertz_elastic_force(len(overlap * 16.0), Pressure::new(e_star), len(r_star)).unwrap();
    assert!(rel_err(f_16.value() / f.value(), 64.0) < 1e-12);

    // Mindlin tangential stiffness k_t = 8 G* sqrt(R* delta).
    let g_star = 4.5e5_f64;
    let kt =
        mindlin_tangential_stiffness(Pressure::new(g_star), len(r_star), len(overlap)).unwrap();
    let kt_expected = 8.0 * g_star * (r_star * overlap).sqrt();
    assert!(rel_err(kt.value(), kt_expected) < 1e-12);

    // Janssen stress versus an independent RK4 integration of the ODE
    // d sigma / dz = rho g - (mu K / R_h) sigma, sigma(0) = 0.
    let rho = 1600.0_f64;
    let g = 9.81_f64;
    let rh = 0.05_f64;
    let mu = 0.4_f64;
    let k_lateral = 0.5_f64;
    let depth = 0.6_f64;
    let sigma = jansen_vertical_stress(
        len(depth),
        Density::new(rho),
        Acceleration::new(g),
        len(rh),
        dim(mu),
        dim(k_lateral),
    )
    .unwrap();
    let sigma_sat = jansen_saturation_stress(
        Density::new(rho),
        Acceleration::new(g),
        len(rh),
        dim(mu),
        dim(k_lateral),
    )
    .unwrap();
    let scale = rho * g * rh / (mu * k_lateral);
    let expected_sigma = scale * (1.0 - (-mu * k_lateral * depth / rh).exp());
    assert!(rel_err(sigma.value(), expected_sigma) < 1e-12);

    let steps = 4000usize;
    let dz = depth / steps as f64;
    let mut s = 0.0_f64;
    let rhs = |s: f64| rho * g - (mu * k_lateral / rh) * s;
    for _ in 0..steps {
        let k1 = rhs(s);
        let k2 = rhs(s + 0.5 * dz * k1);
        let k3 = rhs(s + 0.5 * dz * k2);
        let k4 = rhs(s + dz * k3);
        s += dz * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    assert!(
        rel_err(sigma.value(), s) < 1e-9,
        "Janssen closed form {} vs RK4 {}",
        sigma.value(),
        s
    );
    assert!(rel_err(sigma_sat.value(), scale) < 1e-12);
    let deep = jansen_vertical_stress(
        len(50.0 * rh / (mu * k_lateral)),
        Density::new(rho),
        Acceleration::new(g),
        len(rh),
        dim(mu),
        dim(k_lateral),
    )
    .unwrap();
    assert!(rel_err(deep.value(), sigma_sat.value()) < 1e-10);
    // Initial slope d sigma / dz at z = 0 is rho g.
    let h = 1e-7;
    let near = jansen_vertical_stress(
        len(h),
        Density::new(rho),
        Acceleration::new(g),
        len(rh),
        dim(mu),
        dim(k_lateral),
    )
    .unwrap();
    assert!(rel_err(near.value() / h, rho * g) < 1e-6);

    // Domain errors.
    assert!(
        jansen_vertical_stress(
            len(depth),
            Density::new(rho),
            Acceleration::new(g),
            len(rh),
            dim(0.0),
            dim(k_lateral),
        )
        .is_err()
    );
    assert!(
        jansen_vertical_stress(
            len(depth),
            Density::new(rho),
            Acceleration::new(g),
            len(rh),
            dim(mu),
            dim(0.0),
        )
        .is_err()
    );

    // Coulomb slope stability.
    let phi = 0.5_f64;
    let critical = coulomb_critical_angle(dim(phi.tan())).unwrap();
    assert!(rel_err(critical.value(), phi) < 1e-12);
    assert!(coulomb_slope_stable(dim(phi - 0.01), dim(phi.tan())).unwrap());
    assert!(!coulomb_slope_stable(dim(phi + 0.01), dim(phi.tan())).unwrap());
}

#[test]
fn head_on_hertz_collision_contact_time_and_elasticity() {
    let mat = material(1.0e6, 0.3, 1.0, 0.0, 0.0);
    let mut world = World::new(mat, gravity_zero());
    let r1 = 0.010_f64;
    let r2 = 0.015_f64;
    let m1 = 0.008_f64;
    let m2 = 0.030_f64;
    let speed = 0.5_f64; // relative approach speed is 1 m/s
    let gap = 0.005_f64;
    world.add_particle(particle(r1, m1, [0.0, 0.0, 0.0], [speed, 0.0, 0.0]));
    world.add_particle(particle(
        r2,
        m2,
        [2.0 * (r1 + r2) + gap, 0.0, 0.0],
        [-speed, 0.0, 0.0],
    ));

    let m_eff = m1 * m2 / (m1 + m2);
    let r_eff = r1 * r2 / (r1 + r2);
    let e_eff = 1.0 / (2.0 * (1.0 - 0.3 * 0.3) / 1.0e6);
    let v_rel = 2.0 * speed;
    let tc = hertz_contact_time(
        Mass::new(m_eff),
        len(r_eff),
        Pressure::new(e_eff),
        vel(v_rel),
    )
    .unwrap()
    .value();

    let dt = tc / 4000.0;
    let contact_distance = r1 + r2;
    let p_init: Vec<_> = world
        .particles()
        .iter()
        .map(|p| p.linear_momentum())
        .collect();
    let ke_init = world.kinetic_energy().value();

    let mut contact_steps = 0usize;
    let mut was_in_contact = false;
    let mut separated_after_contact = false;
    let mut max_steps = 200_000;
    while max_steps > 0 {
        max_steps -= 1;
        world.step(Time::new(dt));
        let ps = world.particles();
        let dx = ps[1].position()[0].value() - ps[0].position()[0].value();
        let in_contact = dx < contact_distance;
        if in_contact {
            contact_steps += 1;
            was_in_contact = true;
        } else if was_in_contact {
            separated_after_contact = true;
            break;
        }
    }
    assert!(separated_after_contact, "particles never separated");
    let measured_tc = contact_steps as f64 * dt;
    assert!(
        rel_err(measured_tc, tc) < 5.0e-3,
        "contact time measured {measured_tc} vs analytic {tc}"
    );

    let ps = world.particles();
    let v1 = ps[0].velocity()[0].value();
    let v2 = ps[1].velocity()[0].value();
    assert!(
        v2 - v1 > 0.0 && v1 < 0.0,
        "collision did not separate: v1={v1}, v2={v2}"
    );
    let ke_final = world.kinetic_energy().value();
    assert!(
        rel_err(ke_final, ke_init) < 1.0e-5,
        "elastic energy mismatch: {ke_final} vs {ke_init}"
    );
    eprintln!(
        "hertz head-on: tc measured={measured_tc:.8} analytic={tc:.8} rel_err={:.2e}, KE rel_err={:.2e}, v1={v1:.6} v2={v2:.6}",
        rel_err(measured_tc, tc),
        rel_err(ke_final, ke_init)
    );
    let p_final: Vec<_> = ps.iter().map(|p| p.linear_momentum()).collect();
    for axis in 0..3 {
        let p0 = p_init[0][axis].value() + p_init[1][axis].value();
        let p1 = p_final[0][axis].value() + p_final[1][axis].value();
        assert!(rel_err(p1, p0) < 1e-11);
    }
}

#[test]
fn restitution_matches_requested_value_for_unlike_spheres() {
    for target_e in [0.5_f64, 0.8_f64] {
        let mat = material(1.0e6, 0.3, target_e, 0.0, 0.0);
        let mut world = World::new(mat, gravity_zero());
        let r1 = 0.011_f64;
        let r2 = 0.014_f64;
        let m1 = 0.006_f64;
        let m2 = 0.017_f64;
        let speed = 0.5_f64;
        let gap = 0.004_f64;
        world.add_particle(particle(r1, m1, [0.0, 0.0, 0.0], [speed, 0.0, 0.0]));
        world.add_particle(particle(
            r2,
            m2,
            [2.0 * (r1 + r2) + gap, 0.0, 0.0],
            [-speed, 0.0, 0.0],
        ));

        let m_eff = m1 * m2 / (m1 + m2);
        let r_eff = r1 * r2 / (r1 + r2);
        let e_eff = 1.0 / (2.0 * (1.0 - 0.3 * 0.3) / 1.0e6);
        let tc = hertz_contact_time(
            Mass::new(m_eff),
            len(r_eff),
            Pressure::new(e_eff),
            vel(2.0 * speed),
        )
        .unwrap()
        .value();
        let dt = tc / 4000.0;
        let contact_distance = r1 + r2;
        let mut in_contact_seen = false;
        let mut in_contact_steps = 0usize;
        let mut total_steps = 0usize;
        for _ in 0..200_000 {
            world.step(Time::new(dt));
            total_steps += 1;
            let ps = world.particles();
            let dx = ps[1].position()[0].value() - ps[0].position()[0].value();
            if dx < contact_distance {
                in_contact_seen = true;
                in_contact_steps += 1;
            } else if in_contact_seen {
                let v_rel_after = ps[1].velocity()[0].value() - ps[0].velocity()[0].value();
                let measured = v_rel_after / (2.0 * speed);
                assert!(
                    total_steps > 0 && in_contact_steps > 0,
                    "collision did not occur"
                );
                assert!(
                    rel_err(measured, target_e) < 1.0e-3,
                    "restitution {measured} vs requested {target_e}"
                );
                eprintln!(
                    "restitution e={target_e}: measured={measured:.6}, rel_err={:.2e}",
                    rel_err(measured, target_e)
                );
                break;
            }
        }
        assert!(in_contact_seen, "no contact");
    }
}

#[test]
fn oblique_sliding_collision_matches_rigid_impulse_and_conserves_momenta() {
    let mat = material(1.0e9, 0.3, 0.5, 0.1, 0.0);
    let mut world = World::new(mat, gravity_zero());
    let r1 = 0.012_f64;
    let r2 = 0.008_f64;
    let m1 = 0.010_f64;
    let m2 = 0.020_f64;
    let v_n = 0.01_f64;
    let v_t = 0.04_f64;
    // Touching at t=0, normal along +x, with relative velocity (-v_n, +v_t, 0).
    world.add_particle(particle(r1, m1, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
    world.add_particle(particle(r2, m2, [r1 + r2, 0.0, 0.0], [-v_n, v_t, 0.0]));

    let m_eff = m1 * m2 / (m1 + m2);
    let r_eff = r1 * r2 / (r1 + r2);
    let e_eff = 1.0 / (2.0 * (1.0 - 0.3 * 0.3) / 1.0e9);
    let tc = hertz_contact_time(
        Mass::new(m_eff),
        len(r_eff),
        Pressure::new(e_eff),
        vel((v_n * v_n + v_t * v_t).sqrt()),
    )
    .unwrap()
    .value();
    let dt = tc / 300.0;

    let l0 = world.angular_momentum_about([len(0.0); 3]);
    let l0_val: Vec<f64> = l0.iter().map(|x| x.value()).collect();
    let p0: Vec<f64> = world.linear_momentum().iter().map(|x| x.value()).collect();

    let mut seen_contact = false;
    for _ in 0..5000 {
        world.step(Time::new(dt));
        let ps = world.particles();
        let dx = ps[1].position()[0].value() - ps[0].position()[0].value();
        let dy = ps[1].position()[1].value() - ps[0].position()[1].value();
        let dz = ps[1].position()[2].value() - ps[0].position()[2].value();
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let touching = dist < r1 + r2;
        if touching {
            seen_contact = true;
        } else if seen_contact {
            break;
        }
    }
    assert!(seen_contact, "oblique collision had no contact");

    let ps = world.particles();
    let v1 = ps[0].velocity();
    let v2 = ps[1].velocity();
    let v1_arr = [v1[0].value(), v1[1].value(), v1[2].value()];
    let v2_arr = [v2[0].value(), v2[1].value(), v2[2].value()];

    // Normal restitution.
    let v_rel_x_after = v2_arr[0] - v1_arr[0];
    let e_measured = v_rel_x_after / v_n;
    assert!(rel_err(e_measured, 0.5) < 2.0e-2, "e = {e_measured}");

    // Sliding tangential impulse J_t = mu * J_n = mu (1 + e) m_eff v_n.
    let j_n_analytic = (1.0 + 0.5) * m_eff * v_n;
    let j_t_analytic = 0.1 * j_n_analytic;
    let p2_y_after = m2 * v2_arr[1];
    let j_t_measured = -(p2_y_after - m2 * v_t);
    assert!(
        rel_err(j_t_measured, j_t_analytic) < 2.0e-2,
        "J_t measured {j_t_measured} vs analytic {j_t_analytic}"
    );

    // Contact-point relative tangential velocity follows the rigid-body
    // sliding relation: v_t' = v_t - (7/2) mu (1 + e) v_n.
    let w1 = ps[0].angular_velocity();
    let w2 = ps[1].angular_velocity();
    let v_rel_t_contact = (v2_arr[1] - v1_arr[1]) - (r1 * w1[2].value() + r2 * w2[2].value());
    let v_rel_t_analytic = v_t - 3.5 * 0.1 * 1.5 * v_n;
    assert!(
        rel_err(v_rel_t_contact, v_rel_t_analytic) < 3.0e-2,
        "v_t contact {v_rel_t_contact} vs {v_rel_t_analytic}"
    );
    eprintln!(
        "oblique: e={e_measured:.5}, J_t measured={j_t_measured:.6e} analytic={j_t_analytic:.6e}, v_t contact={v_rel_t_contact:.6} analytic={v_rel_t_analytic:.6}"
    );

    // Linear and angular momentum are conserved by the internal contact.
    let p1: Vec<f64> = world.linear_momentum().iter().map(|x| x.value()).collect();
    for axis in 0..3 {
        assert!(rel_err(p1[axis], p0[axis]) < 1e-10 || (p1[axis] - p0[axis]).abs() < 1e-12);
    }
    let l1 = world.angular_momentum_about([len(0.0); 3]);
    let l1_val = [l1[0].value(), l1[1].value(), l1[2].value()];
    for axis in 0..3 {
        let scale = vec_norm([l0_val[0], l0_val[1], l0_val[2]]).max(1e-12);
        assert!(
            (l1_val[axis] - l0_val[axis]).abs() / scale < 1e-6,
            "angular momentum mismatch axis {axis}: {} vs {}",
            l1_val[axis],
            l0_val[axis]
        );
    }
    eprintln!(
        "oblique conservation: dL/L={:.2e}",
        (0..3)
            .map(|a| (l1_val[a] - l0_val[a]).abs())
            .fold(0.0_f64, f64::max)
            / vec_norm([l0_val[0], l0_val[1], l0_val[2]]).max(1e-12)
    );
}

fn conservation_scene() -> World {
    let mat = material(1.0e7, 0.25, 0.7, 0.4, 0.05);
    let mut world = World::new(mat, gravity_zero());
    let specs: [Spec; 4] = [
        (
            0.012,
            0.010,
            [-0.022, 0.0, 0.0],
            [0.5, 0.15, 0.0],
            [0.0, 0.0, 5.0],
        ),
        (
            0.015,
            0.020,
            [0.022, 0.0, 0.0],
            [-0.45, -0.1, 0.2],
            [2.0, 0.0, 0.0],
        ),
        (
            0.010,
            0.008,
            [0.0, 0.035, 0.002],
            [0.05, -0.5, 0.1],
            [0.0, 3.0, 0.0],
        ),
        (
            0.014,
            0.016,
            [0.0, -0.032, 0.0],
            [-0.1, 0.45, -0.15],
            [0.0, 0.0, -4.0],
        ),
    ];
    for (idx, (r, m, p, v, w)) in specs.iter().enumerate() {
        let pt = particle(*r, *m, *p, *v).with_angular_velocity([
            Frequency::new(w[0]),
            Frequency::new(w[1]),
            Frequency::new(w[2]),
        ]);
        let added = world.add_particle(pt);
        assert_eq!(added, idx);
    }
    world
}

#[test]
fn many_particle_collisions_conserve_momentum_and_angular_momentum() {
    let mut world = conservation_scene();
    let l0 = world.angular_momentum_about([len(0.0); 3]);
    let l0_val: Vec<f64> = l0.iter().map(|x| x.value()).collect();
    let p0: Vec<f64> = world.linear_momentum().iter().map(|x| x.value()).collect();
    let e0 = world.kinetic_energy().value();

    let dt = Time::new(2.0e-5);
    for _ in 0..1500 {
        world.step(dt);
    }

    let e1 = world.kinetic_energy().value();
    assert!(
        (e1 - e0).abs() / e0 > 1.0e-4,
        "scene did not experience an inelastic collision (E {e0} -> {e1})"
    );

    let p1: Vec<f64> = world.linear_momentum().iter().map(|x| x.value()).collect();
    for axis in 0..3 {
        let scale = p0[axis].abs().max(1e-12);
        assert!(
            (p1[axis] - p0[axis]).abs() / scale < 1e-8,
            "linear momentum axis {axis}: {} vs {}",
            p1[axis],
            p0[axis]
        );
    }
    let l1 = world.angular_momentum_about([len(0.0); 3]);
    let l1_val = [l1[0].value(), l1[1].value(), l1[2].value()];
    let l_norm = vec_norm([l0_val[0], l0_val[1], l0_val[2]]).max(1e-12);
    for axis in 0..3 {
        assert!(
            (l1_val[axis] - l0_val[axis]).abs() / l_norm < 1e-6,
            "angular momentum axis {axis}: {} vs {}",
            l1_val[axis],
            l0_val[axis]
        );
    }
    let dp = (0..3)
        .map(|a| (p1[a] - p0[a]).abs() / p0[a].abs().max(1e-12))
        .fold(0.0_f64, f64::max);
    let dl = (0..3)
        .map(|a| (l1_val[a] - l0_val[a]).abs())
        .fold(0.0_f64, f64::max)
        / l_norm;
    eprintln!(
        "many-particle: max rel dp={dp:.2e}, max rel dL={dl:.2e}, E {e0:.6e}->{e1:.6e} ({:.2e} change)",
        (e1 - e0).abs() / e0
    );
}

fn run_scene_in_order(
    order: &[usize],
    threads: Option<usize>,
) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    let raw_specs: [Spec; 4] = [
        (
            0.012,
            0.010,
            [-0.022, 0.0, 0.0],
            [0.5, 0.15, 0.0],
            [0.0, 0.0, 5.0],
        ),
        (
            0.015,
            0.020,
            [0.022, 0.0, 0.0],
            [-0.45, -0.1, 0.2],
            [2.0, 0.0, 0.0],
        ),
        (
            0.010,
            0.008,
            [0.0, 0.035, 0.002],
            [0.05, -0.5, 0.1],
            [0.0, 3.0, 0.0],
        ),
        (
            0.014,
            0.016,
            [0.0, -0.032, 0.0],
            [-0.1, 0.45, -0.15],
            [0.0, 0.0, -4.0],
        ),
    ];
    let run = || {
        let mat = material(1.0e7, 0.25, 0.7, 0.4, 0.05);
        let mut world = World::new(mat, gravity_zero());
        for &idx in order {
            let (r, m, p, v, w) = raw_specs[idx];
            let pt = particle(r, m, p, v).with_angular_velocity([
                Frequency::new(w[0]),
                Frequency::new(w[1]),
                Frequency::new(w[2]),
            ]);
            world.add_particle(pt);
        }
        let dt = Time::new(2.0e-5);
        for _ in 0..1500 {
            world.step(dt);
        }
        let ke = world.kinetic_energy().value();
        let p = world.linear_momentum();
        let com = world.center_of_mass();
        (
            ke,
            [p[0].value(), p[1].value(), p[2].value()],
            [com[0].value(), com[1].value(), com[2].value()],
            {
                let l = world.angular_momentum_about([len(0.0); 3]);
                [l[0].value(), l[1].value(), l[2].value()]
            },
        )
    };
    match threads {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(run),
        None => run(),
    }
}

#[test]
fn permutation_and_thread_count_leave_statistics_unchanged() {
    let baseline = run_scene_in_order(&[0, 1, 2, 3], None);
    let reversed = run_scene_in_order(&[3, 2, 1, 0], None);
    let shuffled = run_scene_in_order(&[1, 3, 0, 2], None);

    let compare = |a: &(f64, [f64; 3], [f64; 3], [f64; 3]),
                   b: &(f64, [f64; 3], [f64; 3], [f64; 3])| {
        assert!(
            rel_err(b.0, a.0) < 1e-8,
            "kinetic energy changed: {} vs {}",
            a.0,
            b.0
        );
        for axis in 0..3 {
            assert!((b.1[axis] - a.1[axis]).abs() < 1e-9);
            assert!((b.2[axis] - a.2[axis]).abs() < 1e-10);
            assert!((b.3[axis] - a.3[axis]).abs() < 1e-9);
        }
    };
    compare(&baseline, &reversed);
    compare(&baseline, &shuffled);

    let one_thread = run_scene_in_order(&[0, 1, 2, 3], Some(1));
    let four_threads = run_scene_in_order(&[0, 1, 2, 3], Some(4));
    assert_eq!(baseline.0, one_thread.0);
    assert_eq!(baseline.0, four_threads.0);
}

#[test]
fn parallel_path_is_deterministic_across_thread_counts() {
    let run = |threads: usize| -> (f64, [f64; 3], [f64; 3]) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mat = material(1.0e6, 0.3, 0.7, 0.3, 0.05);
            let mut world = World::new(mat, gravity_zero());
            let r = 0.01_f64;
            let spacing = 0.0195_f64;
            let nx = 5usize;
            let ny = 4usize;
            let nz = 4usize;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let x = ix as f64 * spacing - 0.5 * (nx - 1) as f64 * spacing;
                        let y = iy as f64 * spacing - 0.5 * (ny - 1) as f64 * spacing;
                        let z = iz as f64 * spacing - 0.5 * (nz - 1) as f64 * spacing;
                        let vx = 0.01 * ((ix + iy + iz) as f64 - 3.0);
                        let pt = particle(r, 0.005, [x, y, z], [vx, 0.005, -0.003]);
                        world.add_particle(pt);
                    }
                }
            }
            assert!(world.particle_count() >= 64);
            let dt = Time::new(2.0e-6);
            for _ in 0..40 {
                world.step(dt);
            }
            let ke = world.kinetic_energy().value();
            let p = world.linear_momentum();
            let l = world.angular_momentum_about([len(0.0); 3]);
            (
                ke,
                [p[0].value(), p[1].value(), p[2].value()],
                [l[0].value(), l[1].value(), l[2].value()],
            )
        })
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one.0, four.0);
    for a in 0..3 {
        assert_eq!(one.1[a], four.1[a]);
        assert_eq!(one.2[a], four.2[a]);
    }
    eprintln!(
        "parallel 80 particles: KE={:.8e} identical on 1 and 4 threads",
        one.0
    );
}
