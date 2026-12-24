//! Model tests for T-0330 (foundations_a). Each expected value comes from an analytic
//! solution, a conservation law, a symmetry, convergence, or a published reference value.

use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature, Time, Velocity};
use echo_validate::foundations_a::{constitutive, diffusion, gas, heat, particles, scale, wave};

const K_B: f64 = 1.380_649e-23;

#[test]
fn pulse_propagates_at_wave_speed_inside_the_light_cone() {
    let c = 343.2;
    let run = wave::propagate_pulse(
        Velocity::new(c),
        Length::new(10.0),
        401,
        Length::new(0.5),
        Time::new(0.004),
    )
    .unwrap();
    let dx = run.dx.value();
    let dt = run.dt.value();
    let first = &run.snapshots[0];
    let last = run.snapshots.last().unwrap();
    let rightmost = |u: &[f64]| u.iter().rposition(|v| v.abs() > 1e-12).unwrap();
    let r0 = rightmost(first);
    let rf = rightmost(last);
    let t = run.steps as f64 * dt;
    let speed = (rf as f64 - r0 as f64) * dx / t;
    assert!((speed - c).abs() / c < 1e-12, "speed = {speed}");
    for (i, v) in last.iter().enumerate() {
        let x = i as f64 * dx;
        if (x - 5.0).abs() > 0.5 + c * t + 1e-12 {
            assert_eq!(*v, 0.0, "value outside light cone at i={i}");
        }
    }
    let probe = (3.5 / dx).round() as usize;
    let t_cone = (5.0 - 0.5 - 3.5) / c;
    for (n, snapshot) in run.snapshots.iter().enumerate() {
        if n as f64 * dt <= t_cone + 1e-15 {
            assert_eq!(
                snapshot[probe], 0.0,
                "signal before light-cone arrival at n={n}"
            );
        }
    }
}

#[test]
fn standing_wave_matches_the_analytic_solution() {
    let c = 300.0;
    let length = 2.0;
    let mode = 2;
    let run = wave::standing_wave(
        Velocity::new(c),
        Length::new(length),
        mode,
        401,
        Time::new(0.01),
    )
    .unwrap();
    let dx = run.dx.value();
    let t = run.steps as f64 * run.dt.value();
    let last = &run.snapshots.last().unwrap().1;
    let k = std::f64::consts::PI * mode as f64 / length;
    let max_err = last
        .iter()
        .enumerate()
        .map(|(i, &u)| {
            let x = i as f64 * dx;
            (u - (k * x).sin() * (c * k * t).cos()).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-9, "max error {max_err}");
}

#[test]
fn gaussian_diffusion_matches_the_analytic_solution_with_second_order_convergence() {
    let d = 2.2e-5;
    let sigma0 = 0.04;
    let duration = 20.0;
    let peak_err = |n: usize| {
        let run = diffusion::diffuse_gaussian(
            d,
            Length::new(1.0),
            n,
            Time::new(duration),
            Length::new(sigma0),
        )
        .unwrap();
        let t = run.final_time.value();
        let sigma = (sigma0 * sigma0 + 2.0 * d * t).sqrt();
        let exact = sigma0 / sigma;
        (run.final_profile[n / 2] - exact).abs() / exact
    };
    let coarse = peak_err(201);
    let fine = peak_err(401);
    assert!(fine < 5e-3, "fine relative error {fine}");
    assert!(coarse > fine, "coarse {coarse} should exceed fine {fine}");
    let order = (coarse / fine).log2();
    assert!(order > 1.7 && order < 2.3, "observed order {order}");
}

#[test]
fn symmetric_diffusion_preserves_symmetry_and_mass() {
    let run =
        diffusion::diffuse_symmetric_2d(2.2e-5, Length::new(1.0), 41, Time::new(200.0)).unwrap();
    let w = run.width;
    let field = &run.final_field;
    let mut asym = 0.0_f64;
    for j in 0..w {
        for i in 0..w {
            asym = asym.max((field[j * w + i] - field[i * w + j]).abs());
        }
    }
    assert!(asym < 1e-14, "asymmetry {asym}");
    let initial: f64 = run.initial.iter().sum();
    let final_sum: f64 = field.iter().sum();
    assert!((final_sum - initial).abs() / initial < 1e-14);
}

#[test]
fn ballistic_particles_follow_the_parabola_and_keep_total_mass() {
    let g = 9.80665;
    let v = 15.0;
    let run = particles::ballistic_two_particles(
        Acceleration::new(g),
        Velocity::new(v),
        Time::new(1.0),
        400,
    )
    .unwrap();
    let mut max_err = 0.0_f64;
    for (idx, traj) in run.positions.iter().enumerate() {
        let (vx, vy) = run.initial_velocities[idx];
        for (i, &(x, y)) in traj.iter().enumerate() {
            let t = run.times[i].value();
            max_err = max_err
                .max((x.value() - vx.value() * t).abs())
                .max((y.value() - (vy.value() * t - 0.5 * g * t * t)).abs());
        }
    }
    assert!(max_err < 1e-10, "max error {max_err}");
    let total: f64 = run.masses.iter().map(|m| m.value()).sum();
    assert!((total - 3.0).abs() < 1e-12);
}

#[test]
fn ideal_gas_samples_satisfy_equipartition_state_equation_and_determinism() {
    let t = 288.15;
    let p = 101_325.0;
    let m = 0.028_964_7;
    let run = gas::ideal_gas(
        Temperature::new(t),
        Pressure::new(p),
        m,
        512,
        16,
        0x5eed_0330,
    )
    .unwrap();
    let mean_ke = run.mean_kinetic_energy.value();
    let expected_ke = 1.5 * K_B * t;
    assert!(
        (mean_ke - expected_ke).abs() / expected_ke < 0.05,
        "mean KE {mean_ke} vs {expected_ke}"
    );
    let n = 512.0;
    let expected_p = n * K_B * t / run.volume.value();
    let measured_p = run.measured_pressure.value();
    assert!(
        (measured_p - expected_p).abs() / expected_p < 0.05,
        "pressure {measured_p} vs {expected_p}"
    );
    let expected_density = p * m / (K_B * 6.022_140_76e23 * t);
    assert!((run.measured_density.value() - expected_density).abs() / expected_density < 1e-12);
    let counts: f64 = run.speed_histogram.iter().map(|(_, c)| c).sum();
    assert_eq!(counts, 512.0 * 16.0);
    let again = gas::ideal_gas(
        Temperature::new(t),
        Pressure::new(p),
        m,
        512,
        16,
        0x5eed_0330,
    )
    .unwrap();
    assert_eq!(run, again);

    let hot = gas::ideal_gas(
        Temperature::new(400.0),
        Pressure::new(p),
        m,
        512,
        16,
        0x5eed_0330,
    )
    .unwrap();
    let ratio = hot.mean_kinetic_energy.value() / run.mean_kinetic_energy.value();
    assert!(
        (ratio - 400.0 / t).abs() < 0.05,
        "temperature scaling ratio {ratio}"
    );
}

#[test]
fn heat_slab_matches_dirichlet_and_neumann_analytic_solutions() {
    let d = 2.2e-5;
    let length = 1.0;
    let n = 81usize;
    let base = 288.15;
    let amp = 1.0;
    let duration = 30_000.0;
    let k = std::f64::consts::PI / length;
    let dx = length / (n - 1) as f64;

    let fixed = heat::heat_slab(
        d,
        Length::new(length),
        n,
        Time::new(duration),
        Temperature::new(base),
        amp,
        heat::Boundary::FixedBoth(Temperature::new(base)),
    )
    .unwrap();
    let mid = &fixed.profiles[2];
    let t_mid = mid.time.value();
    let decay = (-k * k * d * t_mid).exp();
    let center_err = ((mid.temperature[n / 2].value() - base) - amp * decay).abs() / (amp * decay);
    assert!(
        center_err < 0.01,
        "Dirichlet center relative error {center_err}"
    );
    let final_res = fixed.profiles[4]
        .temperature
        .iter()
        .map(|t| (t.value() - base).abs())
        .fold(0.0_f64, f64::max)
        / amp;
    assert!(final_res < 0.005, "equilibrium residual {final_res}");

    let node = (n - 1) / 4;
    let num_flux =
        -d * (mid.temperature[node + 1].value() - mid.temperature[node - 1].value()) / (2.0 * dx);
    let exact_flux = -d * amp * k * (k * node as f64 * dx).cos() * decay;
    assert!((num_flux - exact_flux).abs() / exact_flux.abs() < 0.01);

    let insulated = heat::heat_slab(
        d,
        Length::new(length),
        n,
        Time::new(duration),
        Temperature::new(base),
        amp,
        heat::Boundary::Insulated,
    )
    .unwrap();
    let mid_n = &insulated.profiles[2];
    let t_n = mid_n.time.value();
    let exact_n = amp * (k * node as f64 * dx).cos() * (-k * k * d * t_n).exp();
    let num_n = mid_n.temperature[node].value() - base;
    assert!((num_n - exact_n).abs() / exact_n.abs() < 0.01);
    let mean: f64 = insulated.profiles[4]
        .temperature
        .iter()
        .map(|t| t.value())
        .sum::<f64>()
        / n as f64;
    assert!((mean - base).abs() / amp < 1e-9);
}

#[test]
fn elastic_wave_speed_follows_sqrt_e_over_rho() {
    let check_speed = |e: f64, rho: f64| {
        let mode = 10;
        let length = 1.0;
        let n = 400usize;
        let run = constitutive::elastic_ring_wave(
            Pressure::new(e),
            Density::new(rho),
            Length::new(length),
            n,
            mode,
            Time::new(5.0e-6),
        )
        .unwrap();
        let dx = run.dx.value();
        let t = run.final_time.value();
        let k = std::f64::consts::TAU * mode as f64 / length;
        let mut s = 0.0;
        let mut c = 0.0;
        for (i, sigma) in run.final_stress.iter().enumerate() {
            let x = (i as f64 + 0.5) * dx;
            s += sigma.value() * (k * x).sin();
            c += sigma.value() * (k * x).cos();
        }
        let phi = (-c).atan2(s);
        phi / (k * t)
    };
    let e = 2.0e11;
    let rho = 7850.0;
    let measured = check_speed(e, rho);
    let exact = (e / rho).sqrt();
    assert!(
        (measured - exact).abs() / exact < 0.002,
        "measured {measured} vs {exact}"
    );
    let e2 = 2.25 * e;
    let measured2 = check_speed(e2, rho);
    let ratio = measured2 / measured;
    assert!((ratio - 1.5).abs() < 0.003, "E scaling ratio {ratio}");
}

#[test]
fn knudsen_number_scales_with_length_temperature_and_pressure() {
    let state = scale::knudsen_state(
        Temperature::new(288.15),
        Pressure::new(101_325.0),
        Length::new(1.0),
    )
    .unwrap();
    let lambda = state.mean_free_path.value();
    assert!(
        (lambda - 68.0e-9).abs() / 68.0e-9 < 0.1,
        "mean free path {lambda}"
    );
    assert_eq!(state.regime, scale::FlowRegime::Continuum);
    let tiny = scale::knudsen_state(
        Temperature::new(288.15),
        Pressure::new(101_325.0),
        Length::new(1.0e-9),
    )
    .unwrap();
    assert!(tiny.knudsen > 10.0);
    assert_eq!(tiny.regime, scale::FlowRegime::FreeMolecular);
    let doubled_t = scale::knudsen_state(
        Temperature::new(576.3),
        Pressure::new(101_325.0),
        Length::new(1.0),
    )
    .unwrap();
    assert!((doubled_t.mean_free_path.value() / lambda - 2.0).abs() < 1e-12);
    let tripled_p = scale::knudsen_state(
        Temperature::new(288.15),
        Pressure::new(3.0 * 101_325.0),
        Length::new(1.0),
    )
    .unwrap();
    assert!((tripled_p.mean_free_path.value() / lambda - 1.0 / 3.0).abs() < 1e-12);
}
