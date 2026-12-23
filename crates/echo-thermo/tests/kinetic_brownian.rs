//! Brownian motion: Stokes-Einstein relation and exact free Langevin MSD.
//!
//! Terms: PH-06-015

use echo_core::rng::Rng;
use echo_core::units::{Length, Mass, Temperature, Time};
use echo_thermo::kinetic::brownian::{
    FreeLangevin, einstein_diffusivity, exact_mean_square_displacement,
    exact_mean_square_displacement_1d, stokes_drag, stokes_einstein_diffusivity,
    velocity_relaxation_time,
};
use echo_thermo::kinetic::{BOLTZMANN, DragCoefficient, DynamicViscosity, KineticError};

const PI: f64 = core::f64::consts::PI;

fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn stokes_drag_stokes_einstein_and_relaxation_time() {
    let temp = Temperature::new(293.15);
    let eta = DynamicViscosity::new(1.002e-3);
    let radius = Length::new(1.0e-6);
    let gamma = stokes_drag(eta, radius).expect("valid").value();
    let gamma_ref = 6.0 * PI * 1.002e-3 * 1.0e-6;
    assert!(rel_err(gamma, gamma_ref) < 1e-14, "gamma={gamma}");

    let d = stokes_einstein_diffusivity(temp, eta, radius)
        .expect("valid")
        .value();
    let d_ref = BOLTZMANN * 293.15 / gamma_ref;
    assert!(rel_err(d, d_ref) < 1e-13, "D={d} ref={d_ref}");
    let d2 = einstein_diffusivity(temp, DragCoefficient::new(gamma_ref))
        .expect("valid")
        .value();
    assert!(rel_err(d2, d_ref) < 1e-13);

    let mass = Mass::new(1.0e-14);
    let tau = velocity_relaxation_time(mass, DragCoefficient::new(gamma_ref))
        .expect("valid")
        .value();
    assert!(rel_err(tau, 1.0e-14 / gamma_ref) < 1e-14);

    assert!(matches!(
        stokes_drag(DynamicViscosity::new(-1.0), radius),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        einstein_diffusivity(Temperature::new(0.0), DragCoefficient::new(1.0)),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        velocity_relaxation_time(mass, DragCoefficient::new(0.0)),
        Err(KineticError::OutOfRange { .. })
    ));
}

#[test]
fn exact_msd_matches_the_analytic_formula_and_limits() {
    let temp = 300.0;
    let mass = 1.0e-15;
    let gamma = 1.0e-12;
    let t_typed = Temperature::new(temp);
    let m_typed = Mass::new(mass);
    let g_typed = DragCoefficient::new(gamma);
    for a in [1.0e-3_f64, 1.0e-2, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0] {
        let dt = Time::new(a * mass / gamma);
        let f_ref = a - 1.0 + (-a).exp();
        let msd_ref = 2.0 * BOLTZMANN * temp * mass / (gamma * gamma) * f_ref;
        let msd = exact_mean_square_displacement_1d(t_typed, m_typed, g_typed, dt)
            .expect("valid")
            .value();
        let tol = if a < 0.01 { 1e-4 } else { 1e-10 };
        assert!(
            rel_err(msd, msd_ref) < tol,
            "a={a}: msd={msd:e} ref={msd_ref:e} rel={}",
            rel_err(msd, msd_ref)
        );
        let msd3 = exact_mean_square_displacement(t_typed, m_typed, g_typed, dt)
            .expect("valid")
            .value();
        assert!(rel_err(msd3, 3.0 * msd_ref) < 1e-12);
    }

    // Ballistic short-time limit: <r^2> -> 3 kT t^2 / m.
    let dt_small = Time::new(1.0e-6 * mass / gamma);
    let msd_small = exact_mean_square_displacement(t_typed, m_typed, g_typed, dt_small)
        .expect("valid")
        .value();
    let ballistic = 3.0 * BOLTZMANN * temp * dt_small.value().powi(2) / mass;
    assert!(rel_err(msd_small, ballistic) < 1e-3);

    // Diffusive long-time limit: <r^2> -> 6 D t.
    let dt_large = Time::new(1000.0 * mass / gamma);
    let msd_large = exact_mean_square_displacement(t_typed, m_typed, g_typed, dt_large)
        .expect("valid")
        .value();
    let d = BOLTZMANN * temp / gamma;
    let diffusive = 6.0 * d * dt_large.value();
    assert!(rel_err(msd_large, diffusive) < 1.0e-2);

    // Zero time gives zero displacement.
    let zero = exact_mean_square_displacement(t_typed, m_typed, g_typed, Time::new(0.0))
        .expect("valid")
        .value();
    assert_eq!(zero, 0.0);
}

#[test]
fn langevin_propagator_reproduces_exact_msd_from_ballistic_to_diffusive() {
    let temp = 300.0;
    let mass = 1.0e-15;
    let gamma = 1.0e-12;
    let tau = mass / gamma;
    let t_typed = Temperature::new(temp);
    let m_typed = Mass::new(mass);
    let g_typed = DragCoefficient::new(gamma);
    let rng = Rng::new(0xb20a_0001, 5);
    let n_particles: u32 = 25_000;

    let mut velocity_var_sum = 0.0;
    let mut velocity_var_count = 0usize;
    for (ti, a) in [0.01, 0.05, 0.2, 0.5, 1.0, 3.0, 10.0].iter().enumerate() {
        let dt = Time::new(a * tau);
        let init_sample = 2 * ti as u32;
        let step_sample = init_sample + 1;
        let mut sum_r2 = 0.0;
        let mut sum_r4 = 0.0;
        for particle in 0..n_particles {
            let mut p =
                FreeLangevin::equilibrium(t_typed, m_typed, g_typed, &rng, particle, init_sample)
                    .expect("valid");
            p.step(dt, &rng, particle, step_sample).expect("valid");
            let r2: f64 = p.position.iter().map(|x| x.value() * x.value()).sum();
            sum_r2 += r2;
            sum_r4 += r2 * r2;
            if a == &10.0 {
                for v in p.velocity {
                    velocity_var_sum += v.value() * v.value();
                    velocity_var_count += 1;
                }
            }
        }
        let n = n_particles as f64;
        let mean = sum_r2 / n;
        let var = (sum_r4 / n - mean * mean).max(0.0);
        let se = (var / n).sqrt();
        let f_ref = a - 1.0 + (-a).exp();
        let msd_ref = 6.0 * BOLTZMANN * temp * mass / (gamma * gamma) * f_ref;
        let sigma = (mean - msd_ref).abs() / se;
        eprintln!(
            "a={a:>5}: mean MSD = {mean:.6e}, exact = {msd_ref:.6e}, \
             rel = {:.3e}, dev = {sigma:.2} sigma",
            rel_err(mean, msd_ref)
        );
        assert!(sigma <= 4.0, "a={a}: deviation {sigma} sigma");
        assert!(
            rel_err(mean, msd_ref) < 0.03,
            "a={a}: mean {mean} vs {msd_ref}"
        );
    }

    // The equilibrium velocity variance is preserved by the exact step.
    let var = velocity_var_sum / velocity_var_count as f64;
    let expected_var = BOLTZMANN * temp / mass;
    let rel = rel_err(var, expected_var);
    eprintln!("velocity variance rel err at a=10: {rel:.3e}");
    assert!(rel < 0.025, "velocity variance rel err = {rel}");
}

#[test]
fn langevin_step_is_deterministic_and_seed_dependent() {
    let temp = Temperature::new(300.0);
    let mass = Mass::new(1.0e-15);
    let gamma = DragCoefficient::new(1.0e-12);
    let dt = Time::new(1.0e-4);
    let rng_a = Rng::new(99, 1);
    let rng_b = Rng::new(99, 1);
    let rng_c = Rng::new(100, 1);
    let mut p1 = FreeLangevin::equilibrium(temp, mass, gamma, &rng_a, 3, 1).expect("valid");
    let mut p2 = FreeLangevin::equilibrium(temp, mass, gamma, &rng_b, 3, 1).expect("valid");
    p1.step(dt, &rng_a, 3, 2).expect("valid");
    p2.step(dt, &rng_b, 3, 2).expect("valid");
    assert_eq!(p1, p2);
    let mut p3 = FreeLangevin::equilibrium(temp, mass, gamma, &rng_c, 3, 1).expect("valid");
    p3.step(dt, &rng_c, 3, 2).expect("valid");
    assert_ne!(p1, p3);
}
