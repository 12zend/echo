//! Smoluchowski coagulation: constant-kernel half-life and full analytic
//! solution, mass conservation (monodisperse and polydisperse), RK4 time-step
//! convergence, and Brownian / shear collision kernels.
//!
//! Terms: PH-23-002, PH-23-003

use echo_core::units::{Frequency, Length, Temperature, Time};
use echo_soft::colloid::aggregation::{
    SmoluchowskiTrajectory, integrate_smoluchowski, perikinetic_kernel, shear_kernel,
};
use echo_soft::colloid::{CollisionKernel, DynamicViscosity, NumberDensity};

fn monodisperse(n0: f64, bins: usize) -> Vec<NumberDensity> {
    let mut initial = vec![NumberDensity::new(0.0); bins];
    initial[0] = NumberDensity::new(n0);
    initial
}

#[test]
fn constant_kernel_matches_analytic_number_and_half_life() {
    let k = 1.2e-17;
    let n0 = 1.0e16;
    let tau_half = 2.0 / (k * n0);
    let bins = 96;
    // Run to twice the half-life (t = 2 tau) with dt = tau / 100.
    let steps = 200;
    let dt = Time::new(tau_half / 100.0);
    let initial = monodisperse(n0, bins);
    let trajectory: SmoluchowskiTrajectory =
        integrate_smoluchowski(&initial, |_, _| Ok(CollisionKernel::new(k)), dt, steps)
            .expect("valid");

    // Total number N(t) = N0 / (1 + t / tau), tau = 2 / (k N0).
    for &step in &[0usize, 50, 100, 150, 200] {
        let t = trajectory.times[step].value();
        let expected = n0 / (1.0 + t / tau_half);
        let actual = trajectory.total_number(step).expect("step exists").value();
        let rel = (actual - expected).abs() / expected;
        assert!(
            rel < 1.0e-3,
            "step {step} t {t:e}: N {actual:e} vs analytic {expected:e} (rel {rel:e})"
        );
    }

    // Half-life: N at t = tau is N0 / 2 and the measured crossing time is tau.
    let half_step = steps / 2;
    let n_half = trajectory
        .total_number(half_step)
        .expect("step exists")
        .value();
    assert!(((n_half - 0.5 * n0) / (0.5 * n0)).abs() < 1.0e-3);
    // Interpolate the crossing time between the steps bracketing N0 / 2.
    let mut crossing = f64::NAN;
    for step in 1..=steps {
        let n_prev = trajectory.total_number(step - 1).expect("step").value();
        let n_now = trajectory.total_number(step).expect("step").value();
        if n_prev >= 0.5 * n0 && n_now <= 0.5 * n0 {
            let t_prev = trajectory.times[step - 1].value();
            let t_now = trajectory.times[step].value();
            let frac = (n_prev - 0.5 * n0) / (n_prev - n_now);
            crossing = t_prev + frac * (t_now - t_prev);
            break;
        }
    }
    let measured_half_life = crossing;
    let expected_half_life = 2.0 / (k * n0);
    assert!(
        ((measured_half_life - expected_half_life) / expected_half_life).abs() < 5.0e-3,
        "half-life {measured_half_life:e} vs {expected_half_life:e}"
    );

    // Mass conservation: sum k n_k is unchanged (<= 1e-9 relative).
    let mass0 = trajectory.total_mass(0).expect("step").value();
    for &step in &[50usize, 100, 150, 200] {
        let mass = trajectory.total_mass(step).expect("step").value();
        let rel = (mass - mass0).abs() / mass0;
        assert!(
            rel < 1.0e-9,
            "step {step}: mass {mass:e} vs {mass0:e} (rel {rel:e})"
        );
    }
}

#[test]
fn constant_kernel_rk4_timestep_convergence_is_fourth_order() {
    let k = 1.0e-17;
    let n0 = 1.0e16;
    let tau_half = 2.0 / (k * n0);
    let bins = 64;
    let run_error = |steps: usize| {
        let dt = Time::new(tau_half / steps as f64);
        let initial = monodisperse(n0, bins);
        let trajectory =
            integrate_smoluchowski(&initial, |_, _| Ok(CollisionKernel::new(k)), dt, steps)
                .expect("valid");
        let final_n = trajectory.total_number(steps).expect("step").value();
        ((final_n - 0.5 * n0) / (0.5 * n0)).abs()
    };
    let e25 = run_error(25);
    let e50 = run_error(50);
    let e100 = run_error(100);
    let order1 = (e25 / e50).log2();
    let order2 = (e50 / e100).log2();
    assert!(
        order1 > 3.5 && order2 > 3.5,
        "RK4 orders {order1:.3}, {order2:.3} (errors {e25:e}, {e50:e}, {e100:e})"
    );
    assert!(e100 < 1.0e-5, "fine-step error {e100:e}");
}

#[test]
fn mass_is_conserved_for_polydisperse_brownian_coagulation() {
    let radius_monomer = Length::new(0.5e-6);
    let temp = Temperature::new(298.15);
    let viscosity = DynamicViscosity::new(0.89e-3);
    let bins = 64;
    let initial = vec![
        NumberDensity::new(1.0e15),
        NumberDensity::new(0.0),
        NumberDensity::new(2.0e14),
        NumberDensity::new(0.0),
        NumberDensity::new(5.0e13),
    ];
    let mut padded = initial;
    padded.resize(bins, NumberDensity::new(0.0));

    // Compact spheres: r_k = r_1 (k)^(1/3).
    let radius_of = |bin: usize| {
        let mass = (bin + 1) as f64;
        Length::new(radius_monomer.value() * mass.cbrt())
    };
    let steps = 100;
    let dt = Time::new(1.0);
    let trajectory = integrate_smoluchowski(
        &padded,
        |i, j| perikinetic_kernel(radius_of(i), radius_of(j), temp, viscosity),
        dt,
        steps,
    )
    .expect("valid");

    let mass0 = trajectory.total_mass(0).expect("step").value();
    for &step in &[1usize, 25, 50, 100] {
        let mass = trajectory.total_mass(step).expect("step").value();
        let rel = (mass - mass0).abs() / mass0;
        assert!(
            rel < 1.0e-9,
            "step {step}: mass {mass:e} vs {mass0:e} (rel {rel:e})"
        );
    }
    let number0 = trajectory.total_number(0).expect("step").value();
    let number_end = trajectory.total_number(steps).expect("step").value();
    assert!(
        number_end < number0,
        "coagulation reduces particle number: {number0:e} -> {number_end:e}"
    );
    // Polydisperse initial mass is conserved and new bins are populated.
    let final_bins = trajectory.final_bins();
    assert!(final_bins.iter().filter(|n| n.value() > 0.0).count() > 3);
}

#[test]
fn brownian_and_shear_kernels_match_card_values_and_scaling() {
    let r = Length::new(0.5e-6);
    let temp = Temperature::new(298.15);
    let viscosity = DynamicViscosity::new(0.89e-3);
    let equal = perikinetic_kernel(r, r, temp, viscosity)
        .expect("valid")
        .value();
    // Card numeric example: 8 k_B T / (3 mu) ~ 1.23e-17 m^3 s^-1 at 25 C.
    let expected = 8.0 * 1.380_649e-23 * 298.15 / (3.0 * 0.89e-3);
    assert!(
        ((equal - expected) / expected).abs() < 1.0e-12,
        "equal kernel {equal:e} vs {expected:e}"
    );
    assert!((equal - 1.23e-17).abs() / 1.23e-17 < 1.0e-2);

    // Symmetry and non-equal radii.
    let r2 = Length::new(1.0e-6);
    let k12 = perikinetic_kernel(r, r2, temp, viscosity)
        .expect("valid")
        .value();
    let k21 = perikinetic_kernel(r2, r, temp, viscosity)
        .expect("valid")
        .value();
    assert!((k12 - k21).abs() / k12 < 1.0e-15);
    // Equal-size kernel is independent of the radius (Smoluchowski 1917).
    let k22 = perikinetic_kernel(r2, r2, temp, viscosity)
        .expect("valid")
        .value();
    assert!(((k22 - equal) / equal).abs() < 1.0e-12);
    // Unequal radii: K = (2 kT / 3 mu) (1/r + 1/2r) (3r) = 9/2 * 2kT/(3mu).
    let expected_12 = (2.0 * 1.380_649e-23 * 298.15 / (3.0 * 0.89e-3))
        * (1.0 / r.value() + 1.0 / r2.value())
        * (r.value() + r2.value());
    assert!(((k12 - expected_12) / expected_12).abs() < 1.0e-12);
    assert!((k12 / equal - 1.125).abs() < 1.0e-12);

    // Shear kernel K = (4/3) G (r_i + r_j)^3, with different shear rates.
    let g = Frequency::new(100.0);
    let ks = shear_kernel(r, r2, g).expect("valid").value();
    let sum = r.value() + r2.value();
    let expected_shear = 4.0 / 3.0 * 100.0 * sum * sum * sum;
    assert!(((ks - expected_shear) / expected_shear).abs() < 1.0e-12);
    let ks0 = shear_kernel(r, r2, Frequency::new(0.0))
        .expect("valid")
        .value();
    assert_eq!(ks0, 0.0);
}

#[test]
fn invalid_inputs_return_errors() {
    let initial = monodisperse(1e15, 4);
    assert!(
        integrate_smoluchowski(
            &initial,
            |_, _| Ok(CollisionKernel::new(1e-17)),
            Time::new(0.0),
            1
        )
        .is_err()
    );
    assert!(
        integrate_smoluchowski(
            &monodisperse(-1.0, 4),
            |_, _| Ok(CollisionKernel::new(1e-17)),
            Time::new(1.0),
            1,
        )
        .is_err()
    );
    assert!(
        integrate_smoluchowski(
            &initial,
            |_, _| Ok(CollisionKernel::new(-1.0)),
            Time::new(1.0),
            1,
        )
        .is_err()
    );
    assert!(
        perikinetic_kernel(
            Length::new(0.0),
            Length::new(1e-6),
            Temperature::new(298.15),
            DynamicViscosity::new(1e-3),
        )
        .is_err()
    );
}
