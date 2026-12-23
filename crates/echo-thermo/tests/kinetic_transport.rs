//! Mean free path and homogeneous DSMC transport tests.
//!
//! Terms: PH-06-001, PH-06-036, PH-06-037

use echo_core::rng::Rng;
use echo_core::units::{Length, Mass, Pressure, Temperature, Time, Volume};
use echo_thermo::kinetic::dsmc::{DsmcGas, Species};
use echo_thermo::kinetic::mean_free_path::{
    collision_frequency, collision_time, hard_sphere_cross_section, ideal_gas_number_density,
    knudsen_number, mean_free_path, mean_free_path_from_number_density,
    number_density_from_amount_density, thermal_speed,
};
use echo_thermo::kinetic::{AVOGADRO, AmountDensity, BOLTZMANN, KineticError};

const PI: f64 = core::f64::consts::PI;
const SQRT2: f64 = core::f64::consts::SQRT_2;

fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn mean_free_path_formulas_agree_and_follow_d_minus_two() {
    let t = Temperature::new(300.0);
    let p = Pressure::new(101_325.0);
    let d = Length::new(3.7e-10);
    let t_k = 300.0;
    let p_pa = 101_325.0;
    let d_m = 3.7e-10;
    let lambda_ref = BOLTZMANN * t_k / (SQRT2 * PI * d_m * d_m * p_pa);
    let lambda = mean_free_path(t, p, d).expect("valid").value();
    assert!(rel_err(lambda, lambda_ref) < 1e-14, "lambda={lambda}");

    let n = ideal_gas_number_density(t, p).expect("valid").value();
    let n_ref = p_pa / (BOLTZMANN * t_k);
    assert!(rel_err(n, n_ref) < 1e-14);
    let lambda_n =
        mean_free_path_from_number_density(ideal_gas_number_density(t, p).expect("valid"), d)
            .expect("valid")
            .value();
    assert!(
        rel_err(lambda_n, lambda) < 1e-13,
        "lambda_n={lambda_n} lambda={lambda}"
    );

    // d^-2 law: doubling the diameter divides the mean free path by four.
    let lambda_2d = mean_free_path(t, p, Length::new(2.0 * d_m))
        .expect("valid")
        .value();
    assert!(rel_err(lambda_2d, lambda / 4.0) < 1e-13);

    // Molar density conversion uses N_A.
    let amount_density = AmountDensity::new(n / AVOGADRO);
    let n_back = number_density_from_amount_density(amount_density)
        .expect("valid")
        .value();
    assert!(rel_err(n_back, n) < 1e-14);

    // Published check value: air at 300 K, 1 atm with d = 3.7e-10 m is ~68 nm.
    let nm = lambda * 1e9;
    eprintln!("air lambda at 300 K, 1 atm: {nm:.2} nm (card says ~68 nm)");
    assert!((nm - 68.0).abs() < 5.0, "lambda = {nm} nm");

    let sigma = hard_sphere_cross_section(d).expect("valid").value();
    assert!(rel_err(sigma, PI * d_m * d_m) < 1e-14);
}

#[test]
fn collision_time_knudsen_and_range_checks() {
    let t = Temperature::new(300.0);
    let p = Pressure::new(101_325.0);
    let d = Length::new(3.7e-10);
    let mass = Mass::new(28.014e-3 / AVOGADRO);
    let lambda = mean_free_path(t, p, d).expect("valid");
    let vbar = thermal_speed(t, mass).expect("valid").value();
    let tau = collision_time(lambda, t, mass).expect("valid").value();
    assert!(rel_err(tau, lambda.value() / vbar) < 1e-13);
    let nu = collision_frequency(lambda, t, mass).expect("valid").value();
    assert!(rel_err(nu, 1.0 / tau) < 1e-12);

    let kn = knudsen_number(lambda, Length::new(1e-6)).expect("valid");
    assert!(rel_err(kn, lambda.value() / 1e-6) < 1e-13);

    assert!(matches!(
        mean_free_path(Temperature::new(0.0), p, d),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        mean_free_path(t, Pressure::new(-1.0), d),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        mean_free_path_from_number_density(echo_thermo::kinetic::NumberDensity::new(0.0), d),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        knudsen_number(lambda, Length::new(0.0)),
        Err(KineticError::OutOfRange { .. })
    ));
}

#[test]
fn dsmc_conserves_momentum_and_energy_and_equilibrates_a_mixture() {
    // Two species with different masses and initial temperatures, equal counts.
    let m_light = 4.0e-26;
    let m_heavy = 6.6e-26;
    let d = 3.0e-10;
    let n_density = 1.0e24;
    let count_each = 1500usize;
    let total = 2 * count_each;
    let volume = Volume::new(total as f64 / n_density);
    let t_light = 600.0;
    let t_heavy = 200.0;
    let species = [
        Species::new(
            Mass::new(m_light),
            Length::new(d),
            count_each,
            Temperature::new(t_light),
        ),
        Species::new(
            Mass::new(m_heavy),
            Length::new(d),
            count_each,
            Temperature::new(t_heavy),
        ),
    ];
    let mut gas = DsmcGas::from_equilibrium(&species, volume, 0x51a7_0001).expect("valid");
    let energy0 = gas.kinetic_energy().value();
    let momentum0 = gas.momentum();
    for (axis, p) in momentum0.iter().enumerate() {
        assert!(
            p.value().abs() < 1e-30,
            "initial momentum[{axis}] = {}",
            p.value()
        );
    }
    let t_light0 = gas.species_temperature(0).expect("valid").value();
    let t_heavy0 = gas.species_temperature(1).expect("valid").value();
    assert!(
        (t_light0 - t_light).abs() / t_light < 0.06,
        "initial light T = {t_light0}"
    );
    assert!(
        (t_heavy0 - t_heavy).abs() / t_heavy < 0.08,
        "initial heavy T = {t_heavy0}"
    );

    let rng = Rng::new(0x51a7_0002, 1);
    let dt = Time::new(2.0e-10);
    let steps: u32 = 900;
    let mut final_light = 0.0;
    let mut final_heavy = 0.0;
    let mut avg_samples = 0usize;
    for step in 0..steps {
        let c = gas.step(dt, &rng, step).expect("valid");
        assert!(
            c <= gas.particle_count() * 100,
            "unexpected collision count {c}"
        );
        // Average the last part of the run to reduce thermal noise.
        if step >= steps - 200 {
            final_light += gas.species_temperature(0).expect("valid").value();
            final_heavy += gas.species_temperature(1).expect("valid").value();
            avg_samples += 1;
        }
    }
    assert!(
        gas.collision_count() > 5000,
        "collisions = {}",
        gas.collision_count()
    );
    let expected_t = 0.5 * (t_light + t_heavy);
    let light_final = final_light / avg_samples as f64;
    let heavy_final = final_heavy / avg_samples as f64;
    eprintln!(
        "mixture relaxation: T_light {t_light0:.1} -> {light_final:.2} K, \
         T_heavy {t_heavy0:.1} -> {heavy_final:.2} K, expected {expected_t:.1} K, \
         collisions {}",
        gas.collision_count()
    );
    assert!(
        (light_final - expected_t).abs() / expected_t < 0.03,
        "light final T = {light_final} vs {expected_t}"
    );
    assert!(
        (heavy_final - expected_t).abs() / expected_t < 0.03,
        "heavy final T = {heavy_final} vs {expected_t}"
    );
    assert!(
        (light_final - heavy_final).abs() / expected_t < 0.03,
        "species temperatures differ: {light_final} vs {heavy_final}"
    );

    // Momentum and energy conservation through all collisions.
    let energy1 = gas.kinetic_energy().value();
    let momentum1 = gas.momentum();
    assert!(
        rel_err(energy1, energy0) < 1e-12,
        "energy {energy0} -> {energy1}"
    );
    let p_scale = total as f64 * m_heavy * 500.0;
    for (axis, (p0, p1)) in momentum0.iter().zip(momentum1.iter()).enumerate() {
        assert!(
            (p1.value() - p0.value()).abs() < 1e-12 * p_scale,
            "momentum[{axis}] changed: {} -> {}",
            p0.value(),
            p1.value()
        );
    }
}

#[test]
fn dsmc_collision_count_reproduces_the_hard_sphere_mean_free_path() {
    let mass = 28.014e-3 / AVOGADRO;
    let d = 3.7e-10;
    let n_density = 1.0e24;
    let count = 2000usize;
    let volume = Volume::new(count as f64 / n_density);
    let species = [Species::new(
        Mass::new(mass),
        Length::new(d),
        count,
        Temperature::new(300.0),
    )];
    let mut gas = DsmcGas::from_equilibrium(&species, volume, 0xc011_1de5).expect("valid");
    let rng = Rng::new(0xc011_1de6, 2);
    let dt = Time::new(1.0e-10);
    let steps: u32 = 2500;
    let mean_speed_start = gas.mean_speed().value();
    for step in 0..steps {
        gas.step(dt, &rng, step).expect("valid");
    }
    let collisions = gas.collision_count() as f64;
    let total_time = steps as f64 * dt.value();
    let mean_speed = 0.5 * (mean_speed_start + gas.mean_speed().value());
    let lambda_sim = mean_speed * count as f64 * total_time / (2.0 * collisions);
    let lambda_ref = 1.0 / (SQRT2 * n_density * PI * d * d);
    let rel = rel_err(lambda_sim, lambda_ref);
    eprintln!(
        "DSMC lambda = {lambda_sim:.4e} m, analytic = {lambda_ref:.4e} m, \
         rel = {rel:.4}, collisions = {collisions:.0}"
    );
    assert!(collisions > 20_000.0, "too few collisions: {collisions}");
    assert!(rel < 0.02, "DSMC mean free path rel error = {rel}");
}

/// The collision rate is a property of the gas, not of the time step. With very short steps the
/// expected number of candidate pairs per step is far below one, so any rounding of that number
/// that is not unbiased shows up here.
#[test]
fn collision_rate_does_not_depend_on_the_time_step() {
    let (n, m, d, t) = (400usize, 4.65e-26, 3.7e-10, 300.0);
    let volume = 400.0 / 2.5e25;
    let total = 2.0e-9;
    // Pair rate of a hard-sphere gas: (N^2 / 2 V) pi d^2 sqrt(2) <v>, for N >> 1.
    let mean_speed = (8.0 * 1.380_649e-23 * t / (std::f64::consts::PI * m)).sqrt();
    let pairs = 0.5 * (n * (n - 1)) as f64;
    let expected =
        pairs / volume * std::f64::consts::PI * d * d * 2.0_f64.sqrt() * mean_speed * total;
    for steps in [40u32, 40_000] {
        let mut count = 0usize;
        for seed in 0..6u64 {
            let species = Species::new(Mass::new(m), Length::new(d), n, Temperature::new(t));
            let mut gas =
                DsmcGas::from_equilibrium(&[species], Volume::new(volume), 11 + seed).expect("gas");
            let rng = Rng::new(90 + seed, 1);
            let dt = Time::new(total / f64::from(steps));
            for k in 0..steps {
                gas.step(dt, &rng, k).expect("step");
            }
            count += gas.collision_count();
        }
        let ratio = count as f64 / (6.0 * expected);
        println!("{steps} steps: {count} collisions, ratio to kinetic theory {ratio}");
        assert!((ratio - 1.0).abs() < 0.04, "steps {steps}: ratio {ratio}");
    }
}
