//! Equilibrium fluctuations and Jarzynski/Crooks relations for a driven
//! harmonic trap.
//!
//! Terms: PH-06-016, PH-06-061

use echo_core::rng::Rng;
use echo_core::units::{Length, Temperature, Time, Volume};
use echo_thermo::kinetic::distribution::standard_normal;
use echo_thermo::kinetic::fluctuation::{
    HarmonicTrap, OverdampedHarmonic, canonical_energy_fluctuation, canonical_energy_variance,
    harmonic_free_energy_difference, harmonic_position_variance, ideal_gas_number_variance,
    jarzynski_estimate, number_fluctuation_variance_in_volume,
};
use echo_thermo::kinetic::{
    BOLTZMANN, DragCoefficient, HeatCapacity, IsothermalCompressibility, KineticError,
    NumberDensity, Stiffness,
};

fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn equilibrium_fluctuation_formulas_and_monte_carlo() {
    let t_k = 300.0;
    let t = Temperature::new(t_k);
    let k = Stiffness::new(2.0e-3);
    let m = 1.0e-12;

    // Analytic formulas.
    let x2_analytic = BOLTZMANN * t_k / k.value();
    let x2_api = harmonic_position_variance(t, k).expect("valid").value();
    assert!(rel_err(x2_api, x2_analytic) < 1e-14);
    let var_kb = canonical_energy_variance(t, HeatCapacity::new(BOLTZMANN))
        .expect("valid")
        .value();
    assert!(rel_err(var_kb, (BOLTZMANN * t_k).powi(2)) < 1e-14);
    let var_3kb = canonical_energy_variance(t, HeatCapacity::new(3.0 * BOLTZMANN))
        .expect("valid")
        .value();
    assert!(rel_err(var_3kb, 3.0 * var_kb) < 1e-14);
    let sd = canonical_energy_fluctuation(t, HeatCapacity::new(BOLTZMANN))
        .expect("valid")
        .value();
    assert!(rel_err(sd, BOLTZMANN * t_k) < 1e-13);

    // Monte Carlo of a 1D harmonic oscillator (two quadratic degrees of freedom,
    // C_V = k_B): <x^2> = kT/k, <E> = kT, Var(E) = (kT)^2.
    let rng = Rng::new(0x11a2_0001, 3);
    let n = 300_000u32;
    let sigma_x = x2_analytic.sqrt();
    let sigma_v = (BOLTZMANN * t_k / m).sqrt();
    let mut sum_x2 = 0.0;
    let mut sum_e = 0.0;
    let mut sum_e2 = 0.0;
    for i in 0..n {
        let zx = standard_normal(&rng, 0, i, 0);
        let zv = standard_normal(&rng, 0, i, 1);
        let x = sigma_x * zx;
        let v = sigma_v * zv;
        let e = 0.5 * k.value() * x * x + 0.5 * m * v * v;
        sum_x2 += x * x;
        sum_e += e;
        sum_e2 += e * e;
    }
    let nf = n as f64;
    let mean_x2 = sum_x2 / nf;
    let mean_e = sum_e / nf;
    let var_e = (sum_e2 / nf - mean_e * mean_e).max(0.0);
    let kt = BOLTZMANN * t_k;
    eprintln!(
        "<x^2> rel err = {:.3e}, <E>/kT = {:.5}, Var(E)/(kT)^2 = {:.5}",
        rel_err(mean_x2, x2_analytic),
        mean_e / kt,
        var_e / (kt * kt)
    );
    assert!(
        rel_err(mean_x2, x2_analytic) < 0.012,
        "<x^2> rel err too large"
    );
    assert!(rel_err(mean_e, kt) < 0.015, "<E> rel err too large");
    assert!(rel_err(var_e, kt * kt) < 0.02, "Var(E) rel err too large");

    // Ideal gas number fluctuation identity: kappa_T = 1/p, n = p/(kT) -> Var(N) = n V.
    let p = 1.0e5;
    let volume = 0.002;
    let n_density = p / (kt);
    let var_n = number_fluctuation_variance_in_volume(
        t,
        IsothermalCompressibility::new(1.0 / p),
        NumberDensity::new(n_density),
        Volume::new(volume),
    )
    .expect("valid");
    assert!(rel_err(var_n, n_density * volume) < 1e-13, "var_n={var_n}");
    assert_eq!(ideal_gas_number_variance(1000.0).expect("valid"), 1000.0);

    assert!(matches!(
        harmonic_position_variance(Temperature::new(0.0), k),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        ideal_gas_number_variance(-1.0),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        number_fluctuation_variance_in_volume(
            t,
            IsothermalCompressibility::new(0.0),
            NumberDensity::new(n_density),
            Volume::new(volume)
        ),
        Err(KineticError::OutOfRange { .. })
    ));
}

fn dragged_traps(
    stiffness: f64,
    center_start: f64,
    center_end: f64,
    steps: usize,
) -> Vec<HarmonicTrap> {
    let mut traps = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let frac = i as f64 / steps as f64;
        let center = center_start + frac * (center_end - center_start);
        traps.push(
            HarmonicTrap::new(Stiffness::new(stiffness), Length::new(center)).expect("valid"),
        );
    }
    traps
}

#[test]
fn jarzynski_equality_for_a_dragged_harmonic_trap_is_within_5_sigma() {
    let t_k = 300.0;
    let t = Temperature::new(t_k);
    let gamma = DragCoefficient::new(1.88e-8);
    let k = 1.0e-4;
    let tau = gamma.value() / k;
    let dt = Time::new(tau / 10.0);
    let x_rms = (BOLTZMANN * t_k / k).sqrt();
    let steps = 100usize;
    // Drag by 3 rms widths over 10 relaxation times.
    let traps = dragged_traps(k, 0.0, 3.0 * x_rms, steps);
    let sim = OverdampedHarmonic::new(t, gamma).expect("valid");
    let trajectories = 30_000u32;
    let works = sim
        .simulate_forward_work(&traps, dt, trajectories, 0x1a2b_3c4d)
        .expect("valid");
    let estimate = jarzynski_estimate(&works, t).expect("valid");
    let mean_work: f64 = works.iter().map(|w| w.value()).sum::<f64>() / works.len() as f64;
    eprintln!(
        "dragged trap: <exp(-beta W)> = {:.5} +/- {:.5} (5 sigma = {:.5}), \
         <W> = {:.3} kT",
        estimate.exponential_mean,
        estimate.exponential_standard_error,
        5.0 * estimate.exponential_standard_error,
        mean_work / (BOLTZMANN * t_k)
    );
    // Delta F = 0 for a translated trap with fixed stiffness.
    let delta_f = harmonic_free_energy_difference(Stiffness::new(k), Stiffness::new(k), t)
        .expect("valid")
        .value();
    assert_eq!(delta_f, 0.0);
    let target = (-delta_f / (BOLTZMANN * t_k)).exp();
    let dev = (estimate.exponential_mean - target).abs() / estimate.exponential_standard_error;
    assert!(dev <= 5.0, "Jarzynski deviation = {dev:.2} sigma");
    // Dissipation: average work is positive even though Delta F = 0.
    assert!(mean_work > 0.0, "mean work = {mean_work}");

    // Estimator rejects empty input and bad temperatures.
    assert!(matches!(
        jarzynski_estimate(&[], t),
        Err(KineticError::InvalidInput { .. })
    ));
    assert!(matches!(
        jarzynski_estimate(&works, Temperature::new(0.0)),
        Err(KineticError::OutOfRange { .. })
    ));
}

#[test]
fn jarzynski_equality_with_changing_stiffness_matches_free_energy_difference() {
    let t_k = 300.0;
    let t = Temperature::new(t_k);
    let gamma = DragCoefficient::new(1.0e-8);
    let k_i = 1.0e-4_f64;
    let k_f = 4.0e-4_f64;
    let tau_i = gamma.value() / k_i;
    let dt = Time::new(tau_i / 10.0);
    let steps = 60usize;
    let mut traps = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let frac = i as f64 / steps as f64;
        let k = k_i * (k_f / k_i).powf(frac);
        traps.push(HarmonicTrap::new(Stiffness::new(k), Length::new(0.0)).expect("valid"));
    }
    let sim = OverdampedHarmonic::new(t, gamma).expect("valid");
    let trajectories = 20_000u32;
    let works = sim
        .simulate_forward_work(&traps, dt, trajectories, 0x5eed_1234)
        .expect("valid");
    let estimate = jarzynski_estimate(&works, t).expect("valid");
    let delta_f = harmonic_free_energy_difference(Stiffness::new(k_i), Stiffness::new(k_f), t)
        .expect("valid")
        .value();
    let delta_f_ref = 0.5 * BOLTZMANN * t_k * (k_f / k_i).ln();
    assert!(rel_err(delta_f, delta_f_ref) < 1e-14);
    let target = (-delta_f / (BOLTZMANN * t_k)).exp();
    let dev = (estimate.exponential_mean - target).abs() / estimate.exponential_standard_error;
    eprintln!(
        "stiffness ramp: <exp(-beta W)> = {:.5} +/- {:.5}, target = {:.5}, \
         dev = {:.2} sigma; Delta F = {:.4} kT",
        estimate.exponential_mean,
        estimate.exponential_standard_error,
        target,
        dev,
        delta_f / (BOLTZMANN * t_k)
    );
    assert!(dev <= 5.0, "Jarzynski deviation = {dev:.2} sigma");
    // The free-energy estimate is also within 5 sigma.
    let dev_f = (estimate.free_energy.value() - delta_f).abs()
        / estimate.free_energy_standard_error.value().max(1e-300);
    assert!(dev_f <= 5.0, "free energy deviation = {dev_f:.2} sigma");
}

#[test]
fn crooks_relation_crosses_at_the_free_energy_difference() {
    let t_k = 300.0;
    let t = Temperature::new(t_k);
    let gamma = DragCoefficient::new(1.0e-8);
    let k_i = 1.0e-4;
    let k_f = 4.0e-4;
    let x_rms = (BOLTZMANN * t_k / k_i).sqrt();
    let c_f = 0.5 * x_rms;
    let traps = [
        HarmonicTrap::new(Stiffness::new(k_i), Length::new(0.0)).expect("valid"),
        HarmonicTrap::new(Stiffness::new(k_f), Length::new(c_f)).expect("valid"),
    ];
    let sim = OverdampedHarmonic::new(t, gamma).expect("valid");
    let dt = Time::new(1.0e-5);
    let n_traj = 400_000u32;
    let works_f = sim
        .simulate_forward_work(&traps, dt, n_traj, 0xc0a0_0001)
        .expect("valid");
    let works_r = sim
        .simulate_reverse_work(&traps, dt, n_traj, 0xc0a0_0002)
        .expect("valid");
    let kt = BOLTZMANN * t_k;
    let beta = 1.0 / kt;
    let delta_f = harmonic_free_energy_difference(Stiffness::new(k_i), Stiffness::new(k_f), t)
        .expect("valid")
        .value();
    let df_u = beta * delta_f;
    let df_u_ref = 0.5 * (k_f / k_i).ln();
    assert!(rel_err(df_u, df_u_ref) < 1e-13);

    // Histogram of u = beta W for forward, and -u for reverse, on a shared grid.
    let bin_w = 0.05;
    let u_min = -0.10;
    let n_bins = 75usize;
    let mut h_f = vec![0u32; n_bins];
    let mut h_r = vec![0u32; n_bins];
    for w in &works_f {
        let u = beta * w.value();
        let idx = ((u - u_min) / bin_w).floor();
        if idx >= 0.0 && (idx as usize) < n_bins {
            h_f[idx as usize] += 1;
        }
    }
    for w in &works_r {
        let u = -beta * w.value();
        let idx = ((u - u_min) / bin_w).floor();
        if idx >= 0.0 && (idx as usize) < n_bins {
            h_r[idx as usize] += 1;
        }
    }

    // Weighted fit of log(P_F / P_R(-W)) vs u near Delta F; the root should be Delta F
    // and the slope should be beta (1 in dimensionless units).
    let mut s = 0.0;
    let mut sx = 0.0;
    let mut sxx = 0.0;
    let mut sy = 0.0;
    let mut sxy = 0.0;
    let mut n_used = 0usize;
    let mut used: Vec<(f64, f64, f64)> = Vec::new();
    for (i, (&nf, &nr)) in h_f.iter().zip(h_r.iter()).enumerate() {
        let u = u_min + (i as f64 + 0.5) * bin_w;
        if nf < 200 || nr < 200 {
            continue;
        }
        if (u - df_u).abs() > 0.5 {
            continue;
        }
        let ratio = (nf as f64) / (nr as f64);
        let y = ratio.ln();
        let w = 1.0 / (1.0 / nf as f64 + 1.0 / nr as f64);
        used.push((u, y, w));
        s += w;
        sx += w * u;
        sxx += w * u * u;
        sy += w * y;
        sxy += w * u * y;
        n_used += 1;
    }
    assert!(n_used >= 8, "not enough populated bins: {n_used}");
    let det = s * sxx - sx * sx;
    let slope = (s * sxy - sx * sy) / det;
    let intercept = (sy - slope * sx) / s;
    let root = -intercept / slope;
    let chi2: f64 = used
        .iter()
        .map(|&(u, y, w)| {
            let model = intercept + slope * u;
            w * (y - model) * (y - model)
        })
        .sum();
    let df = (used.len() - 2) as f64;
    eprintln!(
        "Crooks fit: bins={}, slope={slope:.4}, root={root:.5}, \
         Delta F={df_u:.5}, chi2/df={:.3}",
        used.len(),
        chi2 / df
    );
    assert!(
        (root - df_u).abs() < 0.02,
        "crossing {root} vs Delta F {df_u}"
    );
    assert!((slope - 1.0).abs() < 0.12, "slope {slope} vs 1");
    assert!(chi2 < df + 5.0 * (2.0 * df).sqrt(), "chi2={chi2} df={df}");
    // The ratio at Delta F itself is compatible with unity.
    let mut best: Option<(f64, f64, f64)> = None;
    for (i, (&nf, &nr)) in h_f.iter().zip(h_r.iter()).enumerate() {
        let u = u_min + (i as f64 + 0.5) * bin_w;
        if nf < 200 || nr < 200 {
            continue;
        }
        if best.map(|b| (u - df_u).abs() < b.0).unwrap_or(true) {
            best = Some((
                (u - df_u).abs(),
                (nf as f64) / (nr as f64),
                1.0 / nf as f64 + 1.0 / nr as f64,
            ));
        }
    }
    let (_, ratio_at, var_log) = best.expect("bin near Delta F");
    let z = ratio_at.ln() / var_log.sqrt();
    eprintln!(
        "Crooks ratio nearest Delta F: ln ratio = {:.4}, z = {z:.2}",
        ratio_at.ln()
    );
    assert!(z.abs() < 4.0, "ratio at Delta F differs by {z} sigma");

    // Determinism of the protocol driver.
    let tiny = sim
        .simulate_forward_work(&traps, dt, 100, 0xc0a0_0001)
        .expect("valid");
    let tiny2 = sim
        .simulate_forward_work(&traps, dt, 100, 0xc0a0_0001)
        .expect("valid");
    assert_eq!(tiny, tiny2);
    assert_eq!(tiny[0], works_f[0]);
}
