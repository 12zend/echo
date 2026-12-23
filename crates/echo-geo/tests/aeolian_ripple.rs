//! Tests of the linear ripple instability and the shape-preserving marginal wave (T-0283).
//!
//! Expected values are independent of the solver:
//! - the analytic dispersion relation derived by hand (documented in
//!   `echo_geo::aeolian::linear`);
//! - the positive root of x³ + 3x = 2 c_s / c_r (computed separately in Python:
//!   wavelength 2.409596896620233 m, growth 2.301787966973003e-5 s⁻¹ for
//!   α_r = 0.5, α_s = 0.2, L = 0.1 m, u*_0 = 0.5 m s⁻¹);
//! - direct DFT mode amplitudes in the test, not the crate's FFT;
//! - the dune migration relation C = Δq / (ρ_b Δh) evaluated with the public
//!   Bagnold flux at the crest and trough (exactly linear in the symmetric
//!   perturbation to O(δ³/u³)).
//!
//! Terms: PH-13-032

use std::f64::consts::TAU;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Dimensionless, InverseLength, Length, Velocity};
use echo_geo::aeolian::{
    AeolianModel, BagnoldParams, DuneField, fastest_growth, linear_growth, marginal_wavenumber,
    phase_speed, threshold_friction_velocity,
};

fn bagnold() -> BagnoldParams {
    BagnoldParams {
        coefficient: Dimensionless::new(1.8),
        air_density: Density::new(1.2),
        gravity: Acceleration::new(9.81),
        reference_diameter: Length::new(2.5e-4),
        grain_diameter: Length::new(2.5e-4),
        threshold_u_star: Velocity::new(threshold_value()),
    }
}

fn threshold_value() -> f64 {
    threshold_friction_velocity(
        Length::new(2.5e-4),
        Density::new(2650.0),
        Density::new(1.2),
        Acceleration::new(9.81),
        Dimensionless::new(0.1),
    )
    .expect("threshold")
    .value()
}

fn model() -> AeolianModel {
    AeolianModel {
        bagnold: bagnold(),
        wind_u_star: Velocity::new(0.5),
        relief_response: Dimensionless::new(0.5),
        slope_response: Dimensionless::new(0.2),
        saturation_length: Length::new(0.1),
        bed_density: Density::new(1590.0),
    }
}

/// Analytic linear dispersion evaluated independently of the crate's
/// `linear_growth` function, from the constants fixed by the test parameters:
/// q_0 = 0.024749614714780592 kg m⁻¹ s⁻¹, b = 3.336165362208206,
/// c_r = b α_r, c_s = b α_s, ρ_b = 1590 kg m⁻³, L = 0.1 m.
/// Returns (growth Re σ, downwind angular frequency −Im σ).
fn analytic_rate(k: f64) -> (f64, f64) {
    const Q0: f64 = 0.024_749_614_714_780_592;
    const B_U: f64 = 3.336_165_362_208_206;
    const RHO_B: f64 = 1590.0;
    const LAG: f64 = 0.1;
    let c_r = B_U * 0.5;
    let c_s = B_U * 0.2;
    let x = k * LAG;
    let den = 1.0 + x * x;
    let factor = Q0 / RHO_B * k * k / den;
    (factor * (c_s - c_r * x), factor * (c_r + c_s * x))
}

/// Direct single-mode DFT coefficient `(2/N) Σ h_i exp(−i k x_i)`, written
/// independently of the crate's FFT.
fn mode_coeff(heights: &[Length], m: usize) -> (f64, f64) {
    let n = heights.len();
    let mut re = 0.0;
    let mut im = 0.0;
    for (ix, h) in heights.iter().enumerate() {
        let ang = TAU * (m * ix) as f64 / n as f64;
        re += h.value() * ang.cos();
        im -= h.value() * ang.sin();
    }
    (2.0 * re / n as f64, 2.0 * im / n as f64)
}

fn coeff_abs(heights: &[Length], m: usize) -> f64 {
    let (re, im) = mode_coeff(heights, m);
    re.hypot(im)
}

fn field(heights: Vec<f64>, nx: usize, nz: usize, dx: f64, dz: f64) -> DuneField {
    DuneField::new(
        nx,
        nz,
        Length::new(dx),
        Length::new(dz),
        heights.into_iter().map(Length::new).collect(),
    )
    .expect("valid field")
}

fn evolve(field: &mut DuneField, model: &AeolianModel, dt: f64, steps: usize) {
    for _ in 0..steps {
        field.step(echo_core::units::Time::new(dt), model).unwrap();
    }
}

#[test]
fn linear_growth_matches_analytic_for_multiple_modes() {
    let m = model();
    let nx = 128usize;
    let dx = 0.125_f64;
    let lx = nx as f64 * dx;
    let amp = 1e-8;
    let rng = Rng::new(0x51a7_2026_u64, 3);
    let mut h = vec![0.0; nx];
    let mut mean = 0.0;
    for (ix, slot) in h.iter_mut().enumerate() {
        let u = rng.uniform_f64(ix as u32, 0, 0);
        *slot = amp * (2.0 * u - 1.0);
        mean += *slot;
    }
    mean /= nx as f64;
    for slot in &mut h {
        *slot -= mean;
    }
    let mut f = field(h, nx, 1, dx, dx);
    let start: Vec<Length> = f.heights().to_vec();
    let dt = 25.0_f64;
    let steps = 160usize; // T = 4000 s
    let total_time = dt * steps as f64;
    evolve(&mut f, &m, dt, steps);
    let end = f.heights();

    for mode in 1..=11usize {
        let k = TAU * mode as f64 / lx;
        let a0 = coeff_abs(&start, mode);
        let a1 = coeff_abs(end, mode);
        assert!(a0 > 1e-12, "mode {mode} missing in initial field");
        let numeric = (a1 / a0).ln() / total_time;
        let (expected, expected_omega) = analytic_rate(k);
        let api = linear_growth(InverseLength::new(k), &m).unwrap();
        assert!(
            (api.growth.value() - expected).abs() / expected.abs() < 1e-12
                && (api.angular_frequency.value() - expected_omega).abs() / expected_omega.abs()
                    < 1e-12,
            "public linear_growth disagrees with the independent formula at mode {mode}"
        );
        let rel = (numeric - expected).abs() / expected.abs();
        assert!(
            rel < 1e-3,
            "mode {mode} k={k:.6}: numeric {numeric:.9e}, analytic {expected:.9e}, rel {rel:.3e}"
        );
        if mode <= 9 {
            assert!(expected > 0.0, "mode {mode} should be unstable");
            assert!(expected_omega > 0.0);
        }
        if mode == 11 {
            assert!(
                expected < 0.0,
                "mode 11 should be damped by the relief term, got {expected}"
            );
        }
    }
}

#[test]
fn fastest_growing_wavelength_matches_numerical_growth_scan() {
    let m = model();
    let fastest = fastest_growth(&m).unwrap();
    let expected_wavelength = 2.409_596_896_620_233_f64;
    let expected_k = 2.607_566_981_843_542_f64;
    let expected_growth = 2.301_787_966_973_003e-5_f64;
    assert!((fastest.wavelength.value() - expected_wavelength).abs() / expected_wavelength < 1e-12);
    assert!((fastest.wavenumber.value() - expected_k).abs() / expected_k < 1e-12);
    assert!((fastest.growth.value() - expected_growth).abs() / expected_growth < 1e-12);
    // Second parameter set: L = 0.2 m, α_s / α_r = 1 gives x³ + 3x = 2,
    // wavelength 2.108198044261047 m (independent Python root).
    let mut m2 = m;
    m2.saturation_length = Length::new(0.2);
    m2.slope_response = Dimensionless::new(0.5);
    let f2 = fastest_growth(&m2).unwrap();
    assert!((f2.wavelength.value() - 2.108_198_044_261_047).abs() / 2.108_198_044_261_047 < 1e-12);

    // Numerical scan of modes 1..=12 on a 16 m domain.
    let nx = 128usize;
    let dx = 0.125_f64;
    let lx = nx as f64 * dx;
    let amp = 1e-8;
    let rng = Rng::new(0xfeed_0320_u64, 5);
    let mut h = vec![0.0; nx];
    let mut mean = 0.0;
    for (ix, slot) in h.iter_mut().enumerate() {
        let u = rng.uniform_f64(ix as u32, 0, 1);
        *slot = amp * (2.0 * u - 1.0);
        mean += *slot;
    }
    mean /= nx as f64;
    for slot in &mut h {
        *slot -= mean;
    }
    let mut f = field(h, nx, 1, dx, dx);
    let start: Vec<Length> = f.heights().to_vec();
    let dt = 25.0_f64;
    let steps = 160usize;
    let total_time = dt * steps as f64;
    evolve(&mut f, &m, dt, steps);
    let end = f.heights();

    let mut rates = vec![0.0_f64; 13];
    let mut best_mode = 1usize;
    let mut best_rate = f64::NEG_INFINITY;
    for (mode, slot) in rates.iter_mut().enumerate().skip(1) {
        let a0 = coeff_abs(&start, mode);
        let a1 = coeff_abs(end, mode);
        let rate = (a1 / a0).ln() / total_time;
        *slot = rate;
        if rate > best_rate {
            best_rate = rate;
            best_mode = mode;
        }
    }
    // k = 2π·7/16 = 2.749 is the grid mode closest to the analytic peak 2.608.
    assert_eq!(best_mode, 7, "rates = {rates:?}");
    let analytic_mode7 = analytic_rate(TAU * 7.0 / lx).0;
    assert!(
        (best_rate - analytic_mode7).abs() / analytic_mode7 < 1e-3,
        "best numeric {best_rate:.9e}, analytic at mode 7 {analytic_mode7:.9e}"
    );
    // Parabolic vertex through the numerical rates at modes 6, 7, 8.
    let k6 = TAU * 6.0 / lx;
    let k7 = TAU * 7.0 / lx;
    let k8 = TAU * 8.0 / lx;
    let (x1, x2, x3) = (k6, k7, k8);
    let (y1, y2, y3) = (rates[6], rates[7], rates[8]);
    let den = (x1 - x2) * (x1 - x3) * (x2 - x3);
    let a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / den;
    let b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / den;
    let k_vertex = -b / (2.0 * a);
    let rel_peak = (k_vertex - fastest.wavenumber.value()).abs() / fastest.wavenumber.value();
    assert!(
        rel_peak < 0.01,
        "vertex k {k_vertex:.6} vs analytic {} (rel {rel_peak:.4})",
        fastest.wavenumber.value()
    );
}

#[test]
fn time_step_convergence_to_analytic_growth_is_fourth_order() {
    let m = model();
    let nx = 128usize;
    let dx = 0.125_f64;
    let lx = nx as f64 * dx;
    let mode = 7usize;
    let k = TAU * mode as f64 / lx;
    let (sigma, omega) = analytic_rate(k);
    let amp = 1e-7_f64;
    let total_time = 4000.0_f64;
    let mut errors = Vec::new();
    for dt in [400.0_f64, 200.0, 100.0] {
        let steps = (total_time / dt).round() as usize;
        let mut h = Vec::with_capacity(nx);
        for ix in 0..nx {
            let x = ix as f64 * dx;
            h.push(amp * (k * x).cos());
        }
        let mut f = field(h, nx, 1, dx, dx);
        let start = f.heights().to_vec();
        let t = dt * steps as f64;
        evolve(&mut f, &m, dt, steps);
        let end = f.heights();
        let a0 = coeff_abs(&start, mode);
        let a1 = coeff_abs(end, mode);
        let numeric = (a1 / a0).ln() / t;
        let error = numeric - sigma;
        // RK4 on a nearly imaginary mode has real error −dt⁴ ω⁴ σ / 24.
        let predicted = -sigma * (omega * dt).powi(4) / 24.0;
        assert!(
            (error - predicted).abs() / predicted.abs() < 0.1,
            "dt={dt}: error {error:.6e} vs predicted {predicted:.6e}"
        );
        assert!(error < 0.0);
        errors.push(error.abs());
    }
    let order_1 = (errors[0] / errors[1]).log2();
    let order_2 = (errors[1] / errors[2]).log2();
    assert!(
        (order_1 - 4.0).abs() < 0.1 && (order_2 - 4.0).abs() < 0.1,
        "observed orders: {order_1:.4}, {order_2:.4}; errors = {errors:?}"
    );
}

#[test]
fn shape_preserving_marginal_mode_translates_at_delta_q_over_rho_b_delta_h() {
    let m = model();
    let km = marginal_wavenumber(&m).unwrap();
    assert!((km.value() - 4.0).abs() / 4.0 < 1e-12);
    let expected_speed = 1.038_601_350_181_755_1e-4_f64;
    let predicted = phase_speed(km, &m).unwrap().value();
    assert!(
        (predicted - expected_speed).abs() / expected_speed < 1e-12,
        "phase speed {predicted:.12e} expected {expected_speed:.12e}"
    );

    let n_mode = 8usize;
    let lx = TAU * n_mode as f64 / km.value();
    let nx = 64usize;
    let dx = lx / nx as f64;
    let amp = 1e-5_f64;
    let mut h = Vec::with_capacity(nx);
    for ix in 0..nx {
        let x = ix as f64 * dx;
        h.push(amp * (km.value() * x).cos());
    }
    let mut f = field(h, nx, 1, dx, dx);
    let start = f.heights().to_vec();
    let dt = 2.0_f64;
    let steps = 2000usize;
    let total_time = dt * steps as f64;
    evolve(&mut f, &m, dt, steps);
    let end = f.heights();

    let c0 = mode_coeff(&start, n_mode);
    let c1 = mode_coeff(end, n_mode);
    let a0 = c0.0.hypot(c0.1);
    let a1 = c1.0.hypot(c1.1);
    let amp_ratio = a1 / a0;
    assert!(
        (amp_ratio - 1.0).abs() < 2e-3,
        "marginal mode amplitude changed by {:.3e}",
        amp_ratio - 1.0
    );
    let phase0 = c0.1.atan2(c0.0);
    let phase1 = c1.1.atan2(c1.0);
    let mut dphi = phase1 - phase0;
    while dphi > std::f64::consts::PI {
        dphi -= TAU;
    }
    while dphi < -std::f64::consts::PI {
        dphi += TAU;
    }
    let measured_speed = -dphi / (km.value() * total_time);
    assert!(
        (measured_speed - predicted).abs() / predicted < 1e-3,
        "measured speed {measured_speed:.9e} analytic {predicted:.9e}"
    );

    // Shape preservation: no significant power in other modes (quadratic
    // nonlinearity of the Bagnold flux generates 2k at O(α_r k A)² relative).
    for other in [1usize, 2, 4, 16, 24] {
        let other_amp = coeff_abs(end, other);
        assert!(
            other_amp < amp * 5e-5,
            "unexpected harmonic mode {other}: {other_amp:.3e}"
        );
    }

    // Migration relation C = Δq / (ρ_b Δh) from the public Bagnold flux at
    // crest and trough of the wave (where the slope response vanishes).
    let k = km.value();
    let u_crest = m.wind_u_star.value() * (1.0 + m.relief_response.into_scalar() * k * amp);
    let u_trough = m.wind_u_star.value() * (1.0 - m.relief_response.into_scalar() * k * amp);
    let q_crest = echo_geo::aeolian::bagnold_flux(Velocity::new(u_crest), &m.bagnold)
        .unwrap()
        .value();
    let q_trough = echo_geo::aeolian::bagnold_flux(Velocity::new(u_trough), &m.bagnold)
        .unwrap()
        .value();
    let c_qh = (q_crest - q_trough) / (m.bed_density.value() * 2.0 * amp);
    assert!(
        (c_qh - predicted).abs() / predicted < 1e-5,
        "delta q/(rho_b delta h) = {c_qh:.12e}, phase speed {predicted:.12e}"
    );
    assert!(
        (measured_speed - c_qh).abs() / c_qh < 1e-3,
        "measured {measured_speed:.9e} vs delta q/(rho_b delta h) {c_qh:.9e}"
    );
}
