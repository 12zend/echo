//! Tests of the photobleaching and Kubelka–Munk models (PH-27-018).
//!
//! Expected values come from analytic integrals (a Gaussian band), the closed-form
//! first-order solution checked against an independent RK4, photon-energy constants,
//! and hand-computed Kubelka–Munk values.

use echo_core::units::{Dimensionless, Length, Time};
use echo_everyday::ageing::fading::{
    SpectralSamples, absorption_coefficient, half_time, kubelka_munk_k_over_s,
    kubelka_munk_reflectance, optical_input, photobleaching_rate, photon_energy, photon_irradiance,
    remaining_fraction, simpson,
};
use echo_everyday::ageing::units::{
    Concentration, MolarAbsorptivity, SpectralIrradiance, SpectralPhotonIrradiance,
};

/// Classical RK4 for `dy/dt = f(t, y)` over `[0, t_end]` with `n` steps.
fn rk4(f: impl Fn(f64, f64) -> f64, y0: f64, t_end: f64, n: usize) -> f64 {
    let h = t_end / n as f64;
    let mut y = y0;
    let mut t = 0.0;
    for _ in 0..n {
        let k1 = f(t, y);
        let k2 = f(t + 0.5 * h, y + 0.5 * h * k1);
        let k3 = f(t + 0.5 * h, y + 0.5 * h * k2);
        let k4 = f(t + h, y + h * k3);
        y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        t += h;
    }
    y
}

/// hc/λ at 500 nm. Hand value: 1239.84198 eV nm / 500 nm = 2.479684 eV
/// = 2.479684 × 1.602176634e-19 J = 3.97289e-19 J.
#[test]
fn photon_energy_at_500_nm_matches_hand_value() {
    let e = photon_energy(Length::new(500.0e-9)).unwrap().value();
    let expected = 3.972_89e-19;
    assert!(((e - expected) / expected).abs() < 1e-5, "{e}");
}

/// Energy balance of the photon conversion: N_A photons of energy hc/λ carry the
/// molar energy E_p · N_A · hc/λ, which must equal the energy irradiance E (per m³).
#[test]
fn photon_conversion_conserves_energy() {
    let lambda = Length::new(450.0e-9);
    let e = SpectralIrradiance::new(3.0e3);
    let ep = photon_irradiance(e, lambda).unwrap().value();
    let per_photon = photon_energy(lambda).unwrap().value();
    let back = ep * 6.022_140_76e23 * per_photon;
    assert!(((back - e.value()) / e.value()).abs() < 1e-9, "{back}");
}

/// Composite Simpson on ∫₀¹ eˣ dx = e − 1 must converge at 4th order (error ratio near 16).
#[test]
fn simpson_converges_at_fourth_order_on_an_exponential() {
    let exact = std::f64::consts::E - 1.0;
    let integrate = |n: usize| {
        let h = 1.0 / n as f64;
        let vals: Vec<f64> = (0..=n).map(|i| (i as f64 * h).exp()).collect();
        simpson(Length::new(h), &vals).unwrap()
    };
    let e8 = (integrate(8) - exact).abs();
    let e16 = (integrate(16) - exact).abs();
    let e32 = (integrate(32) - exact).abs();
    let r1 = e8 / e16;
    let r2 = e16 / e32;
    assert!(r1 > 12.0 && r1 < 20.0, "order ratio {r1}");
    assert!(r2 > 12.0 && r2 < 20.0, "order ratio {r2}");
}

/// Gaussian band, analytic integral: ∫ A exp(−(λ−μ)²/(2s²)) dλ = A s √(2π).
/// The truncated Gaussian over ±8s is integrated with 64 intervals (h = s/4); with 16
/// intervals (h = s) the error is about 0.5%, which is why the test uses the finer grid.
#[test]
fn simpson_on_a_gaussian_band_is_accurate() {
    let s = 20.0e-9;
    let mu = 550.0e-9;
    let exact = s * (2.0 * core::f64::consts::PI).sqrt();
    let n = 64;
    let h = 16.0 * s / n as f64;
    let vals: Vec<f64> = (0..=n)
        .map(|i| {
            let l = mu - 8.0 * s + i as f64 * h;
            (-(l - mu).powi(2) / (2.0 * s * s)).exp()
        })
        .collect();
    let got = simpson(Length::new(h), &vals).unwrap();
    assert!(((got - exact) / exact).abs() < 1e-10, "{got} vs {exact}");
}

/// Photobleaching rate from the spectral integral against the analytic Gaussian value
/// k = ln(10) φ ε A s √(2π), with constant φ and ε.
#[test]
fn photobleaching_rate_matches_the_gaussian_integral() {
    let s = 20.0e-9;
    let mu = 550.0e-9;
    let phi_v = 0.5;
    let eps_v = 1.0e4; // m² mol⁻¹
    let a_v = 1.0e-2; // mol m⁻³ s⁻¹ m⁻¹ (peak spectral photon irradiance)
    let n = 64;
    let h = 16.0 * s / n as f64;
    let lambdas: Vec<f64> = (0..=n).map(|i| mu - 8.0 * s + i as f64 * h).collect();
    let phi: Vec<Dimensionless> = lambdas.iter().map(|_| Dimensionless::new(phi_v)).collect();
    let eps: Vec<MolarAbsorptivity> = lambdas
        .iter()
        .map(|_| MolarAbsorptivity::new(eps_v))
        .collect();
    let ep: Vec<SpectralPhotonIrradiance> = lambdas
        .iter()
        .map(|&l| SpectralPhotonIrradiance::new(a_v * (-(l - mu).powi(2) / (2.0 * s * s)).exp()))
        .collect();
    let samples = SpectralSamples {
        step: Length::new(h),
        quantum_yield: &phi,
        absorptivity: &eps,
        photon_irradiance: &ep,
    };
    let k = photobleaching_rate(&samples).unwrap().value();
    let exact =
        std::f64::consts::LN_10 * phi_v * eps_v * a_v * s * (2.0 * std::f64::consts::PI).sqrt();
    assert!(((k - exact) / exact).abs() < 1e-9, "k {k} exact {exact}");
}

/// Thin-layer first-order fading C(t) = C_0 exp(−k t): an independent RK4 of dC/dt = −kC
/// must converge to the closed form at 4th order.
#[test]
fn thin_layer_first_order_solution_matches_rk4() {
    let k: f64 = 2.0e-5; // s⁻¹
    let t_end: f64 = 1.0e5;
    let exact = (-k * t_end).exp();
    let f = |_t: f64, c: f64| -k * c;
    let e1 = (rk4(f, 1.0, t_end, 20) - exact).abs();
    let e2 = (rk4(f, 1.0, t_end, 40) - exact).abs();
    let ratio = e1 / e2;
    assert!(ratio > 12.0 && ratio < 20.0, "order ratio {ratio}");
    let frac = remaining_fraction(echo_core::units::Frequency::new(k), Time::new(t_end)).unwrap();
    assert!(((frac.value() - exact) / exact).abs() < 1e-12);
}

/// At the half time t½ = ln 2 / k the remaining fraction is exactly ½.
#[test]
fn remaining_fraction_is_one_half_at_the_half_time() {
    let rate = echo_core::units::Frequency::new(3.0e-6);
    let t_half = half_time(rate).unwrap();
    let frac = remaining_fraction(rate, t_half).unwrap().value();
    assert!((frac - 0.5).abs() < 1e-12);
}

/// Kubelka–Munk: K/S = 1 gives R_∞ = 2 − √3 (from R² − 4R + 1 = 0).
#[test]
fn kubelka_munk_reflectance_at_unit_k_over_s_is_two_minus_root_three() {
    let r = kubelka_munk_reflectance(Dimensionless::new(1.0))
        .unwrap()
        .value();
    let exact = 2.0 - 3.0_f64.sqrt();
    assert!((r - exact).abs() < 1e-12, "{r}");
}

/// Kubelka–Munk limits: no absorption gives R_∞ = 1, and strong absorption gives R_∞ → 0.
#[test]
fn kubelka_munk_limits() {
    let r0 = kubelka_munk_reflectance(Dimensionless::new(0.0))
        .unwrap()
        .value();
    assert!((r0 - 1.0).abs() < 1e-15);
    let r_big = kubelka_munk_reflectance(Dimensionless::new(1.0e8))
        .unwrap()
        .value();
    assert!(r_big > 0.0 && r_big < 1e-7);
}

/// The inverse relation round-trips: K/S(R_∞(x)) = x.
#[test]
fn kubelka_munk_inverse_round_trip() {
    for x in [0.05, 0.3, 1.0, 4.0] {
        let r = kubelka_munk_reflectance(Dimensionless::new(x)).unwrap();
        let back = kubelka_munk_k_over_s(r).unwrap().value();
        assert!(((back - x) / x).abs() < 1e-9, "x {x} back {back}");
    }
}

/// Beer–Lambert decadic absorption: K = ln(10) ε C. Hand value with ε = 1e4 m²/mol and
/// C = 0.01 mol/m³ is ln(10) × 100 = 230.2585 m⁻¹.
#[test]
fn absorption_coefficient_matches_hand_value() {
    let k = absorption_coefficient(MolarAbsorptivity::new(1.0e4), Concentration::new(0.01))
        .unwrap()
        .value();
    assert!(((k - 230.2585) / 230.2585).abs() < 1e-6, "{k}");
}

/// Optical input: a share of 0.5 halves the absorption coefficient, and the thickness is passed through.
#[test]
fn optical_input_scales_absorption_by_the_share() {
    let full = optical_input(
        Length::new(1.0e-4),
        MolarAbsorptivity::new(1.0e4),
        Concentration::new(0.01),
        Dimensionless::new(1.0),
    )
    .unwrap();
    let half = optical_input(
        Length::new(1.0e-4),
        MolarAbsorptivity::new(1.0e4),
        Concentration::new(0.01),
        Dimensionless::new(0.5),
    )
    .unwrap();
    assert!(((half.absorption.value() / full.absorption.value()) - 0.5).abs() < 1e-12);
    assert_eq!(half.thickness.value(), 1.0e-4);
}

/// Invalid inputs are reported.
#[test]
fn invalid_inputs_return_errors() {
    assert!(photon_energy(Length::new(0.0)).is_err());
    assert!(simpson(Length::new(1.0), &[1.0, 2.0]).is_err());
    assert!(
        optical_input(
            Length::new(1.0e-4),
            MolarAbsorptivity::new(1.0e4),
            Concentration::new(0.01),
            Dimensionless::new(1.5),
        )
        .is_err()
    );
    assert!(kubelka_munk_k_over_s(Dimensionless::new(0.0)).is_err());
}

/// Photobleaching rate is proportional to the irradiance (a linear dose response).
#[test]
fn photobleaching_rate_is_linear_in_irradiance() {
    let phi = [Dimensionless::new(0.3); 3];
    let eps = [MolarAbsorptivity::new(5.0e3); 3];
    let h = Length::new(10.0e-9);
    let ep1 = [SpectralPhotonIrradiance::new(1.0e-3); 3];
    let ep2 = [SpectralPhotonIrradiance::new(2.0e-3); 3];
    let s1 = SpectralSamples {
        step: h,
        quantum_yield: &phi,
        absorptivity: &eps,
        photon_irradiance: &ep1,
    };
    let s2 = SpectralSamples {
        step: h,
        quantum_yield: &phi,
        absorptivity: &eps,
        photon_irradiance: &ep2,
    };
    let k1 = photobleaching_rate(&s1).unwrap().value();
    let k2 = photobleaching_rate(&s2).unwrap().value();
    assert!(((k2 / k1) - 2.0).abs() < 1e-12);
}
