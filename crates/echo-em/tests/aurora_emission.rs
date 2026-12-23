//! Excitation, radiative decay, quenching and the light along a line of sight (PH-21-015, PH-18-028).
//!
//! Lifetimes, excitation fractions and quenching coefficients are test inputs, not verified data.
//! The O 630.0 nm lifetime of 110 s is the value named in the task; it is an input here.

use echo_core::units::{Length, Time};
use echo_em::aurora::AtmosphereSample;
use echo_em::aurora::emission::{
    EmissionLine, HC, column_emission_photons, photon_radiance_to_watts,
    rayleigh_column_to_radiance_r, zenith_radiance_photons,
};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::ionization::RateCoefficient;

fn sample(o2: f64, n2: f64) -> AtmosphereSample {
    AtmosphereSample {
        o: NumberDensity::new(1.0e17),
        n2: NumberDensity::new(n2),
        o2: NumberDensity::new(o2),
    }
}

fn red_line(k_o2: f64) -> EmissionLine {
    EmissionLine {
        wavelength: Length::new(630.0e-9),
        lifetime: Time::new(110.0),
        excitation_fraction: 0.01,
        quench_o2: RateCoefficient::new(k_o2),
        quench_n2: RateCoefficient::new(0.0),
        branch: 1.0,
    }
}

/// Without quenching the emission rate equals the excitation rate (`A N = P` in steady state).
///
/// Terms: PH-21-015
#[test]
fn without_quenching_emission_equals_excitation() {
    let line = red_line(0.0);
    let q = 3.0e-6; // deposition power, W m^-3 (test value)
    let eps = line.volume_emission_rate(q, &sample(2.0e17, 1.0e18));
    let production = q * line.excitation_fraction / line.photon_energy();
    assert!(
        (eps - production).abs() / production < 1e-12,
        "emission {eps} vs excitation {production}"
    );
}

/// Long-lived red line: quenching at low altitude (high O2) suppresses it, so it emits only where
/// the quenching is weak. The ratio emission/excitation rises with height.
///
/// Terms: PH-21-015
#[test]
fn long_lived_red_line_emits_only_at_high_altitude() {
    // Quenching coefficient: test input 1e-17 m^3 s^-1.
    let line = red_line(1.0e-17);
    let low = line.volume_emission_rate(1.0, &sample(2.0e17, 1.0e18));
    let high = line.volume_emission_rate(1.0, &sample(4.0e15, 2.0e16));
    let prod = 1.0 * line.excitation_fraction / line.photon_energy();
    assert!(low / prod < 0.01, "low-altitude ratio {}", low / prod);
    assert!(high / prod > 0.1, "high-altitude ratio {}", high / prod);
    // The closed form: A / (A + Q) with A = 1/110 s^-1.
    let a = 1.0 / 110.0;
    let q_low = 1.0e-17 * 2.0e17;
    assert!((low / prod - a / (a + q_low)).abs() < 1e-12);
}

/// Radiance of a uniform slab of emission `eps` and thickness `d` seen from below is
/// `eps d / (4 pi)` photons m^-2 s^-1 sr^-1, and its column (4 pi) is `eps d`.
///
/// Terms: PH-18-028
#[test]
fn uniform_slab_radiance_matches_the_analytic_value() {
    let eps = 2.5e9; // photons m^-3 s^-1 (test value)
    let d = 20.0e3;
    let n = 400usize;
    let dh = d / n as f64;
    let profile: Vec<(Length, f64)> = (0..n)
        .map(|i| (Length::new((i as f64 + 0.5) * dh), eps))
        .collect();
    let radiance = zenith_radiance_photons(&profile, dh);
    let expect = eps * d / (4.0 * std::f64::consts::PI);
    assert!(
        (radiance - expect).abs() / expect < 1e-12,
        "radiance {radiance} vs {expect}"
    );
    let column = column_emission_photons(&profile, dh);
    assert!((column - eps * d).abs() / (eps * d) < 1e-12);
}

/// Exponential emission profile: the midpoint-rule column converges with order 2 in the height step,
/// to the analytic `eps0 H (1 - exp(-L/H))`.
///
/// Terms: PH-18-028
#[test]
fn column_emission_converges_to_the_analytic_exponential() {
    let eps0: f64 = 1.0e9;
    let hs: f64 = 30.0e3;
    let l: f64 = 200.0e3;
    let exact = eps0 * hs * (1.0 - (-l / hs).exp());
    let mut errs = Vec::new();
    for n in [100usize, 200, 400] {
        let dh = l / n as f64;
        let profile: Vec<(Length, f64)> = (0..n)
            .map(|i| {
                let h = (i as f64 + 0.5) * dh;
                (Length::new(h), eps0 * (-h / hs).exp())
            })
            .collect();
        errs.push((column_emission_photons(&profile, dh) - exact).abs() / exact);
    }
    let ratio = errs[0] / errs[1];
    assert!(
        (3.5..4.5).contains(&ratio),
        "order ratio {ratio} for {errs:?}"
    );
}

/// Rayleigh: 1 R is `1e10` photons m^-2 s^-1 integrated over the sphere; per steradian that is
/// `1e10 / (4 pi)`. The radiance in R from a column `C` (photons m^-2 s^-1) is `C / 1e10`.
/// A column of `4 pi` times the radiance `1e10/(4 pi)` is `1e10`, i.e. 1 R.
///
/// Terms: PH-18-028
#[test]
fn rayleigh_definition_is_consistent_with_the_radiance_per_steradian() {
    let column = 1.0e10;
    assert!((rayleigh_column_to_radiance_r(column) - 1.0).abs() < 1e-15);
    let per_sr = column / (4.0 * std::f64::consts::PI);
    let in_r = per_sr / (1.0e10 / (4.0 * std::f64::consts::PI));
    assert!((in_r - 1.0).abs() < 1e-15);
    // Radiance in W m^-2 sr^-1 at 557.7 nm for one photon per m^2 s sr.
    let w = photon_radiance_to_watts(1.0, Length::new(557.7e-9));
    assert!((w - HC / 557.7e-9).abs() / w < 1e-15);
    // hc = 1239.84 eV nm (standard); photon energy at 557.7 nm is 2.2231 eV.
    let ev = HC / 557.7e-9 / 1.602_176_634e-19;
    assert!((ev - 2.2231).abs() < 1e-3, "photon energy {ev} eV");
}
