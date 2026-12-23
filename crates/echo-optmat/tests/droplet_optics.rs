//! Tests for `echo_optmat::droplet_optics` (rainbows, corona, mixture phase).
//! Terms: PH-08-053, PH-08-055, PH-08-112.
//!
//! Reference values are independent of the code under test:
//! - Geometric rainbow angles are checked against a brute-force scan of the ray
//!   deviation, not against the closed form used in the code.
//! - The corona's first dark ring is the Airy (Fraunhofer) first zero of a
//!   circular aperture, `J_1(x) = 0` at `x = 3.8317` (Born & Wolf, sec. 8.8).
//! - The total scattering is checked by integrating the amplitudes over the sphere,
//!   against the `Q_sca` series.
//! - The refractive index of water is from IAPWS R9-97 (`WaterIor`, data file
//!   `data/optics/liquid/water_r97.toml`).

use std::f64::consts::PI;

use echo_core::units::Length;
use echo_optmat::droplet_optics::geometric::{GeometricError, rainbow, scattering_angle};
use echo_optmat::droplet_optics::phase::{mixture_phase, scattering_cross_section, single_drop};
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::transparent::WaterIor;

/// Water index at 20 C and 998.2 kg m^-3 (IAPWS R9-97).
fn water_index(lambda_nm: f64) -> f64 {
    let ior = WaterIor::load().expect("water R9-97 data");
    ior.refractive_index(
        Length::new(lambda_nm * 1.0e-9),
        echo_core::units::Temperature::new(293.15),
        echo_core::units::Density::new(998.2),
    )
    .expect("in range")
}

/// Brute-force extremum of the scattering angle over incidence in `[0, pi/2]`.
fn scanned_extremum(n: f64, p: u32, want_min: bool) -> (f64, f64) {
    let steps = 200_000;
    let mut best = (
        f64::NAN,
        if want_min {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        },
    );
    for k in 0..=steps {
        let i = (PI / 2.0) * k as f64 / steps as f64;
        let theta = scattering_angle(n, p, i).expect("valid input");
        let better = if want_min {
            theta < best.1
        } else {
            theta > best.1
        };
        if better {
            best = (i, theta);
        }
    }
    best
}

#[test]
fn primary_rainbow_matches_brute_force_minimum() {
    for n in [1.331, 1.333, 1.344] {
        let closed = rainbow(n, 1).unwrap();
        let (i_scan, theta_scan) = scanned_extremum(n, 1, true);
        assert!(
            (closed.scattering_angle - theta_scan).abs() < 1e-6,
            "n={n}: closed {} rad, scan {} rad",
            closed.scattering_angle,
            theta_scan
        );
        assert!((closed.incidence - i_scan).abs() < 1e-4, "n={n} incidence");
    }
}

#[test]
fn secondary_rainbow_matches_brute_force_maximum() {
    for n in [1.331, 1.333, 1.344] {
        let closed = rainbow(n, 2).unwrap();
        let (_, theta_scan) = scanned_extremum(n, 2, false);
        assert!(
            (closed.scattering_angle - theta_scan).abs() < 1e-6,
            "n={n}: closed {} rad, scan {} rad",
            closed.scattering_angle,
            theta_scan
        );
    }
}

#[test]
fn rainbow_colors_red_outside_violet_with_water_index() {
    // Antisolar angles 180 deg - Theta. Reference values are from the card PH-08-053
    // (primary: red 42.3 deg, violet 40.6 deg). Not yet checked against a primary
    // source, so the tolerance is loose (0.3 deg) and the values are "unverified".
    let n_red = water_index(656.0);
    let n_violet = water_index(400.0);
    let antisolar_red = 180.0 - rainbow(n_red, 1).unwrap().scattering_angle.to_degrees();
    let antisolar_violet = 180.0 - rainbow(n_violet, 1).unwrap().scattering_angle.to_degrees();
    assert!((antisolar_red - 42.3).abs() < 0.3, "red {antisolar_red}");
    assert!(
        (antisolar_violet - 40.6).abs() < 0.3,
        "violet {antisolar_violet}"
    );
    assert!(
        antisolar_violet < antisolar_red,
        "violet must be inside red"
    );
}

#[test]
fn alexander_dark_band_lies_between_the_two_rainbows() {
    let n = water_index(589.0);
    let primary = rainbow(n, 1).unwrap().scattering_angle;
    let secondary = rainbow(n, 2).unwrap().scattering_angle;
    // Geometric rays of the primary never go below its minimum, and those of the
    // secondary never go above its maximum, so the band between is dark.
    let (_, primary_min) = scanned_extremum(n, 1, true);
    let (_, secondary_max) = scanned_extremum(n, 2, false);
    assert!(secondary < primary);
    assert!(primary_min >= primary - 1e-6 && secondary_max <= secondary + 1e-6);
    // Antisolar angles: primary about 42.0 deg, secondary about 51 deg (card PH-08-053
    // L3, unverified against its source), so the dark band is about 9 deg wide.
    let secondary_antisolar = 180.0 - secondary.to_degrees();
    assert!(
        (secondary_antisolar - 51.0).abs() < 0.3,
        "secondary antisolar {secondary_antisolar} deg"
    );
    let band_deg = (primary - secondary).to_degrees();
    assert!((8.5..=9.5).contains(&band_deg), "band width {band_deg} deg");
}

#[test]
fn no_rainbow_when_index_is_too_large() {
    assert_eq!(rainbow(2.5, 1), Err(GeometricError::NoRainbow));
    assert!(rainbow(1.333, 1).is_ok());
}

/// Index of the largest value.
fn peak_index(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}

/// Angle (deg) of the largest Mie intensity of a drop of radius `radius_um` near the
/// primary rainbow, found on a coarse grid and then on a fine grid around it, and the
/// absolute degree of linear polarization there.
fn mie_primary_peak(radius_um: f64, lambda: Length<f64>) -> (f64, f64) {
    let particle = ComplexIor::new(1.333, 0.0);
    let geometric = rainbow(1.333, 1).unwrap().scattering_angle.to_degrees();
    let grid = |lo: f64, hi: f64, n: usize| -> Vec<f64> {
        (0..=n)
            .map(|k| lo + (hi - lo) * k as f64 / n as f64)
            .collect()
    };
    let radius = Length::new(radius_um * 1.0e-6);
    let run = |degs: &[f64]| {
        let thetas: Vec<f64> = degs.iter().map(|d| d.to_radians()).collect();
        single_drop(radius, lambda, particle, 1.0, &thetas).unwrap()
    };
    let coarse = grid(geometric - 1.5, geometric + 3.0, 900);
    let drops = run(&coarse);
    let c = coarse[peak_index(
        &drops
            .iter()
            .map(|d| d.differential.value())
            .collect::<Vec<_>>(),
    )];
    let fine = grid(c - 0.02, c + 0.02, 160);
    let drops = run(&fine);
    let i = peak_index(
        &drops
            .iter()
            .map(|d| d.differential.value())
            .collect::<Vec<_>>(),
    );
    (fine[i], drops[i].polarization.abs())
}

#[test]
fn large_drop_primary_peak_converges_to_the_geometric_rainbow() {
    // The finite-size (Airy) shift of the peak scales as x^(-2/3), x = 2 pi a / lambda.
    // The Mie intensity has supernumerary ripples, so the fitted exponent is only
    // indicative: the test checks the scaling band and the overall slope.
    let lambda = Length::new(0.5e-6);
    let geometric = rainbow(1.333, 1).unwrap().scattering_angle;
    let mut log_x = Vec::new();
    let mut log_shift = Vec::new();
    for a in [25.0_f64, 50.0, 100.0, 200.0, 400.0] {
        let x = 2.0 * PI * a * 1.0e-6 / lambda.value();
        let (peak_deg, polarization) = mie_primary_peak(a, lambda);
        let shift = peak_deg.to_radians() - geometric;
        // Measured shift * x^(2/3) is 1.2 to 2.0 rad. A wrong power of x drifts out of this band.
        let scaled = shift * x.powf(2.0 / 3.0);
        assert!(
            (1.0..=2.5).contains(&scaled),
            "a={a} um: shift {shift} rad, shift * x^(2/3) = {scaled}"
        );
        // Measured 0.92 to 0.96; the card's ~0.96 is unverified.
        assert!(
            (0.85..=1.0).contains(&polarization),
            "a={a} um: polarization {polarization} at the peak"
        );
        log_x.push(x.ln());
        log_shift.push(shift.abs().ln());
    }
    let n = log_x.len();
    let slope = (log_shift[n - 1] - log_shift[0]) / (log_x[n - 1] - log_x[0]);
    assert!(
        (-0.85..=-0.55).contains(&slope),
        "slope of ln|shift| vs ln x = {slope}, expected about -2/3"
    );
}

#[test]
fn corona_first_dark_ring_matches_airy_zero_and_scales_with_radius() {
    // Fraunhofer first zero of a circular drop: theta_1 = 3.8317 / x, x = 2 pi a / lambda.
    let lambda = Length::new(0.5e-6);
    let particle = ComplexIor::new(1.333, 0.0);
    let first_min_deg = |radius_um: f64| -> (f64, f64) {
        let x = 2.0 * PI * radius_um * 1.0e-6 / lambda.value();
        let n_steps = 1200;
        let thetas: Vec<f64> = (0..n_steps)
            .map(|k| (0.05 + 0.0015 * k as f64).to_radians())
            .collect();
        let drops = single_drop(
            Length::new(radius_um * 1.0e-6),
            lambda,
            particle,
            1.0,
            &thetas,
        )
        .unwrap();
        let v: Vec<f64> = drops.iter().map(|d| d.differential.value()).collect();
        // first local minimum after the forward peak
        let mut i = 1;
        while i + 1 < v.len() && !(v[i] < v[i - 1] && v[i] <= v[i + 1]) {
            i += 1;
        }
        let airy = (3.8317 / x).to_degrees();
        (thetas[i].to_degrees(), airy)
    };
    let (meas50, airy50) = first_min_deg(50.0);
    let (meas100, _) = first_min_deg(100.0);
    assert!(
        (meas50 - airy50).abs() / airy50 < 0.03,
        "a=50um: measured {meas50} deg, Airy {airy50} deg"
    );
    // Ring angle is inversely proportional to the radius.
    let ratio = meas50 / meas100;
    assert!((ratio - 2.0).abs() < 0.06, "ratio {ratio}");
}

#[test]
fn scattering_cross_section_matches_amplitude_integral() {
    // Independent check: integrate dC/dOmega over the sphere numerically (Simpson in
    // theta, with the 2 pi sin theta weight) and compare with C_sca = Q_sca pi a^2.
    let lambda = Length::new(0.5e-6);
    for (radius_um, k_im) in [(2.0, 0.0), (2.0, 0.01)] {
        let radius = Length::new(radius_um * 1.0e-6);
        let particle = ComplexIor::new(1.333, k_im);
        let steps = 4000; // even
        let thetas: Vec<f64> = (0..=steps).map(|k| PI * k as f64 / steps as f64).collect();
        let drops = single_drop(radius, lambda, particle, 1.0, &thetas).unwrap();
        let f: Vec<f64> = drops
            .iter()
            .zip(thetas.iter())
            .map(|(d, &t)| d.differential.value() * 2.0 * PI * t.sin())
            .collect();
        let h = PI / steps as f64;
        let mut s = f[0] + f[steps];
        for (k, v) in f.iter().enumerate().take(steps).skip(1) {
            s += if k % 2 == 1 { 4.0 * v } else { 2.0 * v };
        }
        let integral = s * h / 3.0;
        let csca = scattering_cross_section(radius, lambda, particle, 1.0)
            .unwrap()
            .value();
        let rel = (integral - csca).abs() / csca;
        assert!(
            rel < 1e-4,
            "k={k_im}: integral {integral:e}, C_sca {csca:e}, rel {rel:e}"
        );
    }
}

#[test]
fn mixture_total_scattering_is_the_weighted_sum() {
    let lambda = Length::new(0.5e-6);
    let particle = ComplexIor::new(1.333, 0.0);
    let samples = [
        (Length::new(1.0e-6), 0.3),
        (Length::new(3.0e-6), 0.5),
        (Length::new(8.0e-6), 0.2),
    ];
    let thetas = [0.5, 1.5, 2.5];
    let mix = mixture_phase(&samples, lambda, particle, 1.0, &thetas).unwrap();
    let expected: f64 = samples
        .iter()
        .map(|&(r, w)| {
            w * scattering_cross_section(r, lambda, particle, 1.0)
                .unwrap()
                .value()
        })
        .sum();
    assert!((mix.sca_cross_section.value() - expected).abs() <= 1e-12 * expected);
    // Single-bin mixture equals the single drop.
    let one = mixture_phase(&[(samples[1].0, 1.0)], lambda, particle, 1.0, &thetas).unwrap();
    let drop = single_drop(samples[1].0, lambda, particle, 1.0, &thetas).unwrap();
    for (a, b) in one.differential.iter().zip(drop.iter()) {
        assert!((a.value() - b.differential.value()).abs() <= 1e-12 * a.value().abs());
    }
}
