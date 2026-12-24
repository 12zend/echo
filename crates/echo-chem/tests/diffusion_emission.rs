//! Colour of the flame emission: the CIE 1931 chromaticity pipeline against the standard
//! illuminant A (a 2856 K Planckian), the position of soot emission relative to the Planckian
//! locus, the CH* band colour (blue), and the sRGB transfer.
//!
//! Reference values (not from a source in this run): the CIE 1931 chromaticity of illuminant A,
//! x = 0.44757, y = 0.40745 (CIE 15, unverified text). The Planckian locus is the set of
//! chromaticities of `planck_spectral_radiance` over temperature.
//!
//! Terms: PH-12-009, PH-12-010

use echo_chem::combustion::diffusion::emission::{
    Band, band_emission, chromaticity, srgb_encode, uv_1960, xyz_of_spectrum, xyz_to_linear_srgb,
};
use echo_chem::combustion::diffusion::radiation::planck_spectral_radiance;
use echo_core::units::{Dimensionless, Length, SpectralRadiance, Temperature};

use echo_chem::combustion::diffusion::soot::rayleigh_absorption_coefficient;

/// Spectrum points at 1 nm from 360 to 830 nm, with the value `f(λ_nm)`.
fn spectrum_points(f: impl Fn(f64) -> f64) -> Vec<(Length, f64)> {
    (360..=830)
        .map(|nm| {
            let nm = nm as f64;
            (Length::new(nm * 1e-9), f(nm))
        })
        .collect()
}

fn planck_xyz(t: f64) -> [f64; 3] {
    let points = spectrum_points(|nm| {
        planck_spectral_radiance(Length::new(nm * 1e-9), Temperature::new(t))
            .expect("valid")
            .value()
    });
    xyz_of_spectrum(&points).expect("valid")
}

/// The Planckian chromaticity at 2856 K matches the CIE illuminant A within 0.003.
#[test]
fn planck_2856_k_matches_illuminant_a() {
    let (x, y) = chromaticity(planck_xyz(2856.0));
    assert!((x - 0.44757).abs() < 0.003, "x = {x}");
    assert!((y - 0.40745).abs() < 0.003, "y = {y}");
}

/// Soot emission (κ ∝ 1/λ times the Planck spectrum) at 1500 K is yellow-orange, and its
/// chromaticity lies near the Planckian locus of 1000–3000 K.
#[test]
fn soot_emission_at_1500_k_is_yellow_and_near_the_locus() {
    let t = 1500.0;
    // Soot is defined in 380–780 nm (the Chang fit range); the emission is zero outside it.
    let points = spectrum_points(|nm| {
        if !(380.0..=780.0).contains(&nm) {
            return 0.0;
        }
        let lambda = Length::new(nm * 1e-9);
        let kappa = rayleigh_absorption_coefficient(Dimensionless::new(1e-6), lambda)
            .expect("valid")
            .value();
        let ib = planck_spectral_radiance(lambda, Temperature::new(t))
            .expect("valid")
            .value();
        kappa * ib
    });
    let xyz = xyz_of_spectrum(&points).expect("valid");
    let (x, y) = chromaticity(xyz);
    assert!(x > y && x > 0.45, "not yellow-orange: x = {x}, y = {y}");

    // Distance to the Planckian locus in CIE 1960 uv, over 1000–3000 K.
    let (u, v) = uv_1960(xyz);
    let mut best = f64::INFINITY;
    let mut tk = 1000.0;
    while tk <= 3000.0 {
        let (ul, vl) = uv_1960(planck_xyz(tk));
        let d = ((u - ul).powi(2) + (v - vl).powi(2)).sqrt();
        best = best.min(d);
        tk += 20.0;
    }
    // Measured in this run: 0.0009 (nearest at about 1640 K). The threshold is about 3x that.
    assert!(best < 0.003, "distance to the locus {best}");
}

/// A CH* band at 431 nm is blue: its Z exceeds its X (and Y is small).
#[test]
fn ch_band_at_431_nm_is_blue() {
    let band = Band {
        centre: Length::new(431e-9),
        sigma: Length::new(1.5e-9),
        strength: SpectralRadiance::new(1.0),
    };
    let points = spectrum_points(|nm| {
        band_emission(&band, Length::new(nm * 1e-9))
            .expect("valid")
            .value()
    });
    let [x, y, z] = xyz_of_spectrum(&points).expect("valid");
    assert!(z > 2.0 * x, "not blue: X = {x}, Y = {y}, Z = {z}");
}

/// The band profile integrates to the strength (per metre normalisation): `∫ j dλ = S`.
#[test]
fn band_profile_integrates_to_its_strength() {
    let band = Band {
        centre: Length::new(516e-9),
        sigma: Length::new(2.0e-9),
        strength: SpectralRadiance::new(3.0),
    };
    let mut sum = 0.0;
    let (lo, hi, n) = (400.0_f64, 630.0_f64, 23000usize);
    let h = (hi - lo) / n as f64;
    for i in 0..=n {
        let nm = lo + i as f64 * h;
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        sum += w
            * band_emission(&band, Length::new(nm * 1e-9))
                .expect("valid")
                .value()
            * 1e-9
            * h;
    }
    assert!((sum - 3.0).abs() / 3.0 < 1e-6, "integral {sum}");
}

/// The sRGB transfer function maps 0 to 0 and 1 to 1, is clipped outside, and the linear
/// matrix maps the D65 white (X, Y, Z) ≈ (0.9505, 1, 1.089) to about (1, 1, 1).
#[test]
fn srgb_transfer_and_white_point() {
    assert_eq!(srgb_encode(0.0), 0.0);
    assert!((srgb_encode(1.0) - 1.0).abs() < 1e-12);
    assert!((srgb_encode(2.0) - 1.0).abs() < 1e-12);
    let rgb = xyz_to_linear_srgb([0.950_47, 1.0, 1.088_83]);
    for c in rgb {
        assert!((c - 1.0).abs() < 2e-4, "white maps to {rgb:?}");
    }
}
