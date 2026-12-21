//! Acceptance tests for `echo_core::spectral` (T-0006).
//!
//! Terms: PH-08-038, PH-16-013

use echo_core::rng::Rng;
use echo_core::spectral::{
    SampledWavelengths, Spectrum, cie1931_2deg, spectrum_to_xyz, spectrum_to_xyz_normalized,
};
use echo_core::units::Length;

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

/// Column sums of the CIE 1931 2° colour-matching functions over 360–830 nm at
/// 1 nm, as published in the CIE dataset metadata (`datatableInfo.validations`,
/// `sumOfColumns`) for DOI 10.25039/CIE.DS.xvudnb9b (CIE 018:2019 Table 6).
const CIE_SUM_X: f64 = 106.865_469_489_595;
const CIE_SUM_Y: f64 = 106.856_917_101_171_9;
const CIE_SUM_Z: f64 = 106.892_251_278_636;

#[test]
fn cmf_table_matches_published_grid() {
    let cmf = cie1931_2deg();
    let nms = cmf.wavelengths_nm();
    assert_eq!(nms.len(), 471);
    assert_eq!(nms[0], 360.0);
    assert_eq!(nms[470], 830.0);
    for w in nms.windows(2) {
        assert!((w[1] - w[0] - 1.0).abs() < 1e-12, "grid must be 1 nm");
    }
    // Row 120 of the published CSV: 479 nm, 0.1042979, 0.1334528, 0.8566193.
    let [x, y, z] = cmf.eval(nm(479.0));
    assert!((x - 0.104_297_9).abs() < 1e-12);
    assert!((y - 0.133_452_8).abs() < 1e-12);
    assert!((z - 0.856_619_3).abs() < 1e-12);
}

#[test]
fn cmf_is_zero_outside_range() {
    let cmf = cie1931_2deg();
    assert_eq!(cmf.eval(nm(359.0)), [0.0; 3]);
    assert_eq!(cmf.eval(nm(831.0)), [0.0; 3]);
}

#[test]
fn equal_energy_xyz_matches_published_sums() {
    // Acceptance (1): equal-energy spectrum (value 1 on 360–830 nm).
    let eq = Spectrum::new(&[(nm(360.0), 1.0), (nm(830.0), 1.0)]).unwrap();
    let [x, y, z] = spectrum_to_xyz(&eq);
    for (got, want) in [(x, CIE_SUM_X), (y, CIE_SUM_Y), (z, CIE_SUM_Z)] {
        let rel = ((got - want) / want).abs();
        assert!(rel < 1e-4, "got {got}, want {want}, rel {rel}");
    }
    // Equal energy is the white point E: x = y = 1/3.
    let sum = x + y + z;
    assert!((x / sum - 1.0 / 3.0).abs() < 1e-4);
    assert!((y / sum - 1.0 / 3.0).abs() < 1e-4);
}

#[test]
fn normalized_xyz_has_y_100() {
    let eq = Spectrum::new(&[(nm(360.0), 2.5), (nm(830.0), 2.5)]).unwrap();
    let [x, y, z] = spectrum_to_xyz_normalized(&eq);
    assert!((y - 100.0).abs() < 1e-12);
    assert!((x - CIE_SUM_X * 100.0 / CIE_SUM_Y).abs() < 1e-9);
    assert!((z - CIE_SUM_Z * 100.0 / CIE_SUM_Y).abs() < 1e-9);
    let black = Spectrum::new(&[(nm(400.0), 0.0), (nm(700.0), 0.0)]).unwrap();
    assert_eq!(spectrum_to_xyz_normalized(&black), [0.0; 3]);
}

#[test]
fn hero_wavelengths_follow_the_rotation_rule() {
    let w = SampledWavelengths::<4>::sample_hero(0.25);
    let nms = w.nm();
    // λ0 = 360 + 0.25 * 470 = 477.5; spacing 117.5 with wrap-around at 830.
    assert!((nms[0] - 477.5).abs() < 1e-9);
    assert!((nms[1] - 595.0).abs() < 1e-9);
    assert!((nms[2] - 712.5).abs() < 1e-9);
    // 117.5 + 3 * 117.5 = 470 wraps to 0, so the fourth wavelength is 360 nm.
    assert!((nms[3] - 360.0).abs() < 1e-9);
    for &l in &nms {
        assert!((360.0..830.0).contains(&l), "{l} out of range");
    }
    assert!((w.pdf_per_nm() - 1.0 / 470.0).abs() < 1e-15);
    assert!((w.wavelength(0).value() - 477.5e-9).abs() < 1e-18);
}

#[test]
fn spectrum_interpolates_and_is_zero_outside() {
    let s = Spectrum::new(&[(nm(400.0), 0.0), (nm(500.0), 1.0), (nm(600.0), 0.5)]).unwrap();
    assert_eq!(s.eval(nm(399.0)), 0.0);
    assert_eq!(s.eval(nm(400.0)), 0.0);
    assert!((s.eval(nm(450.0)) - 0.5).abs() < 1e-12);
    assert!((s.eval(nm(550.0)) - 0.75).abs() < 1e-12);
    assert!((s.eval(nm(600.0)) - 0.5).abs() < 1e-12);
    assert_eq!(s.eval(nm(601.0)), 0.0);
}

#[test]
fn spectrum_rejects_bad_control_points() {
    use echo_core::spectral::SpectrumError;
    assert_eq!(Spectrum::new(&[]), Err(SpectrumError::Empty));
    assert_eq!(
        Spectrum::new(&[(nm(500.0), 1.0), (nm(500.0), 1.0)]),
        Err(SpectrumError::NotIncreasing { index: 1 })
    );
    assert_eq!(
        Spectrum::new(&[(nm(500.0), f64::NAN)]),
        Err(SpectrumError::NonFinite { index: 0 })
    );
}

#[test]
fn hero_estimator_is_unbiased() {
    // Acceptance (2): Monte Carlo estimate with hero-wavelength sampling agrees
    // with the deterministic 1 nm integral within 5 standard errors.
    let mountain = Spectrum::new(&[
        (nm(380.0), 0.0),
        (nm(450.0), 0.3),
        (nm(520.0), 1.0),
        (nm(580.0), 0.6),
        (nm(640.0), 0.1),
        (nm(700.0), 0.0),
    ])
    .unwrap();
    let want = spectrum_to_xyz(&mountain);

    let cmf = cie1931_2deg();
    let rng = Rng::new(20_261_221, 0);
    const SAMPLES: u32 = 100_000;
    const N: usize = 4;

    // Per-sample estimate: mean over the N hero wavelengths of f(λ)/pdf(λ).
    let mut sum = [0.0f64; 3];
    let mut sum_sq = [0.0f64; 3];
    for k in 0..SAMPLES {
        let u = rng.uniform_f64(0, k, 0);
        let w = SampledWavelengths::<N>::sample_hero(u);
        let s = mountain.sample(&w);
        let pdf = w.pdf_per_nm();
        let mut est = [0.0f64; 3];
        for i in 0..N {
            let f = s.values()[i];
            let cmf_i = cmf.eval(w.wavelength(i));
            for c in 0..3 {
                est[c] += f * cmf_i[c] / pdf;
            }
        }
        for c in 0..3 {
            let e = est[c] / N as f64;
            sum[c] += e;
            sum_sq[c] += e * e;
        }
    }

    let n = f64::from(SAMPLES);
    for c in 0..3 {
        let mean = sum[c] / n;
        let var = (sum_sq[c] / n - mean * mean) * n / (n - 1.0);
        let stderr = (var / n).sqrt();
        let diff = (mean - want[c]).abs();
        assert!(
            diff < 5.0 * stderr,
            "channel {c}: MC {mean:.6} vs deterministic {:.6}, 5σ = {:.6}",
            want[c],
            5.0 * stderr
        );
    }
}
