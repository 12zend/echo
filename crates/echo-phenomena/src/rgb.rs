//! Linear sRGB to spectra. The basis is `data/color/srgb_basis/srgb_basis_5nm.csv` (made by
//! `make_basis.py` there): three reflectances with sum 1 whose colours under CIE D65 are the sRGB
//! primaries. A triple in `[0, 1]³` therefore maps linearly to a reflectance in `[0, 1]` that has
//! exactly that colour under D65.
//!
//! An RGB triple does not determine a spectrum. The result is the smoothest member of a family,
//! not a measurement.
//!
//! Terms: PH-08-085, PH-16-013

use std::sync::OnceLock;

use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, Spectrum};
use echo_core::units::Length;

const BASIS_CSV: &str = include_str!("../../../data/color/srgb_basis/srgb_basis_5nm.csv");
/// CIE standard illuminant D65, 1 nm, relative (CIE DS, see the README beside the file).
const D65_CSV: &str = include_str!("../../../data/color/srgb_basis/CIE_std_illum_D65.csv");

fn basis() -> &'static Vec<[f64; 3]> {
    static TABLE: OnceLock<Vec<[f64; 3]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        BASIS_CSV
            .lines()
            .map(|line| {
                let mut v = line
                    .split(',')
                    .map(|x| x.trim().parse::<f64>().expect("basis table is numeric"));
                v.next();
                std::array::from_fn(|_| v.next().expect("basis table has four columns"))
            })
            .collect()
    })
}

/// The three basis reflectances at `lambda` (their sum is 1).
///
/// Terms: PH-16-013
pub fn basis_at(lambda: Length) -> [f64; 3] {
    let t = basis();
    let x = ((lambda.value() * 1e9 - 360.0) / 5.0).clamp(0.0, (t.len() - 1) as f64);
    let i = (x as usize).min(t.len() - 2);
    let f = x - i as f64;
    std::array::from_fn(|k| t[i][k] * (1.0 - f) + t[i + 1][k] * f)
}

/// Reflectance of the linear sRGB colour `rgb` at the wavelength whose basis values are `b`.
///
/// Terms: PH-16-013
pub fn mix(rgb: [f64; 3], b: [f64; 3]) -> f64 {
    rgb[0] * b[0] + rgb[1] * b[1] + rgb[2] * b[2]
}

/// Reflectance spectrum of a linear sRGB colour, clamped to `[0, 1]`.
///
/// Terms: PH-16-013
pub fn reflectance(rgb: [f64; 3]) -> Spectrum {
    let rgb = rgb.map(|v| v.clamp(0.0, 1.0));
    sampled(|l| mix(rgb, basis_at(l)))
}

/// A spectrum from a function, on a 5 nm grid of the sampled range.
pub fn sampled(f: impl Fn(Length) -> f64) -> Spectrum {
    let points: Vec<(Length, f64)> = (0..=((LAMBDA_MAX_NM - LAMBDA_MIN_NM) / 5.0) as usize)
        .map(|i| {
            let l = Length::new((LAMBDA_MIN_NM + 5.0 * i as f64) * 1e-9);
            (l, f(l))
        })
        .collect();
    Spectrum::new(&points).expect("ascending finite grid")
}

/// Relative power of CIE D65 (100 at 560 nm).
///
/// Terms: PH-16-013
pub fn d65(lambda: Length) -> f64 {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    let t = TABLE.get_or_init(|| {
        D65_CSV
            .lines()
            .filter_map(|l| l.split(',').nth(1)?.trim().parse().ok())
            .collect()
    });
    let x = (lambda.value() * 1e9 - 300.0).clamp(0.0, (t.len() - 1) as f64);
    let i = (x as usize).min(t.len() - 2);
    let f = x - i as f64;
    t[i] * (1.0 - f) + t[i + 1] * f
}
