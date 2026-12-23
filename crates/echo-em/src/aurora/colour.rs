//! CIE 1931 colour of emission lines.
//!
//! The colour-matching functions are the official CIE 1931 2-degree table embedded in
//! `echo_core::spectral::cie` (CIE 018:2019 Table 6; provenance in `data/color/cie/README.md`).
//!
//! Terms: PH-21-015, PH-18-028

use echo_core::spectral::cie::cie1931_2deg;
use echo_core::units::Length;

/// Colour-matching functions `[x-bar, y-bar, z-bar]` at `lambda_nm` (nm), linearly interpolated in the table.
///
/// Terms: PH-21-015
pub fn cmf(lambda_nm: f64) -> [f64; 3] {
    cie1931_2deg().eval(Length::new(lambda_nm * 1.0e-9))
}

/// Tristimulus `(X, Y, Z)` of a set of monochromatic lines `(wavelength nm, power)`.
///
/// Terms: PH-21-015
pub fn tristimulus(lines: &[(f64, f64)]) -> [f64; 3] {
    lines.iter().fold([0.0; 3], |acc, &(l, p)| {
        let c = cmf(l);
        [acc[0] + p * c[0], acc[1] + p * c[1], acc[2] + p * c[2]]
    })
}

/// Chromaticity `(x, y)` from tristimulus values.
///
/// Terms: PH-21-015
pub fn chromaticity(xyz: [f64; 3]) -> (f64, f64) {
    let s = xyz[0] + xyz[1] + xyz[2];
    (xyz[0] / s, xyz[1] / s)
}
