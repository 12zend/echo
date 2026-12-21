//! Spectrum to CIE 1931 XYZ tristimulus values.
//!
//! The integral is the 1 nm grid sum of the CIE 1931 2° colour-matching
//! functions over 360–830 nm, `X = Σ S(λ) x̄(λ) Δλ` with `Δλ = 1 nm`.
//!
//! Terms: PH-16-013

use super::cie::cie1931_2deg;
use super::spectrum::Spectrum;

/// Raw CIE XYZ integral `[X, Y, Z]` of `spectrum` on the 1 nm grid.
///
/// No normalisation constant is applied (CIE 15 convention before `k`): for an
/// equal-energy spectrum of value 1 the result is the sum of the colour-matching
/// functions, `[106.8655, 106.8569, 106.8923]`.
///
/// Terms: PH-16-013
pub fn spectrum_to_xyz(spectrum: &Spectrum) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for (nm, cmf) in cie1931_2deg().rows() {
        let s = spectrum.eval_nm(nm);
        for (acc, c) in xyz.iter_mut().zip(cmf) {
            *acc += s * c;
        }
    }
    xyz
}

/// XYZ of `spectrum` scaled so that `Y = 100`.
///
/// Only the overall scale is changed; chromaticity `(x, y)` is unchanged. A
/// spectrum with `Y = 0` returns `[0, 0, 0]`. This is not a white-relative
/// (object colour) normalisation, which needs a reference illuminant.
///
/// Terms: PH-16-013
pub fn spectrum_to_xyz_normalized(spectrum: &Spectrum) -> [f64; 3] {
    let [x, y, z] = spectrum_to_xyz(spectrum);
    if y == 0.0 {
        return [0.0; 3];
    }
    let k = 100.0 / y;
    [x * k, 100.0, z * k]
}
