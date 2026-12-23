//! CIE 1931 colour of emission lines.
//!
//! The colour matching functions use the multi-lobe Gaussian fit of Wyman, Sloan & Shirley,
//! *Simple Analytic Approximations to the CIE XYZ Color Matching Functions*, JCGT 2(2), 2013.
//! The coefficients were written from memory and are NOT verified against the paper; the
//! tests check the fit against values of the CIE table that are well known (unverified in
//! this session, marked where used).
//!
//! Terms: PH-21-015, PH-18-028

fn lobe(lambda: f64, mu: f64, s1: f64, s2: f64) -> f64 {
    let s = if lambda < mu { s1 } else { s2 };
    let t = (lambda - mu) / s;
    (-0.5 * t * t).exp()
}

/// Fit of the CIE 1931 `x-bar` colour matching function, `lambda` in nm.
///
/// Terms: PH-21-015
pub fn xbar(lambda: f64) -> f64 {
    1.056 * lobe(lambda, 599.8, 37.9, 31.0) + 0.362 * lobe(lambda, 442.0, 16.0, 26.7)
        - 0.065 * lobe(lambda, 501.1, 20.4, 26.2)
}

/// Fit of the CIE 1931 `y-bar` colour matching function, `lambda` in nm.
///
/// Terms: PH-21-015
pub fn ybar(lambda: f64) -> f64 {
    0.821 * lobe(lambda, 568.8, 46.9, 40.5) + 0.286 * lobe(lambda, 530.9, 16.3, 31.1)
}

/// Fit of the CIE 1931 `z-bar` colour matching function, `lambda` in nm.
///
/// Terms: PH-21-015
pub fn zbar(lambda: f64) -> f64 {
    1.217 * lobe(lambda, 437.0, 11.8, 36.0) + 0.681 * lobe(lambda, 459.0, 26.0, 13.8)
}

/// Tristimulus `(X, Y, Z)` of a set of monochromatic lines `(wavelength nm, power)`.
///
/// Terms: PH-21-015
pub fn tristimulus(lines: &[(f64, f64)]) -> [f64; 3] {
    lines.iter().fold([0.0; 3], |acc, &(l, p)| {
        [
            acc[0] + p * xbar(l),
            acc[1] + p * ybar(l),
            acc[2] + p * zbar(l),
        ]
    })
}

/// Chromaticity `(x, y)` from tristimulus values.
///
/// Terms: PH-21-015
pub fn chromaticity(xyz: [f64; 3]) -> (f64, f64) {
    let s = xyz[0] + xyz[1] + xyz[2];
    (xyz[0] / s, xyz[1] / s)
}
