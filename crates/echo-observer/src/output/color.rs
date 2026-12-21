//! Colour conversion for the preview output: CIE XYZ to linear sRGB, and the
//! sRGB transfer function.
//!
//! Sources:
//! - IEC 61966-2-1:1999 (sRGB). Primaries and D65 white point from its
//!   colorimetry section. The transfer function is its Equations 1 and 2
//!   (breakpoints 0.0031308 and 0.04045).
//! - The XYZ→RGB matrix is the inverse of the RGB→XYZ matrix derived from the
//!   standard's primaries and the D65 tristimulus `(0.95047, 1, 1.08883)`
//!   (CIE 1931 2°). Its 7-digit values are written here. The 4-digit matrix in
//!   the standard body does not map that white to (1, 1, 1) within 1e-4 (blue
//!   error about 1.7e-4), so it is not used. `tests/output.rs` re-derives this
//!   matrix from the primaries and checks it to 1e-6.
//!
//! This is the colour step of the non-physical preview develop stage (see
//! [`crate::output`]).
//!
//! Terms: PH-16-013

/// Linear sRGB from CIE XYZ (D65), row-major: `rgb = M · xyz`.
///
/// Source: IEC 61966-2-1:1999 primaries and D65 white, inverted.
///
/// Terms: PH-16-013
pub const XYZ_TO_LINEAR_SRGB: [[f64; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

/// Breakpoint of the sRGB encoding (linear side), IEC 61966-2-1:1999 Eq. 1.
const ENCODE_BREAK: f64 = 0.0031308;
/// Breakpoint of the sRGB decoding (encoded side), IEC 61966-2-1:1999 Eq. 2.
const DECODE_BREAK: f64 = 0.04045;

/// Converts CIE XYZ (D65 relative, as produced by
/// [`echo_core::spectral::spectrum_to_xyz`]) to linear sRGB.
///
/// Terms: PH-16-013
pub fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    XYZ_TO_LINEAR_SRGB.map(|row| row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2])
}

/// sRGB transfer function (linear → encoded), IEC 61966-2-1:1999 Eq. 1.
///
/// The argument is expected in `[0, 1]`; callers clip first. Negative input is
/// passed through the linear branch and is not clipped here.
///
/// Terms: PH-16-013
pub fn srgb_encode(linear: f64) -> f64 {
    if linear <= ENCODE_BREAK {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

/// Inverse sRGB transfer function (encoded → linear), IEC 61966-2-1:1999 Eq. 2.
///
/// Terms: PH-16-013
pub fn srgb_decode(encoded: f64) -> f64 {
    if encoded <= DECODE_BREAK {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}
