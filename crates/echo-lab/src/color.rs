//! Colour helpers of the labs: linear sRGB from CIE XYZ and a false-colour map.
//!
//! Terms: PH-16-013

use echo_core::spectral::cie1931_2deg;

/// Linear sRGB (D65) from CIE XYZ, IEC 61966-2-1 matrix. Out-of-gamut values stay signed.
pub fn xyz_to_linear_srgb([x, y, z]: [f64; 3]) -> [f64; 3] {
    [
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    ]
}

/// XYZ of the sRGB white point D65 with `Y = 1` (IEC 61966-2-1).
pub const D65_XYZ: [f64; 3] = [0.950_47, 1.0, 1.088_83];

/// White balance as a camera does it: scales the Bradford cone responses so that `white` maps to
/// D65 with `Y = 1`. `white` is the XYZ of a perfect white under the light of the scene.
///
/// Source: Bradford matrix as used by the ICC profile specification (chromaticAdaptationTag).
pub fn white_balance(xyz: [f64; 3], white: [f64; 3]) -> [f64; 3] {
    const M: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const INV: [[f64; 3]; 3] = [
        [0.986_992_9, -0.147_054_3, 0.159_962_7],
        [0.432_305_3, 0.518_360_3, 0.049_291_2],
        [-0.008_528_7, 0.040_042_8, 0.968_486_7],
    ];
    let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
    let (c, from, to) = (mul(&M, xyz), mul(&M, white), mul(&M, D65_XYZ));
    mul(&INV, core::array::from_fn(|i| c[i] * to[i] / from[i]))
}

/// Spectral radiance of a black body in W sr^-1 m^-3 (Planck; CODATA exact constants).
/// 5772 K gives sunlight above the atmosphere, about 2856 K an incandescent lamp.
pub fn planck(nm: f64, kelvin: f64) -> f64 {
    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 2.997_924_58e8;
    const K: f64 = 1.380_649e-23;
    let l = nm * 1e-9;
    2.0 * H * C * C / l.powi(5) / (H * C / (l * K * kelvin)).exp_m1()
}

/// sRGB transfer function (IEC 61966-2-1), input clipped to 0..=1.
pub fn srgb_encode(linear: f64) -> f64 {
    let v = linear.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// CIE 1931 XYZ of a spectral density given by a function of the wavelength in nm, summed on the
/// 1 nm grid of the colour-matching functions (no normalisation constant).
pub fn xyz_of(spectral_density: impl Fn(f64) -> f64) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for (nm, cmf) in cie1931_2deg().rows() {
        let s = spectral_density(nm);
        for (acc, c) in xyz.iter_mut().zip(cmf) {
            *acc += s * c;
        }
    }
    xyz
}

/// Linear sRGB of a surface colour under `lamp` (XYZ on any scale) after white balance; `xyz` is
/// relative to a white of luminance 1. The same transform as [`crate::LabImage::from_xyz_lit`].
pub fn lit_to_linear_srgb(xyz: [f64; 3], lamp: [f64; 3]) -> [f64; 3] {
    xyz_to_linear_srgb(white_balance(xyz, lamp.map(|v| v / lamp[1])))
}

/// XYZ of a light with the same power at every wavelength (illuminant E).
pub fn equal_energy() -> [f64; 3] {
    xyz_of(|_| 1.0)
}

/// XYZ of sunlight without an atmosphere, as a black body of 5772 K.
pub fn sunlight() -> [f64; 3] {
    xyz_of(|nm| planck(nm, 5772.0))
}

/// Dark-blue → green → yellow map with monotonic lightness, linear RGB. `t` is clipped to 0..=1;
/// NaN is drawn magenta so that it cannot pass as data.
pub fn false_color(t: f64) -> [f32; 3] {
    // Anchor colours (sRGB-encoded) of a perceptually ordered ramp.
    const ANCHORS: [[f64; 3]; 5] = [
        [0.27, 0.00, 0.33],
        [0.23, 0.32, 0.55],
        [0.13, 0.57, 0.55],
        [0.37, 0.79, 0.38],
        [0.99, 0.91, 0.14],
    ];
    if t.is_nan() {
        return [1.0, 0.0, 1.0];
    }
    let u = t.clamp(0.0, 1.0) * (ANCHORS.len() - 1) as f64;
    let i = (u as usize).min(ANCHORS.len() - 2);
    let f = u - i as f64;
    core::array::from_fn(|c| {
        let e = ANCHORS[i][c] * (1.0 - f) + ANCHORS[i + 1][c] * f;
        let l = if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        };
        l as f32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_balance_maps_the_scene_white_to_display_white() {
        let white = xyz_of(|nm| planck(nm, 2856.0));
        for (scale, grey) in [(1.0, 1.0), (0.2, 0.2)] {
            let rgb = xyz_to_linear_srgb(white_balance(white.map(|v| v * scale), white));
            for c in rgb {
                assert!((c - grey).abs() < 1e-3, "{rgb:?}");
            }
        }
    }
}
