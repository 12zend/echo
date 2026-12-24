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
