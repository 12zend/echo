//! Hearing: cochlear map and filters, the rigid-sphere head, loudness and masking.
//!
//! Terms: PH-16-038, PH-16-046, PH-16-047, PH-16-048, PH-16-049

use core::f64::consts::PI;

/// Characteristic frequency (Hz) at the relative place `x` of the human basilar membrane, 0 at
/// the apex and 1 at the base (Greenwood 1990; constants unverified).
///
/// Terms: PH-16-038
pub fn place_frequency(x: f64) -> f64 {
    165.4 * (10.0_f64.powf(2.1 * x) - 0.88)
}

/// Inverse of [`place_frequency`].
///
/// Terms: PH-16-038
pub fn frequency_place(hz: f64) -> f64 {
    (hz / 165.4 + 0.88).log10() / 2.1
}

/// Equivalent rectangular bandwidth (Hz) of the auditory filter at `hz` (Glasberg and Moore 1990;
/// constants unverified).
///
/// Terms: PH-16-038, PH-16-048
pub fn erb(hz: f64) -> f64 {
    24.7 * (4.37e-3 * hz + 1.0)
}

/// Impulse response of the fourth-order gammatone filter centred at `hz`, `t` in s.
///
/// Terms: PH-16-038
pub fn gammatone(hz: f64, t: f64) -> f64 {
    if t < 0.0 {
        return 0.0;
    }
    let b = 1.019 * erb(hz);
    t.powi(3) * (-2.0 * PI * b * t).exp() * (2.0 * PI * hz * t).cos()
}

/// Power weight of the auditory filter at `centre` for a component at `hz`: the rounded
/// exponential `(1 + p g) exp(-p g)` with `p = 4 centre / ERB`.
///
/// Terms: PH-16-048
pub fn filter_weight(centre: f64, hz: f64) -> f64 {
    let p = 4.0 * centre / erb(centre);
    let g = (hz - centre).abs() / centre;
    (1.0 + p * g) * (-p * g).exp()
}

/// Pressure on a rigid sphere over the pressure of the incident plane wave at its centre without
/// the sphere, as `(re, im)`. `ka` is the wave number times the radius, `cos_angle` the cosine of
/// the angle between the point and the direction the sound comes from. Time factor `exp(-i w t)`.
///
/// Series `(1 / ka^2) sum (2m + 1) i^(m+1) P_m(-cos) / h'_m(ka)` (Morse and Ingard 1968).
///
/// Terms: PH-16-046, PH-16-047
pub fn sphere_pressure(ka: f64, cos_angle: f64) -> (f64, f64) {
    let orders = (ka + 4.0 * ka.cbrt() + 12.0) as usize;
    // Spherical Bessel functions: j by downward recurrence, y upwards.
    let top = orders + 20;
    let mut j = vec![0.0; top + 2];
    j[top] = 1e-30;
    for m in (1..=top).rev() {
        j[m - 1] = (2 * m + 1) as f64 / ka * j[m] - j[m + 1];
        if j[m - 1].abs() > 1e200 {
            for v in &mut j[m - 1..] {
                *v *= 1e-200;
            }
        }
    }
    let scale = ka.sin() / ka / j[0];
    let (mut y0, mut y1) = (-ka.cos() / ka, -ka.cos() / (ka * ka) - ka.sin() / ka);
    let x = -cos_angle;
    let (mut p0, mut p1) = (1.0, x);
    let (mut re, mut im) = (0.0, 0.0);
    for m in 0..=orders {
        // h'_m = (m / ka) h_m - h_(m+1)
        let f = m as f64;
        let dj = scale * (f / ka * j[m] - j[m + 1]);
        let dy = f / ka * y0 - y1;
        let norm = dj * dj + dy * dy;
        // i^(m+1) / (dj + i dy)
        let (a, b) = (dj / norm, -dy / norm);
        let (c, d) = match m % 4 {
            0 => (-b, a),
            1 => (-a, -b),
            2 => (b, -a),
            _ => (a, b),
        };
        re += (2.0 * f + 1.0) * p0 * c;
        im += (2.0 * f + 1.0) * p0 * d;
        let y2 = (2.0 * f + 3.0) / ka * y1 - y0;
        (y0, y1) = (y1, y2);
        let p2 = ((2.0 * f + 3.0) * x * p1 - (f + 1.0) * p0) / (f + 2.0);
        (p0, p1) = (p1, p2);
    }
    (re / (ka * ka), im / (ka * ka))
}

/// Relative loudness in sones of a 1 kHz tone at `level` dB, `doubling` dB per factor of two.
///
/// Terms: PH-16-049
pub fn sones(level: f64, doubling: f64) -> f64 {
    2.0_f64.powf((level - 40.0) / doubling)
}

/// A-weighting in dB (IEC 61672-1), close to the inverse of the 40 phon contour.
///
/// Terms: PH-16-049
pub fn a_weighting(hz: f64) -> f64 {
    let f2 = hz * hz;
    let r = 12_194.0_f64.powi(2) * f2 * f2
        / ((f2 + 20.6_f64.powi(2))
            * ((f2 + 107.7_f64.powi(2)) * (f2 + 737.9_f64.powi(2))).sqrt()
            * (f2 + 12_194.0_f64.powi(2)));
    20.0 * r.log10() + 2.00
}
