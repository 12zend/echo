//! From sensor irradiance to display values.
//!
//! The renderer returns the CIE XYZ of the irradiance on the sensor (W/m²; `683 Y` is the illuminance
//! in lux). An exposure of `H = 10 / S` lx·s for the sensitivity `S` is rendered as middle grey 0.18, the
//! recommended exposure index of ISO 12232. The result is the photograph an exposure of that
//! length would give; nothing depends on the scene except in the automatic mode, which picks the time.

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, Temperature};
use echo_observer::output::white_balance::{adaptation_matrix, apply};
use echo_observer::output::{denoise, photo};
use echo_observer::output::{srgb_encode, xyz_to_linear_srgb};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use rayon::prelude::*;

use super::build::K_M;
use crate::doc::{Develop, Exposure, Tone};
use crate::library;

const MID_GREY: f64 = 0.18;
/// XYZ of D65 with `Y = 1` (IEC 61966-2-1: x = 0.3127, y = 0.3290).
const D65: [f64; 3] = [0.3127 / 0.3290, 1.0, 0.3583 / 0.3290];

/// Shutter time in effect, s.
pub fn shutter(xyz: &[[f32; 3]], d: &Develop) -> f64 {
    match d.exposure {
        Exposure::Manual(t) => t.max(1e-9),
        Exposure::Auto(stops) => {
            // Log-average illuminance; black pixels are left out.
            let (sum, n) = xyz
                .iter()
                .map(|p| K_M * f64::from(p[1]))
                .filter(|&e| e > 1e-12 && e.is_finite())
                .fold((0.0, 0u64), |(s, n), e| (s + e.ln(), n + 1));
            if n == 0 {
                return 1.0;
            }
            // A small bright thing in the dark (a flame, a star) must not burn out: the brightest tenth of the
            // lit picture stays below white.
            let mut lit: Vec<f64> = xyz
                .iter()
                .map(|p| K_M * f64::from(p[1]))
                .filter(|&e| e > 1e-12 && e.is_finite())
                .collect();
            lit.sort_by(f64::total_cmp);
            let at = |permille: usize| lit[(lit.len() * permille / 1000).min(lit.len() - 1)];
            let bright = at(900).max(0.25 * at(993));
            let grey = (sum / n as f64).exp().max(MID_GREY * bright);
            10.0 / d.iso / grey * stops.exp2()
        }
    }
}

/// Linear sRGB (unclipped) of the picture.
pub fn linear(xyz: &[[f32; 3]], d: &Develop) -> Vec<[f32; 3]> {
    let gain = K_M * shutter(xyz, d) * d.iso / 10.0 * MID_GREY;
    let white = d
        .white_k
        .or_else(|| d.auto_white.then(|| photo::temperature(xyz)).flatten())
        .and_then(blackbody_xyz)
        .map(|w| adaptation_matrix(w, D65));
    xyz.par_iter()
        .map(|p| {
            let mut c = p.map(|v| f64::from(v) * gain);
            if let Some(m) = &white {
                c = apply(m, c);
            }
            xyz_to_linear_srgb(c).map(|v| v as f32)
        })
        .collect()
}

/// Display value (sRGB encoded, `[0, 1]`) of a linear one.
pub fn encode(x: f32, tone: Tone) -> f32 {
    let x = f64::from(x).max(0.0);
    let x = match tone {
        Tone::Clip => x.min(1.0),
        Tone::Camera => photo::curve(x),
        Tone::SoftHighlights => {
            const A: f64 = 0.5;
            if x <= A {
                x
            } else {
                A + (1.0 - A) * (1.0 - (-(x - A) / (1.0 - A)).exp())
            }
        }
    };
    srgb_encode(x) as f32
}

/// The picture as the sensor gets it: without the grain of the computation and with the stray light of the
/// lens. XYZ in, XYZ out.
pub fn exposed(p: &super::engine::Picture, d: &Develop) -> Vec<[f32; 3]> {
    let size = (p.width, p.height);
    let clean = match &p.parts {
        Some((parts, looks)) if d.denoise > 0.0 && looks.len() == p.width * p.height => {
            denoise::denoise(size, parts, looks, d.denoise as f32)
                .into_iter()
                .map(|c| super::engine::to_xyz(c.map(f64::from)))
                .collect()
        }
        _ => p.xyz.to_vec(),
    };
    let lit = photo::glare(&clean, size, d.glare * 1e-2);
    if d.local <= 0.0 {
        return lit;
    }
    // `Y` that the exposure makes middle grey.
    let grey = 10.0 / d.iso / shutter(&lit, d) / K_M;
    photo::compressed(&lit, size, grey, d.local)
}

/// 8-bit RGBA of the picture.
pub fn rgba8(xyz: &[[f32; 3]], d: &Develop) -> Vec<u8> {
    linear(xyz, d)
        .par_iter()
        .flat_map_iter(|p| {
            let c = p.map(|v| (encode(v, d.tone) * 255.0 + 0.5) as u8);
            [c[0], c[1], c[2], 255]
        })
        .collect()
}

fn blackbody_xyz(kelvin: f64) -> Option<[f64; 3]> {
    let c = PlanckConstants::from_params(library::params()).ok()?;
    let mut xyz = [0.0; 3];
    for nm in (360..=830).step_by(2) {
        let l = Length::new(f64::from(nm) * 1e-9);
        let b = spectral_radiance(&c, l, Temperature::new(kelvin.clamp(1000.0, 40_000.0))).value();
        let m = cie1931_2deg().eval(l);
        (0..3).for_each(|k| xyz[k] += m[k] * b);
    }
    Some(xyz.map(|v| v / xyz[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(exposure: Exposure) -> Develop {
        Develop {
            iso: 100.0,
            exposure,
            white_k: None,
            auto_white: false,
            glare: 0.0,
            local: 0.0,
            denoise: 0.0,
            tone: Tone::Clip,
        }
    }

    #[test]
    fn index_exposure_is_middle_grey() {
        // 0.1 lx·s at ISO 100.
        let e = (0.1 / K_M) as f32;
        let grey = [D65[0] as f32 * e, e, D65[2] as f32 * e];
        for d in [plain(Exposure::Manual(1.0)), plain(Exposure::Auto(0.0))] {
            let p = linear(&[grey], &d)[0];
            assert!(p.iter().all(|v| (v - 0.18).abs() < 1e-3), "{p:?}");
        }
    }

    #[test]
    fn white_balance_makes_the_blackbody_neutral() {
        let w = blackbody_xyz(2856.0).unwrap().map(|v| (v * 1e-4) as f32);
        let mut d = plain(Exposure::Auto(0.0));
        let p = linear(&[w], &d)[0];
        assert!(p[0] > 2.0 * p[2], "incandescent light is warm: {p:?}");
        d.white_k = Some(2856.0);
        let p = linear(&[w], &d)[0];
        assert!((p[0] / p[2] - 1.0).abs() < 0.01, "{p:?}");
    }
}
