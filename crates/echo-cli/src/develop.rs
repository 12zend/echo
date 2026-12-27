//! From sensor irradiance to display values.
//!
//! The renderer returns the CIE XYZ of the irradiance on the sensor (W/m²; `683 Y` is the illuminance
//! in lux). An exposure of `H = 10 / S` lx·s for the sensitivity `S` is rendered as middle grey 0.18, the
//! recommended exposure index of ISO 12232. The result is the photograph an exposure of that
//! length would give; nothing depends on the scene except in the automatic mode, which picks the time.
//!
//! `echo-cli render` (`[photo]`) and ECHO Studio develop their pictures here.
//!
//! Terms: PH-28-001, PH-28-004, PH-28-013, PH-20-002

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, Temperature};
use echo_observer::output::white_balance::{adaptation_matrix, apply};
use echo_observer::output::{denoise, photo};
use echo_observer::output::{srgb_encode, xyz_to_linear_srgb};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use rayon::prelude::*;

use echo_core::rng::Rng;
use echo_observer::output::denoise::{Look, Parts};
use echo_observer::sensor::noise::NoiseSource;
use echo_phenomena::{library, rgb};
use serde::{Deserialize, Serialize};

/// Luminous efficacy constant of the SI, lm/W (for the CIE 1931 `ȳ`).
pub const K_M: f64 = 683.0;

/// Exposure rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Exposure {
    /// Shutter time chosen so that the log-average of the frame is middle grey, with a
    /// compensation in stops. The brightest tenth stays below white.
    Auto(f64),
    /// Shutter time, s.
    Manual(f64),
}

/// Rendering of the exposed image to the display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tone {
    /// sRGB, values above 1 clip.
    Clip,
    /// Highlights are compressed smoothly (not physical).
    SoftHighlights,
    /// Curve of a camera: an S over the logarithm of the light.
    Camera,
}

/// Development.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Develop {
    /// ISO sensitivity.
    pub iso: f64,
    /// Shutter.
    pub exposure: Exposure,
    /// Colour temperature that becomes neutral, K. `None`: D65, or found by itself with `auto_white`.
    pub white_k: Option<f64>,
    /// Finds the colour temperature of the light in the picture, as cameras do.
    #[serde(default)]
    pub auto_white: bool,
    /// Share of the light that strays in the lens, %.
    #[serde(default)]
    pub glare: f64,
    /// Removal of the grain that is left by the number of samples, 0 to 2. It is an estimate.
    #[serde(default)]
    pub denoise: f64,
    /// Compression of the large differences of brightness, 0 (one exposure) to 1, as phones do it.
    #[serde(default)]
    pub local: f64,
    /// Noise of the sensor: the light arrives as single photons, and reading adds a little.
    #[serde(default)]
    pub grain: bool,
    /// Tone rendering.
    pub tone: Tone,
}

const MID_GREY: f64 = 0.18;
/// XYZ of D65 with `Y = 1` (IEC 61966-2-1: x = 0.3127, y = 0.3290).
pub(crate) const D65: [f64; 3] = [0.3127 / 0.3290, 1.0, 0.3583 / 0.3290];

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

/// Inverse of the preview's conversion (linear sRGB to XYZ, IEC 61966-2-1).
pub fn to_xyz(c: [f64; 3]) -> [f32; 3] {
    const M: [[f64; 3]; 3] = [
        [0.412_390_8, 0.357_584_3, 0.180_480_8],
        [0.212_639_0, 0.715_168_7, 0.072_192_3],
        [0.019_330_8, 0.119_194_8, 0.950_532_2],
    ];
    M.map(|r| (r[0] * c[0] + r[1] * c[1] + r[2] * c[2]) as f32)
}

/// Picture before the development.
#[derive(Debug, Clone, Copy)]
pub struct Negative<'a> {
    /// Width and height, px.
    pub size: (usize, usize),
    /// XYZ of the irradiance on the sensor, W/m².
    pub xyz: &'a [[f32; 3]],
    /// The same as independent parts in linear sRGB, and what each pixel looks at, for the removal of
    /// the grain of the computation.
    pub parts: Option<(&'a Parts, &'a [Look])>,
    /// Area of a pixel of the sensor, m².
    pub pixel_area: f64,
}

/// The picture as the sensor gets it: without the grain of the computation, with the stray light of the
/// lens and with the noise of the photons. XYZ in, XYZ out.
///
/// Terms: PH-28-004, PH-20-002
pub fn exposed(p: &Negative<'_>, d: &Develop) -> Vec<[f32; 3]> {
    let size = p.size;
    let clean = match p.parts {
        Some((parts, looks)) if d.denoise > 0.0 && looks.len() == size.0 * size.1 => {
            denoise::denoise(size, parts, looks, d.denoise as f32)
                .into_iter()
                .map(|c| to_xyz(c.map(f64::from)))
                .collect()
        }
        _ => p.xyz.to_vec(),
    };
    let mut lit = photo::glare(&clean, size, d.glare * 1e-2);
    // The exposure is that of the light, not of its noise.
    let time = shutter(&lit, d);
    if d.grain {
        lit = noisy(&lit, time, p.pixel_area);
    }
    if d.local <= 0.0 {
        return lit;
    }
    // `Y` that the exposure makes middle grey.
    let grey = 10.0 / d.iso / time / K_M;
    photo::compressed(&lit, size, grey, d.local)
}

/// The compression of large differences of brightness alone.
///
/// Terms: PH-28-013
pub(crate) fn compressed(lit: &[[f32; 3]], size: (usize, usize), d: &Develop) -> Vec<[f32; 3]> {
    if d.local <= 0.0 {
        return lit.to_vec();
    }
    let grey = 10.0 / d.iso / shutter(lit, d) / K_M;
    photo::compressed(lit, size, grey, d.local)
}

/// Electrons that one lux second of daylight frees per square metre in one colour of a sensor. A colour
/// filter passes about a third of the photons between 400 and 700 nm, and half of those free an electron
/// (typical of a silicon sensor behind its filters, unverified).
fn electrons_per_lux_second() -> f64 {
    static VALUE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let c = PlanckConstants::from_params(library::params()).expect("the defaults are valid");
        let (mut photons, mut light) = (0.0, 0.0);
        for nm in 400..700 {
            let l = Length::new(f64::from(nm) * 1e-9);
            let e = rgb::d65(l);
            photons += e * l.value() / (c.h.value() * c.c.value());
            light += K_M * e * cie1931_2deg().eval(l)[1];
        }
        0.5 / 3.0 * photons / light
    })
}

/// Noise of reading a pixel, electrons (a modern sensor, unverified).
const READ_NOISE: f64 = 2.0;

/// The picture with the scatter of the photons that arrive in `time` seconds, and of the readout.
///
/// Terms: PH-06-017, PH-20-002
fn noisy(xyz: &[[f32; 3]], time: f64, pixel_area: f64) -> Vec<[f32; 3]> {
    // `Y` 1 W/m² for a neutral pixel frees this many.
    let k = K_M * time * pixel_area * electrons_per_lux_second();
    if !(k > 0.0 && k.is_finite()) {
        return xyz.to_vec();
    }
    let rng = Rng::new(0x67_72_61_69_6E, 1);
    xyz.par_iter()
        .enumerate()
        .map(|(i, p)| {
            let mut noise = NoiseSource::new(rng, i as u32, 0);
            let c = xyz_to_linear_srgb(p.map(f64::from)).map(|c| {
                let mean = (c * k).max(0.0);
                let caught = if mean < 1e9 {
                    noise.poisson(mean) as f64
                } else {
                    mean
                };
                (caught + READ_NOISE * noise.standard_normal() + (c * k).min(0.0)) / k
            });
            to_xyz(c)
        })
        .collect()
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

pub(crate) fn blackbody_xyz(kelvin: f64) -> Option<[f64; 3]> {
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
            grain: false,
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

    /// The scatter of a grey card is that of its photons: the square of the mean over the variance is the
    /// number of electrons.
    #[test]
    fn grain_is_that_of_the_photons() {
        let y = 1e-3_f32;
        let card = vec![[D65[0] as f32 * y, y, D65[2] as f32 * y]; 40_000];
        let (time, area) = (0.01, 16e-12);
        let green: Vec<f64> = noisy(&card, time, area)
            .iter()
            .map(|p| xyz_to_linear_srgb(p.map(f64::from))[1])
            .collect();
        let n = green.len() as f64;
        let mean = green.iter().sum::<f64>() / n;
        let var = green.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / n;
        // Daylight has about 1.1e16 photons between 400 and 700 nm per lumen second.
        let electrons = K_M * f64::from(y) * time * area * 1.1e16 / 6.0;
        let expected = electrons * electrons / (electrons + READ_NOISE * READ_NOISE);
        assert!((mean / f64::from(y) - 1.0).abs() < 0.01, "{mean}");
        assert!(
            (mean * mean / var / expected - 1.0).abs() < 0.08,
            "{} {expected}",
            mean * mean / var
        );
    }
}
