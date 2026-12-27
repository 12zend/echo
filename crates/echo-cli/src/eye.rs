//! The picture as a person at the place of the camera sees it.
//!
//! From the light that enters the eye to the display: the size of the pupil, light scattered inside the
//! eye, rods and cones, the loss of colour and sharpness in the dark, adaptation to the light and after
//! a change of it. The display then shows what a person in front of it can tell apart as well as the
//! person in the scene. What the brain adds (attention, memory of colours) is left out.
//!
//! Terms: PH-16-004, PH-16-010, PH-16-011, PH-16-012, PH-16-014, PH-16-015, PH-16-016, PH-16-017,
//! PH-16-018, PH-16-019, PH-16-031, PH-16-032, PH-16-072

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{InverseLength, Length};
use echo_observer::output::photo;
use echo_perception::eye_optics::{
    blur_angle, chromatic_power, floater_apparent_angle, floater_blur_diameter, retinal_illuminance,
};
use echo_perception::photoreception::{bleach_evolve, mesopic_mix};
use echo_perception::spatial_vision::blur_sigma_deg;
use rayon::prelude::*;
use serde::Serialize;

use crate::config::EyeSection;
use crate::develop::{D65, Tone, blackbody_xyz, encode};
use crate::{CliError, err};
use echo_observer::output::white_balance::{adaptation_matrix, apply};
use echo_observer::output::xyz_to_linear_srgb;

/// Brightest white of the display, cd/m².
const DISPLAY: f64 = 100.0;
/// Mesopic range, cd/m² (CIE 191:2010).
const MESOPIC: (f64, f64) = (0.005, 5.0);

/// What the eye did.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Report {
    /// Luminance that the eye is adapted to, cd/m².
    pub adaptation_cd_m2: f64,
    /// Diameter of the pupil, mm.
    pub pupil_mm: f64,
    /// Light on the retina, troland.
    pub retinal_illuminance_td: f64,
    /// Finest pattern that can be told apart, cycles per degree.
    pub acuity_cycles_per_deg: f64,
    /// Share of the rods in vision at the adaptation luminance.
    pub rods: f64,
}

/// Diameter (m) of the pupil for a luminance in cd/m²: Moon & Spencer (1944).
///
/// Terms: PH-16-004
pub fn pupil(luminance: f64) -> f64 {
    (4.9 - 3.0 * (0.4 * luminance.max(1e-6).log10()).tanh()) * 1e-3
}

/// Finest pattern (cycles per degree) at a luminance in cd/m²: fit of Ward Larson, Rushmeier & Piatko
/// (1997) to the data of Shlaer (1937).
///
/// Terms: PH-16-016, PH-20-003
pub fn acuity(luminance: f64) -> f64 {
    (17.25 * (1.4 * luminance.max(1e-6).log10() + 0.35).atan() + 25.72).max(0.5)
}

/// Luminance of the veil (cd/m²) per lux of glare light at the eye, at the angle `deg` from the source:
/// general disability glare equation of CIE 146:2002, valid from 0.1° to 100°. `pigment` is 0 for black
/// eyes, 0.5 for brown and 1.2 for very light ones.
///
/// Terms: PH-16-031, PH-16-032
pub fn veil(deg: f64, age: f64, pigment: f64) -> f64 {
    let old = 1.0 + (age / 62.5).powi(4);
    10.0 / deg.powi(3) + (5.0 / (deg * deg) + 0.1 * pigment / deg) * old + 0.0025 * pigment
}

/// How far the rods and the cones have recovered `seconds` after a light of `before` cd/m²: factors on
/// their sensitivity. The logarithm of the threshold goes with the bleached pigment (Rushton 1965). The
/// constants are typical values, unverified.
///
/// Terms: PH-16-017
pub fn recovered(before: f64, seconds: f64) -> Result<(f64, f64), CliError> {
    let td = retinal_illuminance(before, Length::new(pupil(before))).map_err(err)?;
    let factor = |half: f64, tau: f64, stops: f64| {
        let k = 1.0 / tau;
        // Pigment that is left; half of it at `half` troland.
        let left = 1.0 / (1.0 + td / half);
        let whole = bleach_evolve(left, 0.0, k, k / half, seconds).map_err(err)?;
        Ok(10f64.powf(-stops * (1.0 - whole)))
    };
    Ok((factor(2.5e4, 400.0, 19.0)?, factor(3e4, 120.0, 3.0)?))
}

/// Discrete Fourier transform in place; the length is a power of two.
pub(crate) fn fourier(a: &mut [(f64, f64)], back: bool) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = 2.0 * PI / len as f64 * if back { 1.0 } else { -1.0 };
        let turns: Vec<(f64, f64)> = (0..len / 2)
            .map(|k| ((angle * k as f64).cos(), (angle * k as f64).sin()))
            .collect();
        for part in a.chunks_exact_mut(len) {
            let (low, high) = part.split_at_mut(len / 2);
            for ((x, y), t) in low.iter_mut().zip(high).zip(&turns) {
                let z = (y.0 * t.0 - y.1 * t.1, y.0 * t.1 + y.1 * t.0);
                (*y, *x) = ((x.0 - z.0, x.1 - z.1), (x.0 + z.0, x.1 + z.1));
            }
        }
        len *= 2;
    }
}

fn fourier_2d(a: &mut Vec<(f64, f64)>, w: usize, h: usize, back: bool) {
    let turn = |a: &[(f64, f64)], w: usize, h: usize| -> Vec<(f64, f64)> {
        let mut out = vec![(0.0, 0.0); w * h];
        out.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
            for (y, v) in col.iter_mut().enumerate() {
                *v = a[y * w + x];
            }
        });
        out
    };
    a.par_chunks_mut(w).for_each(|row| fourier(row, back));
    let mut t = turn(a, w, h);
    t.par_chunks_mut(h).for_each(|row| fourier(row, back));
    *a = turn(&t, h, w);
}

/// Adds the light that the eye scatters: XYZ luminance in, the same out. `pixel` is the angle between
/// pixels in degrees. Lights outside the picture are not known and give no veil.
///
/// Terms: PH-16-031, PH-16-032
fn veiled(p: &[[f64; 3]], (w, h): (usize, usize), pixel: f64, eye: &EyeSection) -> Vec<[f64; 3]> {
    // The veil is wide: a grid of at most 1024 cells carries it.
    let step = w.max(h).div_ceil(1024);
    let (a, b) = (w.div_ceil(step), h.div_ceil(step));
    let cell = pixel * step as f64;
    let (fw, fh) = ((2 * a).next_power_of_two(), (2 * b).next_power_of_two());
    // Share of the light of a cell that lands on another one: luminance per illuminance times the solid
    // angle of the source.
    let solid = cell.to_radians().powi(2);
    let mut kernel = vec![(0.0, 0.0); fw * fh];
    let mut lost = 0.0;
    for y in 0..fh {
        for x in 0..fw {
            let (dx, dy) = (x.min(fw - x) as f64, y.min(fh - y) as f64);
            let deg = dx.hypot(dy) * cell;
            if (x, y) != (0, 0) && deg >= 0.1 {
                let v = veil(deg, eye.age, eye.pigment) * solid * deg.min(90.0).to_radians().cos();
                kernel[y * fw + x].0 = v;
                lost += v;
            }
        }
    }
    kernel[0].0 = -lost;
    fourier_2d(&mut kernel, fw, fh, false);
    let mut out = p.to_vec();
    for c in 0..3 {
        let mut grid = vec![(0.0, 0.0); fw * fh];
        for y in 0..b {
            for x in 0..a {
                let (mut sum, mut n) = (0.0, 0.0);
                for v in y * step..((y + 1) * step).min(h) {
                    for u in x * step..((x + 1) * step).min(w) {
                        sum += p[v * w + u][c];
                        n += 1.0;
                    }
                }
                grid[y * fw + x].0 = sum / n;
            }
        }
        fourier_2d(&mut grid, fw, fh, false);
        for (g, k) in grid.iter_mut().zip(&kernel) {
            *g = (g.0 * k.0 - g.1 * k.1, g.0 * k.1 + g.1 * k.0);
        }
        fourier_2d(&mut grid, fw, fh, true);
        let norm = 1.0 / (fw * fh) as f64;
        out.par_iter_mut().enumerate().for_each(|(i, o)| {
            let at = |n: usize, most: usize| {
                let u = ((n as f64 + 0.5) / step as f64 - 0.5).clamp(0.0, (most - 1) as f64);
                (u as usize, (u as usize + 1).min(most - 1), u.fract())
            };
            let ((x0, x1, f), (y0, y1, g)) = (at(i % w, a), at(i / w, b));
            let v = |x: usize, y: usize| grid[y * fw + x].0 * norm;
            let top = v(x0, y0) * (1.0 - f) + v(x1, y0) * f;
            let low = v(x0, y1) * (1.0 - f) + v(x1, y1) * f;
            o[c] = (o[c] + top * (1.0 - g) + low * g).max(0.0);
        });
    }
    out
}

/// Gaussian blur with the standard deviation `sigma` in pixels.
fn blurred(p: &[[f64; 3]], w: usize, h: usize, sigma: f64) -> Vec<[f64; 3]> {
    if sigma < 0.2 {
        return p.to_vec();
    }
    let r = (3.0 * sigma).ceil() as i64;
    let k: Vec<f64> = (-r..=r)
        .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
        .collect();
    let all: f64 = k.iter().sum();
    let pass = |p: &[[f64; 3]], along: bool| -> Vec<[f64; 3]> {
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                let mut s = [0.0; 3];
                for (g, d) in k.iter().zip(-r..=r) {
                    let (a, b) = if along { (x + d, y) } else { (x, y + d) };
                    let a = a.clamp(0, w as i64 - 1) as usize;
                    let q = p[a + w * b.clamp(0, h as i64 - 1) as usize];
                    (0..3).for_each(|c| s[c] += g / all * q[c]);
                }
                s
            })
            .collect()
    };
    pass(&pass(p, true), false)
}

/// The short waves are out of focus when the eye is focused on yellow: blur of `Z`, which only the short
/// waves make. Widths in degrees.
///
/// Terms: PH-16-033
fn fringe(pupil: f64) -> Result<f64, CliError> {
    let power = |nm: f64| {
        // Power of a normal eye, 60 dioptres, for its index at 589 nm.
        chromatic_power(Length::new(nm * 1e-9), InverseLength::new(60.0), 1.336, 1.0)
            .map(|p| p.value())
            .map_err(err)
    };
    let off = power(450.0)? - power(580.0)?;
    let disc = blur_angle(Length::new(pupil), InverseLength::new(off)).map_err(err)?;
    // A disc scatters like a Gaussian of a quarter of its width.
    Ok(0.25 * disc.to_degrees())
}

/// Blurs the picture away from the point `gaze` that the eye looks at.
///
/// Terms: PH-16-025, PH-16-026, PH-16-027
fn periphery(
    p: Vec<[f64; 3]>,
    (w, h): (usize, usize),
    pixel: f64,
    central: f64,
    gaze: [f64; 2],
) -> Result<Vec<[f64; 3]>, CliError> {
    let (gx, gy) = (gaze[0] * w as f64, gaze[1] * h as f64);
    // The acuity halves 2.3° from the centre (typical, unverified).
    let width = |i: usize| {
        let (x, y) = ((i % w) as f64 + 0.5 - gx, (i / w) as f64 + 0.5 - gy);
        blur_sigma_deg(x.hypot(y) * pixel, central, 2.3).map_err(err)
    };
    let mut most = 0.0f64;
    for i in [0, w - 1, w * (h - 1), w * h - 1] {
        most = most.max(width(i)? / pixel);
    }
    let mut levels = vec![(0.0, p)];
    let mut sigma = 0.5;
    while levels[levels.len() - 1].0 < most {
        let last = &levels[levels.len() - 1];
        // Gaussians add in the squares.
        let step = (sigma * sigma - last.0 * last.0).max(0.0).sqrt();
        let next = blurred(&last.1, w, h, step);
        levels.push((sigma, next));
        sigma *= 1.6;
    }
    let central_px = central / pixel;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            // The blur of the centre is applied already.
            let want = ((width(i)? / pixel).powi(2) - central_px * central_px)
                .max(0.0)
                .sqrt();
            let k = levels
                .iter()
                .rposition(|l| l.0 <= want)
                .unwrap_or(0)
                .min(levels.len().saturating_sub(2));
            let Some(above) = levels.get(k + 1) else {
                return Ok(levels[0].1[i]);
            };
            let below = &levels[k];
            let t = ((want - below.0) / (above.0 - below.0)).clamp(0.0, 1.0);
            Ok(std::array::from_fn(|c| {
                below.1[i][c] * (1.0 - t) + above.1[i][c] * t
            }))
        })
        .collect()
}

/// Shadows of `count` threads in the vitreous body, 50 µm thick and 1.5 to 4 mm before the retina: the
/// share of the light that is left. Their course is random.
///
/// Terms: PH-16-073
fn floaters(
    (w, h): (usize, usize),
    pixel: f64,
    pupil: f64,
    count: u32,
) -> Result<Vec<f64>, CliError> {
    let rng = Rng::new(0x666C_6F61, 0);
    let mut left = vec![1.0f64; w * h];
    let retina = 17e-3;
    for n in 0..count {
        let u = |k| rng.uniform_f64(n, 0, k);
        let (thick, z) = (Length::new(50e-6), Length::new(1.5e-3 + 2.5e-3 * u(0)));
        let node = Length::new(retina);
        let wide = floater_apparent_angle(thick, z, node)
            .map_err(err)?
            .to_degrees();
        let soft = floater_blur_diameter(Length::new(pupil), z, node)
            .map_err(err)?
            .value()
            / retina;
        let soft = soft.to_degrees();
        // A thread thinner than its penumbra takes only a part of the light.
        let dark = wide / wide.hypot(soft);
        let sigma = 0.35 * wide.hypot(soft) / pixel;
        // A thread that wanders, some degrees long.
        let (mut x, mut y) = (u(1) * w as f64, u(2) * h as f64);
        let mut heading = 2.0 * PI * u(3);
        let steps = (6.0 / pixel / sigma.max(0.5)).clamp(8.0, 400.0) as u32;
        let mut thread = vec![0.0f64; w * h];
        for i in 0..steps {
            heading += 0.5 * (rng.uniform_f64(n, 1 + i, 0) - 0.5);
            x += sigma.max(0.5) * heading.cos();
            y += sigma.max(0.5) * heading.sin();
            let r = (3.0 * sigma).ceil() as i64;
            for dy in -r..=r {
                for dx in -r..=r {
                    let (px, py) = (x as i64 + dx, y as i64 + dy);
                    if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
                        continue;
                    }
                    let far = (px as f64 + 0.5 - x).hypot(py as f64 + 0.5 - y);
                    let at = &mut thread[py as usize * w + px as usize];
                    *at = at.max(dark * (-0.5 * (far / sigma).powi(2)).exp());
                }
            }
        }
        left.iter_mut().zip(thread).for_each(|(l, t)| *l *= 1.0 - t);
    }
    Ok(left)
}

/// Rod luminance (cd/m², scotopic) of an XYZ luminance: Ward Larson, Rushmeier & Piatko (1997), a fit
/// over common spectra.
///
/// Terms: PH-16-011, PH-16-072
pub fn scotopic([x, y, z]: [f64; 3]) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    (y * (1.33 * (1.0 + (y + z) / x) - 1.68)).max(0.0)
}

/// 8-bit sRGB of what the eye sees. `xyz` holds luminances (`Y` in cd/m²), `pixel` is the angle between
/// pixels in degrees.
///
/// # Errors
/// Fails for settings outside their range.
///
/// Terms: PH-16-015, PH-16-019, PH-31-006
pub fn seen(
    xyz: &[[f64; 3]],
    (w, h): (usize, usize),
    pixel: f64,
    eye: &EyeSection,
) -> Result<(Vec<u8>, Report), CliError> {
    if !(5.0..=110.0).contains(&eye.age) || !(0.0..=1.2).contains(&eye.pigment) {
        return Err(CliError(
            "[eye] age must be 5 to 110 and pigment 0 to 1.2".into(),
        ));
    }
    let retina = veiled(xyz, (w, h), pixel, eye);
    let (sum, n) = retina
        .iter()
        .filter(|c| c[1] > 1e-9)
        .fold((0.0, 0.0), |(s, n), c| (s + c[1].ln(), n + 1.0));
    let level = if n > 0.0 { f64::exp(sum / n) } else { 1e-6 };
    let (rods_left, cones_left) = match eye.before_cd_m2 {
        None => (1.0, 1.0),
        Some(before) => recovered(before, eye.seconds)?,
    };
    let finest = acuity(level);
    // A Gaussian halves the contrast of the finest pattern at this width.
    let sigma = (0.5 * std::f64::consts::LN_2).sqrt() / (PI * finest) / pixel;
    let open = pupil(level);
    let mut sharp = blurred(&retina, w, h, sigma);
    let blue = blurred(&sharp, w, h, fringe(open)? / pixel);
    sharp.iter_mut().zip(blue).for_each(|(c, b)| c[2] = b[2]);
    if let Some(gaze) = eye.gaze {
        sharp = periphery(sharp, (w, h), pixel, sigma * pixel, gaze)?;
    }
    if eye.floaters > 0 {
        let left = floaters((w, h), pixel, open, eye.floaters)?;
        sharp
            .iter_mut()
            .zip(left)
            .for_each(|(c, l)| *c = c.map(|v| v * l));
    }
    let sharp32: Vec<[f32; 3]> = sharp.iter().map(|c| c.map(|v| v as f32)).collect();
    // The cones adapt to most of the colour of the light (degree unverified).
    let white = photo::temperature(&sharp32)
        .and_then(blackbody_xyz)
        .map(|w| adaptation_matrix(std::array::from_fn(|k| 0.25 * D65[k] + 0.75 * w[k]), D65));
    // Contrast that is just seen at the level of the scene is just seen on the display: Ward (1994).
    let gain =
        ((1.219 + (0.5 * DISPLAY).powf(0.4)) / (1.219 + level.powf(0.4))).powf(2.5) / DISPLAY;
    let mixed: Vec<[f32; 3]> = sharp
        .par_iter()
        .map(|&c| {
            let rod = scotopic(c);
            let cones = mesopic_mix(c[1].max(1e-9), MESOPIC.0, MESOPIC.1).unwrap_or(1.0);
            let colour = white.as_ref().map_or(c, |m| apply(m, c));
            std::array::from_fn(|k| {
                (cones * cones_left * colour[k] + (1.0 - cones) * rods_left * rod * D65[k]) as f32
            })
        })
        .collect();
    // Parts of the retina adapt on their own (strength unverified).
    let even = photo::compressed(&mixed, (w, h), level.max(1e-9), 0.4);
    let out = even
        .par_iter()
        .flat_map_iter(|c| {
            let rgb = xyz_to_linear_srgb(c.map(|v| f64::from(v) * gain));
            rgb.map(|v| (encode(v as f32, Tone::SoftHighlights) * 255.0 + 0.5) as u8)
        })
        .collect();
    let d = pupil(level);
    let report = Report {
        adaptation_cd_m2: level,
        pupil_mm: d * 1e3,
        retinal_illuminance_td: retinal_illuminance(level, Length::new(d)).map_err(err)?,
        acuity_cycles_per_deg: finest,
        rods: 1.0 - mesopic_mix(level, MESOPIC.0, MESOPIC.1).map_err(err)?,
    };
    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pupil_and_the_acuity_follow_the_light() {
        // Moon & Spencer: 4.9 mm at 1 cd/m², about 2 mm in sunlight, almost 8 mm in the dark.
        assert!((pupil(1.0) - 4.9e-3).abs() < 1e-12);
        assert!(pupil(1e4) < 2.2e-3 && pupil(1e-5) > 7.7e-3);
        // Shlaer: some 50 cycles per degree in daylight, a few under the stars.
        assert!((45.0..55.0).contains(&acuity(1e3)));
        assert!((1.0..8.0).contains(&acuity(1e-3)));
    }

    /// The scattered light is taken from the source: the sum stays, but for what leaves the picture.
    #[test]
    fn the_veil_surrounds_a_lamp() {
        let (w, h) = (128, 96);
        let mut p = vec![[0.0; 3]; w * h];
        p[48 * w + 64] = [1e6; 3];
        let eye = EyeSection::default();
        let q = veiled(&p, (w, h), 0.1, &eye);
        let at = |d: usize| q[48 * w + 64 + d][1];
        let solid = 0.1f64.to_radians().powi(2);
        for d in [10, 30] {
            let expected = 1e6 * solid * veil(0.1 * d as f64, eye.age, eye.pigment);
            assert!(
                (at(d) / expected - 1.0).abs() < 0.01,
                "{} {expected}",
                at(d)
            );
        }
        let sum: f64 = q.iter().map(|c| c[1]).sum();
        assert!(sum <= 1.0001e6 && sum > 0.9e6, "{sum}");
    }

    /// By moonlight a red and a blue thing lose their colour, and the red one turns darker.
    #[test]
    fn colours_fade_at_night() {
        let red = [0.41, 0.21, 0.02];
        let blue = [0.18, 0.21, 0.95];
        let picture = |level: f64| {
            let p: Vec<[f64; 3]> = (0..64 * 64)
                .map(|i| if i % 64 < 32 { red } else { blue }.map(|v| v * level))
                .collect();
            let (rgb, _) = seen(&p, (64, 64), 0.3, &EyeSection::default()).unwrap();
            let at = |x: usize| [0, 1, 2].map(|k| f64::from(rgb[3 * (32 * 64 + x) + k]));
            (at(8), at(56))
        };
        let spread = |c: [f64; 3]| {
            c.iter().copied().fold(0.0, f64::max) - c.iter().copied().fold(255.0, f64::min)
        };
        let (day, night) = (picture(500.0), picture(0.004));
        assert!(
            spread(day.0) > 60.0 && spread(night.0) < 12.0,
            "{day:?} {night:?}"
        );
        assert!(night.0[1] < 0.8 * night.1[1], "{night:?}");
    }

    /// Fine stripes stay where the eye looks and vanish at the side; a thread dims a white field.
    #[test]
    fn the_side_of_the_field_is_blurred() {
        let (w, h) = (400, 40);
        let p: Vec<[f64; 3]> = (0..w * h)
            .map(|i| if i % 4 < 2 { [100.0; 3] } else { [0.0; 3] })
            .collect();
        let q = periphery(p, (w, h), 0.05, 0.01, [0.0, 0.5]).unwrap();
        let swing = |x: usize| {
            let row = &q[20 * w + x..20 * w + x + 8];
            let y = row.iter().map(|c| c[1]);
            y.clone().fold(0.0, f64::max) - y.fold(f64::MAX, f64::min)
        };
        assert!(
            swing(0) > 60.0 && swing(380) < 10.0,
            "{} {}",
            swing(0),
            swing(380)
        );
        let shade = floaters((200, 200), 0.05, 2e-3, 3).unwrap();
        let darkest = shade.iter().copied().fold(1.0, f64::min);
        assert!((0.3..0.98).contains(&darkest), "{darkest}");
        // About one dioptre between 450 and 580 nm; the pupil of 3 mm makes a disc of 0.17°.
        let blue = fringe(3e-3).unwrap();
        assert!((0.02..0.08).contains(&blue), "{blue}");
    }

    #[test]
    fn the_dark_is_learnt_in_half_an_hour() {
        let rods = |s| recovered(1e4, s).unwrap().0;
        assert!(
            rods(10.0) < 1e-3 && rods(600.0) < 0.5 && rods(2400.0) > 0.8,
            "{}",
            rods(2400.0)
        );
        let (r, c) = recovered(1e4, 300.0).unwrap();
        assert!(c > 0.7 && r < c, "the cones are first: {r} {c}");
    }
}
