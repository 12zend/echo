//! Air between the camera and far things: it takes light away and adds its own.
//!
//! The sky and the Sun of a scene are those seen through the whole atmosphere. Light from a surface in
//! the scene passes only a part of it. Over the length `d` of a ray, air of the extinction `σ` lets
//! `exp(−σ d)` through and adds `J (1 − exp(−σ d))`, where `J` is the light that it scatters into the ray:
//! from the Sun, and from the sky and the ground as if they were evenly bright. Far away `J` alone
//! remains, which is the colour of the horizon. For the clean air this is read from the horizon of the sky
//! itself, which holds all orders of scattering.
//!
//! The computed sky has clean air only, so a ray that leaves the scene passes the dust above it, too. Only
//! rays that the camera sees do so (directly, in mirrors and through windows): that the dust also dims and
//! spreads the light which falls on the things is left out.
//!
//! Air scatters by Rayleigh's law, `1.16e−5 m⁻¹` at 550 nm and sea level (Bodhaine et al. 1999), and thins
//! out over 8 km. The dust and droplets in it are set by the visibility (Koschmieder's `3.912/V`), have the
//! Ångström exponent 1.3, and thin out over 1.2 km (typical continental values; unverified).
//!
//! Terms: PH-08-023, PH-09-023, PH-08-028

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, Spectrum};
use echo_core::units::Length;

use super::super::scene::Scene;

/// Height over which clean air and the dust in it thin out by `e`, m.
const HEIGHTS: [f64; 2] = [8000.0, 1200.0];
/// Radius of the Earth, m.
const EARTH: f64 = 6.371e6;
/// Share of the extinction by dust that is scattering, and the asymmetry of that.
const DUST: (f64, f64) = (0.93, 0.7);

/// Air of a landscape.
///
/// Terms: PH-08-023, PH-09-023
#[derive(Debug, Clone, PartialEq)]
pub struct Haze {
    /// Extinction of clean air and of dust at sea level, 1/m.
    sigma: [Spectrum; 2],
    /// Irradiance of the Sun on a surface that faces it, per metre of wavelength.
    sun: Option<(Vec3<f64>, Spectrum)>,
    /// Mean radiance from all sides.
    around: Spectrum,
}

fn table(f: impl Fn(Length) -> f64) -> Spectrum {
    let p: Vec<(Length, f64)> = (0..=24)
        .map(|i| {
            let nm = LAMBDA_MIN_NM + (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * f64::from(i) / 24.0;
            let l = Length::new(nm * 1e-9);
            (l, f(l))
        })
        .collect();
    Spectrum::new(&p).expect("the nodes ascend")
}

impl Haze {
    /// Air of the visibility `visibility` (m) under the Sun and the sky of `scene`, over ground of the
    /// reflectance `albedo`. `None` for a visibility that is not positive.
    ///
    /// Terms: PH-08-023, PH-09-023
    pub fn new(scene: &Scene, visibility: f64, albedo: f64) -> Option<Self> {
        if visibility.is_nan() || visibility <= 0.0 {
            return None;
        }
        let clean = |l: Length| 1.16e-5 * (550e-9 / l.value()).powf(4.09);
        let dust = (3.912 / visibility - 1.16e-5).max(0.0);
        let sun = scene.sun().map(|s| {
            // Points of equal share of the solid angle.
            let light = |l: Length| {
                let n = 64;
                (0..n)
                    .map(|i| {
                        let d = s.sample_direction((f64::from(i) + 0.5) / f64::from(n), 0.5);
                        s.radiance(l, d.dir).value() / d.pdf
                    })
                    .sum::<f64>()
                    / f64::from(n)
            };
            (s.direction(), table(light))
        });
        // Upper half: the sky. Lower half: the ground under both.
        let around = table(|l| {
            let (n, m) = (16, 32);
            let (mut mean, mut level) = (0.0, 0.0);
            for i in 0..n {
                let y = (f64::from(i) + 0.5) / f64::from(n);
                let q = (1.0 - y * y).sqrt();
                for k in 0..m {
                    let (s, c) = (2.0 * PI * f64::from(k) / f64::from(m)).sin_cos();
                    let v = scene
                        .environment_radiance_at(l, Vec3::new(q * c, y, q * s))
                        .value();
                    mean += v / f64::from(n * m);
                    level += 2.0 * PI * v * y / f64::from(n * m);
                }
            }
            if let Some((d, e)) = &sun {
                level += e.eval(l) * d.y.max(0.0);
            }
            0.5 * mean + 0.5 * albedo * level / PI
        });
        Some(Self {
            sigma: [
                table(clean),
                table(|l| dust * (550e-9 / l.value()).powf(1.3)),
            ],
            sun,
            around,
        })
    }

    /// What a ray of the length `d` keeps, and the light that it gains.
    ///
    /// Terms: PH-08-023, PH-08-028
    pub(crate) fn along<const N: usize>(
        &self,
        scene: &Scene,
        (origin, dir): (Vec3<f64>, Vec3<f64>),
        d: Option<f64>,
        lambdas: &[Length; N],
    ) -> ([f64; N], [f64; N]) {
        // Length of the same path at sea level.
        let a = origin.y.max(0.0);
        let column = HEIGHTS.map(|h| {
            let Some(d) = d else {
                // Out of the atmosphere: `h / sin` high up, `√(π R h / 2)` along the round earth.
                let level = (0.5 * PI * EARTH * h).sqrt();
                let y = dir.y.max(0.0);
                return (-a / h).exp() * 2.0 * h / (y + (y * y + 4.0 * (h / level).powi(2)).sqrt());
            };
            let b = (origin.y + dir.y * d).max(0.0);
            let (p, q) = ((-a / h).exp(), (-b / h).exp());
            if (b - a).abs() < 1e-3 * h {
                d * 0.5 * (p + q)
            } else {
                d * h * (p - q) / (b - a)
            }
        });
        let phase = self.sun.as_ref().map_or([0.0; 2], |(s, _)| {
            let c = s.dot(dir).clamp(-1.0, 1.0);
            let g = DUST.1;
            [
                3.0 / (16.0 * PI) * (1.0 + c * c),
                (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * c).powf(1.5)),
            ]
        });
        let level = Vec3::new(dir.x, 0.0, dir.z);
        let horizon = (level.norm() > 1e-6)
            .then(|| (level.normalized() + Vec3::new(0.0, 0.01, 0.0)).normalized());
        let (mut keep, mut gain) = ([1.0; N], [0.0; N]);
        for i in 0..N {
            let l = lambdas[i];
            let mut tau = [0, 1].map(|k| self.sigma[k].eval(l) * column[k]);
            if d.is_none() {
                tau[0] = 0.0;
            }
            let all = tau[0] + tau[1];
            if all <= 0.0 {
                continue;
            }
            keep[i] = (-all).exp();
            let direct = self.sun.as_ref().map_or(0.0, |(_, e)| e.eval(l));
            let around = self.around.eval(l);
            let clean = horizon.map_or(phase[0] * direct + around, |h| {
                scene.environment_radiance_at(l, h).value()
            });
            let source = tau[0] * clean + tau[1] * DUST.0 * (phase[1] * direct + around);
            gain[i] = source / all * (1.0 - keep[i]);
        }
        (keep, gain)
    }
}
