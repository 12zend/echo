//! Light of the sky from the air itself, as a dome with an image around a scene.
//!
//! Sunlight is scattered once with the exact phase functions, in a round atmosphere with the air and the
//! ozone of the standard atmosphere and layers of haze. The light that was scattered more often is added
//! with the even-handed approximation of Hillaire (2020), *Computer Graphics Forum* 39(4), 13. Rays are
//! straight. The result keeps the exact colour for the eye, not the spectrum: an image has three
//! components.
//!
//! Terms: PH-08-013, PH-08-024

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::profile::DEFAULT_TOLERANCE;
use echo_atmos::{AtmosphereProfile, OzoneProfile, ProfileSettings, UsStandardAtmosphere};
use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, Pressure, SpectralRadiance, Temperature};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive, angular_radius};
use echo_observer::output::xyz_to_linear_srgb;
use echo_optmat::air::refractive_index;
use echo_optmat::emission::planck::spectral_radiance;
use echo_optmat::molecular::depolarization::king_factor_air;
use echo_optmat::molecular::number_density;
use echo_optmat::molecular::ozone::absorption_cross_section;
use echo_optmat::molecular::rayleigh::cross_section;
use rayon::prelude::*;

use super::text;
use crate::shapes::{Surf, V, v};
use crate::{Cx, flat, rgb};

/// Number of wavelengths.
pub(super) const BANDS: usize = 16;
/// One value for each of the wavelengths.
pub(super) type Light = [f64; BANDS];
/// Distance between the wavelengths, m.
const STEP: f64 = 22e-9;
/// Radius of the dome, m.
pub(super) const FAR: f64 = 300e3;
/// Top of the air, m.
const TOP: f64 = 100e3;
const NODES: usize = 501;

/// Wavelength of a band, m.
pub(super) fn wave(b: usize) -> f64 {
    390e-9 + STEP * b as f64
}

/// Value at every band.
pub(super) fn bands(f: impl Fn(f64) -> f64) -> Light {
    std::array::from_fn(|b| f(wave(b)))
}

/// Linear sRGB (Y in W m⁻² sr⁻¹ of `∫ L ȳ dλ`) of a radiance per metre of wavelength.
pub(super) fn colour(l: &Light) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for (b, l) in l.iter().enumerate() {
        let c = cie1931_2deg().eval(Length::new(wave(b)));
        (0..3).for_each(|k| xyz[k] += c[k] * l * STEP);
    }
    xyz_to_linear_srgb(xyz)
}

/// Spectrum with the values of the bands, linear between them.
pub(super) fn smooth(l: &Light) -> echo_core::spectral::Spectrum {
    rgb::sampled(|w| at(l, w.value()))
}

fn at(l: &Light, metres: f64) -> f64 {
    let x = ((metres - wave(0)) / STEP).clamp(0.0, (BANDS - 1) as f64);
    let i = (x as usize).min(BANDS - 2);
    let f = x - i as f64;
    l[i] * (1.0 - f) + l[i + 1] * f
}

/// Layer of grains or drops.
pub(super) struct Haze {
    /// Amount against the height (m), 1 at its reference.
    pub(super) profile: Box<dyn Fn(f64) -> f64 + Sync>,
    /// Scattering at the amount 1, 1/m.
    pub(super) scatter: Light,
    /// Absorption at the amount 1, 1/m.
    pub(super) absorb: Light,
    /// Asymmetry of the scattering.
    pub(super) g: f64,
}

/// Fine haze of the land with the optical depth `depth` at 550 nm: scale height 1.5 km, Ångström exponent
/// 1.3, albedo of a grain 0.93, asymmetry 0.7 (typical of the countryside; unverified).
pub(super) fn country(depth: f64) -> Haze {
    let high = 1500.0;
    let total = |l: f64| depth / high * (l / 550e-9).powf(-1.3);
    Haze {
        profile: Box::new(move |h| (-h / high).exp()),
        scatter: bands(|l| 0.93 * total(l)),
        absorb: bands(|l| 0.07 * total(l)),
        g: 0.7,
    }
}

/// Henyey–Greenstein phase function.
pub(super) fn hg(g: f64, mu: f64) -> f64 {
    (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * mu).powf(1.5))
}

/// The air of the Earth.
pub(super) struct Heaven {
    /// Radius of the planet, m.
    pub(super) radius: f64,
    /// Irradiance of the Sun above the air, W m⁻² per metre of wavelength.
    pub(super) sun: Light,
    /// Amounts of air, ozone and the hazes against the height.
    amounts: Vec<Vec<f64>>,
    rayleigh: Light,
    ozone: Light,
    hazes: Vec<Haze>,
    /// Column of each kind from a height along a rising angle.
    columns: Vec<Vec<f64>>,
    /// Light scattered more than once, per unit of scattering, against the height and the Sun.
    often: Vec<Light>,
    albedo: f64,
}

const HIGH: usize = 64;
const TURN: usize = 200;
const OFTEN: (usize, usize) = (20, 48);

impl Heaven {
    pub(super) fn new(cx: &Cx, hazes: Vec<Haze>, albedo: f64) -> Result<Self, String> {
        let standard = 101_325.0;
        let profile = AtmosphereProfile::build(
            &UsStandardAtmosphere::us1976().map_err(text)?,
            &OzoneProfile::mid_latitude_table18().map_err(text)?,
            ProfileSettings {
                ozone_column_scale: cx.si("env.atmos.ozone.column.scale")?,
                surface_pressure_scale: cx.si("env.atmos.surface_pressure")? / standard,
                temperature_offset: Temperature::new(cx.si("env.atmos.temperature_offset")?),
            },
            DEFAULT_TOLERANCE,
        )
        .map_err(text)?;
        let (t, p) = (Temperature::new(288.15), Pressure::new(standard));
        let co2 = cx.si("env.atmos.co2_mole_fraction")?;
        let strength = cx.si("phenom.rayleigh_scattering.strength")?;
        let power = cx.si("law.rayleigh.wavelength_exponent")?;
        let height = |i: usize| TOP * i as f64 / (NODES - 1) as f64;
        // Above the table there is next to nothing.
        let mut amounts = vec![
            (0..NODES)
                .map(|i| profile.air_number_density_m3(height(i)).unwrap_or(0.0))
                .collect::<Vec<f64>>(),
            (0..NODES)
                .map(|i| profile.ozone_number_density_m3(height(i)).unwrap_or(0.0))
                .collect(),
        ];
        for z in &hazes {
            amounts.push((0..NODES).map(|i| (z.profile)(height(i))).collect());
        }
        let planck = cx.planck()?;
        let kelvin = cx.param::<Temperature>("astro.sun.effective_temperature")?;
        let size = angular_radius(cx.param("astro.sun.radius")?, cx.param("astro.au")?);
        let mut out = Self {
            radius: cx.si("env.planet.mean_radius")?,
            sun: bands(|l| {
                spectral_radiance(&planck, Length::new(l), kelvin).value() * PI * size.sin().powi(2)
            }),
            amounts,
            rayleigh: bands(|l| {
                let w = Length::new(l);
                let n = refractive_index(w, t, p, 0.0, co2 * 1e6);
                let s = cross_section(w, n, number_density(p, t), king_factor_air(w, co2));
                s.value() * strength * (l / 550e-9).powf(4.0 - power)
            }),
            ozone: bands(|l| {
                absorption_cross_section(Length::new(l), Temperature::new(228.0))
                    .map_or(0.0, |a| a.value())
            }),
            hazes,
            columns: Vec::new(),
            often: Vec::new(),
            albedo,
        };
        out.columns = (0..out.amounts.len())
            .map(|k| out.column_table(k))
            .collect();
        out.often = out.often_table();
        Ok(out)
    }

    /// Clear air of the countryside.
    pub(super) fn clear(cx: &Cx, haze: f64) -> Result<Self, String> {
        Self::new(cx, vec![country(haze)], 0.2)
    }

    fn amount(&self, kind: usize, h: f64) -> f64 {
        let x = (h / TOP * (NODES - 1) as f64).clamp(0.0, (NODES - 1) as f64);
        let i = (x as usize).min(NODES - 2);
        let f = x - i as f64;
        let t = &self.amounts[kind];
        t[i] * (1.0 - f) + t[i + 1] * f
    }

    /// Angle by which the horizon lies below the level at the height `h`.
    pub(super) fn dip(&self, h: f64) -> f64 {
        (self.radius / (self.radius + h.max(0.0))).min(1.0).acos()
    }

    /// Height after the distance `s` from `h` along a direction that rises by the sine `up`.
    fn along(&self, h: f64, up: f64, s: f64) -> f64 {
        let r = self.radius + h;
        // Written so that small heights keep their digits.
        let q = 2.0 * r * up * s + s * s;
        h + q / ((r * r + q).max(0.0).sqrt() + r)
    }

    /// Distance to the top of the air.
    fn way_out(&self, h: f64, up: f64) -> f64 {
        let (r, t) = (self.radius + h, self.radius + TOP);
        let b = r * up;
        -b + (b * b + t * t - r * r).max(0.0).sqrt()
    }

    fn column_table(&self, kind: usize) -> Vec<f64> {
        (0..HIGH * TURN)
            .into_par_iter()
            .map(|k| {
                let h = TOP * ((k / TURN) as f64 / (HIGH - 1) as f64).powi(2);
                let q = (k % TURN) as f64 / (TURN - 1) as f64;
                let a = -self.dip(h) + (0.5 * PI + self.dip(h)) * q * q;
                let s = self.way_out(h, a.sin());
                let n = 500;
                (0..n)
                    .map(|i| {
                        let s = s * (f64::from(i) + 0.5) / f64::from(n);
                        self.amount(kind, self.along(h, a.sin(), s).max(0.0))
                    })
                    .sum::<f64>()
                    * s
                    / f64::from(n)
            })
            .collect()
    }

    /// Transmission from the height `h` out of the air along a direction that rises by the sine `up`; the
    /// disk of the Sun goes below the horizon within its own size.
    pub(super) fn through(&self, h: f64, up: f64) -> Light {
        let h = h.clamp(0.0, TOP);
        let (dip, a) = (self.dip(h), up.clamp(-1.0, 1.0).asin());
        let seen = ((a + dip) / 0.0093 + 0.5).clamp(0.0, 1.0);
        if seen <= 0.0 {
            return [0.0; BANDS];
        }
        let y = (h / TOP).sqrt() * (HIGH - 1) as f64;
        let x = ((a + dip).max(0.0) / (0.5 * PI + dip)).sqrt() * (TURN - 1) as f64;
        let (j, i) = ((y as usize).min(HIGH - 2), (x as usize).min(TURN - 2));
        let (g, f) = (y - j as f64, x - i as f64);
        let w = [(1.0 - g) * (1.0 - f), (1.0 - g) * f, g * (1.0 - f), g * f];
        let k = j * TURN + i;
        let column = |t: &Vec<f64>| {
            t[k] * w[0] + t[k + 1] * w[1] + t[k + TURN] * w[2] + t[k + TURN + 1] * w[3]
        };
        let c = &self.columns;
        let (air, o3) = (column(&c[0]), column(&c[1]));
        let mut tau: Light = std::array::from_fn(|b| air * self.rayleigh[b] + o3 * self.ozone[b]);
        for (z, c) in self.hazes.iter().zip(&c[2..]) {
            let c = column(c);
            (0..BANDS).for_each(|b| tau[b] += c * (z.scatter[b] + z.absorb[b]));
        }
        tau.map(|t| seen * (-t).exp())
    }

    /// Scattering and extinction at a height, 1/m.
    fn murk(&self, h: f64) -> (Light, Light) {
        let (air, o3) = (self.amount(0, h), self.amount(1, h));
        let mut s: Light = std::array::from_fn(|b| air * self.rayleigh[b]);
        let mut e: Light = std::array::from_fn(|b| s[b] + o3 * self.ozone[b]);
        for (k, z) in self.hazes.iter().enumerate() {
            let a = self.amount(k + 2, h);
            for b in 0..BANDS {
                s[b] += a * z.scatter[b];
                e[b] += a * (z.scatter[b] + z.absorb[b]);
            }
        }
        (s, e)
    }

    /// Distance to the ground or out of the air, and whether the ground is met.
    fn reach(&self, h: f64, up: f64) -> (f64, bool) {
        let (r, b) = (self.radius + h, (self.radius + h) * up);
        let q = b * b - (r * r - self.radius * self.radius);
        if up < 0.0 && q > 0.0 {
            (-b - q.sqrt(), true)
        } else {
            (self.way_out(h, up), false)
        }
    }

    fn often_table(&self) -> Vec<Light> {
        let (rows, columns) = OFTEN;
        (0..rows * columns)
            .into_par_iter()
            .map(|k| {
                let h = 20.0 + (TOP - 40.0) * ((k / columns) as f64 / (rows - 1) as f64).powi(2);
                let mu = 2.0 * (k % columns) as f64 / (columns - 1) as f64 - 1.0;
                let sun = v((1.0 - mu * mu).max(0.0).sqrt(), mu, 0.0);
                let (mut second, mut share) = ([0.0; BANDS], [0.0; BANDS]);
                let dirs = 64;
                for i in 0..dirs {
                    // Evenly spread directions (Fibonacci).
                    let y = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(dirs);
                    let a = 2.399_963 * f64::from(i);
                    let q = (1.0 - y * y).sqrt();
                    let d = v(q * a.cos(), y, q * a.sin());
                    let (s, ground) = self.reach(h, d.y);
                    let n = 32;
                    let mut left = [1.0; BANDS];
                    for j in 0..n {
                        let (t0, t1) =
                            (f64::from(j) / f64::from(n), f64::from(j + 1) / f64::from(n));
                        let (s0, s1) = (s * t0 * t0, s * t1 * t1);
                        let p = v(0.0, self.radius + h, 0.0) + d * (0.5 * (s0 + s1));
                        let high = (p.norm() - self.radius).max(0.0);
                        let light = self.through(high, p.normalized().dot(sun));
                        let (sca, ext) = self.murk(high);
                        for b in 0..BANDS {
                            let keep = (-ext[b] * (s1 - s0)).exp();
                            let w = left[b] * sca[b] * (1.0 - keep) / ext[b].max(1e-30);
                            second[b] += w * light[b] / (4.0 * PI);
                            share[b] += w;
                            left[b] *= keep;
                        }
                    }
                    if ground {
                        let up = (v(0.0, self.radius + h, 0.0) + d * s).normalized().dot(sun);
                        let light = self.through(0.0, up);
                        for b in 0..BANDS {
                            second[b] += left[b] * light[b] * up.max(0.0) * self.albedo / PI;
                        }
                    }
                }
                std::array::from_fn(|b| {
                    let n = f64::from(dirs);
                    second[b] / n / (1.0 - (share[b] / n).min(0.99))
                })
            })
            .collect()
    }

    fn often_at(&self, h: f64, mu: f64) -> Light {
        let (rows, columns) = OFTEN;
        let y = (h / TOP).clamp(0.0, 1.0).sqrt() * (rows - 1) as f64;
        let x = 0.5 * (mu.clamp(-1.0, 1.0) + 1.0) * (columns - 1) as f64;
        let (j, i) = ((y as usize).min(rows - 2), (x as usize).min(columns - 2));
        let (g, f) = (y - j as f64, x - i as f64);
        let t = |j: usize, i: usize| &self.often[j * columns + i];
        std::array::from_fn(|b| {
            (t(j, i)[b] * (1.0 - f) + t(j, i + 1)[b] * f) * (1.0 - g)
                + (t(j + 1, i)[b] * (1.0 - f) + t(j + 1, i + 1)[b] * f) * g
        })
    }

    /// Radiance (W m⁻² sr⁻¹ per metre) that arrives at the height `h` from the direction `d`, with the Sun
    /// at `sun`, and the transmission on the way.
    pub(super) fn look(&self, h: f64, d: V, sun: V) -> (Light, Light) {
        let (s, ground) = self.reach(h, d.y);
        let mu = d.dot(sun);
        let air = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
        let grain: Vec<f64> = self.hazes.iter().map(|z| hg(z.g, mu)).collect();
        let n = 110;
        let (mut sum, mut left) = ([0.0; BANDS], [1.0; BANDS]);
        for j in 0..n {
            let (t0, t1) = (f64::from(j) / f64::from(n), f64::from(j + 1) / f64::from(n));
            let (s0, s1) = (s * t0 * t0, s * t1 * t1);
            let mid = 0.5 * (s0 + s1);
            let high = self.along(h, d.y, mid).max(0.0);
            // Rise of the Sun above the level there.
            let p = v(0.0, self.radius + h, 0.0) + d * mid;
            let up = p.normalized().dot(sun);
            let light = self.through(high, up);
            let more = self.often_at(high, up);
            let (sca, ext) = self.murk(high);
            let mut once: Light =
                std::array::from_fn(|b| self.amount(0, high) * self.rayleigh[b] * air);
            for (k, z) in self.hazes.iter().enumerate() {
                let a = self.amount(k + 2, high) * grain[k];
                (0..BANDS).for_each(|b| once[b] += a * z.scatter[b]);
            }
            for b in 0..BANDS {
                let keep = (-ext[b] * (s1 - s0)).exp();
                let j = once[b] * light[b] + sca[b] * more[b];
                sum[b] += left[b] * j * (1.0 - keep) / ext[b].max(1e-30);
                left[b] *= keep;
            }
        }
        if ground {
            let up = (v(0.0, self.radius + h, 0.0) + d * s).normalized().dot(sun);
            let light = self.through(0.0, up);
            let more = self.often_at(0.0, up);
            for b in 0..BANDS {
                sum[b] += left[b] * self.albedo * (light[b] * up.max(0.0) / PI + more[b]);
            }
        }
        (std::array::from_fn(|b| sum[b] * self.sun[b]), left)
    }

    /// Irradiance of the Sun at the height `h`, W m⁻² per metre.
    pub(super) fn beam(&self, h: f64, sun: V) -> Light {
        let t = self.through(h, sun.y);
        std::array::from_fn(|b| t[b] * self.sun[b])
    }

    /// Image of the sky for an eye at the height `h`.
    pub(super) fn chart(&self, h: f64, sun: V) -> Chart {
        Chart::new(|d| colour(&self.look(h, d, sun).0))
    }
}

/// Image over all directions: columns by the azimuth from `x` to `z`, rows by the elevation, finest at
/// the horizon.
pub(super) struct Chart {
    values: Vec<[f64; 3]>,
}

const AROUND: usize = 180;
const ROWS: usize = 120;

/// Elevation of a row in [0, 1], and back.
fn lift(q: f64) -> f64 {
    let t = (q - 0.2) / 0.8;
    0.5 * PI * t * t.abs()
}

fn row(elevation: f64) -> f64 {
    let t = elevation / (0.5 * PI);
    0.2 + 0.8 * t.abs().sqrt() * t.signum()
}

/// Direction with an elevation and an azimuth (rad, 0 along `x`, a quarter turn along `z`).
pub(super) fn aim(elevation: f64, azimuth: f64) -> V {
    let ((s, c), (sa, ca)) = (elevation.sin_cos(), azimuth.sin_cos());
    v(c * ca, s, c * sa)
}

impl Chart {
    pub(super) fn new(f: impl Fn(V) -> [f64; 3] + Sync) -> Self {
        let values = (0..AROUND * ROWS)
            .into_par_iter()
            .map(|k| {
                let a = 2.0 * PI * ((k % AROUND) as f64 + 0.5) / AROUND as f64;
                let q = ((k / AROUND) as f64 + 0.5) / ROWS as f64;
                f(aim(lift(q), a))
            })
            .collect();
        Self { values }
    }

    /// Value in the direction `d` (unit).
    pub(super) fn at(&self, d: V) -> [f64; 3] {
        let x = (d.z.atan2(d.x) / (2.0 * PI)).rem_euclid(1.0) * AROUND as f64 - 0.5;
        let y =
            (row(d.y.clamp(-1.0, 1.0).asin()) * ROWS as f64 - 0.5).clamp(0.0, (ROWS - 1) as f64);
        let (i, j) = (x.floor(), (y as usize).min(ROWS - 2));
        let (f, g) = (x - i, y - j as f64);
        let t = |a: f64, j: usize| {
            &self.values[j * AROUND + (a.rem_euclid(AROUND as f64) as usize).min(AROUND - 1)]
        };
        std::array::from_fn(|k| {
            (t(i, j)[k] * (1.0 - f) + t(i + 1.0, j)[k] * f) * (1.0 - g)
                + (t(i, j + 1)[k] * (1.0 - f) + t(i + 1.0, j + 1)[k] * f) * g
        })
    }

    /// The dome around a scene.
    pub(super) fn dome(&self) -> Result<Primitive, String> {
        let (nu, nw) = (72, 60);
        let place = |u: f64, w: f64| aim(lift(w).clamp(-0.5 * PI, 0.5 * PI), 2.0 * PI * u) * FAR;
        // The front looks inwards.
        let s = Surf::grid(nu, nw, false, |u, w| place(u, 0.12 + 0.88 * w));
        let uv = |i: u32| {
            let (i, j) = (i as usize % (nu + 1), i as usize / (nu + 1));
            [i as f32 / nu as f32, 0.12 + 0.88 * (j as f32 / nw as f32)]
        };
        shining(
            s,
            uv,
            (AROUND, ROWS),
            &self.values,
            [Wrap::Repeat, Wrap::Clamp],
        )
    }
}

/// Mesh that shines with an image in linear sRGB.
fn shining(
    s: Surf,
    uv: impl Fn(u32) -> [f32; 2],
    (w, h): (usize, usize),
    values: &[[f64; 3]],
    wrap: [Wrap; 2],
) -> Result<Primitive, String> {
    let uvs: Vec<[[f32; 2]; 3]> = s.t.iter().map(|t| t.map(&uv)).collect();
    // The strength of the lamp is the mean of the image; the image is relative to it.
    let y = |c: &[f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let mean = (values.iter().map(y).sum::<f64>() / values.len() as f64).max(1e-30);
    let norm: f64 = (0..=470)
        .map(|i| {
            let l = Length::new((360.0 + f64::from(i)) * 1e-9);
            rgb::d65(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    // Radiance of a white of that strength at 580 nm, where lamps are compared.
    let level = mean * rgb::d65(Length::new(580e-9)) / norm;
    let texels = values
        .iter()
        .map(|c| {
            let c = c.map(|x| (x.max(0.0) / level) as f32);
            [c[0], c[1], c[2], 1.0]
        })
        .collect();
    let basis: [_; 3] =
        std::array::from_fn(|k| rgb::sampled(|l| rgb::basis_at(l)[k] * rgb::d65(l) / norm));
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(w, h, texels).ok_or("image")?),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap,
        },
        basis: Arc::new(basis),
    };
    let m = Material {
        emission: SpectralRadiance::new(level),
        ..Material::lambertian(flat(0.0))
    };
    s.with(m.with_emission_map(map))
}

/// Finer image of a part of the sky: a pane in front of the dome, `size` radians wide and high around the
/// direction `middle`, with `texels` columns and as many rows as fit. `f` gives the light of a direction.
pub(super) fn pane(
    middle: V,
    size: (f64, f64),
    texels: usize,
    near: f64,
    f: impl Fn(V) -> [f64; 3] + Sync,
) -> Result<Primitive, String> {
    let c = middle.normalized();
    let right = c.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(c);
    let (a, b) = ((0.5 * size.0).tan(), (0.5 * size.1).tan());
    let (w, h) = (texels, ((texels as f64 * b / a) as usize).max(2));
    let spot = move |x: f64, y: f64| c + right * (a * (2.0 * x - 1.0)) + up * (b * (1.0 - 2.0 * y));
    let values: Vec<[f64; 3]> = (0..w * h)
        .into_par_iter()
        .map(|k| {
            let (x, y) = ((k % w) as f64 + 0.5, (k / w) as f64 + 0.5);
            f(spot(x / w as f64, y / h as f64).normalized())
        })
        .collect();
    let s = Surf::grid(1, 1, false, |x, y| spot(x, 1.0 - y) * (near * FAR));
    let uv = |i: u32| [(i % 2) as f32, 1.0 - (i / 2) as f32];
    shining(s, uv, (w, h), &values, [Wrap::Clamp; 2])
}

/// The Sun (or another far disk of the angular radius `size`) with the irradiance `light`.
pub(super) fn far_disk(d: V, size: f64, light: &Light) -> Primitive {
    let r = 0.9 * FAR;
    let area = PI * size.sin().powi(2);
    let glow: Light = light.map(|e| e / area);
    Primitive::new(
        Shape::Sphere(Sphere::new(d * r, r * size.sin())),
        Material::lambertian(flat(0.0)).with_emission_spectrum(smooth(&glow)),
    )
}

/// Angular radius of the Sun, rad.
pub(super) fn sun_size(cx: &Cx) -> Result<f64, String> {
    Ok(angular_radius(
        cx.param("astro.sun.radius")?,
        cx.param("astro.au")?,
    ))
}

#[cfg(test)]
mod tests {
    use echo_core::units::{Area, Radiance};
    use echo_light::atmosphere::{
        AtmosphereNode, Observer, SkySettings, SphericalAtmosphere, SunBeam, trace_sky,
    };
    use echo_optmat::molecular::NumberDensity;

    use super::*;

    fn clean() -> Heaven {
        let cx = Cx::new(crate::library::params(), &[], &[], 0.0).unwrap();
        Heaven::new(&cx, Vec::new(), 0.2).unwrap()
    }

    /// Air has the optical depth 0.097 at 550 nm (Bodhaine et al. 1999). Along a straight line to the
    /// horizon there is √(πR/2H) = 34.5 times as much of it for a scale height of 8.4 km.
    #[test]
    fn the_air_weakens_light_as_measured() {
        let sky = clean();
        let up = sky.columns[0][TURN - 1];
        let zenith = up * sky.rayleigh[7] * (544.0f64 / 550.0).powi(4);
        assert!((zenith / 0.097 - 1.0).abs() < 0.03, "{zenith}");
        let level = sky.columns[0][0] / up;
        assert!((level / 34.5 - 1.0).abs() < 0.06, "{level}");
    }

    /// The same radiance as the path tracer of round atmospheres, which follows every scattering.
    #[test]
    fn the_sky_agrees_with_the_path_tracer() {
        let sky = clean();
        let nodes: Vec<AtmosphereNode> = (0..NODES)
            .map(|i| AtmosphereNode {
                altitude: Length::new(TOP * i as f64 / (NODES - 1) as f64),
                air_number_density: NumberDensity::new(sky.amounts[0][i].max(1e10)),
                ozone_number_density: NumberDensity::new(sky.amounts[1][i]),
                temperature: Temperature::new(250.0),
            })
            .collect();
        for b in [2, 7] {
            let ozone = vec![Area::new(sky.ozone[b]); NODES];
            let air = SphericalAtmosphere::new(
                Length::new(sky.radius),
                &nodes,
                Area::new(sky.rayleigh[b]),
                &ozone,
            )
            .unwrap();
            for (height, up, side) in [(40.0, 90.0, 0.0), (40.0, 12.0, 2.5), (4.0, 25.0, 1.2)] {
                let sun = aim(f64::to_radians(height), 0.0);
                let d = aim(f64::to_radians(up), side);
                let e = trace_sky(
                    &air,
                    &SunBeam {
                        propagation: [-sun.x, -sun.y, -sun.z],
                        flux: Radiance::new(sky.sun[b]),
                    },
                    &Observer {
                        position: [0.0, sky.radius, 0.0].map(Length::new),
                        propagation: [-d.x, -d.y, -d.z],
                    },
                    &SkySettings {
                        ground_albedo: 0.2,
                        king: 1.0,
                        polarized: false,
                        paths: 60_000,
                        seed: 5,
                        max_scatterings: None,
                    },
                );
                let l = sky.look(0.0, d, sun).0[b];
                assert!(
                    (l / e.stokes[0] - 1.0).abs() < 0.10,
                    "band {b}, sun {height}, up {up}: {l:.3e} {:.3e}",
                    e.stokes[0]
                );
            }
        }
    }

    /// With the Sun 2° below the horizon the shadow of the Earth stands low in the opposite sky, bluer
    /// than the reddened band above it.
    #[test]
    fn the_shadow_of_the_earth_lies_under_a_pink_band() {
        let sky = clean();
        let sun = aim((-2.0f64).to_radians(), 0.0);
        let warm = |up: f64| {
            let c = colour(&sky.look(2.0, aim(up.to_radians(), PI), sun).0);
            c[0] / c[2]
        };
        assert!(warm(2.0) < 0.75 * warm(8.0), "{} {}", warm(2.0), warm(8.0));
        assert!(warm(8.0) > 1.3 * warm(30.0));
    }

    #[test]
    fn a_chart_gives_back_its_values() {
        let c = Chart::new(|d| [1.0 + d.x, 1.0 + d.y, 1.0 + d.z]);
        for (e, a) in [(0.3, 0.1), (0.02, 3.1), (1.2, -2.0)] {
            let d = aim(e, a);
            let l = c.at(d);
            assert!((l[0] - 1.0 - d.x).abs() < 2e-3 && (l[1] - 1.0 - d.y).abs() < 2e-3);
        }
    }
}
