//! The disc of the Sun with its spots, and the corona at a total eclipse.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Length, Mass, Power, Temperature, Time, Volume as Cubic};
use echo_cosmos::stellar::{
    effective_temperature, flare_energy, flare_luminosity, flare_peak_luminosity,
    parker_critical_radius, parker_sound_speed, parker_velocity,
};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::{ScalarField, Thermal, ToLocal};

use super::{SUN_MASS, constants, grid, lines, planck_with, shine, text};
use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::surfaces::matte;
use crate::{Cx, Parts, rgb};

const AU: f64 = 1.495_978_707e11;

/// The disc from the Earth, filling the picture.
pub(super) const DISC_VIEW: View = View::new([0.0, 0.0, AU], [0.0, 0.0, 0.0], 0.62, Light::Void);
/// The eclipse, with the corona out to some three radii.
pub(super) const ECLIPSE_VIEW: View = View::new([0.0, 0.0, AU], [0.0, 0.0, 0.0], 1.7, Light::Void);

/// Temperature of the layer that is seen at `mu` (cosine of the angle to the normal) in a grey
/// atmosphere: `T⁴ = ¾ T_eff⁴ (τ + ⅔)` at `τ = μ` (Eddington–Barbier). The light of every wavelength
/// is then that of a black body at this temperature, which makes the limb darker in the blue.
pub(super) fn limb_temperature(t_eff: f64, mu: f64) -> f64 {
    t_eff * (0.75 * (mu.max(0.0) + 2.0 / 3.0)).powf(0.25)
}

/// Effective temperature of the Sun from its luminosity and radius.
fn sun_temperature(cx: &Cx) -> Result<(f64, f64), String> {
    let r = cx.si("astro.sun.radius")?;
    let l = cx.si("astro.sun.luminosity")?;
    let t = effective_temperature(Power::new(l), Length::new(r), cx.si("const.sigma_SB")?)
        .map_err(text)?;
    Ok((r, t.value()))
}

/// Ball of the radius `r` at the origin that glows at the temperature `kelvin(x, y)` of the point of
/// its face towards `+z`. The field is tabulated on that face and carried along `z`.
fn glowing_ball(
    cx: &Cx,
    r: f64,
    kelvin: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<Primitive, String> {
    let n = 801;
    let e = 1.01 * r;
    let (field, map) = grid((v(-e, -e, -1.0), v(e, e, 1.0)), [n, n, 2], |p| {
        kelvin(p.x, p.y)
    })?;
    let to_local = ToLocal {
        linear: Mat3::from_rows([
            [map.linear.mul_vec(v(1.0, 0.0, 0.0)).x, 0.0, 0.0],
            [0.0, map.linear.mul_vec(v(0.0, 1.0, 0.0)).y, 0.0],
            [0.0, 0.0, 0.0],
        ]),
        translation: map.translation,
    };
    let thermal = Thermal {
        temperature: ScalarField::Grid(Arc::new(field)),
        to_local,
        constants: cx.planck()?,
    };
    Ok(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), r)),
        matte([0.0; 3]).with_thermal(thermal),
    ))
}

/// Spot on the disc.
struct Spot {
    /// Unit vector to its middle.
    at: V,
    /// Radius of the umbra, m.
    umbra: f64,
}

/// Groups of spots in the belts of activity, 5–30° from the equator (Spörer's law). Every group has
/// a leading and a following spot; sizes and places are random.
fn spots(count: usize, seed: u64) -> Vec<Spot> {
    let rng = Rng::new(seed, 0x5B07);
    let mut out = Vec::new();
    for i in 0..count as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let lat = (5.0 + 25.0 * u(0)).to_radians() * if u(1) < 0.5 { -1.0 } else { 1.0 };
        let lon = (-65.0 + 130.0 * u(2)).to_radians();
        // Umbrae of 3–12 Mm; the largest groups are the rarest.
        let umbra = 3.0e6 * 4f64.powf(u(3).powi(2));
        let gap = (3.0 + 5.0 * u(4)).to_radians();
        for (dl, k) in [(-0.5 * gap, 1.0), (0.5 * gap, 0.55 + 0.3 * u(5))] {
            let (sa, ca) = lat.sin_cos();
            let (so, co) = (lon + dl).sin_cos();
            out.push(Spot {
                at: v(ca * so, sa, ca * co),
                umbra: umbra * k,
            });
        }
    }
    out
}

/// Factor on the temperature of the surroundings: umbra at 4000 K and penumbra at 5450 K against a
/// photosphere at 5772 K (Solanki 2003; unverified), penumbra of 2.4 radii of the umbra, and faculae
/// that stand out towards the limb (contrast about 0.1 near it; unverified).
fn spot_factor(spots: &[Spot], n: V, r: f64, mu: f64) -> f64 {
    let mut f: f64 = 1.0;
    let mut facula: f64 = 0.0;
    for s in spots {
        let d = n.dot(s.at).clamp(-1.0, 1.0).acos() * r;
        let q = d / s.umbra;
        let step = |a: f64, w: f64| 1.0 / (1.0 + ((q - a) / w).exp());
        let umbra = step(1.0, 0.08);
        let penumbra = step(2.4, 0.12);
        f = f.min(1.0 - (1.0 - 5450.0 / 5772.0) * penumbra - (5450.0 - 4000.0) / 5772.0 * umbra);
        facula = facula.max((-(q / 7.0).powi(2)).exp() * (1.0 - penumbra));
    }
    let patchy = 0.5 + 0.5 * noise(17, n * 60.0, 3);
    f * (1.0 + 0.1 * (1.0 - mu) * facula * patchy).powf(0.25)
}

/// Disc of the Sun.
pub(super) fn sun_disc(cx: &Cx) -> Result<Parts, String> {
    let (r, te) = sun_temperature(cx)?;
    let sigma = cx.si("const.sigma_SB")?;
    let spots = spots(cx.count("spots"), cx.count("seed") as u64);
    // Flare over the first group: the free energy of the field of a region of the given size.
    let size = cx.get("size") * 1e6;
    let free = cx.si("cosmos.stellar.flare_free_fraction")?;
    let (rise, decay) = (
        Time::new(cx.si("cosmos.stellar.flare_rise_time")?),
        Time::new(cx.si("cosmos.stellar.flare_decay_time")?),
    );
    // Vacuum permeability (CODATA 2018).
    let mu0 = 1.256_637_062_12e-6;
    let b = cx.get("field");
    let excess = if b > 0.0 && !spots.is_empty() {
        let e = flare_energy(b, Cubic::new(size.powi(3)), free, mu0).map_err(text)?;
        let peak = flare_peak_luminosity(e, rise, decay).map_err(text)?;
        let at = Time::new(cx.time - 3.0 * rise.value());
        let l = flare_luminosity(at, peak, rise, decay).map_err(text)?;
        // Some 70 % of the light of large flares comes out in the visible continuum
        // (Kretzschmar 2011; unverified). Two ribbons of 1.5 Mm by the size of the region.
        0.7 * l.value() / (2.0 * 1.5e6 * size)
    } else {
        0.0
    };
    let ribbon = |n: V| -> bool {
        let Some(s) = spots.first().zip(spots.get(1)) else {
            return false;
        };
        let c = (s.0.at + s.1.at).normalized();
        let east = v(0.0, 1.0, 0.0).cross(c).normalized();
        let north = c.cross(east);
        let (a, b) = (n.dot(east) * r, n.dot(north) * r);
        a.abs() < 0.5 * size && ((b.abs() - 0.12 * size).abs() < 0.75e6)
    };
    let ball = glowing_ball(cx, r, |x, y| {
        let z2 = r * r - x * x - y * y;
        let n = v(x, y, z2.max(0.0).sqrt()) * (1.0 / r);
        let mu = n.z;
        let t = limb_temperature(te, mu) * spot_factor(&spots, n, r, mu);
        if excess > 0.0 && ribbon(n) {
            (t.powi(4) + excess / sigma).powf(0.25)
        } else {
            t
        }
    })?;
    Ok(vec![ball].into())
}

/// Electron density of the corona, m⁻³, at `q` radii: Baumbach (1937) inside, and outside of
/// `join` the isothermal wind of Parker, whose flux `n v r²` stays the same.
pub(super) fn electrons(q: f64, join: f64, wind: &dyn Fn(f64) -> f64) -> f64 {
    let baumbach = |q: f64| 1e14 * (0.036 * q.powf(-1.5) + 1.55 * q.powi(-6) + 2.99 * q.powi(-16));
    if q <= join {
        baumbach(q)
    } else {
        baumbach(join) * join * join * wind(join) / (q * q * wind(q))
    }
}

/// Speed of the wind (m/s) at `q` radii of the Sun.
fn wind(cx: &Cx, r: f64) -> Result<impl Fn(f64) -> f64 + use<>, String> {
    let t = Temperature::new(cx.get("wind") * 1e6);
    let (k, g) = (cx.si("const.k_B")?, cx.si("const.G")?);
    let mp = 1.672_621_923_69e-27;
    let cs = parker_sound_speed(t, k, mp).map_err(text)?;
    let rc = parker_critical_radius(Mass::new(SUN_MASS), t, k, mp, g).map_err(text)?;
    Ok(move |q: f64| {
        parker_velocity(Length::new(q * r), rc, cs, false).map_or(cs.value(), |v| v.value())
    })
}

/// Thomson cross-section, m² (CODATA 2018).
const THOMSON: f64 = 6.652_458_732_1e-29;

/// Share of the sky that the disc fills seen from `q` radii, over 2: the dilution of its light.
pub(super) fn dilution(q: f64) -> f64 {
    0.5 * (1.0 - (1.0 - 1.0 / (q * q).max(1.0)).sqrt())
}

/// Total eclipse.
pub(super) fn solar_corona(cx: &Cx) -> Result<Parts, String> {
    let (r, te) = sun_temperature(cx)?;
    let (h, c, k) = constants(cx)?;
    let seed = cx.count("seed") as u64;
    let speed = wind(cx, r)?;
    let strength = cx.get("streamers");
    // The corona of a quiet Sun: streamers over the equator that narrow outwards, thin at the
    // poles, and rays.
    let e = 4.2 * r;
    let mut volumes = super::glowing(
        (v(-e, -e, -e), v(e, e, e)),
        151,
        4,
        |p| {
            let q = p.norm() / r;
            if !(1.0..4.2).contains(&q) {
                return [0.0];
            }
            let d = p * (1.0 / p.norm());
            let lat = d.y.asin();
            let width = (6.0f64 + 30.0 / (q * q)).to_radians();
            let tilt = lat - 0.15 * (3.0 * d.z.atan2(d.x)).sin();
            // Coronal holes over the poles hold a tenth of the gas of the streamers (unverified).
            let shape =
                0.12 + 0.3 * lat.cos().powi(4) + 4.0 * strength * (-(tilt / width).powi(2)).exp();
            let rays =
                1.0 + 0.7 * noise(seed + 23, d * 9.0, 2) + 0.4 * noise(seed + 29, d * 40.0, 1);
            [electrons(q, 2.5, &speed) * THOMSON * dilution(q) * shape * rays.max(0.05)]
        },
        [rgb::sampled(move |l| planck_with(h, c, k, l.value(), te))],
    )?;
    // Prominences: arches of cool hydrogen over the limb, glowing in its Balmer lines. The light of
    // Hα of a bright one is some 0.15 of the line centre of the disc over an equivalent width of
    // 0.07 nm (Tandberg-Hanssen 1995; unverified). The lines are drawn 8 nm wide, which keeps their
    // colour and spares the noise of narrow lines.
    let rng = Rng::new(seed, 0x9A0);
    let ha = 0.15 * planck_with(h, c, k, 656.3e-9, te) * 0.07e-9;
    let thread = 6.0e6;
    for i in 0..4u32 {
        let u = |j| rng.uniform_f64(i, 0, j);
        let pa = 2.0 * PI * u(0);
        let out = v(pa.cos(), pa.sin(), 0.0);
        let side = v(-pa.sin(), pa.cos(), 0.0);
        let (a, top) = (2.0e7 + 3.0e7 * u(1), 3.0e7 + 5.0e7 * u(2));
        let foot = out * r;
        let curve: Vec<V> = (0..=64)
            .map(|s| {
                let s = PI * f64::from(s) / 64.0;
                foot + side * (a * s.cos()) + out * (top * s.sin())
            })
            .collect();
        let margin = v(4.0 * thread, 4.0 * thread, 4.0 * thread);
        let lo = curve
            .iter()
            .fold(curve[0], |m, p| v(m.x.min(p.x), m.y.min(p.y), m.z.min(p.z)));
        let hi = curve
            .iter()
            .fold(curve[0], |m, p| v(m.x.max(p.x), m.y.max(p.y), m.z.max(p.z)));
        let field = tabulate(lo - margin, hi + margin, 90, |p| {
            let d = curve
                .iter()
                .map(|c| (*c - p).norm())
                .fold(f64::INFINITY, f64::min);
            let threads = 0.7 + 0.5 * noise(seed + 41 + u64::from(i), p * (1.0 / 4e6), 3);
            (-(d / thread).powi(2)).exp() * threads.max(0.0) * ha / (1.8 * thread)
        })?;
        volumes.push(shine(
            (field, ToLocal::identity()),
            lines(
                &[(656.3, 1.0), (486.1, 0.3), (587.6, 0.12), (434.0, 0.12)],
                8.0,
            ),
        )?);
    }
    let sun = glowing_ball(cx, r, |x, y| {
        let z2 = r * r - x * x - y * y;
        limb_temperature(te, z2.max(0.0).sqrt() / r)
    })?;
    // The Moon crosses at about 0.5″ s⁻¹ against the Sun, 0.9 km/s at its distance (unverified);
    // totality is in the middle of the course.
    let d = cx.get("moon") * 1e6;
    let moon_r = cx.si("astro.moon.mean_radius")?;
    let shift = 900.0 * (cx.time - 150.0);
    let moon = Primitive::new(
        Shape::Sphere(Sphere::new(v(shift, 0.0, AU - d), moon_r)),
        matte([0.12, 0.11, 0.1]),
    );
    Ok(Parts {
        primitives: vec![sun, moon],
        volumes,
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 299_792_458.0;
    const K: f64 = 1.380_649e-23;

    fn cx(inputs: &'static [crate::Input]) -> Cx<'static> {
        Cx::new(crate::library::params(), inputs, &[], 0.0).unwrap()
    }

    /// Luminosity and radius of the Sun give the nominal 5772 K (IAU 2015 B3).
    ///
    /// Terms: PH-18-015
    #[test]
    fn effective_temperature_of_the_sun() {
        let (_, t) = sun_temperature(&cx(&[])).unwrap();
        assert!((t - 5772.0).abs() < 10.0, "{t}");
    }

    /// The limb is darker, more so in the blue. At 550 nm and μ = 0.5 the measured intensity is about
    /// 0.75 of the centre (Pierce & Slaughter 1977; unverified), the grey model a little less.
    #[test]
    fn limb_is_darker_and_redder() {
        let ratio = |nm: f64, mu: f64| {
            planck_with(H, C, K, nm * 1e-9, limb_temperature(5772.0, mu))
                / planck_with(H, C, K, nm * 1e-9, limb_temperature(5772.0, 1.0))
        };
        let green = ratio(550.0, 0.5);
        assert!((0.62..0.82).contains(&green), "{green}");
        assert!(ratio(420.0, 0.3) < ratio(550.0, 0.3));
        assert!(ratio(550.0, 0.3) < ratio(680.0, 0.3));
        // The flux of the grey atmosphere is σ T_eff⁴: ∫ I μ dμ 2π with I ∝ T⁴(μ).
        let flux: f64 = (0..1000)
            .map(|i| {
                let mu = (f64::from(i) + 0.5) / 1000.0;
                limb_temperature(1.0, mu).powi(4) * mu * 2.0 / 1000.0
            })
            .sum();
        assert!((flux - 1.0).abs() < 1e-3, "{flux}");
    }

    /// A flare of 0.1 T over a region of 30 Mm carries some 10²⁵ J, an X-class flare (Emslie et al.
    /// 2012 give 10²⁴–10²⁶ J; unverified).
    ///
    /// Terms: PH-18-017
    #[test]
    fn flare_energy_is_that_of_a_large_flare() {
        let e = flare_energy(0.1, Cubic::new(3e7f64.powi(3)), 0.1, 1.256_637_062_12e-6)
            .unwrap()
            .value();
        assert!((1e24..1e26).contains(&e), "{e}");
    }

    /// The wind of a corona at 1.5 MK blows at some 400–800 km/s at the Earth, as the solar wind does
    /// (slow 400, fast 750 km/s); the density there is a few per cm³ (measured about 5).
    ///
    /// Terms: PH-18-016
    #[test]
    fn wind_at_the_earth() {
        static INPUTS: &[crate::Input] = &[crate::input("wind", "", "", 1.5, 0.5, 3.0)];
        let r = 6.957e8;
        let w = wind(&cx(INPUTS), r).unwrap();
        let q = AU / r;
        let speed = w(q);
        assert!((3.0e5..8.0e5).contains(&speed), "{speed}");
        let n = electrons(q, 2.5, &w);
        assert!((1e5..5e7).contains(&n), "{n}");
        // Continuous where the two laws meet.
        let (a, b) = (electrons(2.4999, 2.5, &w), electrons(2.5001, 2.5, &w));
        assert!((a / b - 1.0).abs() < 1e-3);
    }

    /// The K corona at 1.1 radii is about 10⁻⁶ of the brightness of the disc (Allen's Astrophysical
    /// Quantities, 2000; unverified): the line of sight through the electrons at that height.
    #[test]
    fn corona_is_a_millionth_of_the_disc() {
        let w = |q: f64| 4.0e5 * q.sqrt();
        let r = 6.957e8;
        let b: f64 = 1.1;
        let sum: f64 = (-4000..4000)
            .map(|i| {
                let s = f64::from(i) * 0.002;
                let q = b.hypot(s);
                electrons(q, 2.5, &w) * THOMSON * dilution(q) * 0.002 * r
            })
            .sum();
        assert!((3e-7..5e-6).contains(&sum), "{sum}");
    }
}
