//! The edge of the Earth seen from a space station: the glow of the upper air at night, and the air against
//! the light of the hidden Sun.
//!
//! The origin is the place where the line of sight touches the sea level. The camera looks along `−z`.
//!
//! Terms: PH-09-064, PH-09-060

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::upper_and_chemistry::{
    airglow_emission, exponential_air_density, gaussian_production, ozone_column,
};
use echo_core::rng::Rng;
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::extended::{Volume, VolumeEmission};
use echo_light::integrator::{Material, Primitive};

use super::orbit::{Column, Globe, Span, nodes, placed_with, ramp, rough, water};
use super::{SEED, text};
use crate::gallery::{Light, View};
use crate::shapes::{V, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, rgb};

/// Distance (m) from a camera 420 km up to the horizon.
const HORIZON: f64 = 2.351e6;

/// A line of the glow: heights (m) of its middle and its width, photons made per second and cubic
/// metre at most, rate (1/s) at which an excited atom shines and rate (m³/s) at which oxygen quenches it.
struct Glow {
    peak: f64,
    wide: f64,
    made: f64,
    shine: f64,
    quench: f64,
    /// Column that the line is known for, rayleigh.
    column: f64,
    /// Wavelengths (nm) with their shares.
    lines: &'static [(f64, f64)],
}

/// Green and red lines of oxygen, and sodium (25 R) with the bands of hydroxyl in one layer. Columns of a year of an active Sun
/// (Leinert et al. 1998, table 13; unverified).
const GLOWS: [Glow; 3] = [
    Glow {
        peak: 97e3,
        wide: 6e3,
        made: 1e8,
        shine: 1.26,
        quench: 4.0e-18,
        column: 250.0,
        lines: &[(557.7, 1.0)],
    },
    Glow {
        peak: 250e3,
        wide: 40e3,
        made: 2e6,
        shine: 0.0083,
        quench: 2.6e-17,
        column: 60.0,
        lines: &[(630.0, 1.0)],
    },
    Glow {
        peak: 88e3,
        wide: 5e3,
        made: 1e8,
        shine: 1.0,
        quench: 0.0,
        column: 315.0,
        lines: &[
            (589.3, 0.08),
            (622.0, 0.06),
            (650.0, 0.13),
            (686.0, 0.25),
            (730.0, 0.48),
        ],
    },
];

impl Glow {
    /// Photons that leave a cubic metre each second at the height `h`, before the scale of the column.
    fn rate(&self, h: f64) -> Result<f64, String> {
        let p = gaussian_production(h, self.peak, self.wide, self.made);
        let q = self.quench * 0.21 * exponential_air_density(h);
        airglow_emission(p, self.shine, q).map_err(text)
    }

    /// Photons from a column of one square metre each second.
    fn sum(&self) -> Result<f64, String> {
        (60..500).try_fold(0.0, |s, k| {
            Ok(s + 1e3 * self.rate(1e3 * f64::from(k) + 500.0)?)
        })
    }
}

/// Stars at random places, as many at each brightness as the sky has.
fn stars(seed: u64, count: u32) -> Vec<Primitive> {
    let rng = Rng::new(seed, 0x57A5);
    // Half angle of their discs in the picture, rad.
    let wide = 3.5e-4;
    let far = 1e9;
    (0..count)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            // In front of the camera only.
            let d = v(1.1 * (u(0) - 0.5), 0.8 * (u(1) - 0.3), -1.0).normalized();
            // The number of stars grows by 10^0.5 with each magnitude.
            let magnitude = 7.0 + 2.0 * u(2).max(1e-9).log10();
            // A star of the magnitude 0 sends 3.63e-2 W m⁻² per metre of wavelength at 550 nm.
            let l = 3.63e-2 * 10f64.powf(-0.4 * magnitude) / (PI * wide * wide);
            let blue = 1.6 * (u(3) - 0.45);
            let light = rgb::sampled(|w| l * (550e-9 / w.value()).powf(blue));
            let at = v(0.0, 0.0, HORIZON) + d * far;
            (d.y > -0.002).then(|| {
                Primitive::new(
                    Shape::Sphere(Sphere::new(at, wide * far)),
                    Material::lambertian(flat(0.0)).with_emission_spectrum(light),
                )
            })
        })
        .collect()
}

/// Towns in the dark, in groups along the coasts, with the light of sodium lamps and white lamps.
pub(super) fn towns(globe: &Globe, seed: u64, share: f64) -> Vec<Primitive> {
    let rng = Rng::new(seed, 0x70E5);
    (0..16_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let (x, z) = (2600.0 * (u(0) - 0.5), -150.0 + 1900.0 * u(1));
            let at = |l: f64| v(x / l, 0.0, z / l);
            // Land and sea, then regions with many people.
            let land = rough(seed + 1, at(900.0), 6, 0.5);
            let many = rough(seed + 2, at(260.0), 5, 0.6);
            let coast = (-(land / 0.10).powi(2)).exp();
            let chance = ramp(-0.02, 0.02, land) * ramp(-0.1, 0.7, many + 0.35 * coast);
            if u(2) > chance {
                return None;
            }
            // Few towns are large.
            let size = 0.5 * u(3).max(1e-3).powf(-0.33);
            // Mean luminance from above, cd/m² (order of what satellites measure; unverified).
            let bright = 0.012 * share * size.powf(0.5) / (683.0 * 107e-9);
            let amber = u(4);
            let light = rgb::sampled(|w| {
                let nm = w.value() * 1e9;
                let sodium = 3.2 * (-((nm - 595.0) / 26.0).powi(2)).exp();
                let white = 1.0 + 0.5 * (-((nm - 450.0) / 14.0).powi(2)).exp();
                bright * (amber * sodium + (1.0 - amber) * white)
            });
            Some(Primitive::new(
                Shape::Sphere(Sphere::new(
                    globe.point(1e3 * x, 1e3 * z, 0.0),
                    1e3 * size.min(6.0),
                )),
                Material::lambertian(flat(0.0)).with_emission_spectrum(light),
            ))
        })
        .collect()
}

/// A layer of the glow in a box, `line` times as bright as its known column and with the pattern
/// `waves(e, s)`.
fn shining(
    globe: &Globe,
    span: &Span,
    glow: &Glow,
    line: f64,
    waves: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<Volume, String> {
    // Photons per second and cubic metre against the height, every kilometre.
    let share = glow.column * 1e10 / glow.sum()?;
    let table = (0..=340)
        .map(|i| Ok(line * share * glow.rate(1e3 * f64::from(i))?))
        .collect::<Result<Vec<f64>, String>>()?;
    let most = table.iter().copied().fold(1e-300, f64::max);
    let field = nodes((span.0, span.1), span.2, |p: V| {
        let (e, s, h) = globe.place(p);
        let q = (h / 1e3).clamp(0.0, 339.0);
        let i = q as usize;
        let a = table[i] + (table[i + 1] - table[i]) * (q - i as f64);
        if a < 1e-4 * most {
            0.0
        } else {
            a / most * waves(e, s)
        }
    })?;
    let light = rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        glow.lines
            .iter()
            .map(|(at, part)| {
                // Photons to all sides, spread over a line 8 nm wide.
                let energy = 6.626_070_15e-34 * 2.997_924_58e8 / (at * 1e-9);
                let width = 8e-9 * (2.0 * PI).sqrt();
                most * part * energy / (4.0 * PI) / width * (-0.5 * ((nm - at) / 8.0).powi(2)).exp()
            })
            .sum()
    });
    let emit = Arc::new(field.0.clone());
    placed_with(field, 0.0, VolumeEmission::Field(emit, light))
}

fn limb_airglow(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let (x, z) = (1350e3, 1900e3);
    let low = globe.point(x, z, 0.0).y;
    let span: Span = (v(-x, low, -z), v(x, 330e3, z), [96, 330, 170]);
    let scale = |k: &str| cx.si(&format!("atmos.upper_and_chemistry.airglow_{k}_scale"));
    let (make, green, red) = (
        scale("production")?,
        scale("green_line")?,
        scale("red_line")?,
    );
    let drift = 60.0 * cx.time;
    let mut volumes = Vec::new();
    for (k, glow) in GLOWS.iter().enumerate() {
        let line = [green, red, 1.0][k] * make * cx.get("strength");
        let long = if k == 1 { 900.0 } else { 260.0 };
        // Waves from below make the layers patchy.
        volumes.push(shining(&globe, &span, glow, line, |e, s| {
            let at = v((e / 1e3 - drift) / long, k as f64 * 7.0, s / 1e3 / long);
            (1.0 + 1.1 * rough(seed + 5, at, 4, 0.55)).max(0.1)
        })?);
    }
    let mut primitives = vec![globe.sea(7.0, [0.0; 3])?];
    primitives.extend(stars(seed, 900));
    primitives.extend(towns(&globe, seed + 3, cx.get("towns")));
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const LIMB_AIRGLOW: Phenomenon = Phenomenon {
    id: "limb_airglow",
    label: "地球の縁の大気光",
    group: Group::Air,
    terms: &["PH-09-064"],
    about: "高さ 420 km の宇宙ステーションから見た夜の地球の縁。高さ 97 km の酸素の緑の層を真横から見通すので、地上から見上げるより数十倍明るい細い線になる。その下に黄のナトリウムと赤いヒドロキシル、250 km に赤い酸素の広い光がある。層の高さと光の割合は生成と衝突の式から、全体の明るさは代表値。星、街の明かり、層のむらは乱数で、実際の空や街ではない。長い露出の写真の見え方",
    inputs: &[
        input("strength", "大気光の明るさ", "倍", 1.0, 0.0, 5.0),
        input("towns", "街の明かり", "倍", 1.0, 0.0, 5.0),
        SEED,
    ],
    duration: Some(1200.0),
    view: View::new([0.0, 0.0, HORIZON], [0.0, -75e3, 0.0], 17.0, Light::Void),
    build: limb_airglow,
};

fn ozone_limb(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let (x, z) = (260e3, 1250e3);
    let low = globe.point(x, z, 0.0).y;
    let span: Span = (v(-x, low, -z), v(x, 90e3, z), [24, 190, 260]);
    // Ozone that is left when chlorine takes part in its loss, against the share of today.
    let left = ozone_column(1.0, 1.0, cx.get("chlorine"))
        .map_err(text)?
        .column_du
        / ozone_column(1.0, 1.0, 1.0).map_err(text)?.column_du;
    let mut volumes = globe.air_with(cx, span, cx.get("haze"), left * cx.get("ozone"))?;
    let half = [235e3, 520e3];
    volumes.push(globe.clouds(
        (half.map(|a| -a), half),
        16e3,
        [300, 90, 320],
        |e, s| -> [Column; 2] {
            let at = |l: f64| v(e / 1e3 / l, 0.0, s / 1e3 / l);
            let big = rough(seed + 1, at(140.0), 6, 0.6);
            let tall = ramp(0.25, 0.8, rough(seed + 2, at(60.0), 5, 0.6) + 0.5 * big);
            let edge = 1.0 - ramp(400.0, 510.0, s.abs() / 1e3);
            [
                Column {
                    base: 900.0,
                    top: 2500.0 + 9000.0 * tall,
                    depth: edge * (8.0 * ramp(-0.1, 0.5, big) + 25.0 * tall),
                },
                Column {
                    base: 10.5e3,
                    top: 11.5e3,
                    depth: 0.35 * edge * ramp(0.0, 0.6, rough(seed + 3, at(210.0), 5, 0.6)),
                },
            ]
        },
    )?);
    Ok(Parts {
        primitives: vec![globe.sea(7.0, water(0.1, 0.0))?],
        volumes,
        ..Parts::default()
    })
}

pub(super) const OZONE_LIMB: Phenomenon = Phenomenon {
    id: "ozone_limb",
    label: "日の出前の地球の青い縁",
    group: Group::Air,
    terms: &["PH-09-060"],
    about: "高さ 420 km から見る、太陽が昇る直前の地球の縁。下の濃い空気は青い光を失って赤や橙に、その上は空気の散乱で白から青に変わる。高さ 25 km 付近のオゾンは橙の光を長い道のりで吸い、青を深くする。塩素を増やすとオゾンの減る反応が進み、色が変わる。空気の密度は標準大気、オゾンの減り方は生成と分解の釣り合いから求める。雲の並びは乱数",
    inputs: &[
        input("ozone", "オゾンの量", "倍", 1.0, 0.0, 5.0),
        input("chlorine", "塩素の量", "倍", 1.0, 0.0, 10.0),
        input("haze", "もやの光学的厚さ", "1", 0.05, 0.0, 1.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.0, 0.0, HORIZON],
        [0.0, 22e3, 0.0],
        2.9,
        Light::Space(-1.3, 270.0),
    ),
    build: ozone_limb,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The horizon from the height `h` is `√((R+h)² − R²)` away.
    #[test]
    fn horizon_of_the_station() {
        let r = 6371.0e3f64;
        let d = ((r + 420e3).powi(2) - r * r).sqrt();
        assert!((d / HORIZON - 1.0).abs() < 2e-3, "{d}");
    }

    /// Green comes from about 97 km, and quenching lifts the red line above the place where it is made.
    #[test]
    fn heights_of_the_glow() {
        let top = |g: &Glow| {
            (60..400)
                .max_by(|a, b| {
                    let r = |k: i32| g.rate(1e3 * f64::from(k)).unwrap();
                    r(*a).total_cmp(&r(*b))
                })
                .unwrap()
        };
        assert!((95..=100).contains(&top(&GLOWS[0])));
        assert!(top(&GLOWS[1]) >= 250);
        // Without quenching a Gaussian layer gives √π times its height and its width.
        let g = &GLOWS[2];
        let want = PI.sqrt() * g.made * g.wide;
        let got = g.sum().unwrap();
        // The unit of the rates cancels in the picture.
        let one = g.rate(g.peak).unwrap() / g.made;
        assert!((got / (want * one) - 1.0).abs() < 1e-3);
    }

    /// The picture has the brightness of the slanted layer over black ground: 2.4 to 6 times that of the
    /// view straight down (van Rhijn), and some six times more again at the edge, where the sight runs along
    /// the layer without meeting the ground. So the ground near the edge is rightly green.
    #[test]
    fn ground_shines_as_the_slanted_layer() {
        let cx = Cx::new(crate::library::params(), LIMB_AIRGLOW.inputs, &[], 0.0).unwrap();
        let globe = Globe::new(&cx).unwrap();
        let (x, z) = (300e3, 1900e3);
        let low = globe.point(x, z, 0.0).y;
        let span: Span = (v(-x, low, -z), v(x, 330e3, z), [24, 330, 170]);
        let glow = &GLOWS[0];
        let volume = shining(&globe, &span, glow, 1.0, |_, _| 1.0).unwrap();
        let ball = Sphere::new(v(0.0, -globe.radius, 0.0), globe.radius);
        let parts = Parts {
            primitives: vec![Primitive::new(
                Shape::Sphere(ball),
                Material::lambertian(flat(0.0)),
            )],
            volumes: vec![volume],
            ..Parts::default()
        };
        let view =
            |eye: V, to: V| View::new([eye.x, eye.y, eye.z], [to.x, to.y, to.z], 0.05, Light::Void);
        let scene = crate::gallery::stage(parts, &view(V::zero(), V::zero()), cx.params).unwrap();
        let seen = |eye: V, to: V| {
            let shot = crate::gallery::shoot(&scene, &view(eye, to), (12, 12), 64, 1);
            shot.xyz.iter().map(|c| c[1]).sum::<f64>() / shot.xyz.len() as f64
        };
        let down = seen(v(0.0, 420e3, 0.0), v(0.0, 0.0, 1.0));
        let eye = v(0.0, 0.0, HORIZON);
        // Places on the ground at 300 and 900 km on this side of the edge.
        for near in [300e3, 900e3] {
            let to = globe.point(0.0, near, 0.0);
            let up = (to + v(0.0, globe.radius, 0.0)).normalized();
            let rise = (eye - to).normalized().dot(up).asin();
            let want = echo_atmos::upper_and_chemistry::van_rhijn_factor(rise, 97e3, globe.radius)
                .unwrap();
            let got = seen(eye, to) / down;
            assert!((got / want - 1.0).abs() < 0.12, "{near} {got} {want}");
        }
        // Along the layer: the sum of its shape over the line of sight that touches the height `t`.
        let shape = |h: f64| glow.rate(h).unwrap();
        let aim = v(0.0, 100e3, 0.0);
        // The line still climbs over the origin: it comes closest to the Earth nearer to the camera.
        let t = (globe.radius + aim.y) * (aim.y / HORIZON).atan().cos() - globe.radius;
        let want = (-1500..1500)
            .map(|i| {
                let s = 1e3 * (f64::from(i) + 0.5);
                1e3 * shape((globe.radius + t).hypot(s) - globe.radius)
            })
            .sum::<f64>()
            / glow.sum().unwrap();
        let got = seen(eye, aim) / down;
        assert!(
            want > 25.0 && (got / want - 1.0).abs() < 0.15,
            "{got} {want}"
        );
    }
}
