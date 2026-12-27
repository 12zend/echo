//! Lights of the low Sun: the shadow of the Earth, volcanic dusk, pillars, the green flash, rays between
//! clouds.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::units::{Length, Pressure, Temperature};
use echo_light::integrator::extended::{ToLocal, VolumeEmission};
use echo_light::volume::heterogeneous::Lattice;
use echo_optmat::air::refractive_index;
use rayon::prelude::*;

use super::SEED;
use super::heaven::{
    BANDS, Haze, Heaven, Light as Bands, aim, bands, colour, country, far_disk, hg, pane, sun_size,
    wave,
};
use super::scenery::{Grove, copse, fields, land, rolling, sea};
use crate::fields::{cloud as cloud_of, stretched};
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

fn belt(cx: &Cx) -> Result<Parts, String> {
    let sun = aim(
        cx.get("sun").to_radians() - 7.27e-5 * cx.time * 0.8,
        0.5 * PI,
    );
    let sky = Heaven::clear(cx, cx.get("haze"))?;
    let mut primitives = fields(cx, cx.count("seed") as u64, 120.0, 90)?;
    primitives.push(sky.chart(2.0, sun).dome()?);
    Ok(primitives.into())
}

pub(super) const BELT: Phenomenon = Phenomenon {
    id: "belt_of_venus",
    label: "地球の影とビーナスの帯",
    group: Group::Air,
    terms: &["PH-08-024"],
    about: "日の入りの後、太陽と反対の空に地球の影が青黒い帯になって昇り、その上が赤い光の散乱で桃色になる。丸い地球の大気の散乱を計算する。二度目より後の散乱は近似。光の屈折は入れない。地形と木の場所は乱数",
    inputs: &[
        input("sun", "太陽の高さ", "°", -1.5, -8.0, 10.0),
        input("haze", "もやの光学的厚さ", "1", 0.03, 0.0, 1.0),
        SEED,
    ],
    duration: Some(600.0),
    view: View::new([0.0, 1.7, 0.0], [0.0, 2.7, -10.0], 27.0, Light::Void),
    build: belt,
};

/// Droplets of sulphuric acid that an eruption has left in the stratosphere: a layer about 4 km thick at
/// 20 km with drops of 0.3 µm, which weaken red about as much as blue (Ångström exponent 0.3 for the
/// aerosol of Pinatubo; unverified).
fn sulphate(depth: f64) -> Haze {
    let wide = 2500.0;
    let k = depth / (wide * (2.0 * PI).sqrt());
    Haze {
        profile: Box::new(move |h| (-0.5 * ((h - 20e3) / wide).powi(2)).exp()),
        scatter: bands(|l| k * (l / 550e-9).powf(-0.3)),
        absorb: [0.0; BANDS],
        g: 0.72,
    }
}

fn volcanic(cx: &Cx) -> Result<Parts, String> {
    let sun = aim(
        cx.get("sun").to_radians() - 7.27e-5 * cx.time * 0.8,
        -0.5 * PI,
    );
    let sky = Heaven::new(
        cx,
        vec![country(cx.get("haze")), sulphate(cx.get("sulphate"))],
        0.2,
    )?;
    let mut primitives = fields(cx, cx.count("seed") as u64, 120.0, 90)?;
    primitives.push(sky.chart(2.0, sun).dome()?);
    if sun.y > -0.004 {
        primitives.push(far_disk(sun, sun_size(cx)?, &sky.beam(2.0, sun)));
    }
    Ok(primitives.into())
}

pub(super) const VOLCANIC: Phenomenon = Phenomenon {
    id: "volcanic_sunset",
    label: "噴火の後の夕焼け",
    group: Group::Air,
    terms: &["PH-09-037", "PH-08-024"],
    about: "大きな噴火が成層圏に残した硫酸の滴が、日の入りの後も高い所で赤い光を受けて空を赤紫に染める。丸い地球の大気の散乱を計算し、オゾンの吸収も入れる。滴の大きさと層の高さは代表値",
    inputs: &[
        input("sulphate", "成層圏の滴の光学的厚さ", "1", 0.12, 0.0, 0.5),
        input("sun", "太陽の高さ", "°", -4.0, -12.0, 10.0),
        input("haze", "もやの光学的厚さ", "1", 0.08, 0.0, 1.0),
        SEED,
    ],
    duration: Some(900.0),
    view: View::new([0.0, 1.7, 0.0], [0.0, 3.9, -10.0], 48.0, Light::Void),
    build: volcanic,
};

/// Reflectance of ice for unpolarized light at the cosine `c` of the angle of incidence.
fn ice_mirror(c: f64) -> f64 {
    let n = 1.31;
    let t = (1.0 - (1.0 - c * c) / (n * n)).sqrt();
    let (s, p) = ((c - n * t) / (c + n * t), (n * c - t) / (n * c + t));
    0.5 * (s * s + p * p)
}

/// Light that level plates of ice send along `d`, per unit of their area and of the irradiance (1/sr).
/// A plate mirrors the Sun when its normal halves the angle between them. Tilts are spread as a normal
/// distribution with the rms angle `tilt`; both faces reflect.
fn glint(d: V, sun: V, tilt: f64) -> f64 {
    // Light travels along −sun and leaves along −d (towards the eye).
    let n = sun + d * -1.0;
    let half = if n.norm() > 1e-9 {
        n.normalized()
    } else {
        return 0.0;
    };
    let lean = half.y.abs().clamp(0.0, 1.0).acos();
    let p = (-(lean / tilt).powi(2)).exp() / (PI * tilt * tilt);
    let r = ice_mirror(half.dot(sun).abs());
    // dΩ of the normal is dΩ of the light over four times the cosine, which the area seen cancels.
    p * 0.25 * (2.0 * r / (1.0 + r))
}

fn pillar(cx: &Cx) -> Result<Parts, String> {
    let sun = aim(cx.get("sun").to_radians(), -0.5 * PI);
    let tilt = cx.get("tilt").to_radians();
    let sky = Heaven::clear(cx, cx.get("haze"))?;
    let chart = sky.chart(2.0, sun);
    let beam = sky.beam(300.0, sun);
    // Plates per volume times the area of one: the layer covers this share of the ground.
    let (high, cover) = (cx.get("height"), cx.get("cover") * 1e-2);
    let dense = cover / high;
    let size = sun_size(cx)?;
    let side = sun.cross(v(0.0, 1.0, 0.0)).normalized();
    let rise = side.cross(sun);
    let seed = cx.count("seed") as u64;
    let light = |d: V| {
        let base = chart.at(d);
        if d.y < 0.0 {
            return base;
        }
        // Way through the layer; the plates also hide each other.
        let way = (high / d.y.max(1e-3)).min(cx.get("far") * 1e3);
        let hide = dense * (d.y.abs() + tilt);
        let depth = (1.0 - (-hide * way).exp()) / hide;
        let patchy = 1.0 + 0.35 * noise(seed, d * 14.0, 4);
        // The disk of the Sun gives the pillar its width.
        let seen: f64 = (0..32)
            .map(|i| {
                let (r, a) = (
                    size * ((f64::from(i) + 0.5) / 32.0).sqrt(),
                    2.399_963 * f64::from(i),
                );
                let s = sun + side * (r * a.cos()) + rise * (r * a.sin());
                glint(d, s, tilt) / 32.0
            })
            .sum();
        let g = dense * depth * patchy * seen;
        let more = colour(&std::array::from_fn(|b| g * beam[b]));
        std::array::from_fn(|k| base[k] + more[k])
    };
    let ground = rolling(seed, 10.0, 60.0);
    let mut primitives = vec![land(0.1, &ground).round(stuff::snow(62)?)?];
    primitives.extend(Grove::new(cx, 0.0)?.at(seed, &copse(seed, 260, (60.0, 900.0), &ground)));
    primitives.push(chart.dome()?);
    primitives.push(pane(aim(0.33, -0.5 * PI), (0.9, 0.9), 900, 0.95, light)?);
    primitives.push(far_disk(sun, sun_size(cx)?, &sky.beam(2.0, sun)));
    Ok(primitives.into())
}

pub(super) const PILLAR: Phenomenon = Phenomenon {
    id: "sun_pillar",
    label: "太陽柱",
    group: Group::Light,
    terms: &["PH-08-114"],
    about: "平らな氷の板がほぼ水平を保って落ち、少しずつ傾いた面が低い太陽を映して、太陽の上に光の柱を立てる。柱の高さは傾きの約 2 倍。面の反射（フレネルの式）を板の傾きの分布で足す。氷の濃さのむらは乱数",
    inputs: &[
        input("sun", "太陽の高さ", "°", 1.5, -1.0, 8.0),
        input("tilt", "板の傾き（二乗平均）", "°", 2.5, 0.5, 10.0),
        input("cover", "板が真上から見て覆う割合", "%", 20.0, 0.0, 50.0),
        input("height", "氷の漂う層の厚さ", "m", 600.0, 20.0, 5000.0),
        input("far", "見通せる遠さ", "km", 12.0, 0.5, 50.0),
        input("haze", "もやの光学的厚さ", "1", 0.08, 0.0, 1.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.0, 2.2, 0.0], [0.0, 3.6, -10.0], 32.0, Light::Void),
    build: pillar,
};

/// Bending of light by the air over the sea.
pub(super) struct Bent {
    radius: f64,
    /// Logarithm of the density relative to the reference every 250 m.
    air: Vec<f64>,
    /// Temperature of the air by the sea, the extra warmth of its lowest layer (K) and its height (m).
    kelvin: f64,
    warm: f64,
    layer: f64,
}

impl Bent {
    const GRID: f64 = 250.0;

    pub(super) fn new(cx: &Cx, warm: f64, layer: f64) -> Result<Self, String> {
        let us = echo_atmos::UsStandardAtmosphere::us1976().map_err(super::text)?;
        let settings = echo_atmos::ProfileSettings {
            ozone_column_scale: 1.0,
            surface_pressure_scale: cx.si("env.atmos.surface_pressure")? / 101_325.0,
            temperature_offset: Temperature::new(cx.si("env.atmos.temperature_offset")?),
        };
        let ozone = echo_atmos::OzoneProfile::mid_latitude_table18().map_err(super::text)?;
        let p = echo_atmos::AtmosphereProfile::build(
            &us,
            &ozone,
            settings,
            echo_atmos::profile::DEFAULT_TOLERANCE,
        )
        .map_err(super::text)?;
        let reference = 101_325.0 / (cx.si("const.k_B")? * 288.15);
        let air = (0..340)
            .map(|i| {
                p.air_number_density_m3(f64::from(i) * Self::GRID)
                    .map(|n| (n / reference).ln())
                    .map_err(super::text)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            radius: cx.si("env.planet.mean_radius")?,
            air,
            kelvin: 288.15,
            warm,
            layer,
        })
    }

    /// Slope of the density against the height, relative to the reference, 1/m.
    fn slope(&self, h: f64) -> f64 {
        let x = h.max(0.0) / Self::GRID;
        let i = x as usize;
        if i + 1 >= self.air.len() {
            return 0.0;
        }
        let k = (self.air[i + 1] - self.air[i]) / Self::GRID;
        let rho = (self.air[i] + k * (h - i as f64 * Self::GRID)).exp();
        // Warm air at the same pressure is thinner.
        let hot = self.warm * (-h.max(0.0) / self.layer).exp();
        let t = 1.0 + hot / self.kelvin;
        rho * (k / t + hot / self.layer / self.kelvin / (t * t))
    }

    /// Direction outside the air of the ray that is seen at `apparent` (rad) from the height `eye`, for a
    /// refractivity `n − 1` at the reference; `None` when it meets the sea.
    pub(super) fn outside(&self, eye: f64, apparent: f64, refractivity: f64) -> Option<f64> {
        let (mut h, mut a, mut bent) = (eye, apparent, 0.0);
        loop {
            if h < 0.0 {
                return None;
            }
            if h > 84e3 {
                return Some(apparent + bent);
            }
            // Short steps where the air changes quickly.
            let step = (8.0 + 0.02 * h.max(0.0) / a.abs().max(2e-3)).min(2000.0);
            let half = 0.5 * step;
            let (hm, am) = (
                h + half * a,
                a + half * (1.0 / (self.radius + h) + refractivity * self.slope(h)),
            );
            let k = refractivity * self.slope(hm) * am.cos();
            h += step * am.sin();
            a += step * (am.cos() / (self.radius + hm) + k);
            bent += step * k;
        }
    }
}

/// Refractivity `n − 1` of the air at 15 °C and 1013 hPa.
pub(super) fn refractivity(l: f64) -> f64 {
    let (t, p) = (Temperature::new(288.15), Pressure::new(101_325.0));
    refractive_index(Length::new(l), t, p, 0.0, 420.0) - 1.0
}

fn flash(cx: &Cx) -> Result<Parts, String> {
    let size = sun_size(cx)?;
    let eye = cx.get("eye");
    let air = Bent::new(cx, cx.get("warm"), cx.get("layer"))?;
    // The Sun sinks by 15° an hour, times the cosine of the latitude at the equinox.
    let sink = 7.272e-5 * cx.get("latitude").to_radians().cos();
    let sky = Heaven::clear(cx, cx.get("haze"))?;
    // Rows of the picture: where the ray leaves the air for three refractivities.
    let (low, tall, rows) = (-0.0012, 0.016, 1600usize);
    let probe = [430e-9, 550e-9, 700e-9].map(refractivity);
    let table: Vec<[Option<f64>; 3]> = (0..rows)
        .into_par_iter()
        .map(|i| {
            let a = low + tall * (i as f64 + 0.5) / rows as f64;
            probe.map(|n| air.outside(eye, a, n))
        })
        .collect();
    // The apparent horizon goes to the edge of the flat sea of the scene.
    let edge = table.iter().position(|t| t[1].is_some()).ok_or("no sky")?;
    let horizon = low + tall * edge as f64 / rows as f64;
    // At the time zero the top of the Sun touches the horizon in green light.
    let first = table[edge][1].ok_or("no sky")? - size + cx.get("above").to_radians();
    let centre = first + sink * (0.5 * DUSK - cx.time);
    let sunk = aim(centre, -0.5 * PI);
    // Over so small a picture the sky changes with the height only.
    let clear: Vec<(Bands, Bands)> = (0..64)
        .map(|i| sky.look(eye, aim(0.02 * f64::from(i) / 63.0, -0.5 * PI), sunk))
        .collect();
    let fine = 48;
    let look = |d: V| {
        let (up, side) = (d.y.asin(), d.x.atan2(-d.z));
        let apparent = up + horizon;
        let (mut l, left) = clear[((up / 0.02 * 63.0).clamp(0.0, 63.0) + 0.5) as usize];
        let x = (apparent - low) / tall * rows as f64 - 0.5;
        let i = (x.max(edge as f64) as usize).min(rows - 2);
        let f = (x - i as f64).clamp(0.0, 1.0);
        if up < -1e-4 || side.abs() > 1.3 * size {
            return colour(&l);
        }
        let row = |k: usize| match (table[i][k], table[i + 1][k]) {
            (Some(a), Some(b)) => Some(a * (1.0 - f) + b * f),
            (_, b) => b,
        };
        let Some(ends) = row(0).zip(row(1)).zip(row(2)).map(|((a, b), c)| [a, b, c]) else {
            return colour(&l);
        };
        // The Sun in each colour, at its own place.
        for j in 0..fine {
            let q = (f64::from(j) + 0.5) / f64::from(fine) * BANDS as f64 - 0.5;
            let w = wave(0) + (wave(1) - wave(0)) * q;
            let n = refractivity(w);
            let t = if n > probe[1] {
                ends[1] + (ends[0] - ends[1]) * (n - probe[1]) / (probe[0] - probe[1])
            } else {
                ends[1] + (ends[2] - ends[1]) * (n - probe[1]) / (probe[2] - probe[1])
            };
            let r = (t - centre).hypot(side) / size;
            if r < 1.0 {
                let b = (q.round().max(0.0) as usize).min(BANDS - 1);
                let dark = (2.0 + 3.0 * (1.0 - r * r).sqrt()) / 4.0;
                let share = BANDS as f64 / f64::from(fine);
                l[b] += share * dark * left[b] * sky.sun[b] / (PI * size * size);
            }
        }
        colour(&l)
    };
    let water = land(5.0, |_, _| 0.0);
    let sun = aim(centre.max(0.0), -0.5 * PI);
    let mut primitives = vec![
        water.round(sea(cx.get("wind"), 71)?)?,
        sky.chart(eye, sun).dome()?,
    ];
    let wide = 0.024;
    primitives.push(pane(
        aim(0.0072, -0.5 * PI),
        (wide, 0.018),
        1500,
        0.95,
        look,
    )?);
    Ok(primitives.into())
}

const DUSK: f64 = 20.0;

pub(super) const FLASH: Phenomenon = Phenomenon {
    id: "green_flash",
    label: "グリーンフラッシュ",
    group: Group::Light,
    terms: &["PH-08-110", "PH-08-107"],
    about: "空気の屈折は青い光ほど大きく、沈む太陽の縁は色ごとに少しずれる。青は途中で散って失われ、最後に緑が残る。暖かい海の上の空気の層が像を縦に引き伸ばして、緑を目に見える大きさにする。光線を層ごとに曲げて計算する。望遠の眺め。波の形は乱数",
    inputs: &[
        input(
            "above",
            "真ん中の時刻に水平線の上に残る高さ",
            "°",
            0.012,
            -0.05,
            0.6,
        ),
        input("warm", "海面の近くの空気の暖かさ", "K", 2.0, 0.0, 8.0),
        input("layer", "暖かい層の厚さ", "m", 1.0, 0.3, 20.0),
        input("eye", "目の高さ", "m", 12.0, 1.0, 200.0),
        input("latitude", "緯度", "°", 20.0, 0.0, 60.0),
        input("haze", "もやの光学的厚さ", "1", 0.06, 0.0, 0.5),
        input("wind", "海の風", "m/s", 4.0, 0.0, 15.0),
    ],
    duration: Some(DUSK),
    view: View::new([0.0, 12.0, 0.0], [0.0, 12.010, -10.0], 0.3, Light::Void),
    build: flash,
};

fn rays(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let sun = aim(cx.get("sun").to_radians(), -0.5 * PI);
    let sky = Heaven::clear(cx, 0.05)?;
    let (base, thick) = (cx.get("base"), cx.get("thick"));
    let half = 13e3;
    let cover = cx.get("cover") * 1e-2;
    let drift = 8.0 * cx.time;
    let middle = v(0.0, 0.0, -9e3);
    // A broken deck: thick where the noise is high, open elsewhere.
    let field = |p: V| {
        let q = v(p.x - drift, 0.0, p.z);
        let wide =
            noise(seed, q * (1.0 / 2600.0), 3) + 0.35 * noise(seed + 1, q * (1.0 / 600.0), 3);
        let tall = (wide + 1.25 * (cover - 0.5) + 0.18) * 2.4;
        let lump = noise(seed + 2, v(p.x - drift, p.y, p.z) * (1.0 / 330.0), 4);
        let up = (p.y - base) / thick;
        let bottom = ((up + 0.05 + 0.08 * lump) / 0.12).clamp(0.0, 1.0);
        let top = ((tall.min(1.0) - up + 0.5 * lump) / 0.25).clamp(0.0, 1.0);
        let edge = ((half - p.x.abs().max((p.z - middle.z).abs())) / 1500.0).clamp(0.0, 1.0);
        bottom * top * edge
    };
    let lo = v(-half, base - 0.12 * thick, middle.z - half);
    let hi = v(half, base + 1.35 * thick, middle.z + half);
    let n = [320usize, 56, 320];
    let cell = v(
        (hi.x - lo.x) / (n[0] - 1) as f64,
        (hi.y - lo.y) / (n[1] - 1) as f64,
        (hi.z - lo.z) / (n[2] - 1) as f64,
    );
    let node = |i: usize, j: usize, k: usize| {
        lo + v(i as f64 * cell.x, j as f64 * cell.y, k as f64 * cell.z)
    };
    let deck: Vec<f64> = (0..n[0] * n[1] * n[2])
        .into_par_iter()
        .map(|i| field(node(i % n[0], i / n[0] % n[1], i / (n[0] * n[1]))))
        .collect();
    let at = |p: V| {
        let c = [
            (p.x - lo.x) / cell.x,
            (p.y - lo.y) / cell.y,
            (p.z - lo.z) / cell.z,
        ]
        .map(|x| (x + 0.5).floor());
        if (0..3).any(|a| c[a] < 0.0 || c[a] >= n[a] as f64) {
            return 0.0;
        }
        deck[c[0] as usize + n[0] * (c[1] as usize + n[1] * c[2] as usize)]
    };
    // Droplets of 8 µm, 0.3 g/m³. Three quarters of the light goes on almost straight and counts as not
    // scattered.
    let sigma = 0.25 * 1.5 * 0.3e-3 / (1000.0 * 8e-6);
    let g = (0.86 - 0.75) / (1.0 - 0.75);
    let cloud = stretched((lo, hi), n, at, flat(0.0), flat(sigma), phases::hg(g)?)?;
    // Sunlight that is left below the clouds, on the level of their lower side.
    let wide = 640usize;
    let step = 2.0 * half / (wide - 1) as f64;
    let shade: Vec<f64> = (0..wide * wide)
        .into_par_iter()
        .map(|i| {
            let foot = v(
                lo.x + (i % wide) as f64 * step,
                lo.y,
                lo.z + (i / wide) as f64 * step,
            );
            let pieces = 90;
            let ds = (hi.y - lo.y) / sun.y / f64::from(pieces);
            let sum: f64 = (0..pieces)
                .map(|k| at(foot + sun * (ds * (f64::from(k) + 0.5))))
                .sum();
            (-sigma * sum * ds).exp()
        })
        .collect();
    let lit = |p: V| {
        let q = p + sun * ((lo.y - p.y) / sun.y);
        let (a, b) = ((q.x - lo.x) / step, (q.z - lo.z) / step);
        let last = (wide - 2) as f64;
        if a < 0.0 || b < 0.0 || a > last || b > last {
            return 0.6;
        }
        let (i, j) = (a as usize, b as usize);
        let (f, g) = (a - i as f64, b - j as f64);
        let t = |i: usize, j: usize| shade[j * wide + i];
        (t(i, j) * (1.0 - f) + t(i + 1, j) * f) * (1.0 - g)
            + (t(i, j + 1) * (1.0 - f) + t(i + 1, j + 1) * f) * g
    };
    // Haze below the clouds, by the visual range (Koschmieder). Its light is sunlight scattered once,
    // towards an eye near the origin.
    let haze = 3.912 / (1e3 * cx.get("range"));
    let kept = 0.95;
    let eye = v(0.0, 1.7, 0.0);
    let m = [230usize, 34, 250];
    let (from, to) = (
        v(-half, 0.0, middle.z - half),
        v(half, lo.y, middle.z + half),
    );
    let grid = v(
        (to.x - from.x) / (m[0] - 1) as f64,
        (to.y - from.y) / (m[1] - 1) as f64,
        (to.z - from.z) / (m[2] - 1) as f64,
    );
    let shining: Vec<f64> = (0..m[0] * m[1] * m[2])
        .into_par_iter()
        .map(|i| {
            let p = from
                + v(
                    (i % m[0]) as f64 * grid.x,
                    (i / m[0] % m[1]) as f64 * grid.y,
                    (i / (m[0] * m[1])) as f64 * grid.z,
                );
            lit(p) * hg(0.7, (p - eye).normalized().dot(sun))
        })
        .collect();
    let table = |values: Vec<f64>| {
        Lattice::new(v(0.0, 0.0, 0.0), Length::new(1.0), m, values).map_err(super::text)
    };
    let beam: Bands = sky.beam(base, sun);
    let source = rgb::sampled(|l| {
        let b = ((l.value() - wave(0)) / (wave(1) - wave(0))).clamp(0.0, (BANDS - 1) as f64);
        let i = (b as usize).min(BANDS - 2);
        let e = beam[i] + (beam[i + 1] - beam[i]) * (b - i as f64);
        kept * haze * (l.value() / 550e-9).powf(-1.0) * e
    });
    let map = ToLocal {
        linear: Mat3::from_rows([
            [1.0 / grid.x, 0.0, 0.0],
            [0.0, 1.0 / grid.y, 0.0],
            [0.0, 0.0, 1.0 / grid.z],
        ]),
        translation: v(-from.x / grid.x, -from.y / grid.y, -from.z / grid.z),
    };
    let air = cloud_of(
        table(vec![1.0; m[0] * m[1] * m[2]])?,
        rgb::sampled(|l| haze * (l.value() / 550e-9).powf(-1.0)),
        flat(0.0),
        phases::hg(0.0)?,
    )?
    .with_emission(VolumeEmission::Field(Arc::new(table(shining)?), source))
    .placed(&map);
    let mut primitives = fields(cx, seed, 200.0, 40)?;
    primitives.push(sky.chart(2.0, sun).dome()?);
    primitives.push(far_disk(sun, sun_size(cx)?, &beam));
    Ok(Parts {
        primitives,
        volumes: vec![cloud, air],
        ..Parts::default()
    })
}

pub(super) const RAYS: Phenomenon = Phenomenon {
    id: "crepuscular_rays",
    label: "薄明光線（天使のはしご）",
    group: Group::Light,
    terms: &["PH-08-111"],
    about: "雲の切れ間から来た日の光を、下のもやの粒が散らして、光の筋と雲の影の筋が見える。筋は本当は平行で、遠近で広がって見える。雲の中の散乱は光線追跡で、もやの光は一度だけ散った日の光を場所ごとに計算する（原点の近くの目に向かう分）。雲の形は乱数",
    inputs: &[
        input("sun", "太陽の高さ", "°", 20.0, 3.0, 80.0),
        input("base", "雲の底の高さ", "m", 1500.0, 300.0, 5000.0),
        input("thick", "雲の厚さ", "m", 500.0, 100.0, 3000.0),
        input("cover", "雲の割合", "%", 55.0, 0.0, 100.0),
        input("range", "もやの視程", "km", 22.0, 2.0, 200.0),
        SEED,
    ],
    duration: Some(120.0),
    view: View::new([0.0, 1.7, 0.0], [0.0, 3.6, -10.0], 50.0, Light::Void),
    build: rays,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn cx() -> Cx<'static> {
        Cx::new(crate::library::params(), &[], &[], 0.0).unwrap()
    }

    /// The Sun on the horizon is lifted by 33 to 36 minutes of arc, violet more than red by about 1/70 of
    /// it.
    #[test]
    fn the_horizon_lifts_the_sun() {
        let air = Bent::new(&cx(), 0.0, 1.0).unwrap();
        let lift = |l: f64| {
            let a = air.outside(0.0, 1e-9, refractivity(l)).unwrap();
            -a.to_degrees() * 60.0
        };
        let green = lift(550e-9);
        assert!((32.5..36.5).contains(&green), "{green}");
        let spread = (lift(450e-9) - lift(650e-9)) / green;
        let index = (refractivity(450e-9) - refractivity(650e-9)) / refractivity(550e-9);
        assert!((spread / index - 1.0).abs() < 0.25, "{spread} {index}");
    }

    /// High above the horizon the lift is 58.3″ cot h (15 °C: 57″ to 59″).
    #[test]
    fn half_way_up_the_lift_is_a_minute() {
        let air = Bent::new(&cx(), 0.0, 1.0).unwrap();
        let a = 45f64.to_radians();
        let lift = (a - air.outside(0.0, a, refractivity(550e-9)).unwrap()).to_degrees() * 3600.0;
        assert!((55.0..60.0).contains(&lift), "{lift}");
    }

    /// A plate tilted by `t` mirrors the Sun `2t` higher, so the pillar fades by e over twice the tilt.
    #[test]
    fn the_pillar_is_twice_as_high_as_the_tilt() {
        let tilt = 2f64.to_radians();
        let sun = aim(0.02, 0.0);
        // Light from below the level of the Sun comes from level plates; compare with the bare tilt law.
        let at = |up: f64| glint(aim(up, 0.0), sun, tilt);
        let lean = |up: f64| 0.5 * (up + 0.02);
        let (a, b) = (0.03, 0.03 + 2.0 * tilt);
        let law = ((lean(a) / tilt).powi(2) - (lean(b) / tilt).powi(2)).exp();
        let mirror = |up: f64| {
            let c = (sun + aim(up, 0.0) * -1.0).normalized().dot(sun).abs();
            let r = ice_mirror(c);
            2.0 * r / (1.0 + r)
        };
        assert!((at(b) / at(a) / (law * mirror(b) / mirror(a)) - 1.0).abs() < 1e-6);
        assert!((ice_mirror(1.0) - (0.31f64 / 2.31).powi(2)).abs() < 1e-12);
    }
}
