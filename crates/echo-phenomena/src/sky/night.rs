//! Lights of the night: noctilucent clouds, airglow, zodiacal light, sprites, and the Moon and the Sun
//! in each other's shadow.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::upper_and_chemistry as upper;
use echo_core::rng::Rng;
use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, Temperature};
use echo_light::appearance::earthshine::{earth_irradiance_at_moon, moon_element_radiance};
use echo_light::integrator::extended::VolumeEmission;
use echo_light::volume::heterogeneous::Lattice;
use echo_observer::output::xyz_to_linear_srgb;
use echo_optmat::regolith::HapkeParams;
use rayon::prelude::*;

use super::heaven::{BANDS, Heaven, Light as Bands, aim, bands, colour, hg, pane, sun_size, wave};
use super::lights::{Bent, refractivity};
use super::scenery::fields;
use super::{SEED, text};
use crate::fields::{cloud, stretched};
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::surfaces::moon_table;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

/// Radiance of one star of the tenth magnitude (V) per square degree at 550 nm, W m⁻² sr⁻¹ m⁻¹
/// (Leinert et al. 1998, *A&A Suppl.* 127, 1: 1.26e-8 W m⁻² sr⁻¹ µm⁻¹).
const S10: f64 = 1.26e-2;

/// Colour of a line at `nm` with the brightness of one rayleigh: 1e10/4π photons per m², s and sr.
fn rayleigh_line(nm: f64) -> [f64; 3] {
    let photon = 6.626_070_15e-34 * 2.997_924_58e8 / (nm * 1e-9);
    let l = 1e10 / (4.0 * PI) * photon;
    let c = cie1931_2deg().eval(Length::new(nm * 1e-9));
    xyz_to_linear_srgb([0, 1, 2].map(|k| c[k] * l))
}

fn add(a: [f64; 3], b: [f64; 3], k: f64) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + k * b[i])
}

/// Stars of the catalogue.
fn stars(cx: &Cx, faint: f64, hour: f64) -> Result<Parts, String> {
    let p = crate::find("starry_sky").ok_or("no stars")?;
    p.build(
        cx.params,
        &[
            ("faintest".into(), faint),
            ("sidereal".into(), hour),
            ("latitude".into(), cx.get("latitude")),
            ("blur".into(), 1.8),
        ],
        cx.time,
    )
}

/// Transmission of the air against the elevation.
struct Veil(Vec<[f64; 3]>);

impl Veil {
    /// For light of an even spectrum.
    fn new(sky: &Heaven) -> Self {
        Self(
            (0..200)
                .map(|i| {
                    let t = sky.through(2.0, (0.5 * PI * (f64::from(i) / 199.0).powi(2)).sin());
                    let c = [2, 7, 11].map(|b| t[b]);
                    [c[2], c[1], c[0]]
                })
                .collect(),
        )
    }

    /// Red, green and blue in the direction `d`.
    fn at(&self, d: V) -> [f64; 3] {
        let x = (d.y.clamp(0.0, 1.0).asin() / (0.5 * PI)).sqrt() * 199.0;
        let i = (x as usize).min(198);
        let f = x - i as f64;
        std::array::from_fn(|k| self.0[i][k] * (1.0 - f) + self.0[i + 1][k] * f)
    }
}

/// Place where a line of sight meets the height `h` over a round Earth: the distance along the ground in
/// the direction of the azimuth, and the point relative to the centre of the Earth.
fn meets(radius: f64, d: V, h: f64) -> (V, V) {
    let b = (radius + 2.0) * d.y;
    let r = radius + h;
    let s = -b + (b * b + r * r - (radius + 2.0).powi(2)).sqrt();
    let p = v(0.0, radius + 2.0, 0.0) + d * s;
    let arc = radius * (p.x.hypot(p.z)).atan2(p.y);
    let flat = v(d.x, 0.0, d.z) * (1.0 / d.x.hypot(d.z).max(1e-9));
    (flat * arc, p)
}

fn noctilucent(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let sun = aim(cx.get("sun").to_radians(), -0.5 * PI + 0.12);
    let sky = Heaven::clear(cx, 0.04)?;
    let high = cx.si("atmos.upper_and_chemistry.nlc_altitude")?;
    let kelvin = Temperature::new(cx.get("temperature"));
    // Crystals grow in the coldest air from the little water that is there.
    let us = echo_atmos::UsStandardAtmosphere::us1976().map_err(text)?;
    let air = us
        .state_at_geometric(echo_atmos::GeometricAltitude::new(Length::new(high)))
        .map_err(text)?;
    let rv = cx.si("const.k_B")? / (0.018_015_28 / cx.si("const.N_A")?);
    let steam = |p: f64| p / (rv * kelvin.value());
    let mixing = cx.si("atmos.upper_and_chemistry.nlc_water_vapor_mixing_ratio")?;
    let full = steam(
        upper::ice_saturation_pressure(kelvin)
            .map_err(text)?
            .value(),
    );
    let number = 1e8 * cx.si("atmos.upper_and_chemistry.nlc_ice_nucleus_scale")?;
    let stick = cx.si("atmos.upper_and_chemistry.nlc_adhesion_coefficient")?;
    let mut ice = upper::NlcState {
        radius: 2e-8,
        vapor_density: steam(mixing * air.pressure.value()),
    };
    if ice.vapor_density < full {
        return Err("この気温では氷の粒が育たない".into());
    }
    for _ in 0..(cx.get("age") * 3600.0 / 30.0) as usize {
        ice = ice
            .step(kelvin, full, stick, 917.0, number, 30.0)
            .map_err(text)?;
    }
    // Much smaller than the wavelength: Rayleigh scattering by spheres of ice.
    let polar = (1.31f64 * 1.31 - 1.0) / (1.31 * 1.31 + 2.0);
    let r = ice.radius;
    let depth = bands(|l| {
        let x = 2.0 * PI * r / l;
        number * 1.0e3 * 8.0 / 3.0 * PI * r * r * x.powi(4) * polar * polar
    });
    // Waves that come up from the weather below: long bands and short ripples across them.
    let wind = 40.0 * cx.time;
    let pattern = |p: V| {
        let q = v(p.x - wind, 0.0, p.z) * 1e-3;
        let bend = 48.0 * noise(seed, q * (1.0 / 150.0), 4);
        let sheet = (0.45 + 2.2 * noise(seed + 1, q * (1.0 / 190.0), 5)).clamp(0.0, 1.0);
        let along = 0.35 * q.x + 0.94 * q.z + bend;
        let long = 0.5 + 0.5 * (2.0 * PI * along / 34.0).sin();
        let cross = 0.90 * q.x - 0.43 * q.z + 0.35 * bend;
        let where_short = (2.6 * noise(seed + 2, q * (1.0 / 70.0), 3) + 0.1).clamp(0.0, 1.0);
        let short = 0.5 + 0.5 * (2.0 * PI * cross / 7.5 + 5.0 * noise(seed + 3, q * 0.05, 3)).sin();
        let fine = 1.0 + 0.7 * noise(seed + 4, v(q.x * 0.10, 0.0, q.z * 0.35), 4);
        sheet * (0.18 + long * long * (1.0 - 0.65 * where_short * short)) * fine.max(0.0) * 1.6
    };
    let chart = sky.chart(2.0, sun);
    let radius = sky.radius;
    let clear: Vec<Bands> = (0..100)
        .map(|i| sky.through(2.0, (0.5 * PI * (f64::from(i) / 99.0).powi(2)).sin()))
        .collect();
    let mu_air = |mu: f64| 3.0 / (16.0 * PI) * (1.0 + mu * mu);
    let look = |d: V| {
        let base = chart.at(d);
        if d.y < 0.002 {
            return base;
        }
        let (flat, p) = meets(radius, d, high);
        let up = p.normalized();
        let slant = 1.0 / d.dot(up);
        let light = sky.through(high, up.dot(sun));
        let k = pattern(flat) * slant * mu_air(d.dot(sun));
        let i = (((d.y.asin() / (0.5 * PI)).sqrt() * 99.0) as usize).min(99);
        let l: Bands = std::array::from_fn(|b| k * depth[b] * light[b] * sky.sun[b] * clear[i][b]);
        add(base, colour(&l), 1.0)
    };
    let mut parts = stars(cx, 4.5, 14.0)?;
    parts.primitives.extend(fields(cx, seed, 120.0, 90)?);
    parts.primitives.push(chart.dome()?);
    parts
        .primitives
        .push(pane(aim(0.27, -0.5 * PI), (1.25, 0.72), 1500, 0.7, look)?);
    Ok(parts)
}

const LATITUDE: crate::Input = input("latitude", "緯度", "°", 35.0, -90.0, 90.0);

pub(super) const NOCTILUCENT: Phenomenon = Phenomenon {
    id: "noctilucent",
    label: "夜光雲",
    group: Group::Air,
    terms: &["PH-09-062"],
    about: "高さ 83 km の −140 °C ほどの空気で育った 0.05 µm ほどの氷の粒が、地平線の下の太陽の光をまだ受けて光る。粒の成長、地球の影、大気の散乱を計算する。波の縞の向きと長さは決めた値で、乱れは乱数",
    inputs: &[
        input("sun", "太陽の高さ", "°", -9.5, -18.0, 0.0),
        input("temperature", "高さ 83 km の気温", "K", 130.0, 110.0, 170.0),
        input("age", "氷が育つ時間", "時間", 12.0, 0.1, 48.0),
        input("latitude", "緯度", "°", 58.0, -90.0, 90.0),
        SEED,
    ],
    duration: Some(600.0),
    view: View::new([0.0, 1.7, 0.0], [0.0, 4.2, -10.0], 36.0, Light::Void),
    build: noctilucent,
};

/// Faint light of the unresolved stars, even over the sky (order of the value away from the Milky Way).
const FAINT: f64 = 60.0;

fn starlight() -> [f64; 3] {
    colour(&[FAINT * S10; BANDS])
}

fn airglow(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let sky = Heaven::clear(cx, 0.03)?;
    let scale = |k: &str| cx.si(&format!("atmos.upper_and_chemistry.airglow_{k}_scale"));
    let (make, quench) = (scale("production")?, scale("quenching")?);
    // Column of a layer in rayleighs: production around a height, less what collisions take away.
    let column = |peak: f64, wide: f64, p0: f64, a: f64, kq: f64| -> Result<f64, String> {
        let mut sum = 0.0;
        for i in 0..400 {
            let z = 60e3 + 1e3 * f64::from(i);
            let p = upper::gaussian_production(z, peak, wide, p0 * make);
            let q = kq * 0.21 * upper::exponential_air_density(z) * quench;
            sum += upper::airglow_emission(p, a, q).map_err(text)? * 1e3;
        }
        Ok(sum / 1e10)
    };
    // Rates chosen so that the columns are the typical 250 R of the green and 60 R of the red line of
    // oxygen in a year of an active Sun (Leinert et al. 1998, table 13; unverified).
    let share = |want: f64, got: f64| want / got.max(1e-30);
    let green = column(97e3, 6e3, 1e8, 1.26, 4.0e-18)?;
    let red = column(250e3, 40e3, 2e6, 0.0083, 2.6e-17)?;
    let reference = |peak: f64, wide: f64, p0: f64, a: f64, kq: f64| -> Result<f64, String> {
        let mut sum = 0.0;
        for i in 0..400 {
            let z = 60e3 + 1e3 * f64::from(i);
            let p = upper::gaussian_production(z, peak, wide, p0);
            let q = kq * 0.21 * upper::exponential_air_density(z);
            sum += upper::airglow_emission(p, a, q).map_err(text)? * 1e3;
        }
        Ok(sum / 1e10)
    };
    let green = 250.0
        * cx.get("strength")
        * scale("green_line")?
        * share(green, reference(97e3, 6e3, 1e8, 1.26, 4.0e-18)?);
    let red = 60.0
        * cx.get("strength")
        * scale("red_line")?
        * share(red, reference(250e3, 40e3, 2e6, 0.0083, 2.6e-17)?);
    let (g, r) = (rayleigh_line(557.7), rayleigh_line(630.0));
    let sodium = rayleigh_line(589.3);
    // Bands of hydroxyl at 87 km in the red, as far as the eye and a camera see them.
    let hydroxyl = [(622.0, 20.0), (650.0, 40.0), (686.0, 80.0), (730.0, 150.0)]
        .iter()
        .fold([0.0; 3], |s, (nm, k)| add(s, rayleigh_line(*nm), *k));
    let veil = Veil::new(&sky);
    let radius = sky.radius;
    let faint = starlight();
    let drift = 60.0 * cx.time;
    // Waves in the layers, some 30 km long, change their brightness by a fifth.
    let waves = move |p: V, long: f64, k: u64| {
        let q = v(p.x - drift, 0.0, p.z) * 1e-3;
        let bend = 70.0 * noise(seed + k, q * (1.0 / 210.0), 4);
        let a = 0.8 * q.x + 0.6 * q.z + bend;
        let some = (0.35 + 1.6 * noise(seed + k + 1, q * (1.0 / 140.0), 3)).clamp(0.0, 1.0);
        1.0 + 0.28 * some * (2.0 * PI * a / long).sin()
            + 0.6 * noise(seed + k + 2, q * (1.0 / 90.0), 5)
    };
    let look = |d: V| {
        let up = d.y.max(0.0).asin();
        let factor = |h: f64| upper::van_rhijn_factor(up, h, radius).unwrap_or(1.0);
        let at = |h: f64| meets(radius, d, h).0;
        let k = green * factor(97e3) * waves(at(97e3), 32.0, 10).max(0.0);
        let mut c = add(faint, g, k);
        let low = factor(87e3) * waves(at(87e3), 24.0, 20).max(0.0);
        c = add(c, hydroxyl, low * cx.get("strength"));
        c = add(c, sodium, 25.0 * low * cx.get("strength"));
        let k = red * factor(250e3) * waves(at(250e3), 260.0, 30).max(0.0);
        c = add(c, r, k);
        let t = veil.at(d);
        std::array::from_fn(|k| c[k] * t[k])
    };
    let mut parts = stars(cx, 6.5, 6.0)?;
    parts.primitives.extend(fields(cx, seed, 260.0, 90)?);
    parts
        .primitives
        .push(super::heaven::Chart::new(look).dome()?);
    parts
        .primitives
        .push(pane(aim(0.42, -0.5 * PI), (1.75, 1.2), 1100, 0.55, look)?);
    Ok(parts)
}

pub(super) const AIRGLOW: Phenomenon = Phenomenon {
    id: "airglow",
    label: "大気光",
    group: Group::Air,
    terms: &["PH-09-064"],
    about: "昼に日の光で割れた酸素が、夜に高さ 97 km で緑（557.7 nm）、250 km で赤（630 nm）、87 km でヒドロキシルが赤い光を出す。斜めに見る層は厚く、低い空ほど明るい。明るさは代表値、縞は長さを決めた波と乱数。長い露出の写真の見え方で、目にはほとんど色が見えない",
    inputs: &[
        input("strength", "明るさ", "倍", 1.0, 0.0, 5.0),
        LATITUDE,
        SEED,
    ],
    duration: Some(1200.0),
    view: View::new([0.0, 1.7, 0.0], [0.0, 5.4, -10.0], 58.0, Light::Void),
    build: airglow,
};

/// Zodiacal light in units of S10 at 550 nm: sunlight on the dust between the planets. Density
/// `r^-1.3 exp(-4.8 |sin β|^1.3)` (Leinert et al. 1981, fan model); grains scatter forwards into a narrow
/// lobe and otherwise nearly evenly.
pub(super) fn dust_light(elongation: f64, latitude: f64) -> f64 {
    let (sl, cl) = latitude.sin_cos();
    // Angle from the Sun along the ecliptic, from the elongation.
    let along = (elongation.cos() / cl).clamp(-1.0, 1.0).acos();
    let d = v(cl * along.cos(), sl, cl * along.sin());
    let n = 160;
    let mut sum = 0.0;
    for i in 0..n {
        let (a, b) = (f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n));
        let (a, b) = (4.0 * a * a, 4.0 * b * b);
        let s = 0.5 * (a + b);
        // The Sun stands at x = 1, in units of its distance.
        let p = d * s - v(1.0, 0.0, 0.0);
        let r = p.norm();
        let sine = (p.y / r).abs();
        let mu = p.dot(d * -1.0) / r;
        // The light goes on along p and turns towards the eye.
        let phase = 0.35 * hg(0.75, mu) + 0.65 * hg(-0.05, mu);
        sum += r.powf(-1.3) * (-4.8 * sine.powf(1.3)).exp() / (r * r) * phase * (b - a);
    }
    // 202 S10 at a right angle to the Sun in the ecliptic (Leinert et al. 1998, table 16).
    sum * ZODIACAL
}

/// Scale of [`dust_light`]; see the test.
const ZODIACAL: f64 = 3790.0;

fn zodiacal(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let sky = Heaven::clear(cx, 0.03)?;
    // The Sun stands below the horizon; the ecliptic rises from it at the angle `tilt`.
    let down = cx.get("sun").to_radians();
    let sun = aim(down, -0.5 * PI);
    let tilt = cx.get("tilt").to_radians();
    let level = v(1.0, 0.0, 0.0);
    let over = level.cross(sun);
    // Direction of the ecliptic at the Sun, and its pole.
    let line = over * tilt.sin() + level * tilt.cos();
    let line = if line.y < 0.0 { line * -1.0 } else { line };
    let pole = sun.cross(line).normalized();
    let solar: Bands = {
        let mid = sky.sun[7];
        std::array::from_fn(|b| S10 * sky.sun[b] / mid)
    };
    let white = colour(&solar);
    let dusk = sky.chart(2.0, sun);
    let glow = rayleigh_line(557.7);
    let faint = starlight();
    let veil = Veil::new(&sky);
    let radius = sky.radius;
    let look = |d: V| {
        let e = d.dot(sun).clamp(-1.0, 1.0).acos();
        let lat = d.dot(pole).clamp(-1.0, 1.0).asin();
        let z = dust_light(e.max(0.05), lat) * cx.get("dust");
        let k = upper::van_rhijn_factor(d.y.max(0.0).asin(), 97e3, radius).unwrap_or(1.0);
        let c = add(add(faint, white, z), glow, 120.0 * k);
        let t = veil.at(d);
        let c = std::array::from_fn(|k| c[k] * t[k]);
        add(c, dusk.at(d), 1.0)
    };
    let mut parts = stars(cx, 6.8, cx.get("sidereal"))?;
    parts.primitives.extend(fields(cx, seed, 200.0, 60)?);
    parts
        .primitives
        .push(super::heaven::Chart::new(look).dome()?);
    Ok(parts)
}

pub(super) const ZODIACAL_LIGHT: Phenomenon = Phenomenon {
    id: "zodiacal_light",
    label: "黄道光",
    group: Group::Space,
    terms: &["PH-18-041"],
    about: "惑星の間に漂う塵が太陽の光を散らし、日が沈んで暗くなった後の西の空に、黄道に沿った淡い光の円錐が立つ。塵の濃さの式に沿って視線の上で光を足す。星の位置は乱数で、本物の星座ではない",
    inputs: &[
        input("sun", "太陽の高さ", "°", -19.0, -40.0, -14.0),
        input("tilt", "黄道の立つ角度", "°", 74.0, 10.0, 90.0),
        input("dust", "塵の量", "倍", 1.0, 0.0, 10.0),
        input("sidereal", "恒星時", "時", 8.0, 0.0, 24.0),
        LATITUDE,
        SEED,
    ],
    duration: None,
    view: View::new([0.0, 1.7, 0.0], [0.0, 7.2, -10.0], 72.0, Light::Void),
    build: zodiacal,
};

fn sprites(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5B21);
    let moment = cx.get("charge") * 1e3;
    let source = cx.si("atmos.upper_and_chemistry.tle_source_height")?;
    let limit = cx.si("atmos.upper_and_chemistry.tle_threshold")? * 1e21;
    let us = echo_atmos::UsStandardAtmosphere::us1976().map_err(text)?;
    let k = cx.si("const.k_B")?;
    let thin = |z: f64| -> Result<f64, String> {
        let s = us
            .state_at_geometric(echo_atmos::GeometricAltitude::new(Length::new(z)))
            .map_err(text)?;
        Ok(s.pressure.value() / (k * s.temperature.value()))
    };
    // Field of the charge that the flash has taken away, against the field that tears air apart.
    let strength = |z: f64| -> Result<f64, String> {
        let e = upper::sprite_electric_field(moment, source, z).map_err(text)?;
        Ok(upper::reduced_field_td(e, thin(z)?))
    };
    let mut start = None;
    for i in 0..60 {
        let z = 50e3 + 600.0 * f64::from(i);
        if strength(z)? > limit {
            start = Some(z);
            break;
        }
    }
    let start = start.ok_or("稲妻が運んだ電気が足りず、上空の空気が光らない")?;
    // Filaments go on downwards in a tenth of the field.
    let mut bottom = start;
    while bottom > 40e3 && strength(bottom)? > 0.12 * limit {
        bottom -= 500.0;
    }
    let far = cx.get("distance") * 1e3;
    // The Earth is round: far things stand lower.
    let sink = far * far / (2.0 * cx.si("env.planet.mean_radius")?);
    let ms = cx.time * 1e3;
    let grown = ((ms - 0.5) / 3.0).clamp(0.0, 1.0);
    let fade = (-(ms - 4.0).max(0.0) / 6.0).exp();
    let half = v(34e3, 0.0, 16e3);
    let (lo, hi) = (v(-half.x, bottom - 3e3, -half.z), v(half.x, 90e3, half.z));
    let dims = [272usize, 176, 80];
    let cell = [
        (hi.x - lo.x) / dims[0] as f64,
        (hi.y - lo.y) / dims[1] as f64,
        (hi.z - lo.z) / dims[2] as f64,
    ];
    // Threads as chains of points with a brightness and a width.
    let mut dots: Vec<(V, f64, f64)> = Vec::new();
    let count = cx.count("count") as u32;
    let mut thread = |from: V, to: V, weight: (f64, f64), wide: (f64, f64), k: u64| {
        let long = (to - from).norm();
        let n = (long / 180.0) as usize + 2;
        for i in 0..n {
            let q = i as f64 / (n - 1) as f64;
            let sway = v(
                noise(seed + k, v(q * long / 6e3, 0.0, 0.0), 3),
                0.0,
                noise(seed + k + 1, v(q * long / 5e3, 0.0, 0.0), 3),
            ) * (0.11 * long * q);
            let w = weight.0 + (weight.1 - weight.0) * q;
            let beads = 1.0 + 0.8 * noise(seed + k + 2, v(q * long / 900.0, 0.0, 0.0), 2);
            dots.push((
                from + (to - from) * q + sway,
                w * beads * long / n as f64,
                wide.0 + (wide.1 - wide.0) * q,
            ));
        }
    };
    for i in 0..count {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (r, a) = (25e3 * u(0).sqrt(), 2.0 * PI * u(1));
        let at = v(1.15 * r * a.cos(), 0.0, 0.5 * r * a.sin());
        let size = 0.35 + 0.95 * u(2) * u(4).sqrt();
        let mid = start - 2e3 + 4e3 * u(3);
        let top = mid + 9e3 * size;
        let end = mid - (mid - bottom) * size.min(1.0) * grown;
        let key = 100 * u64::from(i);
        thread(
            at + v(0.0, mid, 0.0),
            at + v(0.0, top, 0.0),
            (1.0, 0.35),
            (420.0, 900.0),
            key,
        );
        thread(
            at + v(0.0, mid, 0.0),
            at + v(0.0, end, 0.0),
            (1.0, 0.15),
            (380.0, 200.0),
            key + 3,
        );
        for j in 0..9u32 {
            let w = |k| rng.uniform_f64(i, 1 + j, k);
            let b = 2.0 * PI * w(0);
            let out = v(b.cos(), 0.0, b.sin());
            // Branches that spread upwards, roots downwards.
            let foot = mid + 3e3 * (w(1) - 0.3);
            let tip = at
                + v(0.0, foot + 9e3 * size * (0.5 + 0.6 * w(2)), 0.0)
                + out * (4.5e3 * size * w(3));
            thread(
                at + v(0.0, foot, 0.0),
                tip,
                (0.45, 0.05),
                (330.0, 800.0),
                key + 10 + 7 * u64::from(j),
            );
            let low = foot - (foot - bottom) * size.min(1.0) * (0.35 + 0.6 * w(4)) * grown;
            let tip = at + v(0.0, low, 0.0) + out * (5e3 * size * w(5));
            thread(
                at + v(0.0, foot, 0.0),
                tip,
                (0.4, 0.05),
                (260.0, 160.0),
                key + 12 + 7 * u64::from(j),
            );
        }
    }
    let slabs: Vec<Vec<f64>> = (0..dims[2])
        .into_par_iter()
        .map(|kz| {
            let mut slab = vec![0.0; dims[0] * dims[1]];
            let z = lo.z + (kz as f64 + 0.5) * cell[2];
            for (p, w, wide) in &dots {
                let s = wide.max(0.75 * cell[0]);
                let dz = (z - p.z) / s.max(0.75 * cell[2]);
                if dz.abs() > 3.0 {
                    continue;
                }
                let area = (2.0 * PI).powf(1.5) * s * s * s.max(0.75 * cell[2]);
                let range = |c: f64, l: f64, h: f64, n: usize| {
                    let a = ((c - 3.0 * s - l) / h).floor().max(0.0) as usize;
                    let b = ((c + 3.0 * s - l) / h).ceil().max(0.0) as usize;
                    a.min(n)..b.min(n)
                };
                for j in range(p.y, lo.y, cell[1], dims[1]) {
                    let dy = (lo.y + (j as f64 + 0.5) * cell[1] - p.y) / s;
                    for i in range(p.x, lo.x, cell[0], dims[0]) {
                        let dx = (lo.x + (i as f64 + 0.5) * cell[0] - p.x) / s;
                        slab[j * dims[0] + i] +=
                            w / area * (-0.5 * (dx * dx + dy * dy + dz * dz)).exp();
                    }
                }
            }
            slab
        })
        .collect();
    let threads = slabs.concat();
    // Diffuse disk above, where the field first wins: brief and dim.
    let halo = |p: V| {
        let z = p.y;
        let r = p.x.hypot(p.z) / 24e3;
        (-((z - start - 5e3) / 3e3).powi(2) - r * r).exp() * (-(ms - 0.7).max(0.0) / 1.2).exp()
    };
    let node = |i: usize| {
        lo + v(
            (i % dims[0]) as f64 * cell[0],
            (i / dims[0] % dims[1]) as f64 * cell[1],
            (i / (dims[0] * dims[1])) as f64 * cell[2],
        )
    };
    let red: Vec<f64> = threads
        .par_iter()
        .enumerate()
        .map(|(i, t)| {
            let p = node(i);
            // Collisions put out the red bands below about 53 km, where the blue ones take over.
            t * 2.5e6 * (1.0 - 0.6 * (-(p.y - 45e3) / 8e3).exp().min(1.0)) + 0.05 * halo(p)
        })
        .collect();
    let blue: Vec<f64> = threads
        .par_iter()
        .enumerate()
        .map(|(i, t)| t * 2.5e6 * (-(node(i).y - 45e3).max(0.0) / 12e3).exp())
        .collect();
    let grid = |values: Vec<f64>| {
        Lattice::new(v(0.0, 0.0, 0.0), Length::new(1.0), dims, values)
            .map(Arc::new)
            .map_err(text)
    };
    let (red, blue) = (grid(red)?, grid(blue)?);
    let gauss = |nm: f64, c: f64, w: f64| (-0.5 * ((nm - c) / w).powi(2)).exp();
    // Bands of nitrogen: first positive in the red, second positive and N2+ in the blue.
    let bright = 0.5 * fade * grown.max(0.2);
    let warm = rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        bright
            * (0.35 * gauss(nm, 590.0, 14.0)
                + gauss(nm, 660.0, 16.0)
                + 1.1 * gauss(nm, 750.0, 20.0)
                + 0.12 * gauss(nm, 430.0, 14.0))
    });
    let cold = rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        0.22 * bright
            * (gauss(nm, 391.0, 6.0) + gauss(nm, 428.0, 6.0) + 0.5 * gauss(nm, 405.0, 6.0))
    });
    let map = echo_light::integrator::extended::ToLocal {
        linear: echo_core::math::Mat3::from_rows([
            [1.0 / cell[0], 0.0, 0.0],
            [0.0, 1.0 / cell[1], 0.0],
            [0.0, 0.0, 1.0 / cell[2]],
        ]),
        translation: v(
            -lo.x / cell[0],
            (sink - lo.y) / cell[1],
            (far - lo.z) / cell[2],
        ),
    };
    let glow = cloud((*red).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(red, warm))
        .with_emission(VolumeEmission::Field(blue, cold))
        .placed(&map);
    // The top of the storm shines with the flashes inside.
    let (w, h) = (55e3, 13e3);
    let tower = |p: V| {
        let q = v(p.x, 0.0, p.z + far);
        let top = h * (0.75 + 0.3 * noise(seed + 7, q * (1.0 / 14e3), 4));
        let lump = noise(seed + 8, v(p.x, p.y + sink, p.z) * (1.0 / 3.5e3), 4);
        let edge = 1.0 - (p.x / w).powi(2);
        ((top * edge - p.y - sink) / 700.0 + 1.3 * lump).clamp(0.0, 1.0)
    };
    let storm = stretched(
        (v(-w, -sink, -far - 12e3), v(w, h + 2e3 - sink, -far + 12e3)),
        [220, 60, 50],
        tower,
        flat(0.0),
        flat(1.2e-3),
        phases::hg(0.4)?,
    )?;
    let lamp = |x: f64, y: f64, r: f64, k: f64| {
        let glow = k * fade / (r * r);
        echo_light::integrator::Primitive::new(
            echo_light::geometry::Shape::Sphere(echo_light::geometry::Sphere::new(
                v(x, y - sink, -far),
                r,
            )),
            echo_light::integrator::Material::lambertian(flat(0.0))
                .with_emission_spectrum(rgb::sampled(|l| glow * rgb::d65(l))),
        )
    };
    let sky = Heaven::clear(cx, 0.03)?;
    let veil = Veil::new(&sky);
    let (faint, line) = (starlight(), rayleigh_line(557.7));
    let radius = sky.radius;
    let look = |d: V| {
        let k = upper::van_rhijn_factor(d.y.max(0.0).asin(), 97e3, radius).unwrap_or(1.0);
        let (c, t) = (add(faint, line, 120.0 * k), veil.at(d));
        std::array::from_fn(|k| c[k] * t[k])
    };
    let mut parts = stars(cx, 6.0, 3.0)?;
    parts.primitives.extend(fields(cx, seed, 40.0, 60)?);
    parts
        .primitives
        .push(super::heaven::Chart::new(look).dome()?);
    parts.primitives.push(lamp(-9e3, 8.5e3, 900.0, 6e5));
    parts.primitives.push(lamp(14e3, 7.0e3, 700.0, 2.5e5));
    parts.volumes = vec![storm, glow];
    Ok(parts)
}

pub(super) const SPRITES: Phenomenon = Phenomenon {
    id: "sprites",
    label: "スプライト",
    group: Group::Electric,
    terms: &["PH-09-063"],
    about: "強い稲妻が雲の電気を地面へ運ぶと、薄い上空の空気が電場に負けて、一瞬赤く光る。光り始める高さと下に伸びる高さは、電場と空気の濃さから計算する。筋の場所と枝は乱数、窒素の光の強さは代表的な明るさに合わせた。長い露出の写真の見え方",
    inputs: &[
        input(
            "charge",
            "稲妻の電荷モーメント",
            "C km",
            1200.0,
            100.0,
            5000.0,
        ),
        input("distance", "嵐までの距離", "km", 230.0, 120.0, 270.0),
        input("count", "柱の数", "本", 11.0, 1.0, 40.0),
        LATITUDE,
        SEED,
    ],
    duration: Some(0.012),
    view: View::new([0.0, 1.7, 0.0], [0.0, 3.8, -10.0], 31.0, Light::Void),
    build: sprites,
};

/// Reflectance of the face of the Moon relative to its mean at a point with the coordinates (east, north,
/// towards the Earth): the dark seas at their places as rounded spots, the rays of Tycho and Copernicus,
/// and fine mottling.
fn face(n: V) -> f64 {
    // Latitude, longitude, radius in degrees (rounded from maps).
    const SEAS: [(f64, f64, f64); 15] = [
        (33.0, -16.0, 18.0),
        (28.0, 17.0, 11.0),
        (8.0, 31.0, 13.0),
        (17.0, 59.0, 7.5),
        (-5.0, 51.0, 10.0),
        (-15.0, 35.0, 5.5),
        (-20.0, -16.0, 10.0),
        (-24.0, -39.0, 6.5),
        (20.0, -55.0, 15.0),
        (2.0, -48.0, 14.0),
        (40.0, -60.0, 10.0),
        (-9.0, -23.0, 8.0),
        (7.0, -30.0, 9.0),
        (13.0, 4.0, 4.5),
        (57.0, -5.0, 5.0),
    ];
    let at = |lat: f64, lon: f64| {
        let ((a, b), (c, d)) = (lat.to_radians().sin_cos(), lon.to_radians().sin_cos());
        v(b * c, a, b * d)
    };
    let shore = 0.13 * noise(90, n * 4.0, 6) + 0.05 * noise(89, n * 17.0, 4);
    let mut land: f64 = 1.0;
    for (lat, lon, r) in SEAS {
        let e = n.dot(at(lat, lon)).clamp(-1.0, 1.0).acos() - r.to_radians() + shore;
        land = land.min((e / 0.075 + 0.5).clamp(0.0, 1.0));
    }
    let land = land * land * (3.0 - 2.0 * land);
    let mut c = 0.60 + 0.14 * noise(88, n * 5.0, 4) * (1.0 - land) + 0.48 * land;
    c *= 1.0 + 0.16 * noise(91, n * 11.0, 5) + 0.10 * noise(92, n * 45.0, 3);
    for (lat, lon, long, k) in [
        (-43.0, -11.0, 0.85, 0.35),
        (10.0, -20.0, 0.32, 0.3),
        (24.0, -47.0, 0.2, 0.5),
    ] {
        let o = at(lat, lon);
        let e = n.dot(o).clamp(-1.0, 1.0).acos();
        let east = v(0.0, 1.0, 0.0).cross(o).normalized();
        let a = (n - o).dot(east).atan2((n - o).dot(o.cross(east)));
        let streak = (2.4 * noise(93, v(7.0 * a.cos(), 7.0 * a.sin(), lat + 2.0 * e), 4)).max(0.0);
        c += k * streak * (1.0 - e / long).max(0.0) + 0.5 * k * (-(e / 0.05).powi(2)).exp();
    }
    c
}

/// Uneven ground of the Moon at the terminator: the normal tilted by craters and hills.
fn rough(n: V) -> V {
    let h = |p: V| {
        let hole = noise(94, p * 26.0, 3);
        0.0035 * noise(95, p * 9.0, 5) - 0.004 * (hole.abs() * 3.0).min(1.0)
    };
    let e = 0.004;
    let g = |a: V| (h(n + a * e) - h(n - a * e)) / (2.0 * e);
    let s = v(
        g(v(1.0, 0.0, 0.0)),
        g(v(0.0, 1.0, 0.0)),
        g(v(0.0, 0.0, 1.0)),
    );
    (n - (s - n * s.dot(n)) * 1.2).normalized()
}

fn hapke() -> Result<Vec<HapkeParams>, String> {
    let t = moon_table()?;
    let (lo, hi) = t.range_nm();
    (0..BANDS)
        .map(|b| {
            t.params_at(Length::new((wave(b) * 1e9).clamp(lo, hi) * 1e-9))
                .map_err(text)
        })
        .collect()
}

/// Angular radius of the Moon at its mean distance, rad.
fn moon_size(cx: &Cx) -> Result<f64, String> {
    Ok((cx.si("astro.moon.mean_radius")? / cx.si("astro.moon.semi_major_axis")?).asin())
}

fn earthshine(cx: &Cx) -> Result<Parts, String> {
    let sky = Heaven::clear(cx, cx.get("haze"))?;
    let sun = aim(cx.get("sun").to_radians(), -0.5 * PI);
    let c = aim(cx.get("height").to_radians(), -0.5 * PI);
    let size = moon_size(cx)?;
    // Angle Sun–Moon–Earth; the thin crescent of the evening is lit from the west, below.
    let phase = PI - cx.get("age") * 2.0 * PI / 29.530_59;
    let soil = hapke()?;
    let earth: Vec<f64> = (0..BANDS)
        .map(|b| {
            // The Earth is bluer than sunlight: its air and seas (unverified slope).
            let blue = (wave(b) / 550e-9).powf(-0.6);
            earth_irradiance_at_moon(
                sky.sun[b],
                sky.radius,
                cx.si("astro.moon.semi_major_axis")?,
                (cx.get("albedo") * blue).min(1.0),
                phase,
            )
            .map_err(text)
        })
        .collect::<Result<_, _>>()?;
    let right = c.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(c);
    let lean = cx.get("lean").to_radians();
    // Direction to the Sun in the frame (right, up, towards the eye), and the axis of the Moon.
    let to_sun = v(
        phase.sin() * lean.sin(),
        -phase.sin() * lean.cos(),
        phase.cos(),
    );
    let (sa, ca) = (lean - 0.5 * PI).sin_cos();
    let north = |p: V| v(p.x * ca + p.y * sa, p.y * ca - p.x * sa, p.z);
    let left = sky.through(2.0, c.y);
    let chart = sky.chart(2.0, sun);
    let look = |d: V| {
        let base = chart.at(d);
        let (x, y) = (d.dot(right) / size, d.dot(up) / size);
        let r2 = x * x + y * y;
        if r2 >= 1.0 {
            return base;
        }
        let n = v(x, y, (1.0 - r2).sqrt());
        let m = north(n);
        let tone = face(m);
        let bumpy = north_back(rough(m), sa, ca);
        let l: Bands = std::array::from_fn(|b| {
            let q = moon_element_radiance(
                &soil[b],
                bumpy,
                to_sun,
                v(0.0, 0.0, 1.0),
                sky.sun[b],
                earth[b],
            );
            // The shade of the ground itself: nothing where the ball turns away from the Sun.
            q.map_or(0.0, |q| {
                let lit = (n.dot(to_sun) / 0.01 + 0.5).clamp(0.0, 1.0);
                (q.direct * lit + q.earthshine) * tone * left[b]
            })
        });
        add(base, colour(&l), 1.0)
    };
    let primitives = vec![chart.dome()?, pane(c, (0.022, 0.0165), 1200, 0.95, look)?];
    Ok(primitives.into())
}

fn north_back(p: V, sa: f64, ca: f64) -> V {
    v(p.x * ca - p.y * sa, p.y * ca + p.x * sa, p.z)
}

pub(super) const EARTHSHINE: Phenomenon = Phenomenon {
    id: "earthshine",
    label: "地球照の三日月",
    group: Group::Space,
    terms: &["PH-08-116"],
    about: "細い月の暗い側が、地球で跳ね返った日の光で淡く見える。月の土の反射（ハプケの式）と、地球の明るさ、夕空の明るさから計算する。海の場所は本物の緯度と経度を丸めた円で、細かい凹凸は乱数。望遠の眺め",
    inputs: &[
        input("age", "新月からの日数", "日", 2.2, 0.8, 14.0),
        input("sun", "太陽の高さ", "°", -8.0, -40.0, 0.0),
        input("height", "月の高さ", "°", 16.0, 2.0, 80.0),
        input("lean", "照らされた縁の傾き", "°", 28.0, -90.0, 90.0),
        input("albedo", "地球の反射率", "1", 0.3, 0.0, 1.0),
        input("haze", "もやの光学的厚さ", "1", 0.05, 0.0, 1.0),
    ],
    duration: None,
    view: View::new([0.0, 0.0, 0.0], [0.0, 2.867_454, -10.0], 0.85, Light::Void),
    build: earthshine,
};

fn solar_eclipse(cx: &Cx) -> Result<Parts, String> {
    let sky = Heaven::clear(cx, 0.05)?;
    let c = aim(cx.get("height").to_radians(), -0.5 * PI);
    let size = sun_size(cx)?;
    let ratio = cx.get("size");
    let seed = cx.count("seed") as u64;
    let right = c.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(c);
    // The shadow of the Moon runs over the ground: the Moon gains about 0.36" a second on the Sun.
    let speed = 0.36 / 3600.0 * PI / 180.0 / size;
    let gone = speed * (cx.time - 0.5 * ECLIPSE);
    let moon = v(gone * 0.94, gone * 0.34 + cx.get("off"), 0.0);
    let left = sky.through(2.0, c.y);
    // Brightness of the middle of the disk.
    let disk: Bands =
        std::array::from_fn(|b| 1.25 * sky.sun[b] * left[b] / (PI * size.sin().powi(2)));
    let white = colour(&disk);
    let hydrogen = {
        let c = cie1931_2deg().eval(Length::new(656.3e-9));
        xyz_to_linear_srgb(c)
    };
    let strong = white[1] / cie1931_2deg().eval(Length::new(656.3e-9))[1];
    // Light of the sky inside the shadow: about 3e-9 of the disk (order of magnitude), blue as dusk.
    let dusk = add([0.0; 3], [0.35, 0.55, 1.0], 1.6e-9 * white[1]);
    let look = |d: V| {
        let (x, y) = (d.dot(right) / size, d.dot(up) / size);
        let r = x.hypot(y);
        let a = y.atan2(x);
        let mut l = dusk;
        // The Moon with the mountains of its limb.
        let (mx, my) = (x - moon.x, y - moon.y);
        let ma = my.atan2(mx);
        let limb =
            ratio * (1.0 + 1.1e-3 * noise(seed + 5, v(30.0 * ma.cos(), 30.0 * ma.sin(), 0.0), 5));
        let covered = mx.hypot(my) < limb;
        if covered {
            // Earthshine on the dark side of the Moon, far below the corona.
            let n = v(
                mx / ratio,
                my / ratio,
                (1.0 - (mx * mx + my * my) / (ratio * ratio))
                    .max(0.0)
                    .sqrt(),
            );
            return add(l, white, 0.6e-9 * face(n));
        }
        if r < 1.0 {
            let mu = (1.0 - r * r).sqrt();
            return add(l, white, (2.0 + 3.0 * mu) / 5.0);
        }
        // Corona: sunlight on free electrons and dust, by the law of Baumbach (1937).
        let q = r.max(1.0);
        let electrons = 1.425 * q.powi(-7) + 2.565 * q.powi(-17);
        let dust = 0.0532 * q.powf(-2.5);
        // The field of the Sun gathers the electrons in streamers near its equator and in plumes at its
        // poles.
        let north = a - 0.35;
        let fold =
            |k: u64, f: f64, o| noise(seed + k, v(f * north.cos(), f * north.sin(), 0.12 * q), o);
        let equator = north.cos().powi(2);
        let calm = cx.get("activity");
        let belt =
            (equator.powf(1.5) * (1.0 - calm) + calm * (0.5 + 1.2 * fold(1, 2.2, 2))).max(0.0);
        let stream = 0.35 + 1.9 * belt * (1.0 + 1.0 * fold(2, 5.0, 3)).max(0.0);
        let thread = 1.0 + 0.45 * fold(3, 16.0, 5) * (0.4 + 0.6 * (1.0 - equator));
        let k = 1e-6 * (electrons * stream * thread.max(0.1) + dust * (0.5 + 0.8 * belt));
        l = add(l, white, k);
        // Chromosphere, 2000 km deep, and tongues of gas in the red light of hydrogen.
        let deep = 2.9e-3;
        let tongue = {
            let n = noise(seed + 9, v(7.0 * a.cos(), 7.0 * a.sin(), 0.0), 4);
            (0.09 * (n - 0.42)).max(0.0) * 3.0
        };
        let red = (-(r - 1.0) / deep).exp() * 4e-5
            + if r - 1.0 < tongue {
                5e-6 * (1.0 + 0.8 * noise(seed + 10, v(x, y, 0.0) * 90.0, 3))
            } else {
                0.0
            };
        add(l, hydrogen, red * strong)
    };
    let primitives = vec![pane(c, (0.036, 0.027), 1400, 0.95, look)?];
    Ok(primitives.into())
}

const ECLIPSE: f64 = 240.0;

pub(super) const SOLAR: Phenomenon = Phenomenon {
    id: "solar_eclipse",
    label: "皆既日食",
    group: Group::Space,
    terms: &["PH-18-052"],
    about: "月が太陽の円盤をちょうど隠すと、百万分の一の明るさのコロナと、水素の赤い縁が見える。始めと終わりは月の縁の谷から日が漏れる。月の動きと、測られたコロナの明るさの式で計算する。コロナの筋、赤い炎、月の縁の凹凸の形は乱数。望遠の眺め",
    inputs: &[
        input(
            "size",
            "月と太陽の見かけの大きさの比",
            "1",
            1.028,
            0.9,
            1.08,
        ),
        input("off", "中心のずれ（太陽の半径の比）", "1", 0.004, 0.0, 2.0),
        input("activity", "太陽の活動", "1", 0.25, 0.0, 1.0),
        input("height", "太陽の高さ", "°", 40.0, 5.0, 85.0),
        SEED,
    ],
    duration: Some(ECLIPSE),
    view: View::new([0.0, 0.0, 0.0], [0.0, 8.390_996, -10.0], 1.35, Light::Void),
    build: solar_eclipse,
};

/// Light of the Sun at the distance of the Moon behind the Earth, relative to full sunlight, against the
/// distance from the axis of the shadow (steps of [`Umbra::STEP`]).
pub(super) struct Umbra {
    rings: Vec<Bands>,
}

impl Umbra {
    const STEP: f64 = 1.0e5;

    /// Rays that graze the Earth are bent into its shadow by the air, which takes away their blue light
    /// (Link 1969, *Eclipse Phenomena in Astronomy*). Clouds hide the share `cloudy` of the lowest 7 km.
    pub(super) fn new(cx: &Cx, sky: &Heaven, cloudy: f64) -> Result<Self, String> {
        let air = Bent::new(cx, 0.0, 1.0)?;
        let far = cx.si("astro.moon.semi_major_axis")?;
        let n = refractivity(550e-9);
        // Bending of a ray whose lowest point is at a height, and the light that is left.
        let heights: Vec<f64> = (0..400).map(|i| 250.0 * f64::from(i)).collect();
        let table: Vec<(f64, Bands)> = heights
            .iter()
            .map(|&z| {
                let bend = -2.0 * air.outside(z, 0.0, n).unwrap_or(0.0);
                let once = sky.through(z, 0.0);
                let clear = if z < 7e3 { 1.0 - cloudy } else { 1.0 };
                (bend, once.map(|t| t * t * clear))
            })
            .collect();
        let at = |z: f64| {
            let x = z / 250.0;
            let i = x as usize;
            if i + 1 >= table.len() {
                return (0.0, [1.0; BANDS]);
            }
            let f = x - i as f64;
            let (a, b) = (&table[i], &table[i + 1]);
            (
                a.0 * (1.0 - f) + b.0 * f,
                std::array::from_fn(|k| a.1[k] * (1.0 - f) + b.1[k] * f),
            )
        };
        let bins = 160;
        let spread = far * sun_size(cx)?;
        let mut rings = vec![[0.0; BANDS]; bins];
        // Rings of rays, finer where the air bends them.
        let mut z = 0.0;
        while z < 1.6e7 {
            let step = if z < 1e5 { 100.0 } else { 5e4 };
            let mid = z + 0.5 * step;
            let (bend, left) = at(mid);
            let r = sky.radius + mid;
            let land = r - far * bend;
            // Power of the ring, shared by the points of the disk of the Sun and the directions.
            let (points, turns) = (24, 24);
            let power = 2.0 * PI * r * step / f64::from(points * turns);
            for i in 0..points {
                let q = spread * ((f64::from(i) + 0.5) / f64::from(points)).sqrt();
                for j in 0..turns {
                    let a =
                        2.0 * PI * (f64::from(j) + 0.5 + 0.618 * f64::from(i)) / f64::from(turns);
                    let d = (land * land + q * q + 2.0 * land * q * a.cos())
                        .max(0.0)
                        .sqrt();
                    let k = (d / Self::STEP) as usize;
                    if k < bins {
                        (0..BANDS).for_each(|b| rings[k][b] += power * left[b]);
                    }
                }
            }
            z += step;
        }
        for (k, r) in rings.iter_mut().enumerate() {
            let area = PI * Self::STEP * Self::STEP * (2.0 * k as f64 + 1.0);
            r.iter_mut().for_each(|x| *x /= area);
        }
        // The sum over few rays is grainy; light changes slowly over 300 km.
        let raw = rings.clone();
        for (k, ring) in rings.iter_mut().enumerate() {
            let (a, b) = (k.saturating_sub(2), (k + 3).min(bins));
            for (band, x) in ring.iter_mut().enumerate() {
                let (mut s, mut w) = (0.0, 0.0);
                for (j, r) in raw.iter().enumerate().take(b).skip(a) {
                    s += (2 * j + 1) as f64 * r[band];
                    w += (2 * j + 1) as f64;
                }
                *x = s / w;
            }
        }
        Ok(Self { rings })
    }

    pub(super) fn at(&self, distance: f64) -> Bands {
        let x = (distance / Self::STEP - 0.5).clamp(0.0, (self.rings.len() - 1) as f64);
        let i = (x as usize).min(self.rings.len() - 2);
        let f = x - i as f64;
        std::array::from_fn(|b| self.rings[i][b] * (1.0 - f) + self.rings[i + 1][b] * f)
    }
}

fn lunar_eclipse(cx: &Cx) -> Result<Parts, String> {
    let sky = Heaven::clear(cx, 0.05)?;
    let shadow = Umbra::new(cx, &sky, cx.get("cloudy") * 1e-2)?;
    let c = aim(cx.get("height").to_radians(), -0.5 * PI);
    let size = moon_size(cx)?;
    let body = cx.si("astro.moon.mean_radius")?;
    let right = c.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = right.cross(c);
    // The Moon goes through the shadow from west to east at about 0.98 km/s.
    let gone = 980.0 * (cx.time - 0.5 * LUNAR);
    let miss = cx.get("miss") * 1e3;
    let soil = hapke()?;
    let left = sky.through(2.0, c.y);
    let (sa, ca) = cx.get("lean").to_radians().sin_cos();
    let faint = starlight();
    let look = |d: V| {
        let (x, y) = (d.dot(right) / size, d.dot(up) / size);
        let r2 = x * x + y * y;
        if r2 >= 1.0 {
            return faint;
        }
        let n = v(x, y, (1.0 - r2).sqrt());
        let m = v(x * ca + y * sa, y * ca - x * sa, n.z);
        // East is on the left of the sky: the Moon moves to the left.
        let far = (gone - m.x * body).hypot(m.y * body + miss);
        let light = shadow.at(far);
        let tone = face(m);
        // The shadow lies opposite the Sun: sunlight comes along the line of sight.
        let e = n.z.clamp(0.0, 1.0).acos();
        let l: Bands = std::array::from_fn(|b| {
            let f = echo_optmat::regolith::brdf(&soil[b], e, e, 0.01);
            f * n.z * tone * light[b] * sky.sun[b] * left[b]
        });
        add(faint, colour(&l), 1.0)
    };
    let mut parts = Parts::default();
    parts
        .primitives
        .push(pane(c, (0.022, 0.0165), 1200, 0.95, look)?);
    Ok(parts)
}

const LUNAR: f64 = 14_400.0;

pub(super) const LUNAR_ECLIPSE: Phenomenon = Phenomenon {
    id: "lunar_eclipse",
    label: "皆既月食",
    group: Group::Space,
    terms: &["PH-18-052"],
    about: "地球の影に入った月を、地球の縁の空気で曲がった光が赤く照らす。空気が曲げる角度、青い光の散乱、オゾンの吸収を高さごとに計算して、影の中の明るさと色を出す。影の縁の青みはオゾンによる。縁にかかる雲の割合は与える。月の海は本物の場所を丸めた円",
    inputs: &[
        input(
            "miss",
            "影の中心を外れる距離",
            "km",
            1900.0,
            -9000.0,
            9000.0,
        ),
        input("cloudy", "地球の縁で雲が隠す割合", "%", 50.0, 0.0, 100.0),
        input("height", "月の高さ", "°", 45.0, 5.0, 85.0),
        input("lean", "月の軸の傾き", "°", 20.0, -180.0, 180.0),
    ],
    duration: Some(LUNAR),
    view: View::new([0.0, 0.0, 0.0], [0.0, 10.0, -10.0], 0.75, Light::Void),
    build: lunar_eclipse,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn cx() -> Cx<'static> {
        Cx::new(crate::library::params(), &[], &[], 0.0).unwrap()
    }

    /// Brightness along the ecliptic and at its pole against the measured table (Leinert et al. 1998,
    /// table 16, from memory: 1940, 395, 202, 147 and 60 S10; unverified).
    #[test]
    fn zodiacal_light_has_the_measured_brightness() {
        for (e, b, s, wide) in [
            (30.0, 0.0, 1940.0, 0.3),
            (60.0, 0.0, 395.0, 0.25),
            (90.0, 0.0, 202.0, 0.05),
            (120.0, 0.0, 147.0, 0.3),
            (90.0, 90.0, 60.0, 0.5),
        ] {
            let l = dust_light(f64::to_radians(e), f64::to_radians(b) * 0.9999);
            assert!((l / s - 1.0).abs() < wide, "{e} {b}: {l}");
        }
    }

    /// The full shadow has the radius 4600 km at the Moon; inside, the light is red and between a
    /// thousandth and a millionth of sunlight; outside it is whole.
    #[test]
    fn the_shadow_of_the_earth_is_red() {
        let cx = cx();
        let sky = Heaven::clear(&cx, 0.05).unwrap();
        let u = Umbra::new(&cx, &sky, 0.5).unwrap();
        let mid = u.at(1.0e6);
        assert!((1e-7..1e-3).contains(&mid[8]), "{:e}", mid[8]);
        assert!(mid[13] > 20.0 * mid[3], "{mid:?}");
        let far = u.at(1.1e7);
        assert!((far[8] - 1.0).abs() < 0.03, "{}", far[8]);
        assert!(u.at(4.2e6)[8] < 0.02 && u.at(5.6e6)[8] > 0.05);
        // Ozone leaves the rim of the shadow bluer than its middle.
        let rim = u.at(4.3e6);
        assert!(rim[3] / rim[13] > 3.0 * mid[3] / mid[13]);
    }

    /// 250 rayleighs of the green line are 7.1e-8 W/(m² sr), and `Y` is that times `V(557.7 nm) ≈ 0.995`.
    #[test]
    fn a_rayleigh_is_a_rayleigh() {
        let c = rayleigh_line(557.7);
        let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!((250.0 * y / 7.09e-8 - 0.997).abs() < 0.02, "{y:e}");
    }

    /// The line of sight at the height of the clouds: straight up it is the height itself.
    #[test]
    fn sight_lines_meet_the_layer() {
        let r = 6.371e6;
        let (flat, p) = meets(r, v(0.0, 1.0, 0.0), 83e3);
        assert!(flat.norm() < 1.0 && (p.norm() - r - 83e3).abs() < 1.0);
        // At the horizon it is √(2Rh) away, 1030 km.
        let (flat, _) = meets(r, v(1.0, 0.0, 0.0), 83e3);
        assert!((flat.x / 1.024e6 - 1.0).abs() < 0.02, "{}", flat.x);
    }
}
