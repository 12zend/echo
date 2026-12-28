//! The whole Earth from far away: land and sea by the procedure of `echo-geo`, climate belts, and clouds
//! that follow the great circulation.
//!
//! The planet stands with its centre at the origin. The map is drawn in the frame of the planet, with `y`
//! along its axis; the axis leans towards the Sun by the declination of the day.
//!
//! Terms: PH-09-040, PH-09-042, PH-18-054

use std::f64::consts::PI;

use echo_atmos::global_circulation::{
    beta_parameter, hadley_streamfunction, stationary_wavenumber, two_stream_layer,
};
use echo_core::units::{Dimensionless, Length};
use echo_geo::terrain::{TerrainModel, TerrainParams};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::texture::Wrap;
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use super::orbit::{
    Globe, clean, covered, dry, lot, mix, painted, profile, ramp, rough, tint, tone, waves, wet,
};
use super::{SEED, text};
use crate::gallery::{Light, View};
use crate::shapes::{V, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, library};

/// Latitude, rad, of the Sun at noon on the day `day` of the year (day 80 is the equinox).
///
/// Terms: PH-18-054
fn declination(tilt: f64, day: f64) -> f64 {
    (tilt.sin() * (2.0 * PI * (day - 80.0) / 365.25).sin()).asin()
}

/// Turns `p` about the unit vector `axis` by `angle`.
fn turned(p: V, axis: V, angle: f64) -> V {
    let (s, c) = angle.sin_cos();
    p * c + axis.cross(p) * s + axis * (axis.dot(p) * (1.0 - c))
}

/// Direction of a place on the planet.
fn place(lat: f64, lon: f64) -> V {
    v(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin())
}

/// Table over longitude (repeats) and latitude, linear between its nodes.
struct Chart {
    n: [usize; 2],
    values: Vec<f32>,
}

impl Chart {
    fn new(n: [usize; 2], f: impl Fn(V) -> f64 + Sync) -> Self {
        let values = (0..n[0] * n[1])
            .into_par_iter()
            .map(|k| {
                let lon = 2.0 * PI * (k % n[0]) as f64 / n[0] as f64;
                let lat = PI * ((k / n[0]) as f64 / (n[1] - 1) as f64 - 0.5);
                f(place(lat, lon)) as f32
            })
            .collect();
        Self { n, values }
    }

    fn at(&self, lat: f64, lon: f64) -> f64 {
        let x = (lon / (2.0 * PI)).rem_euclid(1.0) * self.n[0] as f64;
        let y = ((lat / PI + 0.5) * (self.n[1] - 1) as f64).clamp(0.0, (self.n[1] - 1) as f64);
        let (i, j) = (x as usize % self.n[0], (y as usize).min(self.n[1] - 2));
        let (f, g) = (x - x.floor(), y - j as f64);
        let t = |i: usize, j: usize| f64::from(self.values[j * self.n[0] + i % self.n[0]]);
        (t(i, j) * (1.0 - f) + t(i + 1, j) * f) * (1.0 - g)
            + (t(i, j + 1) * (1.0 - f) + t(i + 1, j + 1) * f) * g
    }
}

/// A low of the middle latitudes that winds the clouds up.
struct Low {
    at: V,
    /// +1 north, −1 south of the equator.
    side: f64,
    /// Length, km, and the angle that its middle has turned by.
    size: f64,
    turn: f64,
}

/// Sea ice, snow and plants of one season.
struct Season {
    /// −1 in the northern winter, 1 in the northern summer; it lags the Sun by a month.
    warm: f64,
    /// Latitude of the rising air near the equator, rad.
    rise: f64,
}

struct World {
    radius: f64,
    heights: Chart,
    season: Season,
    lows: Vec<Low>,
    seed: u64,
    /// Half width of the belt between the rising air and the deserts, rad.
    belt: f64,
    /// Measured colours of sand, the mud of a dry lake, basalt, damp earth, grass, forest and snow.
    tones: [[f64; 3]; 7],
}

/// What lies at a place.
struct Spot {
    colour: [f64; 3],
    land: bool,
}

impl World {
    fn new(cx: &Cx, day: f64) -> Result<Self, String> {
        let seed = cx.count("seed") as u64;
        let radius = Globe::new(cx)?.radius;
        let model = TerrainModel::new(seed + 11, 40, &TerrainParams::earth());
        let heights = Chart::new([720, 361], |p| model.elevation([p.x, p.z, p.y]).value());
        let warm = (2.0 * PI * (day - 80.0 - 30.0) / 365.25).sin()
            * (cx.si("env.planet.axial_tilt")?.sin() / 23.44f64.to_radians().sin());
        // Waves of the jet that stand still: their number around the planet follows from the wind.
        let lat = 50f64.to_radians();
        let beta = beta_parameter(
            cx.param("env.planet.angular_velocity")?,
            Length::new(radius),
            Dimensionless::new(lat),
        )
        .map_err(text)?;
        let (k, _) = stationary_wavenumber(beta, cx.get("jet")).map_err(text)?;
        let around = (k * radius * lat.cos()).round().max(1.0);
        let mut lows = Vec::new();
        for side in [1.0, -1.0] {
            // Lows sit in the troughs, with some more between them.
            let count = (1.6 * around).round() as i64;
            for i in 0..count {
                let u = |k| lot(seed + 5, i, if side > 0.0 { 1 } else { 2 }, k);
                // They move east with some 10 m/s.
                let pace = 10.0 / (radius * lat.cos());
                let lon = 2.0 * PI * (i as f64 + 0.7 * u(0)) / count as f64 + pace * cx.time;
                let bend = 6.0 * (around * lon).cos();
                let lat = side * (52.0 + bend + 9.0 * (u(1) - 0.5)).to_radians();
                lows.push(Low {
                    at: place(lat, lon),
                    side,
                    size: 560.0 + 420.0 * u(2),
                    turn: 1.3 + 1.7 * u(3) + 0.8e-5 * cx.time,
                });
            }
        }
        let sample = |id: &str| library::surface(id).map(|s| tone(&s));
        let tones = [
            sample("sand_del2_dry")?,
            sample("soil_playa_mud_2001")?,
            sample("rock_basalt_fresh")?,
            sample("sand_del2_wet")?,
            sample("grass_lawn_green")?,
            sample("canopy_spruce_forest")?,
            sample("snow_melting_mSnw01a")?,
        ];
        Ok(Self {
            tones,
            radius,
            heights,
            season: Season {
                warm,
                rise: (4.0 + 6.0 * warm).to_radians(),
            },
            lows,
            seed,
            belt: 30f64.to_radians(),
        })
    }

    fn noise(&self, k: u64, p: V, size: f64, octaves: u32, keep: f64) -> f64 {
        rough(
            self.seed + k,
            p * (6371.0 / size) + v(17.0, 17.0, 17.0),
            octaves,
            keep,
        )
    }

    /// Air that rises (above 0) or sinks at a latitude: the slope of the stream function of the two cells
    /// beside the equator, and the rising air of the middle latitudes.
    fn rising(&self, lat: f64) -> f64 {
        let d = (lat - self.season.rise).abs();
        let psi = |x: f64| hadley_streamfunction(x.max(0.0), 0.5, 1.0, self.belt, 1.0);
        let h = 0.01;
        let cell = if d < self.belt {
            (psi(d + h) - psi((d - h).max(0.0))) / (h + h.min(d)) * self.belt / PI
        } else {
            0.0
        };
        let storm = (-((lat.abs() - 54f64.to_radians()) / 0.20).powi(2)).exp();
        cell + 0.75 * storm
    }

    fn spot(&self, p: V, lat: f64, lon: f64) -> Spot {
        let s = &self.season;
        let deg = lat.to_degrees();
        let half = lat.signum();
        let fine = self.noise(20, p, 420.0, 8, 0.56);
        let h = self.heights.at(lat, lon) + 420.0 * fine;
        let land = h > 0.0;
        let far = lat.sin().abs();
        // Temperature at the sea level, °C, for the year and for the season.
        let mean = 28.0 - 50.0 * far.powf(2.3);
        let patch = self.noise(21, p, 900.0, 6, 0.55);
        if !land {
            let t = mean + 4.0 * far * half * s.warm + 3.0 * patch;
            let shelf = ramp(-350.0, 0.0, h);
            let rich =
                0.06 + 0.5 * ramp(38.0, 60.0, deg.abs()) * (1.0 + patch) + 1.4 * shelf * shelf;
            let water = tint(rich, 0.012 * shelf);
            let ice = ramp(-10.0, -14.5, t + 3.0 * fine);
            let floes = 0.62 - 0.12 * self.noise(22, p, 160.0, 5, 0.6);
            return Spot {
                colour: mix(water, [0.97 * floes, floes, 1.02 * floes], ice),
                land: ice > 0.5,
            };
        }
        let up = h.max(0.0) / 1000.0;
        let t = mean + 21.0 * far * half * s.warm - 6.0 * up + 3.0 * patch;
        // Rain follows the rising air; the belts of sinking air are dry.
        let wet = 0.46 + 0.42 * self.rising(lat - 0.5 * s.rise) + 0.42 * patch;
        let green = ramp(0.22, 0.62, wet);
        let [sand, soil, rock, damp, grass, trees, snowy] = self.tones;
        let sand = mix(soil, sand, ramp(-0.4, 0.5, fine));
        let stone = mix(rock, soil, 0.35);
        let bare = mix(
            sand,
            stone,
            ramp(-0.1, 0.7, 0.6 * up + self.noise(23, p, 240.0, 6, 0.6)),
        );
        // Plants fade when it is cold or dry.
        let alive = ramp(-4.0, 13.0, t);
        // Where plants grow the earth is damp and dark, not the bright mud of the dry lakes.
        let steppe = mix(damp, grass, 0.25 + 0.45 * alive);
        let forest = mix(mix(damp, trees, 0.6), trees, alive);
        let plants = mix(steppe, forest, ramp(0.45, 0.85, wet + 0.2 * fine));
        let tundra = mix(mix(rock, damp, 0.4), grass, 0.2);
        let ground = mix(
            bare,
            mix(tundra, plants, ramp(-9.0, 1.0, mean - 4.0 * up)),
            green,
        );
        // Snow lies where the month is colder than the freezing point; forests hide a part of it.
        let snow = ramp(1.0, -7.0, t + 2.0 * fine);
        let cover = snow * (1.0 - 0.45 * green * ramp(0.45, 0.8, wet) * ramp(-24.0, -6.0, t));
        Spot {
            colour: mix(ground, snowy, cover),
            land: true,
        }
    }

    /// Optical depth of the clouds over a place.
    fn clouds(&self, p: V, lat: f64, land: bool) -> f64 {
        let mut q = p;
        // Clouds live for hours, the storms for days: the shapes of the clouds are turned less.
        let mut young = p;
        let mut front: f64 = 0.0;
        let mut gap: f64 = 0.0;
        for low in &self.lows {
            let c = low.at.dot(p);
            if c < 0.75 {
                continue;
            }
            let r = c.min(1.0).acos() * 6371.0;
            let x = (r / low.size).max(1e-6);
            // The whirl of the middle-latitude storm, one turn of `turn` in its middle.
            let turn = low.turn * x.tanh() / (x * x.cosh().powi(2));
            q = turned(q, low.at, -low.side * turn);
            young = turned(young, low.at, -0.12 * low.side * turn);
            let own = turned(p, low.at, -low.side * turn);
            let east = v(-low.at.z, 0.0, low.at.x) * -1.0;
            let east = east.normalized();
            let north = low.at.cross(east).normalized();
            let (a, b) = (own.dot(east) * 6371.0, own.dot(north) * 6371.0 * low.side);
            let b = b + 110.0 * self.noise(30, own, 900.0, 5, 0.55) + 0.18 * a.abs();
            let wide = 240.0 + 760.0 * ramp(-700.0, 300.0, a);
            let rag = 130.0 * self.noise(31, own, 210.0, 6, 0.62)
                + 330.0 * self.noise(39, young, 420.0, 7, 0.64);
            let belt = ramp(-55.0, 25.0, b + 0.3 * rag) * (1.0 - ramp(0.5 * wide, wide, b + rag));
            let life = 1.0 - ramp(1.6, 3.4, x);
            front = front.max(belt * life);
            // Dry air sinks behind the front.
            gap = gap.max(ramp(-420.0, -120.0, b) * (1.0 - ramp(-90.0, -20.0, b)) * life);
        }
        let deg = lat.to_degrees();
        let rise = self.rising(lat);
        // Long noise bends the belts, short noise tears the clouds.
        let big = self.noise(32, q, 2300.0, 3, 0.5);
        let mid = self.noise(33, v(young.x, 1.9 * young.y, young.z), 900.0, 9, 0.60);
        let fine = self.noise(34, young, 130.0, 6, 0.66);
        let warm = 1.0 - ramp(24.0, 38.0, deg.abs());
        // Towers of the tropics stand in clusters.
        let d = deg - self.season.rise.to_degrees() - 5.0 * big;
        let belt = (-(d / 6.5).powi(2)).exp() + 0.35 * (-(d / 16.0).powi(2)).exp();
        let cluster = ramp(
            0.36,
            1.10,
            0.50 * belt + 1.05 * mid + 0.45 * big + 0.22 * fine,
        );
        let tower = 38.0 * cluster * cluster * warm;
        let anvil = 2.2 * warm * ramp(0.15, 0.9, 0.55 * belt + 0.8 * mid);
        // Sheets of the middle latitudes.
        let sheet = (1.0 - warm)
            * ramp(
                -0.20,
                0.75,
                0.42 * rise + 0.70 * mid + 0.35 * big + 0.10 * fine - 0.3 * gap,
            );
        let wind = 24.0 * front * ramp(-0.95, 0.55, 0.9 * mid + 0.7 * fine + 0.3 * big).powi(2);
        // Low clouds over the cool seas below sinking air, small heaps elsewhere.
        let calm = ramp(0.25, -0.55, rise) * f64::from(u8::from(!land));
        let deck = calm
            * ramp(0.0, 0.45, self.noise(35, p, 2600.0, 3, 0.5) - 0.05)
            * ramp(-0.55, 0.25, self.noise(36, p, 85.0, 5, 0.65) + 0.5 * mid);
        let puff = ramp(
            0.22,
            0.75,
            self.noise(37, p, 60.0, 5, 0.75) + 0.40 * self.noise(38, p, 700.0, 4, 0.6),
        );
        let heaps = puff * if land { 3.0 } else { 6.0 };
        (tower + anvil + 11.0 * sheet * sheet + wind + 7.5 * deck).max(heaps)
    }
}

/// The planet with its air. `lean` turns the frame of the planet into that of the picture.
fn planet(cx: &Cx, world: &World, lean: impl Fn(V) -> V + Sync + Copy) -> Result<Parts, String> {
    let r = world.radius;
    let size = [3200, 1600];
    let at = |u: f64, w: f64| (PI * (0.5 - w), 2.0 * PI * u);
    let more = cx.get("clouds");
    // Light that clouds of the depth `tau` send back, by two streams.
    let bright: Vec<f64> = (0..=400)
        .map(|i| {
            two_stream_layer(1e-6 + 0.25 * f64::from(i), 0.85, 1.0).map_or(0.0, |l| l.reflectance)
        })
        .collect();
    let picture = painted(size, |u, w| {
        let (lat, lon) = at(u, w);
        let p = place(lat, lon);
        let spot = world.spot(p, lat, lon);
        let tau = more * world.clouds(p, lat, spot.land);
        let x = (4.0 * tau).min(399.9);
        let i = x as usize;
        let back = bright[i] + (bright[i + 1] - bright[i]) * (x - i as f64);
        // Light goes through, comes back from the ground, and goes through again.
        let through = 1.0 - back;
        let c = spot
            .colour
            .map(|a| back + through * through * a / (1.0 - back * a));
        let matte = spot.land || back > 0.30;
        [c[0], c[1], c[2], f64::from(u8::from(matte))]
    });
    let ball = |h: f64| move |u: f64, w: f64| lean(place(at(u, w).0, at(u, w).1)) * (r + h);
    let grid = [720, 360];
    let wrap = [Wrap::Repeat, Wrap::Clamp];
    let sea: Vec<[f32; 4]> = picture.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
    let mut primitives = vec![
        covered(
            grid,
            ball(0.0),
            (size, sea),
            wrap,
            (3, 0.5),
            wet(flat(1.0), waves(7.0)?)?,
        )?,
        covered(grid, ball(300.0), (size, picture), wrap, (3, 0.5), dry()?)?,
    ];
    primitives.extend(shells(cx, r)?);
    Ok(Parts {
        primitives,
        ..Parts::default()
    })
}

/// Air of the whole planet as balls inside each other, each with the mean density of its layer. The
/// scattering is even in all directions instead of Rayleigh's, which has the same strength.
fn shells(cx: &Cx, r: f64) -> Result<Vec<Primitive>, String> {
    let air = profile(cx)?;
    let edges = [1e3, 4e3, 9e3, 16e3, 26e3, 45e3];
    let mut low = 0.0;
    let mut out = Vec::new();
    for top in edges {
        let mean = (0..20)
            .map(|i| {
                let h = low + (top - low) * (f64::from(i) + 0.5) / 20.0;
                air.air_number_density_m3(h).unwrap_or(0.0)
            })
            .sum::<f64>()
            / 20.0;
        let medium = MediumSpec::new(flat(0.0), clean(cx, mean)?, 0.0).map_err(text)?;
        out.push((top, medium));
        low = top;
    }
    Ok((0..out.len())
        .map(|i| {
            let glass = Glass::from_function("air", [0.3, 0.9], |_| 1.0);
            let mut m = Material::surface(SpectralSurface::Dielectric {
                glass,
                alpha: 0.0,
                exterior: None,
                scattering: Scattering::Single,
            })
            .with_interior(out[i].1.clone());
            if let Some((_, outside)) = out.get(i + 1) {
                m = m.with_exterior(outside.clone());
            }
            Primitive::new(Shape::Sphere(Sphere::new(V::zero(), r + out[i].0)), m)
        })
        .collect())
}

/// Sun of the two pictures: level with the equator of the picture, this far around.
const NOON: f64 = 62.0;

/// Turns the planet so that the Sun stands over the latitude `sun`, with the longitude `lon` below it.
fn leaned(sun: f64, lon: f64) -> impl Fn(V) -> V + Sync + Copy {
    let a = NOON.to_radians();
    let to = v(a.cos(), 0.0, a.sin());
    let axis = v(0.0, 1.0, 0.0).cross(to);
    move |p| {
        let p = turned(p, v(0.0, 1.0, 0.0), -a - lon);
        turned(p, axis, sun)
    }
}

fn global_clouds(cx: &Cx) -> Result<Parts, String> {
    let world = World::new(cx, cx.get("day"))?;
    let sun = declination(cx.si("env.planet.axial_tilt")?, cx.get("day"));
    let turn = 2.0 * PI * cx.time / 86_164.0;
    planet(
        cx,
        &world,
        leaned(sun, cx.get("longitude").to_radians() - turn),
    )
}

const FACE: View = View::new(
    [0.0, 6.0e6, 41.7e6],
    [0.0, 0.0, 0.0],
    17.6,
    Light::Space(0.0, NOON),
);

pub(super) const GLOBAL_CLOUDS: Phenomenon = Phenomenon {
    id: "global_clouds",
    label: "大気の大循環と雲の帯",
    group: Group::Air,
    terms: &["PH-09-040", "PH-09-042"],
    about: "静止衛星ほど遠くから見た地球。赤道の近くで昇る空気が積乱雲の帯を作り、緯度 30° の辺りで沈む空気が雲を消して砂漠を作る（ハドレー循環）。中緯度では蛇行する西風の谷に低気圧が並び、雲を巻く。昇り降りは流線関数から、波の数は西風の速さと緯度による自転の効果の差から求める。陸と海は乱数の地形で、実際の大陸ではない。雲の厚さは代表値、むらは乱数で、雲は地表に貼った絵。空気の散乱は向きによらないとした",
    inputs: &[
        input("day", "年の初めからの日", "日", 100.0, 0.0, 365.0),
        input("jet", "西風の速さ", "m/s", 16.0, 5.0, 60.0),
        input("clouds", "雲の濃さ", "倍", 1.0, 0.0, 4.0),
        input("longitude", "見る経度", "°", 0.0, -180.0, 180.0),
        SEED,
    ],
    duration: Some(43_200.0),
    view: FACE,
    build: global_clouds,
};

/// Seconds of the picture for one year.
const YEAR: f64 = 24.0;

fn seasonal_earth(cx: &Cx) -> Result<Parts, String> {
    let day = (cx.get("day") + 365.25 * cx.time / YEAR).rem_euclid(365.25);
    // The weather of one day stands for the year; it does not run on.
    let world = World::new(cx, day)?;
    let sun = declination(cx.si("env.planet.axial_tilt")?, day);
    planet(cx, &world, leaned(sun, cx.get("longitude").to_radians()))
}

pub(super) const SEASONAL_EARTH: Phenomenon = Phenomenon {
    id: "seasonal_earth",
    label: "季節で変わる地球",
    group: Group::Air,
    terms: &["PH-18-054"],
    about: "傾いた自転軸のまま太陽を回る地球を、いつも同じ時刻に見る。24 秒で 1 年が過ぎ、太陽の当たる緯度、雪と海氷の広がり、草木の緑、赤道の近くの雲の帯が行き来する。太陽の真下の緯度は軸の傾きと日付から、気温は緯度・高さ・季節の簡単な式から決める。陸と海は乱数の地形で、実際の大陸ではない。雲は 1 日の天気のまま",
    inputs: &[
        input("day", "始まりの日", "日", 0.0, 0.0, 365.0),
        input("clouds", "雲の濃さ", "倍", 1.0, 0.0, 4.0),
        input("jet", "西風の速さ", "m/s", 16.0, 5.0, 60.0),
        input("longitude", "見る経度", "°", 0.0, -180.0, 180.0),
        SEED,
    ],
    duration: Some(YEAR),
    view: FACE,
    build: seasonal_earth,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The Sun stands over the tropics at the solstices and over the equator at the equinoxes.
    #[test]
    fn sun_over_the_seasons() {
        let tilt = 23.44f64.to_radians();
        assert!(declination(tilt, 80.0).abs() < 1e-12);
        let june = declination(tilt, 80.0 + 0.25 * 365.25);
        assert!((june - tilt).abs() < 1e-9);
        // 21 April: 11.8° in the almanac.
        let april = declination(tilt, 111.0).to_degrees();
        assert!((april - 11.8).abs() < 0.5, "{april}");
    }

    /// The lean puts the Sun over the wanted latitude.
    #[test]
    fn planet_leans_to_the_sun() {
        let sun = 0.3;
        let north = leaned(sun, 0.7)(v(0.0, 1.0, 0.0));
        let a = NOON.to_radians();
        let to = v(a.cos(), 0.0, a.sin());
        assert!((north.dot(to) - sun.sin()).abs() < 1e-12);
    }
}
