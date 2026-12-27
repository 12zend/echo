//! The surface of the sea from above: algae in eddies, the edge of the ice, waves inside the water.
//!
//! Terms: PH-10-001, PH-10-002, PH-10-004, PH-09-065, PH-10-012, PH-05-034

use std::f64::consts::PI;

use echo_atmos::global_circulation::ice_albedo_sensitivity;
use echo_core::units::{Density, Dimensionless, Frequency, Quantity, Temperature, Time, Velocity};
use echo_hydro::circulation::beta_plane::rossby_radius;
use echo_hydro::circulation::coriolis_parameter;
use echo_hydro::circulation::geostrophic::geostrophic_velocity;
use echo_hydro::circulation::upwelling::ekman_pumping_velocity;
use echo_hydro::cryosphere::sea_ice::stefan_ice_thickness;
use rayon::prelude::*;

use super::orbit::{Column, Globe, cells, fair, lot, mix, ramp, rough, tint, tone, water, waves};
use super::{SEED, stir, text};
use crate::gallery::{Light, View};
use crate::shapes::v;
use crate::{Cx, Group, Parts, Phenomenon, input, library};

/// Camera of an imaging satellite.
const ABOVE: [f64; 3] = [0.0, 705e3, 0.0];

/// Table over places from `-half` to `half`, linear between its nodes.
pub(super) struct Sheet {
    n: [usize; 2],
    half: [f64; 2],
    values: Vec<[f64; 2]>,
}

impl Sheet {
    pub(super) fn new(half: [f64; 2], step: f64, f: impl Fn(f64, f64) -> [f64; 2] + Sync) -> Self {
        let n = half.map(|a| (2.0 * a / step) as usize + 2);
        let at = |k: usize, i: usize| half[k] * (2.0 * i as f64 / (n[k] - 1) as f64 - 1.0);
        let values = (0..n[0] * n[1])
            .into_par_iter()
            .map(|i| f(at(0, i % n[0]), at(1, i / n[0])))
            .collect();
        Self { n, half, values }
    }

    pub(super) fn at(&self, x: f64, z: f64) -> [f64; 2] {
        let cell = |a: f64, k: usize| {
            let m = (self.n[k] - 1) as f64;
            let x = (0.5 * (a / self.half[k] + 1.0) * m).clamp(0.0, m);
            let i = (x as usize).min(self.n[k] - 2);
            (i, x - i as f64)
        };
        let ((i, f), (j, g)) = (cell(x, 0), cell(z, 1));
        let t = |i: usize, j: usize| &self.values[j * self.n[0] + i];
        std::array::from_fn(|k| {
            (t(i, j)[k] * (1.0 - f) + t(i + 1, j)[k] * f) * (1.0 - g)
                + (t(i, j + 1)[k] * (1.0 - f) + t(i + 1, j + 1)[k] * f) * g
        })
    }
}

/// Mountains, plains and valleys: height (m) at a place (km) `inland` km from the coast.
pub(super) fn country(seed: u64, x: f64, z: f64, inland: f64) -> f64 {
    let p = |l: f64| v(x / l, 0.0, z / l);
    let ridge = 1.0 - (2.4 * rough(seed, p(62.0), 7, 0.52)).abs();
    let big = 0.5 + 0.8 * rough(seed + 1, p(150.0), 3, 0.5);
    let rise = ramp(0.0, 45.0, inland);
    20.0 + 60.0 * ramp(0.0, 6.0, inland) + 1700.0 * rise * big.max(0.05) * ridge.max(0.0).powf(1.4)
}

fn ocean_eddies(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let f = coriolis_parameter(
        cx.param("env.planet.angular_velocity")?,
        cx.get("latitude").to_radians(),
    );
    // Waves on the warm layer run at some 2.5 m/s; the turning of the Earth bends them round within this.
    let bend = rossby_radius(Velocity::new(2.5), f).map_err(text)?.value() / 1e3;
    // Eddies are a few of these wide, and their speed follows from the slope of the sea.
    let size = 3.6 * bend;
    let slope = cx.get("height") * 1e-2 / (0.25 * size * 1e3);
    let (_, speed) = geostrophic_velocity(
        cx.param("env.planet.surface_gravity")?,
        f,
        Dimensionless::new(slope),
        Dimensionless::new(0.0),
    )
    .map_err(text)?;
    let days = cx.get("days") + cx.time / 86_400.0;
    let way = speed.value().abs() / 0.7 * 86_400.0 * days / 1e3;
    let side = 4.0 * size;
    let flow = stir::eddies(seed, 96, (side, size), way, 24)?;
    // The wind along the coast drives the surface water away; water from below takes its place (m/day).
    let rise = ekman_pumping_velocity(
        Quantity::new(cx.get("wind").powi(2) * 1.2 * 1.3e-3 / (2.0 * bend * 1e3)),
        Density::new(1025.0),
        Frequency::new(f.value().abs()),
    )
    .map_err(text)?
    .value()
        * 86_400.0;
    let coast = |x: f64, z: f64| -> f64 {
        // Distance to the coast, km; positive on the sea.
        let w = 34.0 * rough(seed + 30, v(0.0, 0.0, z / 120.0), 2, 0.5)
            + 9.0 * rough(seed + 31, v(x / 22.0, 0.0, z / 22.0), 6, 0.55);
        118.0 + 0.22 * z + w - x
    };
    let half = [300.0, 215.0];
    let origin = Sheet::new(half, 0.75, |x, z| {
        // No water goes through the coast.
        let (mut p, mut q) = (x, z);
        let step = side / 96.0;
        let n = (way / step).ceil().max(1.0) as usize;
        let dt = way / n as f64;
        for i in 0..n {
            let t = way - i as f64 * dt;
            let near = ramp(-4.0, 42.0, coast(p, q));
            let [a, b] = flow.at(p, q, t);
            p -= dt * a * near;
            q -= dt * b * near;
        }
        [p, q]
    });
    let soil = tone(&library::surface("soil_playa_mud_2001")?);
    let grass = tone(&library::surface("canopy_spruce_forest")?);
    let ground = |x: f64, z: f64| -> [f64; 3] {
        let h = country(seed + 40, x, z, -coast(x, z));
        let n = rough(seed + 41, v(x / 40.0, 0.0, z / 40.0), 6, 0.6);
        let fields = lot(seed, (x / 1.3) as i64, (z / 1.1) as i64, 7);
        let green = ramp(-0.5, 0.55, n + 0.35 + h / 2400.0);
        let dry = soil.map(|c| c * (1.0 + 0.24 * n + 0.2 * (fields - 0.5)));
        mix(dry, grass, green)
    };
    let sea = |x: f64, z: f64| -> [f64; 3] {
        let d = coast(x, z);
        let [a, b] = origin.at(x, z);
        let from = coast(a, b).max(0.0);
        let p = |l: f64| v(a / l, 0.0, b / l);
        let patch = rough(seed + 50, p(70.0), 4, 0.5);
        let grain = rough(seed + 51, p(16.0), 4, 0.6);
        // Rich water starts within the bend of the coast; algae follow the water that came up.
        let rich = (-from / (2.0 * bend)).exp();
        let green = 0.10
            + 1.6 * rise * rich * (1.0 + 0.7 * patch + 0.4 * grain).max(0.1)
            + 0.35 * ramp(0.1, 0.8, patch);
        // Blooms of algae with plates of chalk, and silt at the shore.
        let bloom = ramp(
            -0.02,
            0.55,
            rough(seed + 52, p(80.0), 4, 0.55) + 0.25 * grain,
        ) * ramp(20.0, 70.0, from);
        let silt = 0.05 * (-d.max(0.0) / 2.6).exp() * (1.0 + grain);
        tint(green, 0.030 * cx.get("chalk") * bloom + silt)
    };
    let h = half.map(|a| 1e3 * a);
    let lo = h.map(|a| -a);
    let blue = water(0.10, 0.0);
    let mut primitives = vec![
        globe.sea(5.0, blue)?,
        globe.patch(
            (lo, h),
            (8e3, 1500),
            |_, _| 40.0,
            Some(5.0),
            |e, s| {
                let c = sea(e / 1e3, s / 1e3);
                [c[0], c[1], c[2], 1.0]
            },
        )?,
    ];
    primitives.push(globe.patch(
        ([40e3, lo[1]], h),
        (700.0, 1100),
        |e, s| {
            let (x, z) = (e / 1e3, s / 1e3);
            let d = -coast(x, z);
            if d > -1.0 {
                45.0 + country(seed + 40, x, z, d.max(0.0))
            } else {
                0.0
            }
        },
        None,
        |e, s| {
            let (x, z) = (e / 1e3, s / 1e3);
            let c = ground(x, z);
            [c[0], c[1], c[2], f64::from(u8::from(coast(x, z) < 0.0))]
        },
    )?);
    let sky = |e: f64, s: f64| -> [Column; 1] {
        let (x, z) = (e / 1e3, s / 1e3);
        let c = fair(seed + 60, x, z, 0.17 + cx.get("clouds"));
        [Column {
            base: 800.0,
            top: 1300.0 + 1500.0 * c,
            depth: 13.0 * c,
        }]
    };
    let mut volumes = globe.air(cx, super::air_of_a_view(&globe, 420e3), 0.06)?;
    volumes.push(globe.clouds((lo, h), 3.1e3, [500, 38, 360], sky)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const OCEAN_EDDIES: Phenomenon = Phenomenon {
    id: "ocean_eddies",
    label: "植物プランクトンの渦",
    group: Group::Water,
    terms: &["PH-10-001", "PH-10-004"],
    about: "岸に沿う風が沖へ流した水の代わりに、養分の多い水が下から昇り、植物プランクトンが増える。海面の高さの傾きと地球の回転が釣り合う渦が、それを糸のように引き延ばす。渦の流れは平らな流れとして計算し、水の来た道をさかのぼって色を決める。水の色は水とプランクトンの吸収と散乱から求める。海岸と山、渦の始まりは乱数で、実在の場所ではない",
    inputs: &[
        input("height", "渦の高まり", "cm", 14.0, 0.0, 50.0),
        input("days", "かき混ぜた日数", "日", 5.0, 0.0, 20.0),
        input("wind", "岸に沿う風", "m/s", 7.0, 0.0, 15.0),
        input("latitude", "緯度", "°", 40.0, 15.0, 70.0),
        input("chalk", "石灰質のプランクトン", "倍", 1.0, 0.0, 5.0),
        input("clouds", "雲の多さ", "1", 0.0, -1.0, 1.0),
        SEED,
    ],
    duration: Some(432_000.0),
    view: View::new(ABOVE, [0.0; 3], 24.0, Light::Space(36.0, 140.0)),
    build: ocean_eddies,
};

fn sea_ice_edge(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let g = |k: &str| cx.si(&format!("atmos.global_circulation.{k}"));
    // Warming under an extra gain of heat, with the darker sea that takes in more sunlight.
    let centre = g("ice_transition_temperature")?;
    let gain = ice_albedo_sensitivity(
        centre,
        0.25 * g("ice_solar_constant")?,
        g("ice_olr_b")?,
        g("ice_albedo_ocean")?,
        g("ice_albedo_snow")?,
        g("ice_albedo_slope")?,
        centre,
        g("ice_feedback_scale")?,
    )
    .map_err(text)?;
    // The air warms by some 1 °C per 100 km towards the open sea.
    let back = 100.0 * gain * cx.get("heat");
    let cold = cx.get("cold");
    // Thickness of the ice on water that has been open to the cold for `hours`.
    let young = |hours: f64| -> f64 {
        stefan_ice_thickness(
            cx.param("hydro.s10a.ice_conductivity")
                .unwrap_or(Quantity::new(2.2)),
            Density::new(917.0),
            Quantity::new(3.34e5),
            Temperature::new(cold),
            Time::new(3600.0 * hours.max(0.0)),
        )
        .map_or(0.0, |h| h.value())
    };
    let half = [260.0, 190.0];
    let side = 160.0;
    let way = 34.0 + cx.time / 86_400.0 * 14.0;
    let flow = stir::eddies(seed + 5, 120, (side, 34.0), way, 16)?;
    let edge = |x: f64, z: f64| -> f64 {
        // Distance into the pack, km.
        let w = 38.0 * rough(seed + 1, v(x / 170.0, 0.0, 0.0), 3, 0.5);
        18.0 + w - 0.18 * x - z - back
    };
    let origin = Sheet::new(half, 0.7, |x, z| {
        // The pack is stiff; only its margin follows the water.
        let (mut p, mut q) = (x, z);
        let n = 48;
        let dt = way / f64::from(n);
        for i in 0..n {
            let loose = 1.0 - ramp(8.0, 46.0, edge(p, q));
            let [a, b] = flow.at(p, q, way - f64::from(i) * dt);
            p -= dt * a * loose;
            q -= dt * b * loose;
        }
        [p, q]
    });
    let snow = tone(&library::surface("snow_melting_mSnw01a")?);
    let white = snow.map(|c| c / snow[1].max(1e-9));
    let dark = water(0.6, 0.0);
    // Reflectance of the ice and its cover.
    let paint = |x: f64, z: f64| -> ([f64; 3], f64) {
        let [a, b] = origin.at(x, z);
        let inside = edge(a, b);
        let loose = 1.0 - ramp(6.0, 60.0, inside);
        let p = |l: f64| v(a / l, 0.0, b / l);
        let warp = |k: u64, l: f64| 0.35 * rough(seed + k, p(l), 4, 0.55);
        // Floes of three sizes: whole plates far inside, broken by the swell towards the edge.
        let mut open: f64 = 0.0;
        let mut shade = 0.0;
        for (i, (l, w)) in [(26.0, 0.045), (8.5, 0.06), (2.6, 0.09)]
            .into_iter()
            .enumerate()
        {
            let i = i as u64;
            let (c, d, id) = cells(
                seed + 10 + i,
                a / l + warp(20 + i, l),
                b / l + warp(24 + i, l),
                0.0,
            );
            let broken = [1.0, ramp(0.0, 0.55, loose + 0.25), ramp(0.35, 0.95, loose)][i as usize];
            // Some cracks are wide, most are hair.
            let wide = w
                * (0.25
                    + 1.9 * lot(seed + i, (40.0 * id) as i64, 3, 1).powi(3)
                    + 3.2 * loose * loose);
            open = open.max(broken * ramp(wide, 0.55 * wide, d - c));
            shade += broken * (id - 0.5) * [0.05, 0.10, 0.22][i as usize];
        }
        // Brash and grease ice in threads outside the edge.
        let thread = rough(seed + 30, p(13.0), 6, 0.68);
        let share = ramp(-24.0, 14.0, inside + 34.0 * thread);
        let floe = share * (1.0 - open);
        // Water in the leads freezes over again within hours: the age differs from lead to lead.
        let age =
            40.0 * lot(
                seed,
                (a / 21.0).floor() as i64,
                (b / 17.0).floor() as i64,
                5,
            ) * ramp(10.0, 50.0, inside);
        let thin = young(age);
        let grey = 0.06 + 0.45 * (1.0 - (-thin / 0.11).exp());
        // Ridges and drifts of the snow.
        let drift = rough(seed + 31, p(5.0), 5, 0.6);
        let bright = 0.80 + 0.5 * shade - 0.18 * loose + 0.05 * drift;
        let new = mix(
            dark,
            [0.93 * grey, 0.98 * grey, grey],
            ramp(0.0, 0.02, thin),
        );
        let c = mix(new, white.map(|c| c * bright), floe);
        (c, floe)
    };
    let h = half.map(|a| 1e3 * a);
    let lo = h.map(|a| -a);
    let picture = |e: f64, s: f64| {
        let (c, floe) = paint(e / 1e3, s / 1e3);
        [c[0], c[1], c[2], floe]
    };
    let primitives = vec![
        globe.sea(6.0, dark)?,
        globe.patch(
            (lo, h),
            (8e3, 1800),
            |_, _| 40.0,
            Some(6.0),
            |e, s| {
                let [r, g, b, _] = picture(e, s);
                [r, g, b, 1.0]
            },
        )?,
        globe.patch((lo, h), (8e3, 1800), |_, _| 42.0, None, picture)?,
    ];
    let sky = |e: f64, s: f64| -> [Column; 2] {
        let (x, z) = (e / 1e3, s / 1e3);
        // Off the ice the cold air picks up water and forms streets of clouds along the wind.
        let off = -edge(x, z);
        let across = x * 0.96 + z * 0.28;
        let wave = 0.5
            + 0.5
                * (2.0
                    * PI
                    * (across / (4.0 + 0.030 * off.max(0.0)).min(9.0)
                        + 0.35 * rough(seed + 40, v(x / 40.0, 0.0, z / 40.0), 3, 0.5)))
                .cos();
        let lump = rough(seed + 41, v(x / 7.0, 0.0, z / 11.0), 5, 0.7);
        let street = ramp(55.0, 130.0, off) * ramp(0.45, 1.0, wave + 0.5 * lump);
        let thin = ramp(
            0.25,
            0.9,
            rough(seed + 42, v(x / 120.0, 0.0, z / 70.0), 5, 0.55),
        );
        [
            Column {
                base: 500.0,
                top: 900.0 + 5.0 * off.clamp(0.0, 200.0),
                depth: 9.0 * street * cx.get("clouds"),
            },
            Column {
                base: 2000.0,
                top: 2600.0,
                depth: 1.8 * thin * cx.get("clouds"),
            },
        ]
    };
    let mut volumes = globe.air(cx, super::air_of_a_view(&globe, 400e3), 0.04)?;
    volumes.push(globe.clouds((lo, h), 2.9e3, [520, 34, 380], sky)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const SEA_ICE_EDGE: Phenomenon = Phenomenon {
    id: "sea_ice_edge",
    label: "海氷の縁",
    group: Group::Water,
    terms: &["PH-09-065", "PH-10-012"],
    about: "705 km の高さから見た、凍った海の縁。白い氷は日の光を返し、暗い海は吸う。余分な熱を与えると、暗い海が増えてさらに温まる分も含めて縁が退く。割れ目の水は寒さで数時間のうちに凍り直し、開いてからの時間で灰色の濃さが変わる。縁では渦が砕けた氷を糸に引く。割れ方と渦の始まりは乱数",
    inputs: &[
        input("heat", "余分な熱", "W/m²", 0.0, -5.0, 5.0),
        input("cold", "海と空気の温度差", "°C", 18.0, 0.0, 40.0),
        input("clouds", "雲の濃さ", "倍", 1.0, 0.0, 5.0),
        SEED,
    ],
    duration: Some(864_000.0),
    view: View::new(ABOVE, [0.0; 3], 21.0, Light::Space(27.0, 120.0)),
    build: sea_ice_edge,
};

/// Speed (m/s) of long waves on the boundary between a light layer of the depth `upper` and a layer of the
/// depth `lower` (m) that is denser by the share `more`: `√(g more h₁h₂/(h₁+h₂))`.
///
/// Terms: PH-05-034
fn inner_speed(g: f64, more: f64, upper: f64, lower: f64) -> f64 {
    (g * more * upper * lower / (upper + lower)).sqrt()
}

fn internal_waves(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let g = cx.si("env.planet.surface_gravity")?;
    let (upper, lower) = (cx.get("layer"), 1500.0);
    let high = cx.get("height");
    let slow = inner_speed(g, 0.003, upper, lower);
    // One packet leaves the strait with every tide.
    let apart = slow * 12.42 * 3600.0 / 1e3;
    // Width of a solitary wave of the height `a`: 4 h₁²h₂²/(3 a (h₂ − h₁)) is its square (Korteweg and de
    // Vries for two layers; Osborne & Burch 1980).
    let width = |a: f64| {
        (4.0 * (upper * lower).powi(2) / (3.0 * a.max(1.0) * (lower - upper))).sqrt() / 1e3
    };
    let start = [-150.0, 22.0];
    let gone = slow * cx.time / 1e3;
    // Change of the mean square slope of the sea. The water on top runs with `c h/h₁` over a wave of the
    // height `h`; where it runs together in front of the wave the short waves grow within the time
    // `relax` in which the wind would restore them: `−4.5 relax ∂u/∂x` (Alpers 1985; unverified).
    let relax = cx.get("relax");
    let press = |x: f64, z: f64| -> f64 {
        let (dx, dz) = (x - start[0], z - start[1]);
        let r = dx.hypot(dz) + 5.0 * rough(seed, v(x / 120.0, 0.0, z / 120.0), 3, 0.5);
        let a = dz.atan2(dx);
        let mut sum = 0.0;
        for k in 0..5 {
            let front = 0.55 * apart + f64::from(k) * apart + gone.rem_euclid(apart);
            // Higher waves run ahead: the packet is in order of height.
            let spread = 1.1 + 0.25 * f64::from(k);
            for i in 0..9 {
                let h = high * 0.80f64.powi(i) * (1.0 - 0.12 * f64::from(k));
                let w = width(h);
                let at =
                    front - spread * (3.2 * f64::from(i) - 0.12 * f64::from(i * i)) * w.max(0.6);
                let q = (r - at) / w;
                if q.abs() < 6.0 {
                    // Slope of sech²: the current on the surface changes along it.
                    let s = 1.0 / q.cosh();
                    let reach = ramp(0.62 - 0.03 * f64::from(i), 0.30, (a + 0.10).abs());
                    let steep = slow * h / upper / (1e3 * w) * 2.0 * s * s * q.tanh();
                    sum += 4.5 * relax * steep * reach;
                }
            }
        }
        sum
    };
    let half = [125.0, 100.0];
    let h = half.map(|a| 1e3 * a);
    let lo = h.map(|a| -a);
    let wind = cx.get("wind");
    let blue = water(0.15, 0.0);
    let levels = 13;
    // Changes of the slope up to this share are drawn.
    const MOST: f64 = 0.6;
    // The mean square slope grows evenly with the wind; the wind that has a changed slope.
    let (calm, ten) = (waves(0.0)?.powi(2), waves(10.0)?.powi(2));
    let breeze = |change: f64| {
        let slope = calm + (ten - calm) * wind / 10.0;
        (10.0 * ((1.0 + change) * slope - calm) / (ten - calm)).max(0.0)
    };
    // One sheet of water for each step of the roughness, each a little above the last.
    let state = |e: f64, s: f64| -> f64 {
        let (x, z) = (e / 1e3, s / 1e3);
        // Slicks and gusts.
        let gust = 0.5 * rough(seed + 4, v(x / 80.0, 0.0, z / 45.0), 6, 0.62);
        let change = press(x, z) + 0.3 * gust;
        (0.5 + change / (2.0 * MOST)).clamp(0.0, 0.999) * f64::from(levels)
    };
    let mut primitives = vec![globe.sea(wind, blue)?];
    for k in 0..levels {
        let w = breeze(MOST * (2.0 * (f64::from(k) + 0.5) / f64::from(levels) - 1.0));
        let c = blue;
        primitives.push(globe.patch(
            (lo, h),
            (8e3, 2200),
            |_, _| 40.0 + 2.0 * f64::from(k),
            Some(w),
            |e, s| {
                [
                    c[0],
                    c[1],
                    c[2],
                    f64::from(u8::from(state(e, s) >= f64::from(k))),
                ]
            },
        )?);
    }
    let sky = |e: f64, s: f64| -> [Column; 1] {
        let c = fair(seed + 60, e / 1e3, s / 1e3, 0.0 + cx.get("clouds"));
        [Column {
            base: 700.0,
            top: 1200.0 + 1700.0 * c,
            depth: 13.0 * c,
        }]
    };
    let mut volumes = globe.air(cx, super::air_of_a_view(&globe, 900e3), 0.05)?;
    volumes.push(globe.clouds((lo, h), 3.1e3, [500, 38, 384], sky)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const INTERNAL_WAVES_GLINT: Phenomenon = Phenomenon {
    id: "internal_waves_glint",
    label: "太陽の照り返しに見える内部波",
    group: Group::Water,
    terms: &["PH-05-034"],
    about: "潮が海峡を通るたびに、暖かい上の水と冷たい下の水の境に高さ数十 m の波の群れが生まれ、弧になって広がる。海面はほとんど動かないが、水が集まる所はざらつき、離れる所は滑らかになって、太陽の照り返しの明るさが変わる。速さと幅は二層の式から、ざらつきは表面の流れの縮む速さと、さざ波が風で戻る時間（代表値）から求める。風のむらは乱数。実在の海峡ではない",
    inputs: &[
        input("height", "波の高さ", "m", 60.0, 5.0, 200.0),
        input("layer", "上の層の厚さ", "m", 120.0, 30.0, 300.0),
        input("wind", "風速", "m/s", 5.0, 2.0, 12.0),
        input("relax", "さざ波が風で戻る時間", "s", 60.0, 0.0, 200.0),
        input("clouds", "雲の多さ", "1", 0.0, -1.0, 1.0),
        SEED,
    ],
    duration: Some(44_712.0),
    view: View::new(
        [-20e3, 400e3, 330e3],
        [0.0, 0.0, 0.0],
        13.5,
        Light::Space(40.0, 262.0),
    ),
    build: internal_waves,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers of 90 m and 1500 m that differ by 0.3 %: 1.58 m/s, close to `√(g′h₁)` for a deep sea.
    #[test]
    fn speed_of_waves_inside_the_sea() {
        let c = inner_speed(9.807, 0.003, 90.0, 1500.0);
        assert!((c - 1.580).abs() < 0.005, "{c}");
        let deep = inner_speed(9.807, 0.003, 90.0, 1e9);
        assert!((deep - (9.807 * 0.003 * 90.0f64).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn sheets_are_linear() {
        let s = Sheet::new([10.0, 5.0], 1.0, |x, z| [2.0 * x + z, x - 3.0 * z]);
        let [a, b] = s.at(3.3, -1.7);
        assert!((a - 4.9).abs() < 1e-9 && (b - 8.4).abs() < 1e-9);
    }
}
