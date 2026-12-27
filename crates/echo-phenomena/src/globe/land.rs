//! Coasts and towns from above: the mud of a river in the sea, the clouds of the rainy season, and snow that
//! goes first where people live.
//!
//! Terms: PH-05-083, PH-05-084, PH-09-041, PH-09-057, PH-10-033

use echo_atmos::global_circulation::{coriolis, monsoon_seasonal_contrast, monsoon_wind};
use echo_atmos::local_winds::urban_heat::{
    SurfaceSettings, UrbanHeatSettings, simulate_urban_heat, street_canyon_sky_view_factor,
};
use echo_atmos::storms::stokes_settling_speed;
use echo_core::units::{Density, Dimensionless, Length, Quantity, Temperature, Time};
use echo_hydro::cryosphere::snow::{DegreeDayFactor, degree_day_melt};

use super::ocean::{Sheet, country};
use super::orbit::{Column, Globe, fair, lot, mix, muddy, ramp, rough, tint, tone, water};
use super::{SEED, stir, text};
use crate::gallery::{Light, View};
use crate::shapes::v;
use crate::{Cx, Group, Parts, Phenomenon, input, library};

/// Fresh water that a river lays over the sea and that turns along the coast: depth (m) and speed (m/s) of
/// the current that carries `flow` m³/s, `h = √(2 f Q/g′)` and `√(g′ h)`.
fn coastal(flow: f64, f: f64, lighter: f64) -> (f64, f64) {
    let h = (2.0 * f * flow / lighter).sqrt();
    (h, (lighter * h).sqrt())
}

fn river_plume(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let g = cx.si("env.planet.surface_gravity")?;
    let f = coriolis(
        cx.param("env.planet.angular_velocity")?,
        Dimensionless::new(cx.get("latitude").to_radians()),
    )
    .value()
    .abs();
    // Fresh water mixed with some of the sea is 15 kg/m³ lighter than the sea (typical; unverified).
    let (deep, fast) = coastal(cx.get("flow"), f, g * 15.0 / 1025.0);
    // Distance within which the turning of the Earth bends the water to the coast, km.
    let bend = fast / f / 1e3;
    let sink = stokes_settling_speed(
        Density::new(2650.0),
        cx.param("env.planet.surface_gravity")?,
        Length::new(cx.get("grain") * 1e-6),
        1.1e-3,
    )
    .map_err(text)?
    .value();
    // Time in which the grains sink out of the light layer.
    let clear = deep / sink.max(1e-9);
    let side = 12.0 * bend;
    let way = (0.35 * fast * (86_400.0 + cx.time) / 1e3).min(5.0 * bend);
    let flow = stir::eddies(seed + 3, 96, (side, 2.6 * bend), way, 16)?;
    let coast = |x: f64, z: f64| -> f64 {
        // Distance to the coast, km; positive on the sea, which lies to the west.
        let w = 9.0 * rough(seed + 30, v(0.0, 0.0, z / 45.0), 2, 0.5)
            + 2.6 * rough(seed + 31, v(x / 8.0, 0.0, z / 8.0), 6, 0.55);
        16.0 + w - x
    };
    // The bulge in front of the mouth is a few of these wide (typical of models; unverified).
    let bulge = 2.3 * bend;
    let mouth = 6.0;
    let half = [92.0, 68.0];
    let load = Sheet::new(half, 0.25, |x, z| {
        let (mut p, mut q) = (x, z);
        let n = 60;
        let dt = way / f64::from(n);
        for i in 0..n {
            let near = ramp(-1.0, 9.0, coast(p, q));
            let [a, b] = flow.at(p, q, way - f64::from(i) * dt);
            p -= dt * a * near;
            q -= dt * b * near;
        }
        let d = coast(p, q).max(0.0);
        // Water turns to the right of its way: to the north on a coast that faces west.
        let up = mouth - q;
        let round = ((d - 0.62 * bulge) / bulge).hypot((up - 0.45 * bulge) / (1.15 * bulge));
        let rag = 0.16 * rough(seed + 5, v(p / 9.0, 0.0, q / 9.0), 5, 0.62);
        let body = 1.0 - ramp(0.88, 1.0, round + rag);
        let strip = (1.0 - ramp(0.75, 1.0, d / (1.5 * bend) + rag)) * ramp(0.0, bulge, up);
        // Time since the water left the river.
        let gone = 1e3 * d.hypot(up) * 1.3 / (0.5 * fast);
        let mud = body.max(strip) * (-gone / clear).exp();
        [cx.get("mud") * mud, body.max(strip)]
    });
    // Colours of the sea against the root of the mud.
    let most = cx.get("mud").max(1.0);
    let table: Vec<[f64; 3]> = (0..=80)
        .map(|i| muddy(0.9, 0.0, most * (f64::from(i) / 80.0).powi(2)))
        .collect();
    let sea = |x: f64, z: f64| -> [f64; 3] {
        let [mud, fresh] = load.at(x, z);
        let grain = 1.0 + 0.45 * rough(seed + 6, v(x / 3.5, 0.0, z / 3.5), 5, 0.65);
        // Waves stir up the ground near the shore.
        let shore = 12.0 * (-coast(x, z).max(0.0) / 0.9).exp();
        let q = (((mud * grain + shore).max(0.0) / most).sqrt() * 80.0).clamp(0.0, 79.999);
        let i = q as usize;
        let c = mix(table[i], table[i + 1], q - i as f64);
        // Outside the plume the sea is clear.
        mix(tint(0.35, 0.0), c, ramp(0.0, 0.25, fresh.max(shore / 12.0)))
    };
    let river = |x: f64, z: f64| -> f64 {
        // Half width less the distance to the middle of the river, km.
        let inland = (-coast(x, z)).max(0.0);
        let bed =
            mouth + 7.0 * rough(seed + 33, v(x / 21.0, 0.0, 0.0), 4, 0.5) * ramp(0.0, 14.0, inland);
        0.55 + 1.3 * (-inland / 5.0).exp() - (z - bed).abs()
    };
    let soil = tone(&library::surface("soil_playa_mud_2001")?);
    let grass = tone(&library::surface("grass_lawn_green")?);
    let trees = tone(&library::surface("canopy_spruce_forest")?);
    let h = half.map(|a| 1e3 * a);
    let lo = h.map(|a| -a);
    let level = |x: f64, z: f64| 0.5 * country(seed + 40, x, z, 0.6 * -coast(x, z));
    let primitives = vec![
        globe.sea(5.0, tint(0.35, 0.0))?,
        globe.patch(
            (lo, h),
            (4e3, 2200),
            |_, _| 20.0,
            Some(5.0),
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                let c = if coast(x, z) < 0.0 {
                    table[80]
                } else {
                    sea(x, z)
                };
                [c[0], c[1], c[2], 1.0]
            },
        )?,
        globe.patch(
            (lo, h),
            (260.0, 2200),
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                if coast(x, z) < 0.5 {
                    22.0 + level(x, z)
                } else {
                    0.0
                }
            },
            None,
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                let n = rough(seed + 41, v(x / 12.0, 0.0, z / 12.0), 6, 0.6);
                let field = lot(seed, (x / 0.5) as i64, (z / 0.4) as i64, 7);
                let farm = mix(soil, grass, 0.5 + 0.5 * field);
                let wood = ramp(-0.15, 0.25, n + level(x, z) / 900.0);
                let c = mix(farm, trees, wood);
                let land = coast(x, z) < 0.0 && river(x, z) < 0.0;
                [c[0], c[1], c[2], f64::from(u8::from(land))]
            },
        )?,
    ];
    let mut volumes = globe.air(cx, super::air_of_a_view(&globe, 300e3), 0.05)?;
    volumes.push(globe.clouds((lo, h), 2.6e3, [560, 16, 414], |e, s| {
        let c = fair(
            seed + 60,
            2.0 * e / 1e3,
            2.0 * s / 1e3,
            0.06 + cx.get("clouds"),
        );
        [Column {
            base: 900.0,
            top: 1300.0 + 1000.0 * c,
            depth: 11.0 * c,
        }]
    })?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const RIVER_PLUME: Phenomenon = Phenomenon {
    id: "river_plume",
    label: "海へ広がる川の濁り",
    group: Group::Water,
    terms: &["PH-05-083", "PH-05-084"],
    about: "705 km の高さから見た、大きな川の河口。軽い川の水が海の上に薄く広がり、地球の回転で岸に沿って曲がる。厚さと速さと幅は、川の流量と海との重さの差から求める。土の粒は水の層から沈んで抜け、茶色から緑、青へ変わる。沈む速さは粒の大きさから（ストークス）、色は水と土の吸収と散乱から求める（土の係数は代表値）。河口の前のふくらみの大きさは代表値、海岸と渦は乱数で、実在の川ではない",
    inputs: &[
        input("flow", "川の流量", "m³/s", 12_000.0, 500.0, 200_000.0),
        input("mud", "川の土の濃さ", "g/m³", 180.0, 0.0, 2000.0),
        input("grain", "土の粒の直径", "µm", 10.0, 1.0, 60.0),
        input("latitude", "緯度", "°", 40.0, 10.0, 70.0),
        input("clouds", "雲の多さ", "1", 0.0, -1.0, 1.0),
        SEED,
    ],
    duration: Some(86_400.0),
    view: View::new([0.0, 705e3, 0.0], [0.0; 3], 8.6, Light::Space(46.0, 140.0)),
    build: river_plume,
};

/// Seconds of the picture for one year.
const YEAR: f64 = 24.0;

/// Wind of the season from the sea to the land (below 0: from the land), against that of midsummer.
///
/// Terms: PH-09-041
fn season(cx: &Cx, day: f64) -> Result<f64, String> {
    let k = |k: &str| format!("atmos.global_circulation.monsoon_{k}");
    let wind = |day: f64| -> Result<f64, String> {
        let contrast = monsoon_seasonal_contrast(
            cx.si(&k("heating_scale"))?,
            cx.param("env.planet.axial_tilt")?,
            day,
            1.0,
        );
        let f = coriolis(
            cx.param("env.planet.angular_velocity")?,
            cx.param(&k("latitude"))?,
        );
        // The land to the north is the warm side in summer: the wind near the ground is opposite to the one
        // above, and blows towards the land.
        Ok(-monsoon_wind(
            cx.param("env.planet.surface_gravity")?,
            f,
            cx.param(&k("mean_temperature"))?,
            cx.si(&k("base_gradient"))?,
            contrast,
            cx.param(&k("depth"))?,
        )
        .map_err(text)?
        .value())
    };
    let peak = wind(80.0 + 0.25 * 365.25)?;
    Ok(if peak == 0.0 { 0.0 } else { wind(day)? / peak })
}

fn monsoon(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let day = (cx.get("day") + 365.25 * cx.time / YEAR).rem_euclid(365.25);
    let now = season(cx, day)?;
    // Plants follow the rain of the last two months.
    let rain = (0..12)
        .map(|i| Ok(season(cx, day - 5.0 * f64::from(i))?.max(0.0)))
        .sum::<Result<f64, String>>()?
        / 12.0;
    let half = [820.0, 600.0];
    let coast = |x: f64, z: f64| -> f64 {
        // Distance into the land, km; the sea lies to the south-west.
        let w = 90.0 * rough(seed + 30, v(x / 420.0, 0.0, z / 420.0), 3, 0.5)
            + 14.0 * rough(seed + 31, v(x / 50.0, 0.0, z / 50.0), 6, 0.55);
        0.83 * x - 0.56 * z + 150.0 + w
    };
    let height = |x: f64, z: f64| -> f64 {
        let d = coast(x, z);
        // A range along the coast and a high one far inland.
        let ridge = 1.0 - (2.2 * rough(seed + 32, v(x / 90.0, 0.0, z / 90.0), 6, 0.54)).abs();
        let near = 1300.0 * (-((d - 75.0) / 32.0).powi(2)).exp();
        let high = 4300.0 * ramp(620.0, 800.0, d);
        ramp(0.0, 20.0, d)
            * (90.0 + (near + high) * (0.45 + 0.65 * ridge.max(0.0)) + 260.0 * ridge.max(0.0))
    };
    let soil = tone(&library::surface("soil_playa_mud_2001")?);
    let grass = tone(&library::surface("grass_lawn_green")?);
    let trees = tone(&library::surface("canopy_spruce_forest")?);
    let rock = tone(&library::surface("rock_basalt_fresh")?);
    let snow = tone(&library::surface("snow_melting_mSnw01a")?);
    let h = half.map(|a| 1e3 * a);
    let lo = h.map(|a| -a);
    let primitives = vec![
        globe.sea(7.0, water(0.3, 0.0))?,
        globe.patch(
            (lo, h),
            (2600.0, 2000),
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                if coast(x, z) > -2.0 {
                    45.0 + height(x, z)
                } else {
                    0.0
                }
            },
            None,
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                let d = coast(x, z);
                let up = height(x, z);
                let n = rough(seed + 41, v(x / 110.0, 0.0, z / 110.0), 7, 0.6);
                // The slope to the sea is wet all year; behind the range rain is scarce.
                let wet = (1.0 - ramp(60.0, 110.0, d)) * 0.55 + 1.1 * rain + 0.55 * n + 0.08;
                // Rivers keep a green strip, stony ground shows through the dry soil.
                let bed = rough(seed + 43, v(x / 130.0, 0.0, z / 130.0), 6, 0.55).abs();
                let wet = wet + 0.45 * ramp(0.035, 0.0, bed);
                let bare = mix(
                    soil,
                    rock,
                    0.75 * ramp(
                        -0.35,
                        0.55,
                        rough(seed + 42, v(x / 60.0, 0.0, z / 60.0), 7, 0.62) + up / 1500.0,
                    ),
                );
                let plants = mix(
                    grass,
                    trees,
                    ramp(0.3, 0.9, wet - 0.3 * ramp(110.0, 160.0, d)),
                );
                let c = mix(bare, plants, ramp(0.0, 0.8, wet));
                let c = mix(
                    c,
                    mix(rock, soil, 0.5),
                    ramp(1800.0, 3300.0, up + 500.0 * n),
                );
                let c = mix(c, snow, ramp(4300.0, 5300.0, up + 700.0 * n));
                [c[0], c[1], c[2], f64::from(u8::from(d > 0.0))]
            },
        )?,
    ];
    let wind = now;
    let drift = 40.0 * cx.time;
    let mut volumes = globe.air(cx, super::air_of_a_view(&globe, 1500e3), 0.08)?;
    volumes.push(
        globe.clouds((lo, h), 15.5e3, [600, 60, 440], |e, s| -> [Column; 3] {
            let (x, z) = (e / 1e3, s / 1e3);
            let d = coast(x, z);
            // Wind from the sea climbs the slopes that face it: the rise over the next 40 km inland.
            let climb = (height(x + 33.0, z - 22.0) - height(x, z)).max(0.0) / 1200.0;
            let at = |l: f64| v((x - drift) / l, 0.0, (z + 0.6 * drift) / l);
            let big = rough(seed + 1, at(330.0), 4, 0.55);
            let mid = rough(seed + 2, at(85.0), 7, 0.62);
            let small = rough(seed + 3, at(17.0), 5, 0.7);
            let inland = ramp(-260.0, 40.0, d);
            // Clouds grow with the water that the wind brings; the dry wind of the winter brings none.
            let damp = wind.max(0.0) * (0.62 * inland + 0.55 * climb.min(1.2) + 0.12);
            let edge = 1.0
                - ramp(740.0, 815.0, x.abs() + 50.0 * mid).max(ramp(
                    530.0,
                    595.0,
                    z.abs() + 50.0 * mid,
                ));
            let tower = ramp(0.62, 1.45, damp + 0.85 * mid + 0.60 * big + 0.28 * small) * edge;
            let veil = ramp(0.35, 1.2, damp + 0.6 * big + 0.3 * mid) * edge;
            let heap = fair(seed + 8, x, z, -0.25 + 0.35 * damp) * edge;
            [
                Column {
                    base: 800.0,
                    top: 2500.0 + 10_500.0 * tower.powf(0.7) + 900.0 * small * tower,
                    depth: 45.0 * tower,
                },
                Column {
                    base: 11.5e3,
                    top: 13.0e3,
                    depth: 2.2 * veil,
                },
                Column {
                    base: 900.0,
                    top: 1500.0 + 1500.0 * heap,
                    depth: 9.0 * heap,
                },
            ]
        })?,
    );
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const MONSOON: Phenomenon = Phenomenon {
    id: "monsoon",
    label: "季節風の雨季と乾季",
    group: Group::Air,
    terms: &["PH-09-041"],
    about: "高さ 1600 km から見た、季節風の吹く岸。24 秒で 1 年が過ぎる。夏は陸が海より温まり、海から湿った風が吹いて、山の海側と内陸に雨雲が立つ。冬は風が逆になり、雲が消えて大地が茶色く乾く。風の向きと強さは陸と海の温度の差の季節変化から（温度風）、夏至の風を 1 として雲の量に使う。雲の量と風の比例、緑が 2 か月の雨に従うことは簡単な仮定。陸の形と雲のむらは乱数で、実在の場所ではない",
    inputs: &[input("day", "始まりの日", "日", 0.0, 0.0, 365.0), SEED],
    duration: Some(YEAR),
    view: View::new(
        [-250e3, 1500e3, 620e3],
        [20e3, 0.0, 10e3],
        24.0,
        Light::Space(52.0, 110.0),
    ),
    build: monsoon,
};

/// Water of the snow (mm) that melts in `days` days where the share `town` of the ground is built over.
///
/// Terms: PH-09-057, PH-10-033
fn melted(cx: &Cx, town: f64, days: f64) -> Result<f64, String> {
    let p = |k: &str| cx.si(&format!("atmos.local_winds.{k}"));
    let sky = street_canyon_sky_view_factor(
        cx.param("atmos.local_winds.building_height")?,
        Length::new(20.0),
    )
    .map_err(text)?
    .value();
    // Snow over fields sends back 0.6 of the sunlight (the value of `ice_albedo_snow`).
    let ground = |town: f64| -> Result<SurfaceSettings, String> {
        let blend = |country: f64, city: f64| country + (city - country) * town;
        Ok(SurfaceSettings {
            albedo: Dimensionless::new(blend(
                cx.si("atmos.global_circulation.ice_albedo_snow")?,
                p("urban_albedo")?,
            )),
            sky_view_factor: Dimensionless::new(blend(1.0, sky)),
            evaporative_fraction: Dimensionless::new(0.1),
            storage_capacity: Quantity::new(blend(3.0e5, p("urban_storage_capacity")?)),
            anthropogenic_heat: Quantity::new(blend(0.0, cx.get("heat"))),
            emissivity: Dimensionless::new(0.95),
            heat_transfer: Quantity::new(15.0),
        })
    };
    let samples = simulate_urban_heat(
        &UrbanHeatSettings {
            // Noon of a clear day in late winter.
            solar_flux: Quantity::new(0.6 * p("urban_solar_flux")?),
            air_temperature: Temperature::new(273.15 + cx.get("air")),
            sky_temperature: Temperature::new(273.15 + cx.get("air") - 22.0),
            period: Time::new(86_400.0),
            time_step: Time::new(300.0),
            urban: ground(town)?,
            rural: ground(0.0)?,
        },
        8,
    )
    .map_err(text)?;
    // Melt of one day, 4 mm per kelvin and day (typical of snow; unverified).
    let mut sum = 0.0;
    for s in &samples {
        sum += degree_day_melt(
            s.urban_temperature,
            Temperature::new(273.15),
            DegreeDayFactor::new(4.0),
        )
        .map_err(text)?
        .value();
    }
    Ok(1e3 * sum / samples.len() as f64 * days)
}

fn urban_heat_snow(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let days = cx.get("days") + cx.time / 86_400.0;
    let gone: Vec<f64> = (0..=20)
        .map(|i| melted(cx, 0.05 * f64::from(i), days))
        .collect::<Result<_, String>>()?;
    let half = [44.0, 33.0];
    // Towns: one large, some small. Places in km with their radius.
    let mut towns = vec![[1.0, -1.0, cx.get("size")]];
    for i in 0..26 {
        let u = |k| lot(seed + 2, i, 0, k);
        towns.push([
            half[0] * (2.0 * u(0) - 1.0),
            half[1] * (2.0 * u(1) - 1.0),
            0.5 + 1.9 * u(2).powi(3),
        ]);
    }
    let built = |x: f64, z: f64| -> f64 {
        let n = rough(seed + 3, v(x / 5.0, 0.0, z / 5.0), 6, 0.62);
        let mut most: f64 = 0.0;
        for [a, b, r] in &towns {
            let (dx, dz) = (x - a, z - b);
            // Towns grow along the roads that lead out of them.
            let d = dx.hypot(dz).max(1e-6);
            let arms = 0.75 * rough(seed + 4, v(1.7 * dx / d + *a, *b, 1.7 * dz / d), 3, 0.6);
            let q = dx.hypot(dz) / r;
            most = most.max(1.0 - ramp(0.7, 1.35, q * (1.0 - arms) + 1.1 * n));
        }
        most
    };
    let river = |x: f64, z: f64| -> f64 {
        let bed = 0.42 * x + 7.0 * rough(seed + 9, v(x / 16.0, 0.0, 0.0), 4, 0.5);
        0.16 - (z - bed - 2.0).abs()
    };
    let soil = tone(&library::surface("soil_playa_mud_2001")?);
    let grass = tone(&library::surface("grass_lawn_green")?);
    let trees = tone(&library::surface("canopy_spruce_forest")?);
    let stone = tone(&library::surface("rock_limestone")?);
    let dark = tone(&library::surface("rock_basalt_fresh")?);
    let snow = tone(&library::surface("snow_melting_mSnw01a")?);
    let fallen = cx.get("snow");
    let paint = |x: f64, z: f64| -> [f64; 3] {
        let town = built(x, z);
        // Fields of half a kilometre, woods, and blocks of houses of some 120 m.
        let turn = (0.94 * x + 0.34 * z, 0.94 * z - 0.34 * x);
        let field = |k| {
            lot(
                seed,
                (turn.0 / 0.55).floor() as i64,
                (turn.1 / 0.38).floor() as i64,
                k,
            )
        };
        let block = |k| {
            lot(
                seed + 1,
                (turn.0 / 0.12).floor() as i64,
                (turn.1 / 0.12).floor() as i64,
                k,
            )
        };
        let wood = ramp(
            0.05,
            0.14,
            rough(seed + 5, v(x / 7.0, 0.0, z / 7.0), 6, 0.6) - 0.6 * town,
        );
        let farm = mix(soil, grass, 0.35 * field(1));
        let roof = mix(dark, stone, 0.15 + 0.5 * block(1));
        // Roads and roofs beside gardens.
        let ground = mix(farm, roof, town * (0.45 + 0.55 * block(2)));
        // Snow left over, in a layer that the wind has laid down unevenly.
        let q = (20.0 * town).min(19.999);
        let i = q as usize;
        let melt = gone[i] + (gone[i + 1] - gone[i]) * (q - i as f64);
        let uneven =
            1.0 + 0.5 * rough(seed + 6, v(x / 1.7, 0.0, z / 1.7), 5, 0.65) + 0.3 * (field(3) - 0.5);
        let left = fallen * uneven - melt;
        // Two millimetres of water, some 2 cm of snow, hide the ground.
        let cover = ramp(0.0, 2.0, left);
        let open = mix(ground, snow, cover);
        // Trees stand above the snow.
        let c = mix(open, mix(trees, snow, 0.15 * cover), wood);
        // Roads are cleared.
        let line = |a: f64| 1.0 - ramp(0.012, 0.03, (a - a.round()).abs());
        let road = line(turn.0 / 4.4).max(line(turn.1 / 5.8)) * 0.6;
        mix(c, dark, road * (1.0 - wood))
    };
    let h = half.map(|a| 1e3 * a);
    let lo = h.map(|a| -a);
    let wet = water(1.5, 0.0);
    let primitives = vec![
        globe.sea(3.0, wet)?,
        globe.patch(
            (lo, h),
            (4e3, 3000),
            |_, _| 30.0,
            None,
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                let c = paint(x, z);
                [c[0], c[1], c[2], f64::from(u8::from(river(x, z) < 0.0))]
            },
        )?,
    ];
    Ok(Parts {
        primitives,
        volumes: globe.air(cx, super::air_of_a_view(&globe, 300e3), 0.05)?,
        ..Parts::default()
    })
}

pub(super) const URBAN_HEAT_SNOW: Phenomenon = Phenomenon {
    id: "urban_heat_snow",
    label: "街から先に消える雪",
    group: Group::Air,
    terms: &["PH-09-057", "PH-10-033"],
    about: "705 km の高さから見た、雪の日の数日後の街。建物は日の光を多く吸い、空に逃げる熱を遮り、人の出す熱も加わって、周りの雪原より温かい。街の占める割合ごとに地面の熱の出入りを 1 日計算し、0 ℃ を越えた分だけ雪を溶かす。溶ける速さの係数と家並みの広がりは代表値、街・畑・森の並びは乱数で、実在の街ではない",
    inputs: &[
        input("snow", "積もった雪（水にして）", "mm", 12.0, 0.0, 80.0),
        input("days", "雪がやんでからの日数", "日", 3.0, 0.0, 20.0),
        input("air", "気温", "°C", -3.0, -25.0, 10.0),
        input("heat", "人の出す熱", "W/m²", 20.0, 0.0, 200.0),
        input("size", "街の半径", "km", 10.0, 1.0, 20.0),
        SEED,
    ],
    duration: Some(259_200.0),
    view: View::new([0.0, 705e3, 0.0], [0.0; 3], 4.6, Light::Space(33.0, 140.0)),
    build: urban_heat_snow,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The current carries what the river brings: `Q = g′h²/(2f)`.
    #[test]
    fn current_carries_the_river() {
        let (f, lighter) = (9.4e-5, 0.1435);
        let (h, c) = coastal(12_000.0, f, lighter);
        assert!((lighter * h * h / (2.0 * f) / 12_000.0 - 1.0).abs() < 1e-12);
        assert!((c * c / (lighter * h) - 1.0).abs() < 1e-12);
    }

    /// The wind turns round between summer and winter and is still at the equinoxes.
    #[test]
    fn wind_turns_with_the_season() {
        let cx = Cx::new(library::params(), MONSOON.inputs, &[], 0.0).unwrap();
        assert!((season(&cx, 80.0 + 0.25 * 365.25).unwrap() - 1.0).abs() < 1e-9);
        assert!((season(&cx, 80.0 + 0.75 * 365.25).unwrap() + 1.0).abs() < 1e-9);
        assert!(season(&cx, 80.0).unwrap().abs() < 1e-9);
    }

    /// More houses and more heat melt more snow; in deep cold nothing melts.
    #[test]
    fn towns_melt_their_snow() {
        let at = |town: f64, given: &[(String, f64)]| {
            let cx = Cx::new(library::params(), URBAN_HEAT_SNOW.inputs, given, 0.0).unwrap();
            melted(&cx, town, 1.0).unwrap()
        };
        assert!(at(1.0, &[]) > 2.0 * at(0.0, &[]));
        assert!(at(1.0, &[("heat".into(), 150.0)]) > at(1.0, &[]));
        assert!(at(0.0, &[("air".into(), -25.0)]) == 0.0);
    }
}
