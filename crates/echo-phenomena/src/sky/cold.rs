//! Fog in valleys, haze over cities, blowing snow, rime, snow on wires and hail.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::ice;
use echo_atmos::local_winds::fog;
use echo_atmos::radiative;
use echo_atmos::storms as model;
use echo_atmos::upper_and_chemistry as upper;
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Length, Mass, Quantity, Temperature, Time, Velocity,
};
use echo_light::geometry::{HerdCopy, icosphere};
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::extended::surface::Weave;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};

use super::heaven::{Heaven, aim, far_disk, sun_size};
use super::scenery::{Grove, foot, land, rolling};
use super::storms::{day, edge, vapour};
use super::{SEED, text};
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

fn valley_fog(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    // The ground loses heat to the clear sky all night. Values of moist soil; light from the sky for air
    // at 10 °C with little vapour (about 260 W/m²; unverified).
    let hours = cx.get("hours");
    let (k, d) = (1.2, 6e-7);
    let drop = radiative::linearized_cooling_drop(
        Time::new(hours * 3600.0),
        Temperature::new(283.15),
        Quantity::new(cx.get("sky")),
        Dimensionless::new(0.96),
        Quantity::new(cx.si("const.sigma_SB")?),
        Quantity::new(k),
        Quantity::new(d),
    )
    .map_err(text)?
    .value();
    // Weak turbulence carries the cold up: an inversion that thins out over √(4Kt), and fog up to the
    // height where the air has cooled to its dew point.
    let mix = (4.0 * cx.get("mixing") * hours * 3600.0).sqrt();
    let dry = cx.get("dry");
    if drop <= dry {
        return Err("夜の冷え込みが足りず、霧にならない".into());
    }
    let top = mix * (drop / dry).ln();
    let water = cx.si("atmos.local_winds.fog_liquid_water_content")?;
    let sigma = fog::extinction_from_lwc(
        Quantity::new(water),
        Length::new(cx.si("atmos.local_winds.fog_droplet_radius")?),
        1000.0,
        Dimensionless::new(cx.si("atmos.local_winds.fog_extinction_efficiency")?),
    )
    .map_err(text)?
    .value();
    let relief = cx.get("relief");
    let ground = move |x: f64, z: f64| {
        let q = v(x, 0.0, z);
        let bend = 900.0 * noise(seed, v(z / 5200.0, 0.0, 0.0), 2);
        let far = ((x - bend).abs() / 2600.0).min(1.6);
        // Walls of the valley with side ridges; low knolls on its floor.
        let ridge = 0.5 + 0.5 * noise(seed + 1, q * (1.0 / 1500.0), 6);
        let wall = relief * far.powf(1.7) * (0.45 + 0.95 * ridge);
        let knoll = 0.85 * relief * (noise(seed + 2, q * (1.0 / 1300.0), 5) - 0.04).max(0.0);
        wall + knoll + 0.35 * relief * ((-z - 9e3) / 9e3).clamp(0.0, 1.0) * ridge
    };
    let mut hills = Surf::grid(520, 640, false, |a, b| {
        // Finer near the eye.
        let z = 700.0 - 19e3 * b.powf(1.5);
        let wide = 1500.0 + 0.72 * (700.0 - z);
        let x = wide * (2.0 * a - 1.0);
        v(x, ground(x, z), z)
    });
    hills.t.iter_mut().for_each(|t| t.swap(1, 2));
    let up = {
        let [a, b, c] = hills.t[0].map(|i| hills.v[i as usize]);
        (b - a).cross(c - a).y > 0.0
    };
    if !up {
        hills.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    let rng = Rng::new(seed, 0xF06);
    let trees: Vec<(V, f64)> = (0..26_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let z = -40.0 - 5200.0 * u(0).powf(1.7);
            let x = (0.62 * (300.0 - z) + 250.0) * (2.0 * u(1) - 1.0);
            let p = v(x, ground(x, z) - 0.3, z);
            (noise(seed + 5, p * (1.0 / 420.0), 4) > -0.12 + 0.3 * u(2))
                .then_some((p, 1.3 + 1.1 * u(3)))
        })
        .collect();
    let field = |p: V| {
        // Cold air drains to the floor and lies level, with slow swells and wisps on top.
        let q = v(p.x - 1.2 * cx.time, 0.0, p.z);
        let swell = 0.10 * top * noise(seed + 7, q * (1.0 / 900.0), 3);
        let wisp = 0.16 * top * noise(seed + 8, v(q.x, 2.2 * p.y, q.z) * (1.0 / 170.0), 4);
        let y = top + swell + wisp - p.y;
        edge(y, 0.22 * top) * (0.55 + 0.45 * (p.y / top).clamp(0.0, 1.0))
    };
    let volume = vapour(
        (v(-9e3, 0.0, -15e3), v(9e3, 1.35 * top, 500.0)),
        [330, 34, 330],
        sigma,
        field,
    )?;
    let sun = aim(cx.get("sun").to_radians(), -0.5 * PI + 0.62);
    let sky = Heaven::clear(cx, 0.08)?;
    let mut primitives = vec![
        sky.chart(300.0, sun).dome()?,
        far_disk(sun, sun_size(cx)?, &sky.beam(300.0, sun)),
        hills.round(stuff::hillside(91)?)?,
    ];
    primitives.extend(Grove::new(cx, 22_000.0)?.at(seed, &trees));
    Ok(Parts {
        primitives,
        volumes: vec![volume],
        ..Parts::default()
    })
}

pub(super) const VALLEY_FOG: Phenomenon = Phenomenon {
    id: "radiation_fog",
    label: "谷の朝霧",
    group: Group::Air,
    terms: &["PH-09-022", "PH-09-011", "PH-06-056"],
    about: "晴れた夜に地面が空へ熱を放って冷え、下ほど冷たい空気（逆転層）が谷にたまって霧になる。地面の冷え方、逆転層の厚さ、空気が露点まで冷える高さを順に計算して、霧の頂の高さを決める。山と霧の乱れの形は乱数で、空気の流れは解かない",
    inputs: &[
        input("hours", "晴れた夜の長さ", "時間", 11.0, 1.0, 20.0),
        input("sky", "空からの赤外線", "W/m²", 260.0, 150.0, 400.0),
        input("dry", "夕方の気温と露点の差", "K", 3.0, 0.2, 20.0),
        input("mixing", "空気の弱い混ざり方", "m²/s", 0.06, 0.001, 2.0),
        input("relief", "山の高さ", "m", 420.0, 50.0, 2000.0),
        input("sun", "太陽の高さ", "°", 7.0, 0.5, 60.0),
        SEED,
    ],
    duration: Some(600.0),
    view: View::new([0.0, 390.0, 600.0], [0.0, 377.0, 500.0], 42.0, Light::Void),
    build: valley_fog,
};

/// Brown gas: absorption cross-section of nitrogen dioxide, m² (rounded from Vandaele et al. 1998;
/// unverified).
fn brown(l: f64) -> f64 {
    const TABLE: [(f64, f64); 8] = [
        (380.0, 5.9e-23),
        (400.0, 6.0e-23),
        (430.0, 5.2e-23),
        (460.0, 3.7e-23),
        (500.0, 1.9e-23),
        (550.0, 0.75e-23),
        (600.0, 0.25e-23),
        (700.0, 0.02e-23),
    ];
    let nm = l * 1e9;
    let i = TABLE
        .windows(2)
        .position(|w| nm < w[1].0)
        .unwrap_or(TABLE.len() - 2);
    let (a, b) = (TABLE[i], TABLE[i + 1]);
    let f = ((nm - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    a.1 * (1.0 - f) + b.1 * f
}

/// Blocks of a city: towers in the middle, lower houses around, on a grid of streets.
fn blocks(seed: u64, middle: V) -> Result<Vec<Primitive>, String> {
    let rng = Rng::new(seed, 0xC17);
    let mut kinds: Vec<Vec<HerdCopy>> = vec![Vec::new(); 4];
    let mut shapes = Vec::new();
    for k in 0..12u32 {
        let u = |i| rng.uniform_f64(k, 9, i);
        // Square plan of the side 1, height 1 to 8, some with a setback.
        let tall = [1.0, 1.5, 2.2, 3.0, 4.0, 5.5][(k % 6) as usize] * (0.9 + 0.3 * u(0));
        let (a, b) = (0.34 + 0.14 * u(1), 0.34 + 0.14 * u(2));
        let mut s = Surf::cuboid(v(-a, -0.5, -b), v(a, tall, b));
        if k % 2 == 0 {
            s.add(Surf::cuboid(
                v(-0.6 * a, tall, -0.6 * b),
                v(0.6 * a, 1.12 * tall, 0.6 * b),
            ));
        }
        s.add(Surf::cuboid(
            v(-0.2 * a, tall, -0.3 * b),
            v(0.25 * a, 1.03 * tall + 0.08, 0.2 * b),
        ));
        shapes.push(shared(s, false)?);
    }
    for i in 0..15_000u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (r, a) = (8500.0 * u(0).powf(0.75), 2.0 * PI * u(1));
        let (x, z) = (r * a.cos(), r * a.sin());
        // Lots of 44 m with a street after every third.
        let snap =
            |x: f64| (x / 44.0).round() * 44.0 + 14.0 * ((x / 132.0).round() - x / 132.0).signum();
        let core = (-(r / 1300.0).powi(2)).exp();
        let side = 24.0 + 10.0 * u(2);
        let mesh =
            ((core * 0.9 + 0.35 * u(3).powi(3)) * 6.0).min(5.0) as u32 + 6 * u32::from(u(4) > 0.5);
        kinds[(u(5) * 4.0) as usize].push(HerdCopy {
            mesh,
            rotation: upright(v(0.0, 1.0, 0.0), 0.25),
            scale: side * (1.0 + 0.8 * core * u(6)),
            position: middle + v(snap(x), 0.0, snap(z)),
        });
    }
    let looks: [[f64; 3]; 4] = [
        [0.42, 0.40, 0.37],
        [0.30, 0.31, 0.33],
        [0.52, 0.49, 0.44],
        [0.33, 0.26, 0.21],
    ];
    kinds
        .into_iter()
        .zip(looks)
        .enumerate()
        .map(|(k, (copies, c))| {
            let m = stuff::Kit {
                tones: vec![rgb::reflectance(c.map(|x| 0.22 * x)), rgb::reflectance(c)],
                tone: stuff::grain(
                    0.15,
                    (0.0, 1.0),
                    vec![
                        // Bands between rows of windows, and the posts between them.
                        stuff::term(
                            Pattern::Joints {
                                ratio: 1.3,
                                joint: 0.42,
                            },
                            0.1,
                            0.75,
                            k as u32,
                        ),
                        stuff::fractal([0.8; 3], 3, 0.12, k as u32 + 7),
                    ],
                ),
                index: 1.5,
                alpha: Grain::even(0.35),
                relief: None,
                through: 0.0,
                lying: false,
            }
            .woven(Weave::default())?;
            Ok(herd(shapes.clone(), copies, m))
        })
        .collect()
}

fn smog(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let ppb = 2.5e16;
    // Sunlight splits brown NO2; ozone and NO join again. The three settle in a few minutes.
    let mut gas = upper::SmogState {
        no: cx.get("no") * ppb,
        no2: cx.get("no2") * ppb,
        o3: 50.0 * ppb,
    };
    let split = 8.0e-3 * cx.si("atmos.upper_and_chemistry.smog_jno2_scale")?;
    let join = 1.9e-20 * cx.si("atmos.upper_and_chemistry.smog_k1_scale")?;
    for _ in 0..3600 {
        gas = upper::smog_step(gas, split, join, 0.5).map_err(text)?;
    }
    // Oxidation of vapours from fuel makes fine droplets. Their mass is an input; 3.5 m² of light is
    // scattered by a gram (urban haze; unverified) and a tenth is swallowed by soot.
    let load = cx.get("particles") * 1e-9;
    let lid = cx.get("lid");
    let haze = |l: f64| load * 3.5e3 * 1.6 * (l / 550e-9).powf(-1.4);
    let far = 26e3;
    let layer = |p: V| {
        let h = lid * (1.0 + 0.06 * noise(seed + 1, v(p.x / 3e3, 0.0, p.z / 3e3), 3));
        edge(h - p.y, 0.16 * lid)
            * (1.0 + 0.25 * noise(seed + 2, v(p.x / 2500.0, p.y / 160.0, p.z / 2500.0), 3))
    };
    let air = stretched(
        (v(-far, 0.0, -1.5 * far), v(far, 1.3 * lid, 1.5e3)),
        [40, 30, 50],
        layer,
        rgb::sampled(|l| 0.10 * haze(l.value()) + gas.no2 * brown(l.value())),
        rgb::sampled(|l| 0.90 * haze(l.value())),
        phases::hg(0.65)?,
    )?;
    let sun = aim(cx.get("sun").to_radians(), -0.5 * PI - 0.9);
    let hill = move |x: f64, z: f64| {
        // The eye stands on a hill at the edge of the town; mountains close the basin behind it.
        let r = x.hypot(z);
        let near = 150.0 * (-(r / 420.0).powi(2)).exp();
        let back = ((-z - 15e3) / 9e3).clamp(0.0, 1.0);
        near + 1500.0
            * back
            * (0.55 + 0.75 * noise(seed + 4, v(x, 0.0, z) * (1.0 / 6e3), 6))
            * (1.0 - ((r - 45e3) / 40e3).clamp(0.0, 1.0))
    };
    let mut primitives = day(cx, 0.10, sun)?;
    primitives.push(land(0.3, hill).round(stuff::turf(95)?)?);
    primitives.extend(blocks(seed, v(200.0, 0.0, -4300.0))?);
    let places = super::scenery::copse(seed, 500, (90.0, 1500.0), &hill);
    primitives.extend(Grove::new(cx, 20_000.0)?.at(seed, &places));
    Ok(Parts {
        primitives,
        volumes: vec![air],
        ..Parts::default()
    })
}

pub(super) const SMOG: Phenomenon = Phenomenon {
    id: "smog_city",
    label: "光化学スモッグの街",
    group: Group::Air,
    terms: &["PH-09-058", "PH-09-037"],
    about: "日の光が排気の二酸化窒素を割り、オゾンと細かい粒が増える。逆転層の下にたまった空気は、二酸化窒素が青い光を吸い、粒が光を散らして、茶色くかすむ。気体のつり合いは反応の式で、見え方は散乱の計算で決まる。粒の量は与える。街の並びは乱数",
    inputs: &[
        input("no2", "始めの二酸化窒素", "ppb", 90.0, 0.0, 500.0),
        input("no", "始めの一酸化窒素", "ppb", 30.0, 0.0, 500.0),
        input("particles", "細かい粒", "µg/m³", 38.0, 0.0, 500.0),
        input("lid", "逆転層の高さ", "m", 480.0, 100.0, 3000.0),
        input("sun", "太陽の高さ", "°", 28.0, 3.0, 85.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.0, 162.0, 0.0], [0.4, 161.5, -10.0], 21.0, Light::Void),
    build: smog,
};

fn drifting(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let wind = cx.get("wind");
    let air = Density::new(1.34);
    let g = Acceleration::new(cx.si("env.planet.surface_gravity")?);
    let one = Dimensionless::new;
    let drag = model::friction_velocity(
        Velocity::new(wind),
        Length::new(10.0),
        Length::new(cx.si("atmos.storms.blowing_snow_roughness")?),
        one(0.4),
    )
    .map_err(text)?;
    let least = Velocity::new(cx.si("atmos.storms.blowing_snow_threshold")?);
    if drag.value() <= least.value() {
        return Err("風が弱くて雪が舞わない".into());
    }
    let flux = model::blowing_snow_flux(
        drag,
        least,
        air,
        g,
        one(cx.si("atmos.storms.blowing_snow_saltation_coefficient")?),
    )
    .map_err(text)?;
    // Hopping grains fly up to `1.6 u*²/2g` and turbulence lifts some of them higher (Pomeroy & Gray 1990).
    let hop = 1.6 * drag.value().powi(2) / (2.0 * g.value());
    let deep = 3.0 * hop;
    let sigma = model::blowing_snow_extinction(
        flux,
        Velocity::new(0.5 * wind),
        Length::new(deep),
        Density::new(917.0),
        Length::new(6e-5),
    )
    .map_err(text)?;
    // Hard waves of old snow, long along the wind (`x`) and undercut in front.
    let ground = move |x: f64, z: f64| {
        let q = v(x / 3.4, 0.0, z / 0.8);
        let long = noise(seed, q, 4);
        let near = (1.0 - x.hypot(z) / 400.0).clamp(0.0, 1.0);
        0.085 * near * (long + 0.6 * long.abs())
            + 1.2 * noise(seed + 1, v(x / 90.0, 0.0, z / 60.0), 3) * (x.hypot(z) / 60.0).min(1.0)
    };
    let half = (70.0, 75.0);
    let run = wind * 0.6 * cx.time;
    // Gusts gather the flying snow into snakes that wander over the ground.
    let field = |p: V| {
        let h = p.y - ground(p.x, p.z);
        if h < -0.05 {
            return 0.0;
        }
        let s = p.x - run;
        let sway = 1.5 * noise(seed + 3, v(s / 14.0, 0.0, p.z / 9.0), 2);
        let snake = noise(seed + 4, v(s / 8.0, 0.0, (p.z + sway) / 1.5), 3);
        let gust = 0.6 + 0.9 * noise(seed + 5, v(s / 34.0, 0.0, p.z / 26.0), 2);
        let k = ((3.4 * snake - 0.35) * gust).max(0.0);
        let tall = deep * (0.7 + 3.0 * (gust * snake).max(0.0));
        let ends =
            edge(half.0 - p.x.abs() - 4.0, 8.0) * edge(half.1 - (p.z + 62.0).abs() - 4.0, 8.0);
        // A thin veil reaches higher.
        ends * (k * (-h.max(0.0) / tall).exp() + 0.02 * (-h.max(0.0) / 1.2).exp())
    };
    let snow = stretched(
        (
            v(-half.0, -1.0, -62.0 - half.1),
            v(half.0, 2.6, -62.0 + half.1),
        ),
        [300, 74, 420],
        field,
        flat(0.0),
        // Half of the light goes on almost straight.
        flat(0.5 * sigma),
        phases::hg(0.75)?,
    )?;
    let sun = aim(cx.get("sun").to_radians(), -0.5 * PI + 0.45);
    let mut primitives = day(cx, 0.12, sun)?;
    primitives.push(land(0.05, ground).round(stuff::snow(96)?)?);
    // Fence along the road, with posts every 2.5 m.
    let mut fence = Surf::default();
    let rng = Rng::new(seed, 0xFE);
    for i in 0..34u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let t = f64::from(i);
        let (x, z) = (4.6 - 0.55 * t, -5.5 - 2.4 * t);
        let y = ground(x, z);
        let lean = v(0.07 * (u(0) - 0.4), 1.0, 0.07 * (u(1) - 0.5)).normalized();
        let r = upright(lean, 0.3);
        let mut post = Surf::block(
            v(-0.05, -0.5, -0.05),
            v(0.05, 1.05 + 0.08 * u(2), 0.05),
            0.008,
        );
        post.map(|p| r.mul_vec(p) + v(x, y, z));
        fence.add(post);
        if i < 33 {
            let (a, b) = (v(x, y, z), v(x - 0.55, ground(x - 0.55, z - 2.4), z - 2.4));
            for h in [0.45, 0.85] {
                let path: Vec<V> = (0..=8)
                    .map(|k| {
                        let q = f64::from(k) / 8.0;
                        a + (b - a) * q + v(0.0, h - 0.10 * q * (1.0 - q), 0.0)
                    })
                    .collect();
                fence.add(Surf::tube(&path, 6, |_| 0.0035));
            }
        }
    }
    primitives.push(fence.round(stuff::pine(0.0, 97)?)?);
    let places: Vec<(V, f64)> = super::scenery::copse(seed, 220, (150.0, 900.0), &ground);
    primitives.extend(Grove::new(cx, 0.0)?.at(seed, &places));
    Ok(Parts {
        primitives,
        volumes: vec![snow],
        ..Parts::default()
    })
}

pub(super) const DRIFTING: Phenomenon = Phenomenon {
    id: "drifting_snow",
    label: "地吹雪",
    group: Group::Air,
    terms: &["PH-09-050"],
    about: "風が強くなると積もった雪の粒が跳ね、地面の近くを煙の帯のように流れる。運ばれる雪の量、跳ねる高さ、濃さは風の強さの式で決まる。帯の形と雪面の波の形は乱数で、空気の流れは解かない",
    inputs: &[
        input("wind", "高さ 10 m の風", "m/s", 15.0, 6.0, 35.0),
        input("sun", "太陽の高さ", "°", 11.0, 1.0, 70.0),
        SEED,
    ],
    duration: Some(10.0),
    view: View::new([0.0, 1.35, 0.0], [0.0, 0.85, -10.0], 44.0, Light::Void),
    build: drifting,
};

/// Conifer inside a coat of rime: the radius at a height and a direction, for a tree of the height 1.
struct Monster {
    seed: u64,
    /// Thickness of the rime on the windward side in units of the height.
    coat: f64,
    /// Direction from which the wind blows.
    from: V,
}

impl Monster {
    fn point(&self, a: f64, t: f64) -> V {
        let (s, c) = a.sin_cos();
        let out = v(c, 0.0, s);
        // Whorls of branches, short at the top.
        let bare = 0.20 * (1.0 - t).powf(0.75) * (1.0 + 0.07 * (2.0 * PI * t * 6.0).sin()) + 0.012;
        let facing = out.dot(self.from).max(0.0);
        let q = v(out.x * bare * 3.0, t * 1.6, out.z * bare * 3.0);
        let big = noise(self.seed, q * 2.4, 3);
        let knobs = super::storms::puffs(self.seed + 1, v(q.x, 0.75 * q.y, q.z) * 5.5, 3);
        // Feathers of rime grow against the wind, as "shrimp tails": rough on the windward side.
        let tails = super::storms::puffs(self.seed + 5, v(q.x * 9.0, q.y * 26.0, q.z * 9.0), 3);
        let grown = self.coat
            * (0.22 + 0.78 * facing)
            * (0.55 + 0.6 * big + 0.75 * knobs + (0.10 + 0.30 * facing) * tails)
            * (1.0 - 0.55 * t.powi(3));
        let r = (bare + grown) * ((1.0 - t) / 0.06).min(1.0).sqrt();
        // The coat of the top leans into the wind.
        out * r
            + self.from * (0.30 * self.coat * t * t)
            + v(0.0, t + 0.25 * self.coat * (tails - 0.5) * facing, 0.0)
    }

    fn shape(&self, fine: usize) -> Surf {
        Surf::grid(fine, fine, true, |a, b| {
            let t = (1.0 - b).clamp(0.0, 1.0);
            self.point(2.0 * PI * a, t)
        })
    }
}

fn rime(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let kelvin = 273.15 + cx.get("temperature");
    let wind = cx.get("wind");
    // Drops of the cloud stay liquid below 0 °C and freeze where they strike.
    let iced = ice::surface_icing(
        Density::new(cx.get("water") * 1e-3),
        Velocity::new(wind),
        Dimensionless::new(0.55),
        Dimensionless::new(1.0),
        // Exchange of heat of a twig of 1 cm in the wind.
        Quantity::new(26.0 * wind.sqrt()),
        Temperature::new(kelvin),
        Temperature::new(273.15),
        Quantity::new(4218.0),
        Quantity::new(3.34e5),
    )
    .map_err(text)?;
    if iced.ice_mass_flux.value() <= 0.0 {
        return Err("0 °C より暖かいと樹氷はできない".into());
    }
    // Density of rime by the size of the drops, the speed and the cold (Macklin 1962), 1000 kg/m³ at most.
    let r = 10.0;
    let rho = (110.0 * (r * wind / (273.15 - kelvin).max(0.5)).powf(0.76)).clamp(100.0, 900.0);
    let thick = iced.ice_mass_flux.value() / rho * cx.get("hours") * 3600.0;
    let from = v(0.86, 0.0, 0.51).normalized();
    let height = 6.0;
    let coat = (thick / height).min(0.40);
    let ground = move |x: f64, z: f64| {
        let r = x.hypot(z);
        let q = v(x, 0.0, z);
        // A slope of deep snow that falls away behind.
        let slope = -0.0022 * (-z - 34.0).max(0.0).powi(2);
        (0.35 * noise(seed + 1, q * 0.14, 3) + 0.03 * noise(seed + 2, v(x * 0.9, 0.0, z * 2.6), 3))
            * (r / 6.0).min(1.0)
            + slope.max(-900.0)
            + 700.0
                * ((r - 9e3) / 7e3).clamp(0.0, 1.0)
                * (0.9 + 0.7 * noise(seed + 3, q * (1.0 / 5e3), 6))
    };
    let shapes = (0..5u64)
        .map(|k| {
            Monster {
                seed: seed + 100 * k,
                coat: coat * (0.85 + 0.09 * k as f64),
                from,
            }
            .shape(330)
        })
        .map(|mut s| {
            // The front looks outwards.
            let up = {
                let t = s.t[s.t.len() / 2].map(|i| s.v[i as usize]);
                let n = (t[1] - t[0]).cross(t[2] - t[0]);
                n.dot(v(t[0].x, 0.0, t[0].z)) > 0.0
            };
            if !up {
                s.t.iter_mut().for_each(|t| t.swap(1, 2));
            }
            shared(s, true)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let rng = Rng::new(seed, 0x21E);
    let mut spots: Vec<(V, f64)> = Vec::new();
    for i in 0..900u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let z = -13.0 - 60.0 * u(0).powf(1.2);
        let x = (0.75 * -z + 2.0) * (2.0 * u(1) - 1.0);
        let size = height * (0.45 + 0.65 * u(2));
        let p = v(x, 0.0, z);
        // The way ahead of the eye stays free.
        let way = (x + 0.4 - 0.06 * z).abs() < 1.6 + 0.02 * -z;
        if !way
            && spots
                .iter()
                .all(|(q, s)| (*q - p).norm() > 0.42 * (s + size))
        {
            spots.push((p, size));
        }
    }
    let copies = spots
        .iter()
        .enumerate()
        .map(|(i, (p, size))| HerdCopy {
            mesh: (rng.uniform_f64(i as u32, 1, 0) * 5.0) as u32,
            // All coats face the wind.
            rotation: upright(v(0.0, 1.0, 0.0) - from * 0.06, 0.0).mul_turn(&from),
            scale: *size,
            position: v(p.x, ground(p.x, p.z) - 0.25, p.z),
        })
        .collect();
    let sun = aim(cx.get("sun").to_radians(), 0.5);
    let mut primitives = day(cx, 0.03, sun)?;
    primitives.push(land(0.05, ground).round(stuff::snow(98)?)?);
    primitives.push(herd(shapes, copies, frosted(99)?));
    Ok(primitives.into())
}

/// Turns that keep a direction; [`upright`] chooses its own axes.
trait Keep {
    fn mul_turn(self, from: &V) -> Self;
}

impl Keep for echo_core::math::Mat3<f64> {
    fn mul_turn(self, from: &V) -> Self {
        // `upright` turns about its axis by an unknown angle: undo it so that `from` stays in place.
        let q = self.mul_vec(*from);
        let a = from.z.atan2(from.x) - q.z.atan2(q.x);
        let (s, c) = a.sin_cos();
        echo_core::math::Mat3::from_rows([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) * self
    }
}

/// Rime: white grains of ice full of air, rougher than snow.
fn frosted(seed: u32) -> Result<Material, String> {
    stuff::Kit {
        tones: vec![
            rgb::reflectance([0.74, 0.78, 0.83]),
            rgb::reflectance([0.90, 0.92, 0.94]),
        ],
        tone: stuff::grain(
            0.7,
            (0.0, 1.0),
            vec![stuff::fractal([0.05; 3], 5, 0.3, seed)],
        ),
        index: 1.2,
        alpha: Grain::even(0.7),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![
                stuff::fractal([0.02, 0.008, 0.02], 4, 2.2e-3, seed + 1),
                stuff::fractal([0.004; 3], 3, 3.0e-4, seed + 2),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

pub(super) const RIME: Phenomenon = Phenomenon {
    id: "rime_tree",
    label: "樹氷",
    group: Group::Water,
    terms: &["PH-09-020", "PH-09-019"],
    about: "0 °C より冷たいのに凍っていない雲の粒が、風に運ばれて木に当たった瞬間に凍り、風上へ向かって育つ。付く氷の量、凍る割合、氷の軽さを風と気温から計算して、木を覆う厚さを決める。木の形とこぶ、羽の形は乱数",
    inputs: &[
        input("temperature", "気温", "°C", -11.0, -30.0, 2.0),
        input("wind", "風", "m/s", 14.0, 2.0, 40.0),
        input("water", "過冷却の水滴の量", "g/m³", 0.18, 0.01, 1.0),
        input("hours", "雲の中の時間", "時間", 60.0, 1.0, 1000.0),
        input("sun", "太陽の高さ", "°", 24.0, 3.0, 70.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.0, 1.7, 0.0], [0.0, 2.15, -10.0], 46.0, Light::Void),
    build: rime,
};

fn wires(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let one = Dimensionless::new;
    let wire = cx.si("atmos.storms.wet_snow_wire_diameter")?;
    // Wet flakes stick where the water between them holds them; dry ones bounce off.
    let stick = model::snow_adhesion_efficiency(
        one(cx.get("wet") * 1e-2),
        one(cx.si("atmos.storms.wet_snow_liquid_threshold")?),
        one(cx.si("atmos.storms.wet_snow_adhesion_scale")?),
    )
    .map_err(text)?;
    let speed = model::snow_relative_speed(Velocity::new(cx.get("wind")), Velocity::new(1.5))
        .map_err(text)?;
    let rho = 100.0 + 200.0 * (cx.get("wet") / 15.0).min(2.0);
    let mut d = wire;
    let mut mass = 0.0;
    let dt = 60.0;
    for _ in 0..(cx.get("hours") * 3600.0 / dt) as usize {
        let rate = model::snow_mass_rate(
            one(1.0),
            stick,
            Density::new(cx.get("snow") * 1e-3),
            speed,
            Length::new(d),
        )
        .map_err(text)?;
        mass += rate * dt;
        // The sleeve turns the wire as it grows and becomes round.
        d = (wire * wire + 4.0 * mass / (PI * rho)).sqrt();
    }
    let ground = rolling(seed, 18.0, 90.0);
    let mut primitives = vec![land(0.05, &ground).round(stuff::snow(101)?)?];
    // Poles 32 m apart along a road, with three wires.
    let gap = 32.0;
    let line = |k: f64| v(2.4 + 0.02 * k, 0.0, 4.0 - gap * k);
    let (mut wood, mut metal, mut white) = (Surf::default(), Surf::default(), Surf::default());
    let arm = 7.6;
    for k in 0..9 {
        let p = line(f64::from(k));
        let y = ground(p.x, p.z);
        let foot = v(p.x, y - 0.5, p.z);
        let path: Vec<V> = (0..=6)
            .map(|i| foot + v(0.0, 9.0 * f64::from(i) / 6.0, 0.0))
            .collect();
        wood.add(Surf::tube(&path, 20, |i| 0.15 - 0.008 * i as f64));
        wood.add(Surf::block(
            v(p.x - 1.0, y + arm - 0.25, p.z - 0.05),
            v(p.x + 1.0, y + arm - 0.13, p.z + 0.05),
            0.01,
        ));
        let cap = |lo: V, hi: V, h: f64, s: u64| {
            let mut c = Surf::block(lo, v(hi.x, hi.y + h, hi.z), 0.45 * h);
            c.map(|q| q + v(0.0, 0.25 * h * noise(seed + s, q * 6.0, 2), 0.0));
            c
        };
        let h = 3.2 * (d - wire);
        white.add(cap(
            v(p.x - 0.98, y + arm - 0.13, p.z - 0.06),
            v(p.x + 0.98, y + arm - 0.13, p.z + 0.06),
            h,
            1,
        ));
        white.add(cap(
            v(p.x - 0.11, y + 8.5, p.z - 0.11),
            v(p.x + 0.11, y + 8.5, p.z + 0.11),
            1.3 * h,
            2,
        ));
        // Snow driven against the windward side of the pole.
        let side: Vec<V> = (0..=40)
            .map(|i| foot + v(0.07, 0.4 + 8.4 * f64::from(i) / 40.0, 0.07))
            .collect();
        white.add(Surf::tube(&side, 12, |i| {
            0.115 + 0.03 * noise(seed + 9, v(i as f64 * 0.5, f64::from(k), 0.0), 3)
        }));
    }
    let load = 9.81 * (mass + 0.5);
    for k in 0..8 {
        let (a, b) = (line(f64::from(k)), line(f64::from(k + 1)));
        for (j, x) in [-0.9, -0.45, 0.9].into_iter().enumerate() {
            let at = |p: V| v(p.x + x, ground(p.x, p.z) + arm, p.z);
            let (a, b) = (at(a), at(b));
            // Sag of a stretched wire: `w L²/8T`, with the pull of 1.2 kN.
            let sag = load * gap * gap / (8.0 * 1200.0);
            let n = 420;
            let path: Vec<V> = (0..=n)
                .map(|i| {
                    let q = f64::from(i) / f64::from(n);
                    a + (b - a) * q - v(0.0, 4.0 * sag * q * (1.0 - q), 0.0)
                })
                .collect();
            metal.add(Surf::tube(&path, 8, |_| 0.5 * wire));
            // Pieces of the sleeve have fallen off.
            let key = seed + 20 + 3 * k as u64 + j as u64;
            let on = |i: usize| noise(key, v(i as f64 / 46.0, 0.0, 0.0), 3) > -0.42;
            let mut i = 0;
            while i < path.len() {
                let start = i;
                while i < path.len() && on(i) {
                    i += 1;
                }
                if i > start + 3 {
                    let piece = &path[start..i];
                    let last = piece.len() - 1;
                    white.add(Surf::tube(piece, 14, |m| {
                        let end = (m.min(last - m) as f64 / 1.5 + 0.35).min(1.0).sqrt();
                        0.5 * d
                            * end
                            * (1.0 + 0.16 * noise(key + 7, v(m as f64 * 0.35, 0.0, 0.0), 3))
                    }));
                }
                i += 1;
            }
        }
    }
    primitives.push(wood.round(stuff::pine(0.0, 102)?)?);
    primitives.push(metal.round(stuff::glaze([0.03, 0.03, 0.03], 0.4, 103)?)?);
    primitives.push(white.round(stuff::snow(104)?)?);
    let places: Vec<(V, f64)> = super::scenery::copse(seed, 260, (40.0, 420.0), &ground);
    primitives.extend(Grove::new(cx, 0.0)?.at(seed, &places));
    // Clear weather after the snow.
    primitives.extend(day(cx, 0.05, aim(cx.get("sun").to_radians(), 0.6))?);
    Ok(primitives.into())
}

pub(super) const WIRES: Phenomenon = Phenomenon {
    id: "wet_snow_wires",
    label: "電線の着雪",
    group: Group::Water,
    terms: &["PH-09-049"],
    about: "0 °C 近くの湿った雪は、間の水で互いにくっつき、電線の周りに筒になって育つ。水分ごとの付きやすさ、風と落ちる速さから太さを計算し、重さで電線のたるみを決める。落ちた所と表面の凹凸は乱数",
    inputs: &[
        input("wet", "雪に含まれる水", "%", 15.0, 0.0, 40.0),
        input("snow", "空気の中の雪の量", "g/m³", 0.7, 0.05, 5.0),
        input("wind", "風", "m/s", 3.0, 0.0, 20.0),
        input("hours", "降り続いた時間", "時間", 5.0, 0.2, 48.0),
        input("sun", "太陽の高さ", "°", 26.0, 3.0, 85.0),
        SEED,
    ],
    duration: None,
    view: View::new([-2.2, 1.8, 14.0], [2.1, 6.9, -28.0], 17.0, Light::Void),
    build: wires,
};

/// Growth of a hailstone: the outer radius of each layer (m) and whether it froze at once (white with
/// bubbles) or slowly from a wet skin (clear).
pub(super) fn layers(cx: &Cx, last: f64) -> Result<Vec<(f64, bool)>, String> {
    let g = Acceleration::new(cx.si("env.planet.surface_gravity")?);
    let density = cx.si("atmos.s09b.hail_density")?;
    let (lift, wet) = (cx.get("updraft"), cx.get("water") * 1e-3);
    let mut stone = ice::HailParticle::new(
        Length::new(2.5e-3),
        Density::new(density),
        Length::new(5200.0),
    )
    .map_err(text)?;
    let mut out: Vec<(f64, bool)> = Vec::new();
    let dt = 2.0;
    let mut t = 0.0;
    while stone.radius.value() < last {
        let (r, h) = (stone.radius.value(), stone.height.value());
        // Air 0.65 °C colder every hundred metres; 0 °C at 3.8 km.
        let kelvin = 273.15 - 6.5e-3 * (h - 3800.0);
        let air = 1.2 * (-h / 8500.0).exp();
        let fall = ice::hail_terminal_velocity(
            Length::new(2.0 * r),
            Density::new(density),
            Density::new(air),
            Quantity::new(1.6e-5),
            g,
        )
        .map_err(text)?;
        // The updraft comes in surges, and the stone drifts through richer and poorer cloud.
        let surge = lift * (1.0 + 0.35 * (2.0 * PI * t / 190.0).sin());
        let rich = wet * (1.0 + 0.55 * (2.0 * PI * t / 118.0 + 1.0).sin());
        let cold = Temperature::new(kelvin.min(272.0));
        // Exchange of heat of a sphere in its fall, with the cooling by evaporation (Nu ≈ 0.6 √Re).
        let re = 2.0 * r * fall.value() * air / 1.6e-5;
        let heat = 2.0 * 0.6 * re.sqrt() * 0.024 / (2.0 * r);
        let most = ice::wet_growth_limit_lwc(
            Length::new(r),
            fall,
            Dimensionless::new(0.8),
            Quantity::new(heat),
            cold,
            Temperature::new(273.15),
            Quantity::new(3.34e5),
            Quantity::new(4218.0),
        )
        .map_err(text)?;
        let white = rich < most.value();
        stone
            .advance_collection(
                Time::new(dt),
                fall,
                Velocity::new(surge.max(0.0)),
                Density::new(rich.max(0.0)),
                Dimensionless::new(0.8),
            )
            .map_err(text)?;
        // The stone stays in the part of the cloud with drops.
        stone.height = Length::new(stone.height.value().clamp(4300.0, 8200.0));
        match out.last_mut() {
            Some(l) if l.1 == white => l.0 = stone.radius.value(),
            _ => out.push((stone.radius.value(), white)),
        }
        t += dt;
        if t > 7200.0 {
            return Err("この条件では、この大きさまで育たない".into());
        }
    }
    Ok(out)
}

/// Outline of a stone of the mean radius 1: knobs grow on large hail.
fn knobbly(seed: u64, d: V, size: f64) -> f64 {
    let k = (size / 0.02).clamp(0.2, 1.6);
    1.0 + k
        * (0.10 * noise(seed, d * 1.3, 2)
            + 0.085 * (super::storms::puffs(seed + 1, d * 1.4, 2) - 0.45))
}

fn stone(seed: u64, size: f64, fine: u32) -> Result<Surf, String> {
    let ball = icosphere(1.0, fine).map_err(text)?;
    let mut s = Surf {
        v: ball.vertices,
        t: ball.triangles,
    };
    s.map(|p| {
        let r = knobbly(seed, p, size);
        v(p.x * r, 0.9 * p.y * r, p.z * r)
    });
    Ok(s)
}

/// Hail ice as seen from outside: milky, with a wet skin.
fn milky(seed: u32, clear: f64) -> Result<Material, String> {
    let c = |k: f64| rgb::reflectance([0.80 * k, 0.84 * k, 0.87 * k]);
    stuff::Kit {
        tones: vec![c(0.45), c(0.8), c(1.0)],
        tone: stuff::grain(
            0.72 - 0.3 * clear,
            (0.0, 1.0),
            vec![
                stuff::fractal([0.012; 3], 5, 0.4, seed),
                stuff::term(Pattern::Grains, 0.0012, 0.10, seed + 1),
            ],
        ),
        index: 1.31,
        alpha: stuff::grain(
            0.10,
            (0.03, 0.5),
            vec![stuff::fractal([0.008; 3], 3, 0.09, seed + 2)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.004; 3], 3, 1.2e-4, seed + 3)],
        )),
        through: 0.25,
        lying: false,
    }
    .made()
}

fn hail(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let size = 0.5e-2 * cx.get("size");
    let rings = layers(cx, size)?;
    // Graupel: a flake that has gathered more frozen drops than its own ice.
    let (flake, r) = (2.0e-7, 1.6e-3);
    let whole = 4.0 / 3.0 * PI * r * r * r * 350.0;
    let kind = ice::classify_graupel(Mass::new(whole), Mass::new(whole - flake)).map_err(text)?;
    if kind != ice::RimeClass::Graupel {
        return Err("あられにならない".into());
    }
    let table = 0.024;
    let mut primitives = crate::find("meadow")
        .ok_or("no meadow")?
        .build(
            cx.params,
            &[("clearing".into(), 0.55), ("height".into(), 9.0)],
            0.0,
        )?
        .primitives;
    let ground_at = |p: &[Primitive], x: f64, z: f64| foot(&p[..1], x, z);
    // Flat stone in the grass to lay the cut hail on.
    let slab = {
        let (nu, nw) = (150, 90);
        let mut s = Surf::grid(nu, nw, true, |a, b| {
            let t = 2.0 * PI * a;
            let q = b * PI;
            let e = |x: f64, k: f64| x.abs().powf(k) * x.signum();
            let ring = e(q.sin(), 0.25);
            let rim = 1.0 + 0.10 * noise(seed + 60, v(2.0 * t.cos(), 0.0, 2.0 * t.sin()), 4);
            let p = v(
                0.30 * rim * ring * t.cos(),
                0.028 * e(q.cos(), 0.35),
                -0.22 * rim * ring * t.sin(),
            );
            p + v(0.0, 0.0012 * noise(seed + 61, p * 16.0, 4), 0.0)
        });
        s.map(|p| p + v(0.0, table - 0.028, 0.0));
        let t = s.t[s.t.len() / 2].map(|i| s.v[i as usize]);
        if (t[1] - t[0]).cross(t[2] - t[0]).dot(v(t[0].x, 0.0, t[0].z)) < 0.0 {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        s
    };
    primitives.push(slab.round(stuff::stone("rock_basalt_fresh", 111)?)?);
    // The cut stone: half a ball with its flat side towards the eye, tilted up.
    let rng = Rng::new(seed, 0x4A11);
    let outline = |a: f64| knobbly(seed + 70, v(a.cos(), a.sin(), 0.0), size);
    let back = Surf::grid(160, 50, true, |a, b| {
        let t = 2.0 * PI * a;
        let (s, c) = (0.5 * PI * b).sin_cos();
        let d = v(c * t.cos(), c * t.sin(), -s);
        d * (size * knobbly(seed + 70, d, size))
    });
    let face = Surf::grid(160, 24, true, |a, b| {
        let t = 2.0 * PI * a;
        v(t.cos(), t.sin(), 0.0) * (size * outline(t) * b)
    });
    let texels = 700usize;
    // White layers are full of bubbles; clear ones let the dark behind show through. Bubbles also stand in
    // rows along the way the ice grew.
    let image: Vec<[f32; 4]> = (0..texels * texels)
        .map(|i| {
            let x = 2.4 * ((i % texels) as f64 + 0.5) / texels as f64 - 1.2;
            let y = 1.2 - 2.4 * ((i / texels) as f64 + 0.5) / texels as f64;
            let (r, t) = (x.hypot(y), y.atan2(x));
            // Layers follow the knobs more and more towards the outside, about a core off the middle.
            let warp = 1.0 + (outline(t) - 1.0) * r.min(1.0);
            let wave = 0.018 * noise(seed + 80, v(3.0 * t.cos(), 3.0 * t.sin(), 5.0 * r), 3);
            let depth = (r / warp + wave) * size;
            let k = rings
                .iter()
                .position(|l| depth <= l.0)
                .unwrap_or(rings.len() - 1);
            let blend = |w: f64| {
                // Soft borders between the layers.
                let mut m = if rings[k].1 { 1.0 } else { 0.0 };
                if k > 0 {
                    let d = (depth - rings[k - 1].0) / w;
                    if (0.0..1.0).contains(&d) {
                        m = m * d + if rings[k - 1].1 { 1.0 - d } else { 0.0 };
                    }
                }
                m
            };
            let milk = blend(0.035 * size);
            let spokes =
                (noise(seed + 81, v(26.0 * t.cos(), 26.0 * t.sin(), 1.5 * r), 3) - 0.1).max(0.0);
            let dots = (noise(seed + 82, v(x, y, 0.0) * 55.0, 2) - 0.45).max(0.0) * 1.6;
            let c = 0.10
                + 0.62 * milk * (0.85 + 0.3 * noise(seed + 83, v(x, y, 0.0) * 9.0, 4))
                + (0.20 * spokes + 0.45 * dots) * (1.0 - milk);
            let c = c.clamp(0.02, 0.92) as f32;
            [0.93 * c, 0.98 * c, c, 1.0]
        })
        .collect();
    let uv = |p: V| {
        [
            (0.5 + p.x / size / 2.4) as f32,
            (0.5 - p.y / size / 2.4) as f32,
        ]
    };
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(texels, texels, image).ok_or("image")?),
            uvs: Arc::new(
                face.t
                    .iter()
                    .map(|t| t.map(|i| uv(face.v[i as usize])))
                    .collect(),
            ),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new([0, 1, 2].map(|k| rgb::sampled(|l| rgb::basis_at(l)[k]))),
    };
    let tilt = 0.52f64;
    let (st, ct) = tilt.sin_cos();
    let lay = move |p: V| {
        // The face turns up by `tilt` from the upright.
        let q = v(p.x, p.y * ct + p.z * st, p.z * ct - p.y * st);
        q + v(-0.012, table + 0.93 * size * ct, 0.02)
    };
    let (mut back, mut front) = (back, face);
    let outward = |s: &mut Surf, d: V| {
        let t = s.t[s.t.len() / 3].map(|i| s.v[i as usize]);
        if (t[1] - t[0]).cross(t[2] - t[0]).dot(d) < 0.0 {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
    };
    outward(&mut back, v(0.0, 0.0, -1.0));
    [&mut back, &mut front].into_iter().for_each(|s| s.map(lay));
    primitives.push(back.round(milky(112, 0.3)?)?);
    primitives.push(front.with(Material::lambertian(flat(1.0)).with_reflectance_map(map))?);
    // Whole stones on the slab and in the grass around it, and graupel between them.
    let kinds = (0..6u64)
        .map(|k| {
            shared(
                stone(seed + 200 + 10 * k, 0.012 + 0.004 * k as f64, 5)?,
                true,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let on_slab = |x: f64, z: f64| (x / 0.27).powi(2) + (z / 0.19).powi(2) < 1.0;
    let mut stones = Vec::new();
    let free = |x: f64, z: f64, r: f64, k: u32, stones: &mut Vec<HerdCopy>, base: f64| {
        let away = (x + 0.012).hypot(z - 0.005) > size * 1.25 + r
            && !(x.abs() < 0.05 && z > 0.0 && z < 0.2);
        if away
            && stones
                .iter()
                .all(|c| (c.position.x - x).hypot(c.position.z - z) > 0.95 * (c.scale + r))
        {
            stones.push(HerdCopy {
                mesh: k % 6,
                rotation: upright(v(0.0, 1.0, 0.0), 1.7 * f64::from(k)),
                scale: r,
                position: v(x, base + 0.86 * r, z),
            });
        }
    };
    for (i, (x, z, k)) in [
        (0.066, 0.012, 0.62),
        (0.105, -0.055, 0.45),
        (-0.115, -0.03, 0.55),
        (-0.075, 0.085, 0.30),
    ]
    .into_iter()
    .enumerate()
    {
        free(x, z, k * size, i as u32, &mut stones, table);
    }
    for i in 0..1100u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (rad, a) = (0.05 + 5.0 * u(0).powf(1.5), 2.0 * PI * u(1));
        let (x, z) = (rad * a.cos(), rad * a.sin());
        // Many small and few large ones: the number falls off as an exponential of the size.
        let r = (0.0045 - 0.0042 * (1.0 - 0.985 * u(2)).ln()).min(0.6 * size);
        let base = if on_slab(x, z) {
            table
        } else {
            ground_at(&primitives, x, z)
        };
        free(x, z, r, i, &mut stones, base);
    }
    primitives.push(herd(kinds, stones, milky(113, 0.0)?));
    let grain = {
        // Soft cones and lumps of frozen drops.
        let ball = icosphere(1.0, 4).map_err(text)?;
        let mut s = Surf {
            v: ball.vertices,
            t: ball.triangles,
        };
        s.map(|p| {
            let q = p * (1.0 + 0.22 * noise(seed + 90, p * 4.0, 3));
            v(
                q.x * (1.0 - 0.28 * q.y),
                1.12 * q.y,
                q.z * (1.0 - 0.28 * q.y),
            )
        });
        shared(s, true)?
    };
    let pellets = (0..520u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let (x, z) = (0.52 * (u(0) - 0.5), 0.36 * (u(1) - 0.5));
            let k = r * (0.55 + 0.7 * u(2));
            HerdCopy {
                mesh: 0,
                rotation: upright(v(2.0 * u(3) - 1.0, 0.6, 2.0 * u(4) - 1.0), 6.0 * u(5)),
                scale: k,
                position: v(x, table + 0.9 * k, z),
            }
        })
        .filter(|c| {
            on_slab(1.08 * c.position.x, 1.08 * c.position.z)
                && (c.position.x + 0.012).hypot(c.position.z - 0.005) > 1.15 * size
        })
        .collect();
    primitives.push(herd(vec![grain], pellets, stuff::snow(114)?));
    let sun = aim(cx.get("sun").to_radians(), 2.4);
    primitives.extend(day(cx, 0.15, sun)?);
    Ok(primitives.into())
}

pub(super) const HAIL: Phenomenon = Phenomenon {
    id: "hailstones",
    label: "雹の断面とあられ",
    group: Group::Water,
    terms: &["PH-09-046", "PH-09-047"],
    about: "強い上昇気流の中で、冷たい水滴を集めて育つ雹。水滴がすぐ凍ると泡を含んだ白い層、集まる水が多くてゆっくり凍ると透明な層になる。落ちる速さ、熱の出入り、上昇気流の強弱から層の並びを計算する。小さな白い粒は、雪の結晶に水滴が凍りついたあられ。こぶの形と泡の場所は乱数",
    inputs: &[
        input("size", "雹の直径", "cm", 5.0, 1.0, 11.0),
        input("updraft", "上昇気流", "m/s", 32.0, 5.0, 70.0),
        input("water", "過冷却の水滴の量", "g/m³", 2.6, 0.2, 8.0),
        input("sun", "太陽の高さ", "°", 34.0, 3.0, 85.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.03, 0.17, 0.27], [0.006, 0.036, 0.0], 29.0, Light::Void),
    build: hail,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Layers follow each other outwards, clear after white, up to the size that is asked for.
    #[test]
    fn hail_grows_in_layers() {
        let cx = Cx::new(crate::library::params(), HAIL.inputs, &[], 0.0).unwrap();
        let l = layers(&cx, 0.025).unwrap();
        assert!(l.len() >= 5, "{l:?}");
        assert!(l.windows(2).all(|w| w[1].0 > w[0].0 && w[1].1 != w[0].1));
        assert!((l.last().unwrap().0 - 0.025).abs() < 1e-3);
        // Poor cloud never wets the stone: one white layer.
        let dry = Cx::new(
            crate::library::params(),
            HAIL.inputs,
            &[("water".into(), 0.4)],
            0.0,
        )
        .unwrap();
        assert_eq!(layers(&dry, 0.008).unwrap().len(), 1);
    }

    /// Nitrogen dioxide swallows violet and lets red pass: brown.
    #[test]
    fn nitrogen_dioxide_is_brown() {
        assert!(brown(400e-9) > 20.0 * brown(620e-9));
    }
}
