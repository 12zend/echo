//! Walls of dust, rotating storms, shelf clouds, fronts and breaking waves of cloud.

use std::f64::consts::PI;

use echo_atmos::storms as model;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Temperature, Time, Velocity,
};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::Volume;
use rayon::prelude::*;

use super::heaven::{Heaven, aim, far_disk, sun_size};
use super::scenery::{fields, land};
use super::{SEED, text};
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

/// Dome and Sun of a day with haze of the optical depth `haze`.
pub(super) fn day(cx: &Cx, haze: f64, sun: V) -> Result<Vec<Primitive>, String> {
    let sky = Heaven::clear(cx, haze)?;
    Ok(vec![
        sky.chart(2.0, sun).dome()?,
        far_disk(sun, sun_size(cx)?, &sky.beam(500.0, sun)),
    ])
}

/// Extinction (1/m) of `load` kg/m³ of drops or grains with the radius `r` (m) and the density `rho`.
fn murk(load: f64, r: f64, rho: f64) -> f64 {
    3.0 * load / (2.0 * rho * r)
}

/// Cloud of drops with the extinction `sigma` at the density 1. Three quarters of the light, which the
/// drops send on almost straight, count as not scattered (δ scaling: Joseph, Wiscombe & Weinman 1976).
pub(super) fn vapour(
    bounds: (V, V),
    n: [usize; 3],
    sigma: f64,
    field: impl Fn(V) -> f64 + Sync,
) -> Result<Volume, String> {
    let g = (0.86 - 0.75) / (1.0 - 0.75);
    stretched(
        bounds,
        n,
        field,
        flat(0.0),
        flat(0.25 * sigma),
        phases::hg(g)?,
    )
}

/// Round bulges with sharp creases between them, 0 to 1: the look of rising lumps of air.
pub(super) fn puffs(seed: u64, p: V, octaves: u32) -> f64 {
    let (mut sum, mut a, mut q, mut all) = (0.0, 1.0, p, 0.0);
    for o in 0..octaves {
        sum += a * (2.6 * noise(seed + u64::from(o), q, 1).abs()).min(1.0);
        all += a;
        a *= 0.5;
        q = q * 2.1 + v(3.7, 9.1, 5.3);
    }
    sum / all
}

/// Smooth step of `x` over the width `w` around zero.
pub(super) fn edge(x: f64, w: f64) -> f64 {
    let t = (x / w + 0.5).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sandstorm(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (wind, high) = (cx.get("wind"), cx.get("height"));
    let one = Dimensionless::new;
    let air = Density::new(cx.si("atmos.storms.tornado_air_density")?);
    let g = Acceleration::new(cx.si("env.planet.surface_gravity")?);
    let u = model::friction_velocity(
        Velocity::new(wind),
        Length::new(10.0),
        Length::new(cx.si("atmos.storms.dust_roughness")?),
        one(0.4),
    )
    .map_err(text)?;
    let least = model::threshold_friction_velocity(
        one(cx.si("atmos.storms.dust_threshold_coefficient")?),
        Density::new(2650.0),
        g,
        Length::new(cx.si("atmos.storms.dust_grain_diameter")?),
        air,
    )
    .map_err(text)?;
    if u.value() <= least.value() {
        return Err("風が弱くて砂が動かない".into());
    }
    let hop = model::dust_flux(
        u,
        least,
        air,
        g,
        one(cx.si("atmos.storms.dust_emission_coefficient")?),
    )
    .map_err(text)?;
    // Hopping sand knocks fine dust out of a soil with a tenth of clay: 10^(13.4·0.1 − 6) per centimetre
    // of the flux (Marticorena & Bergametti 1995). The cloud keeps what it gathers over the way.
    let knock = 10f64.powf(13.4 * 0.1 - 6.0) * 100.0;
    let load = knock * hop * cx.get("fetch") * 1e3 / (wind * high);
    let sigma = murk(load, 5e-6, 2650.0);
    let front = -cx.get("distance") + wind * (cx.time - 30.0);
    let (wide, deep) = (5200.0, 2600.0);
    let lo = v(-wide, 0.0, front - deep);
    let hi = v(wide, 1.45 * high, front + 0.45 * high);
    let turn = 0.02 * cx.time;
    let field = |p: V| {
        let y = p.y / high;
        let q = v(p.x, p.y, p.z - front);
        // Cold air that runs under warm air: a nose near the ground, then billows that fall back.
        let bend = 0.55 * high * noise(seed, v(p.x / 2300.0, 0.0, 0.0), 3);
        let base =
            bend + high * (0.16 - 0.75 * (y - 0.14).max(0.0).powf(1.6) - 0.6 * (0.10 - y).max(0.0));
        let top = high * (0.92 + 0.35 * noise(seed + 1, v(p.x / 1500.0, 0.0, q.z / 1500.0), 3));
        let d = (base - q.z).min(1.2 * (top - p.y));
        if d < -0.45 * high {
            return 0.0;
        }
        let inside = if d > 0.42 * high {
            1.0
        } else {
            let lump = puffs(
                seed + 2,
                v(p.x, p.y * 1.15 - 40.0 * turn, q.z) * (1.0 / 420.0) + v(0.0, 0.0, turn),
                5,
            );
            edge(d + 0.62 * high * (lump - 0.42), 45.0)
        };
        let ends = edge(wide - p.x.abs() - 500.0, 900.0) * edge(q.z + deep - 400.0, 700.0);
        // Coarse grains stay low.
        inside * ends * (0.55 + 0.9 * (-3.0 * y).exp())
    };
    // Soil swallows blue light: albedo of a grain 0.80 at 400 nm to 0.98 at 700 nm (unverified).
    let kept = |l: f64| 0.80 + 0.18 * ((l - 400e-9) / 300e-9).clamp(0.0, 1.0).powf(0.7);
    // Half of the light goes on almost straight and counts as not scattered.
    let dust = stretched(
        (lo, hi),
        [400, 84, 120],
        field,
        rgb::sampled(|l| sigma * (1.0 - kept(l.value()))),
        rgb::sampled(|l| 0.5 * sigma * kept(l.value())),
        phases::hg(0.4)?,
    )?;
    let ground = move |x: f64, z: f64| {
        let q = v(x, 0.0, z);
        0.05 * noise(seed + 8, q * 0.22, 4)
            + 2.2 * noise(seed + 9, q * (1.0 / 160.0), 3) * (x.hypot(z) / 150.0).min(1.0)
    };
    let mut primitives = day(cx, 0.35, aim(cx.get("sun").to_radians(), 0.9))?;
    primitives.push(land(0.1, ground).round(stuff::sand("sand_del2_dry", 81)?)?);
    primitives.extend(shrubs(cx, seed, &ground)?);
    Ok(Parts {
        primitives,
        volumes: vec![dust],
        ..Parts::default()
    })
}

/// Dry tufts on a plain.
fn shrubs(cx: &Cx, seed: u64, ground: &impl Fn(f64, f64) -> f64) -> Result<Vec<Primitive>, String> {
    let rng = echo_core::rng::Rng::new(seed, 0x5A2D);
    let places: Vec<(V, f64)> = (0..260u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let r = 6.0 + 240.0 * u(0);
            let (s, c) = (2.0 * PI * u(1)).sin_cos();
            // Low bushes: the bare crown of a tree sunk into the ground.
            let k = 0.06 + 0.08 * u(2);
            (v(r * c, ground(r * c, r * s) - 3.2 * k, r * s), k)
        })
        .collect();
    Ok(super::scenery::Grove::new(cx, 9000.0)?.at(seed, &places))
}

pub(super) const SANDSTORM: Phenomenon = Phenomenon {
    id: "sandstorm",
    label: "砂嵐の壁",
    group: Group::Air,
    terms: &["PH-09-051"],
    about: "嵐から流れ出た冷たい空気が、砂を跳ねさせて細かい塵を巻き上げ、高さ 1 km ほどの壁になって進む。塵の濃さは風の強さと土の式で決まり、太陽の光の散乱を計算する。壁の形は、重い空気の先端の決まった形に乱数のこぶを足したもので、流れは解かない",
    inputs: &[
        input("wind", "高さ 10 m の風", "m/s", 20.0, 5.0, 45.0),
        input("height", "壁の高さ", "m", 1000.0, 200.0, 2500.0),
        input("fetch", "塵を集めてきた距離", "km", 60.0, 1.0, 500.0),
        input("distance", "壁までの距離", "m", 2300.0, 600.0, 8000.0),
        input("sun", "太陽の高さ", "°", 38.0, 5.0, 85.0),
        SEED,
    ],
    duration: Some(60.0),
    view: View::new([0.0, 1.8, 0.0], [0.0, 3.7, -10.0], 48.0, Light::Void),
    build: sandstorm,
};

fn supercell(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let g = Acceleration::new(cx.si("env.planet.surface_gravity")?);
    let up = model::updraft_limit(cx.get("cape")).map_err(text)?.value();
    let (base, core) = (cx.get("base"), 1e3 * cx.get("core"));
    let spin = cx.get("spin");
    // Turn of the air in the core: half of its vorticity.
    let omega = 0.5
        * model::solid_body_vorticity(Velocity::new(spin), Length::new(core))
            .map_err(text)?
            .value();
    // Half of the greatest speed is left at the tropopause and carries the top beyond it, `w/N`.
    let roof = 11_500.0;
    let over = 0.5 * up / 0.021 * (g.value() / 9.81).sqrt();
    let centre = v(0.0, 0.0, -1e3 * cx.get("distance"));
    let turn = omega * cx.time;
    // Air climbs by `w` while it turns by `v`: rising bands wind up around the core. Near the base it
    // climbs slowly, so the bands lie almost level.
    let bands = |q: V, k: u64| {
        let (r, a) = (q.x.hypot(q.z), q.z.atan2(q.x));
        let climb = (0.12 + (q.y - base) / 9e3) * up / spin;
        let wound = a + turn - (q.y - base) / (climb * r.max(0.4 * core));
        noise(
            seed + k,
            v(
                1.6 * wound.cos(),
                (q.y - 0.16 * r) / 300.0,
                1.6 * wound.sin(),
            ),
            3,
        )
    };
    let low = |p: V| {
        let q = p - centre;
        let r = q.x.hypot(q.z);
        let y = q.y - base;
        // Bell of the updraft: wide plates at the foot, narrow above, a lowered base in the middle.
        let wall = -420.0 * (-(r / (0.42 * core)).powi(2)).exp();
        let bell = core * (0.92 + 0.42 * (-(y - 500.0).powi(2) / 5e5).exp() - 0.05 * y / 1e3);
        let side = bell - r;
        let foot = y - wall - 0.10 * (r - 0.4 * core).max(0.0);
        let d = side.min(1.6 * foot);
        if d < -900.0 {
            return 0.0;
        }
        let ragged = 620.0 * bands(q, 0)
            + 260.0
                * (puffs(seed + 5, q * (1.0 / 1500.0), 4) - 0.4)
                * (y / 1800.0).clamp(0.05, 1.6);
        edge(d + ragged, 150.0)
    };
    let half = 1.75 * core;
    let mid = 6200.0;
    let bell = vapour(
        (
            centre + v(-half, base - 700.0, -half),
            centre + v(half, mid, half),
        ),
        [220, 84, 220],
        cx.get("thick") * 1e-3,
        low,
    )?;
    // Tower and anvil, which the wind up there draws out.
    let (wide, long) = (4.6 * core, 7.0 * core);
    let high = |p: V| {
        let q = p - centre;
        let r = q.x.hypot(q.z);
        let tower = core * (0.80 + 0.22 * ((q.y - 6e3) / 4e3).clamp(0.0, 1.0)) - r;
        // The anvil spreads downwind to the right and is thin at its rim.
        let s = v(q.x - 1.2 * core, 0.0, q.z);
        let along = if s.x > 0.0 { s.x / 1.75 } else { s.x };
        let e = 1.0 - along.hypot(s.z) / (2.9 * core);
        let thick = 2100.0 * e.max(0.0).powf(0.6);
        let sheet = (0.5 * thick - (q.y - roof + 0.5 * thick).abs()).min(e * 4e3);
        let dome = 1.0 - (r / (0.55 * core)).powi(2);
        let peak = (roof + over * dome.max(0.0) - q.y).min(core * 0.55 - r);
        let d = tower
            .min(roof - q.y)
            .max(sheet)
            .max(peak)
            .min(q.y - mid + 260.0);
        if d < -1100.0 {
            return 0.0;
        }
        let ragged = 1500.0
            * (puffs(seed + 9, q * (1.0 / 3000.0), 4) - 0.42)
            * if d == sheet { 0.25 } else { 1.0 };
        edge(d + ragged, 320.0)
    };
    let top = vapour(
        (
            centre + v(-wide, mid - 200.0, -wide),
            centre + v(long, roof + over + 900.0, wide),
        ),
        [170, 60, 135],
        cx.get("thick") * 1e-3,
        high,
    )?;
    // Rain falls beside the updraft, on its far left: large drops scatter evenly.
    let rain = |p: V| {
        let q = p - centre - v(-1.25 * core, 0.0, -0.7 * core);
        let r = q.x.hypot(1.1 * q.z) / (0.85 * core);
        let streak = 1.0
            + 0.9
                * noise(
                    seed + 20,
                    v(p.x / 260.0 + p.y / 900.0, p.y / 6000.0, p.z / 260.0),
                    3,
                );
        edge(1.0 - r, 0.5) * streak.max(0.0)
    };
    let shaft = stretched(
        (
            centre + v(-2.4 * core, 0.0, -1.7 * core),
            centre + v(-0.1 * core, base + 900.0, 0.3 * core),
        ),
        [90, 24, 80],
        rain,
        flat(0.0),
        flat(cx.get("rain") * 1e-4),
        phases::hg(0.5)?,
    )?;
    let sun = aim(cx.get("sun").to_radians(), 0.18);
    let mut primitives = day(cx, 0.10, sun)?;
    primitives.extend(fields(cx, seed, 40.0, 70)?);
    Ok(Parts {
        primitives,
        volumes: vec![bell, top, shaft],
        ..Parts::default()
    })
}

pub(super) const SUPERCELL: Phenomenon = Phenomenon {
    id: "supercell",
    label: "スーパーセル",
    group: Group::Air,
    terms: &["PH-09-045"],
    about: "回りながら昇る空気が、皿を重ねたような縞のある巨大な雲を作る。昇る速さは大気の不安定さ（CAPE）で、縞の傾きは昇る速さと回る速さの比で、雲の頂の突き出しは昇る勢いで決まる。雲の輪郭は決まった形に乱数を足したもので、空気の流れは解かない",
    inputs: &[
        input("cape", "不安定さ（CAPE）", "J/kg", 2500.0, 500.0, 6000.0),
        input("spin", "回る風", "m/s", 25.0, 5.0, 60.0),
        input("core", "回る柱の半径", "km", 4.0, 1.5, 8.0),
        input("base", "雲の底の高さ", "m", 1100.0, 500.0, 3000.0),
        input("thick", "雲の濃さ（減衰係数）", "1/km", 60.0, 5.0, 200.0),
        input("rain", "雨の濃さ（減衰係数）", "1/10 km", 12.0, 0.0, 50.0),
        input("distance", "嵐までの距離", "km", 14.0, 8.0, 60.0),
        input("sun", "太陽の高さ", "°", 17.0, 2.0, 80.0),
        SEED,
    ],
    duration: Some(600.0),
    view: View::new([0.0, 1.7, 0.0], [0.8, 3.6, -10.0], 52.0, Light::Void),
    build: supercell,
};

fn gust_front(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let g = Acceleration::new(cx.si("env.planet.surface_gravity")?);
    let warm = Temperature::new(cx.si("atmos.storms.theta_bar")? + 20.0);
    let cool = cx.get("cooling");
    let depth = cx.get("depth");
    // Rain that evaporates cools the air; it falls, spreads out and runs under the warm air.
    let pull = model::reduced_gravity(g, warm, Temperature::new(warm.value() - cool), warm)
        .map_err(text)?;
    let speed = model::gust_front_speed(
        Dimensionless::new(cx.si("atmos.storms.gust_froude")?),
        pull,
        Length::new(depth),
    )
    .map_err(text)?
    .value();
    let front = -1e3 * cx.get("distance") + speed * (cx.time - 60.0);
    let bow = |x: f64| {
        front - (x / 9e3).powi(2) * 3.2e3 + 260.0 * noise(seed, v(x / 2600.0, 0.0, 0.0), 3)
    };
    let base = cx.get("base");
    let roll = 0.012 * cx.time;
    // The warm air is lifted over the nose of the cold air and turns to cloud from the height `base` on:
    // a wedge with steps, low in front and rising towards the storm.
    let field = |p: V| {
        let s = bow(p.x) - p.z;
        // Upper side of the lifted air and its underside.
        let t = (s / 2600.0).clamp(-0.5, 3.0);
        let lift = 1150.0 * (1.0 - (-2.6 * t.max(0.0)).exp());
        let under = base + 60.0 + 900.0 * (t - 0.10).max(0.0).powf(0.8).min(1.1);
        let over = base + 190.0 + 1.35 * lift + 900.0 * (t - 0.9).max(0.0);
        let d = (over - p.y).min(p.y - under).min(0.9 * s);
        if d < -420.0 {
            return 0.0;
        }
        // Layers of the air show as plates that stick out one above the other.
        let level = (p.y - 0.09 * s) / 165.0
            + 0.7 * noise(seed + 1, v(p.x / 4200.0, 0.4 * p.y / 165.0, roll), 2);
        let plate = (level - level.floor() - 0.5).abs() * 2.0;
        let steps = -230.0 * plate.powi(2) * edge(900.0 - s, 700.0);
        let torn = 80.0
            * noise(seed + 2, v(p.x / 420.0, p.y / 170.0 + roll, p.z / 420.0), 4)
            * (0.55 + 0.9 * edge(t - 0.25, 0.4));
        let lumps = 170.0
            * (puffs(seed + 6, p * (1.0 / 900.0), 3) - 0.4)
            * edge(p.y - under - 260.0, 300.0);
        let ends = edge(10.5e3 - p.x.abs(), 1500.0);
        edge(d + steps + torn + lumps, 90.0) * ends
    };
    let (wide, deep) = (11e3, 6.2e3);
    let shelf = vapour(
        (
            v(-wide, base - 260.0, front - deep),
            v(wide, base + 3300.0, front + 700.0),
        ),
        [330, 96, 130],
        cx.get("thick") * 1e-3,
        field,
    )?;
    // The storm behind, closed above, with the shaft of rain that drives the cold air and its foot that
    // curls outwards at the ground.
    let back = front - deep;
    let ceiling = vapour(
        (
            v(-20e3, base + 900.0, back - 14e3),
            v(20e3, 6e3, back + 2500.0),
        ),
        [80, 24, 60],
        0.12e-3 * cx.get("thick"),
        |p| {
            let q = (back + 2200.0 - p.z)
                .min(p.y - base - 1100.0)
                .min(19e3 - p.x.abs());
            edge(q + 600.0 * noise(seed + 12, p * (1.0 / 2500.0), 4), 500.0)
        },
    )?;
    let burst = v(-0.35 * wide, 0.0, front - 3300.0);
    let rain = stretched(
        (
            v(-14e3, 0.0, back - 9e3),
            v(14e3, base + 1100.0, front - 700.0),
        ),
        [180, 28, 70],
        |p| {
            let sheet = edge(
                front - 2600.0 - p.z - 500.0 * noise(seed + 14, v(p.x / 2500.0, 0.0, 0.0), 3),
                1500.0,
            );
            let r = (p.x - burst.x).hypot(p.z - burst.z);
            // Downburst: a dense column that spreads over the ground.
            let foot = 900.0 + 1900.0 * (-(p.y / 330.0)).exp();
            let column = 5.0 * edge(foot - r, 500.0);
            let streak = 1.0
                + 0.8
                    * noise(
                        seed + 15,
                        v(p.x / 330.0 + p.y / 1200.0, p.y / 5e3, p.z / 330.0),
                        3,
                    );
            (0.8 * sheet + column) * streak.max(0.0)
        },
        flat(0.0),
        flat(cx.get("rain") * 1e-4),
        phases::hg(0.5)?,
    )?;
    let sun = aim(cx.get("sun").to_radians(), -0.9);
    let mut primitives = day(cx, 0.12, sun)?;
    primitives.extend(fields(cx, seed, 30.0, 70)?);
    Ok(Parts {
        primitives,
        volumes: vec![shelf, ceiling, rain],
        ..Parts::default()
    })
}

pub(super) const GUST_FRONT: Phenomenon = Phenomenon {
    id: "gust_front",
    label: "棚雲とガストフロント",
    group: Group::Air,
    terms: &["PH-09-044", "PH-09-043"],
    about: "雨の蒸発で冷えた空気が嵐から吹き下ろして地面を広がり、その先端が暖かい湿った空気を持ち上げて、段のある低い棚の形の雲を作る。先端の進む速さは冷え方と厚さから計算する。奥の濃い雨の柱が吹き下ろし（ダウンバースト）。雲の形は決まった形に乱数を足したもの",
    inputs: &[
        input("cooling", "冷たい空気との温度差", "K", 6.0, 1.0, 15.0),
        input("depth", "冷たい空気の厚さ", "m", 1000.0, 200.0, 3000.0),
        input("base", "棚の底の高さ", "m", 420.0, 150.0, 1500.0),
        input("distance", "先端までの距離", "km", 2.4, 1.2, 15.0),
        input("thick", "雲の濃さ（減衰係数）", "1/km", 60.0, 5.0, 200.0),
        input("rain", "雨の濃さ（減衰係数）", "1/10 km", 8.0, 0.0, 50.0),
        input("sun", "太陽の高さ", "°", 52.0, 3.0, 85.0),
        SEED,
    ],
    duration: Some(120.0),
    view: View::new([0.0, 1.7, 0.0], [-2.2, 3.4, -10.0], 58.0, Light::Void),
    build: gust_front,
};

fn cold_front(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    // Winds that flow together sharpen the change of temperature; the band of lifted air narrows as much.
    let sharper = model::frontogenesis_rk4(
        1.0,
        Frequency::new(cx.si("atmos.storms.front_deformation")?),
        Time::new(cx.get("hours") * 3600.0),
        400,
    )
    .map_err(text)?;
    let width = (1e3 * cx.get("width") / sharper).max(2500.0);
    let long = 62e3;
    let middle = v(0.0, 0.0, -36e3);
    let line = |z: f64| {
        0.0009 * z * (z / 3e4) * 1e3 / 4.0 + 2400.0 * noise(seed, v(z / 15e3, 0.0, 0.0), 3)
    };
    let base = 900.0;
    let field = |p: V| {
        // `s` runs across the front: positive in the warm air ahead, on the right.
        let along = p.z - middle.z;
        let s = p.x - line(along) - cx.time * 12.0;
        let q = (s / width).abs();
        // Warm air climbs the wedge of cold air: towers over the line, a sloping sheet behind it.
        let tall = noise(seed + 1, v(s / 5e3, 0.0, along / 5200.0), 3);
        let tower = (1.0 - q * q).max(-1.0) * (5200.0 + 7500.0 * tall.max(-0.4));
        let puffy = puffs(seed + 2, v(p.x, p.y, p.z) * (1.0 / 2300.0), 5);
        // Small heaps of the unstable cold air on the left, in open rows.
        let cell = noise(seed + 7, v(p.x / 2100.0, 0.0, p.z / 2100.0), 3);
        let small = if s < -1.6 * width {
            1300.0 * (2.2 * cell - 0.55)
        } else {
            -4000.0
        };
        // Layer cloud in the warm air.
        let layer = noise(seed + 8, v(p.x / 5000.0, 0.0, p.z / 9000.0), 4);
        let sheet = if s > 0.8 * width {
            (520.0 * (layer - 0.10) - (p.y - 2100.0).abs()).min(0.12 * (s - 0.8 * width))
        } else {
            -4000.0
        };
        let d = (tower.min(9800.0) - (p.y - base))
            .max(small - (p.y - base))
            .min(1.6 * (p.y - base + 150.0))
            .max(sheet);
        if d < -1500.0 {
            return 0.0;
        }
        let ends = edge(long * 0.5 - along.abs(), 5e3) * edge(38e3 - p.x.abs(), 5e3);
        edge(
            d + 1700.0 * (puffy - 0.45) * if d == sheet { 0.15 } else { 1.0 },
            260.0,
        ) * ends
    };
    let cloud = vapour(
        (
            v(-40e3, base - 200.0, middle.z - 0.5 * long),
            v(40e3, 11.8e3, middle.z + 0.5 * long),
        ),
        [300, 62, 240],
        cx.get("thick") * 1e-3,
        field,
    )?;
    let sky = Heaven::clear(cx, 0.08)?;
    let sun = aim(cx.get("sun").to_radians(), 0.25 * PI);
    let eye = 1e3 * cx.get("eye");
    let mut primitives = vec![
        sky.chart(eye, sun).dome()?,
        far_disk(sun, sun_size(cx)?, &sky.beam(3e3, sun)),
        land(200.0, |x, z| {
            220.0 * noise(seed + 30, v(x, 0.0, z) * (1.0 / 9e3), 5)
        })
        .round(stuff::hillside(83)?)?,
    ];
    primitives.shrink_to_fit();
    // Blue veil of the air between the eye and the ground: molecules, thinning upwards by 8 km.
    let blue = sky.look(2.0, v(0.0, 1.0, 0.0), sun).1;
    let depth: [f64; super::heaven::BANDS] = blue.map(|t| -t.ln());
    let coat = stretched(
        (v(-90e3, 0.0, -110e3), v(90e3, eye - 100.0, 40e3)),
        [2, 24, 2],
        |p| (-p.y / 5e3).exp(),
        flat(0.0),
        super::heaven::smooth(&depth.map(|t| t / 5e3)),
        echo_light::integrator::extended::Phase::Rayleigh,
    )?;
    Ok(Parts {
        primitives,
        volumes: vec![cloud, coat],
        ..Parts::default()
    })
}

pub(super) const COLD_FRONT: Phenomenon = Phenomenon {
    id: "cold_front",
    label: "寒冷前線の雲の列",
    group: Group::Air,
    terms: &["PH-09-031"],
    about: "冷たい空気が暖かい空気の下に潜り込み、持ち上げられた空気が細長い雲の列になる。飛行機からの眺め。集まる風が温度の境目を縮める速さから、列の幅を計算する。左の冷たい空気には小さな雲、右の暖かい空気には層の雲。雲の塔の形は乱数",
    inputs: &[
        input("width", "始めの境目の幅", "km", 12.0, 3.0, 60.0),
        input("hours", "風が集まる時間", "時間", 24.0, 0.0, 72.0),
        input("eye", "目の高さ", "km", 11.0, 6.0, 20.0),
        input("thick", "雲の濃さ（減衰係数）", "1/km", 40.0, 5.0, 200.0),
        input("sun", "太陽の高さ", "°", 28.0, 5.0, 85.0),
        SEED,
    ],
    duration: Some(600.0),
    view: View::new([-6e3, 11e3, 14e3], [0.0, 3.5e3, -20e3], 48.0, Light::Void),
    build: cold_front,
};

/// Height from which the air at `(x, y)` came after the time `t` in the row of vortices of Stuart (1967,
/// *J. Fluid Mech.* 29, 417): `ψ = ln(cosh y + a cos x)`, wavelength 2π, speeds ±1 far away.
pub(super) fn origin(x: f64, y: f64, a: f64, t: f64) -> f64 {
    let n = (t / 0.06).ceil().max(1.0) as usize;
    let h = -t / n as f64;
    let flow = |x: f64, y: f64| {
        let d = y.cosh() + a * x.cos();
        (y.sinh() / d, a * x.sin() / d)
    };
    let (mut x, mut y) = (x, y);
    for _ in 0..n {
        let k1 = flow(x, y);
        let k2 = flow(x + 0.5 * h * k1.0, y + 0.5 * h * k1.1);
        let k3 = flow(x + 0.5 * h * k2.0, y + 0.5 * h * k2.1);
        let k4 = flow(x + h * k3.0, y + h * k3.1);
        x += h / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
        y += h / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
    }
    y
}

fn billows(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let wave = 1e3 * cx.get("wave");
    let shear = cx.get("shear");
    let high = 1e3 * cx.get("height");
    let far = 1e3 * cx.get("distance");
    // Time in units of the wavelength over 2π and half the difference of the winds.
    let unit = wave / (2.0 * PI) / (0.5 * shear);
    let k = 2.0 * PI / wave;
    let count = 5.0;
    let half = (count + 1.5) * wave * 0.5;
    let tall = 0.62 * wave;
    let (nx, ny) = (860usize, 150usize);
    // The roll is the same along the wind of each wave but older downwind.
    let sheet: Vec<f64> = (0..nx * ny)
        .into_par_iter()
        .map(|i| {
            let x = (((i % nx) as f64) / (nx - 1) as f64 * 2.0 - 1.0) * half;
            let y = (((i / nx) as f64) / (ny - 1) as f64 * 2.0 - 1.0) * tall;
            let age = (cx.time / unit + 3.2 + 2.4 * x / half).max(0.0);
            origin(k * x, k * y, 0.42, age)
        })
        .collect();
    let at = |x: f64, y: f64| {
        let a = ((x / half + 1.0) * 0.5 * (nx - 1) as f64).clamp(0.0, (nx - 2) as f64);
        let b = ((y / tall + 1.0) * 0.5 * (ny - 1) as f64).clamp(0.0, (ny - 2) as f64);
        let (i, j) = (a as usize, b as usize);
        let (f, g) = (a - i as f64, b - j as f64);
        let t = |i: usize, j: usize| sheet[j * nx + i];
        (t(i, j) * (1.0 - f) + t(i + 1, j) * f) * (1.0 - g)
            + (t(i, j + 1) * (1.0 - f) + t(i + 1, j + 1) * f) * g
    };
    let side = 0.8 * wave;
    let field = |p: V| {
        let q = v(p.x, p.y - high, p.z + far);
        let sway = 0.10 * wave * noise(seed, v(q.z / wave, 0.0, q.x / (3.0 * wave)), 3);
        let rough = 0.5 * noise(seed + 1, p * (9.0 / wave), 4);
        let from = at(
            q.x + sway,
            q.y + 0.03 * wave * noise(seed + 2, p * (3.0 / wave), 3),
        );
        // Damp air came from below the boundary; the foot of the layer is dry again.
        let damp = edge(-from + 0.30 * rough, 0.35) * edge(from + 2.0 + 1.0 * rough, 0.8);
        let ends =
            edge(half - 0.4 * wave - q.x.abs(), 0.9 * wave) * edge(side - q.z.abs(), 0.6 * side);
        damp * ends * (0.75 + rough).max(0.0)
    };
    let cloud = vapour(
        (
            v(-half, high - tall, -far - side),
            v(half, high + tall, -far + side),
        ),
        [700, 150, 40],
        cx.get("thick") * 1e-3,
        field,
    )?;
    let sun = aim(cx.get("sun").to_radians(), 0.7);
    let mut primitives = day(cx, 0.06, sun)?;
    primitives.extend(fields(cx, seed, 220.0, 70)?);
    Ok(Parts {
        primitives,
        volumes: vec![cloud],
        ..Parts::default()
    })
}

pub(super) const BILLOWS: Phenomenon = Phenomenon {
    id: "kelvin_clouds",
    label: "波の形に巻く雲",
    group: Group::Air,
    terms: &["PH-05-057"],
    about: "上と下で風の速さが違うと、境目が波打って巻き上がる（ケルビン・ヘルムホルツ不安定）。湿った下の空気が雲として見える。渦の列の流れの厳密解（スチュアート）に沿って空気を運び、風下ほど長く巻いた形にする。細かい乱れは乱数",
    inputs: &[
        input("wave", "波の長さ", "km", 1.0, 0.1, 5.0),
        input("shear", "上と下の風の差", "m/s", 12.0, 1.0, 50.0),
        input("height", "雲の高さ", "km", 2.2, 0.5, 10.0),
        input("distance", "横の距離", "km", 6.0, 1.0, 40.0),
        input("thick", "雲の濃さ（減衰係数）", "1/km", 25.0, 1.0, 100.0),
        input("sun", "太陽の高さ", "°", 24.0, 2.0, 85.0),
        SEED,
    ],
    duration: Some(60.0),
    view: View::new([0.0, 1.7, 0.0], [0.0, 3.35, -10.0], 36.0, Light::Void),
    build: billows,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Without vortices the layers slide past each other and no air changes its height; the middle of a
    /// vortex stays where it is; the air near a vortex turns over within half a turn.
    #[test]
    fn vortices_roll_the_boundary_up() {
        for y in [-1.0, 0.2, 2.0] {
            assert!((origin(0.7, y, 0.0, 5.0) - y).abs() < 1e-9);
        }
        assert!(origin(PI, 0.0, 0.42, 5.0).abs() < 1e-6);
        // Close to the centre the air turns with the rate √(a/(1−a)·1/(1−a)) for this flow.
        let a: f64 = 0.42;
        let rate = (a / (1.0 - a) / (1.0 - a)).sqrt();
        let half = PI / rate;
        let y = origin(PI, 0.01, a, half);
        assert!((y + 0.01).abs() < 5e-4, "{y}");
    }

    /// 3.912/σ is the visual range: 1 g/m³ of 5 µm dust leaves 34.5 m.
    #[test]
    fn dust_hides_things() {
        assert!((3.912 / murk(1e-3, 5e-6, 2650.0) - 34.6).abs() < 0.2);
    }
}
