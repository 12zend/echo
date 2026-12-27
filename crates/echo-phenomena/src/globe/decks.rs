//! Low clouds over the sea from above: cells, the tracks of ships, wakes and waves behind islands.
//!
//! The depth of a cloud follows from its thickness `h`: rising air gives up water in step with the height,
//! so that the water in the column is `c h²/2` with `c` about 2 g m⁻⁴, and drops of the radius `r` give it
//! the optical depth `3 W/(2 ρ r)` (Stephens 1978).
//!
//! Terms: PH-09-010, PH-09-036, PH-09-037, PH-05-010, PH-09-032, PH-09-053

use std::f64::consts::PI;

use echo_atmos::global_circulation::{gravity_wave_omega, twomey_optical_depth};
use echo_core::rng::Rng;
use echo_core::units::Frequency;

use super::orbit::{Column, Globe, cells, fair, lumps, mix, ramp, rough, water};
use super::{SEED, stir, text};
use crate::gallery::{Light, View};
use crate::shapes::v;
use crate::{Cx, Group, Parts, Phenomenon, input};

/// Optical depth of a cloud of the thickness `h` (m) with drops of 12 µm (typical over the sea; unverified).
fn depth(h: f64) -> f64 {
    let water = 1e-6 * h.max(0.0).powi(2);
    1.5 * water / (1000.0 * 12e-6)
}

/// Half sides of the clouds, m: more than the pictures show.
const HALF: [f64; 2] = [330e3, 250e3];

/// Camera of an imaging satellite, 705 km up, over a scene some 330 km high.
const ABOVE: [f64; 3] = [0.0, 705e3, 0.0];

/// Sea, air and low clouds.
fn deck<const K: usize>(
    cx: &Cx,
    globe: &Globe,
    (wind, ceiling): (f64, f64),
    sky: impl Fn(f64, f64) -> [Column; K] + Sync,
) -> Result<Parts, String> {
    let lo = HALF.map(|a| -a);
    let low = -globe.point(HALF[0], HALF[1], 0.0).y;
    let levels = ((ceiling + low) / 330.0) as usize + 2;
    let clouds = globe.clouds((lo, HALF), ceiling, [600, levels, 455], sky)?;
    let mut volumes = globe.air(cx, super::air_of_a_view(globe, 420e3), 0.07)?;
    volumes.push(clouds);
    Ok(Parts {
        primitives: vec![globe.sea(wind, water(0.12, 0.0))?],
        volumes,
        ..Parts::default()
    })
}

fn open_cells(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let high = cx.get("depth") * 1e3;
    let wide = cx.get("ratio") * high / 1e3;
    let hours = cx.time / 3600.0;
    let sky = |e: f64, s: f64| -> [Column; 2] {
        let (x, z) = (e / 1e3, s / 1e3);
        let bend = |k: u64| 0.42 * rough(seed + k, v(x / wide, 0.0, z / wide), 4, 0.6);
        let (p, q) = (x / wide + bend(1), z / wide + bend(2));
        let (a, b, id) = cells(seed + 3, p, q, 0.5 * hours);
        let rim = b - a;
        let lump = rough(seed + 4, v(x / 9.0, 0.0, z / 9.0), 5, 0.72);
        let patch = rough(seed + 5, v(x / 190.0, 0.0, z / 190.0), 3, 0.5);
        // Near the cold land the deck is closed; over warmer water it opens.
        let open = ramp(-0.35, 0.10, x / 330.0 + 0.55 * patch + cx.get("open"));
        // Open cells: rising air along the walls breaks up into heaps, clear in the middle.
        let ragged = rough(seed + 6, v(x / 10.0, 0.0, z / 10.0), 5, 0.78);
        let rise = (-(rim / (0.17 + 0.10 * (lump + patch).max(-1.0))).powi(2)).exp();
        let some =
            0.75 + 0.55 * rough(seed + 7, v(x / 45.0, 0.0, z / 45.0), 2, 0.5) + 0.3 * (id - 0.5);
        let w = open * ramp(0.42, 0.95, some * rise + 0.85 * ragged + 0.12 * patch);
        // Closed cells: rising air in the middle, thin along the edges.
        let dome = 0.5 * ramp(0.0, 0.42, rim) + 0.5 * (1.0 - 1.1 * a * a).max(0.0);
        let c = 330.0 * (dome * (0.95 + 0.35 * lump) + 0.10 * ragged).max(0.0) * (1.0 - open);
        // Veils that the showers leave behind.
        let veil = open * rise * some * ramp(-0.3, 0.8, lump + 0.2 * ragged);
        [
            Column {
                base: high - 520.0,
                top: high - 520.0 + c.max(40.0),
                depth: depth(c) + 1.4 * veil,
            },
            Column {
                base: 500.0,
                top: 500.0 + (high * 1.25 - 500.0) * (0.35 + 0.65 * w),
                depth: 24.0 * w * (0.7 + 0.8 * ragged).max(0.2),
            },
        ]
    };
    deck(cx, &globe, (9.0, high * 1.25 + 300.0), sky)
}

pub(super) const OPEN_CELLS: Phenomenon = Phenomenon {
    id: "open_cells",
    label: "海の上の雲の細胞",
    group: Group::Air,
    terms: &["PH-09-010"],
    about: "705 km の高さの衛星から見た、海の上の境界層の雲。暖かい海が下から冷たい空気を温め、対流が厚さの約 28 倍の幅の細胞に分かれる。陸に近い側は中央が昇る閉じた細胞、沖は縁だけが昇る開いた細胞。並び方と乱れは乱数、幅の比と雲の厚みは代表値。雲の濃さは厚みから計算する",
    inputs: &[
        input("depth", "境界層の厚さ", "km", 1.3, 0.5, 3.0),
        input("ratio", "細胞の幅と厚さの比", "1", 28.0, 10.0, 50.0),
        input("open", "開いた細胞の広がり", "1", 0.0, -2.0, 2.0),
        SEED,
    ],
    duration: Some(14_400.0),
    view: View::new(ABOVE, [0.0; 3], 26.0, Light::Space(38.0, 150.0)),
    build: open_cells,
};

fn ship_tracks(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let rng = Rng::new(seed, 0x5419);
    // Speed at which the smoke spreads sideways in the layer under the clouds: tracks are some 9 km wide
    // after half a day (Durkee et al. 2000; unverified).
    let mixing = 330.0;
    let first = 700.0;
    // Grains that a ship gives off each second and that become drops, spread through a layer 600 m deep,
    // against the 60 drops per cubic centimetre of clean sea air (Hobbs et al. 2000; unverified).
    let smoke = 1e16 * cx.get("smoke");
    let (layer, clean) = (600.0, 60e6);
    let ships: Vec<([f64; 2], [f64; 2], f64)> = (0..cx.count("ships") as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let at = [HALF[0] * (1.7 * u(0) - 0.85), HALF[1] * (1.6 * u(1) - 0.8)];
            // Two shipping lanes, and the wind from the north-west at 7 m/s.
            let lane = if u(2) < 0.6 { 0.35 } else { 2.2 };
            let course = lane + 0.35 * (u(3) - 0.5) + if u(4) < 0.5 { PI } else { 0.0 };
            let speed = 8.0 + 4.0 * u(5);
            let go = [speed * course.cos() - 4.5, speed * course.sin() - 5.0];
            (
                [at[0] + go[0] * cx.time, at[1] + go[1] * cx.time],
                go,
                3600.0 * (6.0 + 12.0 * u(6)),
            )
        })
        .collect();
    let sky = |e: f64, s: f64| -> [Column; 1] {
        let (x, z) = (e / 1e3, s / 1e3);
        let warp = |k: u64, l: f64| rough(seed + k, v(x / l, 0.0, z / l), 4, 0.55);
        let patch = warp(4, 260.0);
        let lump = warp(5, 6.0);
        let h = 185.0
            * (0.62 + 0.45 * lumps(seed + 10, x / 9.0, z / 9.0))
            * (1.0 + 0.45 * patch).max(0.0)
            * ramp(-0.80, -0.35, patch + 0.12 * lump);
        // The wind moves all tracks alike.
        let (e, s) = (e + 9e3 * warp(6, 90.0), s + 9e3 * warp(7, 90.0));
        let mut extra = 0.0;
        for (at, go, long) in &ships {
            let fast = go[0].hypot(go[1]);
            let d = [go[0] / fast, go[1] / fast];
            let (dx, dz) = (at[0] - e, at[1] - s);
            let age = (dx * d[0] + dz * d[1]) / fast;
            if age > 0.0 && age < *long {
                let far = dx * d[1] - dz * d[0];
                let wide = (first * first + 2.0 * mixing * age).sqrt() * (1.0 + 0.5 * lump);
                // The smoke takes half an hour to rise into the clouds.
                let up = ramp(0.0, 2400.0, age) * ramp(*long, 0.6 * long, age);
                // The same number of grains fills a wider and wider strip.
                let across = PI.sqrt() * wide * layer * fast;
                extra += up * smoke / (across * clean) * (-(far / wide).powi(2)).exp();
            }
        }
        let tau = depth(h);
        [Column {
            base: 550.0,
            top: 550.0 + h.max(40.0),
            depth: twomey_optical_depth(tau.max(1e-9), 1.0 + extra).unwrap_or(tau),
        }]
    };
    deck(cx, &globe, (6.0, 1300.0), sky)
}

pub(super) const SHIP_TRACKS: Phenomenon = Phenomenon {
    id: "ship_tracks",
    label: "船の跡の雲",
    group: Group::Air,
    terms: &["PH-09-036", "PH-09-037"],
    about: "海を覆う薄い低い雲に、船の煙の粒が入って明るい筋になる。同じ量の水がより多く小さい水滴に分かれ、光学的厚さが数の 1/3 乗で増える（トゥーミーの効果）。筋の幅は時間の平方根で広がり、粒の数は変わらないので薄まる。船の数・向き・雲のむらは乱数、船の出す粒の数と混ざる速さは代表値",
    inputs: &[
        input("ships", "船の数", "隻", 9.0, 0.0, 40.0),
        input("smoke", "船が出す煙の粒", "倍", 1.0, 0.0, 10.0),
        SEED,
    ],
    duration: Some(10_800.0),
    view: View::new(ABOVE, [0.0; 3], 26.0, Light::Space(42.0, 230.0)),
    build: ship_tracks,
};

/// Island with ridges and valleys: height (m) at a distance (km) from its middle.
fn island(seed: u64, x: f64, z: f64, wide: f64, high: f64) -> f64 {
    let q = x.hypot(z) / (0.5 * wide);
    if q > 1.6 {
        return -50.0;
    }
    let shape = 0.35 * rough(seed, v(x / (0.7 * wide), 0.0, z / (0.7 * wide)), 3, 0.5);
    let body = 1.0 - q - shape;
    let l = 0.22 * wide;
    let ridge = 1.0 - 2.0 * rough(seed + 1, v(x / l, 0.0, z / l), 5, 0.55).abs();
    if body <= 0.0 {
        200.0 * body
    } else {
        high * body.powf(1.15) * (0.75 + 0.45 * ridge)
    }
}

/// The island as a mesh with forest, dry slopes and bare tops. `to` turns places (m) into places from its
/// middle (km).
fn shore(
    globe: &Globe,
    seed: u64,
    (e, s): (f64, f64),
    wide: f64,
    high: f64,
) -> Result<echo_light::integrator::Primitive, String> {
    // The mesh stands in the frame of the globe, so it is drawn on a patch around the origin and moved.
    let half = 0.95 * wide * 1e3;
    let from = |a: f64, b: f64| ((a - e) / 1e3, (b - s) / 1e3);
    let forest = super::orbit::tone(&crate::library::surface("canopy_spruce_forest")?);
    let dry = super::orbit::tone(&crate::library::surface("soil_playa_mud_2001")?);
    let rock = super::orbit::tone(&crate::library::surface("rock_basalt_fresh")?);
    globe.patch(
        ([e - half, s - half], [e + half, s + half]),
        (wide * 1e3 / 130.0, 700),
        |a, b| {
            let (x, z) = from(a, b);
            island(seed, x, z, wide, high)
        },
        None,
        |a, b| {
            let (x, z) = from(a, b);
            let h = island(seed, x, z, wide, high);
            let n = rough(seed + 8, v(x / 3.0, 0.0, z / 3.0), 5, 0.65);
            let green = ramp(-0.5, 0.4, n + 0.4 - 0.9 * h / high);
            let bare = ramp(0.55, 0.95, h / high + 0.25 * n);
            let c = mix(dry, forest, green);
            let c = mix(c, rock, bare);
            [c[0], c[1], c[2], f64::from(u8::from(h > 0.0))]
        },
    )
}

fn karman_islands(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let wide = cx.get("width");
    let wind = cx.get("wind");
    let room = [24, 10];
    // One unit of time carries the air over the width of the island.
    let beat = wide * 1e3 / wind;
    let long = 21.0;
    let flow = stir::wake(cx.get("reynolds"), room, 8, (36.0 + cx.time / beat, long))?;
    // The wind blows towards the lower right.
    let (sn, cs) = 24f64.to_radians().sin_cos();
    let start = [-190.0, -95.0];
    let sky = |e: f64, s: f64| -> [Column; 1] {
        let (x, z) = (e / 1e3 - start[0], s / 1e3 - start[1]);
        // Places in the box of the flow, in widths of the island.
        let (a, b) = (
            (x * cs + z * sn) / wide + 4.0,
            (z * cs - x * sn) / wide + 5.0,
        );
        let mut touched: f64 = 0.0;
        // Cloud cells live for an hour or two: their pattern is that of the air so long ago.
        let mut root = (a, b);
        flow.back(
            (a, b),
            long,
            (((a - 2.0) * 1.6).clamp(2.7, long), 0.12),
            |p, q, t| {
                if t < 2.6 {
                    root = (p, q);
                }
                let d = (p - 4.0).hypot(q - 5.0) - 0.5;
                let c = (-(d.max(0.0) / 0.26).powi(2)).exp() * (-t / 40.0).exp();
                touched = touched.max(c);
                t < 2.6 || (touched < 0.98 && p > 3.0)
            },
        );
        let (rx, rz) = (root.0 * wide, root.1 * wide);
        let patch = rough(seed + 4, v(x / 230.0, 0.0, z / 230.0), 3, 0.5);
        let h = 285.0
            * (0.5 + 0.55 * lumps(seed + 10, rx / 9.0, rz / 9.0))
            * (1.0 + 0.40 * patch)
            * (1.0 - 1.3 * touched).max(0.0);
        [Column {
            base: 600.0,
            top: 600.0 + h.max(40.0),
            depth: depth(h),
        }]
    };
    let mut parts = deck(cx, &globe, (7.0, 1200.0), sky)?;
    parts.primitives.push(shore(
        &globe,
        seed + 20,
        (start[0] * 1e3, start[1] * 1e3),
        wide,
        cx.get("height"),
    )?);
    Ok(parts)
}

pub(super) const KARMAN_ISLANDS: Phenomenon = Phenomenon {
    id: "karman_islands",
    label: "島の後ろの雲の渦",
    group: Group::Air,
    terms: &["PH-05-010"],
    about: "低い雲の海に突き出た島の後ろで、風が左右交互に渦を放す。平らな流れを計算し、雲の空気の来た道をさかのぼって、島に触れた乾いた空気の所を晴れさせる。実効のレイノルズ数は乱れの粘りを含む代表値。島の形と雲のむらは乱数で、実在の島ではない",
    inputs: &[
        input("width", "島の幅", "km", 20.0, 5.0, 40.0),
        input("wind", "風速", "m/s", 9.0, 3.0, 20.0),
        input("reynolds", "実効のレイノルズ数", "1", 140.0, 20.0, 250.0),
        input("height", "島の高さ", "m", 1500.0, 700.0, 4000.0),
        SEED,
    ],
    duration: Some(43_200.0),
    view: View::new(ABOVE, [0.0; 3], 26.0, Light::Space(44.0, 215.0)),
    build: karman_islands,
};

fn gravity_waves(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let wind = cx.get("wind");
    let n = cx.si("atmos.local_winds.brunt_vaisala")?;
    let m = PI / (cx.get("layer") * 1e3);
    let small = 2.2e3;
    // Waves that stand still over the ground: their frequency is that of the wind across their crests.
    let ways = standing(wind, n, m)?;
    let wide = 14.0;
    let start = [-165.0, -25.0];
    let (sn, cs) = 8f64.to_radians().sin_cos();
    let turn = |e: f64, s: f64| {
        let (x, z) = (e / 1e3 - start[0], s / 1e3 - start[1]);
        (1e3 * (x * cs + z * sn), 1e3 * (z * cs - x * sn))
    };
    // Height of the waves over the mountain: the sum over all directions.
    let lift = |e: f64, s: f64| -> f64 {
        let (x, z) = turn(e, s);
        if x < -20e3 {
            return 0.0;
        }
        let sum: f64 = ways
            .iter()
            .map(|(k, a)| {
                (-0.5 * (k * small).powi(2)).exp() * (k * (x * a.cos() + z * a.sin())).sin()
            })
            .sum();
        // Waves are found behind the mountain only, and leak away upwards.
        sum * (PI / ways.len() as f64) * ramp(-9e3, 9e3, x) * (-x.max(0.0) / 420e3).exp()
    };
    let scale = swing(cx.get("height"), small, PI / m, 1600.0);
    let sky = |e: f64, s: f64| -> [Column; 2] {
        let (x, z) = (e / 1e3, s / 1e3);
        let warp = |k: u64, l: f64| rough(seed + k, v(x / l, 0.0, z / l), 5, 0.6);
        let patch = warp(1, 210.0);
        let lump = warp(2, 14.0);
        let up = scale * lift(e, s);
        // The deck has holes and thins out to one side.
        let deck = 190.0 * ramp(-0.62, 0.35, patch + 0.15 * lump - 0.30 * z / 250.0);
        let h = deck * (1.0 + 0.40 * lump) + up.clamp(-500.0, 500.0) * ramp(-0.75, -0.1, patch);
        let puff = fair(seed + 9, x, z, -0.22) * (1.0 - ramp(20.0, 120.0, h));
        [
            Column {
                base: 1600.0,
                top: 1600.0 + h.max(40.0),
                depth: depth(h),
            },
            Column {
                base: 600.0,
                top: 1300.0,
                depth: 7.0 * puff,
            },
        ]
    };
    let mut parts = deck(cx, &globe, (8.0, 2400.0), sky)?;
    parts.primitives.push(shore(
        &globe,
        seed + 50,
        (start[0] * 1e3, start[1] * 1e3),
        wide,
        cx.get("height"),
    )?);
    Ok(parts)
}

/// Strength of the waves at the height `z` behind a mountain `high·exp(−r²/2a²)` under a lid at `lid` (m).
/// The flow over it follows `ŵ'' + (l² − k²) ŵ = 0`; far behind only the pole of
/// `sin μ(H − z)/sin μH` at `μH = π` is left, which gives
/// `η = −2π (a/H)² high sin(πz/H) ∫ e^(−k²a²/2) sin(k·r) dθ`.
///
/// Terms: PH-09-032, PH-09-053
fn swing(high: f64, a: f64, lid: f64, z: f64) -> f64 {
    -2.0 * PI * (a / lid).powi(2) * high * (PI * z / lid).sin()
}

/// Wave numbers (1/m) of the waves in a layer that stand behind a mountain, with the direction of their
/// crests' motion against the wind, rad. `m` is the upright wave number of the layer.
///
/// Terms: PH-09-032, PH-09-053
fn standing(wind: f64, n: f64, m: f64) -> Result<Vec<(f64, f64)>, String> {
    let mut out = Vec::new();
    let count = 1400;
    for i in 0..count {
        let a = PI * ((f64::from(i) + 0.5) / f64::from(count) - 0.5);
        let across = wind * a.cos();
        // ω(k) = U k cos a has one root where the long waves outrun the wind.
        let ahead = |k: f64| -> Result<f64, String> {
            Ok(gravity_wave_omega(Frequency::new(n), k, m).map_err(text)? - across * k)
        };
        let (mut lo, mut hi) = (1e-6, 1e-2);
        if ahead(lo)? <= 0.0 || ahead(hi)? >= 0.0 {
            continue;
        }
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if ahead(mid)? > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        out.push((lo, a));
    }
    if out.is_empty() {
        return Err("風が波より速く、山の後ろに立つ波がない".into());
    }
    Ok(out)
}

pub(super) const GRAVITY_WAVE_CLOUDS: Phenomenon = Phenomenon {
    id: "gravity_wave_clouds",
    label: "島の後ろの波の雲",
    group: Group::Air,
    terms: &["PH-09-032", "PH-09-053"],
    about: "島の山を越えた風が、重さと浮力で上下に揺れ、船の波のような V 字の列になる。止まって見える波の長さを向きごとに求めて足し、山の後ろの高さのずれから雲の厚みを決める。波は一つの層に閉じ込められたものとする。島の形と雲のむらは乱数で、実在の島ではない",
    inputs: &[
        input("wind", "風速", "m/s", 13.0, 5.0, 25.0),
        input("layer", "波を閉じ込める層の厚さ", "km", 5.5, 2.0, 12.0),
        input("height", "山の高さ", "m", 900.0, 100.0, 3000.0),
        SEED,
    ],
    duration: None,
    view: View::new(ABOVE, [0.0; 3], 26.0, Light::Space(33.0, 160.0)),
    build: gravity_waves,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A cloud 300 m thick holds 90 g/m² of water and has the depth 11.
    #[test]
    fn depth_of_a_low_cloud() {
        assert!((depth(300.0) - 11.25).abs() < 0.01);
        assert!((depth(600.0) / depth(300.0) - 4.0).abs() < 1e-12);
    }

    /// Straight behind the mountain `k² = (N/U)² − m²`.
    #[test]
    fn length_of_standing_waves() {
        let (u, n, m) = (13.0, 0.01, PI / 5500.0);
        let ways = standing(u, n, m).unwrap();
        let (k, _) = ways
            .iter()
            .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let want = ((n / u).powi(2) - m * m).sqrt();
        assert!((k / want - 1.0).abs() < 1e-3, "{k} {want}");
    }
}
