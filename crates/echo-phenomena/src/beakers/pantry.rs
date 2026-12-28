//! Food that loses its water: meat that was frozen, and grapes that dry.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Temperature};
use echo_everyday::cooking::drying::saturation_vapour_pressure;
use echo_everyday::food::{PlankShape, cell_damage, plank_freezing_time};
use echo_light::integrator::extended::grain::Grain;

use super::kit::{
    BACKDROP, Bench, CLOUDY, SEED, Sheet, TOP, ball, bands, bench, face, ground, image, medium,
    mix, put, smooth, text,
};
use crate::gallery::View;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

// ---------------------------------------------------------------- meat

/// Share of its mass that a slice of meat 18 mm thick loses as drip after it was frozen in air with the heat
/// transfer `h` (W/m²K) at −20 °C: slow freezing grows large crystals that break more cells. 1.5 % without
/// damage and 9 % more with all cells broken, and the time that breaks 1 − 1/e of them (3 h), are representative
/// (unverified).
///
/// Terms: PH-27-010
pub(super) fn drip(h: f64) -> Result<f64, String> {
    let kelvin = Temperature::new;
    let t = plank_freezing_time(
        1050.0,
        0.75,
        3.34e5,
        kelvin(272.0),
        kelvin(253.15),
        Length::new(0.018),
        h,
        1.4,
        PlankShape::Slab,
    )
    .map_err(text)?
    .value();
    Ok(0.015 + 0.09 * cell_damage(t / 10_800.0).map_err(text)?.value())
}

/// Outline of the slice: radius at the angle `t`.
fn outline(t: f64) -> f64 {
    0.052
        * (1.0
            + 0.22 * (2.0 * t + 0.4).cos()
            + 0.09 * (3.0 * t - 0.8).cos()
            + 0.03 * (5.0 * t).cos())
}

fn thawed_meat(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let mut out = Parts::default();
    let thick = 0.018;
    let picture = image([1000, 1000], |a, b| {
        let (x, z) = (0.075 * (2.0 * a - 1.0), 0.075 * (1.0 - 2.0 * b));
        let t = z.atan2(x);
        let q = x.hypot(z) / outline(t);
        let p = v(x * 38.0, 0.0, z * 38.0);
        let warp = p + v(noise(seed, p, 3), 0.0, noise(seed + 1, p, 3)) * 1.3;
        // Fat runs in thin sheets between the bundles of fibres.
        let vein = noise(seed + 2, warp, 4).abs();
        let marbled =
            smooth(0.030, 0.006, vein) * smooth(0.0, 0.25, noise(seed + 3, p * 0.6, 2) + 0.16);
        let rim = smooth(0.885, 0.925, q + 0.03 * noise(seed + 4, p * 1.3, 3))
            * smooth(0.50, 0.85, (t - 2.6).cos());
        let fibre = noise(seed + 5, v(x * 700.0 + 3.0 * warp.x, 0.0, z * 160.0), 3);
        let red = mix(
            [0.235, 0.022, 0.020],
            [0.36, 0.050, 0.042],
            0.5 + 0.9 * fibre + 0.5 * noise(seed + 6, p * 0.5, 2),
        );
        let c = mix(red, [0.70, 0.56, 0.44], (0.85 * marbled).max(rim));
        [c[0], c[1], c[2], 1.0]
    })?;
    for (i, h) in [cx.get("fast"), cx.get("slow")].into_iter().enumerate() {
        let at = v(-0.090 + 0.180 * i as f64, 0.0, 0.0);
        // Tray of white foam.
        let (a, b, up) = (0.080, 0.066, 0.017);
        let tray = Surf::grid(320, 40, true, |p, q| {
            let (s, c) = (2.0 * PI * p).sin_cos();
            let r = 1.0 / (c.abs().powf(5.0) + s.abs().powf(5.0)).powf(0.2);
            let (w, y) = if q < 0.5 {
                (0.84 * q * 2.0, 0.003)
            } else if q < 0.8 {
                (
                    0.84 + 0.13 * (q - 0.5) / 0.3,
                    0.003 + (up - 0.003) * smooth(0.5, 0.8, q),
                )
            } else {
                (0.97 + 0.06 * (q - 0.8) / 0.2, up)
            };
            at + v(a * w * r * c, y, -b * w * r * s)
        });
        let mut tray = tray;
        tray.t.iter_mut().for_each(|t| t.swap(1, 2));
        out.primitives
            .push(tray.round(stuff::glaze([0.80, 0.80, 0.79], 0.35, 1201)?)?);
        // The slice: a sheet over a square that is pulled to the outline and closed below.
        let base = 0.0034;
        let slab = Sheet::new([240, 240], move |a, b| {
            let (x, z) = (2.0 * a - 1.0, 1.0 - 2.0 * b);
            // Square to disc.
            let m = x.abs().max(z.abs());
            let l = x.hypot(z).max(1e-9);
            let (x, z) = (x / l * m, z / l * m);
            let t = z.atan2(x);
            let edge = outline(t);
            let q = m * edge;
            let y = thick
                * (1.0 - smooth(0.86, 1.0, m).powi(3)).max(0.0).sqrt()
                * (1.0 + 0.05 * noise(seed + 8, v(x * 3.0, 0.0, z * 3.0), 3));
            at + v(q * t.cos(), base + y, q * t.sin())
        });
        let meat = Kit {
            index: 1.40,
            alpha: Grain::even(0.16),
            relief: Some(grain(
                0.0,
                (-1.0, 1.0),
                vec![fractal([0.0016, 0.0016, 0.005], 4, 9e-5, 1203)],
            )),
            ..ground(1.4, 0.2, Vec::new(), 1204)
        };
        out.primitives.push(slab.shown(&picture, meat.made()?)?);
        // Drip: its volume lies around the slice with a free depth of 2 mm at its edge.
        let area: f64 = (0..360)
            .map(|k| 0.5 * outline(f64::from(k).to_radians()).powi(2))
            .sum::<f64>()
            * PI
            / 180.0;
        let mass = area * thick * 1050.0;
        let volume = mass * drip(h)? / 1020.0;
        // Floor of the tray inside its rounded square.
        let floor =
            |x: f64, z: f64| ((x / 0.0650).abs().powi(5) + (z / 0.0530).abs().powi(5)).powf(0.2);
        let whole: f64 = (0..360)
            .map(|k| {
                let (s, c) = f64::from(k).to_radians().sin_cos();
                0.5 * floor(c, s).powi(-2)
            })
            .sum::<f64>()
            * PI
            / 180.0;
        // Once the floor is covered the liquid can only get deeper.
        let depth = (volume / (whole - area)).max(0.0016);
        let grow = ((area + volume / depth) / area).sqrt();
        let pool = Surf::grid(200, 24, true, |p, q| {
            let t = 2.0 * PI * p;
            let d = v(t.cos(), 0.0, -t.sin());
            let wide = 1.0 + (grow - 1.0) * (1.0 + 0.55 * noise(seed + 20 + i as u64, d * 1.4, 3));
            let r = outline(-t) * (0.93 + (wide - 0.93) * q);
            let r = r / floor(r * d.x, r * d.z).max(1.0);
            let (x, z) = (r * d.x, r * d.z);
            let y = 0.003 + depth * (1.0 - ((q - 0.70) / 0.30).max(0.0).powi(2)).max(0.0).sqrt();
            at + v(x, y + 1e-5, z)
        });
        let mut pool = pool;
        // Its face looks up.
        let up = pool.t.first().map_or(1.0, |t| {
            let [a, b, c] = t.map(|k| pool.v[k as usize]);
            (b - a).cross(c - a).y
        });
        if up < 0.0 {
            pool.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        // Red of the muscle in the liquid (myoglobin with oxygen; strengths unverified).
        let ink = bands(
            &[
                (1.4e4, 542.0, 14.0),
                (1.45e4, 581.0, 9.0),
                (1.2e5, 418.0, 18.0),
                (6.0e3, 500.0, 45.0),
            ],
            1.6e-4,
        );
        out.primitives
            .push(pool.round(face(1.345, 1.0).with_interior(medium(ink, |_| 40.0, 0.0)?))?);
    }
    bench(cx, out, Bench::White)
}

pub(super) const THAWED_MEAT: Phenomenon = Phenomenon {
    id: "thawed_meat",
    label: "解凍した肉のドリップ",
    group: Group::Life,
    terms: &["PH-27-010"],
    about: "同じ厚さの肉を、左は強い冷風で速く、右は冷凍庫でゆっくり凍らせてから解かしたもの。ゆっくり凍ると大きな氷が細胞を壊し、赤い液が多く出る。凍る時間はプランクの式から求め、壊れる割合を時間に合わせる。液の量と広がりは質量の保存から。肉の形と脂の模様は決めた形と乱数、時間と壊れ方の関係、液の色の強さは代表値（未照合）",
    inputs: &[
        input(
            "fast",
            "左の冷え方（熱伝達率）",
            "W/(m²·K)",
            80.0,
            3.0,
            300.0,
        ),
        input(
            "slow",
            "右の冷え方（熱伝達率）",
            "W/(m²·K)",
            6.0,
            3.0,
            300.0,
        ),
        SEED,
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.0, 0.245 + TOP, 0.270],
        [0.0, 0.004 + TOP, 0.006],
        40.0,
        CLOUDY,
    ),
    build: thawed_meat,
};

// ---------------------------------------------------------------- grapes

/// Water that is left per dry matter after `days` for a berry with the radius `r` (m) that starts with 4.3 kg/kg,
/// in air of `celsius` and the relative humidity `humid`: vapour passes the waxy skin with the conductance
/// 1·10⁻⁴ m/s (raisins take two to three weeks of sun; representative, unverified). It stops where the sugar holds the water as
/// strongly as the air: about 0.16 kg/kg.
///
/// Terms: PH-27-012
pub(super) fn dried(r: f64, celsius: f64, humid: f64, days: f64) -> Result<f64, String> {
    let kelvin = celsius + 273.15;
    let full = saturation_vapour_pressure(Temperature::new(kelvin))
        .map_err(text)?
        .value()
        * 0.018_015
        / (8.314_46 * kelvin);
    let solid = 4.0 / 3.0 * PI * r.powi(3) * 1080.0 / 5.3;
    let (mut x, steps) = (4.3f64, 4000);
    let dt = days * 86_400.0 / f64::from(steps);
    for _ in 0..steps {
        // Activity of the water: Raoult's law for fruit sugar.
        let a = (x / 18.015) / (x / 18.015 + 1.0 / 180.16);
        let now = size(r, x);
        let area = 4.0 * PI * r * r * (now / r).powf(1.4);
        let flow = 1.0e-4 * area * full * (a - humid);
        x = (x - flow * dt / solid).max(0.16);
    }
    Ok(x)
}

/// Radius (m) of a ball with the volume of the berry at `x` kg water per kg of dry matter (1590 kg/m³).
fn size(r: f64, x: f64) -> f64 {
    let v = |x: f64| x / 1000.0 + 1.0 / 1590.0;
    r * (v(x) / v(4.3)).cbrt()
}

/// Berry whose skin keeps some of its area while the inside shrinks: folds take the rest up.
fn berry(r0: f64, x: f64, seed: u64) -> Surf {
    let r = size(r0, x);
    let gone = 1.0 - r / r0;
    let mut s = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 110);
    s.map(|p| {
        let q = v(p.x, 0.9 * p.y, p.z);
        let warp = q * 1.5
            + v(
                noise(seed, q * 1.3, 2),
                noise(seed + 1, q * 1.3, 2),
                noise(seed + 2, q * 1.3, 2),
            ) * 0.9;
        // Ridges with narrow valleys, longer along the axis.
        let ridge = |k: f64, id: u64| {
            1.0 - (3.4 * noise(id, v(warp.x * k, warp.y * 0.55 * k, warp.z * k), 2))
                .abs()
                .min(1.0)
        };
        let fold = 0.68 * ridge(1.5, seed + 3) + 0.32 * ridge(3.2, seed + 4) - 0.45;
        let deep = 0.95 * gone.powf(1.2);
        let flat = 1.0 - 0.55 * gone;
        let k = 1.0 - deep * fold.max(-0.3) * 0.72;
        v(p.x * r * 1.0 * k, p.y * r * 1.12 * k, p.z * r * flat * k)
    });
    s
}

fn dried_fruit(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x6EA);
    let mut out = Parts::default();
    let board = Surf::block(v(-0.120, 0.0, -0.056), v(0.120, 0.014, 0.056), 0.003);
    out.primitives.push(board.with(stuff::oak(0.5, 1211)?)?);
    let days = cx.get("days");
    for (col, part) in [0.0, 0.12, 0.3, 0.6, 1.0].into_iter().enumerate() {
        for row in 0..3u32 {
            let id = 3 * col as u32 + row;
            let u = |k| rng.uniform_f64(id, 0, k);
            let r0 = 0.0088 + 0.0010 * u(0);
            let x = dried(r0, cx.get("celsius"), cx.get("humid") / 100.0, days * part)?;
            let gone = 1.0 - size(r0, x) / r0;
            // Lying on its side.
            let mut s = berry(r0, x, seed + 100 + 7 * u64::from(id));
            let roll = 0.9 * (u(1) - 0.5);
            s.map(|p| {
                v(
                    p.y,
                    p.z * roll.cos() - p.x * roll.sin(),
                    p.z * roll.sin() + p.x * roll.cos(),
                )
            });
            let low = s.v.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            let place = v(
                -0.084 + 0.042 * col as f64 + 0.006 * (u(2) - 0.5),
                0.014 - low,
                -0.036 + 0.036 * f64::from(row) + 0.005 * (u(3) - 0.5),
            );
            let turn = 6.3 * u(4);
            let brown = (gone / 0.40).min(1.0);
            let bloom = |c: [f64; 3], w: f64| mix(c, [0.42, 0.45, 0.50], w);
            let deep = mix([0.060, 0.013, 0.030], [0.036, 0.013, 0.009], brown);
            let skin = Kit {
                tones: vec![
                    rgb::reflectance(deep),
                    rgb::reflectance(bloom(
                        mix(deep, [0.13, 0.03, 0.05], 0.6 * (1.0 - brown)),
                        0.13,
                    )),
                ],
                tone: grain(
                    0.45,
                    (0.0, 1.0),
                    vec![fractal([0.004; 3], 5, 0.6, 1220 + id)],
                ),
                index: 1.45,
                alpha: Grain::even(0.17 + 0.18 * brown),
                relief: Some(grain(
                    0.0,
                    (-1.0, 1.0),
                    vec![fractal([0.0009; 3], 3, 1.2e-5 + 5e-5 * brown, 1240 + id)],
                )),
                through: 0.0,
                lying: false,
            };
            out.primitives
                .push(put(s, turn, 0.0, place).round(skin.made()?)?);
            // Stub of the stalk.
            let end = V {
                x: size(r0, x) * 1.05,
                y: -low * 0.95,
                z: 0.0,
            };
            let stub = Surf::tube(
                &[
                    v(end.x - 0.0016, end.y, 0.0),
                    v(end.x + 0.0018, end.y + 0.0006, 0.0004),
                    v(end.x + 0.0042, end.y + 0.0018, 0.0),
                ],
                9,
                |i| [0.0011, 0.0006, 0.0008][i],
            );
            out.primitives.push(
                put(stub, turn, 0.0, v(place.x, 0.014, place.z)).round(stuff::glaze(
                    [0.16, 0.10, 0.04],
                    0.6,
                    1260,
                )?)?,
            );
        }
    }
    bench(cx, out, Bench::Wood)
}

pub(super) const DRIED_FRUIT: Phenomenon = Phenomenon {
    id: "dried_fruit",
    label: "ぶどうから干しぶどうへ",
    group: Group::Life,
    terms: &["PH-27-012"],
    about: "左から順に、干した日数が長いぶどう（右端が全部の日数）。水が皮を通って空気へ出ていき、中身が縮んで皮が余り、しわになる。残る水は、中の糖液の蒸気圧と空気の蒸気圧の差から求め、体積は残った水と乾いた分から決める。しわの形と粒の向きは決めた形と乱数、皮の通しやすさは代表値（未照合）、色は見た目から決めた値",
    inputs: &[
        input("days", "右端を干した日数", "日", 21.0, 0.0, 60.0),
        input("celsius", "空気の温度", "°C", 32.0, 5.0, 65.0),
        input("humid", "湿度", "%", 35.0, 5.0, 90.0),
        SEED,
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.0, 0.165 + TOP, 0.205],
        [0.0, 0.010 + TOP, 0.0],
        40.0,
        CLOUDY,
    ),
    build: dried_fruit,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-27-010
    #[test]
    fn slow_freezing_costs_more() {
        // Plank by hand for h = 6: 1050 · 0.75 · 3.34e5 / 18.85 · (0.009 / 6 + 0.125 · 0.018² / 1.4) = 2.133e4 s.
        near(
            drip(6.0).unwrap(),
            0.015 + 0.09 * (1.0 - (-2.133e4 / 10_800.0f64).exp()),
            2e-3,
        );
        assert!(drip(80.0).unwrap() < 0.5 * drip(6.0).unwrap());
    }

    /// Terms: PH-27-012
    #[test]
    fn raisins_keep_their_dry_matter() {
        // Raisins hold about 15 % water: 0.16 to 0.18 kg per kg of dry matter; four kilograms give one.
        let x = dried(0.009, 32.0, 0.35, 40.0).unwrap();
        assert!((0.15..0.25).contains(&x), "{x}");
        near((1.0 + 4.3) / (1.0 + 0.17), 4.5, 0.02);
        assert!(dried(0.009, 32.0, 0.35, 3.0).unwrap() > 1.0);
        assert!(size(0.009, 0.17) < 0.6 * 0.009);
    }
}
