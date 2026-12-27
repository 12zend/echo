//! Mountains, sand, lava and basalt.

use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity};
use echo_geo::aeolian::field::DuneField;
use echo_geo::aeolian::flux::BagnoldParams;
use echo_geo::aeolian::linear::{fastest_growth, linear_growth};
use echo_geo::aeolian::model::AeolianModel;
use echo_geo::landscape::initial::value_noise_dem;
use echo_geo::landscape::{Landscape, LandscapeParams};
use echo_light::integrator::extended::ScalarField;
use rayon::prelude::*;

use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::{glow, matte};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

const YEAR: f64 = 3.155_76e7;

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Heights on a square with `n + 1` corners along a side, row 0 at `z = +half`.
fn sheet(half: f64, n: usize, h: impl Fn(usize, usize) -> f64) -> Surf {
    Surf::grid(n, n, false, |u, w| {
        let (i, j) = (
            (u * n as f64).round() as usize,
            (w * n as f64).round() as usize,
        );
        v(half * (2.0 * u - 1.0), h(i, j), half * (1.0 - 2.0 * w))
    })
}

/// Splits a mesh into parts by the kind of each triangle.
pub(crate) fn sorted(
    s: &Surf,
    kinds: usize,
    kind: impl Fn([echo_core::math::Vec3<f64>; 3]) -> usize,
) -> Vec<Surf> {
    let mut parts = vec![
        Surf {
            v: s.v.clone(),
            t: Vec::new(),
        };
        kinds
    ];
    for t in &s.t {
        parts[kind(t.map(|i| s.v[i as usize]))].t.push(*t);
    }
    parts
}

fn mountains(cx: &Cx) -> Result<Parts, String> {
    let n = 200;
    let cell = cx.get("size") * 1e3 / n as f64;
    let seed = cx.count("seed") as u64;
    let mut dem = value_noise_dem(
        n + 1,
        n + 1,
        Length::new(cell),
        seed,
        Length::new(60.0),
        Length::new(3000.0),
        5,
    )
    .map_err(text)?;
    for i in 0..=n {
        for (a, b) in [(i, 0), (i, n), (0, i), (n, i)] {
            dem.set_outlet(a, b);
        }
    }
    let params = LandscapeParams {
        uplift: Quantity::new(cx.get("uplift") * 1e-3 / YEAR),
        // Rivers cut faster where more land drains into them: `K √A S`.
        erodibility: cx.get("wear") * 1e-6 / YEAR,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Quantity::new(0.01 / YEAR),
        transport_length: Quantity::new(f64::INFINITY),
    };
    let mut land = Landscape::new(dem, params).map_err(text)?;
    let steps = 60;
    let dt = cx.get("age") * 1e6 / f64::from(steps);
    land.run(Quantity::new(dt * YEAR), steps as usize)
        .map_err(text)?;
    let h = land.dem().heights().to_vec();
    // The rivers are computed on cells of tens of metres. Below that the ground is as rough as a surface
    // with a Hurst exponent of 0.8 that joins the slope of the cell (scatter of real land: Turcotte 1997).
    let fine = 4;
    let s = sheet(0.5 * n as f64 * cell, n * fine, |i, j| {
        let (a, b) = ((i / fine).min(n - 1), (j / fine).min(n - 1));
        let (t, u) = (
            i as f64 / fine as f64 - a as f64,
            j as f64 / fine as f64 - b as f64,
        );
        let at = |i: usize, j: usize| h[j * (n + 1) + i];
        let (p, q) = (at(a, b), at(a + 1, b));
        let (r, s) = (at(a, b + 1), at(a + 1, b + 1));
        let steep = (q - p).abs().max((r - p).abs()).max((s - r).abs());
        let x = v(i as f64, 0.0, j as f64) * (1.0 / (1.7 * fine as f64));
        (p * (1.0 - t) + q * t) * (1.0 - u)
            + (r * (1.0 - t) + s * t) * u
            + 0.35 * (steep + 0.02 * cell) * noise(seed + 77, x, 3)
    });
    let line = cx.get("snow_line");
    let parts = sorted(&s, 3, |[a, b, c]| {
        let k = (b - a).cross(c - a).normalized();
        let slope = (1.0 - k.y * k.y).max(0.0).sqrt() / k.y.max(1e-6);
        let m = (a + b + c) * (1.0 / 3.0);
        let ragged = 60.0 * noise(seed + 9, m * (1.0 / 300.0), 3);
        // Snow slides off slopes above about 50°, and soil off slopes above about 35°.
        if m.y + ragged > line && slope < 1.2 {
            2
        } else if slope > 0.7 {
            1
        } else {
            0
        }
    });
    let paints = [
        stuff::hillside(73)?,
        stuff::cliff("rock_limestone", 74)?,
        stuff::snow(75)?,
    ];
    let mut out = Vec::new();
    for (p, paint) in parts.into_iter().zip(paints) {
        if !p.t.is_empty() {
            out.push(p.round(paint)?);
        }
    }
    Ok(out.into())
}

/// Bed of sand under the wind, `waves` wavelengths of the fastest wave wide.
fn blown_sand(cx: &Cx, reach: f64, waves: f64, steepest: f64) -> Result<Parts, String> {
    // The wind that made the sand what it is, not that of the moment.
    let wind = cx.get("drag");
    let model = AeolianModel {
        bagnold: BagnoldParams {
            coefficient: Quantity::new(1.8),
            air_density: Quantity::new(1.2),
            gravity: Quantity::new(cx.si("env.planet.surface_gravity")?),
            reference_diameter: Quantity::new(2.5e-4),
            grain_diameter: Quantity::new(2.5e-4),
            // Threshold for grains of 0.25 mm.
            threshold_u_star: Quantity::new(0.24),
        },
        wind_u_star: Quantity::new(wind),
        relief_response: Quantity::new(0.5),
        slope_response: Quantity::new(0.2),
        saturation_length: Quantity::new(reach),
        bed_density: Quantity::new(1590.0),
    };
    let fastest = fastest_growth(&model).map_err(text)?;
    let wave = fastest.wavelength.value();
    let n = 128usize;
    let dx = waves * wave / n as f64;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 13_031);
    let start = (0..n * n)
        .map(|k| {
            // Bumps that are as long across the wind as along it, and grains.
            let p = v((k % n) as f64, 0.0, (k / n) as f64) * (3.0 * waves / n as f64);
            let edge = |i: usize| (i.min(n - i) as f64 / 20.0).min(1.0);
            let bump = noise(seed, p, 3) * edge(k % n) * edge(k / n);
            Length::new(wave * (0.004 * bump + 1e-4 * rng.uniform_f64(k as u32, 0, 0)))
        })
        .collect();
    let mut bed = DuneField::new(n, n, Length::new(dx), Length::new(dx), start).map_err(text)?;
    // Short waves die out fast: the step follows the finest wave of the grid.
    let rate = linear_growth(Quantity::new(std::f64::consts::PI / dx), &model).map_err(text)?;
    let quick = rate.growth.value().hypot(rate.angular_frequency.value());
    let dt = (0.04 / fastest.growth.value()).min(1.2 / quick);
    for _ in 0..6000 {
        let h = bed.heights();
        let steep = (0..n * n)
            .into_par_iter()
            .map(|k| (h[k].value() - h[k / n * n + (k + 1) % n].value()).abs() / dx)
            .reduce(|| 0.0, f64::max);
        // The law of the wind over the relief is linear in the slope: it ends before the faces are steep.
        if steep > steepest {
            break;
        }
        let before = bed.clone();
        if bed.step(Quantity::new(dt), &model).is_err() {
            bed = before;
            break;
        }
        bed.avalanche(Quantity::new(0.6), Quantity::new(1e-6 * wave), 100)
            .map_err(text)?;
    }
    let h: Vec<f64> = bed.heights().iter().map(|h| h.value()).collect();
    let low = h.iter().copied().fold(f64::INFINITY, f64::min);
    // Between the cells the bed is a smooth curve (Catmull–Rom).
    let fine = 3;
    let m = fine * (n - 3);
    let at = |i: usize, j: usize| h[j * n + i];
    let curve = |p: [f64; 4], t: f64| {
        p[1] + 0.5
            * t
            * (p[2] - p[0]
                + t * (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3]
                    + t * (3.0 * (p[1] - p[2]) + p[3] - p[0])))
    };
    let s = sheet(0.5 * (n - 3) as f64 * dx, m, |i, j| {
        let (a, b) = ((i / fine).min(n - 4), (j / fine).min(n - 4));
        let (t, u) = (
            (i - a * fine) as f64 / fine as f64,
            (j - b * fine) as f64 / fine as f64,
        );
        let row = |l: usize| curve([0, 1, 2, 3].map(|k| at(a + k, b + l)), t);
        curve([row(0), row(1), row(2), row(3)], u) - low + 0.05 * wave
    });
    Ok(vec![s.round(stuff::sand("sand_del2_dry", 71)?)?].into())
}

fn dunes(cx: &Cx) -> Result<Parts, String> {
    blown_sand(cx, 1.0, 7.0, 0.3)
}

fn ripples(cx: &Cx) -> Result<Parts, String> {
    blown_sand(cx, 0.01, 12.0, 0.3)
}

/// Points spread evenly in the unit square, which repeats: Lloyd's relaxation, `rounds` times.
fn even_points(count: usize, rounds: usize, seed: u64) -> Vec<[f64; 2]> {
    let rng = Rng::new(seed, 0xBA5A);
    let mut p: Vec<[f64; 2]> = (0..count)
        .map(|i| {
            [
                rng.uniform_f64(i as u32, 0, 0),
                rng.uniform_f64(i as u32, 0, 1),
            ]
        })
        .collect();
    let n = 220;
    for _ in 0..rounds {
        let owners: Vec<(usize, [f64; 2])> = (0..n * n)
            .into_par_iter()
            .map(|k| {
                let q = [(k % n) as f64 + 0.5, (k / n) as f64 + 0.5].map(|x| x / n as f64);
                let c = nearest(&p, q);
                (c.0, std::array::from_fn(|a| wrap(q[a] - p[c.0][a])))
            })
            .collect();
        let mut sum = vec![[0.0; 3]; count];
        for (i, d) in owners {
            sum[i][0] += d[0];
            sum[i][1] += d[1];
            sum[i][2] += 1.0;
        }
        for (p, s) in p.iter_mut().zip(&sum) {
            if s[2] > 0.0 {
                (0..2).for_each(|a| p[a] = (p[a] + s[a] / s[2]).rem_euclid(1.0));
            }
        }
    }
    p
}

fn wrap(d: f64) -> f64 {
    d - d.round()
}

/// Nearest point and the distance to the wall towards the next one.
fn nearest(p: &[[f64; 2]], q: [f64; 2]) -> (usize, f64) {
    let to = |s: &[f64; 2]| [wrap(s[0] - q[0]), wrap(s[1] - q[1])];
    let (own, a) = p
        .iter()
        .map(to)
        .enumerate()
        .min_by(|x, y| {
            let d = |v: &[f64; 2]| v[0] * v[0] + v[1] * v[1];
            d(&x.1).total_cmp(&d(&y.1))
        })
        .expect("there are points");
    let wall = p
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != own)
        .map(|(_, s)| {
            let b = to(s);
            let d = [b[0] - a[0], b[1] - a[1]];
            let l = d[0].hypot(d[1]);
            0.5 * (b[0] * b[0] + b[1] * b[1] - a[0] * a[0] - a[1] * a[1]) / l
        })
        .fold(f64::INFINITY, f64::min);
    (own, wall)
}

fn basalt(cx: &Cx) -> Result<Parts, String> {
    // Width of a column from the speed of the cooling front: `v L / κ` is about 0.2, `κ` = 6e-7 m²/s.
    let front = cx.get("front") * 1e-9;
    let width = 0.2 * 6.0e-7 / front;
    let count = 150;
    let side = width * (count as f64).sqrt();
    let seed = cx.count("seed") as u64;
    let sites = even_points(count, cx.count("rounds"), seed);
    let rng = Rng::new(seed, 0xC01);
    let mut s = Surf::default();
    for (i, p) in sites.iter().enumerate() {
        // Cell of the point: the square around it, cut by the lines half way to the others.
        let mut cell = vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
        for (j, q) in sites.iter().enumerate() {
            for (a, b) in (0..9).map(|k| (k % 3 - 1, k / 3 - 1)) {
                let d = [q[0] - p[0] + f64::from(a), q[1] - p[1] + f64::from(b)];
                let l = d[0].hypot(d[1]);
                if (i == j && a == 0 && b == 0) || l > 1.0 {
                    continue;
                }
                // Cracks are 12 mm wide in a column of a metre.
                let far = 0.5 * l - 0.006 * width / side;
                let over = |v: &[f64; 2]| (v[0] * d[0] + v[1] * d[1]) / l - far;
                let mut next = Vec::with_capacity(cell.len() + 1);
                for k in 0..cell.len() {
                    let (v, w) = (cell[k], cell[(k + 1) % cell.len()]);
                    let (x, y) = (over(&v), over(&w));
                    if x <= 0.0 {
                        next.push(v);
                    }
                    if (x < 0.0 && y > 0.0) || (x > 0.0 && y < 0.0) {
                        let t = x / (x - y);
                        next.push([v[0] + t * (w[0] - v[0]), v[1] + t * (w[1] - v[1])]);
                    }
                }
                cell = next;
            }
        }
        // Worn down unevenly, higher at the back.
        let back = 1.0 - p[1];
        let top = width * (0.4 + 2.2 * back * back + 0.5 * rng.uniform_f64(i as u32, 0, 0));
        let bevel = 0.03 * width;
        let n = cell.len() as u32;
        let base = s.v.len() as u32;
        let at = |c: &[f64; 2], y: f64, k: f64| {
            v(
                (p[0] + k * c[0] - 0.5) * side,
                y,
                (p[1] + k * c[1] - 0.5) * side,
            )
        };
        let shrink = 1.0 - 2.0 * bevel / width;
        s.v.extend(cell.iter().map(|c| at(c, 0.0, 1.0)));
        s.v.extend(cell.iter().map(|c| at(c, top - bevel, 1.0)));
        s.v.extend(cell.iter().map(|c| at(c, top, shrink)));
        // The top is a shallow dish.
        s.v.push(at(&[0.0, 0.0], top - 0.03 * width, 1.0));
        for k in 0..n {
            let l = (k + 1) % n;
            for r in 0..2 {
                let (a, b) = (base + r * n + k, base + r * n + l);
                s.t.push([a, b + n, b]);
                s.t.push([a, a + n, b + n]);
            }
            s.t.push([base + 2 * n + k, base + 3 * n, base + 2 * n + l]);
        }
    }
    Ok(vec![s.with(stuff::stone("rock_basalt_fresh", 72)?)?].into())
}

/// Temperature of the surface of lava against the time since it came up, in steps of `dt`: conduction
/// from below, radiation and wind above. The heat of freezing is spread over 150 K as a larger heat
/// capacity.
fn skin(hot: f64, sigma: f64, dt: f64, steps: usize) -> Vec<f64> {
    let (k, rho, c, latent) = (1.5, 2600.0, 1150.0, 3.5e5);
    let n = 80;
    // Cells that grow with depth, from 0.3 mm.
    let h: Vec<f64> = (0..n).map(|i| 3e-4 * 1.07f64.powi(i)).collect();
    let mut t = vec![hot; n as usize];
    let mut out = Vec::with_capacity(steps + 1);
    let safe = 0.4 * h[0] * h[0] * rho * c / k;
    let inner = (dt / safe).ceil() as usize;
    let d = dt / inner as f64;
    for _ in 0..=steps {
        out.push(t[0]);
        for _ in 0..inner {
            let flux: Vec<f64> = (0..t.len() - 1)
                .map(|i| k * (t[i + 1] - t[i]) / (0.5 * (h[i] + h[i + 1])))
                .collect();
            let lost = 0.95 * sigma * (t[0].powi(4) - 300f64.powi(4)) + 30.0 * (t[0] - 300.0);
            for i in 0..t.len() {
                let below = flux.get(i).copied().unwrap_or(0.0);
                let above = if i == 0 { lost } else { flux[i - 1] };
                let heat = if (1270.0..1420.0).contains(&t[i]) {
                    c + latent / 150.0
                } else {
                    c
                };
                t[i] += d * (below - above) / (rho * heat * h[i]);
            }
        }
    }
    out
}

fn lava_lake(cx: &Cx) -> Result<Parts, String> {
    let half = 0.5 * cx.get("size");
    let seed = cx.count("seed") as u64;
    let count = cx.count("plates");
    let sites = even_points(count, 2, seed);
    let (dt, steps) = (0.5, 1200usize);
    let cooled = skin(
        cx.get("temperature") + 273.15,
        cx.si("const.sigma_SB")?,
        dt,
        steps,
    );
    // Plates move apart, and the skin between them is as old as its distance from the crack.
    let speed = cx.get("speed") * 1e-2;
    let age = |x: f64, z: f64| {
        let p = v(x, 0.0, z) * (1.0 / half);
        let bend = |s: u64| 0.05 * noise(seed + s, p * 4.0, 4);
        let q = [
            0.5 * (p.x + 1.0) * 0.98 + bend(1),
            0.5 * (p.z + 1.0) * 0.98 + bend(2),
        ]
        .map(|x| x.rem_euclid(1.0));
        let (_, wall) = nearest(&sites, q);
        (wall.max(0.0) * 2.0 * half / speed).max(0.0)
    };
    let kelvin = tabulate(
        v(-half, -0.02 * half, -half),
        v(half, 0.02 * half, half),
        641,
        |p| {
            let a = age(p.x, p.z) / dt;
            let i = (a as usize).min(steps - 1);
            cooled[i] + (cooled[i + 1] - cooled[i]) * (a - i as f64).min(1.0)
        },
    )?;
    let hot = ScalarField::Grid(Arc::new(kelvin));
    // The skin wrinkles and thickens with its age: the thickness goes with the root of the time.
    let n = 500;
    let s = Surf::heights((half, half), (n, n), |x, z| {
        let thick = 2.0 * (6e-7 * age(x, z)).sqrt();
        let rope = noise(seed + 5, v(x, 0.0, z) * (25.0 / half), 4);
        0.012 * half + (1.5 + rope) * thick.min(0.004 * half)
    });
    let crust = matte([0.05, 0.045, 0.045]).with_thermal(glow(cx, hot)?);
    Ok(vec![s.with(crust)?].into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "mountains",
        label: "川が削った山地",
        group: Group::Earth,
        terms: &["PH-13-013", "PH-13-014", "PH-13-006"],
        about: "地面の隆起と川の侵食を長い年月にわたって解く。雪の線は高さで決め、木は生やさない",
        inputs: &[
            input("size", "一辺", "km", 14.0, 2.0, 60.0),
            input("uplift", "隆起の速さ", "mm/年", 0.5, 0.0, 10.0),
            input("wear", "削れやすさ", "10⁻⁶/年", 5.0, 0.5, 50.0),
            input("age", "年月", "百万年", 2.0, 0.05, 10.0),
            input("snow_line", "雪の残る高さ", "m", 900.0, 0.0, 9000.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [1000.0, 2700.0, 10500.0],
            [0.0, 350.0, 0.0],
            44.0,
            Light::Day(32.0, 200.0),
        ),
        build: mountains,
    },
    Phenomenon {
        id: "sand_dunes",
        label: "砂丘",
        group: Group::Earth,
        terms: &["PH-13-031", "PH-04-026"],
        about: "風が砂を運び、遅れて積もることで山が育つ。急すぎる面は崩れる",
        inputs: &[
            input("drag", "地面をこする風（摩擦速度）", "m/s", 0.5, 0.26, 1.2),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-45.0, 26.0, 88.0],
            [0.0, 0.0, 5.0],
            40.0,
            Light::Day(12.0, 160.0),
        ),
        build: dunes,
    },
    Phenomenon {
        id: "wind_ripples",
        label: "風紋",
        group: Group::Earth,
        terms: &["PH-13-032"],
        about: "跳ねる砂粒が作る手のひらほどの間隔の波。砂丘と同じ式で、砂が風に慣れる距離だけが違う",
        inputs: &[
            input("drag", "地面をこする風（摩擦速度）", "m/s", 0.5, 0.26, 1.2),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-0.3, 0.65, 1.15],
            [0.0, 0.0, 0.0],
            42.0,
            Light::Day(16.0, 165.0),
        ),
        build: ripples,
    },
    Phenomenon {
        id: "basalt_columns",
        label: "柱状節理",
        group: Group::Earth,
        terms: &["PH-13-030", "PH-04-065"],
        about: "冷えて縮む溶岩の割れ目が均等にそろって六角の柱になる。冷え方が速いほど細い。柱の頭の高さは風化に見立てた乱数",
        inputs: &[
            input("front", "冷える面の進む速さ", "nm/s", 300.0, 50.0, 3000.0),
            input("rounds", "割れ目がそろう度合い", "回", 12.0, 0.0, 60.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [1.0, 3.4, 5.2],
            [0.0, 0.5, 0.0],
            44.0,
            Light::Day(38.0, 60.0),
        ),
        build: basalt,
    },
    Phenomenon {
        id: "lava_lake",
        label: "溶岩湖",
        group: Group::Earth,
        terms: &["PH-13-011", "PH-08-058", "PH-06-004"],
        about: "割れ目から出た溶岩が冷えて黒い皮になる。皮の温度は割れてからの時間で決まる",
        inputs: &[
            input("temperature", "溶岩の温度", "°C", 1150.0, 800.0, 1300.0),
            input("speed", "皮の広がる速さ", "cm/s", 3.0, 0.2, 50.0),
            input("plates", "板の数", "1", 22.0, 3.0, 80.0),
            input("size", "一辺", "m", 40.0, 5.0, 300.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.0, 11.0, 27.0], [0.0, 0.0, 1.0], 44.0, Light::Dark),
        build: lava_lake,
    },
];
