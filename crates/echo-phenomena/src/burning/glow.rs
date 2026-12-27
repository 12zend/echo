//! Burning without a flame: the edge of smouldering paper, a charred log, steel wool; and the marks that a
//! detonation leaves in soot.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_chem::fire_dynamics::char_depth;
use echo_core::rng::Rng;
use echo_core::units::{Time, Velocity};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::ScalarField;

use super::flames::{
    DIM, Smoke, Wisp, blank, chaos, desk, dusk, flat_heat, glowing, mix, pictured, shift, smooth,
    text,
};
use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self, fractal};
use crate::surfaces::{glow, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Time at which a front that starts at `from` reaches the nodes of a grid: `|∇t| = 1/speed`, by fast
/// sweeping (Zhao 2005).
///
/// Terms: PH-12-012
pub(super) fn arrival(
    n: [usize; 2],
    h: f64,
    from: [f64; 2],
    speed: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    let slow: Vec<f64> = (0..n[0] * n[1])
        .map(|i| h / speed(i % n[0], i / n[0]))
        .collect();
    let mut t = vec![1e9f64; n[0] * n[1]];
    // Exact times next to the start.
    for j in 0..n[1] {
        for i in 0..n[0] {
            let r = (i as f64 * h - from[0]).hypot(j as f64 * h - from[1]);
            if r < 3.0 * h {
                t[i + j * n[0]] = r / h * slow[i + j * n[0]];
            }
        }
    }
    for round in 0..12 {
        for jj in 0..n[1] {
            let j = if round & 1 == 0 { jj } else { n[1] - 1 - jj };
            for ii in 0..n[0] {
                let i = if round & 2 == 0 { ii } else { n[0] - 1 - ii };
                let k = i + j * n[0];
                let least = |a: Option<usize>, b: Option<usize>| {
                    a.map_or(1e9, |a| t[a]).min(b.map_or(1e9, |b| t[b]))
                };
                let a = least((i > 0).then(|| k - 1), (i + 1 < n[0]).then_some(k + 1));
                let b = least(
                    (j > 0).then(|| k - n[0]),
                    (j + 1 < n[1]).then_some(k + n[0]),
                );
                let s = slow[k];
                let new = if (a - b).abs() >= s {
                    a.min(b) + s
                } else {
                    0.5 * (a + b + (2.0 * s * s - (a - b).powi(2)).sqrt())
                };
                t[k] = t[k].min(new);
            }
        }
    }
    t
}

/// Bilinear value of a grid.
fn on(t: &[f64], n: [usize; 2], x: f64, y: f64) -> f64 {
    let (x, y) = (
        x.clamp(0.0, n[0] as f64 - 1.001),
        y.clamp(0.0, n[1] as f64 - 1.001),
    );
    let (i, j) = (x as usize, y as usize);
    let (a, b) = (x - i as f64, y - j as f64);
    let k = i + j * n[0];
    (t[k] * (1.0 - a) + t[k + 1] * a) * (1.0 - b)
        + (t[k + n[0]] * (1.0 - a) + t[k + n[0] + 1] * a) * b
}

fn smoulder(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let (long, wide) = (0.148, 0.105);
    let speed = cx.get("speed") * 1e-3 / 60.0;
    let hot = cx.get("temperature");
    let now = 60.0 * cx.get("minutes") + cx.time;
    let h = 5e-4;
    let n = [(long / h) as usize + 1, (wide / h) as usize + 1];
    // The front runs faster where the fibres lie loosely.
    let come = arrival(n, h, [0.052, 0.040], |i, j| {
        let p = v(i as f64 * h, 0.0, j as f64 * h);
        speed * (0.45 * c.sum(p * 90.0 + o, 4, 1.0)).exp()
    });
    // Seconds since the front passed, on the sheet from corner to corner.
    let since = |x: f64, z: f64| now - on(&come, n, x / h, z / h);
    // Distance behind the front, mm.
    let behind = |x: f64, z: f64| since(x, z) * speed * 1e3;
    let gone = |x: f64, z: f64| {
        (6.5 + 7.0 * c.sum(v(x * 130.0, 7.7, z * 130.0) + o, 3, 1.0)
            + 2.2 * c.sum(v(x * 900.0, 2.7, z * 900.0) + o, 2, 1.0))
        .max(3.0)
    };
    let height = |x: f64, z: f64| {
        let b = behind(x, z);
        // Char shrinks, so the sheet curls up behind the front and cockles before it.
        let curl = smooth(-6.0, 9.0, b);
        let crease = c.sum(v(x * 210.0, 4.0, z * 210.0) + o, 3, 1.0);
        let wave = c.sum(v(x * 22.0, 1.0, z * 22.0) + o, 2, 1.0);
        0.0044
            + 0.0016 * wave
            + 0.0030 * curl * (0.9 + 1.5 * crease)
            + 0.0014 * smooth(0.0, 4.0, b) * c.sum(v(x * 700.0, 5.0, z * 700.0) + o, 2, 1.0)
    };
    let mut sheet = Surf::heights((0.5 * long, 0.5 * wide), (560, 400), |_, _| 0.0);
    let uv: Vec<[f64; 2]> = sheet
        .v
        .iter()
        .map(|p| [p.x / long + 0.5, p.z / wide + 0.5])
        .collect();
    sheet.map(|p| v(p.x, height(p.x + 0.5 * long, p.z + 0.5 * wide), p.z));
    let t = std::mem::take(&mut sheet.t);
    sheet.t = t
        .into_iter()
        .filter(|t| {
            let p = sheet.v[t[0] as usize];
            let (x, z) = (p.x + 0.5 * long, p.z + 0.5 * wide);
            behind(x, z) < gone(x, z)
        })
        .collect();
    let paper = |u: f64, w: f64| {
        let (x, z) = (u * long, w * wide);
        let b = behind(x, z);
        let fine = c.sum(v(x * 1400.0, 0.5, z * 1400.0) + o, 3, 1.0);
        let page = {
            // Lines of a printed page: rows of short dark words.
            let row = (z - 0.012) / 0.0052;
            let word = c.at(v(x * 260.0, row.floor() * 3.7, 11.0));
            let ink = row > 0.0
                && z < wide - 0.012
                && (0.011..long - 0.011).contains(&x)
                && (0.30..0.62).contains(&row.fract())
                && word > -0.42
                && c.at(v(
                    x * 2600.0,
                    row.floor() * 1.3,
                    (row.fract() * 9.0).floor(),
                )) > -0.25;
            if ink { [0.10; 3] } else { [0.80, 0.77, 0.68] }
        };
        // Heat ahead of the front turns the cellulose yellow, brown and black.
        let tan = mix(page, [0.42, 0.24, 0.09], smooth(-5.0, -1.8, b + 0.8 * fine));
        let brown = mix(
            tan,
            [0.06, 0.030, 0.014],
            smooth(-2.2, -0.6, b + 0.4 * fine),
        );
        let black = mix(brown, [0.014, 0.013, 0.013], smooth(-0.8, 0.0, b));
        // What burns out leaves grey ash.
        let ash = smooth(0.8, 4.5, b + 2.4 * fine);
        mix(
            black,
            [0.36, 0.35, 0.335],
            0.85 * ash * (0.55 + 0.45 * fine),
        )
    };
    let kelvin = |x: f64, z: f64| {
        let b = behind(x + 0.5 * long, z + 0.5 * wide);
        let lively = 1.0 + 0.10 * c.sum(v(x * 420.0, 0.3 * cx.time, z * 420.0) + o, 3, 1.0);
        // The glow is a millimetre or two wide; single spots glow on in the ash.
        let line = (-((b - 0.55) / 0.75).powi(2)).exp();
        let spots = 0.80
            * smooth(0.35, 0.7, c.at(v(x * 650.0, 0.2 * cx.time, z * 650.0) + o))
            * smooth(6.0, 1.0, b)
            * smooth(0.0, 0.8, b);
        300.0 + (hot * lively - 300.0) * line.max(spots).sqrt()
    };
    let heat = flat_heat(
        cx,
        [-0.5 * long, -0.5 * wide],
        [0.5 * long, 0.5 * wide],
        2.5e-4,
        kelvin,
    )?;
    let cool = blank(0.7, vec![fractal([0.0012; 3], 4, 2.5e-5, 841)], 0.0)?;
    let warm = cool.clone().with_thermal(heat);
    let mut primitives = glowing(sheet, &uv, [1480, 1050], paper, [cool, warm], |p| {
        kelvin(p.x, p.z) > DIM
    })?;
    // Slate underneath, with flakes of ash.
    primitives.push(
        Surf::block(v(-0.12, 0.0, -0.10), v(0.12, 0.002, 0.10), 0.0008)
            .with(stuff::stone("rock_basalt_fresh", 842)?)?,
    );
    let rng = Rng::new(seed, 0xA54);
    let mut flakes = Surf::default();
    for i in 0..260u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (x, z) = (u(0) * long, u(1) * wide);
        if behind(x, z) < gone(x, z) + 0.8 {
            continue;
        }
        let r = 0.0004 + 0.0022 * u(2) * u(2);
        let lift = 0.0024 + 0.0010 * u(3);
        let mut f = Surf::grid(6, 6, false, |a, b| {
            let (x, z) = (2.0 * a - 1.0, 1.0 - 2.0 * b);
            let q = 1.0 + 0.5 * c.at(v(x * 1.4, f64::from(i), z * 1.4));
            v(x * q, 0.35 * c.at(v(x, 0.5 + f64::from(i), z)), z * q) * r
        });
        let (s, co) = (2.0 * PI * u(4)).sin_cos();
        f.map(|p| {
            v(
                p.x * co - p.z * s + x - 0.5 * long,
                p.y + lift,
                p.x * s + p.z * co + z - 0.5 * wide,
            )
        });
        flakes.add(f);
    }
    if !flakes.t.is_empty() {
        primitives.push(flakes.round(matte([0.26, 0.255, 0.25]))?);
    }
    primitives.extend(desk(cx, cx.get("lamp"), 0.30, [0.10, 0.11, 0.13])?);
    // Smoke rises from the glowing line.
    let line: Vec<V> = (0..n[0] * n[1])
        .filter(|k| {
            let (x, z) = ((k % n[0]) as f64 * h, (k / n[0]) as f64 * h);
            (0.0..1.4).contains(&behind(x, z))
        })
        .map(|k| {
            let (x, z) = ((k % n[0]) as f64 * h, (k / n[0]) as f64 * h);
            v(x - 0.5 * long, height(x, z) + 0.001, z - 0.5 * wide)
        })
        .collect();
    let mut volumes = Vec::new();
    if !line.is_empty() {
        let wisp = Wisp {
            speed: 0.10,
            rolls: 0.028,
            calm: 0.07,
            // Paper of 80 g/m² that turns into smoke for a twentieth (order of magnitude, unverified).
            rate: 80.0 * 0.05 * speed * line.len() as f64 * h * h / 1.4e-3,
            since: (30.0, 0.0),
            time: cx.time,
            seed,
        };
        volumes.push(wisp.drift(
            Smoke::Pale,
            (v(-0.09, 0.003, -0.08), v(0.09, 0.15, 0.08)),
            150,
            260_000,
            |u, _| line[((u * line.len() as f64) as usize).min(line.len() - 1)],
        )?);
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const SMOULDER: Phenomenon = Phenomenon {
    id: "smoulder",
    label: "炎を出さずに燃える紙",
    group: Group::Fire,
    terms: &["PH-12-012", "PH-12-024", "PH-12-025"],
    about: "燃える前線が紙の上を広がる時刻をアイコナール方程式で求め、前線からの距離で焦げ、炭、灰の色と温度を決める。赤く光る線は熱放射。紙の密度のむら、灰の欠け方、煙の渦は乱数",
    inputs: &[
        input("minutes", "火がついてからの時間", "分", 7.0, 0.0, 60.0),
        input("speed", "広がる速さ", "mm/分", 4.0, 0.5, 20.0),
        input("temperature", "前線の温度", "K", 1190.0, 700.0, 1400.0),
        input("lamp", "明かりの輝度", "cd/m²", 170.0, 0.0, 20000.0),
        SEED,
    ],
    duration: Some(300.0),
    view: View::new(
        [0.03, 0.155, 0.165],
        [-0.004, 0.004, 0.004],
        34.0,
        Light::Void,
    ),
    build: smoulder,
};

/// Distance to the nearest two walls of cells of the size 1 × 1 with shifted rows: `(to the edge, cell)`.
fn cells(x: f64, y: f64, around: i64, seed: u64) -> (f64, f64) {
    let rng = Rng::new(seed, 0xCE11);
    let (i, j) = (x.floor() as i64, y.floor() as i64);
    let (mut a, mut b, mut id) = (1e9f64, 1e9f64, 0.0);
    for dj in -1..=1 {
        for di in -1..=1 {
            let (p, q) = (i + di, j + dj);
            let u = |k| rng.uniform_f64((p + 1000) as u32, q.rem_euclid(around) as u32, k);
            let row = if q.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
            let (cx, cy) = (
                p as f64 + 0.5 + row + 0.55 * (u(0) - 0.5),
                q as f64 + 0.5 + 0.5 * (u(1) - 0.5),
            );
            // Cells of char are blocks, between a circle and a square.
            let (dx, dy) = ((x - cx).abs(), (y - cy).abs());
            let d = (dx.powi(4) + dy.powi(4)).powf(0.25) * 0.6 + 0.4 * dx.hypot(dy);
            if d < a {
                (b, a, id) = (a, d, u(2));
            } else {
                b = b.min(d);
            }
        }
    }
    (b - a, id)
}

fn log_char(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let (radius, long) = (0.062, 0.46);
    // Rate of charring of softwood, 0.65 mm/min (Eurocode 5, unverified).
    let burnt = char_depth(
        Velocity::new(cx.get("rate") * 1e-3 / 60.0),
        Time::new(60.0 * cx.get("minutes") + cx.time),
    )
    .value();
    let hot = cx.get("temperature");
    // Cracks of deeper char stand farther apart.
    let pitch = (0.0065 + 0.62 * burnt).min(0.030);
    let rows = ((2.0 * PI * radius / (0.72 * pitch)) as i64 / 2 * 2).max(4);
    // How far the fire has got along the log: 1 burnt, 0 fresh.
    let share = |x: f64, a: f64| {
        let ragged = 0.030 * c.sum(v(x * 25.0, 2.0 * a.cos(), 2.0 * a.sin()) + o, 3, 1.0);
        smooth(0.120, -0.015, x + ragged)
    };
    let crack = |x: f64, a: f64| {
        let wob = |k: f64| 0.22 * c.sum(v(x * 60.0, 2.6 * a.cos() + k, 2.6 * a.sin()) + o, 2, 1.0);
        cells(
            x / pitch + wob(0.0) + 40.0,
            (a / (2.0 * PI)).rem_euclid(1.0) * rows as f64 + wob(20.0),
            rows,
            seed,
        )
    };
    let shape = |x: f64, a: f64| -> (f64, f64, f64) {
        let s = share(x, a);
        let (edge, id) = crack(x, a);
        let depth = 1.0 - smooth(0.0, 0.26, edge);
        let lost = 0.35 * burnt * s * (1.0 + 0.5 * id);
        let bark = 0.0022 * c.sum(v(x * 20.0, 7.0 * a.cos(), 7.0 * a.sin()) + o, 4, 1.0);
        let rough = 0.0007 * c.sum(v(x * 420.0, 26.0 * a.cos(), 26.0 * a.sin()) + o, 3, 1.0);
        let open = (0.20 * pitch + 0.10 * burnt).min(0.006);
        // The end that lay in the fire is eaten away to a blunt point.
        let end = smooth(-0.5 * long - 0.004, -0.5 * long + 0.075, x).powf(0.45);
        let r = (radius - lost + bark + rough - s * depth * open) * end.max(0.02);
        (r, s, depth * s)
    };
    let bow = |x: f64| v(0.0, 0.010 * (3.0 * x).sin(), 0.012 * (4.0 * x + 1.0).cos());
    let (na, nx) = (620usize, 860usize);
    let mut log = Surf::grid(na, nx, false, |u, w| {
        let (x, a) = (long * (w - 0.5), 2.0 * PI * u);
        let (r, ..) = shape(x, a);
        let (s, co) = a.sin_cos();
        v(x, r * co, r * s) + bow(x)
    });
    let uv: Vec<[f64; 2]> = (0..log.v.len())
        .map(|i| {
            [
                (i % (na + 1)) as f64 / na as f64,
                (i / (na + 1)) as f64 / nx as f64,
            ]
        })
        .collect();
    let lift = radius * 0.93;
    log.map(|p| p + v(0.0, lift, 0.0));
    let colour = |u: f64, w: f64| {
        let (x, a) = (long * (w - 0.5), 2.0 * PI * u);
        let (_, s, deep) = shape(x, a);
        let p = v(x, radius * a.cos(), radius * a.sin());
        let fibre = c.sum(v(p.x * 30.0, p.y * 520.0, p.z * 520.0) + o, 4, 1.0);
        let fresh = mix(
            [0.27, 0.165, 0.085],
            [0.12, 0.075, 0.045],
            0.5 + 0.9 * fibre,
        );
        let scorched = mix(fresh, [0.045, 0.022, 0.012], smooth(0.0, 0.10, s));
        let black = mix(scorched, [0.016, 0.015, 0.0155], smooth(0.08, 0.22, s));
        // Ash gathers on the tops of the blocks where the char has burnt longest.
        let fine = c.sum(p * 700.0 + o, 3, 1.0);
        let coarse = c.sum(p * 38.0 + o, 3, 1.0);
        let ash =
            smooth(0.55, 1.0, s) * smooth(0.0, 0.7, coarse + 0.5 * fine + 0.12) * (1.0 - deep);
        mix(black, [0.33, 0.32, 0.305], 0.85 * ash)
    };
    // Embers live in the cracks, where the blocks keep each other warm.
    let embers = |p: V| {
        let q = p - v(0.0, lift, 0.0) - bow(p.x);
        let a = q.z.atan2(q.y);
        let (_, s, deep) = shape(p.x, a);
        let live = smooth(
            -0.55,
            0.20,
            c.sum(v(p.x * 16.0, q.y * 16.0, q.z * 16.0) + o, 3, 1.0)
                + 0.25 * (-(p.x + 0.17) / 0.09).tanh(),
        );
        let breath = 1.0 + 0.03 * c.at(v(p.x * 30.0, 0.8 * cx.time, q.z * 30.0));
        300.0
            + (hot * breath - 300.0)
                * (smooth(0.6, 1.0, s) * live * (0.42 + 0.58 * deep.sqrt())).sqrt()
    };
    let kelvin = tabulate(
        v(-0.5 * long - 0.004, -0.012, -0.085),
        v(0.12, 0.145, 0.085),
        240,
        embers,
    )?;
    let cool = blank(0.65, vec![fractal([0.004; 3], 4, 1.2e-4, 851)], 0.0)?;
    let warm = cool
        .clone()
        .with_thermal(glow(cx, ScalarField::Grid(Arc::new(kelvin)))?);
    let mut primitives = glowing(log, &uv, [1240, 1720], colour, [cool, warm], |p| {
        embers(p) > DIM
    })?;
    // Sawn end with its rings.
    let rim = 420;
    let end = Surf::grid(rim, 60, true, |u, w| {
        let a = 2.0 * PI * u;
        let (r, ..) = shape(0.5 * long, a);
        let (s, co) = a.sin_cos();
        v(0.5 * long, w * r * co, w * r * s) + bow(0.5 * long) + v(0.0, lift, 0.0)
    });
    let mid = bow(0.5 * long) + v(0.0, lift, 0.0);
    let uv: Vec<[f64; 2]> = end
        .v
        .iter()
        .map(|p| {
            let q = *p - mid;
            [0.5 + q.y / (2.4 * radius), 0.5 + q.z / (2.4 * radius)]
        })
        .collect();
    primitives.push(pictured(
        end,
        &uv,
        [700, 700],
        |u, w| {
            let (y, z) = ((u - 0.5) * 2.4 * radius, (w - 0.5) * 2.4 * radius);
            let r = (y - 0.005).hypot(z + 0.004) * (1.0 + 0.05 * c.at(v(y * 30.0, 1.0, z * 30.0)));
            let ring = (r / 0.0031 + 0.3 * c.at(v(y * 60.0, 3.0, z * 60.0))).fract();
            let late = ring.powi(3);
            mix(
                [0.55, 0.37, 0.20],
                [0.30, 0.16, 0.07],
                late + 0.25 * c.sum(v(y, 0.0, z) * 900.0, 2, 1.0),
            )
        },
        blank(0.6, vec![fractal([0.002; 3], 3, 8e-5, 852)], 0.0)?,
    )?);
    // Bed of ash and lumps of charcoal.
    let bed = Surf::heights((0.55, 0.42), (420, 320), |x, z| {
        let r = (x / 0.50).hypot(z / 0.38);
        0.030 * (1.0 - r * r).max(-0.2)
            + 0.010 * c.sum(v(x * 14.0, 0.0, z * 14.0) + o, 5, 1.0)
            + 0.002 * c.sum(v(x * 160.0, 9.0, z * 160.0) + o, 3, 1.0)
            - 0.012
    });
    let ash_uv: Vec<[f64; 2]> = bed
        .v
        .iter()
        .map(|p| [p.x / 1.1 + 0.5, p.z / 0.84 + 0.5])
        .collect();
    let under = |x: f64, z: f64| {
        let near = (-((x + 0.15) / 0.16).powi(2) - (z / 0.11).powi(2)).exp();
        300.0
            + 760.0
                * (near * smooth(0.05, 0.55, c.sum(v(x * 70.0, 1.5, z * 70.0) + o, 3, 1.0))).sqrt()
    };
    let warm = flat_heat(cx, [-0.55, -0.42], [0.55, 0.42], 0.003, under)?;
    let cool = blank(0.8, vec![fractal([0.01; 3], 5, 1.2e-3, 853)], 0.0)?;
    let warm = cool.clone().with_thermal(warm);
    primitives.extend(glowing(
        bed,
        &ash_uv,
        [1100, 840],
        |u, w| {
            let p = v((u - 0.5) * 1.1, 0.0, (w - 0.5) * 0.84);
            let n = c.sum(p * 34.0 + o, 5, 1.0);
            let f = c.sum(p * 500.0 + o, 2, 1.0);
            mix(
                [0.34, 0.33, 0.315],
                [0.035, 0.032, 0.030],
                smooth(0.05, 0.55, n + 0.45 * f),
            )
        },
        [cool, warm],
        |p| under(p.x, p.z) > DIM,
    )?);
    let rng = Rng::new(seed, 0xC0A1);
    let mut lumps = Surf::default();
    for i in 0..90u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let r = 0.004 + 0.014 * u(0) * u(0);
        let (d, a) = (0.10 + 0.36 * u(1).sqrt(), 2.0 * PI * u(2));
        let at = v(d * a.cos(), 0.0, 0.75 * d * a.sin());
        if at.z.abs() < 0.06 && at.x.abs() < 0.24 {
            continue;
        }
        let ball = echo_light::geometry::icosphere(1.0, 3).map_err(text)?;
        let mut s = Surf {
            v: ball.vertices,
            t: ball.triangles,
        };
        let y = 0.030 * (1.0 - (at.x / 0.5).powi(2) - (at.z / 0.38).powi(2)).max(-0.2) - 0.010;
        s.map(|p| {
            let k = v(f64::from(i) * 3.1, 0.0, 0.0);
            let m = p.x.abs().max(p.y.abs()).max(p.z.abs());
            let q = p * (0.55 + 0.45 / m) * (1.0 + 0.35 * c.sum(p * 1.6 + k, 3, 1.0));
            at + v(q.x * r * (1.0 + u(3)), q.y * r * 0.8 + y + 0.4 * r, q.z * r)
        });
        lumps.add(s);
    }
    primitives.push(lumps.with(matte([0.022, 0.021, 0.021]))?);
    primitives.push(dusk(cx.get("sky"), 3.0, 5500.0)?);
    let wisp = Wisp {
        speed: 0.35,
        rolls: 0.07,
        calm: 0.16,
        rate: 0.0006,
        since: (30.0, 0.0),
        time: cx.time,
        seed,
    };
    let smoke = wisp.drift(
        Smoke::Pale,
        (v(-0.36, 0.05, -0.20), v(0.22, 0.50, 0.20)),
        150,
        260_000,
        |u, w| {
            let x = -0.21 + 0.19 * u;
            let a = 1.1 * (w - 0.5);
            let r = shape(x, a).0;
            v(x, r * a.cos() + lift, r * a.sin()) + bow(x)
        },
    )?;
    Ok(Parts {
        primitives,
        volumes: vec![smoke],
        ..Parts::default()
    })
}

pub(super) const LOG_CHAR: Phenomenon = Phenomenon {
    id: "log_char",
    label: "炭になった薪のひび",
    group: Group::Fire,
    terms: &["PH-12-024", "PH-12-025", "PH-12-012"],
    about: "炭になった深さは、時間と炭化の速さから求める。炭は縮むので、深さに応じた間隔でワニの皮のようにひび割れる（間隔の係数は unverified）。割れ目の奥で炭が赤く光り、燃えきった所は白い灰になる。割れ目の並びと、おき火の場所は乱数",
    inputs: &[
        input("minutes", "燃えた時間", "分", 32.0, 1.0, 90.0),
        input("rate", "炭になる速さ", "mm/分", 0.65, 0.1, 2.0),
        input("temperature", "割れ目の温度", "K", 1230.0, 300.0, 1450.0),
        input("sky", "夕空の明るさ", "cd/m²", 2.5, 0.0, 4000.0),
        SEED,
    ],
    duration: Some(20.0),
    view: View::new([-0.24, 0.24, 0.40], [-0.055, 0.045, 0.0], 36.0, Light::Void),
    build: log_char,
};

fn steel_wool(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let rng = Rng::new(seed, 0x57EE);
    let (speed, hot) = (cx.get("speed") * 1e-3, cx.get("temperature"));
    let half = v(0.036, 0.021, 0.030);
    let thick = 0.5 * cx.get("wire") * 1e-6;
    let mid = v(0.0, 0.021 + 0.004, 0.0);
    let start = v(half.x * 0.9, 0.004, 0.012);
    // Time at which the glow reaches a place in the wool.
    let come =
        |p: V| ((p - mid - start).norm() * (1.0 + 0.45 * c.sum(p * 75.0 + o, 3, 1.0))) / speed;
    const HOT: usize = 6;
    // Bare wire, glowing steps, burnt wire.
    let mut groups: Vec<Surf> = vec![Surf::default(); HOT + 2];
    let count = cx.count("wires") as u32;
    for i in 0..count {
        let u = |k| rng.uniform_f64(i, 0, k);
        let from = {
            let r = u(0).cbrt();
            let y = 2.0 * u(1) - 1.0;
            let a = 2.0 * PI * u(2);
            let s = (1.0 - y * y).sqrt();
            v(half.x * s * a.cos(), half.y * y, half.z * s * a.sin()) * r
        };
        // Wires lie mostly along the ball and bend.
        let mut way = v(u(3) - 0.5, 0.35 * (u(4) - 0.5), u(5) - 0.5).normalized();
        let k = u(6) * 50.0;
        let mut p = from;
        let step = 0.0011;
        let mut path = vec![p];
        for j in 0..34 {
            let q = v(p.x * 70.0 + k, p.y * 70.0, p.z * 70.0);
            let bend = v(
                c.at(q),
                c.at(q + v(9.0, 0.0, 0.0)),
                c.at(q + v(0.0, 9.0, 0.0)),
            );
            // Wires that stick out are bent back into the ball, but for a few ends.
            let r = v(p.x / half.x, p.y / half.y, p.z / half.z);
            let back = if u(7) > 0.10 || j < 20 {
                r * -(0.55 * (r.norm() - 0.93).max(0.0))
            } else {
                v(0.0, 0.0, 0.0)
            };
            way = (way + bend * 0.32 + back).normalized();
            p = p + way * step;
            path.push(p);
        }
        let mut run: Vec<V> = Vec::new();
        let mut kind = usize::MAX;
        for q in path {
            let at = q + mid;
            let since = cx.time - come(at);
            let k = if since < 0.0 {
                0
            } else {
                // A wire flares up and cools within a second or so; it keeps the glow of its neighbours.
                let t =
                    hot * (0.30 + 0.70 * (-(since / 0.75)).exp()) * (1.0 + 0.08 * c.at(at * 900.0));
                if t < 850.0 {
                    HOT + 1
                } else {
                    1 + (((t - 850.0) / 125.0) as usize).min(HOT - 1)
                }
            };
            run.push(at);
            if k != kind {
                if run.len() > 1 && kind != usize::MAX {
                    groups[kind].add(Surf::tube(&run, 3, |_| thick));
                }
                kind = k;
                run = vec![at];
            }
        }
        if run.len() > 1 {
            groups[kind].add(Surf::tube(&run, 3, |_| thick));
        }
    }
    let mut primitives = Vec::new();
    for (k, s) in groups.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let m = if k == 0 {
            metal("Fe", 0.18)?
        } else if k == HOT + 1 {
            // Magnetite: black with a blue sheen (unverified).
            stuff::glaze([0.030, 0.034, 0.045], 0.35, 861)?
        } else {
            let t = 912.0 + 125.0 * (k - 1) as f64;
            matte([0.05; 3]).with_thermal(glow(cx, ScalarField::Uniform(t))?)
        };
        primitives.push(s.with(m)?);
    }
    // Dish.
    let dish = [
        (0.0, 0.0),
        (0.040, 0.0),
        (0.060, 0.010),
        (0.0625, 0.0125),
        (0.0608, 0.0128),
        (0.058, 0.0105),
        (0.039, 0.003),
        (0.0, 0.003),
    ];
    primitives.push(Surf::lathe(&dish, 180).round(stuff::glaze([0.62, 0.61, 0.57], 0.10, 862)?)?);
    primitives.extend(desk(cx, cx.get("lamp"), 0.30, [0.09, 0.10, 0.12])?);
    // Drops of glowing oxide that jump off.
    let sparks = (0..36u32).filter_map(|i| {
        let u = |k| rng.uniform_f64(i, 5, k);
        let r = cx.time * speed;
        let a = 2.0 * PI * u(0);
        let at = mid + start + v(-r * u(1), r * 0.6 * (u(2) - 0.2), r * (u(3) - 0.5) * 1.4);
        let out = v(a.cos(), 0.8 * u(4), a.sin());
        (u(5) > 0.35 && r > 0.004).then(|| {
            let far = 0.010 + 0.035 * u(6);
            (
                at + out * far,
                out * (0.0015 + 0.004 * u(7)),
                4.5e-5,
                1300.0 + 300.0 * u(8),
            )
        })
    });
    primitives.extend(super::flames::embers(cx, sparks)?);
    Ok(primitives.into())
}

pub(super) const STEEL_WOOL: Phenomenon = Phenomenon {
    id: "steel_wool",
    label: "燃えるスチールウール",
    group: Group::Fire,
    terms: &["PH-11-012", "PH-11-023", "PH-12-035"],
    about: "細い鉄の線が空気中の酸素と結びついて光り、火は炎を出さずに線から線へ移る。通った跡は黒い酸化鉄になる。線の温度は火が来てからの時間で決まり、色は熱放射。線の通り方と、火の進み方のむらは乱数",
    inputs: &[
        input("speed", "火の進む速さ", "mm/s", 6.0, 0.5, 40.0),
        input("temperature", "線の最高温度", "K", 1620.0, 900.0, 2000.0),
        input("wire", "線の太さ", "µm", 85.0, 20.0, 300.0),
        input("wires", "線の数", "本", 3800.0, 100.0, 6000.0),
        input("lamp", "明かりの輝度", "cd/m²", 14000.0, 0.0, 100000.0),
        SEED,
    ],
    duration: Some(12.0),
    view: View::new([0.035, 0.105, 0.165], [0.0, 0.020, 0.0], 32.0, Light::Void),
    build: steel_wool,
};

/// Angle between the marks and the way of the detonation: cells are about 0.6 times as wide as long
/// (hydrogen and oxygen; Strehlow 1968, unverified).
pub(super) const CELL_RATIO: f64 = 0.6;

fn soot_foil(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let (long, wide) = (0.24, 0.11);
    let cell = cx.get("cell") * 1e-3;
    let uneven = cx.get("uneven");
    // Two families of triple points cross the front, one up and one down.
    let shade = |x: f64, z: f64| {
        let step = cell / CELL_RATIO;
        let bend = |s: f64| {
            uneven
                * (0.42 * c.sum(v(x / step * 0.55, s, z / cell * 0.55) + o, 2, 1.0)
                    + 0.10 * c.at(v(x / step * 2.1, s + 5.0, z / cell * 2.1) + o))
        };
        let a = z / cell + x / step + bend(3.0);
        let b = z / cell - x / step + bend(13.0);
        let line = |q: f64, k: f64| {
            let r = q - q.round();
            // Marks are sharp on the side that the wave came from and soft behind it.
            let w = 0.030 + 0.012 * c.at(v(x * 300.0, k, z * 300.0));
            let strong = 0.65 + 0.35 * c.at(v(q.round() * 1.7, k, x / step * 0.4) + o);
            strong * (-(r / w).powi(2)).exp()
        };
        let marks = line(a, 1.0).max(line(b, 2.0));
        // In a cell the front is strong after the waves have met and fades until they meet again.
        let along = 0.5 * (a.rem_euclid(1.0) + 1.0 - b.rem_euclid(1.0));
        let swept = (-3.2 * along).exp();
        // Finer waves scratch the first part of each cell.
        let fine = 0.5
            + 0.5
                * ((a * 7.0 + 1.5 * bend(23.0)) * 2.0 * PI)
                    .cos()
                    .max(((b * 7.0 + 1.5 * bend(33.0)) * 2.0 * PI).cos());
        (marks, swept, fine.powi(6) * swept)
    };
    let bow = |x: f64| 0.0012 + 0.006 * (x / (0.5 * long)).powi(2);
    let foil = Surf::heights((0.5 * long, 0.5 * wide), (240, 110), |x, _| bow(x));
    let uv: Vec<[f64; 2]> = foil
        .v
        .iter()
        .map(|p| [p.x / long + 0.5, p.z / wide + 0.5])
        .collect();
    let colour = |u: f64, w: f64| {
        let (x, z) = ((u - 0.5) * long, (w - 0.5) * wide);
        let (marks, swept, fine) = shade(x, z);
        let speck = c.sum(v(x * 2300.0, 3.0, z * 2300.0), 2, 1.0);
        let blotch = c.sum(v(x * 45.0, 6.0, z * 45.0) + o, 4, 1.0);
        let soot = [0.016, 0.0155, 0.015];
        // Where the soot has been swept off, the aluminium shows.
        let bare = 1.05 * marks + 0.07 * swept + 0.12 * fine + 0.035 * blotch + 0.03 * speck;
        // Handled edges and the clip have lost their soot.
        let rim = (0.5 * long - x.abs()).min(0.5 * wide - z.abs());
        let worn = smooth(
            0.0035,
            0.0015,
            rim + 0.0016 * c.at(v(x * 330.0, 2.0, z * 330.0)),
        );
        mix(soot, [0.50, 0.50, 0.495], (bare + worn).clamp(0.0, 1.0))
    };
    let mut primitives: Vec<Primitive> = vec![pictured(
        foil,
        &uv,
        [2400, 1100],
        colour,
        blank(0.42, vec![fractal([0.0009; 3], 3, 6e-6, 871)], 0.0)?,
    )?];
    let under = Surf::heights((0.5 * long, 0.5 * wide), (60, 2), |x, _| bow(x) - 0.0010);
    primitives.push(under.with(metal("Al", 0.25)?)?);
    primitives.extend(desk(cx, cx.get("lamp"), 0.34, [0.42, 0.40, 0.36])?);
    Ok(primitives.into())
}

pub(super) const SOOT_FOIL: Phenomenon = Phenomenon {
    id: "soot_foil",
    label: "爆轟がすすに残したうろこ模様",
    group: Group::Fire,
    terms: &["PH-12-014"],
    about: "爆轟の波面には横向きの波が何本も走り、その交点が、すすを塗った金属板にひし形の模様を残す。上向きと下向きの波の跡を重ねて描く。模様の大きさは入力で、縦横の比は 0.6（unverified）。乱れは乱数。見た目だけを扱い、爆轟そのものは計算しない",
    inputs: &[
        input("cell", "模様の幅", "mm", 16.0, 3.0, 60.0),
        input("uneven", "乱れ", "1", 1.0, 0.0, 2.0),
        input("lamp", "明かりの輝度", "cd/m²", 9000.0, 1.0, 100000.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.02, 0.22, 0.17], [0.0, 0.0, 0.004], 36.0, Light::Void),
    build: soot_foil,
};
