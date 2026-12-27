//! Swinging things: two double pendulums photographed with an open shutter, metronomes that fall into step.

use std::f64::consts::PI;

use echo_complex::dynamics::ode::rk4_step;
use echo_core::rng::Rng;
use echo_light::integrator::Primitive;

use super::kit::{ball, ceiling, glowing, gravity, paint, put};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// Rates of the angles (from the downward vertical) and angular speeds of two rods of the length `l` without
/// weight with equal masses at their ends. `k` is `g / l`.
fn double_rates(k: f64) -> impl Fn(&[f64; 4]) -> [f64; 4] {
    move |&[a, b, p, q]| {
        let d = a - b;
        let (s, c) = d.sin_cos();
        let den = 2.0 - c * c;
        let dp = (-k * (2.0 * a.sin() - c * b.sin()) - s * (q * q + c * p * p)) / den;
        let dq = (2.0 * s * p * p + s * c * q * q + 2.0 * k * (c * a.sin() - b.sin())) / den;
        [p, q, dp, dq]
    }
}

/// Angles of the pendulum let go at rest from `start`, every `dt` up to `time`.
pub(super) fn double_swing(k: f64, start: [f64; 2], dt: f64, time: f64) -> Vec<[f64; 4]> {
    let f = double_rates(k);
    let mut s = [start[0], start[1], 0.0, 0.0];
    let mut out = vec![s];
    for _ in 0..(time / dt).round() as usize {
        // Four steps for one sample.
        for _ in 0..4 {
            s = rk4_step(&f, &s, 0.25 * dt);
        }
        out.push(s);
    }
    out
}

fn double_pendulum(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let l = cx.get("arm") * 1e-2;
    let start = [cx.get("upper"), cx.get("lower")].map(f64::to_radians);
    let off = cx.get("difference").to_radians();
    let dt = 1.0 / 400.0;
    let high = 0.44;
    let apart = 0.40;
    let mut parts = Vec::new();
    let (mut arms, mut dark, mut brass) = (Surf::default(), Surf::default(), Surf::default());
    // Lamp on the end of the lower arm: 1.5 cd from a disc of 2 mm radius.
    let r = 0.002;
    let lamp = 1.5 / (PI * r * r);
    for (side, color, start) in [
        (-1.0, [1.0, 0.33, 0.06], start),
        (1.0, [0.1, 0.55, 1.0], [start[0], start[1] + off]),
    ] {
        let pivot = v(side * apart, high, 0.0);
        let path = double_swing(g / l, start, dt, cx.time);
        let reach = |a: f64| v(a.sin(), -a.cos(), 0.0) * l;
        let ends: Vec<V> = path
            .iter()
            .map(|s| pivot + reach(s[0]) + reach(s[1]) + v(0.0, 0.0, 0.012))
            .collect();
        // What the film gets from a place is the time that the lamp stays there: its width over its speed.
        let levels = 14u32;
        let share = |i: usize| {
            let speed = (ends[i + 1] - ends[i]).norm() / dt;
            2.0 * r / speed.max(0.02) / cx.time.max(dt)
        };
        let class = |i: usize| {
            let x = (share(i) / 1.2e-4).log2().clamp(0.0, 6.99) / 7.0;
            (x * f64::from(levels)) as i32
        };
        let mut bins = vec![Surf::default(); levels as usize];
        let mut i = 0;
        while i + 1 < ends.len() {
            let k = class(i);
            let mut j = i + 1;
            while j + 1 < ends.len() && class(j) == k {
                j += 1;
            }
            // The lamp crosses its old path in front of or behind it.
            bins[k as usize].add(Surf::tube(&ends[i..=j], 6, |_| r));
            i = j;
        }
        for (k, s) in bins.into_iter().enumerate() {
            if !s.t.is_empty() {
                let level = 1.2e-4 * (7.0 * (k as f64 + 0.5) / f64::from(levels)).exp2();
                parts.push(s.round(glowing(color, lamp * level))?);
            }
        }
        // A flash at the end of the exposure shows the pendulum itself.
        let s = path[path.len() - 1];
        let (elbow, tip) = (
            pivot + reach(s[0]),
            pivot + reach(s[0]) + reach(s[1]) + v(0.0, 0.0, 0.006),
        );
        for (a, b, z) in [(pivot, elbow, 0.0), (elbow + v(0.0, 0.0, 0.006), tip, 0.0)] {
            let along = (b - a).normalized();
            let across = v(-along.y, along.x, 0.0);
            let mut bar = Surf::block(
                v(-0.012, -0.008, -0.0015),
                v(l + 0.012, 0.008, 0.0015),
                1e-3,
            );
            bar.map(|p| a + along * p.x + across * p.y + v(0.0, 0.0, p.z + z));
            arms.add(bar);
        }
        for (c, w) in [(pivot, 0.006), (elbow, 0.0075), (tip, 0.0065)] {
            let mut disc = Surf::lathe(
                &[
                    (0.0, -0.007),
                    (w, -0.007),
                    (w, 0.0085),
                    (0.7 * w, 0.0095),
                    (0.0, 0.0095),
                ],
                40,
            );
            disc.map(|p| c + v(p.x, -p.z, p.y));
            brass.add(disc);
        }
        // Post with a foot behind the pendulum.
        dark.add(Surf::block(
            pivot + v(-0.014, -high + 0.012, -0.05),
            pivot + v(0.014, 0.03, -0.022),
            0.002,
        ));
        dark.add(Surf::block(
            v(pivot.x - 0.09, 0.0, -0.11),
            v(pivot.x + 0.09, 0.012, 0.05),
            0.002,
        ));
    }
    let rng = Rng::new(3, 0xD0B1);
    let (meshes, copies) =
        crate::places::boards(&rng, 1, ([-1.6, -0.42], [1.6, 0.6]), 0.0, (0.14, 9.0, 0.03))?;
    let mut wall = Surf::cuboid(v(-3.0, -1.0, -0.72), v(3.0, 2.6, -0.62));
    wall.add(Surf::cuboid(v(-3.0, -1.0, 2.9), v(3.0, 2.6, 3.0)));
    wall.add(Surf::cuboid(v(-3.0, -1.0, -0.7), v(-2.9, 2.6, 3.0)));
    wall.add(Surf::cuboid(v(2.9, -1.0, -0.7), v(3.0, 2.6, 3.0)));
    parts.extend([
        arms.with(metal("Al", 0.22)?)?,
        brass.with(metal("Cu", 0.15)?)?,
        dark.with(paint([0.025, 0.026, 0.03], 0.3)?)?,
        crate::places::herd(meshes, copies, stuff::walnut(0.5, 31)?),
        wall.with(stuff::plaster([0.2, 0.21, 0.23], 32)?)?,
        ceiling(2.5, 0.9, cx.get("room"))?,
    ]);
    Ok(parts.into())
}

/// Angles of metronomes on a board that can roll, after the time `tau` in units of `1/ω`. Pantaleone (2002),
/// Am. J. Phys. 70, 992: `θ'' + (1 + Δ) sin θ + μ ((θ/θ₀)² − 1) θ' = β cos θ (Σ sin θ)''`.
pub(super) fn metronome_swing(
    start: &[f64],
    detune: &[f64],
    (mu, beta, swing): (f64, f64, f64),
    tau: f64,
) -> Vec<[f64; 2]> {
    let mut s: Vec<[f64; 2]> = start
        .iter()
        .map(|&p| [swing * 2.0 * p.sin(), swing * 2.0 * p.cos()])
        .collect();
    let rate = |s: &[[f64; 2]]| -> Vec<[f64; 2]> {
        let own: Vec<f64> = s
            .iter()
            .zip(detune)
            .map(|(&[a, w], d)| -(1.0 + d) * a.sin() - mu * ((a / swing).powi(2) - 1.0) * w)
            .collect();
        let (mut up, mut down) = (0.0, 1.0);
        for (&[a, w], f) in s.iter().zip(&own) {
            up += a.cos() * f - a.sin() * w * w;
            down -= beta * a.cos().powi(2);
        }
        let pull = beta * up / down;
        s.iter()
            .zip(own)
            .map(|(&[a, w], f)| [w, f + a.cos() * pull])
            .collect()
    };
    let steps = (tau / 0.05).ceil().max(1.0) as usize;
    let h = tau / steps as f64;
    let plus = |s: &[[f64; 2]], k: &[[f64; 2]], h: f64| -> Vec<[f64; 2]> {
        s.iter()
            .zip(k)
            .map(|(a, b)| [a[0] + h * b[0], a[1] + h * b[1]])
            .collect()
    };
    for _ in 0..steps {
        let a = rate(&s);
        let b = rate(&plus(&s, &a, 0.5 * h));
        let c = rate(&plus(&s, &b, 0.5 * h));
        let d = rate(&plus(&s, &c, h));
        for i in 0..s.len() {
            for k in 0..2 {
                s[i][k] += h / 6.0 * (a[i][k] + 2.0 * b[i][k] + 2.0 * c[i][k] + d[i][k]);
            }
        }
    }
    s
}

/// How well the phases agree, 0 to 1.
#[cfg(test)]
pub(super) fn agreement(s: &[[f64; 2]]) -> f64 {
    let (mut x, mut y) = (0.0, 0.0);
    for [a, w] in s {
        let r = a.hypot(*w);
        x += a / r;
        y += w / r;
    }
    x.hypot(y) / s.len() as f64
}

/// Metronome with its foot at the origin that swings to `angle`: case, scale, rod, weight, knobs.
fn metronome(angle: f64) -> [Surf; 4] {
    let (high, wide, deep) = (0.112, 0.034, 0.03);
    let taper = |y: f64| 1.0 - 0.52 * (y / high).clamp(0.0, 1.0);
    let lean = |p: V| {
        v(
            p.x * taper(p.y),
            p.y,
            p.z * taper(p.y) - 0.004 * (p.y / high),
        )
    };
    let sheet = |lo: V, hi: V| {
        let mut s = Surf::block(lo, hi, 0.0012);
        s.map(lean);
        s
    };
    let mut case = sheet(v(-wide, 0.006, -deep), v(wide, high, 0.35 * deep));
    case.add(Surf::block(
        v(-wide - 0.003, 0.0, -deep - 0.003),
        v(wide + 0.003, 0.008, deep + 0.003),
        0.002,
    ));
    // Cheeks beside the opening and the box of the spring below.
    for s in [-1.0, 1.0] {
        case.add(sheet(
            v((s * wide).min(s * wide * 0.8), 0.008, 0.3 * deep),
            v((s * wide).max(s * wide * 0.8), high, deep),
        ));
    }
    case.add(sheet(v(-wide, 0.008, 0.3 * deep), v(wide, 0.03, deep)));
    let scale = sheet(
        v(-0.32 * wide, 0.034, 0.35 * deep),
        v(0.32 * wide, high - 0.004, 0.35 * deep + 0.0015),
    );
    let pivot = v(0.0, 0.026, 0.8 * deep);
    let turn = |p: V| {
        let (s, c) = angle.sin_cos();
        pivot + v(p.x * c + p.y * s, p.y * c - p.x * s, p.z)
    };
    let mut rod = Surf::block(v(-0.0011, 0.0, -0.0004), v(0.0011, 0.09, 0.0004), 0.0002);
    let mut weight = Surf::block(v(-0.0055, 0.054, -0.002), v(0.0055, 0.064, 0.0028), 0.001);
    weight.map(|p| v(p.x * (1.0 + 12.0 * (p.y - 0.059)), p.y, p.z));
    rod.map(turn);
    weight.map(turn);
    rod.add(weight);
    // Key on the side.
    let mut knob = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.002, 0.0),
            (0.002, 0.007),
            (0.007, 0.008),
            (0.007, 0.012),
            (0.0, 0.012),
        ],
        24,
    );
    knob.map(|p| v(wide * 0.95 + p.y, 0.022 + p.x, -p.z));
    // Marks of the scale.
    let mut marks = Surf::default();
    for i in 0..15 {
        let y = 0.04 + 0.0044 * f64::from(i);
        let w = if i % 2 == 0 { 0.2 } else { 0.12 } * wide;
        let x = if i % 2 == 0 { -0.08 } else { 0.1 } * wide;
        marks.add(sheet(
            v(x - w, y, 0.35 * deep + 0.0012),
            v(x + w, y + 0.0009, 0.35 * deep + 0.0021),
        ));
    }
    knob.add(marks);
    [case, scale, rod, knob]
}

fn metronomes(cx: &Cx) -> Result<Parts, String> {
    let count = cx.count("count").max(1);
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x4D37);
    let start: Vec<f64> = (0..count)
        .map(|i| 2.0 * PI * rng.uniform_f64(i as u32, 0, 0))
        .collect();
    let detune: Vec<f64> = (0..count)
        .map(|i| 2.0 * cx.get("spread") * 1e-2 * (rng.uniform_f64(i as u32, 1, 0) - 0.5))
        .collect();
    // Two ticks a swing.
    let omega = PI * cx.get("beat") / 60.0;
    let beta = if cx.get("rolling") > 0.5 {
        cx.get("coupling")
    } else {
        0.0
    };
    let s = metronome_swing(&start, &detune, (0.010, beta, 0.39), omega * cx.time);
    // The centre of mass of everything stays: the board goes against the pendulums. `β = m r² ω² / ((M + N m) g)`
    // with `r ≈ g / ω²` of the bob makes the way `β g / ω²`.
    let shift = -beta * gravity(cx)? / omega.powi(2) * s.iter().map(|x| x[0].sin()).sum::<f64>();
    let gap = 0.088;
    let half = 0.5 * gap * count as f64 + 0.02;
    let can = 0.033;
    let thick = 0.006;
    let foot = 2.0 * can + thick;
    let colours = [
        [0.52, 0.03, 0.025],
        [0.72, 0.42, 0.02],
        [0.03, 0.2, 0.36],
        [0.55, 0.54, 0.5],
        [0.05, 0.25, 0.1],
        [0.03, 0.03, 0.033],
    ];
    let mut parts: Vec<Primitive> = Vec::new();
    let (mut scales, mut rods, mut knobs) = (Surf::default(), Surf::default(), Surf::default());
    for (i, x) in s.iter().enumerate() {
        let u = |k| rng.uniform_f64(i as u32, 2, k) - 0.5;
        let at = v(
            shift + gap * (i as f64 - 0.5 * (count as f64 - 1.0)) + 0.004 * u(0),
            foot,
            0.006 * u(1),
        );
        let [case, scale, rod, knob] = metronome(x[0]).map(|s| put(s, 0.08 * u(2), at));
        parts.push(case.with(paint(colours[i % colours.len()], 0.14)?)?);
        scales.add(scale);
        rods.add(rod);
        knobs.add(knob);
    }
    let board = Surf::block(
        v(shift - half, 2.0 * can, -0.055),
        v(shift + half, foot, 0.055),
        0.001,
    );
    // Drink cans on their sides, rolling under the board: half of its way.
    let (mut body, mut ends) = (Surf::default(), Surf::default());
    for side in [-1.0, 1.0] {
        let c = v(side * 0.62 * half + 0.5 * shift, can, 0.0);
        let turn = 0.5 * shift / can + side;
        let half = 0.0575;
        let lay = |mut s: Surf| {
            s.map(|p| {
                let (sn, cs) = turn.sin_cos();
                c + v(p.x * cs - p.z * sn, p.x * sn + p.z * cs, p.y)
            });
            s
        };
        body.add(lay(Surf::lathe(
            &[(can, -half + 0.012), (can, half - 0.012)],
            96,
        )));
        for e in [-1.0, 1.0] {
            let mut cap = Surf::lathe(
                &[
                    (can, half - 0.012),
                    (can - 0.0012, half - 0.007),
                    (can - 0.006, half - 0.001),
                    (can - 0.0065, half),
                    (can - 0.0075, half),
                    (can - 0.008, half - 0.005),
                    (0.0, half - 0.005),
                ],
                96,
            );
            if e < 0.0 {
                cap.map(|p| v(-p.x, -p.y, p.z));
            }
            ends.add(lay(cap));
        }
    }
    let label = {
        // Printed label: bands of colour round the can.
        let c = body.clone();
        super::kit::pictured(
            c,
            [512, 64],
            |a, b| {
                let wave = 0.5 + 0.16 * (2.0 * PI * a * 2.0).sin();
                let edge = noise(5, v(a * 300.0, b * 60.0, 0.0), 2) * 0.004;
                if (b - wave + edge).abs() < 0.09 {
                    [0.8, 0.78, 0.72]
                } else if b < wave {
                    [0.42, 0.02, 0.02]
                } else {
                    [0.02, 0.08, 0.2]
                }
            },
            |p| {
                let side = if p.x > 0.0 { 1.0 } else { -1.0 };
                let q = v(p.x - side * 0.62 * half - 0.5 * shift, p.y - can, 0.0);
                let a = (q.y.atan2(q.x) / (2.0 * PI)).abs();
                [2.0 * a, 0.5 + p.z / 0.1]
            },
            paint([1.0; 3], 0.12)?,
        )?
    };
    parts.extend([
        label,
        ends.round(metal("Al", 0.16)?)?,
        board.with(stuff::pine(0.3, 33)?)?,
        scales.with(paint([0.75, 0.73, 0.66], 0.3)?)?,
        rods.with(metal("Fe", 0.16)?)?,
        knobs.with(matte([0.03, 0.03, 0.03]))?,
        // Rubber feet keep the cases from sliding.
        ball(v(0.0, -0.01, 0.0), v(1e-3, 1e-3, 1e-3), 4).with(matte([0.02; 3]))?,
    ]);
    Ok(parts.into())
}

pub(super) const DOUBLE_PENDULUM: Phenomenon = Phenomenon {
    id: "double_pendulum",
    label: "二重振り子の軌跡（長時間露光）",
    group: Group::Pattern,
    terms: &["PH-19-002", "PH-19-003"],
    about: "同じ二重振り子を二つ並べ、ほとんど同じ角度から同時に放し、放してからその時刻までシャッターを開けて撮った写真。腕の先のランプ（1.5 cd）の跡は、遅い所ほど長く光が当たって明るい。初めの角度の差は小さいのに、数秒で全く違う動きになる。最後にフラッシュで腕を写す。腕は重さの無い棒、錘は先の点とし、摩擦と空気は入れない",
    inputs: &[
        input("upper", "上の腕の初めの角度", "°", 118.0, -180.0, 180.0),
        input("lower", "下の腕の初めの角度", "°", 128.0, -180.0, 180.0),
        input("difference", "右の下の腕の角度の差", "°", 0.2, 0.0, 10.0),
        input("arm", "腕の長さ", "cm", 15.0, 5.0, 20.0),
        input("room", "部屋の灯りの輝度", "cd/m²", 150.0, 0.0, 2000.0),
    ],
    duration: Some(9.0),
    view: View::new([0.0, 0.5, 2.15], [0.0, 0.42, 0.0], 32.0, Light::Void),
    build: double_pendulum,
};

pub(super) const METRONOMES: Phenomenon = Phenomenon {
    id: "metronomes",
    label: "そろっていくメトロノーム",
    group: Group::Pattern,
    terms: &["PH-19-008", "PH-19-032"],
    about: "空き缶の上の板に並べたメトロノーム。振り子の反動で板が左右に動き、その動きが互いの振り子を引き込んで、ばらばらに始めても 1 分ほどで拍がそろう。板を固定する（rolling = 0）とそろわない。Pantaleone（2002）の式で、つながりの強さ β、ぜんまいの強さ μ = 0.010、振れ 0.39 rad は同論文の代表値（unverified）。初めの位相と速さのばらつきは乱数",
    inputs: &[
        input("count", "数", "台", 5.0, 1.0, 9.0),
        input("beat", "拍の速さ", "拍/分", 208.0, 40.0, 208.0),
        input("coupling", "つながりの強さ β", "1", 0.011, 0.0, 0.03),
        input("spread", "速さのばらつき", "%", 0.1, 0.0, 3.0),
        input("rolling", "板が動く（0 か 1）", "1", 1.0, 0.0, 1.0),
        input("seed", "初めの位相の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(240.0),
    view: View::new(
        [0.16, 0.24, 0.62],
        [0.0, 0.1, 0.0],
        32.0,
        Light::Day(40.0, 120.0),
    ),
    build: metronomes,
};
