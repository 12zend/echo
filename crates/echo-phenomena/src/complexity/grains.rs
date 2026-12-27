//! Grains and beads: a pile of rice that slides in avalanches of all sizes, water that finds its way through a
//! layer of beads.

use std::collections::VecDeque;
use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;

use super::kit::{
    BACKDROP, ball, clear, copy, dice, paint, pane, smooth, stage, still, tint, upright_sheet,
};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, v};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// Pile of rice between two plates: units fall at the wall, and a place whose slope is steeper than its
/// threshold hands one unit on. After every slide the threshold of the place is drawn anew, 1 or 2
/// (Christensen, Corral, Frette, Feder & Jøssang 1996, Phys. Rev. Lett. 77, 107: the "Oslo" model).
pub(super) struct RicePile {
    pub(super) height: Vec<u32>,
    limit: Vec<u32>,
    rng: Rng,
    draws: u32,
    /// Units that have left over the open edge.
    pub(super) lost: u32,
    /// Units that arrived at each place in the last avalanche.
    pub(super) moved: Vec<u32>,
}

impl RicePile {
    pub(super) fn new(long: usize, seed: u64) -> Self {
        let mut p = Self {
            height: vec![0; long],
            limit: vec![1; long],
            rng: Rng::new(seed, 0x51CE),
            draws: 0,
            lost: 0,
            moved: vec![0; long],
        };
        for i in 0..long {
            p.limit[i] = p.draw();
        }
        p
    }

    fn draw(&mut self) -> u32 {
        self.draws += 1;
        1 + u32::from(self.rng.uniform_f64(self.draws, 0, 0) < 0.5)
    }

    fn slope(&self, i: usize) -> u32 {
        self.height[i]
            - self
                .height
                .get(i + 1)
                .copied()
                .unwrap_or(0)
                .min(self.height[i])
    }

    /// Adds a unit at the wall and returns the number of slides that follow.
    pub(super) fn add(&mut self) -> u32 {
        self.moved.fill(0);
        self.height[0] += 1;
        let mut work = vec![0];
        let mut size = 0;
        while let Some(i) = work.pop() {
            while self.slope(i) > self.limit[i] {
                size += 1;
                self.height[i] -= 1;
                self.limit[i] = self.draw();
                match self.height.get_mut(i + 1) {
                    Some(h) => {
                        *h += 1;
                        self.moved[i + 1] += 1;
                        work.push(i + 1);
                    }
                    None => self.lost += 1,
                }
                if i > 0 {
                    work.push(i - 1);
                }
            }
        }
        size
    }
}

fn rice_pile(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let long = cx.count("length").max(8);
    let mut pile = RicePile::new(long, seed);
    // The pile has grown until as much falls off as is added; `L²` units are enough.
    let full = (long * long) as u32;
    let falling = cx.time * cx.get("feed");
    let mut last = vec![0; long];
    for i in 0..full + falling as u32 {
        let n = pile.add();
        // The latest slide of some size is still on its way.
        if i + 12 > full + falling as u32 && n > long as u32 / 2 {
            last.clone_from(&pile.moved);
        }
    }
    // A unit is a handful: 6 grains of 6.9 × 1.8 mm between plates 9 mm apart.
    let (dx, dy, gap) = (0.0062, 0.0029, 0.009);
    let wide = dx * long as f64;
    let x0 = -0.5 * wide;
    let base = 0.018;
    let rng = Rng::new(seed, 0x51CF);
    let mut copies = Vec::new();
    let put = |copies: &mut Vec<HerdCopy>, i: usize, j: u32, k: u32, lift: f64| {
        let u = dice(&rng, i * 4096 + j as usize, k);
        let flat = u(3) < 0.75;
        let lean = 0.55 + 0.9 * (u(4) - 0.5) + if lift > 0.0 { 1.5 * (u(6) - 0.5) } else { 0.0 };
        // Long axis: down the slope, turned a little towards the glass.
        let side = if flat { 0.35 } else { 1.6 } * (u(5) - 0.5);
        let axis = v(
            lean.cos() * side.cos(),
            -lean.sin() * side.cos(),
            side.sin(),
        );
        let y = base + (f64::from(j) + 0.25 + 0.7 * u(1)) * dy + lift * (0.3 + u(7));
        copies.push(HerdCopy {
            mesh: (u(8) * 5.0) as u32,
            rotation: upright(axis, 2.0 * PI * u(9)),
            scale: 0.9 + 0.2 * u(10),
            position: v(
                x0 + (i as f64 + u(0)) * dx,
                y,
                (gap - 0.0024) * (u(2) - 0.5),
            ),
        });
    };
    for i in 0..long {
        for j in 0..pile.height[i] {
            let top = pile.height[i] - j;
            let sliding = top <= last[i].min(3);
            for k in 0..6 {
                put(&mut copies, i, j, k, if sliding { 0.0035 } else { 0.0 });
            }
        }
    }
    // Grains on their way from the spout to the pile.
    let spout = base + 0.62 * wide + 0.03;
    let top = base + f64::from(pile.height[0]) * dy;
    let g = super::kit::gravity(cx)?;
    for i in 0..18u32 {
        let u = dice(&rng, i as usize, 90);
        let phase = (falling + f64::from(i) / 18.0 * 2.0).fract();
        let t = phase * (2.0 * (spout - top) / g).sqrt();
        copies.push(HerdCopy {
            mesh: 0,
            rotation: upright(v(u(0) - 0.5, u(1) - 0.5, 0.5 * (u(2) - 0.5)), 6.0 * u(3)),
            scale: 1.0,
            position: v(
                x0 + 0.005 + 0.006 * (u(4) - 0.5),
                spout - 0.5 * g * t * t,
                0.003 * (u(5) - 0.5),
            ),
        });
    }
    // Some have jumped over the edge onto the table.
    for i in 0..220 {
        let u = dice(&rng, i, 91);
        let r = 0.012 + 0.075 * u(0) * u(1);
        let a = 2.0 * PI * u(2);
        let (x, z) = (-x0 + 0.03 + r * a.cos(), 0.9 * r * a.sin());
        copies.push(HerdCopy {
            mesh: (u(3) * 5.0) as u32,
            rotation: upright(
                v((6.0 * u(4)).cos(), 0.12 * (u(5) - 0.5), (6.0 * u(4)).sin()),
                6.0 * u(6),
            ),
            scale: 0.9 + 0.2 * u(7),
            position: v(x, 0.001 + 0.0016 * f64::from(u8::from(r < 0.022)), z),
        });
    }
    let grains = (0..5)
        .map(|k| {
            let mut s = ball(v(0.0, 0.0, 0.0), v(0.0009, 0.0034, 0.0008), 12);
            let bow = 0.00008 * f64::from(k);
            s.map(|p| {
                let t = p.y / 0.0034;
                // Blunt at one end, with the notch where the germ was at the other.
                let notch = if k % 2 == 0 {
                    0.35 * smooth(0.55, 1.0, t) * smooth(0.0, 6e-4, p.x)
                } else {
                    0.0
                };
                v(p.x * (1.0 - notch) + bow * t * t, p.y, p.z)
            });
            shared(s, true)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let rice = crate::surfaces::with_medium("water", |_| 6.0, |_| 2600.0, 0.0)?;
    let rice = if cx.get("clear") > 0.5 {
        rice
    } else {
        stuff::Kit {
            tones: vec![
                crate::rgb::reflectance([0.62, 0.57, 0.46]),
                crate::rgb::reflectance([0.8, 0.77, 0.69]),
                crate::rgb::reflectance([0.86, 0.85, 0.8]),
            ],
            tone: stuff::grain(
                0.55,
                (0.0, 1.0),
                vec![
                    stuff::term(
                        echo_light::integrator::extended::grain::Pattern::GrainTone,
                        0.02,
                        0.6,
                        61,
                    ),
                    stuff::fractal([0.0015; 3], 3, 0.25, 62),
                ],
            ),
            index: 1.5,
            alpha: echo_light::integrator::extended::grain::Grain::even(0.32),
            relief: None,
            through: 0.0,
            lying: false,
        }
        .made()?
    };
    let tall = spout + 0.012;
    let mut glass = Surf::default();
    for s in [-1.0, 1.0] {
        glass.add(upright_sheet(
            (x0 - 0.0012, -x0 + 0.012),
            (0.012, tall),
            s * 0.5 * gap,
        ));
    }
    // Ground edges of the plates.
    let mut edges = Surf::default();
    for s in [-1.0, 1.0] {
        let (a, b) = (s * 0.5 * gap, s * (0.5 * gap + 0.004));
        edges.add(Surf::block(
            v(-x0 + 0.0116, 0.012, a.min(b)),
            v(-x0 + 0.0122, tall, a.max(b)),
            1e-4,
        ));
        edges.add(Surf::block(
            v(x0 - 0.0012, tall - 6e-4, a.min(b)),
            v(-x0 + 0.0122, tall, a.max(b)),
            1e-4,
        ));
    }
    let mut wood = Surf::block(
        v(x0 - 0.03, 0.0, -0.05),
        v(-x0 + 0.006, base - 0.0002, 0.05),
        0.002,
    );
    wood.add(Surf::block(
        v(x0 - 0.026, base, -0.5 * gap - 0.012),
        v(x0 - 0.0012, tall + 0.006, 0.5 * gap + 0.012),
        0.002,
    ));
    // Funnel of paper-thin steel over the wall end.
    let mut funnel = Surf::lathe(
        &[
            (0.004, 0.0),
            (0.004, 0.02),
            (0.034, 0.062),
            (0.0355, 0.062),
            (0.0052, 0.0195),
            (0.0052, 0.0),
            (0.004, 0.0),
        ],
        64,
    );
    funnel.map(|p| p + v(x0 + 0.005, spout, 0.0));
    let mut arm = Surf::block(
        v(x0 - 0.026, tall + 0.006, -0.008),
        v(x0 - 0.018, spout + 0.055, 0.008),
        0.001,
    );
    arm.add(Surf::block(
        v(x0 - 0.026, spout + 0.045, -0.006),
        v(x0 - 0.018, spout + 0.055, 0.006),
        0.001,
    ));
    let parts = vec![
        herd(grains, copies, rice),
        glass.with(pane())?,
        edges.with(paint([0.16, 0.3, 0.26], 0.4)?)?,
        wood.with(stuff::walnut(0.5, 63)?)?,
        funnel.round(crate::surfaces::metal("Al", 0.2)?)?,
        arm.with(crate::surfaces::metal("Al", 0.2)?)?,
    ];
    stage(cx, parts.into(), stuff::oak(0.5, 64)?)
}

/// Triangular lattice of beads, `n` in a row and `m` rows, of which the share `p` lets water pass: the number
/// of steps after which the water that stands above the first row gets to each bead.
pub(super) fn soak((n, m): (usize, usize), p: f64, seed: u64) -> (Vec<bool>, Vec<Option<u32>>) {
    let rng = Rng::new(seed, 0x9E2C);
    let open: Vec<bool> = (0..n * m)
        .map(|i| rng.uniform_f64(i as u32, 0, 0) < p)
        .collect();
    let mut when = vec![None; n * m];
    let mut queue: VecDeque<usize> = (0..n).filter(|&i| open[i]).collect();
    queue.iter().for_each(|&i| when[i] = Some(0));
    while let Some(k) = queue.pop_front() {
        let (i, j) = ((k % n) as i64, (k / n) as i64);
        // Odd rows stand half a bead to the right.
        let s = j & 1;
        for (di, dj) in [(-1, 0), (1, 0), (s - 1, -1), (s, -1), (s - 1, 1), (s, 1)] {
            let (a, b) = (i + di, j + dj);
            if a < 0 || b < 0 || a >= n as i64 || b >= m as i64 {
                continue;
            }
            let q = (b * n as i64 + a) as usize;
            if open[q] && when[q].is_none() {
                when[q] = when[k].map(|t: u32| t + 1);
                queue.push_back(q);
            }
        }
    }
    (open, when)
}

fn percolation(cx: &Cx) -> Result<Parts, String> {
    let (n, m) = (56, 50);
    let d = 0.005;
    let (open, when) = soak((n, m), cx.get("share"), cx.count("seed") as u64);
    let steps = cx.time / cx.get("pace");
    let row = d * 0.75f64.sqrt();
    let wide = d * (n as f64 + 0.5);
    let base = 0.022;
    let tall = row * (m as f64 - 1.0) + d;
    let at = |k: usize| {
        let (i, j) = (k % n, k / n);
        v(
            (i as f64 + 0.5 + 0.5 * (j & 1) as f64) * d - 0.5 * wide,
            base + tall - 0.5 * d - j as f64 * row,
            0.0,
        )
    };
    let rng = Rng::new(4, 0xBEAD);
    let mut kinds = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut water = Surf::default();
    for k in 0..n * m {
        let since = when[k].map_or(-1.0, |t| steps - f64::from(t));
        // A bead takes one step to soak through.
        let kind = if !open[k] {
            0
        } else if since <= 0.0 {
            1
        } else if since < 1.0 {
            2
        } else {
            3
        };
        let u = dice(&rng, k, 0);
        kinds[kind].push(copy(
            0,
            at(k) + v(0.0, 0.0, 1e-4 * (u(0) - 0.5)),
            0.985 + 0.012 * u(1),
        ));
        if kind == 3 {
            // Water hangs in the gaps between neighbours that are both wet.
            for q in [k + 1, k + n, (k + n).wrapping_sub(1), k + n + 1] {
                if q < n * m
                    && open[q]
                    && (at(q) - at(k)).norm() < 1.1 * d
                    && when[q].is_some_and(|t| steps - f64::from(t) > 1.0)
                {
                    let (a, b) = (at(k), at(q));
                    let path: Vec<_> = (0..=8)
                        .map(|i| a + (b - a) * (0.25 + 0.0625 * f64::from(i)))
                        .collect();
                    water.add(Surf::tube(&path, 12, |i| {
                        let t = i as f64 / 4.0 - 1.0;
                        d * (0.17 + 0.2 * t * t)
                    }));
                }
            }
        }
    }
    let bead = shared(
        ball(v(0.0, 0.0, 0.0), v(0.5 * d, 0.5 * d, 0.5 * d), 14),
        true,
    )?;
    let clay = |c: [f64; 3], alpha: f64, seed: u32| stuff::glaze(c, alpha, seed);
    let looks = [
        clay([0.085, 0.07, 0.06], 0.14, 71)?,
        clay([0.74, 0.7, 0.6], 0.5, 72)?,
        clay([0.3, 0.46, 0.6], 0.3, 73)?,
        clay([0.035, 0.14, 0.42], 0.1, 74)?,
    ];
    let mut parts: Vec<Primitive> = kinds
        .into_iter()
        .zip(looks)
        .filter(|(c, _)| !c.is_empty())
        .map(|(c, m)| herd(vec![bead.clone()], c, m))
        .collect();
    let blue = clear(still("water")?, None, Some(tint([0.1, 0.3, 0.75], 0.003)?));
    if !water.t.is_empty() {
        parts.push(water.round(blue.clone())?);
    }
    let (gap, sheet) = (0.5 * d + 2e-4, 0.003);
    let edge = 0.5 * wide + 0.0006;
    let high = base + tall + 0.034;
    // The store above the beads runs down as they take it up.
    let used = when
        .iter()
        .flatten()
        .filter(|&&t| f64::from(t) + 1.0 < steps)
        .count() as f64;
    let level = high - 0.008 - used * 0.35 * d * d * d / (2.0 * gap * 2.0 * edge);
    let floor = base + tall + 0.0002;
    if level > floor + 1e-3 {
        parts.push(
            Surf::cuboid(v(-edge, floor, -gap + 5e-5), v(edge, level, gap - 5e-5)).with(blue)?,
        );
    }
    let mut glass = Surf::default();
    for s in [-1.0, 1.0] {
        glass.add(upright_sheet((-edge, edge), (base - 0.006, high), s * gap));
    }
    parts.push(glass.with(pane())?);
    let mut wood = Surf::block(
        v(-edge - 0.016, 0.0, -0.045),
        v(edge + 0.016, 0.016, 0.045),
        0.002,
    );
    for s in [-1.0, 1.0] {
        let (a, b) = (s * edge, s * (edge + 0.016));
        wood.add(Surf::block(
            v(a.min(b), 0.016, -gap - sheet - 0.005),
            v(a.max(b), high + 0.004, gap + sheet + 0.005),
            0.0015,
        ));
    }
    wood.add(Surf::block(
        v(-edge, 0.016, -gap - sheet - 0.005),
        v(edge, base, gap + sheet + 0.005),
        0.0015,
    ));
    parts.push(wood.with(stuff::oak(0.5, 75)?)?);
    stage(cx, parts.into(), stuff::walnut(0.5, 76)?)
}

pub(super) const RICE_PILE: Phenomenon = Phenomenon {
    id: "rice_pile",
    label: "米粒の山のなだれ",
    group: Group::Pattern,
    terms: &["PH-19-030", "PH-19-015"],
    about: "二枚のガラス板の間へ米粒を一定に落とし続ける実験（Frette ら 1996）。山はなだれを起こしながら、ひとりでに崩れる寸前の傾きを保つ。なだれの大きさは一握りから山全体までべき乗則で分布する。場所ごとの崩れる傾きを、崩れるたびに引き直す模型（Oslo 模型）で解く。一粒ずつの力は解かず、粒の向きと位置は乱数。ガラスの映り込みは入れない。滑りの途中の粒は、最後のなだれが通った所の表面を浮かせて示す",
    inputs: &[
        input("length", "山の長さ（場所の数）", "1", 48.0, 16.0, 90.0),
        input("feed", "加える速さ（6 粒ずつ）", "1/s", 4.0, 0.0, 50.0),
        input(
            "clear",
            "米粒の中を通る光も追う（0 か 1）",
            "1",
            0.0,
            0.0,
            1.0,
        ),
        input("seed", "乱数の種", "1", 1.0, 0.0, 999.0),
        BACKDROP,
    ],
    duration: Some(60.0),
    view: View::new([0.12, 0.17, 0.5], [0.0, 0.085, 0.0], 32.0, Light::Void),
    build: rice_pile,
};

pub(super) const PERCOLATION: Phenomenon = Phenomenon {
    id: "percolation",
    label: "ビーズの層にしみ通る水（浸透）",
    group: Group::Pattern,
    terms: &["PH-19-013"],
    about: "素焼きのビーズ（白）と、ろうを塗って水をはじくビーズ（黒）を混ぜて一層に詰め、上から青い水をしみ込ませる。水は隣り合う白いビーズだけを伝う。白の割合が 1/2（三角格子の浸透の閾値）を超えると、つながりが上から下まで届いて水が抜け、少し下回ると途中で止まる。並びは乱数。一粒に移る時間は一定とし、毛管と重力の力は解かない。ガラスの映り込みは入れない",
    inputs: &[
        input("share", "水を通すビーズの割合", "1", 0.54, 0.0, 1.0),
        input("pace", "隣の粒へ移る時間", "s", 1.0, 0.1, 10.0),
        input("seed", "並びの種", "1", 1.0, 0.0, 999.0),
        BACKDROP,
    ],
    duration: Some(150.0),
    view: View::new([0.14, 0.2, 0.6], [0.0, 0.135, 0.0], 29.0, Light::Void),
    build: percolation,
};
