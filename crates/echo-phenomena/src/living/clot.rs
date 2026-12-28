//! A clot: threads of fibrin that hold red cells, a thousand times larger than life.
//!
//! Terms: PH-14-032

use std::f64::consts::PI;

use echo_bio::populations::{CoagulationParams, integrate_coagulation};
use echo_core::rng::Rng;
use echo_light::geometry::HerdCopy;

use super::micro::red_cell;
use super::tools::{SEED, ball};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::{Cx, Group, Parts, Phenomenon, input};

/// One µm in the scene, m.
const U: f64 = 1.0e-3;
/// Half extents of the piece of the clot, µm.
const BOX: [f64; 3] = [46.0, 12.0, 34.0];

/// Share of the fibrinogen that has become fibrin after `seconds`: thrombin and the rate of its work from the
/// model of coagulation, and a stock that is used up.
///
/// Terms: PH-14-032
fn fibrin(seconds: f64, speed: f64, work: f64) -> f64 {
    let p = CoagulationParams {
        k1: 0.05 * speed,
        k2: 0.02 * speed,
        k3: 0.01 * work,
    };
    let n = 600;
    let path = integrate_coagulation(&p, 1.0, seconds.max(1e-6) / n as f64, n);
    1.0 - (-path[n].1[1]).exp()
}

/// Radius (µm) of the threads with the length `long` (µm) in the volume `room` (µm³): 3 g/l of fibrinogen,
/// and threads that are one fifth protein of 1.35 g/ml (handbook values, unverified).
fn thread(share: f64, room: f64, long: f64) -> f64 {
    (3.0 / 1350.0 / 0.2 * share * room / (PI * long)).sqrt()
}

/// Place in the scene: the piece lies above the floor.
fn place(p: V) -> V {
    (p + v(0.0, 22.0, 0.0)) * U
}

struct Disc {
    at: V,
    axis: V,
}

impl Disc {
    /// Moves a point out of the cell with the distance `gap` (µm).
    fn clear(&self, p: V, gap: f64) -> V {
        let d = p - self.at;
        let h = d.dot(self.axis);
        let r = (d - self.axis * h).norm();
        let half = 0.5 * red_cell(r.min(3.9)) + gap;
        if r > 3.91 + gap || h.abs() > half {
            return p;
        }
        p + self.axis * (half * h.signum() - h)
    }
}

fn blood_clot(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC107);
    let room = 8.0 * BOX[0] * BOX[1] * BOX[2];
    let speed = cx.si("bio.populations.coagulation_rate_scale")?;
    let work = cx.si("bio.populations.coagulation_adhesion_scale")?;
    let share = fibrin(cx.time, speed, work);
    // Red cells of 94 µm³ that do not cut each other.
    let want = (cx.get("cells") * room / 94.0) as usize;
    let mut discs: Vec<(Disc, Vec<V>)> = Vec::new();
    for i in 0..30_000u32 {
        if discs.len() >= want {
            break;
        }
        let u = |c| rng.uniform_f64(i, 0, c);
        let at = v(
            BOX[0] * (2.0 * u(0) - 1.0),
            BOX[1] * (2.0 * u(1) - 1.0),
            BOX[2] * (2.0 * u(2) - 1.0),
        );
        let (h, a) = (2.0 * u(3) - 1.0, 2.0 * PI * u(4));
        let s = (1.0 - h * h).sqrt();
        let axis = v(s * a.cos(), h, s * a.sin());
        let e = crate::shapes::perpendicular(axis);
        let f = axis.cross(e);
        let mut probe = vec![at];
        for (r, n) in [(1.7f64, 6u32), (3.2, 12)] {
            for k in 0..n {
                let a = 2.0 * PI * f64::from(k) / f64::from(n);
                probe.push(at + e * (r * a.cos()) + f * (r * a.sin()));
            }
        }
        let free = discs.iter().all(|(d, q)| {
            (d.at - at).norm() > 8.0
                || probe
                    .iter()
                    .all(|p| q.iter().all(|q| (*p - *q).norm() > 2.3))
        });
        if free {
            discs.push((Disc { at, axis }, probe));
        }
    }
    // Knots of the net, each tied to neighbours.
    let knots: Vec<V> = (0..cx.count("knots") as u32)
        .map(|i| {
            let u = |c| rng.uniform_f64(i, 1, c);
            v(
                1.1 * BOX[0] * (2.0 * u(0) - 1.0),
                1.05 * BOX[1] * (2.0 * u(1) - 1.0),
                1.1 * BOX[2] * (2.0 * u(2) - 1.0),
            )
        })
        .collect();
    let mut ties: Vec<(usize, usize)> = Vec::new();
    for (i, p) in knots.iter().enumerate() {
        let mut near: Vec<(f64, usize)> = knots
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(j, q)| ((*q - *p).norm(), j))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Not the very nearest only: some threads run far.
        for k in [0usize, 1, 3, 9] {
            if let Some(&(_, j)) = near.get(k) {
                let tie = (i.min(j), i.max(j));
                if !ties.contains(&tie) {
                    ties.push(tie);
                }
            }
        }
    }
    let long: f64 = ties
        .iter()
        .map(|&(i, j)| (knots[j] - knots[i]).norm())
        .sum();
    let r = thread(share, room * 1.27, long.max(1.0));
    let mut net = Surf::default();
    if r > 0.012 {
        for (k, &(i, j)) in ties.iter().enumerate() {
            let own = 0.75 + 0.5 * rng.uniform_f64(k as u32, 2, 0);
            let (a, b) = (knots[i], knots[j]);
            let n = (((b - a).norm() / 1.1) as usize).clamp(4, 22);
            let path: Vec<V> = (0..=n)
                .map(|m| {
                    let t = m as f64 / n as f64;
                    let q = a + (b - a) * t;
                    let w = 1.3 * (PI * t).sin();
                    let w = |s: u64| w * noise(seed + s + 7 * k as u64, q * 0.16, 2);
                    let q = q + v(w(1), w(2), w(3));
                    let q = discs
                        .iter()
                        .filter(|(d, _)| (d.at - q).norm() < 5.0)
                        .fold(q, |q, (d, _)| d.clear(q, 0.8 * r));
                    place(q)
                })
                .collect();
            net.add(Surf::tube(&path, 6, |m| {
                let t = m as f64 / n as f64;
                // Thicker where the threads grow together.
                U * r * own * (1.0 + 0.5 * (2.0 * t - 1.0).powi(6))
            }));
        }
    }
    // Red cells: the measured outline turned about the axis, a little out of round.
    let meshes = (0..5u64)
        .map(|m| {
            let n = 26u32;
            let wall: Vec<(f64, f64)> = (0..=2 * n)
                .map(|k| {
                    let r = 3.9099 * (PI * f64::from(k) / f64::from(2 * n)).sin();
                    let h = 0.5 * red_cell(r) * if k < n { -1.0 } else { 1.0 };
                    let end = k % (2 * n) == 0;
                    (if end { 0.0 } else { r }, if k == n { 0.0 } else { h })
                })
                .collect();
            let mut s = Surf::lathe(&wall, 44);
            s.map(|p| {
                let q = p * (1.0 + 0.05 * noise(seed + 50 + m, p * 0.28, 2));
                q + v(
                    0.0,
                    0.35 * noise(seed + 60 + m, v(q.x, 0.0, q.z) * 0.22, 2),
                    0.0,
                )
            });
            shared(s, true)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let copies = discs
        .iter()
        .enumerate()
        .map(|(i, (d, _))| {
            let u = |c| rng.uniform_f64(i as u32, 3, c);
            HerdCopy {
                mesh: (i % 5) as _,
                rotation: upright(d.axis, 6.0 * u(0)),
                scale: U * (0.96 + 0.08 * u(1)),
                position: place(d.at),
            }
        })
        .collect::<Vec<_>>();
    let mut parts = Vec::new();
    if !copies.is_empty() {
        parts.push(herd(
            meshes,
            copies,
            stuff::glaze([0.50, 0.035, 0.025], 0.42, 1701)?,
        ));
    }
    if !net.t.is_empty() {
        parts.push(net.round(stuff::glaze([0.72, 0.62, 0.42], 0.45, 1703)?)?);
    }
    // Platelets sit on the threads in small heaps.
    let mut plates = Surf::default();
    for i in 0..60u32 {
        let u = |c| rng.uniform_f64(i, 4, c);
        let k = knots[(u(0) * 0.999 * knots.len() as f64) as usize];
        for j in 0..1 + (3.0 * u(1)) as u32 {
            let w = |c| rng.uniform_f64(i, 5 + j, c) - 0.5;
            let r = 0.8 + 0.5 * (w(3) + 0.5);
            let mut b = ball(v(0.0, 0.0, 0.0), v(r, 0.7 * r, r), 12);
            b.map(|p| {
                let q = p * (1.0 + 0.55 * noise(seed + 80 + u64::from(9 * i + j), p * 1.5, 3));
                place(q + k + v(w(0), w(1), w(2)) * 2.4)
            });
            plates.add(b);
        }
    }
    parts.push(plates.round(stuff::glaze([0.62, 0.50, 0.46], 0.55, 1705)?)?);
    // The wound below: a wavy bed of tissue.
    let bed = Surf::grid(260, 200, false, |a, b| {
        let p = v(130.0 * (2.0 * a - 1.0), 0.0, 110.0 * (1.0 - 2.0 * b));
        place(
            p + v(
                0.0,
                -BOX[1] - 3.0 + 5.0 * noise(seed + 90, p * 0.05, 4),
                0.0,
            ),
        )
    });
    parts.push(bed.round(stuff::glaze([0.42, 0.10, 0.075], 0.55, 1707)?)?);
    Ok(parts.into())
}

pub(super) const BLOOD_CLOT: Phenomenon = Phenomenon {
    id: "blood_clot",
    label: "固まる血（フィブリンの網と赤血球、1000 倍）",
    group: Group::Life,
    terms: &["PH-14-032"],
    about: "傷の上で血が固まる様子を 1000 倍の大きさで置く（1 µm が 1 mm）。トロンビンが増え、フィブリノーゲンがフィブリンの糸に変わる割合を凝固の式で時間ごとに求め、血 1 L に 3 g の量が保たれるように糸の太さを決める。赤血球は測定された厚さの式。色は電子顕微鏡の写真に着けるような見やすい色で、実際の透け方ではない。赤血球の割合は中が見えるように血液（約 0.45）より減らした。網のつながり、血小板の形と場所は決めた形と乱数、速さの係数は模型の値（未照合）",
    inputs: &[
        input("cells", "赤血球の割合", "1", 0.16, 0.0, 0.3),
        input("knots", "網の結び目の数", "1", 700.0, 50.0, 1500.0),
        SEED,
    ],
    duration: Some(240.0),
    view: View::new(
        [0.010, 0.066, 0.060],
        [0.001, 0.020, 0.004],
        38.0,
        Light::Studio,
    ),
    build: blood_clot,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_hold_the_fibrinogen_of_the_blood() {
        // 3 g/l of 1.35 g/ml are 2.22 µm³ in 1000 µm³, five times that with the water in the threads.
        let (room, long) = (1000.0, 300.0);
        let r = thread(1.0, room, long);
        assert!((PI * r * r * long - 11.11).abs() < 0.01);
    }

    #[test]
    fn fibrin_follows_the_exact_solution() {
        // F = k3 k1 / k2 (t − (1 − e^(−k2 t)) / k2) for the values of the laboratory.
        let t = 100.0;
        let f = 0.01 * 2.5 * (t - (1.0 - (-0.02f64 * t).exp()) / 0.02);
        assert!((fibrin(t, 1.0, 1.0) - (1.0 - (-f).exp())).abs() < 1e-6);
        assert!(fibrin(0.0, 1.0, 1.0) < 1e-6);
    }
}
