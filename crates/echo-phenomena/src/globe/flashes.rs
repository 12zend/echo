//! Thunderstorms at night from a space station: clouds lit from inside.
//!
//! Terms: PH-09-024, PH-09-025

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::thunderstorm::charge::{
    ChargeColumn, ChargeColumnConfig, ChargeTransferLaw, ColumnBoundary, breakdown_field,
};
use echo_core::rng::Rng;
use echo_core::units::{Area, Quantity, Temperature, Time, Velocity};
use echo_light::integrator::extended::VolumeEmission;
use rayon::prelude::*;

use super::limb::towns;
use super::orbit::{Column, DROPS, Globe, nodes, placed_with, ramp, rough};
use super::{SEED, text};
use crate::gallery::{Light, View};
use crate::shapes::{V, v};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

/// Height of a layer of the storm, m.
const LAYER: f64 = 500.0;

/// Time (s) in which the collisions of graupel and ice build up the field of a flash, and the height (m) of
/// the strongest field. Fields of a tenth of the breakdown of clear air start flashes in clouds (Marshall et
/// al. 1995; unverified).
///
/// Terms: PH-09-024, PH-09-025
fn charging(cx: &Cx) -> Result<(f64, f64), String> {
    let p = |k: &str| cx.si(&format!("atmos.s09b.charge_{k}"));
    let floor = 4000.0;
    let layers = 14;
    let warmth = |i: usize| 299.0 - 6.5e-3 * (floor + LAYER * (i as f64 + 0.5));
    let law = ChargeTransferLaw::new(
        Temperature::new(p("reversal_temp")?),
        Temperature::new(10.0),
        Quantity::new(p("scale")?),
        Temperature::new(200.0),
        Temperature::new(290.0),
    )
    .map_err(text)?;
    let config = ChargeColumnConfig {
        cell_height: echo_core::units::Length::new(LAYER),
        area: Area::new(1.0),
        permittivity: Quantity::new(8.854_187_812_8e-12),
        collision_kernel: Quantity::new(p("kernel")?),
        graupel_fall_speed: Velocity::new(9.0),
        ice_fall_speed: Velocity::new(1.0),
        boundary: ColumnBoundary::Closed,
    };
    // Particles per cubic metre as in the laboratory page of the term (unverified).
    let many = 1.0e5;
    let mut column = ChargeColumn::new(
        config,
        law,
        (0..layers).map(|i| Temperature::new(warmth(i))).collect(),
        vec![Velocity::new(cx.get("updraft")); layers],
        vec![Quantity::new(many); layers],
        vec![Quantity::new(many); layers],
    )
    .map_err(text)?;
    for step in 1..=3600 {
        column.step(Time::new(1.0)).map_err(text)?;
        let fields = column.gauss_face_fields(Quantity::new(0.0)).map_err(text)?;
        for (i, e) in fields.iter().enumerate() {
            let h = floor + LAYER * i as f64;
            let least = breakdown_field(Quantity::new(3.0e6), (-h / 8.0e3).exp()).map_err(text)?;
            if e.value().abs() > 0.1 * least.value() {
                return Ok((f64::from(step), h));
            }
        }
    }
    Ok((f64::INFINITY, floor))
}

fn thunderstorm_flashes(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let rng = Rng::new(seed, 0xF1A5);
    let (pause, high) = charging(cx)?;
    let open = cx.get("exposure");
    // Cells of the storms: place (km) and size (km). They stand along a line and in a second group.
    let cells: Vec<[f64; 3]> = (0..34)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let t = u(0);
            let (x, z) = if i < 24 {
                (-190.0 + 360.0 * t, 30.0 - 90.0 * t + 34.0 * (u(1) - 0.5))
            } else {
                (90.0 + 110.0 * t, 95.0 + 60.0 * (u(1) - 0.5))
            };
            [x, z, 7.0 + 8.0 * u(2)]
        })
        .collect();
    let sky = |e: f64, s: f64| -> [Column; 2] {
        let (x, z) = (e / 1e3, s / 1e3);
        let n = |k: u64, l: f64, o: u32| rough(seed + k, v(x / l, 0.0, z / l), o, 0.64);
        let (bump, big) = (n(1, 16.0, 6), n(2, 80.0, 5));
        let (mut tower, mut shield) = (0.0f64, 0.0f64);
        for [a, b, r] in &cells {
            // The wind aloft blows the ice to the east.
            let d = (x - a).hypot(z - b);
            tower = tower.max(1.0 - ramp(0.35, 1.35, d / r + 0.55 * bump));
            let out = ((x - a - 0.9 * r) / 1.35).hypot(z - b);
            shield = shield.max(1.0 - ramp(1.2, 3.1, out / r + 0.5 * bump + 0.5 * big));
        }
        let low = ramp(0.1, 0.7, big + 0.6 * bump) * (1.0 - tower);
        [
            Column {
                base: 1200.0,
                top: 3000.0 + 10_600.0 * tower.powf(0.45) + 1300.0 * bump * tower,
                depth: 70.0 * tower + 5.0 * low,
            },
            Column {
                base: 10.8e3,
                top: 12.6e3 + 500.0 * bump,
                depth: 9.0 * shield * (1.0 + 0.9 * bump).max(0.1),
            },
        ]
    };
    let mut primitives = vec![globe.sea(6.0, [0.0; 3])?];
    primitives.extend(towns(&globe, seed + 3, cx.get("towns")));
    // Points of light: place on the globe, height, and the power that they send out, W.
    let mut balls: Vec<(V, f64, f64)> = Vec::new();
    // Flashes that begin while the shutter is open. Each cell has its own beat, which charging sets.
    for (i, [x, z, r]) in cells.iter().enumerate() {
        if !pause.is_finite() {
            break;
        }
        let u = |n: u32, k| rng.uniform_f64(1000 + i as u32, n, k);
        let beat = pause * (0.7 + 0.6 * u(0, 0));
        let first = ((cx.time - open) / beat - u(0, 1)).ceil() as i64;
        let last = (cx.time / beat - u(0, 1)).floor() as i64;
        for n in first..=last {
            let u = |k| u(1 + (n + 100_000) as u32, k);
            // A flash sends out some 10 MJ of light, nearly white (typical order; unverified). The channel
            // stands as a few points along its way through the cloud.
            let energy = 1e7 * (-(1.0 - u(0)).max(1e-6).ln());
            let parts = 5;
            let (mut a, mut b, mut h) = (
                1e3 * (x + 0.5 * r * (u(1) - 0.5)),
                1e3 * (z + 0.5 * r * (u(2) - 0.5)),
                high,
            );
            for k in 0..parts as u32 {
                let q = |j: u32| u(4 + 3 * k + j);
                balls.push((globe.point(a, b, h), h, energy / open / f64::from(parts)));
                a += 5200.0 * (q(0) - 0.5);
                b += 5200.0 * (q(1) - 0.5);
                h = (h + 1900.0 * q(2)).min(11.2e3);
            }
        }
    }
    // Light that is scattered many times spreads like heat. A cloud with the reduced scattering `σ′` around a
    // point source of the power `P` holds the fluence `3σ′P/4π (1/r − 1/r′)`, where `r′` is measured from the
    // mirror image of the source in a plane `0.71/σ′` above the top. Each metre sends `σ′/4π` of it to the eye
    // and dims what lies behind.
    let half = 270e3;
    let n = 540usize;
    let step = 2.0 * half / (n - 1) as f64;
    let columns: Vec<[Column; 2]> = (0..n * n)
        .into_par_iter()
        .map(|i| {
            let at = |k: usize| k as f64 * step - half;
            sky(at(i % n), at(i / n))
        })
        .collect();
    let low = globe.point(half, half, 0.0).y;
    let deep = 15.5e3;
    let span = (v(-half, low, -half), v(half, deep, half));
    let count = [360, ((deep - low) / 330.0) as usize, 360];
    let dense = |p: V| -> (f64, f64) {
        let (e, s, h) = globe.place(p);
        let k = |a: f64| (((a + half) / step).round().max(0.0) as usize).min(n - 1);
        let mut sum = 0.0;
        let mut top: f64 = 0.0;
        for c in &columns[k(s) * n + k(e)] {
            if c.depth > 0.0 {
                let inside = ramp(c.base - 200.0, c.base + 200.0, h)
                    * (1.0 - ramp(c.top - 250.0, c.top + 250.0, h));
                sum += (1.0 - DROPS) * c.depth / (c.top - c.base).max(300.0) * inside;
                top = top.max(c.top);
            }
        }
        (sum, top)
    };
    // Reduced scattering in the middle of a tower, 1/m.
    let usual = (1.0 - DROPS) * 70.0 / 12e3;
    let field = nodes(span, count, |p| dense(p).0)?;
    let shine = nodes(span, count, |p| {
        let (here, top) = dense(p);
        if here <= 0.0 {
            return 0.0;
        }
        let up = globe.place(p).2;
        let sum: f64 = balls
            .iter()
            .map(|(at, h, power)| {
                let d = *at - p;
                let r = d.dot(d).sqrt();
                if r > 60e3 {
                    return 0.0;
                }
                // Within one free path the light has not spread yet.
                let r = r.max(1.0 / usual);
                let across = (r * r - (up - h).powi(2)).max(0.0);
                let plane = top.max(*h) + 0.71 / usual;
                let far = (across + (2.0 * plane - h - up).powi(2)).sqrt();
                power * 3.0 * usual / (4.0 * PI) * (1.0 / r - 1.0 / far).max(0.0)
            })
            .sum();
        here * sum / (4.0 * PI)
    })?;
    // The light is spread over the 300 nm that are seen, more of it in the blue.
    let light = rgb::sampled(|l| (550e-9 / l.value()).powf(1.5) / 300e-9);
    let glow = VolumeEmission::Field(Arc::new(shine.0), light);
    let clouds = placed_with(field, 1.0, glow)?;
    Ok(Parts {
        primitives,
        volumes: vec![clouds],
        ..Parts::default()
    })
}

pub(super) const THUNDERSTORM_FLASHES: Phenomenon = Phenomenon {
    id: "thunderstorm_flashes",
    label: "軌道から見た夜の雷雲",
    group: Group::Air,
    terms: &["PH-09-024", "PH-09-025"],
    about: "高さ 420 km から見た夜の雷雲。霰と氷の粒がぶつかって電荷が分かれ、上下にたまる。その電場が放電を始める強さになるまでの時間を雲の柱で計算し、光る間隔にする。稲妻は雲の中にあり、散乱された光が拡散して雲が内側から光る（拡散の式）。1 枚はシャッターを開けていた間に始まった稲妻を全て写す。粒の数、1 回の光の量は代表値、雲の並びと光る順、街の明かりは乱数",
    inputs: &[
        input("updraft", "上昇流", "m/s", 6.0, 2.0, 8.0),
        input("exposure", "シャッターを開ける時間", "s", 10.0, 0.1, 60.0),
        input("towns", "街の明かり", "倍", 1.0, 0.0, 5.0),
        SEED,
    ],
    duration: Some(120.0),
    view: View::new([-60e3, 420e3, 560e3], [0.0, 0.0, 20e3], 34.0, Light::Void),
    build: thunderstorm_flashes,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The field grows no faster than if all charge were kept apart: `E ≤ K n² q H t/ε₀`.
    #[test]
    fn charging_takes_its_time() {
        let cx = Cx::new(
            crate::library::params(),
            THUNDERSTORM_FLASHES.inputs,
            &[],
            0.0,
        )
        .unwrap();
        let (t, h) = charging(&cx).unwrap();
        let rate = 1.0e-9 * 1.0e10 * 1.0e-12 * 14.0 * LAYER / 8.854e-12;
        let least = 0.1 * 3.0e6 * (-h / 8.0e3).exp() / rate;
        assert!(t >= least && t < 1000.0, "{t} {least} {h}");
        assert!((4000.0..11_000.0).contains(&h));
    }
}
