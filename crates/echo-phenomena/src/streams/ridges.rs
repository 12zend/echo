//! Wooded mountains one behind the other in humid morning air, with fog in the valleys.
//!
//! Terms: PH-08-023, PH-09-022, PH-09-023

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::local_winds::fog::extinction_from_lwc;
use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity};
use echo_light::geometry::{HerdCopy, Mesh};
use rayon::prelude::*;

use crate::fields::stretched;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Parts, flat, phases, rgb, stuff};

pub(super) const EYE: [f64; 3] = [0.0, 660.0, 0.0];

/// Chains across the view: distance, height of the crest, half width of the foot (m), and how much the crest
/// falls to the right over 1 km (m).
const CHAINS: [(f64, f64, f64, f64); 9] = [
    (820.0, 430.0, 430.0, 760.0),
    (1900.0, 330.0, 520.0, 60.0),
    (3000.0, 430.0, 600.0, -90.0),
    (4300.0, 520.0, 760.0, -70.0),
    (6100.0, 600.0, 1000.0, 50.0),
    (8600.0, 720.0, 1300.0, -35.0),
    (12_000.0, 880.0, 1700.0, 22.0),
    (16_500.0, 1080.0, 2300.0, -14.0),
    (23_000.0, 1300.0, 3400.0, 6.0),
];

/// Height of the bare ground, m.
fn ground(x: f64, z: f64) -> f64 {
    let far = -z;
    let mut top: f64 = 20.0;
    let mut soft = 0.0;
    for (k, &(at, crest, wide, fall)) in CHAINS.iter().enumerate() {
        let seed = 7100 + 10 * k as u64;
        let s = x / (1.6 * wide);
        let line = at + 0.45 * wide * noise(seed, v(s, 0.0, 0.0), 3);
        // Spurs run down from the crest and bend the valleys.
        let spur = noise(seed + 1, v(x / (0.75 * wide), 0.0, far / (2.2 * wide)), 4);
        let d = ((far - line) / wide).abs() * (1.0 + 0.55 * spur);
        let along = crest * (0.76 + 0.66 * noise(seed + 2, v(s * 2.1, 3.1, 0.0), 4))
            - fall * (x / 1000.0).clamp(-3.0, 3.0);
        let h = along.max(0.0) * (-(d * d) / (0.35 + d)).exp();
        soft += (h / 45.0).exp();
        top = top.max(h);
    }
    let h = 45.0 * soft.ln();
    let gully = noise(7001, v(x / 260.0, 0.0, z / 260.0), 5);
    top.max(h) + 0.10 * h.min(260.0) * gully
}

/// Growth of the light that dust and haze droplets scatter when the air gets humid, against dry air (40 %):
/// `((1 − h) / 0.6)^−γ`, `γ = 0.5` for continental air (form after Kasten 1969; the value is unverified).
pub(super) fn swelling(humidity: f64) -> f64 {
    ((1.0 - humidity) / 0.6).powf(-0.5).max(1.0)
}

/// Extinction (1/m) of fog with `water` kg/m³ in drops of the radius `radius` m.
pub(super) fn fog(water: f64, radius: f64) -> Result<f64, String> {
    extinction_from_lwc(
        Quantity::new(water),
        Length::new(radius),
        1000.0,
        Quantity::new(2.0),
    )
    .map(|e| e.value())
    .map_err(|e| format!("{e:?}"))
}

/// Crown of a broad-leaved tree of the height 1: `tufts` of leaves on a lumpy dome.
pub(super) fn crown(rng: &Rng, set: u32, tufts: u32) -> Surf {
    let small = (620.0 / f64::from(tufts)).sqrt();
    let u = |i: u32, k: u32| rng.uniform_f64(i, set, k);
    let mut s = Surf::default();
    let lobes: Vec<(V, f64)> = (0..9)
        .map(|i| {
            let a = 2.0 * PI * (f64::from(i) * 0.382 + 0.2 * u(i, 0));
            let r = 0.27 * u(i, 1).sqrt();
            let y = 0.42 + 0.40 * u(i, 2) * (1.0 - 1.6 * r);
            (v(r * a.cos(), y, r * a.sin()), 0.13 + 0.09 * u(i, 3))
        })
        .collect();
    for i in 0..tufts {
        let (c, r) = lobes[i as usize % lobes.len()];
        let w = |k| u(100 + i, k);
        let y = 1.0 - 1.75 * w(0);
        let a = 2.0 * PI * w(1);
        let q = (1.0 - y * y).max(0.0).sqrt();
        let n = v(q * a.cos(), y, q * a.sin());
        let p = c + n * (r * (0.8 + 0.3 * w(2)));
        let side = v(-a.sin(), 0.3 * (w(3) - 0.5), a.cos());
        let up = n.cross(side) * 0.6 + n * (0.8 * (w(4) - 0.5));
        let size = small * (0.030 + 0.030 * w(5));
        let k = s.v.len() as u32;
        s.v.extend([
            p - side * size,
            p + up * size,
            p + side * size,
            p - up * size,
        ]);
        s.push(k, k + 2, k + 1);
        s.push(k, k + 3, k + 2);
    }
    s
}

/// Fir of the height 1: whorls of drooping boughs.
pub(super) fn fir(rng: &Rng, set: u32) -> Surf {
    let mut s = Surf::default();
    let mut n = 0;
    let slim = 0.13 + 0.05 * rng.uniform_f64(9999, set, 0);
    for l in 0..20 {
        let q = f64::from(l) / 20.0;
        let count = (11.0 - 6.0 * q) as u32;
        for b in 0..count {
            n += 1;
            let u = |k| rng.uniform_f64(n, set, k);
            let a = 2.0 * PI * (f64::from(b) + u(0)) / f64::from(count) + 2.4 * f64::from(l);
            let long = (slim * (1.0 - q).powf(0.85) + 0.012) * (0.6 + 0.6 * u(1));
            let (sin, cos) = a.sin_cos();
            let (out, side) = (v(cos, 0.0, sin), v(-sin, 0.0, cos));
            let root = v(0.0, 0.08 + 0.92 * q + 0.03 * u(2), 0.0);
            let tip = root + out * long - v(0.0, 0.45 * long, 0.0);
            let mid = root + out * (0.6 * long) - v(0.0, 0.12 * long, 0.0);
            let wide = side * (0.34 * long);
            let k = s.v.len() as u32;
            s.v.extend([
                root,
                mid + wide - v(0.0, 0.1 * long, 0.0),
                tip,
                mid - wide - v(0.0, 0.1 * long, 0.0),
                mid,
            ]);
            for t in [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]] {
                s.push(k + t[0], k + t[1], k + t[2]);
            }
        }
    }
    s
}

pub(super) fn misty_ranges(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(7200, 0x0923);
    let mut out = Vec::new();
    // Land: cells grow with the distance.
    let (nu, nw) = (900, 700);
    let mut land = Surf::grid(nu, nw, false, |a, b| {
        let far = 150.0 * (200.0f64).powf(b);
        v((a - 0.5) * 1.3 * (far + 300.0), 0.0, -far)
    });
    // Farther than the single trees reach, the woods are lumps of the size of the crowns or the cells.
    let single = 4200.0;
    land.v.par_iter_mut().for_each(|p| {
        let far = -p.z;
        let lump = (0.0021 * far).max(13.0);
        let q = v(p.x / lump, 0.0, p.z / lump);
        let woods = ((far - 0.8 * single) / (0.2 * single)).clamp(0.0, 1.0);
        p.y = ground(p.x, p.z) + woods * (9.0 + 8.0 * noise(7300, q, 2));
    });
    out.push(land.round(stuff::leaf(
        &[
            [0.020, 0.040, 0.016],
            [0.034, 0.062, 0.022],
            [0.058, 0.085, 0.030],
        ],
        7310,
    )?)?);
    // Trees by chance on a jittered lattice; firs like the heights and the crests.
    let pitch = 8.5;
    let rows = ((single - 200.0) / pitch) as u32;
    let sown: Vec<(bool, HerdCopy)> = (0..rows)
        .into_par_iter()
        .flat_map_iter(|j| {
            let far = 200.0 + pitch * f64::from(j);
            let half = 0.36 * far + 60.0;
            let n = (2.0 * half / pitch) as u32;
            let rng = &rng;
            (0..n).filter_map(move |i| {
                let u = |k| rng.uniform_f64(i, 1000 + j, k);
                let x = -half + pitch * (f64::from(i) + u(0));
                let z = -far - pitch * u(1);
                // The slopes that look away are hidden.
                let y = ground(x, z);
                let away = ground(x, z - 12.0) - ground(x, z + 12.0);
                if away < -9.0 {
                    return None;
                }
                let high = noise(7320, v(x / 160.0, 0.0, z / 160.0), 3);
                let is_fir = u(2) < 0.22 + 0.9 * high + (y - 230.0) / 700.0;
                let size = if is_fir {
                    13.0 + 11.0 * u(3) * u(4)
                } else {
                    11.0 + 7.0 * u(3)
                };
                Some((
                    is_fir,
                    HerdCopy {
                        mesh: (u(5) * 5.0) as u32,
                        rotation: upright(
                            v(0.08 * (u(6) - 0.5), 1.0, 0.08 * (u(7) - 0.5)),
                            2.0 * PI * u(8),
                        ),
                        scale: size,
                        position: v(x, y - 0.5, z),
                    },
                ))
            })
        })
        .collect();
    let kinds = |f: &dyn Fn(u32) -> Surf| -> Result<Vec<Arc<Mesh>>, String> {
        (0..5).map(|k| shared(f(k), false)).collect()
    };
    let pick = |want: bool| -> Vec<HerdCopy> {
        sown.iter().filter(|c| c.0 == want).map(|c| c.1).collect()
    };
    out.push(herd(
        kinds(&|k| fir(&rng, 60 + k))?,
        pick(true),
        stuff::leaf(
            &[
                [0.014, 0.032, 0.013],
                [0.024, 0.052, 0.018],
                [0.042, 0.078, 0.026],
            ],
            7330,
        )?,
    ));
    out.push(herd(
        kinds(&|k| crown(&rng, 80 + k, 620))?,
        pick(false),
        stuff::leaf(
            &[
                [0.030, 0.068, 0.016],
                [0.055, 0.110, 0.022],
                [0.095, 0.150, 0.032],
                [0.190, 0.130, 0.035],
            ],
            7340,
        )?,
    ));

    // Fog of the clear night: it lies in the valleys up to the height where the air is dry again.
    let radius = 1e-6 * cx.get("drops");
    let thick = fog(1e-3 * cx.get("water"), radius)?;
    let top = cx.get("top");
    let drift = 1.2 * cx.time;
    let lid = move |x: f64, z: f64| {
        let q = v((x - drift) / 900.0, 0.0, z / 1300.0);
        top + 75.0 * noise(7400, q, 4)
    };
    let (lo, hi) = (v(-7500.0, 0.0, -24_000.0), v(7500.0, top + 150.0, -330.0));
    let lake = stretched(
        (lo, hi),
        [240, 64, 420],
        |p| {
            let q = v((p.x - drift) / 190.0, p.y / 60.0, p.z / 260.0);
            let wisps = noise(7410, q, 4);
            let under = (lid(p.x, p.z) + 38.0 * wisps - p.y) / 34.0;
            let t = under.clamp(0.0, 1.0);
            // Thin banks lie on the lower slopes above it.
            let bank = (0.9 * noise(7420, v(p.x / 420.0, p.y / 45.0, p.z / 420.0), 3) - 0.22)
                .max(0.0)
                * (1.0 - ((p.y - lid(p.x, p.z)) / 90.0).clamp(0.0, 1.0));
            t * t * (3.0 - 2.0 * t) * (0.8 + 0.3 * wisps) + 0.25 * bank
        },
        flat(0.0),
        flat(thick),
        phases::drops(radius, 0.3)?,
    )?;
    // Humid haze thins out upwards over 500 m; its droplets are smaller than the waves of light, so they
    // scatter blue more (Ångström exponent 1.3, asymmetry 0.65; typical values, unverified).
    let dry = 1e-6 * cx.get("dust");
    let haze = dry * swelling(0.01 * cx.get("humidity"));
    let (a, b) = (v(-9000.0, 0.0, -26_000.0), v(9000.0, 1500.0, 400.0));
    let veil = stretched(
        (a, b),
        [8, 60, 8],
        |p| (-p.y / 500.0).exp(),
        flat(0.0),
        rgb::sampled(move |l| haze * (550e-9 / l.value()).powf(1.3)),
        phases::hg(0.65)?,
    )?;
    Ok(Parts {
        primitives: out,
        volumes: vec![lake, veil],
        ..Parts::default()
    })
}
