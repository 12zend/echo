//! People as simple figures: breath in the cold, a sneeze, a walk.
//!
//! Terms: PH-15-013, PH-05-020, PH-15-026, PH-15-006, PH-15-007

use std::f64::consts::PI;

use echo_body::circulation::{tidal_volume_wave, water_vapor_pressure_kpa};
use echo_body::musculoskeletal::two_link_fk;
use echo_core::rng::Rng;
use echo_core::units::{Length, Time, Volume};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::{Material, Primitive};

use super::tools::{
    SEED, Skin, ball, bell, blend, carve, egg, iso, mix, projected, rod, skin_ground, smooth,
};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

const MELANIN: crate::Input = input(
    "melanin",
    "肌の色（メラニン、淡い肌を 1）",
    "1",
    1.4,
    0.2,
    8.0,
);

/// Head that looks along +x with its middle at the origin: depth inside (m). `open` parts the lips and lowers
/// the jaw (m).
fn head(p: V, open: f64) -> f64 {
    let q = v(p.x, p.y, p.z.abs());
    let jaw = -0.8 * open;
    let mut d = egg(q, v(-0.012, 0.030, 0.0), v(0.097, 0.088, 0.076));
    d = blend(
        d,
        egg(q, v(0.030, -0.030, 0.0), v(0.056, 0.072, 0.057)),
        0.03,
    );
    // Lower jaw and chin.
    let chin = v(0.060, -0.094 + jaw, 0.0);
    d = blend(
        d,
        rod(
            q,
            v(-0.004, -0.052, 0.050),
            chin + v(0.0, 0.0, 0.012),
            0.017,
            0.016,
        ),
        0.022,
    );
    d = blend(d, rod(q, v(0.045, -0.045, 0.0), chin, 0.030, 0.019), 0.018);
    d = blend(
        d,
        rod(
            q,
            v(-0.022, -0.055, 0.0),
            v(-0.040, -0.24, 0.0),
            0.054,
            0.060,
        ),
        0.02,
    );
    // Brow, cheeks, sockets, closed lids.
    d = blend(
        d,
        rod(
            q,
            v(0.079, 0.020, 0.008),
            v(0.064, 0.022, 0.042),
            0.009,
            0.008,
        ),
        0.018,
    );
    d = blend(
        d,
        egg(q, v(0.058, -0.026, 0.036), v(0.018, 0.016, 0.018)),
        0.02,
    );
    d = carve(
        d,
        egg(q, v(0.090, 0.001, 0.031), v(0.014, 0.010, 0.015)),
        0.014,
    );
    d = blend(
        d,
        egg(q, v(0.0665, 0.000, 0.031), v(0.0125, 0.0115, 0.0135)),
        0.003,
    );
    let lid = q.y + 0.0045 - 0.09 * (q.z - 0.031).abs();
    d -= 0.0012 * bell(lid, 0.0, 0.0011) * bell(q.z, 0.031, 0.012) * smooth(0.06, 0.07, q.x);
    // Nose.
    d = blend(
        d,
        rod(
            q,
            v(0.079, 0.008, 0.0),
            v(0.101, -0.026, 0.0),
            0.0062,
            0.0088,
        ),
        0.008,
    );
    d = blend(
        d,
        egg(q, v(0.091, -0.030, 0.0095), v(0.0095, 0.0065, 0.0058)),
        0.004,
    );
    d = carve(
        d,
        egg(q, v(0.095, -0.037, 0.0062), v(0.0055, 0.004, 0.0030)),
        0.002,
    );
    // Lips.
    let up = rod(
        q,
        v(0.0865, -0.0535 + 0.2 * open, 0.0),
        v(0.074, -0.0585, 0.021),
        0.0068,
        0.0030,
    );
    let low = rod(
        q,
        v(0.0835, -0.0655 + jaw, 0.0),
        v(0.073, -0.0610 + 0.5 * jaw, 0.020),
        0.0074,
        0.0030,
    );
    d = blend(d, up, 0.007);
    d = blend(d, low, 0.007);
    let middle = -0.0595 + 0.5 * (0.2 * open + jaw) - 6.0 * q.z * q.z;
    if open > 0.002 {
        d = carve(
            d,
            egg(
                q,
                v(0.085, -0.0595 + 0.5 * (0.2 * open + jaw), 0.0),
                v(0.030, 0.55 * open, 0.017),
            ),
            0.003,
        );
    } else {
        d -= 0.0032
            * bell(q.y, middle, 0.0013)
            * smooth(0.024, 0.018, q.z)
            * smooth(0.06, 0.07, q.x);
    }
    d -= 0.0016 * bell(q.z, 0.0, 0.003) * bell(q.y, -0.044, 0.005) * smooth(0.07, 0.08, q.x);
    // Ear.
    let e = egg(q, v(-0.010, -0.004, 0.077), v(0.017, 0.030, 0.010));
    let e = carve(
        e,
        egg(q, v(-0.006, -0.003, 0.086), v(0.010, 0.020, 0.009)),
        0.004,
    );
    blend(d, e, 0.006)
}

/// Skin of the head in place at `c`.
fn face(c: V, open: f64, melanin: f64, h: f64, seed: u64) -> Result<Primitive, String> {
    let (lo, hi) = (v(-0.125, -0.21, -0.10), v(0.125, 0.135, 0.10));
    let mut s = iso(lo, hi, h, |p| head(p, open));
    s.map(|p| p + c);
    let skin = Skin::new();
    projected(
        s,
        (lo + c, hi + c),
        [900, 1240],
        move |x, y| {
            let (x, y) = (x - c.x, y - c.y);
            let p = v(x, y, 0.0);
            let n = noise(seed + 1, p * 60.0, 4);
            let warm = bell(x, 0.106, 0.018) * bell(y, -0.026, 0.014)
                + 0.7 * bell(x, 0.050, 0.025) * bell(y, -0.030, 0.022)
                + 0.8 * bell(x, -0.010, 0.02) * bell(y, -0.004, 0.03);
            let lip = bell(y, -0.0600 - 0.4 * open, 0.0085 + 0.5 * open) * smooth(0.070, 0.078, x);
            let c = skin.at(
                melanin * (1.0 + 0.25 * n),
                0.018 * (1.0 + 0.5 * n) + 0.050 * warm + 0.075 * lip,
                0.007 + 0.012 * lip,
            );
            // Brow and lashes as fine dark hair.
            let brow = bell(y, 0.0235 - 0.15 * (0.066 - x).abs(), 0.0036)
                * smooth(0.044, 0.056, x)
                * smooth(0.0905, 0.083, x)
                * (0.75 + 0.5 * noise(seed + 2, v(x * 900.0, y * 300.0, 0.0), 2));
            let lash = bell(y, -0.0050, 0.0010) * smooth(0.060, 0.066, x) * smooth(0.084, 0.080, x);
            mix(
                c,
                [0.035, 0.020, 0.012],
                (0.85 * brow + 0.8 * lash).clamp(0.0, 0.9),
            )
        },
        skin_ground(0.30, 0.8, 1950).made()?,
    )
}

/// Coat with a high collar around the neck of a head at `c`.
fn coat(c: V, h: f64, seed: u64) -> Surf {
    let (lo, hi) = (v(-0.19, -0.46, -0.27), v(0.17, -0.085, 0.27));
    let mut s = iso(lo, hi, h, |p| {
        let q = v(p.x, p.y, p.z.abs());
        let neck = v(-0.036, -0.13, 0.0);
        // Folded scarf: two rings about the neck.
        let ring = |y: f64, big: f64, r: f64| {
            let a = ((q.x - neck.x).hypot(q.z * 1.05) - big)
                .hypot((q.y - y - 0.25 * (neck.x - q.x)) * 0.8);
            r - a
        };
        let mut d = blend(
            ring(-0.128, 0.064, 0.024),
            ring(-0.165, 0.074, 0.027),
            0.006,
        );
        d = blend(
            d,
            rod(
                q,
                v(-0.045, -0.235, 0.03),
                v(-0.050, -0.285, 0.165),
                0.066,
                0.062,
            ),
            0.03,
        );
        d = blend(
            d,
            rod(
                q,
                v(-0.040, -0.25, 0.05),
                v(-0.030, -0.60, 0.07),
                0.100,
                0.115,
            ),
            0.05,
        );
        d = blend(
            d,
            rod(
                q,
                v(-0.050, -0.30, 0.18),
                v(-0.035, -0.60, 0.215),
                0.062,
                0.055,
            ),
            0.02,
        );
        d + 0.0030
            * noise(
                seed,
                v(p.x * 26.0, p.y * 34.0 + 0.4 * p.z * 30.0, p.z * 26.0),
                3,
            )
    });
    s.map(|p| p + c);
    s
}

// ---------------------------------------------------------------- breath

/// Row of dark firs behind the figure.
fn firs(seed: u64) -> Result<Primitive, String> {
    let mut meshes = Vec::new();
    for k in 0..3u64 {
        let rng = Rng::new(seed + k, 0xF14);
        let mut s = Surf::default();
        for i in 0..2600u32 {
            let u = |c| rng.uniform_f64(i, 0, c);
            // Boughs in whorls, shorter towards the top, hanging at the ends.
            let t = ((u(0).powf(1.25) * 26.0).floor() + 0.25 * u(1)) / 26.0;
            let a = 2.0 * PI * u(2);
            let (sn, cs) = a.sin_cos();
            let (d, e) = (v(cs, 0.0, sn), v(-sn, 0.0, cs));
            let long = 0.24 * (1.0 - t).powf(0.85) * (0.65 + 0.5 * u(3)) + 0.012;
            let from = long * 0.75 * u(4);
            let own = (0.35 + 0.65 * (1.0 - from / long)) * long * 0.55;
            let foot = v(0.0, 0.06 + 0.92 * t, 0.0) + d * from + v(0.0, -0.35 * from, 0.0);
            let skew = 1.4 * (u(5) - 0.5);
            s.add(Surf::grid(2, 4, false, |x, w| {
                let x = 2.0 * x - 1.0;
                foot + (d + e * skew) * (own * w)
                    + e * (x * 0.011 * (1.0 - w * w).max(0.05))
                    + v(0.0, -own * (0.25 * w + 0.5 * w * w) - 0.006 * x.abs(), 0.0)
            }));
        }
        meshes.push(shared(s, true)?);
    }
    let rng = Rng::new(seed, 0xF15);
    let copies = (0..230u32)
        .map(|i| {
            let u = |c| rng.uniform_f64(i, 0, c);
            HerdCopy {
                mesh: i % 3,
                rotation: upright(v(0.0, 1.0, 0.0), 2.0 * PI * u(0)),
                scale: 4.5 + 3.0 * u(1),
                position: v(34.0 * (u(2) - 0.5), -0.2, -11.0 - 16.0 * u(3)),
            }
        })
        .collect();
    Ok(herd(
        meshes,
        copies,
        stuff::leaf(
            &[
                [0.012, 0.030, 0.014],
                [0.022, 0.050, 0.020],
                [0.040, 0.075, 0.030],
            ],
            1967,
        )?,
    ))
}

/// Fog (kg of water per m³ of air) in a mixture of the share `f` of breath (34 °C, saturated) with air at
/// `air` °C and the relative humidity `rh`: what the mixture holds beyond saturation.
///
/// Terms: PH-05-020
fn fog(f: f64, air: f64, rh: f64) -> f64 {
    let e = |t: f64| water_vapor_pressure_kpa(t).unwrap_or(0.0) * 1e3;
    let t = air + f * (34.0 - air);
    let vapour = f * e(34.0) + (1.0 - f) * rh * e(air);
    // Condensation warms the mixture: a few steps towards the balance.
    let (mut warm, mut water) = (t, 0.0);
    for _ in 0..12 {
        let hold = e(warm);
        let left = (vapour - hold).max(0.0) / (461.5 * (273.15 + warm));
        water += 0.4 * (left - water);
        warm = t + water * 2.5e6 / (1.29 * 1005.0);
    }
    water
}

/// Way (m) of a parcel `age` seconds after it left the nose with `u0` through an opening of the width `d`: the
/// axis speed of a round jet falls as `u0 / (1 + x / 6 d)`.
fn way(u0: f64, d: f64, age: f64) -> f64 {
    let a = 6.0 * d;
    a * ((1.0 + 2.0 * u0 * age / a).sqrt() - 1.0)
}

fn breath_in_cold(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let c = v(0.0, 1.60, 0.0);
    let (air, rh) = (cx.get("air"), 0.01 * cx.get("humidity"));
    let rate = cx.get("rate");
    let tidal = Volume::new(cx.get("tidal") * 1e-6);
    let volume = |t: f64| -> f64 {
        tidal_volume_wave(tidal, rate, Time::new(t.max(0.0))).map_or(0.0, |v| v.value())
    };
    let d = 0.016;
    let area = PI * 0.25 * d * d;
    // Parcels of the last seconds [way, share of breath, rise].
    let step = 0.04;
    let mut parcels: Vec<[f64; 3]> = Vec::new();
    for i in 0..110 {
        let age = (f64::from(i) + 0.5) * step;
        let t = cx.time - age;
        if t < step {
            break;
        }
        let flow = (volume(t - 0.5 * step) - volume(t + 0.5 * step)) / step;
        if flow <= 0.0 {
            continue;
        }
        let u0 = flow / area;
        let x = way(u0, d, age);
        // Warm breath is light. The lift of a parcel stays while its mass grows as 1 / share.
        let light = 9.81 * (34.0 - air) / (273.15 + air);
        let share = |x: f64| (5.0 * d / x.max(1e-6)).min(1.0);
        let m = 40;
        let dt = age / f64::from(m);
        let rise: f64 = (0..m)
            .map(|j| {
                let t = (f64::from(j) + 0.5) * dt;
                light * share(way(u0, d, t)) * t * dt
            })
            .sum();
        parcels.push([x, share(x), rise]);
    }
    let from = c + v(0.093, -0.056, 0.0);
    let dir = v(0.93, -0.30, 0.10).normalized();
    let wind = cx.get("wind");
    let lo = c + v(0.07, -0.30, -0.20);
    let hi = c + v(0.62, 0.22, 0.24);
    let field = tabulate(lo, hi, 190, |p| {
        // Eddies grow with the distance from the mouth.
        let far = (p - from).norm();
        let k = 0.30 * far;
        let drift = v(0.25 * cx.time, -0.12 * cx.time, 0.0);
        let q = p * 17.0 - drift * 6.0;
        let warp = v(
            noise(seed + 1, q, 4),
            noise(seed + 2, q, 4),
            noise(seed + 3, q, 4),
        ) * k;
        let w = p + warp;
        let mut f = 0.0f64;
        for &[x, share, rise] in &parcels {
            let at = from + dir * x + v(wind * rise * 2.0, rise, 0.0);
            let b = 0.5 * d + 0.15 * x;
            let r2 = (w - at).dot(w - at) / (b * b);
            if r2 < 6.0 {
                f = f.max(share * (-r2).exp());
            }
        }
        if f < 0.004 { 0.0 } else { fog(f, air, rh) }
    })?;
    // Drops of 2 µm: extinction 3 / (2 ρ r) for each kg of water.
    let reach = 1.5 / (1000.0 * 2.0e-6);
    let mist = cloud(field, flat(0.0), flat(reach), phases::drops(2.0e-6, 0.3)?)?;
    let cap = |p: V| {
        let q = p - v(-0.014, 0.034, 0.0);
        let shell = egg(p, v(-0.014, 0.036, 0.0), v(0.106, 0.103, 0.087));
        // Edge above the brow and over the ears; it is folded up there.
        let edge = q.y + 0.012 - 0.16 * q.x;
        let fold = blend(
            shell - 0.002,
            0.0055 - (shell - 0.0).abs().max((edge - 0.020).abs() - 0.017),
            0.004,
        );
        let ribs = 0.0012 * (q.z.atan2(q.x) * 64.0).sin() * smooth(0.10, 0.06, q.y);
        fold.min(edge) + ribs * smooth(0.0, 0.004, edge)
    };
    let mut hat = iso(v(-0.14, -0.02, -0.115), v(0.125, 0.155, 0.115), 0.0013, cap);
    hat.map(|p| p + c);
    let mut parts: Parts = vec![
        face(c, 0.0, cx.get("melanin"), 0.0012, seed)?,
        hat.round(stuff::fleece([0.42, 0.075, 0.055], 1961)?)?,
        coat(c, 0.0026, seed + 5).round(stuff::fleece([0.10, 0.13, 0.17], 1963)?)?,
        Surf::heights((40.0, 40.0), (300, 300), |x, z| {
            0.10 * noise(seed + 9, v(x, 0.0, z) * 0.35, 4) - 0.1
        })
        .round(stuff::snow(1965)?)?,
        firs(seed)?,
    ]
    .into();
    parts.volumes.push(mist);
    Ok(parts)
}

pub(super) const BREATH_IN_COLD: Phenomenon = Phenomenon {
    id: "breath_in_cold",
    label: "寒い日の白い息",
    group: Group::Life,
    terms: &["PH-15-013", "PH-05-020"],
    about: "吐いた息（34 °C、湿度 100%）が冷たい空気と混ざると、飽和を超えた水が 2 µm の霧になって光を散らす。吐く量は呼吸の波から、進み方と薄まり方は丸い噴流の式から、霧の量は混ざった空気の温度と水蒸気の収支から計算する。昇る速さは暖かい息の浮力から求める。渦の形は乱数で動かしたもので、流れは解かない。暖かい日や乾いた日には見えない。霧の粒の大きさ、口の広さは代表値（未照合）。人は簡単な形",
    inputs: &[
        input("air", "気温", "°C", -8.0, -30.0, 30.0),
        input("humidity", "湿度", "%", 80.0, 0.0, 100.0),
        input("rate", "呼吸の回数", "1/分", 15.0, 6.0, 40.0),
        input("tidal", "一回の量", "mL", 900.0, 200.0, 3000.0),
        input("wind", "向かう風に流される量", "1", 0.6, -2.0, 2.0),
        MELANIN,
        SEED,
    ],
    duration: Some(8.0),
    view: View::new(
        [0.42, 1.60, 1.25],
        [0.165, 1.565, 0.0],
        25.0,
        Light::Bare(36.0, 300.0),
    ),
    build: breath_in_cold,
};

// ---------------------------------------------------------------- sneeze

/// Place and speed of a drop of the radius `a` (m) that leaves the mouth with `u0` along `dir`, after `t`
/// seconds, in a jet of air and under its weight; drag after Schiller and Naumann.
///
/// Terms: PH-15-026
fn thrown(a: f64, u0: f64, dir: V, t: f64) -> (V, V) {
    let (rho, air, mu) = (1000.0, 1.2, 1.81e-5);
    let mass = 4.0 / 3.0 * PI * a.powi(3) * rho;
    let n = 160;
    let dt = t / f64::from(n);
    let (mut p, mut u) = (v(0.0, 0.0, 0.0), dir * u0);
    for _ in 0..n {
        // Air of the jet along +x, slower with the distance, narrow about its axis.
        let x = p.x.max(0.0);
        let b = 0.01 + 0.11 * x;
        let jet = u0 / (1.0 + x / 0.12) * (-(p.y * p.y + p.z * p.z) / (b * b)).exp();
        let w = v(jet, 0.0, 0.0) - u;
        let re = 2.0 * a * air * w.norm() / mu;
        let k = 6.0 * PI * mu * a * (1.0 + 0.15 * re.powf(0.687)) / mass;
        // Implicit in the drag: small drops follow the air at once.
        let g = v(0.0, -9.81, 0.0);
        u = (u + (v(jet, 0.0, 0.0) * k + g) * dt) * (1.0 / (1.0 + k * dt));
        p = p + u * dt;
    }
    (p, u)
}

fn sneeze(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5EE);
    let c = v(0.0, 1.60, 0.0);
    let speed = cx.si("body.face_voice.cough_speed")? * cx.get("force");
    let blow = 0.15;
    // The mouth opens before the blast and shuts slowly after it.
    let open = 0.016 * (0.35 + 0.65 * smooth(0.45, 0.10, cx.time));
    let from = c + v(0.088, -0.0655, 0.0);
    // Drops: most are fine, the volume is in the large ones (spread of a log-normal law, unverified).
    let (mut fine, mut coarse) = (Surf::default(), Surf::default());
    let flash = 1.0e-6 * cx.get("flash");
    for i in 0..cx.count("drops") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let born = blow * u(0);
        let age = cx.time - born;
        if age <= 0.0 {
            continue;
        }
        let gauss = (-2.0 * (1.0 - u(1)).ln()).sqrt() * (2.0 * PI * u(2)).cos();
        let a = 0.5 * (70e-6 * (0.75 * gauss).exp()).clamp(12e-6, 1.1e-3);
        let puff = (PI * (born / blow).powf(0.7)).sin().max(0.15);
        let (yaw, pitch) = (0.26 * (u(3) + u(4) - 1.0), 0.24 * (u(5) + u(6) - 1.0));
        let dir = v(1.0, pitch, yaw).normalized();
        let (p, w) = thrown(a, speed * puff * (0.75 + 0.5 * u(7)), dir, age);
        // The jet leans down by 12 degrees and eddies stir it.
        let far = p.x.max(0.0);
        let stir = |n: u64| noise(seed + n, p * 14.0 + v(0.0, 0.0, 3.0 * age), 3) * 0.16 * far;
        let q = v(p.x + stir(1), p.y + stir(2), p.z + stir(3));
        let q = v(q.x * 0.978 + q.y * 0.208, q.y * 0.978 - q.x * 0.208, q.z);
        let at = from + q;
        if at.y < 0.9 || at.x > 1.6 {
            continue;
        }
        // During the flash the drop moves on: a short streak.
        let long = (w.norm() * flash).max(1e-9);
        let along = if w.norm() > 0.0 {
            w.normalized()
        } else {
            v(1.0, 0.0, 0.0)
        };
        let e = crate::shapes::perpendicular(along);
        let f = along.cross(e);
        let n = if a > 1e-4 { 7 } else { 4 };
        let mut s = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), n);
        s.map(|p| at + (e * p.x + f * p.z) * a + along * (p.y * (a + 0.5 * long)));
        if a > 1e-4 { &mut coarse } else { &mut fine }.add(s);
    }
    // Mist of the finest drops in the jet.
    let front = way(speed, 0.02, cx.time);
    let tail = way(speed, 0.02, (cx.time - blow).max(0.0));
    let lo = from + v(0.0, -0.42, -0.24);
    let hi = from + v(0.95, 0.16, 0.24);
    let mist = tabulate(lo, hi, 170, |p| {
        let p = p - from;
        let q = v(p.x * 0.978 - p.y * 0.208, p.y * 0.978 + p.x * 0.208, p.z);
        if q.x <= 0.0 {
            return 0.0;
        }
        let k = 0.17 * q.x;
        let s = q * 15.0 - v(18.0 * cx.time, 0.0, 0.0);
        let w = q + v(
            noise(seed + 5, s, 4),
            noise(seed + 6, s, 4),
            noise(seed + 7, s, 4),
        ) * k;
        let b = 0.009 + 0.12 * w.x.max(0.0);
        let body =
            smooth(front * 1.05, front * 0.85, w.x) * smooth(tail * 0.6, tail * 0.95 + 1e-3, w.x);
        // Spread over the section of the jet.
        body * (0.012 / b).powi(2) * (-(w.y * w.y + w.z * w.z) / (b * b)).exp()
    })?;
    let mist = cloud(mist, flat(0.0), flat(55.0), phases::drops(3.0e-6, 0.3)?)?;
    // Short hair: a cap of the head, a little thicker, with streaks.
    let mut mop = iso(
        v(-0.135, -0.09, -0.105),
        v(0.10, 0.145, 0.105),
        0.0014,
        |p| {
            let q = v(p.x, p.y, p.z.abs());
            let line = q.y - 0.060
                + 0.9 * (0.035 - q.x).clamp(0.0, 0.10)
                + 3.0 * (q.x - 0.045).max(0.0) * 0.4;
            let streak = noise(seed + 8, v(p.x * 60.0, p.y * 60.0, p.z * 420.0), 3);
            let body = egg(q, v(-0.014, 0.034, 0.0), v(0.106, 0.099, 0.084)) + 0.0032 * streak;
            body.min(0.6 * (line + 0.010 * streak))
        },
    );
    mop.map(|p| p + c);
    let hair = stuff::glaze([0.050, 0.028, 0.016], 0.34, 1971)?;
    let black = Surf::block(v(-4.0, 0.0, -3.02), v(5.0, 4.5, -3.0), 0.001);
    // Lamp behind and to the side, out of the picture, and a weak one at the front.
    let lamp = |at: V, look: V, size: f64, power: f64| -> Result<Primitive, String> {
        let n = (look - at).normalized();
        let e = crate::shapes::perpendicular(n);
        let f = n.cross(e);
        let s = Surf::grid(1, 1, false, |a, b| {
            at + e * (size * (a - 0.5)) + f * (size * (b - 0.5))
        });
        let light = rgb::sampled(move |l| power * 1.6e8 * rgb::d65(l) / 100.0);
        Ok(Primitive::new(
            s.mesh(false)?,
            Material::lambertian(flat(0.0)).with_emission_spectrum(light),
        ))
    };
    let aim = c + v(0.35, -0.10, 0.0);
    let mut parts: Parts = vec![
        face(c, open, cx.get("melanin"), 0.0012, seed)?,
        mop.round(hair)?,
        coat(c, 0.0026, seed + 5).round(stuff::upholstery([0.20, 0.24, 0.30], 1973)?)?,
        black.with(stuff::velvet([0.018, 0.019, 0.022], 1975)?)?,
        lamp(c + v(1.15, 0.75, -0.95), aim, 0.45, 9.0)?,
        lamp(c + v(-0.10, 1.15, -0.85), aim, 0.45, 5.0)?,
        lamp(c + v(0.9, 0.5, 1.9), aim, 0.9, 2.2)?,
    ]
    .into();
    for (s, tone) in [(fine, 0.85), (coarse, 0.85)] {
        if !s.t.is_empty() {
            parts
                .primitives
                .push(s.round(crate::surfaces::matte([tone; 3]))?);
        }
    }
    parts.volumes.push(mist);
    Ok(parts)
}

pub(super) const SNEEZE: Phenomenon = Phenomenon {
    id: "sneeze",
    label: "くしゃみのしぶき（閃光の写真）",
    group: Group::Life,
    terms: &["PH-15-026"],
    about: "黒い幕の前のくしゃみを、後ろからの閃光で止めた写真。0.15 秒の強い息が口から噴流になって広がり、しぶきは一粒ずつ空気の抵抗と重さで飛ぶ。大きな粒は先へ飛んで落ち、細かい粒は遅くなった息に漂う。閃光の間に進んだ分だけ短い線になる。粒は白い玉で代え、霧の濃さと閃光の強さは写真に近づけて決めた値、渦は乱数、粒の大きさの分布と速さは代表値（未照合）。蒸発は入れない。人は簡単な形",
    inputs: &[
        input("force", "息の強さ（せきの速さの倍率）", "1", 1.6, 0.3, 4.0),
        input("drops", "粒の数", "1", 5200.0, 0.0, 12_000.0),
        input("flash", "閃光の長さ", "µs", 500.0, 1.0, 5000.0),
        MELANIN,
        SEED,
    ],
    duration: Some(0.34),
    view: View::new([0.42, 1.60, 1.50], [0.265, 1.53, 0.0], 25.0, Light::Void),
    build: sneeze,
};

// ---------------------------------------------------------------- walk

/// Angles (rad) of the hip (forward) and the knee (bent back) at the phase `p` of the step cycle, which begins
/// when the heel lands. Smooth curves through the usual turning points of gait charts (hip +30° … −10°, knee
/// 5° / 18° / 5° / 60°; unverified).
///
/// Terms: PH-15-006
fn joints(p: f64) -> (f64, f64) {
    let p = p.rem_euclid(1.0);
    let ring = |m: f64, w: f64| {
        let d = (p - m).rem_euclid(1.0);
        bell(d.min(1.0 - d), 0.0, w)
    };
    let hip = 10.0 + 21.0 * (2.0 * PI * (p + 0.02)).cos() + 2.5 * (4.0 * PI * (p - 0.42)).cos();
    let knee = 4.0 + 14.0 * ring(0.14, 0.085) + 57.0 * ring(0.71, 0.13);
    (hip.to_radians(), knee.to_radians())
}

const THIGH: f64 = 0.43;
const SHANK: f64 = 0.42;

/// Knee and ankle under the hip (x forward, y up) at the phase `p`.
fn leg(p: f64) -> ([f64; 2], [f64; 2]) {
    let (hip, knee) = joints(p);
    let first = -0.5 * PI + hip;
    let at = |b: f64, bend: f64| {
        two_link_fk(Length::new(THIGH), Length::new(b), first, bend)
            .map_or([0.0, 0.0], |(x, y)| [x.value(), y.value()])
    };
    ([THIGH * first.cos(), THIGH * first.sin()], at(SHANK, -knee))
}

/// Pitch of the foot (rad, toes up positive) at the phase `p`.
fn foot(p: f64) -> f64 {
    let p = p.rem_euclid(1.0);
    let land = 18.0 * smooth(0.10, 0.0, p) + 18.0 * smooth(0.85, 1.0, p);
    let push = -58.0 * smooth(0.42, 0.68, p) * smooth(0.88, 0.68, p);
    (land + push).to_radians()
}

/// Heel and ball of the foot under the hip [x, y].
fn sole(p: f64) -> [[f64; 2]; 2] {
    let (_, a) = leg(p);
    let (s, c) = foot(p).sin_cos();
    [-0.055, 0.120].map(|x| [a[0] + x * c + 0.085 * s, a[1] + x * s - 0.085 * c])
}

/// Height of the lowest point of a foot under the hip.
fn lowest(p: f64) -> f64 {
    let [heel, ball] = sole(p);
    heel[1].min(ball[1])
}

/// Way of the hips (m) after the share `n` of step cycles: the foot that carries the body does not slip.
///
/// Terms: PH-15-007
fn walked(n: f64) -> f64 {
    let steps = (n * 400.0).round().max(0.0) as usize;
    let mut x = 0.0;
    for i in 0..steps {
        let (a, b) = (i as f64 / 400.0, (i + 1) as f64 / 400.0);
        // The lower foot carries, on its heel or its ball, and that point rests.
        let k = if lowest(a + 0.5) < lowest(a) {
            0.5
        } else {
            0.0
        };
        let (p, q) = (sole(a + k), sole(b + k));
        let i = usize::from(p[1][1] < p[0][1]);
        x += p[i][0] - q[i][0];
    }
    x
}

fn walking_figure(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let size = cx.get("height") / 1.75;
    let beat = cx.get("cadence") / 120.0;
    let n = beat * cx.time;
    let far = walked(n) - walked(beat * 1.1);
    let hips = -lowest(n).min(lowest(n + 0.5));
    let h = 0.0055;
    let sway = 0.018 * (2.0 * PI * n + 0.6).sin();
    let pelvis = v(0.0, hips, sway);
    let turn = 0.13 * (2.0 * PI * n).cos();
    let lean = 0.04;
    // Bones: legs, then arms that swing against them.
    let mut thighs = Vec::new();
    let mut feet = Vec::new();
    for (side, k) in [(1.0, 0.0), (-1.0, 0.5)] {
        let (knee, ankle) = leg(n + k);
        let hip = pelvis + v(0.0, 0.0, 0.088 * side);
        let at = |q: [f64; 2], z: f64| hip + v(q[0], q[1], z);
        thighs.push((hip, at(knee, -0.012 * side), at(ankle, -0.030 * side)));
        feet.push((at(ankle, -0.030 * side), foot(n + k), side));
    }
    let chest = pelvis + v(0.46 * lean, 0.46, 0.0);
    let mut arms = Vec::new();
    for (side, k) in [(1.0, 0.5), (-1.0, 0.0)] {
        let swing = 0.42 * (2.0 * PI * (n + k)).cos() + 0.04;
        let bend = 0.28 + 0.28 * (0.5 + 0.5 * (2.0 * PI * (n + k)).cos());
        let shoulder = chest + v(turn * side * 1.1, 0.03, 0.185 * side);
        let elbow = shoulder + v(0.29 * swing.sin(), -0.29 * swing.cos(), 0.045 * side);
        let wrist = elbow
            + v(
                0.25 * (swing + bend).sin(),
                -0.25 * (swing + bend).cos(),
                -0.015 * side,
            );
        arms.push((shoulder, elbow, wrist, swing + bend));
    }
    let head_at = chest + v(0.050, 0.262, 0.0);
    let wrinkle = |p: V, k: f64, a: f64| a * noise(seed + 1, v(p.x * k, p.y * 1.6 * k, p.z * k), 3);
    // Trousers.
    let trousers = iso(v(-0.62, 0.02, -0.24), v(0.62, 1.12, 0.24), h, |p| {
        let mut d = rod(
            p,
            pelvis + v(-0.012, 0.07, -0.055),
            pelvis + v(-0.012, 0.07, 0.055),
            0.098,
            0.098,
        );
        d = blend(
            d,
            rod(
                p,
                pelvis + v(-0.030, -0.03, -0.06),
                pelvis + v(-0.030, -0.03, 0.06),
                0.095,
                0.095,
            ),
            0.05,
        );
        for &(hip, knee, ankle) in &thighs {
            let end = knee + (ankle - knee) * 0.96;
            let l = blend(
                rod(p, hip, knee, 0.088, 0.062),
                rod(p, knee, end, 0.061, 0.056),
                0.03,
            );
            d = blend(d, l, 0.02);
        }
        // Folds gather at the knee and over the shoe.
        let near = thighs
            .iter()
            .map(|t| bell((p - t.1).norm(), 0.0, 0.10) + bell((p - t.2).norm(), 0.0, 0.10))
            .sum::<f64>();
        let cut = thighs
            .iter()
            .map(|t| (p - t.2).dot((t.1 - t.2).normalized()))
            .fold(f64::INFINITY, f64::min);
        (d + wrinkle(p, 11.0, 0.007 + 0.009 * near.min(1.0))).min(cut + 0.012)
    });
    let jumper = iso(v(-0.62, 0.85, -0.36), v(0.62, 1.62, 0.36), h, |p| {
        let q = v(p.x, p.y, p.z);
        let mut d = rod(
            q,
            pelvis + v(-0.005, 0.08, -0.050),
            pelvis + v(-0.005, 0.08, 0.050),
            0.112,
            0.112,
        );
        d = blend(
            d,
            rod(
                q,
                chest + v(0.005, -0.10, -0.075),
                chest + v(0.005, -0.10, 0.075),
                0.118,
                0.118,
            ),
            0.10,
        );
        d = blend(
            d,
            rod(
                q,
                pelvis + v(0.0, 0.20, -0.052),
                pelvis + v(0.010, 0.20, 0.052),
                0.108,
                0.108,
            ),
            0.08,
        );
        d = blend(
            d,
            rod(
                q,
                chest + v(turn * -0.15, 0.03, -0.14),
                chest + v(turn * 0.15, 0.03, 0.14),
                0.066,
                0.066,
            ),
            0.08,
        );
        d = blend(
            d,
            rod(
                q,
                chest + v(0.0, 0.06, 0.0),
                chest + v(0.022, 0.135, 0.0),
                0.075,
                0.062,
            ),
            0.03,
        );
        for &(s, e, w, _) in &arms {
            let l = blend(rod(p, s, e, 0.058, 0.047), rod(p, e, w, 0.047, 0.037), 0.02);
            d = blend(d, l, 0.025);
        }
        (d + wrinkle(p, 9.0, 0.006)).min(p.y - pelvis.y + 0.02 + 0.006 * (p.z * 30.0).sin())
    });
    let skin = Skin::new();
    let tone = skin.at(cx.get("melanin"), 0.024, 0.007);
    let mut hands = Surf::default();
    for &(_, _, w, a) in &arms {
        let d = v(a.sin(), -a.cos(), 0.0);
        hands.add(iso(
            w + v(-0.13, -0.16, -0.06),
            w + v(0.16, 0.06, 0.06),
            0.0035,
            |p| {
                let palm = rod(p, w, w + d * 0.075, 0.024, 0.027);
                let f = v(d.x * 0.90 + 0.25, d.y * 0.95, 0.0).normalized();
                let mut s = blend(
                    palm,
                    rod(p, w + d * 0.075, w + d * 0.075 + f * 0.065, 0.022, 0.014),
                    0.012,
                );
                s = blend(
                    s,
                    rod(
                        p,
                        w + d * 0.03 + v(0.018, 0.0, 0.0),
                        w + d * 0.085 + v(0.040, 0.0, 0.0),
                        0.012,
                        0.009,
                    ),
                    0.008,
                );
                // Flat across.
                s - 0.35 * (p.z - w.z).abs()
            },
        ));
    }
    let mut shoes = Surf::default();
    let mut soles = Surf::default();
    for &(a, pitch, _) in &feet {
        let (s, c) = pitch.sin_cos();
        let to = |p: V| {
            let q = p - a;
            v(q.x * c + q.y * s, q.y * c - q.x * s, q.z)
        };
        let (lo, hi) = (a + v(-0.24, -0.26, -0.07), a + v(0.24, 0.20, 0.07));
        shoes.add(iso(lo, hi, 0.0035, |p| {
            let q = to(p);
            let mut d = rod(
                q,
                v(-0.035, -0.045, 0.0),
                v(0.135, -0.062, 0.0),
                0.040,
                0.034,
            );
            d = blend(
                d,
                rod(
                    q,
                    v(-0.030, -0.03, 0.0),
                    v(-0.012, 0.035, 0.0),
                    0.042,
                    0.043,
                ),
                0.03,
            );
            (d + 0.002 * (q.x * 260.0).sin() * smooth(0.02, 0.05, q.x) * smooth(0.10, 0.08, q.x))
                .min(q.y + 0.068)
        }));
        soles.add(iso(lo, hi, 0.0035, |p| {
            let q = to(p);
            let flat = rod(
                v(q.x, 0.0, q.z),
                v(-0.035, 0.0, 0.0),
                v(0.135, 0.0, 0.0),
                0.044,
                0.041,
            );
            flat.min(0.0105 - (q.y + 0.0745).abs())
        }));
    }
    let mop = iso(
        head_at + v(-0.14, -0.10, -0.11),
        head_at + v(0.11, 0.15, 0.11),
        0.0032,
        |p| {
            let p = p - head_at;
            let q = v(p.x, p.y, p.z.abs());
            let line =
                q.y - 0.060 + 0.9 * (0.035 - q.x).clamp(0.0, 0.10) + 1.2 * (q.x - 0.045).max(0.0);
            let streak = noise(seed + 8, v(p.x * 60.0, p.y * 60.0, p.z * 200.0), 2);
            let body = egg(q, v(-0.014, 0.034, 0.0), v(0.106, 0.099, 0.084)) + 0.004 * streak;
            body.min(0.6 * (line + 0.012 * streak))
        },
    );
    let put = |mut s: Surf| {
        s.map(|p| v(p.x + far, p.y, p.z) * size);
        s
    };
    let mut parts = vec![
        put(trousers).round(stuff::upholstery([0.060, 0.085, 0.145], 1981)?)?,
        put(jumper).round(stuff::fleece([0.45, 0.30, 0.10], 1983)?)?,
        put(hands).round(stuff::glaze(tone, 0.42, 1985)?)?,
        put(shoes).round(stuff::upholstery([0.62, 0.60, 0.56], 1987)?)?,
        put(soles).round(stuff::glaze([0.72, 0.71, 0.68], 0.5, 1989)?)?,
        put(mop).round(stuff::glaze([0.050, 0.028, 0.016], 0.34, 1991)?)?,
    ];
    // The head keeps its own size and the finer picture of the face.
    let c = v(head_at.x + far, head_at.y, head_at.z) * size;
    parts.push(face(c, 0.0, cx.get("melanin"), 0.0022, seed)?);
    Ok(parts.into())
}

pub(super) const WALKING_FIGURE: Phenomenon = Phenomenon {
    id: "walking_figure",
    label: "道を歩く人",
    group: Group::Life,
    terms: &["PH-15-006", "PH-15-007"],
    about: "股とひざの角度を歩行の図表にある曲がり方でたどり、二つの節の式で足の場所を求める。体の高さは低い方の足が地面に着くように、前へ進む速さは支える足が滑らないように決まる（速さは入力ではなく結果）。かかとから着いてつま先で押す。腕は脚と逆に振る。角度の曲線は未照合で、力と筋肉は計算しない。服、手、顔は簡単な形",
    inputs: &[
        input("cadence", "歩数", "歩/分", 112.0, 40.0, 150.0),
        input("height", "身長", "m", 1.72, 1.0, 2.0),
        MELANIN,
        SEED,
    ],
    duration: Some(2.2),
    view: View::new(
        [1.35, 1.35, 4.1],
        [0.05, 0.86, 0.0],
        25.5,
        Light::Bare(38.0, 60.0),
    ),
    build: walking_figure,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breath_shows_in_the_cold_only() {
        // Air of −8 °C: grams of water per m³ of the mixture.
        let cold = fog(0.3, -8.0, 0.8) * 1e3;
        assert!((3.0..9.0).contains(&cold), "{cold}");
        assert_eq!(fog(0.3, 28.0, 0.3), 0.0);
        assert!(fog(0.0, -8.0, 0.8).abs() < 1e-12);
    }

    #[test]
    fn large_drops_fall_and_small_ones_float() {
        // Without the jet a drop of 100 µm across sinks with about 0.25 m/s (Beard 1976: 0.27).
        let (_, w) = thrown(50e-6, 1e-9, v(1.0, 0.0, 0.0), 1.0);
        assert!((w.y + 0.25).abs() < 0.03, "{w:?}");
        let (small, _) = thrown(5e-6, 10.0, v(1.0, 0.0, 0.0), 0.5);
        assert!(small.y.abs() < 0.01, "{small:?}");
    }

    #[test]
    fn the_walk_has_an_ordinary_speed() {
        // One cycle (two steps) takes 1.07 s at 112 steps a minute.
        let speed = (walked(3.0) - walked(1.0)) / 2.0 * 112.0 / 120.0;
        assert!((1.0..1.7).contains(&speed), "{speed}");
        // Slower than the limit of an inverted pendulum, Froude number 1.
        let f = echo_body::musculoskeletal::froude_number(
            echo_core::units::Velocity::new(speed),
            9.81,
            Length::new(THIGH + SHANK),
        )
        .unwrap();
        assert!(f < 0.5, "{f}");
    }
}
