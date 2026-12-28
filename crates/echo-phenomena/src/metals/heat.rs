//! Copper wire made soft, ribbon that froze too fast to form crystals.
//!
//! Terms: PH-04-037, PH-04-007, PH-22-015

use std::f64::consts::PI;

use echo_continuum::metallurgy::anneal::hardness;
use echo_continuum::metallurgy::quench::thermal_time_constant;
use echo_continuum::metallurgy::recrystallization::{arrhenius_rate, jmak_fraction};
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time};
use echo_light::integrator::Primitive;

use super::kit::{SEED, cells, put, smooth, text, workshop};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

// ---------------------------------------------------------------- copper wire

/// Strength of copper: `σ = K (ε₀ + ε)^n` with K 315 MPa and n 0.54 (Kalpakjian & Schmid, annealed copper; unverified).
const COPPER: (f64, f64) = (315.0e6, 0.54);
const COPPER_E: f64 = 120.0e9;

/// Bend (1/m) that stays in a round wire of the radius `r` that was wound to the bend `k`, after it is let go. `before`
/// is the strain that the metal remembers from drawing.
pub(super) fn springs_back(r: f64, k: f64, before: f64) -> f64 {
    let n = 400;
    let dy = r / f64::from(n);
    let moment: f64 = (0..n)
        .map(|i| {
            let y = (f64::from(i) + 0.5) * dy;
            let e = k * y;
            let s = (COPPER_E * e).min(COPPER.0 * (before + e).powf(COPPER.1));
            4.0 * s * y * (r * r - y * y).sqrt() * dy
        })
        .sum();
    k - moment / (COPPER_E * 0.25 * PI * r.powi(4))
}

/// Share of the drawn copper that has formed new soft grains.
pub(super) fn softened(cx: &Cx, celsius: f64, minutes: f64) -> Result<f64, String> {
    // Half of cold-drawn copper turns in an hour at about 200 °C, with 125 kJ/mol (typical, unverified).
    let rate = |kelvin: f64| {
        arrhenius_rate(1.0, 125.0e3, cx.gas_constant()?, Temperature::new(kelvin)).map_err(text)
    };
    let scale = cx.si("continuum.metallurgy.recrystallization_rate_scale")?;
    let speed = rate(273.15 + celsius)? / rate(473.15)?;
    let n = 2.0;
    let k = 2f64.ln() * (speed / 3600.0).powf(n) * scale;
    Ok(jmak_fraction(k, n, Time::new(60.0 * minutes))
        .map_err(text)?
        .value())
}

/// Strain (remembered) of the wire after drawing and annealing.
pub(super) fn remembered(cx: &Cx) -> Result<f64, String> {
    let drawn = 2.0 * (cx.get("rod") / cx.get("wire")).ln();
    let x = softened(cx, cx.get("temperature"), cx.get("minutes"))?;
    // The hardness falls between the two ends in step with the new grains.
    let strength = |e: f64| Pressure::new(COPPER.0 * e.powf(COPPER.1));
    let now = hardness(
        strength(drawn.max(0.002)),
        strength(0.002),
        Dimensionless::new(x),
    )
    .map_err(text)?;
    Ok((now.value() / COPPER.0).powf(1.0 / COPPER.1))
}

/// Coil of wire that was wound on a rod and let go: `turns` were on the rod. It lies on the table along `x`.
fn coil(r: f64, core: f64, turns: f64, bend: f64, tail: f64) -> (Vec<V>, f64) {
    let wound = 1.0 / core;
    // The length stays; the angle opens with the bend.
    let open = turns * bend / wound;
    let radius = 1.0 / bend;
    let pitch = 2.0 * r * 1.04;
    let n = (open * 90.0).ceil().max(30.0) as usize;
    let mut path = Vec::new();
    let half = 0.5 * open * pitch;
    let place = |t: f64| {
        let a = 2.0 * PI * open * t - 0.5 * PI;
        v(
            -half + pitch * open * t,
            radius + r + radius * a.sin(),
            radius * a.cos(),
        )
    };
    for i in 0..=n {
        path.push(place(i as f64 / n as f64));
    }
    // Straight ends that were held.
    let ends = |p: V, d: V| -> Vec<V> {
        (1..=12)
            .map(|i| p + d * (tail * f64::from(i) / 12.0))
            .collect()
    };
    let (a, b) = (path[0], path[1]);
    let first = ends(a, (a - b).normalized());
    let (c, d) = (path[path.len() - 1], path[path.len() - 2]);
    let last = ends(c, (c - d).normalized());
    let mut all: Vec<V> = first.into_iter().rev().collect();
    all.extend(path);
    all.extend(last);
    let low = all.iter().fold(f64::INFINITY, |m, p| m.min(p.y));
    all.iter_mut().for_each(|p| p.y += r - low);
    (all, radius)
}

fn copper_coils(cx: &Cx) -> Result<Parts, String> {
    let r = 0.5e-3 * cx.get("wire");
    let rod = 0.5e-3 * cx.get("core");
    let core = rod + r;
    let drawn = 2.0 * (cx.get("rod") / cx.get("wire")).ln();
    let turns = 14.0;
    let mut wires = Surf::default();
    for (before, at, turn) in [
        (drawn, v(-0.028, 0.0, 0.012), 0.55),
        (remembered(cx)?, v(0.032, 0.0, 0.016), 0.35),
    ] {
        let bend = springs_back(r, 1.0 / core, before);
        let (path, _) = coil(r, core, turns, bend, 0.022);
        let mut s = Surf::tube(&path, 24, |_| r);
        s = put(s, turn, at);
        wires.add(s);
    }
    // The rod they were wound on.
    let mut steel = Surf::lathe(
        &[
            (0.0, 0.0),
            (rod - 4e-4, 0.0),
            (rod, 4e-4),
            (rod, 0.1196),
            (rod - 4e-4, 0.12),
            (0.0, 0.12),
        ],
        96,
    );
    let m = crate::places::upright(v(1.0, 0.0, -0.10), 0.0);
    steel.map(|p| m.mul_vec(p) + v(-0.070, rod, -0.042));
    workshop(
        vec![
            wires.round(metal("Cu", 0.15)?)?,
            steel.with(metal("Fe", 0.14)?)?,
        ]
        .into(),
        stuff::oak(0.4, 843)?,
        0.35,
        3500.0,
    )
}

pub(super) const COPPER_COILS: Phenomenon = Phenomenon {
    id: "copper_coils",
    label: "硬い銅線と焼なました銅線",
    group: Group::Matter,
    terms: &["PH-04-037", "PH-04-007"],
    about: "同じ太さの銅線を同じ鋼の棒（奥）に 14 回きつく巻いて手を離した。左は細く引き伸ばしたままの硬い線で、ばねのように戻って輪が大きく開く。右は焼なまして新しい柔らかい結晶に変わった線で、棒の形のまま残る。引き伸ばしたひずみで硬くなる度合い（加工硬化の式）と、曲げを離したときに弾性で戻る量は、線の断面で応力を足して計算する。焼なましで変わった割合は温度と時間の式。銅の強さの係数、200 °C で 1 時間に半分という速さは代表値（未照合）。酸化しないガスの中で焼いたとして色は変えていない",
    inputs: &[
        input("wire", "線の太さ", "mm", 0.8, 0.3, 2.0),
        input("rod", "引き伸ばす前の太さ", "mm", 2.5, 2.0, 12.0),
        input("core", "巻いた棒の太さ", "mm", 30.0, 8.0, 40.0),
        input("temperature", "焼なましの温度", "°C", 400.0, 20.0, 900.0),
        input("minutes", "焼なましの時間", "分", 60.0, 0.0, 600.0),
    ],
    duration: None,
    view: View::new(
        [0.010, 0.105, 0.190],
        [0.002, 0.016, 0.000],
        32.0,
        Light::Void,
    ),
    build: copper_coils,
};

// ---------------------------------------------------------------- glassy ribbon

/// Rate of cooling (K/s) of a melt of the thickness `thick` (m) on a copper wheel, near 1000 K.
pub(super) fn wheel_rate(thick: f64) -> Result<f64, String> {
    // Contact of melt and wheel 1e5 W/(m² K), iron alloy 5.5e6 J/(m³ K) (typical, unverified).
    let tau = thermal_time_constant(5.5e6, 1.0e5, Length::new(thick)).map_err(text)?;
    Ok((1000.0 - 300.0) / tau.value())
}

/// The slowest cooling that leaves an iron–boron–silicon melt without crystals, K/s (order 1e5; unverified).
pub(super) const GLASSY: f64 = 2.0e5;

fn glassy_ribbon(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let thick = 1e-6 * cx.get("thickness");
    let glassy = wheel_rate(thick)? > GLASSY;
    let rng = Rng::new(seed, 0x22F);
    let wide = 0.025;
    // Coil that lies on its side: layers stand open here and there.
    let (inner, layers) = (0.030, 46);
    let pitch = 1.6e-4;
    let round = 260;
    let path = |t: f64| {
        let a = 2.0 * PI * t;
        let gap = 7.0e-5 * noise(seed, v(2.0 * a.cos(), 2.0 * a.sin(), t * 0.7), 2);
        (inner + pitch * t + gap, a)
    };
    let steps = layers * round;
    let mut coil = Surf::default();
    // End that springs off the coil and runs over the table: the elastic limit of glass is 2 %.
    let off = 420;
    let mut line: Vec<(V, V)> = (0..=steps)
        .map(|i| {
            let (q, a) = path(f64::from(i) / f64::from(round));
            (v(q * a.cos(), 0.0, -q * a.sin()), v(a.cos(), 0.0, -a.sin()))
        })
        .collect();
    let n = line.len();
    let mut dir = (line[n - 1].0 - line[n - 2].0).normalized();
    let mut p = line[n - 1].0;
    for i in 0..off {
        let t = f64::from(i) / f64::from(off);
        // The bend goes from that of the coil to a gentle wave.
        let k = (1.0 - smooth(0.0, 0.35, t)) / 0.037 - 9.0 * smooth(0.25, 0.6, t);
        let (s, c) = (k * 5.5e-4f64).sin_cos();
        dir = v(dir.x * c + dir.z * s, 0.0, dir.z * c - dir.x * s);
        p = p + dir * 5.5e-4;
        line.push((p, v(-dir.z, 0.0, dir.x) * -1.0));
    }
    let across = 6;
    for side in [1.0, -1.0] {
        coil.add(Surf::grid(line.len() - 1, across, false, |u, w| {
            let i = (u * (line.len() - 1) as f64).round() as usize;
            let w = if side > 0.0 { w } else { 1.0 - w };
            let (p, out) = line[i];
            // The wheel leaves faint streaks along the ribbon.
            let edge = 6.0e-5 * noise(seed + 1, v(i as f64 * 0.03, w * 3.0, 0.0), 2);
            p + out * (side * 0.5 * thick + edge) + v(0.0, 1e-4 + wide * w, 0.0)
        }));
    }
    let shiny = if glassy { 0.10 } else { 0.30 };
    let coil = put(coil, 1.9, v(0.0, 0.0, 0.0));
    let mut parts = vec![coil.round(metal("Fe", shiny)?)?];
    // Two coupons, polished and etched the same way: the ribbon, and the same metal that froze slowly.
    let tile = |x0: f64, z0: f64, grain: Option<f64>| -> Result<Vec<Primitive>, String> {
        let (half, top) = (0.0125, 0.004);
        let cellsize = grain.unwrap_or(1.0);
        let mut kinds: Vec<Surf> = (0..5).map(|_| Surf::default()).collect();
        let n = if grain.is_some() { 230 } else { 2 };
        let face = Surf::heights((half, half), (n, n), |_, _| 0.0);
        for t in &face.t {
            let q = t.map(|i| face.v[i as usize]);
            let m = (q[0] + q[1] + q[2]) * (1.0 / 3.0);
            let (edge, own) = if grain.is_some() {
                cells(&rng, 3, m.x / cellsize + 40.0, m.z / cellsize + 40.0, 0.95)
            } else {
                (1.0, 0)
            };
            // Every crystal leans its steps its own way; the acid eats the borders.
            let u = |k| rng.uniform_f64(own, 4, k);
            let (sx, sz) = if grain.is_some() {
                (0.16 * (u(0) - 0.5), 0.16 * (u(1) - 0.5))
            } else {
                (0.0, 0.0)
            };
            let kind = if edge < 0.035 {
                4
            } else {
                (u(2) * 4.0) as usize % 4
            };
            let s = &mut kinds[if grain.is_some() { kind } else { 0 }];
            let base = s.v.len() as u32;
            for p in q {
                s.v.push(v(
                    x0 + p.x,
                    top + (p.x - m.x) * sx + (p.z - m.z) * sz,
                    z0 + p.z,
                ));
            }
            s.push(base, base + 1, base + 2);
        }
        let alpha = if grain.is_some() {
            [0.10, 0.17, 0.24, 0.13, 0.5]
        } else {
            [0.012; 5]
        };
        let mut out = Vec::new();
        for (s, a) in kinds.into_iter().zip(alpha) {
            if !s.t.is_empty() {
                out.push(s.with(metal("Fe", a)?)?);
            }
        }
        out.push(
            Surf::block(
                v(x0 - half - 3e-4, 0.0, z0 - half - 3e-4),
                v(x0 + half + 3e-4, top - 3e-5, z0 + half + 3e-4),
                2e-4,
            )
            .with(metal("Fe", 0.25)?)?,
        );
        Ok(out)
    };
    // Grains of a casting: about 1.5 mm.
    parts.extend(tile(
        0.010,
        0.066,
        if glassy { None } else { Some(4.0e-4) },
    )?);
    parts.extend(tile(0.046, 0.060, Some(1.5e-3))?);
    workshop(parts.into(), stuff::oak(0.4, 844)?, 0.35, 3500.0)
}

pub(super) const GLASSY_RIBBON: Phenomenon = Phenomenon {
    id: "glassy_ribbon",
    label: "金属ガラスの薄い帯",
    group: Group::Matter,
    terms: &["PH-22-015"],
    about: "回る銅の輪に溶けた鉄の合金を吹きつけて作る、髪の毛より薄い帯。冷える速さが毎秒 10 万度を超えると、原子は並ぶ暇がなく液体の乱れた並びのまま固まる（非晶質）。手前左の小片は帯と同じ組織を磨いて酸で腐食したもので、結晶の粒が無いので一様な鏡のまま。右は同じ合金をゆっくり固めた小片で、結晶の粒と境が見える。帯を厚くすると冷える速さが足りず、左にも粒が出る。冷える速さは輪へ逃げる熱から、必要な速さと熱の伝わりやすさは桁の代表値（未照合）。反射は鉄の値で代用。粒の形と向き、巻きのすき間は乱数、原子の並びそのものは見えない",
    inputs: &[
        input("thickness", "帯の厚さ", "µm", 25.0, 10.0, 500.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.045, 0.150, 0.215],
        [0.012, 0.008, 0.020],
        34.0,
        Light::Void,
    ),
    build: glassy_ribbon,
};
