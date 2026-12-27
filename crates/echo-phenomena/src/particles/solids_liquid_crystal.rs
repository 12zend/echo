//! Nematic liquid crystal between crossed polarizers under a microscope.
//!
//! Terms: PH-23-013, PH-06-053

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::Temperature;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::surface::SheetKind;
use echo_light::integrator::{Material, Primitive};
use echo_thermo::transitions::liquid_crystal::{birefringence, maier_saupe_order};
use rayon::prelude::*;

use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::{matte, sheet_of};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

/// Radius of the image in the eyepiece, m.
pub(super) const FIELD: f64 = 0.010;

/// Point defect of the director: it turns by `strength` full turns on the way around.
#[derive(Debug, Clone, Copy)]
struct Defect {
    x: f64,
    y: f64,
    strength: f64,
}

/// Angle of the director in the plane. With one elastic constant it is a harmonic function away from the
/// defects, so the angles of single defects add (Frank 1958; de Gennes & Prost, ch. 4).
fn director(defects: &[Defect], x: f64, y: f64) -> f64 {
    defects
        .iter()
        .map(|d| d.strength * (y - d.y).atan2(x - d.x))
        .sum::<f64>()
        + 0.35
}

/// Defects of all four kinds, as many turning one way as the other, no two close together.
fn scatter(count: usize, seed: u64) -> Vec<Defect> {
    let rng = Rng::new(seed, 0x2313);
    let wide = 1.25 * FIELD;
    let apart = 1.1 * FIELD / (count.max(1) as f64).sqrt();
    let mut list: Vec<Defect> = Vec::new();
    for i in 0..4000u32 {
        if list.len() >= count {
            break;
        }
        let u = |k| rng.uniform_f64(i, 0, k);
        let (x, y) = (wide * (2.0 * u(0) - 1.0), wide * (2.0 * u(1) - 1.0));
        if list.iter().any(|d| (d.x - x).hypot(d.y - y) < apart) {
            continue;
        }
        let sign = if list.len() % 2 == 0 { 1.0 } else { -1.0 };
        let size = if list.len() % 6 < 2 { 0.5 } else { 1.0 };
        list.push(Defect {
            x,
            y,
            strength: sign * size,
        });
    }
    list
}

/// Lamp, field stop and polarizers of a microscope around an image of the radius [`FIELD`] at the height
/// `up`; the eye looks along `-z`.
pub(super) fn microscope(up: f64, analyser: f64, level: f64) -> Result<Vec<Primitive>, String> {
    let square = |z: f64, half: f64| {
        Surf::grid(1, 1, false, |a, b| {
            v(half * (2.0 * a - 1.0), up + half * (2.0 * b - 1.0), z)
        })
    };
    let axis = |deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        v(c, s, 0.0)
    };
    let pol = |deg: f64| sheet_of(SheetKind::Polarizer(axis(deg)));
    // Lamp with a daylight filter behind a ground glass, a little darker at the edge.
    let lamp = rgb::sampled(|l| level * rgb::d65(l) * 1.62e8 / 100.0);
    let mut stop = Surf::grid(180, 1, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let r = FIELD * (1.0 + 4.0 * b);
        v(r * c, up + r * s, 0.0015)
    });
    let front = stop.t[0].map(|i| stop.v[i as usize]);
    if (front[1] - front[0]).cross(front[2] - front[0]).z < 0.0 {
        stop.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    Ok(vec![
        square(-0.003, 1.1 * FIELD).with(matte([0.8; 3]).with_emission_spectrum(lamp))?,
        square(-0.001, 1.1 * FIELD).with(pol(0.0))?,
        square(0.001, 1.1 * FIELD).with(pol(analyser))?,
        stop.with(matte([0.004; 3]))?,
    ])
}

/// Sheets that fill the field, one for each class of `class(x, y)` out of `classes`.
pub(super) fn mosaic(
    up: f64,
    n: usize,
    classes: usize,
    class: impl Fn(f64, f64) -> usize + Sync,
    material: impl Fn(usize) -> Material,
) -> Result<Vec<Primitive>, String> {
    let half = 1.05 * FIELD;
    let step = 2.0 * half / n as f64;
    let of: Vec<usize> = (0..n * n)
        .into_par_iter()
        .map(|k| {
            let at = |i: usize| -half + (i as f64 + 0.5) * step;
            class(at(k % n), at(k / n))
        })
        .collect();
    let mut list: Vec<Surf> = vec![Surf::default(); classes];
    for j in 0..n {
        // Neighbours of one class share a strip.
        let mut i = 0;
        while i < n {
            let c = of[j * n + i];
            let mut e = i + 1;
            while e < n && of[j * n + e] == c {
                e += 1;
            }
            let (x0, x1) = (-half + i as f64 * step, -half + e as f64 * step);
            let y0 = up - half + j as f64 * step;
            let s = &mut list[c];
            let b = s.v.len() as u32;
            s.v.extend([
                v(x0, y0, 0.0),
                v(x1, y0, 0.0),
                v(x1, y0 + step, 0.0),
                v(x0, y0 + step, 0.0),
            ]);
            s.t.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
            i = e;
        }
    }
    list.into_iter()
        .enumerate()
        .filter(|(_, s)| !s.t.is_empty())
        .map(|(c, s)| s.with(material(c)))
        .collect()
}

/// Birefringence of the liquid crystal at `kelvin`.
fn delta_n(cx: &Cx, kelvin: f64) -> Result<f64, String> {
    let clear = cx.param::<Temperature>("thermo.lc.transition_temperature")?;
    let s = maier_saupe_order(Temperature::new(kelvin), clear).map_err(|e| e.to_string())?;
    birefringence(cx.si("thermo.lc.delta_n_max")?, s).map_err(|e| e.to_string())
}

fn schlieren(cx: &Cx) -> Result<Parts, String> {
    let up = 0.012;
    let seed = cx.count("seed") as u64;
    let defects = scatter(cx.count("defects"), seed);
    // Warming at an even rate, one side of the slide ahead of the other.
    let middle = cx.get("temperature") + 273.15 + cx.get("warming") / 60.0 * cx.time;
    let across = cx.get("gradient");
    let table: Vec<f64> = (0..=200)
        .map(|i| delta_n(cx, middle + across * (f64::from(i) / 100.0 - 1.0)))
        .collect::<Result<_, _>>()?;
    let thick = cx.get("thickness") * 1e-6;
    // Real length of a metre in the image.
    let scale = 0.5 * cx.get("width") * 1e-6 / FIELD;
    let path = |p: Vec3<f64>| {
        let (x, y) = (p.x, p.y - up);
        let t = (100.0 * (x / FIELD + 1.0)).clamp(0.0, 199.999);
        // Exact place of the front between two nodes matters little: a node is 1/100 of the field.
        let dn = table[t as usize] + (table[t as usize + 1] - table[t as usize]) * t.fract();
        // The cover glass is not quite parallel and not quite flat.
        let d = thick
            * (1.0
                + cx.get("wedge") * (0.8 * x + 0.6 * y) / FIELD
                + 0.10 * noise(seed + 3, v(x, y, 0.0) * (1.3 / FIELD), 2));
        // Around a whole-turn defect the molecules stand up in the core (Cladis & Kléman 1972):
        // the angle to the light is 2 atan(r / R) with R of about the thickness.
        let stand: f64 = defects
            .iter()
            .filter(|q| q.strength.abs() > 0.75)
            .map(|q| {
                let r = (x - q.x).hypot(y - q.y) * scale;
                (2.0 * (r / d).min(1.0).atan()).sin().powi(2)
            })
            .product();
        dn * stand * d
    };
    let half = 1.06 * FIELD;
    let lo = v(-half, up - half, -1e-4);
    let field = tabulate(lo, v(half, up + half, 1e-4), 401, path)?;
    let field = ScalarField::Grid(Arc::new(field));
    let bins = 180;
    let mut parts = microscope(up, 90.0 + cx.get("analyser"), 1.0)?;
    parts.extend(mosaic(
        up,
        560,
        bins,
        |x, y| {
            let a = director(&defects, x, y).rem_euclid(PI) / PI;
            ((a * bins as f64) as usize).min(bins - 1)
        },
        |c| {
            let a = PI * (c as f64 + 0.5) / bins as f64;
            // The long axis of the molecules is the slow one.
            sheet_of(SheetKind::Retarder(
                field.clone(),
                v(-a.sin(), a.cos(), 0.0),
            ))
        },
    )?);
    Ok(parts.into())
}

/// Schlieren texture.
pub(in crate::particles) const LIQUID_CRYSTAL: Phenomenon = Phenomenon {
    id: "liquid_crystal",
    label: "液晶のシュリーレン模様（偏光顕微鏡）",
    group: Group::Light,
    terms: &["PH-23-013", "PH-06-053"],
    about: "直交する偏光板の間のネマチック液晶（5CB）を顕微鏡で見た像を、接眼レンズの視野（直径 20 mm）の大きさで置く。分子の向きは弾性定数を一つとした解で、欠陥の角度の和。暗い筋は分子が偏光板に沿う所で、欠陥から 2 本か 4 本出る。色は複屈折と厚さの積による干渉色。複屈折はマイヤー・ザウペ理論の秩序度に比例し、温めると色が変わり、転移温度で暗くなる。複屈折の飽和値はパラメータの 0.18 で、25 °C では 0.09 になり、実物（約 0.18、未照合）の半分ほどなので、同じ色になる厚さは実物の約 2 倍。欠陥の位置と厚さのむらは乱数で、欠陥の動きと対消滅、熱ゆらぎのちらつきは入れない",
    inputs: &[
        input("temperature", "はじめの温度", "°C", 25.0, 24.0, 40.0),
        input("warming", "温める速さ", "K/min", 20.0, 0.0, 60.0),
        input("gradient", "視野の中心と端の温度差", "K", 0.4, 0.0, 3.0),
        input("thickness", "液晶の厚さ", "µm", 8.0, 1.0, 40.0),
        input("wedge", "厚さの傾き（中心から端まで）", "1", 0.22, 0.0, 0.5),
        input("width", "視野の実際の幅", "µm", 400.0, 50.0, 3000.0),
        input("defects", "欠陥の数", "1", 26.0, 0.0, 60.0),
        input(
            "analyser",
            "検光子を直交からずらす角",
            "°",
            0.0,
            -90.0,
            90.0,
        ),
        input("seed", "欠陥の並びの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(32.0),
    view: View::new([0.0, 0.012, 0.12], [0.0, 0.012, 0.0], 10.2, Light::Void),
    build: schlieren,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    /// Around a defect of strength s, `sin² 2φ` has 4|s| zeros: the brushes that one counts.
    #[test]
    fn brushes_are_four_times_the_strength() {
        for s in [0.5, -0.5, 1.0, -1.0] {
            let d = [Defect {
                x: 0.0,
                y: 0.0,
                strength: s,
            }];
            let n = 7200;
            let bright = |i: i32| {
                let a = 2.0 * PI * (f64::from(i) + 0.5) / f64::from(n);
                (2.0 * director(&d, a.cos(), a.sin())).sin().powi(2)
            };
            let zeros = (0..n)
                .filter(|&i| bright(i) < bright(i - 1) && bright(i) <= bright(i + 1))
                .filter(|&i| bright(i) < 1e-3)
                .count();
            assert_eq!(zeros as f64, 4.0 * s.abs(), "{s}");
        }
    }

    /// The birefringence over its saturated value is an order parameter `S` that reproduces itself:
    /// `S = ⟨P₂⟩` under the weight `exp(u S P₂)`, `u = 4.5415 T_NI/T`, by a sum of its own. Above the transition
    /// it is 0, below it at least 0.429 (Maier & Saupe).
    #[test]
    fn warming_removes_the_birefringence() {
        let e = &LIQUID_CRYSTAL;
        let cx = Cx::new(library::params(), e.inputs, &[], 0.0).unwrap();
        let clear = cx.si("thermo.lc.transition_temperature").unwrap();
        let max = cx.si("thermo.lc.delta_n_max").unwrap();
        let mut last = 1.0;
        for t in [290.0, 298.15, 306.0, clear - 0.01] {
            let s = delta_n(&cx, t).unwrap() / max;
            let (mut z, mut m) = (0.0, 0.0);
            for i in 0..100_000 {
                let c = (f64::from(i) + 0.5) / 100_000.0;
                let p = 1.5 * c * c - 0.5;
                let w = (4.541_5 * clear / t * s * p).exp();
                z += w;
                m += w * p;
            }
            assert!((m / z - s).abs() < 1e-4, "{t}: {s} {}", m / z);
            assert!(s < last && s > 0.425, "{t}: {s}");
            last = s;
        }
        assert_eq!(delta_n(&cx, clear + 0.1).unwrap(), 0.0);
    }
}
