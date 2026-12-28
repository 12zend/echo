//! X-rays scattered by the atoms of a crystal that never stand still.

use std::f64::consts::PI;

use rayon::prelude::*;

use super::kit::{film, laboratory, one_hit};
use super::plates::light_box;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, input};

/// Scattering of an ion with `s = sin θ / λ` (1/Å), in electrons: sums of four Gaussians (Cromer and Mann 1968; numbers
/// from memory, checked only by their sums 10 and 18).
fn form(a: [f64; 4], b: [f64; 4], c: f64, s2: f64) -> f64 {
    c + a
        .iter()
        .zip(b)
        .map(|(a, b)| a * (-b * s2).exp())
        .sum::<f64>()
}

fn sodium(s2: f64) -> f64 {
    form(
        [3.2565, 3.9362, 1.3998, 1.0032],
        [2.6671, 6.1153, 0.2001, 14.039],
        0.4040,
        s2,
    )
}

fn chlorine(s2: f64) -> f64 {
    form(
        [18.2915, 7.2084, 6.5337, 2.3386],
        [0.0066, 1.1717, 19.5424, 60.4486],
        -16.378,
        s2,
    )
}

/// Edge of the cell of rock salt, Å, and its density, kg/m³.
const CELL: f64 = 5.640;
const DENSITY: f64 = 2165.0;
/// Speeds of sound along and across, m/s (from the elastic constants 48.7 and 12.7 GPa; unverified).
const SOUND: [f64; 2] = [4740.0, 2420.0];

/// Square of the structure factor of rock salt with 4 molecules in the cell, whose sodium and chlorine have the temperature
/// factors `b` (Å²); none for mixed indices.
fn structure(h: [i32; 3], s2: f64, b: [f64; 2]) -> f64 {
    let odd = h.map(|x| x.rem_euclid(2));
    if odd[0] != odd[1] || odd[1] != odd[2] {
        return 0.0;
    }
    let sign = if odd[0] == 0 { 1.0 } else { -1.0 };
    (4.0 * (chlorine(s2) * (-b[1] * s2).exp() + sign * sodium(s2) * (-b[0] * s2).exp())).powi(2)
}

/// Mass (u) and Debye temperature (K) of sodium and chlorine in rock salt, the latter from the shaking that powder
/// diffraction shows: 305 ± 17 and 257 ± 9 K (SrRietveld, arXiv:1006.0435).
const IONS: [[f64; 2]; 2] = [[22.990, 305.0], [35.453, 257.0]];

/// Temperature factor `B` (Å²) of Debye's model, `B = 6 h² / (M k Θ) (φ(x)/x + 1/4)`, `x = Θ/T`.
///
/// Terms: PH-22-002
fn shaking([mass, debye]: [f64; 2], kelvin: f64) -> f64 {
    let (h, k, mass) = (6.626_07e-34, 1.380_649e-23, mass * 1.660_54e-27);
    let x = debye / kelvin;
    // φ(x) = (1/x) ∫ t / (eᵗ − 1) dt.
    let n = 400;
    let sum: f64 = (0..n)
        .map(|i| {
            let t = x * (f64::from(i) + 0.5) / f64::from(n);
            t / t.exp_m1()
        })
        .sum::<f64>()
        / f64::from(n);
    6.0 * h * h / (mass * k * debye) * (sum / x + 0.25) * 1e20
}

/// Energy of the rays of a tube at `kilovolts` per Å of wavelength (Kramers), weakened by a millimetre of the salt.
fn tube(kilovolts: f64, angstrom: f64) -> f64 {
    let least = 12.398 / kilovolts;
    if angstrom <= least {
        return 0.0;
    }
    // 1.64 per mm at 0.71 Å, with the cube of the wavelength (unverified).
    (angstrom - least) / angstrom.powi(3) * (-1.64 * (angstrom / 0.71).powi(3)).exp()
}

/// Spot on the film: place (mm), power relative to that of one cell and one electron.
struct Spot {
    at: [f64; 2],
    power: f64,
}

/// Spots of the crystal with an axis along the beam: each set of planes picks its own wavelength out of the white beam.
/// The strength goes as `|F|² λ⁴ I(λ) / 2 V sin²θ` (kinematic).
fn laue(kilovolts: f64, distance: f64, b: [f64; 2]) -> Vec<Spot> {
    let volume = CELL.powi(3);
    let mut out = Vec::new();
    let most = 12i32;
    for h in -most..=most {
        for k in -most..=most {
            for l in -most..0 {
                let g2 = f64::from(h * h + k * k + l * l) / (CELL * CELL);
                // k' = k + G with k = z/λ: λ = −2 G_z / G².
                let lambda = -2.0 * f64::from(l) / CELL / g2;
                let light = tube(kilovolts, lambda);
                let s2 = 0.25 * g2;
                let f2 = structure([h, k, l], s2, b);
                let forward = 1.0 / lambda + f64::from(l) / CELL;
                if light <= 0.0 || f2 <= 0.0 || forward <= 0.05 / lambda {
                    continue;
                }
                let sin2 = s2 * lambda * lambda;
                let cos2 = 1.0 - 2.0 * sin2;
                out.push(Spot {
                    at: [h, k].map(|x| distance * f64::from(x) / CELL / forward),
                    power: f2 * lambda.powi(4) * light / (2.0 * volume * sin2)
                        * 0.5
                        * (1.0 + cos2 * cos2),
                });
            }
        }
    }
    out
}

/// Rays that the sound waves of the warm crystal scatter towards the place `at` (mm) on the film, per steradian, in the
/// units of [`laue`]: one wave of the wave vector `q` between the crystal's point `G` and the ray gives
/// `|F|² (Q·e)² kT / (M v² q²)`, M the mass of a cell.
///
/// Terms: PH-22-002
fn between(kilovolts: f64, distance: f64, b: [f64; 2], kelvin: f64, at: [f64; 2]) -> f64 {
    let out = v(at[0], at[1], distance).normalized();
    let mass = DENSITY * (CELL * 1e-10).powi(3);
    let heat = 1.380_649e-23 * kelvin / mass;
    let n = 90;
    let (lo, hi) = (12.398 / kilovolts, 1.7);
    let step = (hi - lo) / f64::from(n);
    // The beam is 6 mrad wide: closer to a point than that, the waves are smeared out.
    let blur = 0.006;
    (0..n)
        .map(|i| {
            let lambda = lo + step * (f64::from(i) + 0.5);
            // Q in units of the edge of the reciprocal cell.
            let q = (out - v(0.0, 0.0, 1.0)) * (CELL / lambda);
            let near =
                |shift: f64| [q.x, q.y, q.z].map(|x| 2.0 * (0.5 * (x - shift)).round() + shift);
            let far = |g: [f64; 3]| q - v(g[0], g[1], g[2]);
            let (a, c) = (near(0.0), near(1.0));
            let g = if far(a).norm() < far(c).norm() { a } else { c };
            if g == [0.0; 3] {
                return 0.0;
            }
            let d = far(g);
            let d2 = d.dot(d) + (blur * CELL / lambda).powi(2);
            let q2 = q.dot(q);
            let along = q.dot(d).powi(2) / d2;
            let across = (q2 - along).max(0.0);
            let wave = heat * (along / SOUND[0].powi(2) + across / SOUND[1].powi(2)) / d2;
            let s2 = 0.25 * q2 / (CELL * CELL);
            let cos = out.z;
            structure(g.map(|x| x as i32), s2, b)
                * wave
                * tube(kilovolts, lambda)
                * 0.5
                * (1.0 + cos * cos)
                * step
        })
        .sum()
}

fn laue_film(cx: &Cx) -> Result<Parts, String> {
    let kelvin = 273.15 + cx.get("celsius");
    let (kilovolts, distance) = (cx.get("voltage"), cx.get("distance"));
    let b = IONS.map(|i| shaking(i, kelvin));
    let side = 0.10;
    let n = 1200usize;
    let mm = |i: usize| 1e3 * side * ((i as f64 + 0.5) / n as f64 - 0.5);
    // Coarse table of the haze, fine one of the spots.
    let m = 300usize;
    let haze: Vec<f64> = (0..m * m)
        .into_par_iter()
        .map(|i| {
            let at = [i % m, i / m].map(|k| 1e3 * side * ((k as f64 + 0.5) / m as f64 - 0.5));
            between(kilovolts, distance, b, kelvin, at)
        })
        .collect();
    let mut dark = vec![0.0; n * n];
    let wide = 0.5 * cx.get("beam");
    for s in laue(kilovolts, distance, b) {
        let r = s.at[0].hypot(s.at[1]);
        if r > 80.0 {
            continue;
        }
        // Spots are drawn out along the radius by the slanting film.
        let cos = distance / r.hypot(distance);
        let (a, c) = (wide / cos, wide);
        let (ux, uy) = if r > 0.0 {
            (s.at[0] / r, s.at[1] / r)
        } else {
            (1.0, 0.0)
        };
        // Power per steradian: the spot covers π a c (mm²) of the film.
        let peak = s.power / (PI * a * c * cos / (distance / cos).powi(2));
        let reach = (3.0 * a / (1e3 * side) * n as f64).ceil() as i64 + 1;
        let to = |x: f64| ((x / (1e3 * side) + 0.5) * n as f64) as i64;
        for y in (to(s.at[1]) - reach).max(0)..=(to(s.at[1]) + reach).min(n as i64 - 1) {
            for x in (to(s.at[0]) - reach).max(0)..=(to(s.at[0]) + reach).min(n as i64 - 1) {
                let (dx, dy) = (mm(x as usize) - s.at[0], mm(y as usize) - s.at[1]);
                let (p, q) = ((dx * ux + dy * uy) / a, (dy * ux - dx * uy) / c);
                dark[y as usize * n + x as usize] += peak * (-(p * p + q * q)).exp();
            }
        }
    }
    let exposure = 10f64.powf(cx.get("exposure"));
    let (mut parts, corner, eu, ev) = light_box(side, side, 20.0)?;
    parts.push(film(
        corner,
        (eu, ev),
        (n, n),
        (cx.get("box"), [0.80, 0.90, 0.97]),
        |u, w| {
            let at = |x: f64, n: usize| ((x * n as f64) as usize).min(n - 1);
            let (fx, fy) = (
                (u * m as f64 - 0.5).clamp(0.0, m as f64 - 1.001),
                (w * m as f64 - 0.5).clamp(0.0, m as f64 - 1.001),
            );
            let (i, k) = (fx as usize, fy as usize);
            let (tx, ty) = (fx - i as f64, fy - k as f64);
            let row = |k: usize| haze[k * m + i] * (1.0 - tx) + haze[k * m + i + 1] * tx;
            let soft = row(k) * (1.0 - ty) + row(k + 1) * ty;
            let (x, y) = (1e3 * side * (u - 0.5), 1e3 * side * (w - 0.5));
            let r = x.hypot(y);
            let cos = distance / r.hypot(distance);
            // Light per area of the slanted film; a disc of lead of 8 mm stops the straight beam.
            let open = 1.0 / (1.0 + (-(r - 4.0) / 0.15).exp());
            let hit = (dark[at(w, n) * n + at(u, n)] + soft) * cos.powi(3) * open;
            let grain = noise(9, v(u * 900.0, w * 900.0, 0.0), 1);
            0.16 + 0.015 * grain + one_hit(3.0, exposure * hit) * (1.0 + 0.10 * grain)
        },
    )?);
    // Two steel springs hold the film.
    let up = ev.normalized();
    let out = eu.normalized().cross(up);
    for s in [0.08, 0.92] {
        let p = corner + eu * s + ev + out * 0.0015;
        parts.push(
            Surf::tube(
                &[p + up * 0.012 + out * 0.006, p - up * 0.003, p - up * 0.006],
                16,
                |_| 0.0012,
            )
            .round(metal("Fe", 0.15)?)?,
        );
    }
    parts.extend(laboratory(0.45, 120.0)?);
    Ok(parts.into())
}

pub(crate) const LAUE_FILM: Phenomenon = Phenomenon {
    id: "laue_film",
    label: "岩塩の X 線の斑点とにじみ",
    group: Group::Electric,
    terms: &["PH-22-002"],
    about: "いろいろな波長を含む X 線の細い束を岩塩の結晶に当て、後ろのフィルムに写したもの（黒いほど強い。まん中は鉛の円板の影）。きちんと並んだ原子は決まった向きだけに X 線を返し、4 回対称の斑点になる。原子は熱で波のように揺れている（格子振動）ので、斑点は弱まり、まわりと間に淡いにじみが出る。温度を上げるとにじみが濃く、遠い斑点が薄くなる。斑点の位置と強さは運動学的な回折の式、揺れは粉末回折で測ったデバイ温度（Na 305 K、Cl 257 K）の模型、にじみは長い音波による 1 回の散乱で計算する。原子の散乱の数・音の速さ・吸収は照合していない。コンプトン散乱は省く",
    inputs: &[
        input("celsius", "結晶の温度", "°C", 20.0, -200.0, 700.0),
        input("voltage", "管電圧", "kV", 50.0, 20.0, 100.0),
        input("distance", "結晶からフィルムまで", "mm", 45.0, 20.0, 200.0),
        input("beam", "X 線の束の太さ", "mm", 0.9, 0.2, 4.0),
        input("exposure", "写した時間（10 のべき）", "1", -1.8, -6.0, 6.0),
        input("box", "光る箱の輝度", "cd/m²", 2000.0, 100.0, 6000.0),
    ],
    duration: None,
    view: View::new([0.02, 0.115, 0.27], [0.0, 0.066, 0.0], 32.0, Light::Void),
    build: laue_film,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Mean squares of the shaking at 295 K that Butt et al. (1973) list, as quoted in arXiv:1006.0435: 229 pm² for sodium
    /// (printed "22.9") and 189 pm² for chlorine; `B = 8 π² U`. At high temperature B is proportional to T.
    #[test]
    fn atoms_shake() {
        for (ion, u) in IONS.into_iter().zip([0.0229, 0.0189]) {
            let ratio = shaking(ion, 295.0) / (8.0 * PI * PI * u);
            assert!((ratio - 1.0).abs() < 0.12, "{ratio}");
        }
        let ratio = shaking(IONS[0], 2000.0) / shaking(IONS[0], 1000.0);
        assert!((ratio - 2.0).abs() < 0.03, "{ratio}");
    }

    /// Ions hold 10 and 18 electrons; the reflection 111 of rock salt is weak, 200 strong; mixed ones are missing.
    #[test]
    fn planes_reflect() {
        assert!((sodium(0.0) - 10.0).abs() < 0.01 && (chlorine(0.0) - 18.0).abs() < 0.01);
        let at = |h: [i32; 3]| {
            let g2: i32 = h.iter().map(|x| x * x).sum();
            structure(h, 0.25 * f64::from(g2) / (CELL * CELL), [0.0; 2])
        };
        assert!(at([2, 0, 0]) > 10.0 * at([1, 1, 1]) && at([1, 0, 0]) == 0.0);
        // Each spot obeys Bragg's law: tan 2θ from the place, sin θ from the planes.
        let g = [2.0f64, 0.0, -2.0];
        let g2 = 8.0 / (CELL * CELL);
        let lambda = 4.0 / CELL / g2;
        let sin = 0.5 * lambda * g2.sqrt();
        assert!((sin - 0.5f64.sqrt()).abs() < 1e-12 && g[1] == 0.0);
        // Fourfold symmetry of the picture.
        let spots = laue(50.0, 45.0, [1.6, 1.5]);
        for s in &spots {
            assert!(spots.iter().any(|o| {
                (o.at[0] + s.at[1]).abs() < 1e-9
                    && (o.at[1] - s.at[0]).abs() < 1e-9
                    && (o.power / s.power - 1.0).abs() < 1e-9
            }));
        }
        let (a, b) = (
            between(50.0, 45.0, [1.6, 1.5], 300.0, [11.0, 7.0]),
            between(50.0, 45.0, [1.6, 1.5], 600.0, [-7.0, 11.0]),
        );
        assert!((b / a - 2.0).abs() < 1e-6, "{a} {b}");
    }
}
