//! A tuning fork that touches water.
//!
//! Terms: PH-17-023

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Density, Length, Quantity};
use echo_em::waves::mie2d::hankel1_all;
use echo_hydro::waves::dispersion::{
    FluidProperties, WaterDepth, group_velocity, wavenumber_from_frequency,
};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::Primitive;
use rayon::prelude::*;

use super::{table, text};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{clear, coat, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Speed of sound along a thin steel bar, `sqrt(E/ρ)` with 205 GPa and 7850 kg/m³, m/s.
const STEEL: f64 = 5110.0;

/// Length of a prong of the thickness `thick` that swings `tone` times a second: a bar held at one end,
/// `f = 1.8751² / (2π √12) · thick / length² · sqrt(E/ρ)` (Euler-Bernoulli).
///
/// Terms: PH-17-023
fn prong(tone: f64, thick: f64) -> f64 {
    let first = 1.875_104f64.powi(2) / (2.0 * PI * 12f64.sqrt());
    (first * thick * STEEL / tone).sqrt()
}

/// Shape of that swing at the share `s` of the length, 1 at the free end.
///
/// Terms: PH-17-023
fn bend(s: f64) -> f64 {
    let b = 1.875_104f64;
    let q = (b.cosh() + b.cos()) / (b.sinh() + b.sin());
    let w = |x: f64| x.cosh() - x.cos() - q * (x.sinh() - x.sin());
    w(b * s) / w(b)
}

/// Ripples of a tone: wave number (1/m), speed of their front (m/s), loss of height per metre.
struct Ripples {
    k: f64,
    front: f64,
    loss: f64,
}

fn ripples(cx: &Cx, tone: f64) -> Result<Ripples, String> {
    let fluid = FluidProperties {
        gravity: Quantity::new(cx.si("env.planet.surface_gravity")?),
        density: Density::new(998.0),
        surface_tension: Quantity::new(cx.si("fluid.existing_s05_b.surface_tension")?),
    };
    let deep = WaterDepth::Finite(Length::new(0.02));
    let k =
        wavenumber_from_frequency(Quantity::new(2.0 * PI * tone), &fluid, deep).map_err(text)?;
    let front = group_velocity(k, &fluid, deep).value();
    let k = k.value();
    // Viscosity takes 2νk² of the height each second (Lamb), 1.0·10⁻⁶ m²/s.
    Ok(Ripples {
        k,
        front,
        loss: 2.0e-6 * k * k / front,
    })
}

fn tuning_fork_water(cx: &Cx) -> Result<Parts, String> {
    let tone = cx.get("tone");
    let wave = ripples(cx, tone)?;
    let level = 0.045;
    let half = 0.055;
    let (thick, wide) = (0.0040, 0.0055);
    let apart = 0.0125;
    let swing = cx.get("swing") * 1e-3;
    let phase = 2.0 * PI * tone * cx.time;
    // The prongs swing against each other. Each pushes the water up in front of it and leaves a hollow
    // behind: a source with two poles, `cos θ · H₁(kr)`, whose height at the prong is what it swings.
    let (r0, dr) = (0.5 * thick, 2.0e-5);
    let count = (3.0 * half / dr) as usize;
    let radial: Vec<[f64; 2]> = {
        // For large arguments the Hankel function is its asymptotic wave.
        let far = 24.0;
        let h = |x: f64| {
            let (re, im) = if x < far {
                let h = hankel1_all(1, x)[1];
                (h.re, h.im)
            } else {
                let a = (2.0 / (PI * x)).sqrt();
                let p = x - 0.75 * PI;
                let q = 3.0 / (8.0 * x);
                (a * (p.cos() - q * p.sin()), a * (p.sin() + q * p.cos()))
            };
            [re, im]
        };
        let one = h(wave.k * r0);
        let size = one[0].hypot(one[1]);
        (0..count)
            .into_par_iter()
            .map(|i| {
                let r = (dr * i as f64).max(r0);
                let e = (-wave.loss * (r - r0)).exp() / size;
                h(wave.k * r).map(|x| x * e)
            })
            .collect()
    };
    let ran = wave.front * cx.time;
    let height = |x: f64, z: f64| {
        let mut sum = 0.0;
        for (at, sign) in [(-0.5 * apart, 1.0), (0.5 * apart, -1.0)] {
            // The prong is wider than thick: distance from its flat axis.
            let dz = (z.abs() - 0.5 * (wide - thick)).max(0.0);
            let dx = x - at;
            let r = dx.hypot(dz).max(r0);
            let q = r / dr;
            let i = (q as usize).min(count - 2);
            let f = q - i as f64;
            let h: [f64; 2] =
                std::array::from_fn(|c| radial[i][c] * (1.0 - f) + radial[i + 1][c] * f);
            // Front of the train, a few waves long.
            let lead = 0.5 * (1.0 + ((ran - r) * wave.k / 9.0).tanh());
            sum += sign * lead * dx / r * (h[0] * phase.cos() + h[1] * phase.sin());
            // Water climbs up the wet steel: capillary length 2.7 mm, contact angle about 40°
            // (unverified).
            let climb = 0.0027;
            sum += 0.9e-3 / swing.max(1e-9) * (-(r - r0) / climb).exp();
        }
        swing * sum
    };
    let n = 900usize;
    let mut top = Surf::grid(n, n, false, |u, w| {
        v(half * (2.0 * u - 1.0), level, half * (1.0 - 2.0 * w))
    });
    top.v.par_iter_mut().for_each(|p| p.y += height(p.x, p.z));
    // Round bowl: the water ends at the wall.
    let rim = 0.98 * half;
    let keep: Vec<bool> = top.v.iter().map(|p| p.x.hypot(p.z) < rim).collect();
    top.t.retain(|t| t.iter().all(|&i| keep[i as usize]));
    let bowl = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.030, 0.0),
            (0.032, 0.002),
            (0.046, 0.018),
            (0.0545, 0.036),
            (0.0580, 0.054),
            (0.0575, 0.0555),
            (0.0560, 0.0550),
            (0.0535, 0.044),
            (0.0520, 0.040),
        ],
        160,
    );
    // Fork, upside down: prongs, bow and stem.
    let long = prong(tone, thick);
    let dip = level - 0.0015;
    let mut fork = Surf::default();
    let out = 0.5 * apart;
    let steps = 40;
    let centre: Vec<(V, f64)> = (0..=steps)
        .map(|i| {
            let s = f64::from(i) / f64::from(steps);
            // Bent inwards or outwards by the swing.
            let b = swing * bend(1.0 - s) * phase.sin();
            (v(out + b, dip + s * long, 0.0), 0.0)
        })
        .chain((1..=24).map(|i| {
            let a = 0.5 * PI * f64::from(i) / 24.0;
            (v(out * a.cos(), dip + long + out * a.sin(), 0.0), a)
        }))
        .collect();
    for side in [1.0, -1.0] {
        let mut s = Surf::default();
        let cut = 0.0005;
        let (a, b) = (0.5 * thick, 0.5 * wide);
        let ring = [
            (a - cut, -b),
            (a, -b + cut),
            (a, b - cut),
            (a - cut, b),
            (-a + cut, b),
            (-a, b - cut),
            (-a, -b + cut),
            (-a + cut, -b),
        ];
        for (c, turn) in &centre {
            for (p, z) in ring {
                s.v.push(v(side * (c.x + p * turn.cos()), c.y + p * turn.sin(), z));
            }
        }
        let m = ring.len();
        let id = |i: usize, j: usize| (i * m + j % m) as u32;
        let mut face = |a: u32, b: u32, c: u32| {
            if side > 0.0 {
                s.push(a, c, b);
            } else {
                s.push(a, b, c);
            }
        };
        for i in 0..centre.len() - 1 {
            for j in 0..m {
                face(id(i, j), id(i, j + 1), id(i + 1, j + 1));
                face(id(i, j), id(i + 1, j + 1), id(i + 1, j));
            }
        }
        for j in 1..m - 1 {
            face(id(0, 0), id(0, j + 1), id(0, j));
        }
        fork.add(s);
    }
    let crown = dip + long + out;
    fork.add({
        let mut s = Surf::lathe(
            &[
                (0.0, 0.0),
                (0.0030, 0.0),
                (0.0032, 0.006),
                (0.0030, 0.040),
                (0.0036, 0.046),
                (0.0, 0.047),
            ],
            48,
        );
        s.map(|p| p + v(0.0, crown + 0.0005, 0.0));
        s
    });
    let mut primitives = vec![
        top.round(coat(
            rgb::reflectance([0.012, 0.03, 0.055]),
            "water",
            Vec::new(),
            0.0,
        )?)?,
        bowl.round(stuff::glaze([0.03, 0.06, 0.10], 0.08, 521)?)?,
        fork.with(metal("Cr", 0.10)?)?,
    ];
    // Drops thrown off the crests that the prongs beat up. Their diameter is Lang's (1962) 0.34 of the
    // length of ripples of half the tone (constant unverified).
    let size = 0.34 * 2.0 * PI / ripples(cx, 0.5 * tone)?.k;
    let g = cx.si("env.planet.surface_gravity")?;
    let rng = Rng::new(cx.count("seed") as u64, 0xF04C);
    let water = clear("water")?;
    for i in 0..cx.count("drops") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        // Thrown one after the other, over and over.
        let life = 0.12;
        let age = cx.time - 0.16 * u(0);
        if age < 0.0 {
            continue;
        }
        let t = age % life;
        let side = if u(1) < 0.5 { -1.0 } else { 1.0 };
        let turn = 1.9 * (u(2) - 0.5);
        let out = v(side * turn.cos(), 0.0, turn.sin());
        // A crest throws no faster than the prong and the ripples run.
        let (along, up) = (0.10 + 0.32 * u(3), 0.25 + 0.55 * u(4) * u(4));
        let start = v(
            side * (0.5 * apart + 0.5 * thick + 0.0006),
            level,
            0.004 * (u(5) - 0.5),
        );
        let p = start + out * (along * t) + v(0.0, up * t - 0.5 * g * t * t, 0.0);
        let r = 0.5 * size * (0.55 + 0.6 * u(6));
        if p.y > level + r {
            primitives.push(Primitive::new(
                Shape::Sphere(Sphere::new(p, r)),
                water.clone(),
            ));
        }
    }
    primitives.extend(table(3)?);
    // Window behind the bowl: its mirror image lies on the water and shows the ripples.
    let sky = rgb::sampled(|l| 5.0e7 * rgb::d65(l) / 100.0);
    let mut panes = Surf::default();
    for (a, b) in [(-0.50, -0.02), (0.02, 0.50)] {
        for (c, d) in [(0.32, 0.72), (0.76, 1.15)] {
            panes.add(Surf::grid(1, 1, false, |x, y| {
                v(a + (b - a) * x, c + (d - c) * y, -0.75)
            }));
        }
    }
    primitives.push(panes.with(matte([0.6; 3]).with_emission_spectrum(sky))?);
    Ok(primitives.into())
}

pub(in crate::waves) const TUNING_FORK_WATER: Phenomenon = Phenomenon {
    id: "tuning_fork_water",
    label: "水に触れた音叉",
    group: Group::Water,
    terms: &["PH-17-023", "PH-05-036"],
    about: "鋼の棒の曲げ振動から、音の高さに合う枝の長さと曲がり方を計算する。逆向きに震える二本の枝が\
            水面に細かい表面張力の波を送り、波長は水の分散関係、弱まり方は粘性から決まる。\
            閃光で止めた一瞬の形で、時間は音の 1 周期よりずっと細かく進む。\
            しぶきの大きさはラングの式、飛び出す向き・速さと数は乱数で、波の線形の計算からは出ていない",
    inputs: &[
        input("tone", "音の高さ", "Hz", 440.0, 100.0, 1000.0),
        input("swing", "枝の先の振れ幅", "mm", 0.12, 0.0, 0.5),
        input("drops", "しぶきの数", "1", 60.0, 0.0, 400.0),
        input("seed", "種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(0.2),
    view: View::new(
        [0.035, 0.125, 0.115],
        [0.0, 0.050, 0.0],
        30.0,
        Light::Studio,
    ),
    build: tuning_fork_water,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    /// Kelvin's relation for ripples without gravity gives 1.32 mm at 440 Hz (σ = 72.8 mN/m), and their
    /// front runs one and a half times as fast as the crests.
    #[test]
    fn ripples_of_a_fork_are_a_millimetre_long() {
        let cx = Cx::new(library::params(), TUNING_FORK_WATER.inputs, &[], 0.0).unwrap();
        let w = ripples(&cx, 440.0).unwrap();
        let long = (2.0 * PI * 0.0728 / (998.0 * 440.0 * 440.0)).cbrt();
        assert!(
            (2.0 * PI / w.k / long - 1.0).abs() < 0.01,
            "{}",
            2.0 * PI / w.k
        );
        let crest = 440.0 * long;
        assert!((w.front / crest - 1.5).abs() < 0.02, "{}", w.front / crest);
    }

    /// The prong that `prong` gives has the lowest frequency 440 Hz in Rayleigh's quotient of its shape,
    /// and it is as long as those of real forks (8 to 10 cm).
    #[test]
    fn prong_swings_at_its_tone() {
        let (thick, tone) = (0.004, 440.0);
        let long = prong(tone, thick);
        assert!((0.08..0.10).contains(&long), "{long}");
        let n = 4000;
        let h = 1.0 / f64::from(n);
        let (mut stiff, mut heavy) = (0.0, 0.0);
        for i in 1..n {
            let s = f64::from(i) * h;
            let curve = (bend(s + h) - 2.0 * bend(s) + bend(s - h)) / (h * h);
            stiff += curve * curve;
            heavy += bend(s).powi(2);
        }
        let w = STEEL * thick / 12f64.sqrt() / (long * long) * (stiff / heavy).sqrt();
        assert!(
            (w / (2.0 * PI * tone) - 1.0).abs() < 2e-3,
            "{}",
            w / (2.0 * PI)
        );
    }
}
