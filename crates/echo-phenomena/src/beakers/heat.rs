//! Reactions that foam, char and glow: a catalyst in a cylinder, wood heated without air, and iron powder that
//! burns as it falls. Only what is seen is modelled; nothing here says how to prepare it.

use std::f64::consts::PI;

use echo_chem::reactions::{arrhenius_rate, catalyzed_rate};
use echo_core::rng::Rng;
use echo_core::units::Quantity;
use echo_light::integrator::extended::grain::{Grain, Pattern};

use super::kit::{
    BACKDROP, Bench, CLOUDY, R, SEED, Sheet, TOP, Vessel, ball, bench, bottles, bubbles, curve,
    face, image, index, join, many, mix, moved, pipe, put, smooth, stand, stopper, text, water,
};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::phases;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain, term};
use crate::surfaces::matte;
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

const UP: V = V {
    x: 0.0,
    y: 1.0,
    z: 0.0,
};

// ---------------------------------------------------------------- foam

/// Barrier (J/mol) of the breaking of peroxide, what iodide takes off it, and the factor in front (1/s): the
/// barriers are those of textbooks, the factor gives a foam that is done in half a minute (all unverified).
const BARRIER: (f64, f64, f64) = (75.0e3, 19.0e3, 5.0e8);

/// Rate (1/s) at 25 °C without and with the catalyst.
///
/// Terms: PH-11-010
pub(super) fn breaking(lowering: f64) -> Result<(f64, f64), String> {
    let t = Quantity::new(298.15);
    Ok((
        arrhenius_rate(BARRIER.2, Quantity::new(BARRIER.0), t, R).map_err(text)?,
        catalyzed_rate(
            BARRIER.2,
            Quantity::new(BARRIER.0),
            Quantity::new(lowering),
            t,
            R,
        )
        .map_err(text)?,
    ))
}

/// Height (m) at which a column of foam gives way under its own weight: `√3 τ = ρ g h` with the yield stress
/// 12 Pa and the density 35 kg/m³ (representative, unverified).
pub(super) fn stands() -> f64 {
    3f64.sqrt() * 12.0 / (35.0 * 9.81)
}

fn elephant_toothpaste(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (slow, fast) = breaking(cx.get("lowering") * 1e3)?;
    let mut out = Parts::default();
    let (r, foot, rim) = (0.0165, 0.006, 0.172);
    let shape = || {
        Vessel::new(
            &[
                (0.0, foot, 0.0),
                (r, foot, 0.003),
                (r, rim, 0.002),
                (r + 0.0018, rim + 0.003, 0.0),
            ],
            0.0016,
        )
    };
    let white = |s: u32| {
        Kit {
            tones: vec![
                rgb::reflectance([0.80, 0.79, 0.74]),
                rgb::reflectance([0.90, 0.89, 0.86]),
            ],
            tone: grain(0.6, (0.0, 1.0), vec![fractal([0.006; 3], 4, 0.4, s)]),
            index: 1.33,
            alpha: Grain::even(0.24),
            relief: Some(grain(
                0.0,
                (-1.0, 1.0),
                vec![
                    term(Pattern::Grains, 0.0009, 9e-5, s + 1),
                    fractal([0.006; 3], 4, 3e-4, s + 2),
                ],
            )),
            through: 0.10,
            lying: false,
        }
        .made()
    };
    let start = 25e-6;
    for (i, rate) in [slow, fast].into_iter().enumerate() {
        let vessel = shape();
        let at = v(-0.105 + 0.120 * i as f64, 0.0, -0.035 + 0.01 * i as f64);
        // The gas swells the liquid to `swell` times its volume.
        let foam = start * (1.0 + (cx.get("swell") - 1.0) * (1.0 - (-rate * cx.time).exp()));
        let level = vessel.level(start);
        let mut one = Parts::default();
        if foam < 1.02 * start {
            one = Parts::from(vessel.filled(&[water(level)])?);
            let rng = Rng::new(seed, 0xE1);
            let list: Vec<(V, f64)> = (0..46u32)
                .map(|k| {
                    let u = |q| rng.uniform_f64(k, 0, q);
                    let (q, a) = ((r - 0.0009) * u(0).sqrt(), 2.0 * PI * u(1));
                    (
                        v(
                            q * a.cos(),
                            foot + 0.001 + (level - foot - 0.002) * u(2),
                            q * a.sin(),
                        ),
                        0.0002 + 0.0003 * u(3),
                    )
                })
                .collect();
            one.primitives.extend(bubbles(&list)?);
        } else {
            let top = rim + 0.001;
            let inside = vessel.holds(rim) - 1e-9;
            let full = foam >= inside;
            let to = if full { top } else { vessel.level(foam) };
            one.primitives.extend(vessel.filled(&[])?);
            // Foam in the cylinder, a hair inside the glass.
            let mut p = vec![
                (0.0, foot + 2e-4),
                (r - 0.003, foot + 2e-4),
                (r - 2e-4, foot + 0.003),
            ];
            p.extend((1..=60).map(|k| {
                (
                    r - 2e-4,
                    foot + 0.003 + (to - foot - 0.003) * f64::from(k) / 60.0,
                )
            }));
            if !full {
                p.extend((1..=10).map(|k| {
                    let t = 0.5 * PI * f64::from(k) / 10.0;
                    ((r - 2e-4) * t.cos(), to + 0.004 * t.sin())
                }));
            }
            one.primitives
                .push(Surf::lathe(&p, 96).round(white(1001)?)?);
            if full {
                // The rope swells by a tenth beyond the rim; its length is what the volume leaves.
                let thick = 1.10 * r;
                let long = (foam - inside) / (PI * thick * thick);
                let high = stands();
                let lie = 0.88 * thick;
                let mut path = curve(
                    &[
                        v(0.0, rim - 0.004, 0.0),
                        v(0.0, rim + 0.5 * high, 0.0),
                        v(0.010, rim + high, 0.004),
                        v(0.036, rim + 0.55 * high, 0.012),
                        v(0.046, rim - 0.030, 0.018),
                        v(0.047, 0.070, 0.022),
                        v(0.052, 0.034, 0.028),
                        v(0.074, lie, 0.040),
                    ],
                    16,
                );
                // On the bench it winds round and climbs over itself.
                let coil = (0..=220).map(|k| {
                    let t = f64::from(k) / 40.0 * 2.0 * PI;
                    let q = 0.035 + 0.0035 * (0.6 * t).sin();
                    v(
                        0.060 + q * (t - 0.2).sin(),
                        lie + 1.5 * thick * smooth(4.2, 8.4, t)
                            + 1.4 * thick * smooth(10.4, 14.6, t),
                        0.026 + q * (0.62 + 0.38 * (t - 0.2).cos()),
                    )
                });
                let last = path[path.len() - 1];
                let next = v(0.060 + 0.035 * (-0.2f64).sin(), lie, 0.026 + 0.035);
                path.extend(
                    curve(&[last, (last + next) * 0.5 + v(0.012, 0.0, 0.008), next], 8)
                        .into_iter()
                        .skip(1),
                );
                path.extend(coil.skip(1));
                let mut cut = vec![path[0]];
                let mut gone = 0.0;
                for w in path.windows(2) {
                    let d = (w[1] - w[0]).norm();
                    if gone + d >= long {
                        cut.push(w[0] + (w[1] - w[0]) * ((long - gone) / d).max(1e-3));
                        gone = long;
                        break;
                    }
                    gone += d;
                    cut.push(w[1]);
                }
                let mut along = vec![0.0];
                for w in cut.windows(2) {
                    along.push(along[along.len() - 1] + (w[1] - w[0]).norm());
                }
                let mut rope = Surf::tube(&cut, 64, |k| {
                    let start = 0.93 + 0.07 * smooth(0.0, 0.012, along[k]);
                    let end = ((gone - along[k]) / thick).clamp(0.0, 1.0);
                    thick
                        * start
                        * (1.0 - (1.0 - end).powi(2)).max(0.0).sqrt().max(0.02)
                        * (1.0 + 0.09 * noise(seed, v(along[k] * 60.0, 0.0, 0.0), 3))
                });
                rope.map(|p| {
                    let q = p + v(
                        noise(seed + 1, p * 75.0, 4),
                        noise(seed + 2, p * 75.0, 4),
                        noise(seed + 3, p * 75.0, 4),
                    ) * 0.0022;
                    v(q.x, q.y.max(-at.y + 2e-4), q.z)
                });
                one.primitives.push(rope.round(white(1011)?)?);
            }
        }
        one.primitives.push(vessel.scale(0.030, 0.150, 21, 0.3)?);
        let base = Surf::lathe(
            &[
                (0.0, 0.0),
                (0.031, 0.0),
                (0.032, 0.002),
                (0.029, 0.0045),
                (r + 0.0018, 0.0062),
                (0.0, 0.0062),
            ],
            72,
        );
        one.primitives.push(base.round(face(index("N-BK7")?, 1.0))?);
        join(&mut out, moved(one, at, 0.0)?);
    }
    join(&mut out, bottles(&[(-0.02, 0.15, true)])?);
    bench(cx, out, Bench::Black)
}

pub(super) const ELEPHANT_TOOTHPASTE: Phenomenon = Phenomenon {
    id: "elephant_toothpaste",
    label: "象の歯みがき（触媒）",
    group: Group::Matter,
    terms: &["PH-11-010"],
    about: "せっけんを入れた同じ液が二本。触媒のある右だけ、分解が速くなって出た酸素が泡になり、口から太いひものようにあふれる。触媒が下げる山の高さから速さを求め、泡の体積とひもの長さを合わせる。立ち上がる高さは泡の強さと重さの釣り合い。倒れて巻く道筋は決めた形、表面の凹凸は乱数。山の高さ、速さの前の係数、泡の強さと密度は代表値（未照合）",
    inputs: &[
        input(
            "lowering",
            "触媒が下げる山の高さ",
            "kJ/mol",
            19.0,
            0.0,
            30.0,
        ),
        input("swell", "泡になったときの体積", "倍", 20.0, 1.0, 40.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(40.0),
    view: View::new(
        [0.02, 0.23 + TOP, 0.50],
        [-0.005, 0.105 + TOP, 0.0],
        32.0,
        CLOUDY,
    ),
    build: elephant_toothpaste,
};

// ---------------------------------------------------------------- wood

/// Share of the wood that has gone to gas and tar at the temperature `kelvin` after `seconds` (first order;
/// 198 kJ/mol and 2.8·10¹⁴ 1/s are of the order known for cellulose, unverified).
///
/// Terms: PH-11-025
pub(super) fn charred(kelvin: f64, seconds: f64) -> Result<f64, String> {
    let k =
        arrhenius_rate(2.8e14, Quantity::new(198.0e3), Quantity::new(kelvin), R).map_err(text)?;
    Ok(1.0 - (-k * seconds.max(0.0)).exp())
}

/// Glass vessel without contents as one surface.
fn shell(x: &Vessel) -> Surf {
    let mut p = x.outer();
    p.extend(x.inner.iter().rev().copied());
    Surf::lathe(&p, 80)
}

fn wood_distillation(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let mut out = Parts::default();
    // Tube with its mouth a little lower than its end, so that the liquid runs away from the heat.
    let long = 0.160;
    let tube = Vessel::tube(0.0118, long, 0.0012);
    let end = v(0.075, 0.176, 0.0);
    // Along the axis from the closed end towards the mouth (to −x, slightly down).
    let axis = v(-(0.10f64).cos(), -(0.10f64).sin(), 0.0);
    let side = v(0.0, 0.0, 1.0);
    let over = side.cross(axis) * -1.0;
    let to = move |p: V| end + over * p.x + axis * p.y + side * p.z;
    let mut glass = shell(&tube);
    glass.map(to);
    // The turn may mirror the surface; keep its front outside.
    if over.cross(axis).dot(side) < 0.0 {
        glass.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    out.primitives
        .push(glass.round(face(index("N-BK7")?, 1.0))?);
    // Splints: heat is highest over the flame.
    let hot = 0.038;
    let heat =
        move |s: f64| 330.0 + (cx.get("hot") - 330.0) * (-0.5 * ((s - hot) / 0.022).powi(2)).exp();
    let warm = 1.0 - (-cx.time / 40.0).exp();
    let rng = Rng::new(seed, 0x300D);
    let mut lost = 0.0;
    for i in 0..7u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (w, h) = (0.0021, 0.0010);
        let (s0, s1) = (0.008 + 0.008 * u(0), 0.088 + 0.012 * u(1));
        let row = i / 4;
        let z = if row == 0 {
            0.0051 * (f64::from(i) - 1.5)
        } else {
            0.0051 * (f64::from(i - 4) - 1.0)
        };
        let floor = -(0.0106f64 * 0.0106 - (z.abs() + w).powi(2)).max(0.0).sqrt()
            + h
            + 0.0022 * f64::from(row)
            + 2e-4;
        let yaw = 0.035 * (u(2) - 0.5);
        let share = move |s: f64| charred(293.0 + (heat(s) - 293.0) * warm, cx.time).unwrap_or(0.0);
        lost += share(0.5 * (s0 + s1));
        let picture = image([512, 64], |a, b| {
            let s = s0 + (s1 - s0) * a;
            let g = noise(seed + 7 + u64::from(i), v(s * 60.0, b * 14.0, 0.0), 4);
            let c =
                share(s + 0.0035 * noise(seed + 40 + u64::from(i), v(s * 300.0, b * 3.0, 0.0), 3));
            let raw = mix([0.50, 0.33, 0.18], [0.66, 0.48, 0.29], 0.5 + 0.8 * g);
            let brown = mix(raw, [0.075, 0.032, 0.014], (c * 4.0).min(1.0));
            let k = mix(
                brown,
                [0.012, 0.011, 0.011],
                ((c - 0.25) / 0.6).clamp(0.0, 1.0),
            );
            [k[0], k[1], k[2], 1.0]
        })?;
        let sheet = Sheet::new([110, 32], move |a, b| {
            let s = s0 + (s1 - s0) * a;
            // Char keeps about three quarters of the width.
            let thin = 1.0 - 0.26 * share(s);
            let t = 2.0 * PI * b;
            let (c, d) = (t.cos(), t.sin());
            let q = c.abs().max(d.abs());
            let end = if a <= 0.0 || a >= 1.0 { 0.0 } else { 1.0 };
            let bend = 0.0008 * share(s) * (s * 260.0 + f64::from(i)).sin();
            to(v(
                floor + bend + h * thin * d / q * end,
                s,
                z + yaw * (s - s0) + w * thin * c / q * end,
            ))
        });
        out.primitives.push(sheet.shown(
            &picture,
            super::kit::ground(1.5, 0.6, Vec::new(), 1021 + i).made()?,
        )?);
    }
    lost /= 7.0;
    // Drops of tar on the cold part of the glass.
    let mut drops = Vec::new();
    for i in 0..(420.0 * lost) as u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let s = 0.098 + 0.040 * u(0);
        let a = PI * (0.5 + 1.0 * u(1));
        let q = 0.0117;
        let size = 0.0003 + 0.0008 * u(2) * u(2);
        drops.push((to(v(q * a.cos(), s, q * a.sin())), size, UP, 0.0));
    }
    if !drops.is_empty() {
        out.primitives.push(many(
            ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 9),
            true,
            drops,
            stuff::glaze([0.115, 0.040, 0.010], 0.05, 1031)?,
        )?);
    }
    // Stopper with a drawn-out tube.
    let mut plug = stopper((0.0112, 0.0135), 0.022, long - 0.012);
    plug.map(to);
    if over.cross(axis).dot(side) < 0.0 {
        plug.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    out.primitives
        .push(plug.round(stuff::glaze([0.12, 0.025, 0.018], 0.5, 1032)?)?);
    let q = to(v(0.0, long, 0.0));
    let tip = q + axis * 0.034 + v(-0.012, 0.046, 0.0);
    out.primitives.push(pipe(
        &curve(
            &[
                q,
                q + axis * 0.020,
                q + axis * 0.032 + v(-0.006, 0.010, 0.0),
                tip,
            ],
            12,
        ),
        0.0030,
        0.0019,
    )?);
    // Pale smoke: tar that turns to droplets in the cool air. It rises and widens.
    let push = lost * (1.0 - lost) * 4.0;
    if push > 0.01 {
        let t = cx.time;
        let field = tabulate(
            tip + v(-0.075, 0.0, -0.045),
            tip + v(0.045, 0.150, 0.045),
            96,
            |p| {
                let h = p.y - tip.y;
                let sway = v(
                    0.020 * (h / 0.15).powi(2) * (0.9 * t + 22.0 * h).sin() - 0.12 * h,
                    0.0,
                    0.010 * (h / 0.15) * (0.7 * t + 31.0 * h).cos(),
                );
                let r = 0.0021 + 0.105 * h;
                let d = v(p.x - tip.x - sway.x, 0.0, p.z - tip.z - sway.z).norm();
                let curl = 1.0
                    + 1.5
                        * smooth(0.02, 0.09, h)
                        * noise(seed + 5, v(p.x * 85.0, p.y * 60.0 - 2.4 * t, p.z * 85.0), 4);
                (0.0021 / r).powi(2)
                    * (-(d / r).powi(2)).exp()
                    * curl.max(0.0)
                    * smooth(0.150, 0.095, h)
                    * smooth(0.0, 0.002, h)
            },
        )?;
        let s = 900.0 * push;
        out.volumes.push(cloud(
            field,
            crate::flat(0.02 * s),
            super::kit::per_nm(move |l| s * (550.0 / l)),
            phases::hg(0.7)?,
        )?);
    }
    // Burner under the hot place.
    let under = to(v(0.0, hot, 0.0));
    let flame = crate::find("gas_burner")
        .ok_or("gas_burner")?
        .build(cx.params, &[], cx.time)?;
    join(&mut out, moved(flame, v(under.x, 0.024, 0.0), 0.0)?);
    let base = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.036, 0.0),
            (0.037, 0.003),
            (0.030, 0.010),
            (0.011, 0.016),
            (0.009, 0.0245),
            (0.0, 0.0245),
        ],
        72,
    );
    let mut base = base;
    base.map(|p| p + v(under.x, 0.0, 0.0));
    out.primitives
        .push(base.round(stuff::glaze([0.05, 0.07, 0.09], 0.35, 1033)?)?);
    let hold = to(v(0.0, 0.126, 0.0));
    join(
        &mut out,
        stand((hold.x - 0.012, -0.075), 0.27, &[(hold, 0.0150)])?,
    );
    bench(cx, out, Bench::Black)
}

pub(super) const WOOD_DISTILLATION: Phenomenon = Phenomenon {
    id: "wood_distillation",
    label: "木の乾留（蒸し焼き）",
    group: Group::Fire,
    terms: &["PH-11-025"],
    about: "試験管に割りばしを入れて空気なしで熱する。炎の上から茶色、黒と炭になり、出た煙が細い管から上がり、冷たい所に褐色の液がつく。黒くなる割合は、場所ごとの温度と一次の分解の式から求める。温度の分かれ方、色の移り、煙の濃さと渦、液の滴の並びは決めた形と乱数。分解の定数は代表値（未照合）",
    inputs: &[
        input("hot", "いちばん熱い所の温度", "K", 720.0, 350.0, 900.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(240.0),
    view: View::new(
        [0.00, 0.215 + TOP, 0.44],
        [-0.018, 0.165 + TOP, 0.0],
        34.0,
        CLOUDY,
    ),
    build: wood_distillation,
};

// ---------------------------------------------------------------- glowing powder

/// Temperature (K) of a clump of fine iron with the diameter `d` (m) after `seconds` in the air. Oxygen that
/// diffuses to it burns it (2.35 mol of metal for a mole and three quarters of gas, 412 kJ per mole of metal), and
/// air and radiation cool it, until the metal is used up.
///
/// Terms: PH-11-054
pub(super) fn clump(d: f64, seconds: f64) -> f64 {
    // Porous clump: a fifth of the density of iron.
    let density = 0.2 * 7874.0;
    let (mut t, mut left) = (300.0f64, 1.0f64);
    let steps = 400;
    let dt = seconds / f64::from(steps);
    for _ in 0..steps {
        let film = 0.5 * (t + 300.0);
        // Air: conductivity, and oxygen in it, at the film temperature.
        let k = 0.026 * (film / 300.0).powf(0.8);
        let oxygen = 2.0e-5 * (film / 300.0).powf(1.75) * 0.21 * 101_325.0 / (R * film);
        // Sherwood and Nusselt number 2; iron to Fe₂O₃ takes 0.75 mol of oxygen.
        let burn = if left > 0.0 {
            2.0 * oxygen / d / 0.75
        } else {
            0.0
        };
        let area = 6.0 / (d * density);
        let heat = burn * 412.0e3
            - 2.0 * k / d * (t - 300.0)
            - 0.8 * 5.670_374e-8 * (t.powi(4) - 300f64.powi(4));
        t = (t + dt * area * heat / 650.0).max(300.0);
        left -= dt * area * burn * 0.055_845;
    }
    t
}

fn pyrophoric_iron(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0xFE);
    let mouth = v(-0.010, 0.300, 0.0);
    let mut out = Parts::default();
    // Tube held aslant, its mouth down.
    let tube = Vessel::tube(0.0085, 0.130, 0.0011);
    let axis = v(0.82, -0.572, 0.0);
    let path: Vec<V> = (0..=20)
        .map(|i| mouth - axis * (0.130 * (1.0 - f64::from(i) / 20.0)))
        .collect();
    out.primitives
        .push(super::kit::bent(shell(&tube), &path).round(face(index("N-BK7")?, 1.0))?);
    // Dark powder left in it.
    let bed: Vec<V> = (0..=10)
        .map(|i| mouth - axis * (0.118 - 0.055 * f64::from(i) / 10.0) + v(0.0, -0.0035, 0.0))
        .collect();
    out.primitives.push(
        Surf::tube(&bed, 20, |i| {
            0.0045
                * (1.0 - (f64::from(i as u32) / 5.0 - 1.0).powi(6))
                    .max(0.05)
                    .sqrt()
        })
        .round(matte([0.02, 0.019, 0.018]))?,
    );
    let (rate, fall) = (cx.get("grains"), 0.30f64);
    let shutter = 1.0 / 60.0;
    let whole = 0.36;
    let first = ((cx.time - whole) * rate).floor() as i64;
    let last = (cx.time * rate).floor() as i64;
    let mut groups: Vec<Surf> = vec![Surf::default(); 14];
    for n in first..=last {
        let id = n.rem_euclid(1 << 30) as u32;
        let u = |k| rng.uniform_f64(id, 0, k);
        let age = cx.time - (n as f64 + u(0)) / rate;
        if age <= 0.0 {
            continue;
        }
        let d = 0.00012 + 0.00030 * u(1) * u(1);
        // Terminal speed of a light clump: Stokes with the first correction would give more than the fall here,
        // so the drag is a time constant.
        let tau = 1600.0 * d * d
            / (18.0 * 1.85e-5)
            / (1.0 + 0.15 * (1.2 * 1.0 * d / 1.85e-5f64).powf(0.687));
        let push = v(0.13 + 0.16 * (u(2) - 0.5), -0.10, 0.16 * (u(3) - 0.5));
        let place = |t: f64| {
            let e = 1.0 - (-t / tau).exp();
            mouth
                + v(
                    push.x * tau * e,
                    push.y * tau * e - 9.81 * tau * (t - tau * e),
                    push.z * tau * e,
                )
                + v(0.0, -0.004, 0.0)
        };
        let track: Vec<V> = (0..=6)
            .map(|i| place((age - shutter * (1.0 - f64::from(i) / 6.0)).max(0.0)))
            .collect();
        if track[6].y < mouth.y - fall || (track[6] - track[0]).norm() < 1e-4 {
            continue;
        }
        let kelvin = clump(d, age);
        if kelvin < 800.0 {
            continue;
        }
        let k = (((kelvin - 800.0) / 100.0) as usize).min(13);
        groups[k].add(Surf::tube(&track, 5, |_| 0.5 * d));
    }
    let c = cx.planck()?;
    for (k, s) in groups.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let kelvin = 850.0 + 100.0 * k as f64;
        // A streak shows each point only while the grain passes it.
        let share = 2.5e-4 / (1.3 * shutter);
        let light = rgb::sampled(|l| {
            0.8 * share
                * echo_optmat::emission::planck::spectral_radiance(&c, l, Quantity::new(kelvin))
                    .value()
        });
        out.primitives
            .push(s.with(matte([0.0; 3]).with_emission_spectrum(light))?);
    }
    // Dish of sand that catches it.
    let dish = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.050, 0.0),
            (0.066, 0.014),
            (0.067, 0.015),
            (0.0650, 0.0155),
            (0.049, 0.003),
            (0.0, 0.003),
        ],
        90,
    );
    out.primitives
        .push(put(dish, 0.0, 0.0, v(0.022, 0.0, 0.0)).round(stuff::glaze(
            [0.66, 0.64, 0.60],
            0.1,
            1041,
        )?)?);
    let sand = Surf::heights((0.055, 0.055), (110, 110), |x, z| {
        0.008 + 0.0012 * noise(5, v(x * 60.0, 0.0, z * 60.0), 4)
            - 0.02 * smooth(0.050, 0.056, x.hypot(z))
    });
    out.primitives
        .push(put(sand, 0.0, 0.0, v(0.022, 0.0, 0.0)).round(stuff::sand("sand_del2_dry", 1042)?)?);
    let floor = Surf::block(v(-0.6, -0.02, -0.4), v(0.6, 0.0, 0.4), 0.002);
    out.primitives
        .push(floor.with(stuff::glaze([0.03, 0.032, 0.035], 0.26, 1043)?)?);
    Ok(out)
}

pub(super) const PYROPHORIC_IRON: Phenomenon = Phenomenon {
    id: "pyrophoric_iron",
    label: "空気に触れて光る鉄の粉",
    group: Group::Fire,
    terms: &["PH-11-054"],
    about: "暗い部屋で、とても細かい鉄の粉が管からこぼれ、火をつけなくても空気の酸素と反応した熱で橙色に光りながら落ちる。かたまりごとの温度は、拡散で届く酸素の燃える熱と、空気と放射への冷えの釣り合いから求め、光はその温度の熱放射。大きさ、向き、こぼれる時刻は乱数。かたまりの詰まり方と放射率は代表値（未照合）。見た目だけの場面で、粉の作り方は扱わない",
    inputs: &[
        input(
            "grains",
            "こぼれるかたまりの数",
            "1/s",
            1500.0,
            10.0,
            4000.0,
        ),
        SEED,
    ],
    duration: Some(2.0),
    view: View::new([0.0, 0.215, 0.52], [0.0, 0.170, 0.0], 38.0, Light::Dark),
    build: pyrophoric_iron,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-11-010
    #[test]
    fn catalyst_makes_it_two_thousand_times_faster() {
        // exp(19000 / (8.3145 · 298.15)) = 2130.
        let (slow, fast) = breaking(19.0e3).unwrap();
        near(fast / slow, 2130.0, 5e-3);
        let (slow, fast) = breaking(0.0).unwrap();
        near(fast, slow, 1e-12);
        near(35.0 * 9.81 * stands(), 20.785, 1e-3);
    }

    /// Terms: PH-11-025
    #[test]
    fn wood_chars_only_where_it_is_hot() {
        assert!(charred(400.0, 3600.0).unwrap() < 1e-6);
        assert!(charred(720.0, 60.0).unwrap() > 0.99);
        // Half in a minute needs k = ln 2 / 60: T = E / (R ln(A / k)) = 198000 / (8.3145 · 37.727) = 631.2 K.
        near(charred(631.2, 60.0).unwrap(), 0.5, 0.01);
    }

    /// Terms: PH-11-054
    #[test]
    fn iron_glows_and_cools() {
        // Orange to yellow heat while it burns, never above the boiling point of iron, and cold in the end.
        let top = (1..60)
            .map(|i| clump(2.0e-4, 0.01 * f64::from(i)))
            .fold(0.0, f64::max);
        assert!((1000.0..3134.0).contains(&top), "{top}");
        assert!(clump(2.0e-4, 5.0) < 400.0);
    }
}
