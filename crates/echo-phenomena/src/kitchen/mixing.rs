//! Things that dissolve, fizz, change colour and part in a cup.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_chem::electro_surface::{thermochromic_fraction, thermochromic_midpoint};
use echo_chem::kinetics::equilibrium::{ProtolyteSystem, solve_ph};
use echo_chem::solutions::noyes_whitney_rate;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Length, Quantity, Temperature};
use echo_fluid::dispersed::terminal_velocity::{BubbleInterface, bubble_terminal_velocity};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::extended::{Bender, ScalarField, ToLocal};
use echo_soft::colloid::emulsion::kolmogorov_hinze_max_diameter;
use echo_soft::colloid::sedimentation::{richardson_zaki_velocity, stokes_creaming_velocity};

use super::{RGB, ball, charted, ground, liquid, medium, plain, put, smooth, still, text, tumbler};
use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal, grain, term};
use crate::surfaces::{bare, layer};
use crate::{Cx, Group, Parts, Phenomenon, input};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
const ROOM: Light = Light::Bare(28.0, 190.0);

// ---------------------------------------------------------------- sugar

/// Edge (m) of a cube of sugar after `seconds`, and the mass (kg/s) that leaves it.
///
/// Terms: PH-11-016
fn sugar(first: f64, seconds: f64, celsius: f64) -> Result<(f64, f64), String> {
    // Saturated syrup holds about 2600 mol/m³; sucrose diffuses with 5.2·10⁻¹⁰ m²/s at 25 °C, faster in thin
    // warm water (Stokes and Einstein with the viscosity falling by 2 % per kelvin). The syrup that sinks
    // along the cube keeps the still layer at about 40 µm (unverified).
    let d = 5.2e-10 * (0.022 * (celsius - 25.0)).exp();
    let flux = noyes_whitney_rate(
        Quantity::new(d),
        Quantity::new(1.0),
        Quantity::new(2600.0),
        Quantity::new(0.0),
        Length::new(4.0e-5),
    )
    .map_err(text)?
    .value()
        * 0.3423;
    // Pressed sugar: 1000 kg/m³ with its pores.
    let edge = (first - 2.0 * flux / 1000.0 * seconds).max(0.0);
    Ok((edge, 6.0 * edge * edge * flux))
}

fn dissolving_sugar(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (r, high, wall, level) = (0.034, 0.112, 0.002, 0.094);
    let first = 0.0155;
    let (edge, loss) = sugar(first, cx.time, cx.get("water"))?;
    let mut parts = tumbler(r, high, wall, level, None)?;
    let middle = 0.072;
    if edge > 1e-3 {
        let mut s = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 70);
        // Edges go first: the cube rounds off as it shrinks.
        let power = 4.0 + 16.0 * (edge / first).powi(3);
        s.map(|p| {
            let m = (p.x.abs().powf(power) + p.y.abs().powf(power) + p.z.abs().powf(power))
                .powf(-1.0 / power);
            let q = p * (0.5 * edge * m);
            q * (1.0 + 0.035 * noise(seed, q * 900.0, 3))
        });
        let s = put(s, 0.5, 0.0, v(0.0, middle, 0.0));
        let grains = ground(
            0.12,
            0.0008,
            1.1,
            Grain::even(0.4),
            vec![term(Pattern::Grains, 0.0006, 1.6e-4, 652)],
            651,
        );
        let mut grains = grains;
        grains.tones = [[0.74, 0.73, 0.70], [0.93, 0.925, 0.91]]
            .map(crate::rgb::reflectance)
            .to_vec();
        parts.push(s.round(grains.made()?)?);
    }
    // Cotton thread from a stick across the rim.
    let y = high + 0.0035;
    let mut thread = Vec::new();
    for i in 0..=30 {
        let q = f64::from(i) / 30.0;
        thread.push(v(0.0006 * (9.0 * q).sin(), y + (middle - y) * q, 0.0));
    }
    parts.push(
        Surf::tube(&thread, 8, |_| 0.00028).round(stuff::leaf_of_paper([0.7, 0.68, 0.62], 653)?)?,
    );
    let stick = Surf::tube(
        &[v(-0.055, y, 0.006), v(0.0, y, 0.0), v(0.055, y, -0.006)],
        16,
        |_| 0.0022,
    );
    parts.push(stick.round(stuff::pine(0.0, 654)?)?);
    // Syrup sinks from the cube in threads, and lies on the bottom. The index rises by 0.143 for each
    // share of sugar (sucrose tables); a thread of the radius a sinks at `Δρ g a²/8μ`.
    let foot = 0.0062;
    let count = 5;
    let share = 0.16;
    let slow = 385.0 * share * 9.81 / (8.0 * 1.6e-3);
    // Mass flow of each thread: ρ · share · π a² · speed.
    let a = (loss / f64::from(count) / (1060.0 * share * PI * slow))
        .powf(0.25)
        .max(1e-5);
    let gone = 1000.0 * (first.powi(3) - edge.powi(3));
    let pool = gone / (1060.0 * 0.10 * PI * r * r);
    let speed = slow * a * a;
    let long = (speed * cx.time).min(middle);
    let field = |p: V| {
        if p.x.hypot(p.z) > r - 3e-4 || p.y < foot || p.y > level - 0.002 {
            return 0.0;
        }
        let mut w = 0.10
            * smooth(
                foot + 1.25 * pool + 0.001,
                foot + 0.75 * pool,
                p.y + 0.0012 * noise(seed + 5, v(p.x * 90.0, 0.05 * cx.time, p.z * 90.0), 2),
            );
        let down = middle - 0.4 * edge - p.y;
        if down > -0.004 && down < long {
            for i in 0..count {
                let b =
                    2.0 * PI * (f64::from(i) + 0.3 * noise(seed + 6, v(f64::from(i), 0.0, 0.0), 1))
                        / f64::from(count);
                let k = v(3.0 * f64::from(i), down * 42.0 - 0.6 * cx.time, 0.0);
                let q = (0.36 * edge + 0.0004) * (1.0 - 0.5 * smooth(0.0, 0.03, down));
                let sway = 0.0035 * smooth(0.0, 0.04, down);
                let (cx_, cz) = (
                    q * b.cos() + sway * noise(seed + 8, k, 3),
                    q * b.sin() + sway * noise(seed + 9, k, 3),
                );
                let d = (p.x - cx_).hypot(p.z - cz);
                w += share * (-(d / (1.25 * a)).powi(2)).exp();
            }
        }
        // Skin of syrup around the cube.
        let q = v(p.x, p.y - middle, p.z);
        let c = q.x.abs().max(q.y.abs()).max(q.z.abs()) - 0.5 * edge;
        if edge > 1e-3 && c > 0.0 {
            w += 0.30 * (-c / 0.0005).exp();
        }
        // The ray equation needs ∇n/n.
        0.143 * w.min(0.6) / 1.333
    };
    let lattice = tabulate(v(-r, foot, -r), v(r, level - 0.001, r), 150, field)?;
    super::nook(
        cx,
        Parts {
            primitives: parts,
            benders: vec![Bender::Index {
                to_local: ToLocal::identity(),
                field: Arc::new(lattice),
            }],
            ..Parts::default()
        },
    )
}

pub(super) const DISSOLVING_SUGAR: Phenomenon = Phenomenon {
    id: "dissolving_sugar",
    label: "溶ける角砂糖と、もや",
    group: Group::Water,
    terms: &["PH-11-016"],
    about: "角砂糖の表面から糖が拡散で溶け出し、濃い液が筋になって沈む。濃い所は屈折率が高く、向こうの景色がゆがんで「もや」に見える。溶ける速さと筋の太さは計算、動かない層の厚さは代表値、筋のゆれは乱数",
    inputs: &[
        input("water", "水の温度", "°C", 22.0, 1.0, 90.0),
        SEED,
        super::BACKDROP,
    ],
    duration: Some(500.0),
    view: View::new(
        [0.000, 0.115, 0.270],
        [0.000, 0.090, 0.000],
        28.0,
        super::CLOUDY,
    ),
    build: dissolving_sugar,
};

// ---------------------------------------------------------------- acid

/// Carbon dioxide (m³ per m² and second) from egg shell in vinegar of `acid` mol/L.
///
/// Terms: PH-11-007
fn fizz(acid: f64, celsius: f64) -> Result<f64, String> {
    // CaCO₃ + 2 H⁺ → Ca²⁺ + CO₂ + H₂O, of the first order in H⁺. Vinegar takes about a day for a shell of
    // 0.3 mm: 0.9·10⁻⁴ mol m⁻² s⁻¹ at 3.8 mol/m³ of H⁺ (order of magnitude, unverified).
    let s =
        ProtolyteSystem::new(&[Quantity::new(4.76)], Quantity::new(acid * 1e3)).map_err(text)?;
    let h = solve_ph(&s, Quantity::new(0.0), Quantity::new(14.0))
        .map_err(text)?
        .h_plus
        .value();
    let rate = 0.9e-4 / 3.8 * h;
    Ok(rate * 8.314_462_618 * (celsius + 273.15) / 101_325.0)
}

/// Half of the length and of the width of the egg, m.
const EGG: (f64, f64) = (0.0285, 0.0215);
/// Radius of a bubble that leaves the shell, m, and places where they grow.
pub(crate) const FULL: f64 = 5.5e-4;
pub(crate) const SITES: u32 = 1500;

/// Gas that the whole egg gives off, m³/s.
pub(crate) fn given_off(cx: &Cx) -> Result<f64, String> {
    let (long, wide) = EGG;
    let gas = fizz(cx.get("acid"), 20.0)?;
    let area = 4.0
        * PI
        * ((2.0 * (long * wide).powf(1.6) + (wide * wide).powf(1.6)) / 3.0).powf(1.0 / 1.6);
    Ok(gas * area)
}

/// Height of the vinegar, m.
pub(crate) const LEVEL: f64 = 0.082;

/// Middle of the egg.
fn middle() -> V {
    v(0.0, 0.006 + EGG.1 + 0.0004, 0.0)
}

/// Point of the shell in the unit direction `d`; the egg is blunt on one side.
fn egg(d: V) -> V {
    let (long, wide) = EGG;
    let turn = 0.35f64;
    let w = wide * (1.0 - 0.13 * d.x);
    let p = v(long * d.x, w * d.y, w * d.z);
    middle()
        + v(
            p.x * turn.cos() + p.z * turn.sin(),
            p.y,
            p.z * turn.cos() - p.x * turn.sin(),
        )
}

/// Place on the shell where the bubbles number `i` grow.
pub(crate) fn foot(seed: u64, i: u32) -> V {
    let rng = Rng::new(seed, 0xF122);
    let u = |k| rng.uniform_f64(i, 1, k);
    let (y, a) = (2.0 * u(0) - 1.0, 2.0 * PI * u(1));
    let q = (1.0 - y * y).sqrt();
    egg(v(q * a.cos(), y, q * a.sin()))
}

/// Time between two bubbles of that place, and how many have left at `time` with the grown part of the next.
pub(crate) fn clock(seed: u64, i: u32, period: f64, time: f64) -> (f64, f64) {
    let rng = Rng::new(seed, 0xF122);
    let u = |k| rng.uniform_f64(i, 1, k);
    // Before the first bubble is full only the part since the start has grown.
    let own = period * (0.5 + u(2));
    (own, time / own + u(3) * smooth(0.0, period, time))
}

/// Speed (m/s) with which a bubble of the radius `a` rises.
pub(crate) fn rising(a: f64) -> Result<f64, String> {
    Ok(bubble_terminal_velocity(
        Length::new(a),
        Density::new(1005.0),
        Density::new(1.8),
        Acceleration::new(9.81),
        Quantity::new(1.1e-3),
        Quantity::new(1.5e-5),
        BubbleInterface::Contaminated,
    )
    .map_err(text)?
    .value())
}

fn fizzing_acid(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF122);
    let (r, high, wall, level) = (0.038, 0.105, 0.002, LEVEL);
    let vinegar = medium(|l| 1.6 * ((520.0 - l) / 70.0).exp(), |_| 0.0, 0.0)?;
    let mut parts = tumbler(r, high, wall, level, Some(vinegar))?;
    // Hen's egg, lying: 57 × 43 mm.
    let c = middle();
    let mut shell = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 90);
    shell.map(egg);
    let brown = {
        let mut k = ground(
            0.05,
            0.004,
            1.25,
            Grain::even(0.45),
            vec![
                fractal([0.0008; 3], 3, 2.0e-5, 662),
                fractal([0.006; 3], 3, 5.0e-5, 663),
            ],
            661,
        );
        k.tones = [
            [0.36, 0.175, 0.085],
            [0.52, 0.29, 0.165],
            [0.62, 0.40, 0.26],
        ]
        .map(crate::rgb::reflectance)
        .to_vec();
        k.tone = grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.012; 3], 5, 0.35, 664),
                term(Pattern::GrainTone, 0.0009, 0.18, 665),
            ],
        );
        k
    };
    parts.push(shell.round(brown.made()?)?);
    let gas = given_off(cx)?;
    // A bubble holds on until buoyancy beats the grip of its foot, at a radius of about 0.55 mm; nuclei
    // share the gas, so each grows as the cube root of the time.
    let full = FULL;
    let volume = 4.0 / 3.0 * PI * full.powi(3);
    let sites = SITES;
    let period = f64::from(sites) * volume / gas.max(1e-15);
    let up = rising(full)?;
    let mut bubbles = Vec::new();
    let mut froth = Vec::new();
    let one = |at: V, scale: f64| HerdCopy {
        mesh: 0,
        rotation: upright(v(0.0, 1.0, 0.0), 0.0),
        scale,
        position: at,
    };
    for i in 0..sites {
        let u = |k| rng.uniform_f64(i, 1, k);
        let foot = foot(seed, i);
        let out = (foot - c).normalized();
        let (own, clock) = clock(seed, i, period, cx.time);
        let age = clock.fract();
        let size = full * age.cbrt();
        if size > 5e-5 {
            bubbles.push(one(foot + out * (0.93 * size), size));
        }
        // The one that left before rises.
        if clock >= 1.0 {
            let t = age * own;
            let from = foot.y + full;
            let at = from + up * t;
            if at < level - full {
                let sway = 0.0022 * smooth(0.0, 0.05, up * t);
                let w = 2.0 * PI * (6.0 * t + u(4));
                let p = v(
                    foot.x + out.x * 0.0015 + sway * w.cos(),
                    at,
                    foot.z + out.z * 0.0015 + sway * w.sin(),
                );
                if p.x.hypot(p.z) < r - full - 3e-4 && (p - c).norm() > 0.0 {
                    bubbles.push(one(p, full));
                }
            }
        }
    }
    // Froth: a bubble lasts some seconds on vinegar, held by the protein of the shell.
    let froths = ((gas / volume) * 6.0 * smooth(0.0, 8.0, cx.time)).min(2500.0) as u32;
    for i in 0..froths {
        let u = |k| rng.uniform_f64(i, 2, k);
        // They gather at the wall.
        let size = full * (0.6 + 1.1 * u(0) * u(0));
        let q = (r - size - 2e-4) - 0.012 * u(1).powi(3);
        let a = 2.0 * PI * u(2);
        let climb = 0.0031 * (-(r - q) / 2.7e-3).exp();
        froth.push(one(v(q * a.cos(), level + climb, q * a.sin()), size));
    }
    let sphere = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 12), true)?;
    if !bubbles.is_empty() {
        let m = liquid(plain("gas", 1.000_45), Some(still("water")?), None);
        parts.push(herd(vec![sphere], bubbles, m));
    }
    if !froth.is_empty() {
        let mut dome = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 14);
        dome.map(|p| v(p.x, p.y.max(0.0), p.z));
        let film = bare(vec![layer(|_| 1.334, ScalarField::Uniform(2.0e-6))]);
        parts.push(herd(vec![shared(dome, true)?], froth, film));
    }
    super::nook(cx, parts.into())
}

pub(super) const FIZZING_ACID: Phenomenon = Phenomenon {
    id: "fizzing_acid",
    label: "酢の中で泡を出す卵の殻",
    group: Group::Matter,
    terms: &["PH-11-007"],
    about: "殻の炭酸カルシウムが酢の酸と反応して二酸化炭素になる。出る気体は水素イオンの濃さに比例し、殻に付いた粒は時間の三乗根で育って、離れて昇る。粒の場所は乱数、反応の速さは一日で殻が溶けることから決めた代表値",
    inputs: &[
        input("acid", "酢酸の濃さ", "mol/L", 0.80, 0.01, 3.0),
        SEED,
        super::BACKDROP,
    ],
    duration: Some(120.0),
    view: View::new(
        [0.020, 0.140, 0.245],
        [0.000, 0.080, 0.000],
        30.0,
        super::CLOUDY,
    ),
    build: fizzing_acid,
};

// ---------------------------------------------------------------- mug

/// Temperature (°C) on the outside of a mug at the height `above` the level of the drink, `seconds` after
/// the drink of `hot` °C was poured in.
fn outside(above: f64, seconds: f64, hot: f64, room: f64) -> f64 {
    // Stoneware 4 mm thick, 1.5 W/(m K), 7·10⁻⁷ m²/s; 0.3 litres lose heat to the room with a time constant of
    // 45 minutes.
    let (k, thick, diffusivity, loss) = (1.5, 0.004, 7.0e-7, 11.0);
    let drink = room + (hot - room) * (-seconds / 2700.0).exp();
    // Outer face: the balance of conduction and loss, reached after the heat has crossed the wall.
    let face = drink - (drink - room) * loss * thick / k / (1.0 + loss * thick / k);
    let crossed =
        1.0 - (4.0 / PI) * (-(PI * PI) * diffusivity * seconds / (4.0 * thick * thick)).exp();
    // Above the drink the wall is a cooling fin; the heat first has to climb.
    let fin = (k * thick / (2.0 * loss))
        .sqrt()
        .min((4.0 * diffusivity * seconds).sqrt().max(1e-5));
    room + (face - room) * crossed.max(0.0) * (-(above.max(0.0)) / fin).exp()
}

/// Share of the dye that has lost its colour. Leuco dyes switch over a few kelvins: 330 kJ/mol (unverified).
///
/// Terms: PH-11-056
fn faded(celsius: f64, switch: f64) -> Result<f64, String> {
    let h = Quantity::new(3.3e5);
    let s = 3.3e5 / (switch + 273.15);
    let _ = thermochromic_midpoint(h, s).map_err(text)?;
    thermochromic_fraction(h, s, Temperature::new(celsius + 273.15), 8.314_462_618).map_err(text)
}

fn thermochromic(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (r, high) = (0.041, 0.096);
    let level = 0.008 + (high - 0.014) * cx.get("fill") * 1e-2;
    let (hot, room, switch) = (cx.get("drink"), 20.0, cx.get("switch"));
    let table: Vec<f64> = (0..=400)
        .map(|i| {
            let y = high * f64::from(i) / 400.0;
            faded(outside(y - level, cx.time, hot, room), switch)
        })
        .collect::<Result<_, _>>()?;
    let side = Surf::grid(1100, 460, true, |u, w| {
        let ((s, c), y) = ((2.0 * PI * u).sin_cos(), high * w);
        let foot = smooth(0.0, 0.006, y);
        let q = r - 0.0035 * (1.0 - foot);
        v(q * c, y, -q * s)
    });
    // Picture under the dye: a sun over hills, twice around.
    let picture = |a: f64, y: f64| -> f64 {
        let x = (a / PI).rem_euclid(1.0) - 0.5;
        let across = x * PI * r;
        let d = across.hypot(y - 0.060);
        let hill = |s: f64, base: f64, size: f64| {
            base + size * (across * 95.0 + s).sin() + 0.4 * size * (across * 190.0 + 2.0 * s).cos()
        };
        if y < 0.006 || y > 0.0925 {
            0.0
        } else if y < hill(0.4, 0.022, 0.0045) {
            0.75
        } else if y < hill(2.6, 0.036, 0.006) {
            0.5
        } else if d < 0.0125
            || (d > 0.0155
                && d < 0.0215
                && ((y - 0.060).atan2(across) * 12.0 / (2.0 * PI)).rem_euclid(1.0) < 0.45)
        {
            1.0
        } else {
            0.25
        }
    };
    let at: Vec<[f64; 2]> = side
        .v
        .iter()
        .map(|p| {
            let q = (p.y / high * 400.0 + 3.2 * noise(seed, *p * 55.0, 3)).clamp(0.0, 399.999);
            let i = q as usize;
            let f = table[i] + (table[i + 1] - table[i]) * (q - i as f64);
            [f, picture((-p.z).atan2(p.x), p.y)]
        })
        .collect();
    let chart = |f: f64, b: f64| {
        let tones = [
            [0.80, 0.80, 0.77],
            [0.80, 0.80, 0.77],
            [0.20, 0.42, 0.40],
            [0.055, 0.20, 0.22],
            [0.80, 0.33, 0.06],
        ];
        let q = (b * 4.0).round() as usize;
        // The coloured dye lies over the picture and swallows nearly everything.
        std::array::from_fn(|k| {
            let veil = [0.020f64, 0.021, 0.026][k];
            tones[q.min(4)][k] * (veil.ln() * (1.0 - f)).exp()
        })
    };
    let coat = ground(
        0.02,
        0.03,
        1.5,
        grain(0.09, (0.03, 0.3), vec![fractal([0.02; 3], 3, 0.04, 672)]),
        vec![fractal([0.012; 3], 3, 2.0e-5, 673)],
        671,
    );
    let mut parts = charted(side, &at, chart, |_| 0, vec![coat.made()?])?;
    let mut white = Surf::lathe(
        &[
            (r, high),
            (r - 0.0004, high + 0.0012),
            (r - 0.0020, high + 0.0018),
            (r - 0.0036, high + 0.0012),
            (r - 0.0040, high),
            (r - 0.0040, 0.010),
            (r - 0.009, 0.0055),
            (0.0, 0.0055),
        ],
        200,
    );
    white.add(Surf::lathe(
        &[
            (0.0, 0.001),
            (r - 0.007, 0.001),
            (r - 0.0055, 0.0),
            (r - 0.0035, 0.0),
        ],
        160,
    ));
    let ear: Vec<V> = (0..=40)
        .map(|i| {
            let a = PI * (f64::from(i) / 40.0 - 0.5);
            v(
                r - 0.002 + 0.028 * a.cos().powf(0.8),
                0.050 + 0.029 * a.sin(),
                0.0,
            )
        })
        .collect();
    let mut handle = Surf::tube(&ear, 24, |_| 0.0050);
    handle.map(|p| v(p.x, p.y, 1.35 * p.z));
    white.add(put(handle, 0.62, 0.0, v(0.0, 0.0, 0.0)));
    parts.push(white.round(stuff::glaze([0.78, 0.78, 0.75], 0.06, 675)?)?);
    let coffee = Surf::grid(120, 30, true, |u, w| {
        let a = 2.0 * PI * u;
        let q = (r - 0.0040) * (1.0 - w);
        v(
            q * a.cos(),
            level + 0.0025 * (-(r - 0.004 - q) / 2.5e-3).exp(),
            -q * a.sin(),
        )
    });
    parts.push(coffee.round(stuff::glaze([0.022, 0.009, 0.004], 0.02, 676)?)?);
    Ok(parts.into())
}

pub(super) const THERMOCHROMIC: Phenomenon = Phenomenon {
    id: "thermochromic",
    label: "熱で絵の出るマグカップ",
    group: Group::Matter,
    terms: &["PH-11-056"],
    about: "黒い感温色素が、切り替わる温度を越えると色を失い、下の絵が見える。外側の温度は、壁を渡る熱と部屋への放熱から、飲み物の上では冷却ひれの式から計算する。色の割合は二つの状態の釣り合い。絵柄は飾り",
    inputs: &[
        input("drink", "注いだ飲み物の温度", "°C", 88.0, 0.0, 100.0),
        input("fill", "入れた量", "%", 66.0, 5.0, 95.0),
        input("switch", "色の切り替わる温度", "°C", 45.0, 20.0, 80.0),
        SEED,
    ],
    duration: Some(60.0),
    view: View::new([-0.02, 0.165, 0.27], [0.006, 0.047, 0.0], 30.0, ROOM),
    build: thermochromic,
};

// ---------------------------------------------------------------- oil and vinegar

/// Heights (m) of the clear water, the cream of drops and the clear oil, for a mixture `tall` metres high with
/// the share `oil`, `seconds` after shaking with the power `stir` (W/kg).
///
/// Terms: PH-23-006, PH-23-007
fn part(tall: f64, oil: f64, stir: f64, seconds: f64) -> Result<(f64, f64, f64, f64), String> {
    let (water, fat) = (1010.0, 915.0);
    // Largest drop that the shaking leaves; the mean is about half of it.
    let d = kolmogorov_hinze_max_diameter(
        Quantity::new(0.018),
        Density::new(water),
        Quantity::new(stir),
        0.725,
    )
    .map_err(text)?
    .value()
        * 0.5;
    let v0 = stokes_creaming_velocity(
        Length::new(0.5 * d),
        Density::new(water),
        Density::new(fat),
        Acceleration::new(9.81),
        Quantity::new(1.1e-3),
    )
    .map_err(text)?;
    let up = richardson_zaki_velocity(v0, Quantity::new(oil), 4.65)
        .map_err(text)?
        .value();
    // Drops pack to 0.70; there they join, over about 7 minutes (unverified).
    let packed = 0.70;
    let free = oil * tall * (1.0 - (-seconds / 420.0).exp());
    let least = (oil * tall - free) / packed;
    let below = (up * seconds).min(tall - free - least).max(0.0);
    Ok((below, tall - below - free, free, d))
}

fn oil_water(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x011);
    let (r, high, wall, foot) = (0.031, 0.118, 0.002, 0.006);
    let tall = 0.078;
    let oil = cx.get("oil") * 1e-2;
    let (below, cream, free, d) = part(tall, oil, cx.get("stir"), cx.time)?;
    let gold = |l: f64| 2.0 + 16.0 * ((500.0 - l) / 45.0).min(3.0).exp();
    let wine = |l: f64| 1.0 + 5.0 * ((560.0 - l) / 90.0).exp();
    let share = (oil * tall - free) / cream.max(1e-6);
    // Drops of `d` scatter mostly forwards: `(1 − g) 3 φ Q/2d` with Q = 2 and g = 0.88 (unverified). In the
    // cream light turns round within a millimetre or two: a matte body with the colour of its depth.
    let turbid = 0.12 * 3.0 * share / d;
    let milky: [f64; 3] = std::array::from_fn(|k| {
        let l = RGB[k];
        let ks = 4.0 / 3.0 * (share * gold(l) + (1.0 - share) * wine(l)) / turbid;
        1.0 + ks - (ks * ks + 2.0 * ks).sqrt()
    });
    let (water, fat, glass) = (still("water")?, plain("oil", 1.468), still("N-BK7")?);
    let layers = [
        (below, water.clone(), medium(wine, |_| 0.0, 0.0)?),
        (cream, water.clone(), medium(|_| 0.0, |_| 0.0, 0.0)?),
        (free, fat.clone(), medium(gold, |_| 0.0, 0.0)?),
    ];
    let layers: Vec<_> = layers.into_iter().filter(|l| l.0 > 4e-4).collect();
    let mut parts: Vec<Primitive> = Vec::new();
    let round = 0.004;
    let mut y = foot;
    let edge_top = foot + tall;
    for (i, (thick, body, med)) in layers.iter().enumerate() {
        let top = if i + 1 == layers.len() {
            edge_top
        } else {
            y + thick
        };
        // The layers are told apart by their place: the cream is the one that starts at `below`.
        let creamy = *thick == cream;
        // Side against the glass.
        let mut wall_line = Vec::new();
        if i == 0 {
            wall_line.push((0.0, foot));
            for k in 0..=8 {
                let (s, c) = (0.5 * PI * f64::from(k) / 8.0).sin_cos();
                wall_line.push((r - round + round * s, foot + round * (1.0 - c)));
            }
            wall_line.retain(|p| p.1 <= top);
        } else {
            wall_line.push((r, y));
        }
        wall_line.push((r, top));
        if creamy {
            let mut body = wall_line.clone();
            body.iter_mut().for_each(|p| p.0 = (p.0 - 2e-5).max(0.0));
            body.push((0.0, top));
            if i > 0 {
                body.insert(0, (0.0, y));
            }
            let mut m = ground(0.06, 0.0015, 1.33, Grain::even(0.05), Vec::new(), 681);
            m.tones = [milky.map(|c| 0.9 * c), milky]
                .map(crate::rgb::reflectance)
                .to_vec();
            let mut s = Surf::lathe(&body, 160);
            s.map(|p| {
                let inner = p.x.hypot(p.z) < 0.98 * r;
                p + v(
                    0.0,
                    if inner {
                        5.0e-4 * noise(seed + 3, p * 500.0, 2)
                    } else {
                        0.0
                    },
                    0.0,
                )
            });
            parts.push(s.round(m.made()?)?);
            y = top;
            continue;
        }
        parts.push(Surf::lathe(&wall_line, 160).round(liquid(
            body.clone(),
            Some(glass.clone()),
            Some(med.clone()),
        ))?);
        // Upper face, with bumps of drops where the cream begins or ends.
        let next = layers.get(i + 1);
        if next.is_some_and(|n| n.0 == cream) {
            // Closed by the cream itself.
            y = top;
            continue;
        }
        let bumpy = if next.is_some() { 1.0 } else { 0.0 };
        let face = Surf::grid(200, 90, true, |u, w| {
            let a = 2.0 * PI * u;
            let q = r * (1.0 - w);
            let p = v(q * a.cos(), 0.0, -q * a.sin());
            let h = bumpy * 7.0e-4 * noise(seed + i as u64, p * 420.0, 2) * smooth(0.0, 0.02, w);
            v(p.x, top + h, p.z)
        });
        let mut m = liquid(body.clone(), next.map(|n| n.1.clone()), Some(med.clone()));
        if let Some(n) = next {
            m = m.with_exterior(n.2.clone());
        }
        parts.push(face.round(m)?);
        y = top;
    }
    // Glass; its inner face is bare only above the liquid.
    let shell = [
        (0.0, 0.0),
        (r + wall - 0.0015, 0.0),
        (r + wall, 0.0015),
        (r + wall, high),
        (r + 0.75 * wall, high + 0.4 * wall),
        (r + 0.25 * wall, high + 0.4 * wall),
        (r, high),
        (r, edge_top),
    ];
    parts.push(Surf::lathe(&shell, 160).round(liquid(still("N-BK7")?, None, None))?);
    // Drops that have joined to a millimetre or more, on their way up and under the cream; drops of water
    // still sink through the oil.
    let mut fatty = Vec::new();
    let mut wet = Vec::new();
    let grow = 1.0 - (-cx.time / 200.0).exp();
    for i in 0..420u32 {
        let u = |k| rng.uniform_f64(i, 3, k);
        let size = (0.00018 + 0.0014 * u(0).powi(4)) * (0.4 + 0.6 * grow);
        let q = (r - size - 3e-4) * u(1).sqrt();
        let a = 2.0 * PI * u(2);
        let near = u(3).powi(3);
        let one = |y: f64| HerdCopy {
            mesh: 0,
            rotation: upright(v(0.0, 1.0, 0.0), 0.0),
            scale: size,
            position: v(q * a.cos(), y, q * a.sin()),
        };
        if below > 0.003 && i % 3 != 0 {
            let y = foot + below - 1.3 * size - 8e-4 - near * (below - 0.002);
            if y > foot + round + size {
                fatty.push(one(y));
            }
        } else if free > 0.003 && i % 3 == 0 {
            let y = edge_top - free + 1.3 * size + 8e-4 + near * (free - 0.002);
            if y < edge_top - size - 3e-4 {
                wet.push(one(y));
            }
        }
    }
    let sphere = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 14), true)?;
    if !fatty.is_empty() {
        let m = liquid(
            fat.clone(),
            Some(water.clone()),
            Some(medium(gold, |_| 0.0, 0.0)?),
        )
        .with_exterior(medium(wine, |_| 0.0, 0.0)?);
        parts.push(herd(vec![sphere.clone()], fatty, m));
    }
    if !wet.is_empty() {
        let m = liquid(water, Some(fat), Some(medium(wine, |_| 0.0, 0.0)?)).with_exterior(medium(
            gold,
            |_| 0.0,
            0.0,
        )?);
        parts.push(herd(vec![sphere], wet, m));
    }
    super::nook(cx, parts.into())
}

pub(super) const OIL_WATER: Phenomenon = Phenomenon {
    id: "oil_water",
    label: "振ったドレッシングが分かれる",
    group: Group::Water,
    terms: &["PH-23-006", "PH-23-007"],
    about: "振ると油が細かい滴になって白くにごり、置くと滴が浮いて、下に酢、上に油が分かれる。滴の大きさは振る強さから、浮く速さは滴の込み合いを入れた式から計算する。滴が一つになる時間は代表値、見える大きな滴の場所は乱数",
    inputs: &[
        input("oil", "油の割合", "%", 42.0, 5.0, 65.0),
        input("stir", "振る強さ", "W/kg", 25.0, 0.5, 500.0),
        SEED,
        super::BACKDROP,
    ],
    duration: Some(900.0),
    view: View::new(
        [0.020, 0.135, 0.290],
        [0.000, 0.088, 0.000],
        30.0,
        super::CLOUDY,
    ),
    build: oil_water,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The edge falls evenly, and the mass that leaves is the area times the flux.
    #[test]
    fn sugar_keeps_its_mass() {
        let (a, out) = sugar(0.015, 100.0, 25.0).unwrap();
        let (b, _) = sugar(0.015, 101.0, 25.0).unwrap();
        assert!((1000.0 * (a.powi(3) - b.powi(3)) / out - 1.0).abs() < 0.01);
        assert_eq!(sugar(0.015, 1e6, 25.0).unwrap().0, 0.0);
    }

    /// Weak acid: `[H⁺] ≈ √(K C)`, so four times the vinegar fizzes twice as fast.
    #[test]
    fn more_vinegar_fizzes_more() {
        let ratio = fizz(0.8, 20.0).unwrap() / fizz(0.2, 20.0).unwrap();
        assert!((ratio - 2.0).abs() < 0.02, "{ratio}");
    }

    #[test]
    fn the_mug_switches_where_it_is_hot() {
        assert!((faded(45.0, 45.0).unwrap() - 0.5).abs() < 1e-9);
        assert!(faded(38.0, 45.0).unwrap() < 0.1 && faded(52.0, 45.0).unwrap() > 0.9);
        assert!((outside(0.0, 0.0, 88.0, 20.0) - 20.0).abs() < 20.0);
        // Late, conduction through the wall equals the loss: k (T_d − T)/h = 11 (T − T_room).
        let (d, t) = (
            20.0 + 68.0 * (-600.0f64 / 2700.0).exp(),
            outside(0.0, 600.0, 88.0, 20.0),
        );
        assert!((1.5 / 0.004 * (d - t) / (11.0 * (t - 20.0)) - 1.0).abs() < 1e-6);
    }

    /// Oil is neither made nor lost, and it all ends on top.
    #[test]
    fn dressing_parts() {
        for t in [0.0, 60.0, 600.0, 1e5] {
            let (below, cream, free, _) = part(0.078, 0.42, 25.0, t).unwrap();
            assert!((below + cream + free - 0.078).abs() < 1e-12 && cream > -1e-12);
        }
        let (below, _, free, d) = part(0.078, 0.42, 25.0, 1e5).unwrap();
        assert!((free - 0.42 * 0.078).abs() < 1e-6 && (below - 0.58 * 0.078).abs() < 1e-6);
        assert!((5e-5..1e-3).contains(&d), "{d}");
    }
}
