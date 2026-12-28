//! Ways to part a mixture: shaking out with a second liquid, a column of resin, a still, and hot water on
//! leaves.

use std::f64::consts::PI;

use echo_chem::separations::{
    bubble_temperature, extraction_state, ion_exchange_equilibrium, leaching_fraction,
    modified_raoult,
};
use echo_core::rng::Rng;
use echo_core::units::Quantity;

use super::kit::{
    BACKDROP, Bench, CLOUDY, Fill, SEED, TOP, Vessel, ball, bands, bench, bent, bottles, curve,
    dyed, index, join, many, medium, mix, moved, pipe, put, set, smooth, stand, stopper, text,
    thermometer, water,
};
use crate::gallery::View;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::{Cx, Group, Parts, Phenomenon, input};

const UP: V = V {
    x: 0.0,
    y: 1.0,
    z: 0.0,
};

// ---------------------------------------------------------------- funnel

/// Iodine in water (mol/L), share of hexane over water at equilibrium (35, laboratory sheet of Mount Saint Mary's
/// University).
const PARTITION: f64 = 35.0;

fn in_water(molar: f64) -> impl Fn(f64) -> f64 + use<> {
    // Strengths and widths of the bands of iodine are unverified.
    bands(&[(746.0, 460.0, 42.0)], molar)
}

fn in_hexane(molar: f64) -> impl Fn(f64) -> f64 + use<> {
    bands(&[(900.0, 522.0, 34.0)], molar)
}

/// Iodine left in the water and gone to the hexane, mol/L, for equal volumes.
///
/// Terms: PH-11-045
pub(super) fn shaken(molar: f64, share: f64) -> Result<(f64, f64), String> {
    let s = extraction_state(molar, 1.0, share, PARTITION, 1).map_err(text)?;
    Ok((s.aqueous, s.organic / share))
}

fn separating_funnel(cx: &Cx) -> Result<Parts, String> {
    let (molar, share) = (cx.get("iodine") * 1e-3, cx.get("hexane"));
    let base = 0.150;
    let funnel = Vessel::new(
        &[
            (0.0, 0.0, 0.0),
            (0.0026, 0.0, 0.001),
            (0.0036, 0.012, 0.004),
            (0.0310, 0.074, 0.022),
            (0.0240, 0.108, 0.018),
            (0.0088, 0.118, 0.006),
            (0.0088, 0.134, 0.002),
            (0.0100, 0.137, 0.0),
        ],
        0.0016,
    );
    let volume = 48e-6;
    let (low, high) = (funnel.level(volume), funnel.level(volume * (1.0 + share)));
    let (left, gone) = shaken(molar, share)?;
    let mut out = moved(
        funnel.filled(&[
            dyed(low, in_water(left))?,
            Fill {
                index: 1.375,
                medium: Some(medium(in_hexane(gone), |_| 0.0, 0.0)?),
                ..water(high)
            },
        ])?,
        v(0.0, base, 0.0),
        0.0,
    )?;
    // Stem with the tap.
    out.primitives.push(pipe(
        &[
            v(0.0, base - 0.062, 0.0),
            v(0.0, base - 0.03, 0.0),
            v(0.0, base - 0.0005, 0.0),
        ],
        0.0042,
        0.0024,
    )?);
    let mut tap = put(
        stopper((0.0062, 0.0074), 0.030, -0.015),
        0.35,
        0.5 * PI,
        v(0.0, base - 0.018, 0.0),
    );
    tap.add(put(
        Surf::block(v(-0.0045, 0.0155, -0.016), v(0.0045, 0.0205, 0.016), 0.0015),
        0.35,
        0.5 * PI,
        v(0.0, base - 0.018, 0.0),
    ));
    out.primitives
        .push(tap.with(stuff::glaze([0.66, 0.67, 0.68], 0.3, 871)?)?);
    let mut plug = stopper((0.0082, 0.0094), 0.016, base + 0.126);
    plug.add(Surf::lathe(
        &[
            (0.0, base + 0.142),
            (0.012, base + 0.142),
            (0.0135, base + 0.146),
            (0.012, base + 0.150),
            (0.0, base + 0.150),
        ],
        48,
    ));
    out.primitives
        .push(plug.round(stuff::glaze([0.05, 0.12, 0.30], 0.2, 872)?)?);
    // The ring holds the cone where it is as wide.
    let ring = 0.0245;
    let mut y = 0.02;
    while funnel.radius(y) + funnel.wall * 1.1 < ring - 0.0028 {
        y += 2e-4;
    }
    join(
        &mut out,
        stand(
            (-0.085, -0.045),
            0.36,
            &[(v(0.0, base + y - 0.001, 0.0), ring)],
        )?,
    );
    // Below, a beaker that waits; beside it the water as it was before.
    let beaker = Vessel::beaker(0.026, 0.070);
    let mut empty = Parts::from(beaker.filled(&[])?);
    empty.primitives.push(beaker.scale(0.018, 0.050, 11, 0.3)?);
    join(&mut out, moved(empty, v(0.0, 0.0, 0.004), 0.0)?);
    let mut before = Parts::from(beaker.filled(&[dyed(beaker.level(volume), in_water(molar))?])?);
    before
        .primitives
        .push(beaker.scale(0.018, 0.050, 11, -0.2)?);
    join(&mut out, moved(before, v(0.085, 0.0, 0.010), 0.0)?);
    join(
        &mut out,
        bottles(&[(0.16, 0.16, true), (0.06, 0.13, true)])?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const SEPARATING_FUNNEL: Phenomenon = Phenomenon {
    id: "separating_funnel",
    label: "分液ろうと（ヨウ素の抽出）",
    group: Group::Matter,
    terms: &["PH-11-045"],
    about: "黄褐色のヨウ素水（右のビーカーが元の液）をヘキサンと振って置くと、ヨウ素は溶けやすい上の層へ移って紫になり、下の水はほとんど無色になる。移る割合は分配の比 35 から求める。色の帯の強さは代表値（未照合）",
    inputs: &[
        input("iodine", "元のヨウ素", "mmol/L", 1.0, 0.0, 1.3),
        input(
            "hexane",
            "ヘキサンの量（水を 1 として）",
            "1",
            0.7,
            0.05,
            1.0,
        ),
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.05, 0.22 + TOP, 0.52],
        [0.012, 0.150 + TOP, 0.0],
        36.0,
        CLOUDY,
    ),
    build: separating_funnel,
};

// ---------------------------------------------------------------- resin

/// Share of the places of the resin that hold copper, in `plates` slices from the top, after `fed` bed volumes
/// of a solution with `ratio` of the capacity of the bed per volume. Each slice comes to equilibrium with the
/// water that passes.
///
/// Terms: PH-11-040
pub(super) fn column(
    plates: usize,
    ratio: f64,
    fed: f64,
    selectivity: f64,
) -> Result<Vec<f64>, String> {
    let mut held = vec![0.0; plates];
    // The water of one slice (40 % of the bed) moves on at each step.
    let part = 0.4 / plates as f64;
    let steps = (fed / part).round() as usize;
    let slice = 1.0 / plates as f64;
    for _ in 0..steps {
        let mut dose = ratio * part;
        let all = dose;
        for h in &mut held {
            if dose < 1e-15 * all {
                break;
            }
            let s =
                ion_exchange_equilibrium(slice, *h + dose, slice - *h + all - dose, selectivity)
                    .map_err(text)?;
            *h = s.resin_a;
            dose = s.solution_a;
        }
    }
    held.iter_mut().for_each(|h| *h /= slice);
    Ok(held)
}

fn ion_exchange(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x4E5);
    let (r, base) = (0.0092, 0.105);
    let glass = Vessel::new(
        &[
            (0.0, 0.0, 0.0),
            (0.0022, 0.0, 0.0008),
            (0.0022, 0.018, 0.004),
            (r, 0.030, 0.006),
            (r, 0.205, 0.003),
            (r + 0.0016, 0.210, 0.0),
        ],
        0.0013,
    );
    let (foot, head) = (0.036, 0.150);
    let bed = PI * r * r * (head - foot);
    // Beads hold about 1.0 mol of charges in a litre of the bed; copper takes two (params, unverified).
    let fed = cx.get("rate") * 1e-6 / 60.0 * cx.time / bed;
    let ratio = 2.0 * cx.get("copper") / 1.0;
    let plates = 120;
    let held = column(
        plates,
        ratio,
        fed,
        cx.si("chem.separations.exchange_selectivity")?,
    )?;
    let level = 0.182;
    let mut one = Parts::from(glass.filled(&[
        water(head + 0.0004),
        // Above the bed stands the solution that is still to pass.
        dyed(level, bands(&[(12.0, 810.0, 95.0)], cx.get("copper")))?,
    ])?);
    // The upper face of the bed is not a boundary of light: only the colour changes there.
    let size = 0.00036;
    let tones = 9;
    let mut sorted: Vec<Vec<(V, f64, V, f64)>> = vec![Vec::new(); tones];
    // Beads against the glass, and two shells behind them that close the gaps.
    for shell in 0..3u32 {
        let q = r - size * 1.02 - f64::from(shell) * size * 1.55;
        let around = (2.0 * PI * q / (2.04 * size)) as u32;
        let rows = ((head - foot) / (1.78 * size)) as u32;
        for j in 0..rows {
            for i in 0..around {
                let u = |k| rng.uniform_f64(i + 1000 * shell, j, k);
                let a = 2.0 * PI * (f64::from(i) + 0.5 * f64::from(j % 2) + 0.35 * (u(0) - 0.5))
                    / f64::from(around);
                let y = foot + size + 1.78 * size * (f64::from(j) + 0.45 * (u(1) - 0.5));
                let q = q - 0.25 * size * u(2);
                let depth = (head - y) / (head - foot) * plates as f64;
                let share = held[(depth.max(0.0) as usize).min(plates - 1)];
                let tone = ((share * (tones - 1) as f64) + u(3) - 0.5)
                    .round()
                    .clamp(0.0, (tones - 1) as f64);
                sorted[tone as usize].push((
                    v(q * a.cos(), y, q * a.sin()),
                    size * (0.82 + 0.26 * u(4)),
                    UP,
                    0.0,
                ));
            }
        }
    }
    // Flat top of the bed.
    for i in 0..1400u32 {
        let u = |k| rng.uniform_f64(i, 77_777, k);
        let (q, a) = ((r - 1.1 * size) * u(0).sqrt(), 2.0 * PI * u(1));
        let tone = (held[0] * (tones - 1) as f64).round() as usize;
        sorted[tone].push((
            v(q * a.cos(), head - size * (0.3 + 1.6 * u(2)), q * a.sin()),
            size,
            UP,
            0.0,
        ));
    }
    let bead = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 7);
    for (k, list) in sorted.into_iter().enumerate() {
        if !list.is_empty() {
            // Amber beads turn green-blue with copper (colours seen, not measured).
            let c = mix(
                [0.46, 0.235, 0.060],
                [0.020, 0.190, 0.235],
                k as f64 / (tones - 1) as f64,
            );
            one.primitives
                .push(many(bead.clone(), true, list, stuff::glaze(c, 0.12, 881)?)?);
        }
    }
    // Plug of wool that holds the beads.
    one.primitives.push(
        Surf::lathe(
            &[
                (0.0, 0.0300),
                (0.0085, 0.0315),
                (r - 0.0002, 0.0335),
                (r - 0.0002, foot),
                (0.0, foot),
            ],
            60,
        )
        .round(stuff::leaf_of_paper([0.82, 0.82, 0.80], 882)?)?,
    );
    let mut out = moved(one, v(0.0, base, 0.0), 0.0)?;
    let tap = put(
        stopper((0.0045, 0.0052), 0.022, -0.011),
        0.4,
        0.5 * PI,
        v(0.0, base + 0.010, 0.0),
    );
    out.primitives
        .push(tap.round(stuff::glaze([0.66, 0.67, 0.68], 0.3, 883)?)?);
    join(
        &mut out,
        stand(
            (-0.070, -0.035),
            0.35,
            &[
                (v(0.0, base + 0.176, 0.0), 0.0135),
                (v(0.0, base + 0.070, 0.0), 0.0135),
            ],
        )?,
    );
    let beaker = Vessel::beaker(0.026, 0.070);
    let passed = 25e-6 + cx.get("rate") * 1e-6 / 60.0 * cx.time;
    let mut below = Parts::from(beaker.filled(&[water(beaker.level(passed))])?);
    below.primitives.push(beaker.scale(0.018, 0.050, 11, 0.3)?);
    let drop = 0.0019;
    let fall = (cx.time * cx.get("rate") / 60.0 / 0.029).fract();
    let y = base - 0.004 - 0.045 * fall * fall;
    out.primitives.push(
        ball(v(0.0, y, 0.0), v(drop, 1.05 * drop, drop), 24)
            .round(super::kit::face(super::kit::WATER, 1.0))?,
    );
    join(&mut out, moved(below, v(0.0, 0.0, 0.0), 0.0)?);
    let source = Vessel::beaker(0.026, 0.070);
    let mut feed = Parts::from(source.filled(&[dyed(
        source.level(52e-6),
        bands(&[(12.0, 810.0, 95.0)], cx.get("copper")),
    )?])?);
    feed.primitives.push(source.scale(0.018, 0.050, 11, -0.2)?);
    join(&mut out, moved(feed, v(0.080, 0.0, 0.010), 0.0)?);
    join(&mut out, bottles(&[(0.17, 0.16, true)])?);
    bench(cx, out, Bench::White)
}

pub(super) const ION_EXCHANGE: Phenomenon = Phenomenon {
    id: "ion_exchange",
    label: "イオン交換樹脂の色の帯",
    group: Group::Matter,
    terms: &["PH-11-040"],
    about: "琥珀色の樹脂の粒を詰めた管に、右のビーカーの青い銅の液を上から流す。銅イオンが樹脂のイオンと入れ替わって留まり、青緑の帯が上から下りてくる。落ちる水には銅がない。帯の進みは、薄い層ごとの交換の平衡を順に解いて求める。粒の並びは乱数、粒の色は見た目から決めた値、容量と選択性は代表値（未照合）",
    inputs: &[
        input("copper", "銅の濃さ", "mol/L", 0.10, 0.005, 0.5),
        input("rate", "流す速さ", "mL/min", 5.0, 0.1, 30.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(1800.0),
    view: View::new(
        [0.05, 0.22 + TOP, 0.50],
        [0.015, 0.145 + TOP, 0.0],
        40.0,
        CLOUDY,
    ),
    build: ion_exchange,
};

// ---------------------------------------------------------------- still

/// Interaction of alcohol and water (Margules), fitted in `echo-chem` to the azeotrope at 78.15 °C.
const MARGULES: (f64, f64) = (1.232, 1.002);
const ATMOSPHERE: f64 = 101_325.0;
/// Molar volumes, m³/mol.
const WET: (f64, f64) = (58.4e-6, 18.05e-6);

/// Mole fraction of alcohol for a share of the volume (without the contraction on mixing, up to 4 %).
fn moles(volume: f64) -> f64 {
    let (a, b) = (volume / WET.0, (1.0 - volume) / WET.1);
    a / (a + b)
}

/// Boiling point (°C) of the mole fraction `x`, and the fraction in its vapour.
///
/// Terms: PH-11-046, PH-11-047
pub(super) fn vapour(x: f64) -> Result<(f64, f64), String> {
    let (a, b) = MARGULES;
    let t = bubble_temperature(x, Quantity::new(ATMOSPHERE), a, b)
        .map_err(text)?
        .value()
        - 273.15;
    Ok((t, modified_raoult(x, t, a, b).map_err(text)?.1))
}

/// Simple still: amounts (mol) of alcohol and water left and driven over when `gone` mol have boiled off.
///
/// Terms: PH-11-046
pub(super) fn still(alcohol: f64, water: f64, gone: f64) -> Result<[f64; 4], String> {
    let steps = 200;
    let d = gone.min(0.95 * (alcohol + water)) / f64::from(steps);
    let (mut a, mut w) = (alcohol, water);
    for _ in 0..steps {
        let y = vapour((a / (a + w)).max(1e-9))?.1;
        // Middle of the step.
        let (am, wm) = (a - 0.5 * d * y, w - 0.5 * d * (1.0 - y));
        let y = vapour((am / (am + wm)).max(1e-9))?.1;
        a = (a - d * y).max(0.0);
        w -= d * (1.0 - y);
    }
    Ok([a, w, alcohol - a, water - w])
}

fn distillation(cx: &Cx) -> Result<Parts, String> {
    let charge = 150e-6;
    let x = moles(cx.get("alcohol") / 100.0);
    let mean = x * WET.0 + (1.0 - x) * WET.1;
    // About 41 kJ boil off one mole of either.
    let gone = cx.get("heat") * cx.time / 41.0e3;
    let [a, w, da, dw] = still(charge / mean * x, charge / mean * (1.0 - x), gone)?;
    let (celsius, _) = vapour(a / (a + w))?;
    let flask = Vessel::new(
        &{
            let r = 0.0385;
            let mut p: Vec<(f64, f64, f64)> = (0..=24)
                .map(|i| {
                    let t = 0.91 * PI * f64::from(i) / 24.0;
                    (r * t.sin(), 0.0016 + r - r * t.cos(), 0.0)
                })
                .collect();
            p.push((0.0095, 0.0800, 0.002));
            p.push((0.0095, 0.1040, 0.001));
            p.push((0.0112, 0.1055, 0.0));
            p
        },
        0.0016,
    );
    let place = v(-0.115, 0.048, 0.0);
    let left = a * WET.0 + w * WET.1;
    // Red wine: the colour stays behind and gets denser as the flask empties (absorption of a young wine,
    // unverified).
    let dense = charge / left;
    let wine = move |l: f64| {
        dense
            * (330.0 * (-0.5 * ((l - 520.0) / 45.0).powi(2)).exp()
                + 280.0 * (-((l - 380.0) / 75.0).max(0.0)).exp())
    };
    let mut one = Parts::from(flask.filled(&[dyed(flask.level(left), wine)?])?);
    // Boiling: bubbles from the bottom and a ring of them at the wall.
    let rng = Rng::new(5, 0xB01);
    if cx.get("heat") > 1.0 {
        let level = flask.level(left);
        let mut list = Vec::new();
        for i in 0..260u32 {
            let u = |k| rng.uniform_f64(i, 1, k);
            let s = 0.0008 + 0.0016 * u(0) * u(0);
            let q = (flask.radius(level) - s - 0.0006) * u(1).powf(0.35);
            let t = 2.0 * PI * u(2);
            list.push((v(q * t.cos(), level + 0.2 * s, q * t.sin()), s, UP, 0.0));
        }
        let mut dome = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 12);
        dome.map(|p| v(p.x, p.y.max(0.0), p.z));
        let film = crate::surfaces::bare(vec![crate::surfaces::layer(
            |_| 1.334,
            echo_light::integrator::extended::ScalarField::Uniform(1.5e-6),
        )]);
        one.primitives.push(many(dome, true, list, film)?);
    }
    let mut out = moved(one, place, 0.0)?;
    // Heating mantle.
    // Its bowl follows the flask up to 24 mm below the widest place.
    let bowl = 0.0408;
    let mut profile = vec![
        (0.0, 0.0),
        (0.048, 0.0),
        (0.052, 0.004),
        (0.052, 0.058),
        (0.048, 0.063),
        (0.036, 0.0640),
    ];
    profile.extend((0..=16).map(|i| {
        let r: f64 = 0.0330 * (1.0 - f64::from(i) / 16.0);
        (r, place.y + 0.0401 - (bowl * bowl - r * r).sqrt() - 0.0003)
    }));
    let mantle = Surf::lathe(&profile, 90);
    let mut mantle = mantle;
    mantle.map(|p| p + v(place.x, 0.0, 0.0));
    out.primitives
        .push(mantle.round(stuff::glaze([0.10, 0.13, 0.17], 0.45, 891)?)?);
    // Head: a tube on the neck with a stopper and thermometer, and an arm to the condenser.
    let neck = place.y + 0.090;
    let top = place.y + 0.172;
    let arm = v(place.x, place.y + 0.142, 0.0);
    out.primitives.push(pipe(
        &(0..=12)
            .map(|i| v(place.x, neck + (top - neck) * f64::from(i) / 12.0, 0.0))
            .collect::<Vec<_>>(),
        0.0092,
        0.0078,
    )?);
    let slope = v(0.94, -0.342, 0.0);
    let at = |s: f64| arm + slope * s;
    let mut run: Vec<V> = (0..=30)
        .map(|i| at(0.0092 + 0.232 * f64::from(i) / 30.0))
        .collect();
    let end = run[30];
    run.extend(
        curve(
            &[
                end,
                end + v(0.016, -0.008, 0.0),
                end + v(0.022, -0.026, 0.0),
                end + v(0.022, -0.046, 0.0),
            ],
            8,
        )
        .into_iter()
        .skip(1),
    );
    out.primitives.push(pipe(&run, 0.0056, 0.0044)?);
    // Jacket with cooling water between the two tubes, drawn as its outer face over water.
    let jacket: Vec<V> = (0..=20)
        .map(|i| at(0.056 + 0.140 * f64::from(i) / 20.0))
        .collect();
    let long = 0.140;
    let glass = index("N-BK7")?;
    let coat = Surf::lathe(
        &[
            (0.0057, 0.0),
            (0.010, 0.0006),
            (0.0128, 0.004),
            (0.0128, long - 0.004),
            (0.010, long - 0.0006),
            (0.0057, long),
        ],
        64,
    );
    out.primitives
        .push(bent(coat, &jacket).round(super::kit::face(glass, 1.0))?);
    let bore = Surf::lathe(
        &[
            (0.0058, 0.0014),
            (0.0092, 0.0020),
            (0.0114, 0.0048),
            (0.0114, long - 0.0048),
            (0.0092, long - 0.0020),
            (0.0058, long - 0.0014),
        ],
        64,
    );
    out.primitives
        .push(bent(bore, &jacket).round(super::kit::face(super::kit::WATER, glass))?);
    // Hoses for the cooling water.
    let across = slope.cross(v(0.0, 0.0, 1.0));
    for (s, down) in [(0.070, false), (0.182, true)] {
        let foot = at(s)
            + across
                * if down { 0.0125 } else { -0.0125 }
                * if across.y > 0.0 { -1.0 } else { 1.0 };
        let d = if down { -1.0 } else { 1.0 };
        let hose = if down {
            curve(
                &[
                    foot,
                    foot + v(0.0, -0.03, 0.0),
                    foot + v(-0.03, -0.10, -0.05),
                    v(foot.x - 0.03, 0.0052, -0.14),
                    v(foot.x + 0.10, 0.0052, -0.24),
                ],
                14,
            )
        } else {
            curve(
                &[
                    foot,
                    foot + v(0.0, 0.025 * d, 0.0),
                    foot + v(0.05, 0.055, -0.05),
                    foot + v(0.12, -0.05, -0.12),
                    v(foot.x + 0.17, 0.0052, -0.20),
                ],
                14,
            )
        };
        out.primitives
            .push(Surf::tube(&hose, 20, |_| 0.0046).round(stuff::glaze(
                [0.50, 0.23, 0.10],
                0.4,
                892,
            )?)?);
    }
    let mut cork = stopper((0.0076, 0.0098), 0.016, top - 0.008);
    cork.map(|p| p + v(place.x, 0.0, 0.0));
    out.primitives
        .push(cork.round(stuff::glaze([0.12, 0.025, 0.018], 0.5, 893)?)?);
    let shown = if gone > 0.0 { celsius } else { 20.0 };
    join(
        &mut out,
        set(
            thermometer(shown)?,
            0.0,
            0.0,
            v(place.x, arm.y - 0.010, 0.0),
        )?,
    );
    // Receiver.
    let tall = Vessel::new(
        &[
            (0.0, 0.006, 0.0),
            (0.0115, 0.006, 0.002),
            (0.0115, 0.112, 0.002),
            (0.0130, 0.115, 0.0),
        ],
        0.0014,
    );
    let got = da * WET.0 + dw * WET.1;
    let fills = if got > 0.2e-6 {
        vec![Fill {
            index: 1.355,
            ..water(tall.level(got))
        }]
    } else {
        Vec::new()
    };
    let mut cylinder = Parts::from(tall.filled(&fills)?);
    cylinder.primitives.push(tall.scale(0.016, 0.100, 21, 0.2)?);
    let foot = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.026, 0.0),
            (0.027, 0.002),
            (0.024, 0.0045),
            (0.0129, 0.0062),
            (0.0, 0.0062),
        ],
        72,
    );
    cylinder
        .primitives
        .push(foot.round(super::kit::face(glass, 1.0))?);
    let last = run[run.len() - 1];
    let drip = v(last.x, 0.0, 0.0);
    if got > 0.0 {
        out.primitives.push(
            ball(last + v(0.0, -0.0012, 0.0), v(0.0018, 0.0024, 0.0018), 20)
                .round(super::kit::face(1.355, 1.0))?,
        );
    }
    join(&mut out, moved(cylinder, drip, 0.0)?);
    join(
        &mut out,
        stand(
            (place.x - 0.055, -0.075),
            0.32,
            &[(v(place.x, place.y + 0.098, 0.0), 0.0132)],
        )?,
    );
    let hold = at(0.126);
    join(
        &mut out,
        stand(
            (hold.x + 0.01, -0.090),
            0.27,
            &[(v(hold.x, hold.y, hold.z), 0.0148)],
        )?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const DISTILLATION: Phenomenon = Phenomenon {
    id: "wine_distillation",
    label: "赤ワインの蒸留",
    group: Group::Matter,
    terms: &["PH-11-046"],
    about: "赤ワインを沸かすと、水より蒸発しやすいアルコールの多い蒸気が出て、冷却管で無色の液に戻る。色素は残ってフラスコの液は濃くなる。温度計の値と、たまる量は、混ざった液の沸点と蒸気の組成（修正ラウール則）から順に求める。ワインの色の強さは代表値（未照合）。冷却管の中の水滴は描いていない",
    inputs: &[
        input("alcohol", "ワインのアルコール", "vol%", 12.0, 1.0, 60.0),
        input("heat", "熱", "W", 120.0, 0.0, 400.0),
        BACKDROP,
    ],
    duration: Some(480.0),
    view: View::new(
        [0.03, 0.20 + TOP, 0.56],
        [0.000, 0.125 + TOP, 0.0],
        36.0,
        CLOUDY,
    ),
    build: distillation,
};

// ---------------------------------------------------------------- azeotrope

/// Density (kg/m³) of a mixture with the mole fraction `x` of alcohol, at 20 °C and without the contraction.
pub(super) fn density(x: f64) -> f64 {
    (x * 0.046_07 + (1.0 - x) * 0.018_015) / (x * WET.0 + (1.0 - x) * WET.1)
}

/// Fraction after `passes` distillations of which only the first drops are kept.
///
/// Terms: PH-11-047
pub(super) fn again(x: f64, passes: u32) -> Result<f64, String> {
    (0..passes).try_fold(x, |x, _| Ok(vapour(x)?.1))
}

/// Mass (kg) of the hydrometer, volume of its body (m³) and radius of its stem (m): the stem sinks to its middle
/// in a density of 880 kg/m³.
const FLOAT: (f64, f64, f64) = (7.0e-3, 7.05e-6, 0.0030);

/// Length of the stem (m) under the surface.
///
/// Terms: PH-11-047
pub(super) fn sunk(density: f64) -> f64 {
    (FLOAT.0 / density - FLOAT.1) / (PI * FLOAT.2 * FLOAT.2)
}

fn azeotrope(cx: &Cx) -> Result<Parts, String> {
    let x = moles(cx.get("alcohol") / 100.0);
    let mut out = Parts::default();
    let glass = index("N-BK7")?;
    for (i, passes) in [0u32, 1, 2, 4, 12, 40].into_iter().enumerate() {
        let stem = sunk(density(again(x, passes)?));
        let level = 0.150;
        let tall = Vessel::new(
            &[
                (0.0, 0.006, 0.0),
                (0.0165, 0.006, 0.002),
                (0.0165, 0.182, 0.002),
                (0.0180, 0.185, 0.0),
            ],
            0.0015,
        );
        let mut tall = tall;
        tall.hole = FLOAT.2;
        let mut one = Parts::from(tall.filled(&[Fill {
            index: 1.36,
            ..water(level)
        }])?);
        let foot = Surf::lathe(
            &[
                (0.0, 0.0),
                (0.030, 0.0),
                (0.031, 0.002),
                (0.028, 0.0045),
                (0.018, 0.0062),
                (0.0, 0.0062),
            ],
            72,
        );
        one.primitives
            .push(foot.round(super::kit::face(glass, 1.0))?);
        // Hydrometer: weight of lead shot, body, stem with a paper scale inside. The glass is drawn as gloss.
        let neck = level - stem;
        let r = 0.0085;
        let body = FLOAT.1 / (PI * r * r);
        let shape = Surf::lathe(
            &[
                (0.0, neck - body - 0.008),
                (0.0035, neck - body - 0.007),
                (r - 0.002, neck - body),
                (r, neck - body + 0.004),
                (r, neck - 0.008),
                (r - 0.0015, neck - 0.004),
                (FLOAT.2, neck + 0.001),
                (FLOAT.2, neck + 0.074),
                (0.0, neck + 0.0755),
            ],
            48,
        );
        one.primitives
            .push(shape.round(stuff::glaze([0.70, 0.69, 0.60], 0.04, 901)?)?);
        let shot = Surf::lathe(
            &[
                (0.0, neck - body - 0.0081),
                (0.0036, neck - body - 0.0071),
                (r - 0.0019, neck - body - 0.0001),
                (r + 1e-4, neck - body + 0.004),
                (r + 1e-4, neck - body + 0.008),
                (0.0, neck - body + 0.008),
            ],
            48,
        );
        one.primitives
            .push(shot.round(stuff::glaze([0.09, 0.09, 0.10], 0.15, 902)?)?);
        let (mut black, mut red) = (Surf::default(), Surf::default());
        for k in 0..=24u32 {
            let y = neck + 0.004 + 0.0026 * f64::from(k);
            let half = if k % 4 == 0 { 1.1 } else { 0.6 };
            let line = Surf::grid(12, 1, false, |a, b| {
                let t = 0.5 * PI - half * (2.0 * a - 1.0);
                let q = FLOAT.2 + 4e-5;
                v(q * t.cos(), y + 0.0004 * (b - 0.5), q * t.sin())
            });
            if k % 12 == 0 {
                red.add(line)
            } else {
                black.add(line)
            }
        }
        one.primitives
            .push(black.with(stuff::glaze([0.02, 0.02, 0.02], 0.5, 903)?)?);
        one.primitives
            .push(red.with(stuff::glaze([0.55, 0.02, 0.02], 0.5, 904)?)?);
        join(
            &mut out,
            moved(
                one,
                v(0.066 * (i as f64 - 2.5), 0.0, 0.0),
                0.12 * i as f64 - 0.3,
            )?,
        );
    }
    bench(cx, out, Bench::Wood)
}

pub(super) const AZEOTROPE: Phenomenon = Phenomenon {
    id: "azeotrope_hydrometers",
    label: "蒸留の限り（共沸）と浮きばかり",
    group: Group::Matter,
    terms: &["PH-11-047"],
    about: "左から、元の酒、一回、二回、四回、十二回、四十回蒸留した液に浮きばかりを浮かべた。アルコールが増えて軽くなると深く沈むが、共沸の組成（体積でおよそ 96 %）より濃くはならないので、右の方は同じ深さで止まる。各回の始めの蒸気だけを集めたとして、修正ラウール則で組成を、釣り合いで沈む深さを求める。式の定数は共沸の測定値に合わせてあり、共沸そのものの予言ではない。混ぜたときの体積の縮みは無視",
    inputs: &[
        input("alcohol", "元の酒のアルコール", "vol%", 12.0, 1.0, 60.0),
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.05, 0.21 + TOP, 0.45],
        [0.004, 0.110 + TOP, 0.0],
        40.0,
        CLOUDY,
    ),
    build: azeotrope,
};

// ---------------------------------------------------------------- tea

/// Share of the soluble part that has left the leaves after `seconds` in water of `celsius`.
///
/// Terms: PH-11-048
pub(super) fn drawn(seconds: f64, celsius: f64, half: f64) -> Result<f64, String> {
    // Diffusion in the wet leaf: 1.2·10⁻¹⁰ m²/s at 90 °C (order of measured values, unverified), with the
    // viscosity of water: 2 % per kelvin.
    let d = 1.2e-10 * (0.02 * (celsius - 90.0)).exp();
    if seconds <= 0.0 {
        return Ok(0.0);
    }
    leaching_fraction(d * seconds / (half * half), 400).map_err(text)
}

fn tea(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7EA);
    let glass = Vessel::new(
        &[
            (0.0, 0.004, 0.0),
            (0.030, 0.004, 0.010),
            (0.037, 0.090, 0.003),
            (0.0385, 0.094, 0.0),
        ],
        0.0024,
    );
    let level = 0.078;
    let half = 2.5e-4;
    let share = drawn(cx.time, cx.get("water"), half)?;
    let mut one = Parts::from(glass.filled(&[water(level)])?);
    // The brew is heavier than the water. It lies over the leaves and rises only where the warm water stirs it:
    // the depth of the layer grows with the root of the time.
    let depth = 0.008 + 0.0021 * cx.time.sqrt();
    let whole = glass.holds(level);
    let mean: f64 = {
        let n = 400;
        (0..n)
            .map(|i| {
                let y = 0.004 + (level - 0.004) * (f64::from(i) + 0.5) / f64::from(n);
                let q = glass.radius(y);
                PI * q * q * (-((y - 0.004) / depth).powi(2)).exp() * (level - 0.004) / f64::from(n)
            })
            .sum::<f64>()
            / whole
    };
    one.volumes.push(glass.murk(
        (0.003, level + 0.004),
        120,
        |p: V| {
            if p.y > level - 0.0002 {
                return 0.0;
            }
            let t = 0.02 * cx.time;
            let q = v(p.x * 60.0, p.y * 38.0 - t, p.z * 60.0);
            let lift = 0.030 * noise(seed, q, 3) + 0.012 * noise(seed + 1, q * 3.0, 3);
            let still = smooth(level, level - 0.02, p.y);
            share / mean * (-((p.y - 0.004 + lift * still).max(0.0) / depth).powi(2)).exp()
        },
        // Black tea at drinking strength (unverified): the blue goes first.
        |l| 95.0 * (-(l - 450.0) / 58.0).exp(),
        |_| 0.6,
        0.0,
    )?);
    // Rolled leaves: most have sunk.
    let mut shapes: Vec<Surf> = Vec::new();
    for k in 0..6u32 {
        let u = |q| rng.uniform_f64(k, 3, q);
        let long = 0.006 + 0.005 * u(0);
        let path: Vec<V> = (0..=10)
            .map(|i| {
                let t = f64::from(i) / 10.0 - 0.5;
                v(
                    long * t,
                    0.0016 * (4.0 * t + 6.0 * u(1)).sin(),
                    0.0013 * (6.0 * t + 6.0 * u(2)).cos(),
                )
            })
            .collect();
        shapes.push(Surf::tube(&path, 7, |i| {
            0.0007
                * (1.0 - (f64::from(i as u32) / 5.0 - 1.0).powi(4) * 0.75)
                * (1.0 + 0.35 * noise(seed + 9, v(i as f64 * 0.8, u(3) * 9.0, 0.0), 2))
        }));
    }
    let mut lists: Vec<Vec<(V, f64, V, f64)>> = vec![Vec::new(); shapes.len()];
    for i in 0..520u32 {
        let u = |k| rng.uniform_f64(i, 4, k);
        let floats = i % 14 == 0;
        let y = if floats {
            level - 0.0004
        } else {
            0.0052 + 0.011 * u(2) * u(2)
        };
        let q = (glass.radius(y) - 0.0062) * u(0).sqrt();
        let a = 2.0 * PI * u(1);
        let tilt = if floats { 0.08 } else { 0.5 };
        lists[(i % 6) as usize].push((
            v(q * a.cos(), y, q * a.sin()),
            0.8 + 0.35 * u(3),
            v(tilt * (u(4) - 0.5), 1.0, tilt * (u(5) - 0.5)),
            2.0 * PI * u(6),
        ));
    }
    for (s, l) in shapes.into_iter().zip(lists) {
        one.primitives.push(many(
            s,
            true,
            l,
            stuff::glaze([0.055, 0.030, 0.014], 0.35, 911)?,
        )?);
    }
    // Handle.
    let path = curve(
        &[
            v(0.0372, 0.074, 0.0),
            v(0.050, 0.078, 0.0),
            v(0.061, 0.062, 0.0),
            v(0.056, 0.036, 0.0),
            v(0.0350, 0.026, 0.0),
        ],
        12,
    );
    one.primitives
        .push(Surf::tube(&path, 24, |_| 0.0036).round(super::kit::face(index("N-BK7")?, 1.0))?);
    let saucer = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.030, 0.0),
            (0.034, 0.002),
            (0.066, 0.0095),
            (0.0675, 0.0108),
            (0.066, 0.0118),
            (0.036, 0.0050),
            (0.0, 0.0042),
        ],
        120,
    );
    let mut out = moved(one, v(0.0, 0.0044, 0.0), -0.35)?;
    out.primitives
        .push(saucer.round(stuff::glaze([0.74, 0.73, 0.70], 0.06, 912)?)?);
    // Spoon with dry leaves beside it.
    let spoon = Surf::grid(40, 24, false, |a, b| {
        let t = a * 2.0 * PI;
        let q = b;
        v(
            0.019 * q * t.cos(),
            0.0055 * q * q + 0.0012,
            -0.0135 * q * t.sin(),
        )
    });
    let mut metal = spoon;
    metal.add(Surf::tube(
        &curve(
            &[
                v(0.017, 0.006, 0.0),
                v(0.035, 0.012, 0.0),
                v(0.080, 0.007, 0.0),
                v(0.105, 0.0022, 0.0),
            ],
            10,
        ),
        14,
        |i| 0.0019 + 0.00006 * i as f64,
    ));
    let metal = put(metal, -0.5, 0.0, v(0.085, 0.0, 0.045));
    out.primitives
        .push(metal.round(crate::surfaces::metal("Cr", 0.08)?)?);
    let mut dry = Vec::new();
    for i in 0..150u32 {
        let u = |k| rng.uniform_f64(i, 6, k);
        let (q, a) = (0.011 * u(0).sqrt(), 2.0 * PI * u(1));
        dry.push((
            v(
                0.085 + q * a.cos(),
                0.0040 + 0.0045 * (1.0 - q / 0.011) * u(2),
                0.045 + 0.7 * q * a.sin(),
            ),
            0.55,
            v(0.6 * (u(3) - 0.5), 1.0, 0.6 * (u(4) - 0.5)),
            6.3 * u(5),
        ));
    }
    let leaf = Surf::tube(
        &[
            v(-0.004, 0.0, 0.0),
            v(-0.001, 0.0008, 0.0006),
            v(0.002, 0.0, 0.0),
            v(0.004, 0.0006, -0.0006),
        ],
        7,
        |i| [0.0002, 0.0007, 0.0006, 0.0002][i],
    );
    out.primitives.push(many(
        leaf,
        true,
        dry,
        stuff::glaze([0.030, 0.018, 0.010], 0.4, 913)?,
    )?);
    bench(cx, out, Bench::Wood)
}

pub(super) const TEA: Phenomenon = Phenomenon {
    id: "tea_steeping",
    label: "茶の浸出",
    group: Group::Matter,
    terms: &["PH-11-048"],
    about: "湯に沈んだ茶葉から、溶ける成分が葉の中の拡散で出てくる。出た割合は球の拡散の式で求め、濃さの合計はそれに合わせる。液は重いので底にたまり、かき混ぜないと上は薄い。層の厚さの増え方、筋の形、葉の形は決めた形と乱数。拡散係数と色の強さは代表値（未照合）",
    inputs: &[
        input("water", "湯の温度", "°C", 90.0, 5.0, 100.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(240.0),
    view: View::new(
        [0.05, 0.13 + TOP, 0.27],
        [0.012, 0.042 + TOP, 0.0],
        32.0,
        CLOUDY,
    ),
    build: tea,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-11-045
    #[test]
    fn iodine_prefers_hexane() {
        // Equal volumes: 1/36 stays.
        let (w, h) = shaken(1.0, 1.0).unwrap();
        near(w, 1.0 / 36.0, 1e-9);
        near(h / w, 35.0, 1e-9);
        let (w, h) = shaken(1.0, 0.5).unwrap();
        near(w + 0.5 * h, 1.0, 1e-9);
    }

    /// Terms: PH-11-040
    #[test]
    fn band_moves_with_what_was_fed() {
        // All copper stays on the resin until it breaks through, so the filled length is the dose.
        let held = column(120, 0.2, 2.0, 2.0).unwrap();
        near(held.iter().sum::<f64>() / 120.0, 0.4, 0.01);
        assert!(
            held[0] > 0.95 && held[119] < 1e-3,
            "{} {}",
            held[0],
            held[119]
        );
    }

    /// Terms: PH-11-046, PH-11-047
    #[test]
    fn alcohol_boils_over_first() {
        // Pure water boils at 100 °C; the azeotrope holds 89.4 mol% at 78.2 °C (handbooks).
        near(vapour(1e-9).unwrap().0, 100.0, 5e-3);
        let end = again(0.04, 60).unwrap();
        near(end, 0.894, 0.02);
        near(vapour(end).unwrap().0, 78.2, 5e-3);
        let [a, w, da, dw] = still(1.0, 20.0, 3.0).unwrap();
        near(a + da, 1.0, 1e-9);
        near(w + dw, 20.0, 1e-9);
        near(da + dw, 3.0, 1e-6);
        assert!(da / (da + dw) > 4.0 * a / (a + w));
    }

    /// Terms: PH-11-047
    #[test]
    fn hydrometer_weighs_what_it_displaces() {
        for d in [800.0, 900.0, 980.0] {
            near(
                d * (FLOAT.1 + sunk(d) * PI * FLOAT.2 * FLOAT.2),
                FLOAT.0,
                1e-12,
            );
        }
        assert!(sunk(990.0) > 0.0 && sunk(800.0) < 0.074);
    }

    /// Terms: PH-11-048
    #[test]
    fn leaves_give_quickly_at_first() {
        // Early law 6 √(Fo/π) − 3 Fo.
        let fo: f64 = 1.2e-10 * 10.0 / 6.25e-8;
        near(
            drawn(10.0, 90.0, 2.5e-4).unwrap(),
            6.0 * (fo / PI).sqrt() - 3.0 * fo,
            0.01,
        );
        assert!(drawn(600.0, 90.0, 2.5e-4).unwrap() > 0.99);
    }
}
