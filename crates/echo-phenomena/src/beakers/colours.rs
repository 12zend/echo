//! Colours that tell how far a reaction has come: the iodine clock, the blue bottle, copper with ammonia, and
//! nitrogen dioxide at three temperatures.

use echo_chem::electrochemistry::units::MolarEnergy;
use echo_chem::kinetics::gibbs::{MolarEntropy, Phase as State, SpeciesThermo};
use echo_chem::reactions::{arrhenius_rate, chemical_potential};
use echo_core::units::{Quantity, Temperature};
use echo_light::geometry::ConvexSolid;
use echo_light::geometry::irregular_cube;

use super::kit::{
    BACKDROP, Bench, CLOUDY, Fill, R, SEED, TOP, Vessel, bands, bench, bottles, dyed, join, medium,
    moved, opaque, rack, set, smooth, stopper, text, thermometer, thick, water,
};
use crate::gallery::View;
use crate::shapes::{V, noise, v};
use crate::stuff;
use crate::{Cx, Group, Parts, Phenomenon, input};

// ---------------------------------------------------------------- clock

/// Seconds until the mixture turns at `celsius`, when it takes `at20` at 20 °C.
///
/// Terms: PH-11-008, PH-11-009
pub(super) fn turning(at20: f64, energy: f64, celsius: f64) -> Result<f64, String> {
    let k = |t: f64| {
        arrhenius_rate(
            1.0,
            MolarEnergy::new(energy),
            Temperature::new(t + 273.15),
            R,
        )
        .map_err(text)
    };
    Ok(at20 * k(20.0)? / k(celsius)?)
}

/// Thiosulphate that holds the iodine back, mol/L, and all the iodine that can form.
const HELD: f64 = 1.0e-3;
const IODINE: f64 = 4.0e-3;

/// Free iodine (mol/L) at `time`: it forms at an even rate, and the first half mole per mole of thiosulphate
/// is taken away at once.
///
/// Terms: PH-11-008
pub(super) fn iodine(time: f64, turns: f64) -> f64 {
    (0.5 * HELD * (time / turns - 1.0)).clamp(0.0, IODINE)
}

fn iodine_clock(cx: &Cx) -> Result<Parts, String> {
    let energy = cx.si("chem.reactions.base_activation_energy")?;
    let (cold, hot) = (cx.get("cold"), cx.get("hot"));
    let mut out = Parts::default();
    let n = 5;
    for i in 0..n {
        let q = f64::from(i) / f64::from(n - 1);
        let celsius = cold + (hot - cold) * q;
        let free = iodine(cx.time, turning(cx.get("clock"), energy, celsius)?);
        let beaker = Vessel::beaker(0.0235, 0.066);
        let level = beaker.level(48e-6);
        // Starch with iodine: one broad band in the red (strength per iodine, unverified).
        let mut one =
            Parts::from(beaker.filled(&[dyed(level, bands(&[(4.0e4, 600.0, 80.0)], free))?])?);
        one.primitives.push(beaker.scale(0.016, 0.046, 11, 0.25)?);
        // The bulb stands at the bottom and the stem leans on the rim.
        let lean = 0.13;
        let turn = 0.5 + 0.35 * f64::from(i % 3);
        join(
            &mut one,
            set(
                thermometer(celsius)?,
                turn,
                lean,
                v(0.012 * turn.sin(), 0.005, 0.012 * turn.cos()),
            )?,
        );
        let x = 0.060 * (f64::from(i) - 2.0);
        join(
            &mut out,
            moved(one, v(x, 0.0, 0.004 * f64::from(i % 2)), 0.0)?,
        );
    }
    join(
        &mut out,
        bottles(&[
            (-0.20, 0.17, true),
            (-0.09, 0.14, false),
            (0.19, 0.16, true),
        ])?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const IODINE_CLOCK: Phenomenon = Phenomenon {
    id: "iodine_clock",
    label: "時計反応（ヨウ素とデンプン）",
    group: Group::Matter,
    terms: &["PH-11-008", "PH-11-009"],
    about: "同じ液を違う温度で同時に混ぜた。ヨウ素は一定の速さで生じるが、始めはチオ硫酸に捕まって見えず、それが尽きると急に青黒くなる。変わる時刻は活性化エネルギーで決まり、温かい右から順に変わる。温度計の赤い柱が温度。活性化エネルギーは params の代表値、色の強さと濃さも代表値（未照合）",
    inputs: &[
        input("clock", "20 °C で色が変わる時刻", "s", 60.0, 5.0, 600.0),
        input("cold", "左端の温度", "°C", 5.0, 0.0, 90.0),
        input("hot", "右端の温度", "°C", 45.0, 0.0, 90.0),
        BACKDROP,
    ],
    duration: Some(120.0),
    view: View::new(
        [0.03, 0.17 + TOP, 0.42],
        [0.0, 0.062 + TOP, 0.0],
        33.0,
        CLOUDY,
    ),
    build: iodine_clock,
};

// ---------------------------------------------------------------- blue bottle

/// Dye in the bottle, mol/m³, and oxygen that shaking leaves in the water (air at 20 °C, Henry's law).
const DYE: f64 = 0.010;
const OXYGEN: f64 = 0.28;
/// Reduction by the sugar (1/s) and oxidation by the oxygen (m³/mol/s): chosen so that the bottle stays blue for
/// about two minutes, as in class (unverified).
const REDUCE: f64 = 0.45;
const OXIDISE: f64 = 20.0;

/// Blue share of the dye and the oxygen left (mol/m³) at `time` after the shaking.
///
/// Terms: PH-11-011
pub(super) fn blue(time: f64) -> (f64, f64) {
    let slope = |b: f64, o: f64| {
        let back = OXIDISE * o * (1.0 - b);
        // Half a molecule of oxygen takes up the two electrons of one dye.
        (back - REDUCE * b, -0.5 * DYE * back)
    };
    let steps = (time.max(0.0) / 0.05).ceil().clamp(1.0, 40_000.0);
    let h = time.max(0.0) / steps;
    let (mut b, mut o) = (1.0, OXYGEN);
    for _ in 0..steps as usize {
        let k1 = slope(b, o);
        let k2 = slope(b + 0.5 * h * k1.0, o + 0.5 * h * k1.1);
        let k3 = slope(b + 0.5 * h * k2.0, o + 0.5 * h * k2.1);
        let k4 = slope(b + h * k3.0, o + h * k3.1);
        b += h / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
        o = (o + h / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1)).max(0.0);
    }
    (b, o)
}

/// Depth (m) to which the oxygen of the air reaches in water at rest: it is used up on the way in.
///
/// Terms: PH-11-011
pub(super) fn reach() -> f64 {
    (2.0 * 2.1e-9 * OXYGEN / (0.5 * DYE * REDUCE)).sqrt()
}

fn blue_bottle(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let mut out = Parts::default();
    for (i, (x, since)) in [(-0.052, cx.time), (0.052, cx.time + cx.get("rest"))]
        .into_iter()
        .enumerate()
    {
        let flask = Vessel::conical(0.041, 0.0135, 0.088, 0.122);
        let level = flask.level(130e-6);
        let (share, left) = blue(since);
        let still = since;
        let mut one = Parts::from(flask.filled(&[water(level)])?);
        one.primitives.push(flask.scale(0.030, 0.058, 8, 0.3)?);
        let deep = reach();
        let spent = left < 0.02 * OXYGEN;
        // Thin blue skin under the air; heavier than the rest, it sinks in fingers.
        let sinks = 0.030 * smooth(0.0, 400.0, still);
        one.volumes.push(flask.murk(
            (0.0, level + 0.001),
            150,
            |p: V| {
                if p.y > level - 1e-4 {
                    return 0.0;
                }
                let d = level - p.y;
                let skin = if spent {
                    let q = noise(seed + i as u64, v(p.x * 110.0, 0.0, p.z * 110.0), 3);
                    let long = sinks * smooth(0.05, 0.55, q);
                    let edge = (-(d / (deep + 0.0006)).powi(2)).exp();
                    edge.max(0.45 * smooth(long, 0.5 * long, d) * smooth(0.08, 0.35, q))
                } else {
                    0.0
                };
                share.max(skin)
            },
            // Methylene blue (strengths unverified).
            bands(&[(7.4e4, 664.0, 20.0), (3.6e4, 615.0, 30.0)], DYE * 1e-3),
            |_| 0.0,
            0.0,
        )?);
        one.primitives
            .push(stopper((0.0122, 0.0150), 0.024, 0.108).round(stuff::glaze(
                [0.12, 0.025, 0.018],
                0.5,
                861,
            )?)?);
        join(&mut out, moved(one, v(x, 0.0, 0.0), 0.0)?);
    }
    join(
        &mut out,
        bottles(&[(-0.17, 0.15, true), (0.0, 0.17, false), (0.16, 0.13, true)])?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const BLUE_BOTTLE: Phenomenon = Phenomenon {
    id: "blue_bottle",
    label: "青いびん（酸化と還元）",
    group: Group::Matter,
    terms: &["PH-11-011"],
    about: "振ると空気の酸素が溶けて色素を酸化し青くなる（左、時刻 0 に振った）。糖が還元して酸素が尽きると無色に戻る（右、先に振って置いた）。空気に触れる面だけは薄く青いままで、その厚さは酸素の拡散と消費から求める。青い筋が沈む形は乱数。二つの反応の速さは二分ほどで色が消えるように決めた代表値（未照合）",
    inputs: &[
        input("rest", "右のびんを置いた時間", "s", 600.0, 0.0, 3600.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(200.0),
    view: View::new(
        [0.02, 0.14 + TOP, 0.36],
        [0.0, 0.066 + TOP, 0.0],
        30.0,
        CLOUDY,
    ),
    build: blue_bottle,
};

// ---------------------------------------------------------------- copper and ammonia

/// State of a copper sulphate solution with ammonia, all in mol/L.
#[derive(Debug, Clone, Copy)]
pub(super) struct Copper {
    /// Copper with 0 to 4 ammonia.
    pub(super) with: [f64; 5],
    /// Hydroxide that has fallen out.
    pub(super) solid: f64,
    pub(super) ammonia: f64,
    pub(super) ammonium: f64,
}

/// Constants of the four steps of the complex: Chemistry LibreTexts, "Complex-Ion Equilibria".
const STEPS: [f64; 4] = [1.9e4, 3.9e3, 1.0e3, 1.5e2];
/// Base constant of ammonia and solubility product of the hydroxide (common tables, unverified).
const BASE: f64 = 1.8e-5;
const PRODUCT: f64 = 2.2e-20;
const KW: f64 = 1.0e-14;

/// Equilibrium of `copper` and `ammonia` mol/L.
///
/// Terms: PH-11-039
pub(super) fn copper(copper: f64, ammonia: f64) -> Copper {
    let mut beta = [1.0; 5];
    for i in 0..4 {
        beta[i + 1] = beta[i] * STEPS[i];
    }
    let bisect = |f: &dyn Fn(f64) -> f64, mut a: f64, mut b: f64| {
        // Falling function of a logarithm.
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if f(m) > 0.0 {
                a = m;
            } else {
                b = m;
            }
        }
        (0.5 * (a + b)).exp()
    };
    let state = |a: f64| -> Copper {
        let sum: f64 = (0..5).map(|n| beta[n] * a.powi(n as i32)).sum();
        // Charge: every two hydroxides in the solid leave two ammonium ions in the water.
        let free = |oh: f64| (copper / sum).min(PRODUCT / (oh * oh));
        let oh = bisect(
            &|l| {
                let oh = l.exp();
                a * BASE / oh + KW / oh - oh - 2.0 * (copper - free(oh) * sum)
            },
            -34.0,
            2.0,
        );
        let m = free(oh);
        Copper {
            with: std::array::from_fn(|n| m * beta[n] * a.powi(n as i32)),
            solid: copper - m * sum,
            ammonia: a,
            ammonium: a * BASE / oh,
        }
    };
    if ammonia <= 0.0 {
        return state(0.0);
    }
    let a = bisect(
        &|l| {
            let s = state(l.exp());
            let bound: f64 = (1..5).map(|n| n as f64 * s.with[n]).sum();
            ammonia - s.ammonia - s.ammonium - bound
        },
        -60.0,
        ammonia.ln() + 1e-9,
    );
    state(a)
}

/// Bands of copper with 0 to 4 ammonia (L/mol/cm, nm). The ends are known roughly, those between are spaced
/// evenly (unverified).
const TINTS: [(f64, f64, f64); 5] = [
    (12.0, 810.0, 95.0),
    (17.0, 745.0, 90.0),
    (27.0, 685.0, 84.0),
    (40.0, 640.0, 79.0),
    (53.0, 603.0, 74.0),
];

fn copper_ammonia(cx: &Cx) -> Result<Parts, String> {
    let total = cx.get("copper");
    let most = cx.get("ammonia");
    let r = 0.0095;
    let (wood, at) = rack(5, 0.030, r, 862)?;
    let mut out = Parts::from(vec![wood]);
    for (i, p) in at.into_iter().enumerate() {
        let c = copper(total, most * [0.0, 0.03, 0.08, 0.35, 1.0][i]);
        let tube = Vessel::tube(r - 0.0011, 0.140, 0.0011);
        let level = 0.072 + 0.0018 * [0.0, 1.0, -0.5, 0.6, 0.2][i];
        let tints: Vec<_> = (0..5).map(|n| bands(&[TINTS[n]], c.with[n])).collect();
        let clear = move |l: f64| tints.iter().map(|t| t(l)).sum::<f64>();
        // Copper hydroxide: 97.6 g/mol, 3370 kg/m³, flakes of about 1 µm that scatter twice their shadow.
        let grains = c.solid * 1e3 * 0.0976 / 3370.0;
        let scatter = 3.0 * grains * 2.0 / (4.0 * 0.5e-6) * 0.15;
        let own = bands(&[(30.0, 720.0, 95.0)], c.solid);
        let fill = if scatter > 60.0 {
            opaque(level, move |l| {
                thick(2.0 * (clear(l) + own(l)), 0.75 * scatter)
            })
        } else {
            Fill {
                medium: Some(medium(clear, move |_| scatter, 0.0)?),
                ..water(level)
            }
        };
        join(&mut out, moved(tube.filled(&[fill])?, p, 0.0)?);
    }
    join(
        &mut out,
        bottles(&[
            (-0.15, 0.16, true),
            (-0.05, 0.13, false),
            (0.14, 0.15, true),
        ])?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const COPPER_AMMONIA: Phenomenon = Phenomenon {
    id: "copper_ammonia",
    label: "銅アンモニア錯体の深い青",
    group: Group::Matter,
    terms: &["PH-11-039"],
    about: "左から右へアンモニアを増やした硫酸銅の液。少しだと水酸化銅が青白くにごり、多いと銅イオンに四つのアンモニアが付いて溶け、深い青になる。どの形がどれだけあるかは、段ごとの生成定数、溶解度積、電荷と物質の釣り合いから解く。生成定数は LibreTexts、ほかの定数と吸収帯は代表値（未照合）。粒の大きさは仮の値",
    inputs: &[
        input("copper", "銅", "mol/L", 0.05, 0.001, 0.5),
        input("ammonia", "右端のアンモニア", "mol/L", 3.0, 0.0, 6.0),
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.02, 0.165 + TOP, 0.33],
        [0.0, 0.070 + TOP, 0.0],
        32.0,
        CLOUDY,
    ),
    build: copper_ammonia,
};

// ---------------------------------------------------------------- nitrogen dioxide

/// Amounts (mol/m³) of NO₂ and N₂O₄ in a closed tube with `all` mol/m³ of nitrogen, where one N₂O₄ has the same
/// chemical potential as two NO₂. Data of the gases: NIST Chemistry WebBook (version not checked).
///
/// Terms: PH-11-033, PH-11-034
pub(super) fn dioxide(all: f64, celsius: f64) -> Result<(f64, f64), String> {
    let gas = |name, atoms: &[u32], h: f64, s: f64, cp: f64| {
        SpeciesThermo::new(
            name,
            State::Gas,
            atoms,
            MolarEnergy::new(h),
            MolarEntropy::new(s),
            MolarEntropy::new(cp),
        )
    };
    let one = gas("NO2", &[1, 2], 33.10e3, 240.04, 36.97);
    let two = gas("N2O4", &[2, 4], 9.08e3, 304.38, 77.26);
    let t = Temperature::new(celsius + 273.15);
    let standard = Quantity::new(1.0e5 / (R * t.value()));
    let mu = |s: &SpeciesThermo, c: f64| {
        chemical_potential(s.gibbs(t), Quantity::new(c), standard, t, R)
            .map(|m| m.value())
            .map_err(text)
    };
    let (mut a, mut b) = (0.0, all);
    for _ in 0..100 {
        let m = 0.5 * (a + b);
        // Pairs form while two single molecules have the higher potential.
        if 2.0 * mu(&one, m)? > mu(&two, 0.5 * (all - m))? {
            b = m;
        } else {
            a = m;
        }
    }
    Ok((a, 0.5 * (all - a)))
}

/// Cross section of NO₂ (m²) at `nm`: smooth curve through values read from the shape of the measured spectra at
/// room temperature, without its fine bands (unverified).
fn brown(nm: f64) -> f64 {
    const TABLE: [(f64, f64); 12] = [
        (360.0, 5.1),
        (400.0, 6.0),
        (430.0, 5.5),
        (460.0, 4.2),
        (490.0, 2.8),
        (520.0, 1.7),
        (550.0, 0.95),
        (580.0, 0.50),
        (610.0, 0.24),
        (650.0, 0.08),
        (700.0, 0.02),
        (830.0, 0.0),
    ];
    let k = TABLE
        .partition_point(|p| p.0 <= nm)
        .clamp(1, TABLE.len() - 1);
    let (a, b) = (TABLE[k - 1], TABLE[k]);
    (a.1 + (b.1 - a.1) * ((nm - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)) * 1e-23
}

/// Blocks of ice, `(x, z, side)`, afloat at the height `level`.
pub(super) fn afloat(
    list: &[(f64, f64, f64)],
    level: f64,
    seed: u64,
    share: f64,
) -> Result<Vec<ConvexSolid>, String> {
    list.iter()
        .enumerate()
        .map(|(i, &(x, z, side))| {
            let s = irregular_cube(side, seed + i as u64, 0.10, 0.16).map_err(text)?;
            let y = s.height_for_submerged_fraction(share).map_err(text)?;
            s.translated(v(x, level - y, z)).map_err(text)
        })
        .collect()
}

fn nitrogen_dioxide(cx: &Cx) -> Result<Parts, String> {
    let all = cx.get("filling");
    let seed = cx.count("seed") as u64;
    let mut out = Parts::default();
    for (i, celsius) in [cx.get("cold"), cx.get("room"), cx.get("hot")]
        .into_iter()
        .enumerate()
    {
        let level = 0.074;
        let r = 0.0135;
        let mut beaker = Vessel::beaker(0.039, 0.092);
        beaker.hole = r + 0.0014;
        if celsius < 4.0 {
            beaker.hole = 0.0;
            let mut places = Vec::new();
            for k in 0..8u32 {
                let a = 0.2 + 0.785 * f64::from(k);
                places.push((
                    0.0270 * a.cos(),
                    0.0270 * a.sin(),
                    0.0165 + 0.001 * f64::from(k % 3),
                ));
            }
            beaker.ice = afloat(&places, level, seed + 40, 0.917)?;
        }
        let mut one = Parts::from(beaker.filled(&[water(level)])?);
        one.primitives.push(beaker.scale(0.020, 0.066, 11, -0.5)?);
        let mut tube = Vessel::new(
            &[
                (0.0, 0.004, 0.0),
                (r, 0.004, 0.013),
                (r, 0.112, 0.012),
                (0.0028, 0.128, 0.006),
                (0.0022, 0.140, 0.001),
                (0.0, 0.1415, 0.0),
            ],
            0.0014,
        );
        tube.sunk = Some(level);
        let (single, _) = dioxide(all, celsius)?;
        let density = single * 6.022e23;
        let gas = Fill {
            to: 1.0,
            index: 1.0005,
            medium: Some(medium(move |l| density * brown(l), |_| 0.0, 0.0)?),
            paint: None,
        };
        join(
            &mut one,
            moved(tube.filled(&[gas])?, v(0.0, 0.0018, 0.0), 0.0)?,
        );
        let turn = 0.9;
        join(
            &mut one,
            set(
                thermometer(celsius)?,
                turn,
                0.10,
                v(0.022 * turn.sin(), 0.004, 0.022 * turn.cos()),
            )?,
        );
        join(
            &mut out,
            moved(one, v(0.092 * (i as f64 - 1.0), 0.0, 0.0), 0.0)?,
        );
    }
    bench(cx, out, Bench::White)
}

pub(super) const NITROGEN_DIOXIDE: Phenomenon = Phenomenon {
    id: "nitrogen_dioxide_tubes",
    label: "二酸化窒素の管と化学平衡",
    group: Group::Matter,
    terms: &["PH-11-033", "PH-11-034"],
    about: "同じ量の気体を封じた三本の管を、氷水、室温の水、湯に立てた。褐色の NO₂ と無色の N₂O₄ の割合は、二分子の NO₂ と一分子の N₂O₄ の化学ポテンシャルが等しくなる所。温かいほど NO₂ が増えて濃くなる。標準の値は NIST（版未照合）、色は測定の形を読んだ滑らかな曲線（未照合）",
    inputs: &[
        input("filling", "封じた窒素原子の量", "mol/m³", 14.0, 1.0, 60.0),
        input("cold", "左の水温", "°C", 0.5, 0.0, 95.0),
        input("room", "中の水温", "°C", 22.0, 0.0, 95.0),
        input("hot", "右の水温", "°C", 80.0, 0.0, 95.0),
        SEED,
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.02, 0.17 + TOP, 0.40],
        [0.0, 0.074 + TOP, 0.0],
        32.0,
        CLOUDY,
    ),
    build: nitrogen_dioxide,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-11-008, PH-11-009
    #[test]
    fn clock_runs_faster_when_warm() {
        // By hand: 50 kJ/mol from 20 to 30 °C: exp(6013.6 · 1.1252e-4) = 1.967.
        near(60.0 / turning(60.0, 5.0e4, 30.0).unwrap(), 1.967, 2e-3);
        assert_eq!(iodine(59.0, 60.0), 0.0);
        // One second later than the turn: rate 0.5e-3 / 60.
        near(iodine(61.0, 60.0), 8.333e-6, 1e-3);
    }

    /// Terms: PH-11-011
    #[test]
    fn bottle_fades_when_the_oxygen_is_spent() {
        let (b, o) = blue(5.0);
        // Steady share while there is plenty of oxygen: k₂ O / (k₂ O + k₁).
        near(b, OXIDISE * o / (OXIDISE * o + REDUCE), 1e-3);
        // Electrons: the oxygen used is half of the dye that was reduced, less what is still without colour.
        near(OXYGEN - o, 0.5 * DYE * (REDUCE * 5.0 * b - (1.0 - b)), 0.01);
        assert!(blue(400.0).0 < 0.01);
    }

    /// Terms: PH-11-039
    #[test]
    fn copper_balances() {
        for nh3 in [0.0, 0.03, 0.1, 0.3, 1.0] {
            let c = copper(0.05, nh3);
            near(c.with.iter().sum::<f64>() + c.solid, 0.05, 1e-9);
            if nh3 > 0.0 {
                let bound: f64 = (1..5).map(|n| n as f64 * c.with[n]).sum();
                near(c.ammonia + c.ammonium + bound, nh3, 1e-6);
            }
        }
        // A little ammonia makes a precipitate, much dissolves it.
        assert!(copper(0.05, 0.06).solid > 0.02);
        // While some solid is left, Cu(OH)2 + 4 NH3 obeys [Cu(NH3)4][OH]² / [NH3]⁴ = product · β4
        // = 2.2e-20 · 1.1115e13 = 2.445e-7.
        let some = copper(0.05, 1.0);
        let oh = BASE * some.ammonia / some.ammonium;
        assert!(some.solid > 0.0 && some.solid < 0.1 * 0.05, "{some:?}");
        near(
            some.with[4] * oh * oh / some.ammonia.powi(4),
            2.445e-7,
            1e-3,
        );
        let much = copper(0.05, 3.0);
        assert!(much.solid < 1e-6 && much.with[4] > 0.045, "{much:?}");
        // Ammonia alone at 0.1 mol/L has a pH of 11.1 (textbooks).
        let c = copper(1e-12, 0.1);
        near(14.0 + (BASE * c.ammonia / c.ammonium).log10(), 11.12, 2e-3);
    }

    /// Terms: PH-11-033, PH-11-034
    #[test]
    fn dioxide_follows_the_law_of_mass_action() {
        for (celsius, k) in [(25.0, 0.148), (0.0, 0.0178)] {
            // Constants at 25 °C and 0 °C by hand from ΔH = 57.12 kJ/mol and ΔS = 175.7 J/mol/K, bar.
            let (one, two) = dioxide(20.0, celsius).unwrap();
            near(one + 2.0 * two, 20.0, 1e-9);
            let bar = R * (celsius + 273.15) / 1e5;
            near((one * bar).powi(2) / (two * bar), k, 0.03);
        }
    }
}
