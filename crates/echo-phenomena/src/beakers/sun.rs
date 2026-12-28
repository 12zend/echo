//! Light that changes a substance: a blueprint of a fern, a dye that changes its form, and a resin that sets.

use std::f64::consts::PI;

use echo_chem::kinetics::photo::photostationary_ratio;
use echo_chem::reactions::{photobleach_rate_constant, radical_polymerization_rate};
use echo_core::units::Quantity;

use super::kit::{
    BACKDROP, Bench, CLOUDY, SEED, Sheet, TOP, Vessel, bands, bench, bottles, colour, dyed, face,
    ground, image, join, medium, moved, put, rack, smooth, text, thick,
};
use crate::gallery::View;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal};
use crate::{Cx, Group, Parts, Phenomenon, input};

// ---------------------------------------------------------------- blueprint

/// Share of the iron salt that has been changed after `seconds` under light of `flux` mol of photons (m² s)⁻¹ in
/// the violet: quantum yield 1 and 100 m²/mol (1000 L/mol/cm), of the order known for the salt (unverified).
///
/// Terms: PH-11-026
pub(super) fn exposed(flux: f64, seconds: f64) -> Result<f64, String> {
    let k = photobleach_rate_constant(1.0, 100.0, flux).map_err(text)?;
    Ok(1.0 - (-k * seconds).exp())
}

/// Colour of paper with `amount` of the blue pigment (1: full depth): band of Prussian blue around 700 nm
/// (Kubelka and Munk; strengths unverified).
fn blue(amount: f64) -> [f64; 3] {
    colour(|l| {
        let k = 18.0 * (-0.5 * ((l - 700.0) / 88.0).powi(2)).exp()
            + 1.3 * (-0.5 * ((l - 400.0) / 45.0).powi(2)).exp()
            + 1.0;
        0.90 * thick(amount * k + 0.006, 1.0)
    })
}

/// Half a frond at `s` along its stalk (0 to 1): length of its leaflets as a share of the frond.
fn reach(s: f64) -> f64 {
    0.27 * (PI * s.clamp(0.0, 1.0).powf(0.62))
        .sin()
        .max(0.0)
        .powf(0.85)
}

/// How far a place lies inside the fern (more than 0), in lengths of the frond; the stalk runs from 0 to 1 on `s`.
fn fern(s: f64, t: f64) -> f64 {
    let bow = 0.05 * (2.2 * s).sin();
    let t = t - bow;
    let stalk = if (-0.12..=1.0).contains(&s) {
        0.0055 * (1.0 - 0.8 * s.max(0.0)) - t.abs()
    } else {
        -1.0
    };
    let mut best = stalk;
    let n = 26.0;
    // Leaflets leave the stalk at 65° and get closer to the tip.
    let q = t.abs();
    let foot = s - 0.42 * q;
    let shift = if t > 0.0 { 0.0 } else { 0.5 };
    let i0 = (foot * n + shift).round();
    for i in [i0 - 1.0, i0, i0 + 1.0] {
        let c = (i - shift) / n;
        if !(0.10..0.985).contains(&c) {
            continue;
        }
        let long = reach(c);
        let along = q / long.max(1e-6);
        if along > 1.0 {
            continue;
        }
        let lobe = 0.74
            + 0.26
                * (2.0 * PI * 9.0 * along * (long / 0.27).max(0.35))
                    .cos()
                    .abs();
        let half = 0.43 / n * (1.0 - along.powi(3)).max(0.0).sqrt() * lobe;
        best = best.max(half - (foot - c).abs());
    }
    best
}

fn cyanotype(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    // Bright sun: some 60 µmol of violet photons per square metre and second.
    let sun = 6.0e-5;
    let open = exposed(sun, cx.time)?;
    let under = exposed(sun * cx.get("leaf") / 100.0, cx.time)?;
    let (wide, deep) = (0.105, 0.148);
    let long = 0.235;
    // Place on the paper to the frame of the fern.
    let place = move |x: f64, z: f64| {
        let (s, c) = 0.16f64.sin_cos();
        let (x, z) = (x + 0.004, z - 0.100);
        ((-z * c + x * s) / long, (x * c + z * s) / long)
    };
    let picture = image([1260, 1776], |a, b| {
        let (x, z) = (wide * (2.0 * a - 1.0), deep * (1.0 - 2.0 * b));
        let (s, t) = place(x, z);
        // The sun is half a degree wide and the leaflets lie up to 2 mm above the paper: soft edges in places.
        let soft = 0.0016 + 0.0050 * noise(seed, v(x * 45.0, 0.0, z * 45.0), 2).max(0.0);
        let shade = smooth(-soft, soft, fern(s, t));
        // The brush leaves an uneven edge and streaks.
        let brush = noise(seed + 1, v(x * 14.0, 0.0, z * 260.0), 4);
        let edge = (wide - 0.011 - x.abs() + 0.004 * noise(seed + 2, v(3.0, 0.0, z * 60.0), 4))
            .min(deep - 0.013 - z.abs() + 0.007 * noise(seed + 3, v(x * 110.0, 5.0, 0.0), 4));
        let coat = smooth(-0.0004, 0.0004, edge)
            * (1.0 + 0.20 * brush + 0.10 * noise(seed + 4, v(x * 900.0, 0.0, z * 900.0), 3));
        let amount = coat * (open + (under - open) * shade);
        let c = blue(amount.max(0.0));
        [c[0], c[1], c[2], if shade > 0.5 { 1.0 } else { 0.0 }]
    })?;
    let mut out = Parts::default();
    let tilt = 0.10f64;
    let lay = |lift: f64, at: V, turn: f64| {
        let (s, c) = turn.sin_cos();
        Sheet::new([60, 84], move |a, b| {
            let (x, z) = (wide * (2.0 * a - 1.0), deep * (1.0 - 2.0 * b));
            let y = 0.0004
                + 0.0028 * ((x / wide).powi(2) * (z / deep).powi(2))
                + 0.0007 * noise(91, v(x * 14.0, 0.0, z * 14.0), 2).max(0.0);
            at + v(x * c + z * s, y + lift, z * c - x * s)
        })
    };
    let paper = ground(1.45, 0.6, vec![fractal([0.0006; 3], 4, 2.5e-5, 1101)], 1102).made()?;
    out.primitives
        .push(lay(0.0, v(-0.095, 0.0, 0.0), tilt).shown(&picture, paper)?);
    // The fern itself, taken off the print and laid beside it.
    let leaf = image([1260, 1776], |a, b| {
        let (x, z) = (wide * (2.0 * a - 1.0), deep * (1.0 - 2.0 * b));
        let (s, t) = place(x, z);
        let f = fern(s, t);
        let vein = smooth(0.0030, 0.0004, (t - 0.05 * (2.2 * s).sin()).abs());
        let n = noise(seed + 6, v(x * 60.0, 0.0, z * 60.0), 4);
        let c = super::kit::mix(
            [0.045 + 0.02 * n, 0.115 + 0.04 * n, 0.022],
            [0.16, 0.17, 0.05],
            vein,
        );
        [
            c[0].max(0.0),
            c[1].max(0.0),
            c[2],
            smooth(-0.0006, 0.0006, f),
        ]
    })?;
    let turn = -0.35f64;
    let (s, c) = turn.sin_cos();
    let frond = Sheet::new([150, 210], move |a, b| {
        let (x, z) = (wide * (2.0 * a - 1.0), deep * (1.0 - 2.0 * b));
        let (_, t) = place(x, z);
        let y = 0.0022
            + 0.010 * (t.abs() / 0.27).powi(2) * (0.7 + noise(92, v(x * 40.0, 0.0, z * 40.0), 2))
            + 0.0016 * (z * 330.0).sin().abs();
        v(0.115 + x * c + z * s, y, 0.004 + z * c - x * s)
    });
    out.primitives
        .push(frond.cut_out(&leaf, ground(1.45, 0.35, Vec::new(), 1104).made()?)?);
    bench(cx, out, Bench::Wood)
}

pub(super) const CYANOTYPE: Phenomenon = Phenomenon {
    id: "cyanotype",
    label: "青写真（日光写真）",
    group: Group::Matter,
    terms: &["PH-11-026"],
    about: "鉄の塩を塗った紙にシダをのせて日に当て、水で洗ったもの。光の当たった所は鉄の塩が変わって濃い青になり、葉の下は白く残る。当てた時間から変わった割合を光化学の一次の式で求め、青さは顔料の層の反射の式から出す。シダの形、刷毛のむら、縁のぼけは決めた形と乱数。光の強さと感じやすさは代表値（未照合）、青の濃さは写真に合わせて決めた値",
    inputs: &[
        input("leaf", "葉を通る光", "%", 0.1, 0.0, 30.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(600.0),
    view: View::new(
        [0.02, 0.40 + TOP, 0.30],
        [0.005, 0.0 + TOP, 0.012],
        38.0,
        CLOUDY,
    ),
    build: cyanotype,
};

// ---------------------------------------------------------------- two forms of one molecule

/// Share of the coloured form after `seconds` with the rates `up` in the light and `down` back (1/s), from `start`.
///
/// Terms: PH-11-037
pub(super) fn form(up: f64, down: f64, start: f64, seconds: f64) -> Result<f64, String> {
    let ratio = photostationary_ratio(Quantity::new(up), Quantity::new(down)).map_err(text)?;
    let end = ratio / (1.0 + ratio);
    Ok(end + (start - end) * (-(up + down) * seconds).exp())
}

fn photo_isomer(cx: &Cx) -> Result<Parts, String> {
    let down = 1.0 / cx.get("fade");
    let up = cx.get("light") * 1e-3;
    let lit = form(up, down, 0.0, 120.0)?;
    let tube = Vessel::tube(0.0080, 0.120, 0.0011);
    let (wood, at) = rack(5, 0.030, 0.0091, 1111)?;
    let mut out = Parts::from(vec![wood]);
    let level = tube.level(9.5e-6);
    for (i, p) in at.into_iter().enumerate() {
        // The first was never lit; the others have waited in the dark for longer and longer.
        let share = if i == 0 {
            0.0
        } else {
            form(0.0, down, lit, cx.get("wait") * (i - 1) as f64)?
        };
        let ink = bands(
            &[(3.0e4, 545.0, 30.0), (1.1e4, 505.0, 26.0)],
            6.0e-5 * share,
        );
        join(
            &mut out,
            moved(
                tube.filled(&[super::kit::Fill {
                    index: 1.36,
                    ..dyed(level, ink)?
                }])?,
                p,
                0.0,
            )?,
        );
    }
    join(
        &mut out,
        bottles(&[(-0.10, 0.15, true), (0.06, 0.13, true)])?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const PHOTO_ISOMER: Phenomenon = Phenomenon {
    id: "photo_isomer",
    label: "光で形が変わる色素",
    group: Group::Matter,
    terms: &["PH-11-037"],
    about: "同じ色素の液が五本。左端は光を当てていないので無色。ほかは紫外線を二分当てて赤紫にし、左から順に長く暗い所へ置いた。分子は原子の数を変えずに輪が開いたり閉じたりし、熱でもとの無色の形へ戻っていく。割合は光で開く速さと熱で戻る速さから、色は濃さと通る長さから求める。速さと帯の強さは代表値（未照合）",
    inputs: &[
        input("light", "光で開く速さ", "10⁻³/s", 40.0, 0.0, 1000.0),
        input(
            "fade",
            "熱で戻るのにかかる時間（1/e）",
            "s",
            300.0,
            1.0,
            1e5,
        ),
        input("wait", "一本ごとの待ち時間の差", "s", 240.0, 0.0, 1e5),
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.03, 0.165 + TOP, 0.36],
        [0.0, 0.058 + TOP, 0.0],
        30.0,
        CLOUDY,
    ),
    build: photo_isomer,
};

// ---------------------------------------------------------------- resin

/// Depth (m) to which light absorbed over `reach` metres sets a resin in `seconds`. Radicals start in
/// proportion to the light and end in pairs, so the chains grow with the root of the light. The resin is solid
/// where a fifth of the links are made (all constants representative, unverified).
///
/// Terms: PH-11-038
pub(super) fn cured(reach: f64, seconds: f64) -> Result<f64, String> {
    // Per mole of links: rate over concentration at the face, 1/s.
    let m = 5000.0;
    let rate = radical_polymerization_rate(
        1.0,
        Quantity::new(m),
        Quantity::new(30.0),
        0.5,
        1.0e-3,
        1.0e3,
    )
    .map_err(text)?
    .value()
        / m;
    // −ln(1 − p) = rate · e^(−z / 2 reach) · t = 0.223
    let need = -(1.0f64 - 0.2).ln();
    Ok((2.0 * reach * (rate * seconds / need).ln()).max(0.0))
}

fn resin_steps(cx: &Cx) -> Result<Parts, String> {
    let mut out = Parts::default();
    let tile = Surf::block(v(-0.066, 0.0, -0.030), v(0.066, 0.004, 0.030), 0.0008);
    out.primitives
        .push(tile.with(stuff::glaze([0.62, 0.62, 0.60], 0.10, 1121)?)?);
    let amber = |k: f64| medium(move |l| k * (-(l - 420.0) / 42.0).exp(), |_| 6.0, 0.0);
    for i in 0..6u32 {
        let seconds = cx.get("first") * f64::from(1u32 << i);
        let h = cured(cx.get("reach") * 1e-3, seconds)?;
        if h < 2e-5 {
            continue;
        }
        let x = 0.0205 * (f64::from(i) - 2.5);
        for (z, w) in [(-0.013, 0.0082), (0.013, 0.0082)] {
            // Round pads in front, square ones behind.
            let cut = (0.25 * h).min(0.0005);
            let s = if z > 0.0 {
                Surf::lathe(
                    &[
                        (0.0, 0.0),
                        (w, 0.0),
                        (w, h - cut),
                        (w - 0.3 * cut, h - 0.3 * cut),
                        (w - cut, h),
                        (0.0, h),
                    ],
                    96,
                )
            } else {
                Surf::block(v(-w, 0.0, -w), v(w, h, w), cut)
            };
            out.primitives.push(
                put(s, 0.0, 0.0, v(x, 0.004 + 2e-6, z))
                    .with(face(1.51, 1.0).with_interior(amber(260.0)?))?,
            );
        }
    }
    // Vat with the liquid resin.
    let vat = Vessel::new(
        &[
            (0.0, 0.0, 0.0),
            (0.030, 0.0, 0.002),
            (0.031, 0.016, 0.001),
            (0.0315, 0.017, 0.0),
        ],
        0.0016,
    );
    let liquid = super::kit::Fill {
        index: 1.48,
        medium: Some(amber(260.0)?),
        ..super::kit::water(0.008)
    };
    join(
        &mut out,
        moved(vat.filled(&[liquid])?, v(0.030, 0.0, -0.085), 0.0)?,
    );
    bench(cx, out, Bench::Black)
}

pub(super) const RESIN_STEPS: Phenomenon = Phenomenon {
    id: "resin_steps",
    label: "光で固まる樹脂",
    group: Group::Matter,
    terms: &["PH-11-038"],
    about: "液の樹脂に紫外線を当てた時間を、左から二倍ずつ延ばして固めた試し片。光が一つ起こすと鎖が次々に伸びて固まるが、奥ほど光が弱いので、厚さは時間の対数で増える（右の片ほど同じ段だけ高い）。奥の皿は固まる前の液。伸びる速さは光の強さの平方根に比例するとして求める。速さの定数、固まる割合、色は代表値（未照合）",
    inputs: &[
        input("first", "いちばん左の時間", "s", 80.0, 1.0, 600.0),
        input("reach", "光が 1/e に弱まる深さ", "mm", 0.8, 0.05, 2.0),
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.045, 0.105 + TOP, 0.155],
        [0.004, 0.004 + TOP, -0.012],
        40.0,
        CLOUDY,
    ),
    build: resin_steps,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-11-026
    #[test]
    fn dose_counts_not_time() {
        // Half the light for twice the time gives the same print.
        near(
            exposed(6e-5, 100.0).unwrap(),
            exposed(3e-5, 200.0).unwrap(),
            1e-12,
        );
        // k = 2.3026 · 100 · 6e-5 = 0.013816 1/s.
        near(
            exposed(6e-5, 60.0).unwrap(),
            1.0 - (-0.828_93f64).exp(),
            1e-4,
        );
        let (deep, pale) = (blue(1.0), blue(0.0));
        assert!(
            deep[2] > 3.0 * deep[0] && pale[0] > 0.7,
            "{deep:?} {pale:?}"
        );
        assert!(fern(0.5, 0.05 * 1.1f64.sin()) > 0.0 && fern(0.5, 0.4) < 0.0);
    }

    /// Terms: PH-11-037
    #[test]
    fn light_and_heat_balance() {
        // Long in the light: up / (up + down).
        near(form(0.04, 0.01, 0.0, 1e5).unwrap(), 0.8, 1e-9);
        // In the dark half is gone after ln 2 / down.
        near(form(0.0, 0.01, 0.8, 69.3147).unwrap(), 0.4, 1e-5);
    }

    /// Terms: PH-11-038
    #[test]
    fn each_doubling_adds_the_same_step() {
        let d: Vec<f64> = (0..5)
            .map(|i| cured(1e-3, 100.0 * f64::from(1 << i)).unwrap())
            .collect();
        for w in d.windows(2) {
            // 2 · 1 mm · ln 2
            near(w[1] - w[0], 1.386_294e-3, 1e-6);
        }
        // Nothing holds before 0.2231 / 3.873e-3 = 57.6 s, and something after.
        assert!(cured(1e-3, 57.0).unwrap() == 0.0 && cured(1e-3, 58.2).unwrap() > 0.0);
    }
}
