//! Long molecules that are made, cut and set: nylon pulled from between two liquids, starch that loses its blue
//! with iodine, and starch paste.

use std::f64::consts::PI;

use echo_chem::reactions::{carothers_xn, depolymerization_fraction, flory_weight_fraction};
use echo_core::units::Time;
use echo_everyday::food::{avrami_degree, retrograde_degree};

use super::kit::{
    BACKDROP, Bench, CLOUDY, Fill, SEED, TOP, Vessel, WATER, ball, bands, bench, bottles, curve,
    face, index, join, medium, moved, pipe, put, smooth, stand, text, water,
};
use crate::gallery::View;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::{Cx, Group, Parts, Phenomenon, input};

// ---------------------------------------------------------------- nylon

/// Mass per monomer unit of nylon 6,10, kg/mol, and the mass of a chain from which threads hold together: some
/// links between the chains are needed (representative, unverified).
const UNIT: f64 = 0.1412;
const HOLDS: f64 = 8.0;

/// Mean mass (kg/mol) of the chains when the share `p` of the ends has reacted.
///
/// Terms: PH-11-021, PH-11-036
pub(super) fn chain(p: f64) -> Result<f64, String> {
    Ok(carothers_xn(p).map_err(text)? * UNIT)
}

/// Radius of the wet rope, and of the skin that is drawn in.
const ROPE: f64 = 0.0013;
const SKIRT: f64 = 0.016;

fn nylon_rope(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let beaker = Vessel::beaker(0.030, 0.068);
    let (low, high) = (0.021, 0.041);
    let mut out = Parts::from(beaker.filled(&[
        // The heavy liquid below, and the water above it with a little pink dye.
        Fill {
            index: 1.42,
            ..water(low)
        },
        Fill {
            medium: Some(medium(
                bands(&[(8.0e4, 553.0, 22.0)], 6.0e-7),
                |_| 0.0,
                0.0,
            )?),
            ..water(high)
        },
    ])?);
    out.primitives.push(beaker.scale(0.018, 0.048, 11, 0.55)?);
    let white = |s: u32| -> Result<_, String> {
        let mut k = super::kit::ground(
            1.4,
            0.22,
            vec![stuff::fractal([0.0006, 0.0025, 0.0006], 3, 5e-5, s)],
            s + 1,
        );
        k.tones = vec![
            crate::rgb::reflectance([0.74, 0.73, 0.71]),
            crate::rgb::reflectance([0.86, 0.85, 0.83]),
        ];
        k.through = 0.30;
        k.made()
    };
    // Skin over the whole boundary, wrinkled near the skirt.
    let wall = beaker.radius(low);
    let strong = chain(cx.get("reacted"))? > HOLDS;
    let axle = v(0.0, 0.150, 0.0);
    let film = Surf::grid(160, 70, true, |a, b| {
        let t = 2.0 * PI * a;
        let r = 0.0008 + (wall - 0.0010) * (1.0 - b);
        let near = (1.0 - r / SKIRT).max(0.0);
        let fold = (9.0 * t + 2.0 * noise(seed, v(3.0 * t.cos(), 3.0 * t.sin(), 0.0), 2)).cos();
        let lift = if strong { 0.024 * near.powf(1.7) } else { 0.0 };
        let r = r
            * (1.0
                + if strong {
                    0.16 * fold * near * (1.0 - near) * 2.0
                } else {
                    0.0
                });
        v(
            r * t.cos(),
            low + 1.5e-4
                + lift
                + 2.5e-4
                    * noise(
                        seed + 1,
                        v(r * 160.0 * t.cos(), 0.0, r * 160.0 * t.sin()),
                        3,
                    ),
            -r * t.sin(),
        )
    });
    out.primitives.push(film.round(white(971)?)?);
    if strong {
        let drawn = cx.get("speed") * 1e-3 * cx.time;
        let spool = 0.0045 + 0.9 * ROPE;
        let mut path = curve(
            &[
                v(0.0, low + 0.0165, 0.0),
                v(0.0012, 0.060, 0.0004),
                v(0.0022, 0.100, 0.002),
                v(0.0, axle.y - 0.006, spool),
                v(0.0, axle.y, spool),
            ],
            22,
        );
        let free = 0.13;
        let turns = ((drawn - free) / (2.0 * PI * spool)).clamp(0.25, 15.0);
        let steps = (turns * 40.0) as u32;
        for i in 1..=steps {
            let t = 2.0 * PI * f64::from(i) / 40.0;
            let along =
                -0.00255 * t / (2.0 * PI) + 0.0006 * noise(seed + 2, v(0.7 * t, 0.0, 0.0), 2);
            path.push(axle + v(along, spool * t.sin(), spool * t.cos()));
        }
        let rope = Surf::tube(&path, 18, |i| {
            ROPE * (1.0 + 0.28 * noise(seed + 3, v(0.55 * i as f64, 0.0, 0.0), 3))
        });
        out.primitives.push(rope.round(white(975)?)?);
    }
    // Glass rod on a stand that turns the rope up.
    let rod = Surf::tube(
        &[axle + v(-0.052, 0.0, 0.0), axle, axle + v(0.045, 0.0, 0.0)],
        32,
        |_| 0.0045,
    );
    out.primitives.push(rod.round(face(index("N-BK7")?, 1.0))?);
    join(
        &mut out,
        stand(
            (-0.100, -0.030),
            0.21,
            &[(axle + v(-0.052, 0.0, 0.0), 0.0056)],
        )?,
    );
    join(
        &mut out,
        bottles(&[(0.03, 0.15, true), (0.13, 0.17, true)])?,
    );
    bench(cx, out, Bench::Black)
}

pub(super) const NYLON_ROPE: Phenomenon = Phenomenon {
    id: "nylon_rope",
    label: "ナイロンのひもを引き出す",
    group: Group::Matter,
    terms: &["PH-11-021", "PH-11-036"],
    about: "混ざらない二つの液の境で、二種類の分子が小さな分子を放しながらつながり、薄い膜になる。つまみ上げると境で次々に膜ができ、ひもになって続く。末端が反応した割合から鎖の長さを求め（カロザースの式）、短すぎるとひもにならない。ひもになる鎖の長さ、ひもの太さと水の量は代表値（未照合）。しわの形は乱数",
    inputs: &[
        input("reacted", "反応した末端の割合", "1", 0.995, 0.5, 0.999),
        input("speed", "引く速さ", "mm/s", 20.0, 1.0, 100.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(40.0),
    view: View::new(
        [0.05, 0.155 + TOP, 0.36],
        [0.0, 0.082 + TOP, 0.0],
        31.0,
        CLOUDY,
    ),
    build: nylon_rope,
};

// ---------------------------------------------------------------- starch and iodine

/// Share of the bonds that are cut after `seconds`.
///
/// Terms: PH-11-022, PH-11-035
pub(super) fn cut(per_second: f64, seconds: f64) -> Result<f64, String> {
    depolymerization_fraction(per_second, Time::new(seconds)).map_err(text)
}

/// Bond share that is missing in the starch at the start: chains of some 600 units.
const FIRST: f64 = 1.0 / 600.0;

/// Decadic absorption of the iodine that the chains hold, as `(strength, centre, width)` per class of length, when
/// the share `cut` of the bonds is gone. Iodine lies in the coil of a chain: below about 12 units none, and the
/// band moves from 490 nm to 610 nm as the chain gets longer (shape of the known curve, unverified).
///
/// Terms: PH-11-022
pub(super) fn held(cut: f64) -> Result<Vec<(f64, f64, f64)>, String> {
    let p = (1.0 - cut) * (1.0 - FIRST);
    let mut out = Vec::new();
    let (mut n, mut width) = (12usize, 4usize);
    while n < 6000 {
        let mid = n + width / 2;
        let share = flory_weight_fraction(p, mid).map_err(text)? * width as f64;
        let length = mid as f64;
        let coil = smooth(12.0, 60.0, length);
        out.push((
            share * coil,
            490.0 + 120.0 * (1.0 - (-(length - 12.0) / 40.0).exp()),
            62.0,
        ));
        n += width;
        width = (width as f64 * 1.35).ceil() as usize;
    }
    Ok(out)
}

fn starch_iodine(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (cols, rows, pitch) = (6, 2, 0.0235);
    let (wide, deep, high) = (
        0.5 * pitch * f64::from(cols) + 0.005,
        0.5 * pitch * f64::from(rows) + 0.005,
        0.011,
    );
    let (r, hollow) = (0.0092, 0.0050);
    let centre = |i: i32| {
        v(
            pitch * (f64::from(i % cols) - 2.5),
            0.0,
            pitch * (f64::from(i / cols) - 0.5),
        )
    };
    let face_at = |x: f64, z: f64| {
        let mut y = high;
        for i in 0..cols * rows {
            let c = centre(i);
            let q = (x - c.x).hypot(z - c.z);
            if q < 1.25 * r {
                // Bowl with a soft lip.
                let bowl = high - hollow * (1.0 - (q / r).powi(2));
                y = y
                    .min(bowl + 0.0007 * smooth(0.85 * r, 1.25 * r, q))
                    .min(high);
            }
        }
        let edge = (wide - x.abs()).min(deep - z.abs());
        y - 0.0062 * (1.0 - smooth(0.0, 0.0022, edge)).powi(2)
    };
    let mut plate = Surf::heights((wide, deep), (560, 200), face_at);
    let side = Surf::block(v(-wide, 0.0, -deep), v(wide, high - 0.0060, deep), 0.0005);
    plate.add(side);
    let mut out = Parts::from(vec![plate.round(stuff::glaze(
        [0.80, 0.80, 0.78],
        0.05,
        981,
    )?)?]);
    let every = cx.get("every");
    for i in 0..cols * rows {
        let gone = cut(cx.get("rate") * 1e-4, every * f64::from(i))?;
        let mut list = held(gone)?;
        for b in &mut list {
            b.0 *= 4.0e4;
        }
        // Iodine that no chain holds: yellow.
        list.push((900.0, 440.0, 48.0));
        let c = centre(i);
        let full = 0.72 + 0.06 * noise(seed, v(3.7 * f64::from(i), 0.0, 0.0), 1);
        let q = r * full;
        let level = high - hollow * (1.0 - full * full);
        let drop = Surf::lathe(
            &(0..=24)
                .map(|k| {
                    let a = q * (1.0 - (f64::from(k) / 24.0).powi(2));
                    (a, level + 0.0009 * (1.0 - (a / q).powi(2)) - 2e-5)
                })
                .collect::<Vec<_>>(),
            72,
        );
        let mut drop = drop;
        drop.map(|p| p + c);
        let ink = medium(bands(&list, 1.6e-4), |_| 0.0, 0.0)?;
        out.primitives
            .push(drop.round(face(WATER, 1.0).with_interior(ink))?);
    }
    // Dropper with a rubber bulb.
    let tip = v(-0.062, 0.0030, 0.058);
    let end = v(0.030, 0.0042, 0.050);
    let d = end - tip;
    let path: Vec<V> = (0..=16).map(|i| tip + d * (f64::from(i) / 16.0)).collect();
    out.primitives.push(pipe(&path, 0.0030, 0.0021)?);
    let bulb = Surf::tube(
        &(0..=16)
            .map(|i| end + d.normalized() * (-0.006 + 0.036 * f64::from(i) / 16.0))
            .collect::<Vec<_>>(),
        28,
        |i| {
            let t = f64::from(i as u32) / 16.0;
            if t < 0.2 {
                0.0040
            } else {
                0.0040 + 0.0024 * (PI * (t - 0.2) / 0.8).sin().powf(0.6) * (1.0 - 0.2 * t)
            }
        },
    );
    out.primitives
        .push(bulb.round(stuff::glaze([0.34, 0.10, 0.055], 0.42, 984)?)?);
    bench(cx, out, Bench::Black)
}

pub(super) const STARCH_IODINE: Phenomenon = Phenomenon {
    id: "starch_iodine",
    label: "デンプンの分解とヨウ素の色",
    group: Group::Matter,
    terms: &["PH-11-022", "PH-11-035"],
    about: "酵素でデンプンが水と反応して切れていく液を、同じ間隔で一滴ずつ取り、ヨウ素をたらした白い皿（左奥から右、次に手前）。ヨウ素は長い鎖のらせんに入って青くなる。鎖が短くなると紫、赤褐色と変わり、最後はヨウ素だけの黄色になる。切れた割合から鎖の長さの分布を求め、長さごとの色を足す。長さと色の関係、切れる速さは代表値（未照合）",
    inputs: &[
        input("every", "滴を取る間隔", "s", 60.0, 1.0, 3600.0),
        input("rate", "切れる速さ", "10⁻⁴/s", 2.0, 0.0, 50.0),
        SEED,
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.02, 0.165 + TOP, 0.170],
        [0.0, 0.004 + TOP, 0.006],
        37.0,
        CLOUDY,
    ),
    build: starch_iodine,
};

// ---------------------------------------------------------------- paste

/// Scattering (1/m, as even in all directions) of starch in water: `cooked` of the grains have swollen and
/// burst, and `set` of the paste has turned back into crystals.
///
/// Terms: PH-27-002, PH-27-003
pub(super) fn cloudiness(share: f64, cooked: f64, set: f64) -> f64 {
    // Grains of maize, 7 µm in radius, scatter twice their shadow, mostly ahead (g = 0.97, unverified).
    let raw = 3.0 * share * 2.0 / (4.0 * 7.0e-6) * 0.03;
    // Swollen grains hold so much water that a few hundredths of it are left; crystals bring back a third
    // (both unverified).
    raw * ((1.0 - cooked) + cooked * (0.03 + 0.33 * set))
}

fn starch_paste(cx: &Cx) -> Result<Parts, String> {
    let share = cx.get("starch") / 100.0;
    // 80 °C: the rate and the exponent of the card PH-27-002; half set back in 23 h at 4 °C (PH-27-003).
    let k = 1.0e-4 * cx.si("everyday.food.gelatinization_rate_scale")?;
    let cooked = avrami_degree(k, 2.0, Time::new(cx.time))
        .map_err(text)?
        .value();
    let half = 23.0 * 3600.0;
    let rate = std::f64::consts::LN_2 / (half * half)
        * cx.si("everyday.food.retrogradation_rate_scale")?;
    let set = retrograde_degree(rate, 2.0, Time::new(cx.get("days") * 86_400.0))
        .map_err(text)?
        .value();
    let mut out = Parts::default();
    for (i, s) in [
        cloudiness(share, 0.0, 0.0),
        cloudiness(share, cooked, 0.0),
        cloudiness(share, 1.0, set),
    ]
    .into_iter()
    .enumerate()
    {
        let glass = Vessel::new(
            &[
                (0.0, 0.006, 0.0),
                (0.027, 0.006, 0.006),
                (0.031, 0.072, 0.003),
                (0.0325, 0.075, 0.0),
            ],
            0.0022,
        );
        let level = 0.050;
        let gel = medium(|l| 0.4 * (-(l - 450.0) / 60.0).exp(), move |_| s, 0.0)?;
        let mut one = Parts::from(glass.filled(&[Fill {
            index: 1.345,
            medium: Some(gel),
            ..water(level)
        }])?);
        // The same spoon in each: how much of it shows tells how clear the paste is.
        let mut spoon = Surf::grid(40, 20, false, |a, b| {
            let t = 2.0 * PI * a;
            v(0.0125 * b * t.sin(), 0.0165 * b * t.cos(), 0.0045 * b * b)
        });
        spoon.add(Surf::tube(
            &curve(
                &[
                    v(0.0, 0.015, 0.0040),
                    v(0.0, 0.030, 0.0030),
                    v(0.0, 0.080, -0.001),
                    v(0.0, 0.118, 0.002),
                ],
                10,
            ),
            14,
            |k| 0.0016 + 0.00005 * k as f64,
        ));
        let spoon = put(spoon, 0.25, -0.24, v(-0.002, 0.026, 0.0135));
        one.primitives
            .push(spoon.round(crate::surfaces::metal("Cr", 0.10)?)?);
        join(
            &mut out,
            moved(one, v(0.080 * (i as f64 - 1.0), 0.0, 0.0), 0.0)?,
        );
    }
    // Bowl of dry starch behind.
    let bowl = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.020, 0.0),
            (0.040, 0.030),
            (0.041, 0.031),
            (0.0395, 0.0315),
            (0.020, 0.004),
            (0.0, 0.004),
        ],
        90,
    );
    out.primitives.push(
        put(bowl, 0.0, 0.0, v(0.055, 0.0, -0.110)).round(stuff::glaze(
            [0.20, 0.27, 0.36],
            0.08,
            991,
        )?)?,
    );
    let mut heap = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 60);
    heap.map(|p| {
        v(
            0.055 + 0.0365 * p.x,
            0.025 + 0.018 * p.y.max(0.0) * (1.0 + 0.2 * noise(3, p * 4.0, 4)),
            -0.110 + 0.0365 * p.z,
        )
    });
    out.primitives
        .push(heap.round(stuff::leaf_of_paper([0.90, 0.90, 0.89], 992)?)?);
    bench(cx, out, Bench::Wood)
}

pub(super) const STARCH_PASTE: Phenomenon = Phenomenon {
    id: "starch_paste",
    label: "片栗粉ののり（糊化と老化）",
    group: Group::Matter,
    terms: &["PH-27-002", "PH-27-003"],
    about: "左は水に混ぜただけの白い液。真ん中は 80 °C で時刻の分だけ温めたもので、粒が水を吸って膨らみ、透き通ったのりになる。右は冷やして置いたもので、鎖がまた並んで白く濁る。割合はアブラミの式（値は用語カード、未照合）。粒の大きさと、膨らんだ粒や戻った結晶の濁りは代表値（未照合）",
    inputs: &[
        input("starch", "粉の割合", "vol%", 4.0, 0.1, 10.0),
        input("days", "右を冷蔵庫に置いた日数", "日", 1.0, 0.0, 14.0),
        BACKDROP,
    ],
    duration: Some(400.0),
    view: View::new(
        [0.02, 0.150 + TOP, 0.36],
        [0.0, 0.052 + TOP, 0.0],
        33.0,
        CLOUDY,
    ),
    build: starch_paste,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-11-021, PH-11-036
    #[test]
    fn chains_grow_late() {
        near(chain(0.995).unwrap(), 28.24, 1e-3);
        assert!(chain(0.95).unwrap() < HOLDS);
    }

    /// Terms: PH-11-022, PH-11-035
    #[test]
    fn short_chains_lose_the_blue() {
        let total = |c: f64| held(c).unwrap().iter().map(|b| b.0).sum::<f64>();
        let mean = |c: f64| {
            let l = held(c).unwrap();
            l.iter().map(|b| b.0 * b.1).sum::<f64>() / l.iter().map(|b| b.0).sum::<f64>()
        };
        assert!(total(0.0) > 0.9 && total(0.0) < 1.02, "{}", total(0.0));
        // Share by weight of chains with 12 and more units at p = 0.8: p¹¹ (1 + 11 (1 − p)) = 0.275; few hold iodine.
        assert!(total(0.2) < 0.02 + 0.275 * 0.25, "{}", total(0.2));
        assert!(
            mean(0.0) > 600.0 && mean(0.05) < 580.0,
            "{} {}",
            mean(0.0),
            mean(0.05)
        );
        near(cut(2e-4, 660.0).unwrap(), 1.0 - (-0.132f64).exp(), 1e-12);
    }

    /// Terms: PH-27-002, PH-27-003
    #[test]
    fn paste_clears_and_clouds_again() {
        let (raw, hot, old) = (
            cloudiness(0.04, 0.0, 0.0),
            cloudiness(0.04, 1.0, 0.0),
            cloudiness(0.04, 1.0, 0.8),
        );
        // By hand: 3 · 0.04 · 2 / 2.8e-5 · 0.03 = 257.1 per metre.
        near(raw, 257.1, 1e-3);
        assert!(hot < 0.1 * raw && old > 5.0 * hot && old < raw);
    }
}
