//! Water in paper and cloth, dust, and grease in the washing-up.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_fluid::drops_and_spray::washburn_distance;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::extended::surface::Weave;

use super::bread::plate;
use super::{ball, charted, ground, put, smooth, text};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain, term};
use crate::surfaces::{bare, layer};
use crate::{Cx, Group, Parts, Phenomenon, input, library, rgb};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
const ROOM: Light = Light::Bare(28.0, 190.0);

// ---------------------------------------------------------------- paper

/// Curvature (1/m) of a sheet of the thickness `thick` that grows by `growth` where it is damp, `tau` diffusion
/// times after one side became damp. Moisture `m(z)` bends an even plate by `κ = 12 ε/h³ ∫ m (z − h/2) dz`;
/// the damp side is at `z = h`, nothing leaves at `z = 0`.
///
/// Terms: PH-27-013
fn curl(growth: f64, thick: f64, tau: f64) -> f64 {
    // Series of the diffusion: m = 1 − Σ 4 (−1)ⁿ/(π(2n+1)) cos((n+½)π z/h) exp(−(n+½)²π² τ).
    let bend: f64 = (0..400)
        .map(|n| {
            let k = (f64::from(n) + 0.5) * PI;
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            // ∫₀¹ cos(kz)(z − ½) dz with cos k = 0, sin k = ±1.
            let part = sign * 0.5 / k - 1.0 / (k * k);
            -2.0 * sign / k * part * (-k * k * tau).exp()
        })
        .sum();
    12.0 * growth / thick * bend
}

fn curled_paper(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    // Copy paper of 0.1 mm grows across its fibres by about 0.8 % from dry to damp.
    let (thick, growth) = (1.0e-4, 0.008 * cx.get("damp") * 1e-2);
    // Moisture crosses the sheet with about 1.5·10⁻¹¹ m²/s (order of magnitude, unverified).
    let tau = 1.5e-11 * cx.time / (thick * thick);
    let k = curl(growth, thick, tau).max(1e-6);
    let sheet = |k: f64, half: (f64, f64), s: u64| {
        Surf::grid(120, 90, false, |u, w| {
            let (a, z) = (half.0 * (2.0 * u - 1.0), half.1 * (1.0 - 2.0 * w));
            // The fibres are not quite even, so neither is the curl.
            let k = k * (1.0 + 0.10 * noise(seed + s, v(0.0, 0.0, z * 9.0), 2) + 0.9 * z);
            let q = k * a;
            let soft = 3.0e-4 * noise(seed + s + 1, v(a, 0.0, z) * 28.0, 3);
            // A roll that closes slides over itself.
            let r = (1.0 - 0.006 * q.abs().max(PI) + 0.006 * PI) / k;
            v(r * q.sin(), r * (1.0 - q.cos()) + soft.abs(), z)
        })
    };
    // Damp dishcloth under the first sheet: the source of the moisture.
    let cloth_high = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        0.0018
            + 0.0012 * noise(seed + 5, p * 24.0, 3)
            + 0.0011 * smooth(0.10, 0.13, x.abs().max(1.15 * z.abs()))
    };
    let mut cloth = Surf::heights((0.135, 0.115), (240, 200), |x, z| {
        cloth_high(x, z).max(2e-4)
    });
    cloth.map(|p| {
        let e = 1.0 + 0.02 * noise(seed + 6, p * 14.0, 2);
        v(p.x * e, p.y, p.z * e)
    });
    let at = v(-0.045, 0.0, 0.0);
    let page = put(
        sheet(k, (0.0525, 0.074), 10),
        0.30,
        0.0,
        at + v(0.0, 0.0034, 0.0),
    );
    let dry = put(
        sheet(0.35, (0.0525, 0.074), 20),
        -0.18,
        0.0,
        v(0.165, 0.0006, 0.018),
    );
    Ok(vec![
        put(cloth, 0.12, 0.0, at).round(stuff::linen([0.20, 0.31, 0.36], 1.3e-3, 511)?)?,
        page.round(stuff::leaf_of_paper([0.86, 0.86, 0.84], 512)?)?,
        dry.round(stuff::leaf_of_paper([0.86, 0.86, 0.84], 514)?)?,
    ]
    .into())
}

pub(super) const CURLED_PAPER: Phenomenon = Phenomenon {
    id: "curled_paper",
    label: "片面が湿って反った紙",
    group: Group::Matter,
    terms: &["PH-27-013"],
    about: "湿った布に置いた紙は、下の面から水気がしみ込んで伸び、乾いた側へ巻く。水気が全体に回ると平らに戻る。右は乾いたままの紙。伸びと水気の進む速さは代表値",
    inputs: &[
        input(
            "damp",
            "紙の湿り（乾きから飽和まで）",
            "%",
            40.0,
            0.0,
            100.0,
        ),
        SEED,
    ],
    duration: Some(400.0),
    view: View::new([0.05, 0.20, 0.33], [0.035, 0.016, 0.0], 36.0, ROOM),
    build: curled_paper,
};

// ---------------------------------------------------------------- wet cloth

/// Height (m) of the water in a hanging cloth: capillary pull against drag (`dL/dt = a/L`), and drying on both
/// sides (`−b L`): `L² = (a/b)(1 − e^(−2bt))`.
///
/// Terms: PH-27-014, PH-05-048
fn climb(seconds: f64, pore: f64, dry: f64) -> Result<f64, String> {
    // Washburn's length after one second gives `a = L²/2t`.
    let one = washburn_distance(0.0728, 1.0e-3, pore, PI / 3.0, 1.0, 1.0).map_err(text)?;
    let a = 0.5 * one * one;
    Ok(if dry * seconds < 1e-6 {
        (2.0 * a * seconds).sqrt()
    } else {
        (a / dry * (1.0 - (-2.0 * dry * seconds).exp())).sqrt()
    })
}

fn wet_cloth(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    // Water leaves each side at `e` kg m⁻² s⁻¹; the cloth holds 0.35 mm of water.
    let e = 2.0 * 2.2e-5 * (1.0 - cx.get("humidity") * 1e-2) / 0.5;
    let high = climb(cx.time, cx.get("pore") * 1e-6, e / (1000.0 * 0.35e-3))?;
    let (rail, bowl) = (0.36, 0.030);
    let half = 0.085;
    let fold = |x: f64, y: f64| {
        let q = ((rail - y) / rail).clamp(0.0, 1.0);
        let p = v(x * 11.0, y * 2.5, 0.0);
        0.013 * q.sqrt() * (x * 95.0 + 2.2 * noise(seed, p * 0.7, 2)).sin()
            + 0.006 * noise(seed + 1, p, 3) * q
    };
    // Over the rail and down on both sides; the front hem hangs in the bowl.
    let r = 0.0085;
    let (front, back) = (rail - 0.008, 0.17);
    let long = front + PI * r + back;
    let cloth = Surf::grid(260, 620, false, |u, w| {
        let x = half * (2.0 * u - 1.0) * (1.0 - 0.10 * smooth(0.0, 0.3, (1.0 - w) * long / rail));
        let s = (1.0 - w) * long;
        if s < front {
            let y = 0.008 + s;
            v(x, y, r + fold(x, y) + 0.010 * smooth(0.10, 0.0, y))
        } else if s < front + PI * r {
            let a = (s - front) / r;
            v(x, rail + r * a.sin(), r * a.cos())
        } else {
            let y = rail - (s - front - PI * r);
            v(x, y, -r + 0.6 * fold(x + 0.4, y))
        }
    });
    let n = 261;
    let at: Vec<[f64; 2]> = cloth
        .v
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let s = (1.0 - (i / n) as f64 / 620.0) * long;
            let q = v(p.x, s, 0.0);
            // Threads carry the water unevenly.
            let rim = high * (1.0 + 0.10 * noise(seed + 3, q * 26.0, 3))
                + 0.0025 * noise(seed + 4, v(p.x * 900.0, s * 60.0, 0.0), 2);
            let above = s - (bowl - 0.004);
            // A little water runs ahead in the finest gaps.
            [smooth(rim + 0.006, rim - 0.004, above), 0.0]
        })
        .collect();
    let dry = [0.52, 0.55, 0.52];
    let chart = |a: f64, _: f64| {
        // Water between the fibres lets light run deeper, so more of it is swallowed (Lekner & Dorf 1988):
        // here the absorption along the path grows by 2.4 (unverified).
        std::array::from_fn(|k| {
            let r: f64 = dry[k];
            let ks = (1.0 - r).powi(2) / (2.0 * r) * (1.0 + 2.4 * a);
            1.0 + ks - (ks * ks + 2.0 * ks).sqrt()
        })
    };
    let pitch = 1.1e-3;
    let m = |alpha: f64, index: f64, s: u32| -> Result<_, String> {
        let mut k = ground(
            0.25,
            0.0009,
            index,
            Grain::even(alpha),
            vec![term(Pattern::Weave, pitch, 0.12 * pitch, 521)],
            s,
        );
        k.tone = grain(
            0.55,
            (0.0, 1.0),
            vec![
                term(Pattern::Weave, pitch, 0.4, 521),
                fractal([0.0009, 0.04, 0.0009], 2, 0.16, s + 1),
                fractal([0.04, 0.0009, 0.0009], 2, 0.16, s + 2),
            ],
        );
        k.woven(Weave {
            fuzz: if index > 1.0 { 0.0 } else { 0.04 },
            ..Weave::default()
        })
    };
    let wet: Vec<bool> = at.iter().map(|a| a[0] > 0.5).collect();
    let mut parts = charted(
        cloth,
        &at,
        chart,
        |i| usize::from(wet[i]),
        vec![m(0.8, 1.0, 522)?, m(0.42, 1.33, 525)?],
    )?;
    let mut wood = Surf::default();
    let x = 0.155;
    wood.add(Surf::tube(
        &[v(-x, rail, 0.0), v(0.0, rail, 0.0), v(x, rail, 0.0)],
        24,
        |_| r - 0.0009,
    ));
    parts.push(wood.round(stuff::pine(0.2, 527)?)?);
    let mut posts = Surf::default();
    for s in [-1.0, 1.0] {
        posts.add(Surf::block(
            v(s * x - 0.009, 0.0, -0.009),
            v(s * x + 0.009, rail + 0.02, 0.009),
            0.002,
        ));
        posts.add(Surf::block(
            v(s * x - 0.010, 0.0, -0.075),
            v(s * x + 0.010, 0.016, 0.075),
            0.002,
        ));
    }
    parts.push(posts.with(stuff::pine(0.2, 528)?)?);
    let bowl_c = v(0.0, 0.0, 0.022);
    let mut dish = Surf::lathe(
        &[
            (0.0, 0.003),
            (0.045, 0.003),
            (0.047, 0.0),
            (0.051, 0.0),
            (0.085, 0.022),
            (0.098, 0.044),
            (0.0985, 0.0455),
            (0.0960, 0.0455),
            (0.082, 0.024),
            (0.049, 0.0055),
            (0.0, 0.005),
        ],
        160,
    );
    dish.map(|p| p + bowl_c);
    parts.push(dish.round(stuff::glaze([0.72, 0.71, 0.67], 0.07, 529)?)?);
    let mut pool = Surf::grid(120, 1, true, |u, w| {
        let a = 2.0 * PI * u;
        v(
            0.0875 * (1.0 - w) * a.cos(),
            bowl,
            -0.0875 * (1.0 - w) * a.sin(),
        )
    });
    pool.map(|p| p + bowl_c);
    parts.push(pool.with(shallow(0.02)?)?);
    Ok(parts.into())
}

pub(super) const WET_CLOTH: Phenomenon = Phenomenon {
    id: "wet_cloth",
    label: "水を吸い上げる布",
    group: Group::Water,
    terms: &["PH-27-014", "PH-05-048"],
    about: "繊維のすき間の毛細管力が水を引き上げ、抵抗と表面からの蒸発で止まる。濡れた所は光が深く入って暗く見える。流れやすさは有効半径で表す（代表値）。布のひだは決まった形、水の縁のむらは乱数",
    inputs: &[
        input("pore", "すき間の有効半径", "µm", 1.6, 0.05, 20.0),
        input("humidity", "部屋の湿度", "%", 50.0, 0.0, 100.0),
        SEED,
    ],
    duration: Some(2400.0),
    view: View::new([-0.16, 0.30, 0.80], [0.0, 0.185, 0.0], 32.0, ROOM),
    build: wet_cloth,
};

// ---------------------------------------------------------------- ink

/// Radius (m) of a stain: the drop feeds a disc of cloth of the depth `deep` and the porosity `open`, whose
/// front moves by Darcy's law, `dA/dt = 4π a / ln(R²/r²)`; it stops when the drop is used up.
///
/// Terms: PH-27-016, PH-05-047
fn stain(seconds: f64, volume: f64, foot: f64, a: f64) -> (f64, f64) {
    let (deep, open) = (3.2e-4, 0.65);
    let last = (volume / (PI * deep * open)).sqrt();
    let mut r = foot * 1.02;
    let steps = 2000;
    // Even steps in the square root of the time: the start is fast.
    let end = seconds.max(0.0).sqrt();
    for i in 0..steps {
        let (p, q) = (
            end * f64::from(i) / f64::from(steps),
            end * f64::from(i + 1) / f64::from(steps),
        );
        let area = r * r + 4.0 * a * (q * q - p * p) / (r * r / (foot * foot)).ln();
        r = area.sqrt();
        if r >= last {
            return (last.max(foot), last);
        }
    }
    (r, last)
}

fn ink_stain(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x1A4);
    let one = washburn_distance(0.055, 1.2e-3, cx.get("pore") * 1e-6, PI / 3.0, 1.0, 1.0)
        .map_err(text)?;
    let a = 0.5 * one * one;
    // Drops from a pipette or a pen: volume in µl and the moment they fell.
    let drops: Vec<(f64, f64, f64, f64)> = [
        (-0.022, 0.006, 190.0, 0.0),
        (0.036, -0.016, 90.0, 25.0),
        (0.020, 0.030, 36.0, 45.0),
        (-0.046, -0.030, 14.0, 60.0),
    ]
    .into_iter()
    .chain((0..16u32).map(|i| {
        let u = |k| rng.uniform_f64(i, 0, k);
        let q = 0.030 + 0.045 * u(0);
        let b = 2.0 * PI * u(1);
        (
            -0.022 + q * b.cos(),
            0.006 + 0.8 * q * b.sin(),
            0.15 + 1.6 * u(2).powi(3),
            0.0,
        )
    }))
    .collect();
    let discs: Vec<(f64, f64, f64, f64, f64)> = drops
        .iter()
        .filter(|d| cx.time > d.3)
        .map(|&(x, z, v, t)| {
            let volume = v * 1e-9;
            // The drop first lies as a cap about a third as high as wide.
            let foot = (volume * 1.6).cbrt() * 0.75;
            let (r, last) = stain(cx.time - t, volume, foot, a);
            (x, z, r, last, foot)
        })
        .collect();
    let half = (0.105, 0.085);
    let hem = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        0.0016
            + 0.0011 * noise(seed + 1, p * 17.0, 3)
            + 0.0035 * (noise(seed + 2, p * 6.0, 2)).max(0.0)
    };
    let cloth = Surf::heights((2.0 * half.0, 1.6 * half.1), (760, 560), hem);
    let at: Vec<[f64; 2]> = cloth
        .v
        .iter()
        .map(|p| {
            let (mut dye, mut wet) = (0.0f64, 0.0f64);
            for (x, z, r, last, _) in &discs {
                let (dx, dz) = (p.x - x, p.z - z);
                if dx.abs().max(dz.abs()) > 1.6 * r {
                    continue;
                }
                let d = dx.hypot(dz);
                // Threads lead along the two directions of the cloth.
                let along = 1.0 + 0.022 * (4.0 * dz.atan2(dx)).cos();
                let fine = 0.05 * noise(seed + 3, v(p.x * 1300.0, 0.0, p.z * 130.0), 2)
                    + 0.05 * noise(seed + 4, v(p.x * 130.0, 0.0, p.z * 1300.0), 2);
                let blot = 0.10 * noise(seed + 5, v(p.x, 0.0, p.z) * 75.0, 3);
                let q = d / (r * (along + (fine + blot) * (0.4 + 0.6 * r / last)));
                wet = wet.max(smooth(1.02, 0.97, q));
                // The fibres hold some of the dye back, so clear water leads; what arrives at the rim stays.
                let inside = smooth(0.95, 0.87, q);
                let rim = 0.55 * (-(q - 0.88).abs() / 0.05).exp();
                dye = dye.max(inside * (0.62 - 0.12 * q + rim));
            }
            [dye, wet]
        })
        .collect();
    let chart = |dye: f64, wet: f64| {
        let white = [0.80, 0.79, 0.75];
        // Blue-black ink: absorbs red most.
        let eat = [5.2, 3.6, 1.25];
        std::array::from_fn(|k| white[k] * (1.0 - 0.24 * wet) * (-eat[k] * dye).exp())
    };
    let pitch = 8.0e-4;
    let mut kit = ground(
        0.2,
        0.001,
        1.0,
        Grain::even(0.8),
        vec![term(Pattern::Weave, pitch, 0.14 * pitch, 531)],
        531,
    );
    kit.tone = grain(
        0.5,
        (0.0, 1.0),
        vec![
            term(Pattern::Weave, pitch, 0.45, 531),
            fractal([0.0007, 0.0007, 0.03], 2, 0.14, 532),
            fractal([0.03, 0.0007, 0.0007], 2, 0.14, 533),
        ],
    );
    kit.lying = true;
    let m = kit.woven(Weave {
        fuzz: 0.03,
        ..Weave::default()
    })?;
    let mut parts = charted(cloth, &at, chart, |_| 0, vec![m])?;
    // What is still on top of the cloth.
    let mut beads = Surf::default();
    for (x, z, r, last, foot) in &discs {
        let left = 1.0 - (r / last).powi(2);
        if left > 0.02 && *foot > 8e-4 {
            let w = foot * left.cbrt();
            beads.add(ball(
                v(*x, hem(*x, *z) - 1e-4, *z),
                v(w, 0.55 * w * left.sqrt(), w),
                24,
            ));
        }
    }
    if !beads.t.is_empty() {
        parts.push(beads.round(stuff::glaze([0.006, 0.008, 0.022], 0.03, 534)?)?);
    }
    // Pen that dropped them.
    let d = v(0.83, 0.0, -0.55).normalized();
    let nib = v(0.052, 0.0092, 0.052);
    let body: Vec<V> = (0..=40)
        .map(|i| nib + d * (0.0032 * f64::from(i)))
        .collect();
    let pen = Surf::tube(&body, 28, |i| {
        let s = 0.0032 * i as f64;
        0.0012 + 0.0046 * smooth(0.004, 0.030, s) - 0.0012 * smooth(0.112, 0.128, s)
    });
    parts.push(pen.round(stuff::glaze([0.018, 0.020, 0.024], 0.06, 535)?)?);
    let tip = Surf::tube(
        &[nib - d * 0.013, nib - d * 0.004, nib + d * 0.006],
        16,
        |i| [0.0003, 0.0012, 0.0019][i],
    );
    parts.push(tip.round(crate::surfaces::metal("Au", 0.12)?)?);
    Ok(parts.into())
}

pub(super) const INK_STAIN: Phenomenon = Phenomenon {
    id: "ink_stain",
    label: "布ににじむインク",
    group: Group::Matter,
    terms: &["PH-27-016", "PH-05-047"],
    about: "落ちたインクが織り目のすき間へ吸い込まれ、広がるほど遅くなり、しずくが尽きた所で止まる。透明な水が先に進み、色素は縁にたまる。色素の遅れと縁の濃さは代表値、落ちた場所と縁の乱れは乱数",
    inputs: &[
        input("pore", "すき間の有効半径", "µm", 0.5, 0.05, 10.0),
        SEED,
    ],
    duration: Some(240.0),
    view: View::new([0.01, 0.155, 0.13], [0.004, 0.002, 0.006], 38.0, ROOM),
    build: ink_stain,
};

// ---------------------------------------------------------------- dust

/// Share of a shelf covered after `seconds` by flakes that land at random, for `load` kg of dust per m³ of air.
/// A 10 µm grain settles by Stokes' law; flakes cover four times the area of a ball of their weight.
///
/// Terms: PH-27-019
fn dusted(seconds: f64, load: f64) -> f64 {
    let (d, rho, mu) = (1.0e-5, 2500.0, 1.81e-5);
    let fall = rho * 9.80665 * d * d / (18.0 * mu);
    let flux = load * fall / (rho * PI / 6.0 * d * d * d);
    1.0 - (-flux * PI * d * d * seconds).exp()
}

fn dusty_shelf(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xD057);
    let load = cx.get("dust") * 1e-9;
    let all = dusted(cx.time, load);
    // The vase was moved a week before the end of the time.
    let fresh = dusted(cx.time.min(7.0 * 86_400.0), load);
    let (half, top) = ((0.27, 0.125), 0.022);
    let stood = v(-0.085, 0.0, 0.012);
    let vase_r = 0.036;
    let finger = |x: f64, z: f64| {
        // One stroke of a finger in front.
        let q = (x - 0.035) / 0.085;
        let mid = 0.062 - 0.016 * q * q + 0.004 * (2.6 * q).sin();
        smooth(0.0072, 0.0058, (z - mid).abs()) * smooth(1.08, 0.98, q.abs())
    };
    let cover = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let patchy = 1.0 + 0.45 * noise(seed, p * 26.0, 4) + 0.35 * noise(seed + 1, p * 420.0, 3);
        let foot = smooth(
            vase_r + 0.0007,
            vase_r - 0.0007,
            (x - stood.x).hypot(z - stood.z),
        );
        let c = (all + (fresh - all) * foot) * patchy;
        let swept = finger(x, z);
        // The finger pushes the dust to the rims of its track.
        let rim = smooth(0.0, 0.5, swept) * smooth(1.0, 0.5, swept);
        (c * (1.0 - 0.93 * swept) + 0.8 * all * rim).clamp(0.0, 0.97)
    };
    let sheet = Surf::heights((half.0 - 0.003, half.1 - 0.003), (900, 420), |_, _| {
        top + 1.5e-4
    });
    // Shares in steps: the sheet is open between the flakes.
    const STEPS: usize = 28;
    let mut bins: Vec<Surf> = vec![Surf::default(); STEPS];
    for t in &sheet.t {
        let c = (t
            .iter()
            .map(|&i| sheet.v[i as usize])
            .fold(v(0.0, 0.0, 0.0), |a, b| a + b))
            * (1.0 / 3.0);
        let k = ((cover(c.x, c.z) * STEPS as f64) as usize).min(STEPS - 1);
        let b = &mut bins[k];
        let s = b.v.len() as u32;
        b.v.extend(t.iter().map(|&i| sheet.v[i as usize]));
        b.t.push([s, s + 1, s + 2]);
    }
    let mut parts: Vec<Primitive> = Vec::new();
    for (k, b) in bins.into_iter().enumerate() {
        if b.t.is_empty() {
            continue;
        }
        let share = (k as f64 + 0.5) / STEPS as f64;
        let grey = Kit {
            tones: [[0.27, 0.26, 0.24], [0.44, 0.425, 0.395]]
                .map(rgb::reflectance)
                .to_vec(),
            tone: grain(0.5, (0.0, 1.0), vec![fractal([0.002; 3], 4, 0.5, 541)]),
            index: 1.0,
            alpha: Grain::even(0.9),
            relief: None,
            through: 0.25,
            lying: true,
        }
        .woven(Weave {
            open: 1.0 - share,
            ..Weave::default()
        })?;
        parts.push(b.with(grey)?);
    }
    let board = Surf::block(v(-half.0, 0.0, -half.1), v(half.0, top, half.1), 0.0025);
    parts.push(board.with(stuff::walnut(0.75, 542)?)?);
    // Lint: fibres of clothes, and crumbs of a tenth of a millimetre.
    let hairs = (0..8u64)
        .map(|k| {
            let path: Vec<V> = (0..=18)
                .map(|i| {
                    let q = f64::from(i) / 18.0;
                    let w = |s: u64| {
                        noise(800 + 3 * k + s, v(2.2 * q, 0.0, 0.0), 2)
                            - noise(800 + 3 * k + s, v(0.0, 0.0, 0.0), 2)
                    };
                    v(q - 0.5 + 0.2 * w(0), 0.018 + 0.05 * w(1).abs(), 0.55 * w(2))
                })
                .collect();
            shared(Surf::tube(&path, 5, |_| 0.0042), false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let count = (2600.0 * all).min(4000.0) as u32;
    let mut lint: Vec<HerdCopy> = Vec::new();
    let mut crumbs: Vec<HerdCopy> = Vec::new();
    for i in 0..count * 8 {
        let u = |k| rng.uniform_f64(i, 5, k);
        let (x, z) = (
            (half.0 - 0.004) * (2.0 * u(0) - 1.0),
            (half.1 - 0.004) * (2.0 * u(1) - 1.0),
        );
        let on = cover(x, z) / all.max(1e-9);
        if u(2) > on {
            continue;
        }
        if i < count {
            lint.push(HerdCopy {
                mesh: i % 8,
                rotation: upright(v(0.0, 1.0, 0.0), 2.0 * PI * u(3)),
                scale: 0.0012 + 0.0065 * u(4).powi(3),
                position: v(x, top + 1.5e-4, z),
            });
        } else {
            crumbs.push(HerdCopy {
                mesh: 0,
                rotation: upright(v(u(5) - 0.5, 1.0, u(6) - 0.5), 2.0 * PI * u(3)),
                scale: 3.5e-5 + 1.2e-4 * u(4).powi(5),
                position: v(x, top + 1.6e-4, z),
            });
        }
    }
    if !lint.is_empty() {
        parts.push(herd(
            hairs,
            lint,
            stuff::leaf(&[[0.30, 0.31, 0.34], [0.66, 0.65, 0.62]], 543)?,
        ));
    }
    if !crumbs.is_empty() {
        let mut one = ball(v(0.0, 0.0, 0.0), v(1.0, 0.7, 0.9), 6);
        one.map(|p| p * (1.0 + 0.4 * noise(9, p * 1.6, 2)));
        parts.push(herd(
            vec![shared(one, true)?],
            crumbs,
            stuff::leaf(&[[0.42, 0.39, 0.34], [0.6, 0.58, 0.54]], 544)?,
        ));
    }
    // The vase beside its old place.
    let outline: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let q = f64::from(i) / 60.0;
            let r = 0.036 + 0.021 * (PI * (q * 1.05).min(1.0)).sin().powf(1.3)
                - 0.017 * smooth(0.55, 0.92, q)
                + 0.006 * smooth(0.93, 1.0, q);
            (r, 0.165 * q)
        })
        .collect();
    let mut profile = vec![(0.0, 0.0)];
    profile.extend(outline.iter().copied());
    profile.extend(
        outline
            .iter()
            .rev()
            .take(24)
            .map(|p| (p.0 - 0.0035, p.1 + 0.0002)),
    );
    profile.push((0.0, 0.11));
    let vase = put(Surf::lathe(&profile, 160), 0.0, 0.0, v(0.055, top, -0.050));
    parts.push(vase.round(stuff::glaze([0.10, 0.20, 0.24], 0.06, 545)?)?);
    Ok(parts.into())
}

pub(super) const DUSTY_SHELF: Phenomenon = Phenomenon {
    id: "dusty_shelf",
    label: "棚に積もった埃と、花瓶の跡",
    group: Group::Matter,
    terms: &["PH-27-019"],
    about: "空中の粒が沈んで棚を覆う割合を、粒の重さと沈む速さから計算する。花瓶を一週間前にどけた跡と、指でなぞった跡は埃が少ない。まだらと繊維くずの場所は乱数",
    inputs: &[
        input("dust", "空気中の粗い埃", "µg/m³", 7.0, 0.0, 200.0),
        SEED,
    ],
    duration: Some(300.0 * 86_400.0),
    view: View::new([-0.05, 0.19, 0.36], [-0.018, 0.032, 0.0], 36.0, ROOM),
    build: dusty_shelf,
};

// ---------------------------------------------------------------- washing

/// Shallow water seen from above: its face mirrors, and light goes on without a change of direction. That
/// things under water seem lifted by a quarter of the depth is left out.
fn shallow(deep: f64) -> Result<echo_light::integrator::Material, String> {
    let w = library::clear("water")?;
    Ok(bare(vec![layer(
        move |l| w.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(deep),
    )]))
}

/// Tensions and shape of a drop of oil on a dish under water with `soap` mol/m³ of detergent: tension between
/// oil and water (N/m), contact angle in the oil (rad), and the share that comes off per second.
///
/// Terms: PH-27-015, PH-23-005
fn grease(soap: f64) -> (f64, f64, f64) {
    // Szyszkowski's law up to the critical concentration of 8 mol/m³, at 40 °C; tensions of the dish against
    // water 0.043 and oil 0.013 N/m (unverified).
    let lower = 2.0 * 8.314_462_618 * 313.15 * 3.2e-6 * (1.0 + soap.min(8.0)).ln();
    let tension = (0.050 - lower).max(1e-3);
    let angle = ((0.043 - lower - 0.013) / tension).clamp(-1.0, 1.0).acos();
    let work = tension * (1.0 + angle.cos());
    (tension, angle, 3.0e-3 * (-work / 0.012).exp())
}

/// Radius of the sphere and height of its middle for a cap of a volume and an angle.
fn cap(volume: f64, angle: f64) -> (f64, f64) {
    let c = angle.cos();
    let r = (3.0 * volume / (PI * (1.0 - c).powi(2) * (2.0 + c))).cbrt();
    (r, -r * c)
}

fn soap_clean(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x50AF);
    let level = 0.0125;
    let mut parts: Vec<Primitive> = Vec::new();
    let (mut oil, mut dishes) = (Surf::default(), Surf::default());
    let mut pools = Surf::default();
    let mut suds: Vec<HerdCopy> = Vec::new();
    for (soap, x) in [(0.0, -0.098), (cx.get("soap"), 0.098)] {
        let at = v(x, 0.0, 0.0);
        let (tension, angle, rate) = grease(soap);
        let gone = 1.0 - (-rate * cx.time).exp();
        dishes.add(put(plate(0.094), 0.0, 0.0, at));
        pools.add(put(
            Surf::grid(140, 1, true, |u, w| {
                let a = 2.0 * PI * u;
                let r = 0.0762 * (1.0 - w);
                v(r * a.cos(), level, -r * a.sin())
            }),
            0.0,
            0.0,
            at,
        ));
        for i in 0..150u32 {
            let u = |k| rng.uniform_f64(i, 3, k);
            // The same drops on both dishes.
            let (b, q) = (2.0 * PI * u(0), 0.051 * u(1).sqrt());
            let c = at + v(q * b.cos(), 0.005, q * b.sin());
            let volume = 1.0e-9 * (0.3 + 34.0 * u(2).powi(5));
            let free = u(3) < gone;
            if free {
                // On the surface the oil lies as a thin lens.
                let r = (volume * 2.2).cbrt();
                let e = at + v(1.3 * (c.x - at.x), level, 1.3 * c.z);
                oil.add(ball(e, v(1.35 * r, 0.32 * r, 1.35 * r), 16));
                continue;
            }
            let (r, up) = cap(volume, angle);
            // Buoyancy flattens nothing at this size; a bead keeps the shape of a ball.
            let mut s = ball(v(0.0, up, 0.0), v(r, r, r), 22);
            let grow = 1.0 + 0.35 * (angle < 1.2) as u8 as f64;
            s.map(|p| {
                let y = p.y.max(0.0);
                let w = 1.0
                    + 0.16
                        * noise(seed + u64::from(i), v(p.x, 0.0, p.z) * (0.8 / r), 2)
                        * (1.0 - y / (r + up).max(1e-9));
                v(p.x * w * grow, y / (grow * grow) + 1e-5, p.z * w * grow)
            });
            s.map(|p| p + c);
            oil.add(s);
        }
        if soap > 0.0 {
            // Suds: the detergent keeps films alive.
            let n = (260.0 * (1.0 - tension / 0.05)) as u32;
            for i in 0..n {
                let u = |k| rng.uniform_f64(i, 9, k);
                let b = 0.8 + 2.2 * u(0) * u(5) + 0.3 * noise(3, v(f64::from(i), 0.0, 0.0), 1);
                let size = 0.0007 + 0.0042 * u(1).powi(3);
                let q = 0.074 - size - 0.020 * u(2).powi(2);
                suds.push(HerdCopy {
                    mesh: 0,
                    rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                    scale: size,
                    position: at + v(q * b.cos(), level, -q * b.sin()),
                });
            }
        }
    }
    parts.push(dishes.round(stuff::glaze([0.82, 0.82, 0.80], 0.05, 551)?)?);
    let mut fat = stuff::Kit {
        tones: [[0.52, 0.13, 0.008], [0.74, 0.28, 0.02]]
            .map(rgb::reflectance)
            .to_vec(),
        tone: grain(0.5, (0.0, 1.0), vec![fractal([0.004; 3], 3, 0.5, 552)]),
        index: 1.12,
        alpha: Grain::even(0.05),
        relief: None,
        through: 0.0,
        lying: false,
    };
    fat.through = 0.2;
    parts.push(oil.round(fat.made()?)?);
    parts.push(pools.with(shallow(level - 0.005)?)?);
    if !suds.is_empty() {
        let dome = Surf::lathe(
            &(0..=14)
                .map(|i| {
                    let (s, c) = (0.5 * PI * f64::from(i) / 14.0).sin_cos();
                    (if i == 14 { 0.0 } else { c }, s)
                })
                .collect::<Vec<_>>(),
            32,
        );
        let w = library::clear("water")?;
        let film = bare(vec![layer(
            move |l| w.refractive_index(l).unwrap_or(f64::NAN),
            ScalarField::Uniform(1.3e-6),
        )]);
        parts.push(herd(vec![shared(dome, true)?], suds, film));
    }
    Ok(parts.into())
}

pub(super) const SOAP_CLEAN: Phenomenon = Phenomenon {
    id: "soap_clean",
    label: "洗剤で丸まって離れる油汚れ",
    group: Group::Water,
    terms: &["PH-27-015", "PH-23-005"],
    about: "水を張った二枚の皿。左は水だけ、右は洗剤入り。洗剤が水と油の間の張力を下げ、張力の釣り合いで油が皿から丸まり、浮いて離れる。水の底が浮き上がって見える効果は省く。油の量と場所は同じ乱数、張力の値は未照合",
    inputs: &[input("soap", "洗剤", "mol/m³", 8.0, 0.0, 30.0), SEED],
    duration: Some(900.0),
    view: View::new([0.0, 0.25, 0.20], [0.0, 0.006, 0.004], 44.0, ROOM),
    build: soap_clean,
};

// ---------------------------------------------------------------- walking water

/// Levels (m) in a full and an empty glass of the bore area `area` joined by a strip that conducts
/// `flow` m³/s per metre of difference.
///
/// Terms: PH-05-047, PH-05-048
fn levels(first: f64, seconds: f64, sides: f64, area: f64, flow: f64) -> (f64, f64) {
    // One middle glass takes from `sides` glasses: the difference dies away as e^(−t/τ).
    let rate = flow / area * (1.0 + sides);
    let gap = first * (-rate * seconds).exp();
    let full = (sides * first + gap) / (1.0 + sides);
    (full, full - gap)
}

fn wicking(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (r, high) = (0.031, 0.092);
    let first = 0.070;
    // Kitchen paper folded to a strip 4 cm wide with 1.2 mm of paper across it; permeability in
    // 10⁻¹¹ m² (unverified).
    let strip = 0.165;
    let k = cx.get("permeability") * 1e-11;
    let flow = k * 998.0 * 9.81 / 1.0e-3 * (0.04 * 1.2e-3) / strip;
    // The strip fills first.
    let soak = {
        let pull = 2500.0;
        0.5 * strip * strip * 0.8 * 1.0e-3 / (k * pull)
    };
    let front = (cx.time / soak).sqrt().min(1.0);
    let (full, middle) = levels(first, (cx.time - soak).max(0.0), 2.0, PI * r * r, flow);
    let mut parts: Vec<Primitive> = Vec::new();
    let red = |l: f64| 50.0 / (1.0 + ((l - 585.0) / 9.0).exp()) + 1.0;
    let blue = |l: f64| {
        50.0 * (-((l - 628.0) / 52.0).powi(2)).exp() + 6.0 * (-((l - 410.0) / 40.0).powi(2)).exp()
    };
    for (k, level) in [(0u32, full), (1, middle), (2, full)] {
        let at = v(0.088 * (f64::from(k) - 1.0), 0.0, 0.0);
        let dye = |l: f64| match k {
            0 => red(l),
            1 => 0.5 * (red(l) + blue(l)),
            _ => blue(l),
        };
        let g = super::tumbler(
            r,
            high,
            0.0018,
            level,
            Some(super::medium(dye, |_| 0.0, 0.0)?),
        )?;
        parts.extend(
            Parts::from(g)
                .placed(&crate::Placement {
                    position: at,
                    ..crate::Placement::default()
                })?
                .primitives,
        );
    }
    for (k, from, to) in [(0u64, -0.088, 0.0), (1, 0.088, 0.0)] {
        let s: f64 = if to > from { 1.0 } else { -1.0 };
        // Up the wall, over both rims, and down.
        let (a, b) = (from + s * (r - 0.0065), to - s * (r - 0.0065));
        let foot = 0.010;
        let mut path: Vec<V> = Vec::new();
        for i in 0..=30 {
            let q = f64::from(i) / 30.0;
            path.push(v(
                a - s * 0.004 * (1.0 - q),
                foot + (high + 0.004 - foot) * q,
                0.0,
            ));
        }
        for i in 1..30 {
            let (sn, c) = (PI * f64::from(i) / 30.0).sin_cos();
            path.push(v(
                0.5 * (a + b) - 0.5 * (b - a) * c,
                high + 0.004 + 0.021 * sn,
                0.0,
            ));
        }
        for i in 0..=30 {
            let q = f64::from(i) / 30.0;
            path.push(v(
                b + s * 0.004 * q,
                high + 0.004 - (high + 0.004 - foot) * q,
                0.0,
            ));
        }
        let mut along = vec![0.0];
        for w in path.windows(2) {
            along.push(along[along.len() - 1] + (w[1] - w[0]).norm());
        }
        let total = along[along.len() - 1];
        let half = 0.0175;
        let n = path.len() - 1;
        let across = 40;
        let side = |sgn: f64| {
            Surf::grid(n, across, false, |u, w| {
                let i = (u * n as f64).round() as usize;
                let t = (path[(i + 1).min(n)] - path[i.saturating_sub(1)]).normalized();
                let up = v(-t.y, t.x, 0.0) * sgn;
                let z = half * (2.0 * w - 1.0) * sgn;
                let e = (1.0 - (z / half).powi(8)).max(0.0).sqrt();
                let crease = 0.0008 * noise(seed + 30 + k, v(along[i] * 60.0, z * 160.0, sgn), 3);
                path[i] + v(0.0, 0.0, z) + up * (0.0010 * e + crease)
            })
        };
        let mut paper = side(1.0);
        paper.add(side(-1.0));
        let at: Vec<[f64; 2]> = paper
            .v
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let i = j % (n + 1);
                let i = i.min(n);
                let q = along[i] / total;
                let rim = front * (1.0 + 0.05 * noise(seed + 33 + k, v(p.z * 220.0, 0.0, 0.0), 3));
                let wet = if front >= 1.0 {
                    1.0
                } else {
                    smooth(rim + 0.02, rim - 0.01, q)
                };
                [wet, q]
            })
            .collect();
        let tint: [f64; 3] = if k == 0 {
            [0.10, 2.0, 2.2]
        } else {
            [2.2, 1.0, 0.22]
        };
        let chart = move |wet: f64, q: f64| {
            std::array::from_fn(|c| {
                let bare = [0.84, 0.84, 0.82][c];
                // Fibres keep some of the dye: the far end is paler.
                bare * (1.0 - 0.12 * wet) * (-tint[c] * wet * (1.0 - 0.45 * q)).exp()
            })
        };
        let m = ground(
            0.08,
            0.006,
            1.0,
            Grain::even(0.8),
            vec![
                term(Pattern::Grains, 0.0022, 2.6e-4, 562),
                fractal([0.003; 3], 3, 1.4e-4, 563),
            ],
            561,
        );
        parts.extend(charted(paper, &at, chart, |_| 0, vec![m.made()?])?);
    }
    super::nook(cx, parts.into())
}

pub(super) const WICKING: Phenomenon = Phenomenon {
    id: "wicking",
    label: "紙を伝って移る色水",
    group: Group::Water,
    terms: &["PH-05-047", "PH-05-048"],
    about: "両端のコップの色水が紙のすき間を伝い、縁を越えて空のコップへ移る。まず紙が濡れ、そのあと水位の差に比例した流れで水位がそろう。紙の通しやすさは代表値、紙のしわは乱数",
    inputs: &[
        input("permeability", "紙の通しやすさ", "10⁻¹¹ m²", 4.0, 0.1, 50.0),
        SEED,
        super::BACKDROP,
    ],
    duration: Some(6.0 * 3600.0),
    view: View::new(
        [0.030, 0.200, 0.400],
        [0.000, 0.082, 0.000],
        32.0,
        super::CLOUDY,
    ),
    build: wicking,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The bend starts as `6 ε δ (1 − δ)` for a thin damp layer, passes a largest value and ends flat.
    #[test]
    fn paper_curls_and_flattens() {
        let k = |tau: f64| curl(0.004, 1e-4, tau);
        // The moment of the diffusion layer at an early time: ∫m = 2√(τ/π), centred near the face.
        let early = 12.0 * 0.004 / 1e-4 * (2.0 * (1e-3f64 / PI).sqrt() * 0.5 - 1e-3);
        assert!((k(1e-3) / early - 1.0).abs() < 0.02, "{} {early}", k(1e-3));
        let most = (1..200)
            .map(|i| k(0.005 * f64::from(i)))
            .fold(0.0, f64::max);
        // Two halves of a sheet, one damp, bend by 1.5 ε/h (Timoshenko 1925); a smooth front bends less.
        assert!(
            most < 1.5 * 0.004 / 1e-4 && most > 0.6 * 1.5 * 0.004 / 1e-4,
            "{most}"
        );
        assert!(k(5.0) < 1e-3 * most);
    }

    /// Washburn's root law at first; drying sets the end `√(a/b)`.
    #[test]
    fn water_climbs_a_cloth() {
        let a = 0.0728 * 1.6e-6 * 0.5 / 4e-3;
        let one = climb(10.0, 1.6e-6, 1e-4).unwrap();
        assert!(
            (one / (2.0 * a * 10.0f64).sqrt() - 1.0).abs() < 1e-3,
            "{one}"
        );
        let end = climb(1e6, 1.6e-6, 1e-4).unwrap();
        assert!((end / (a / 1e-4).sqrt() - 1.0).abs() < 1e-6);
    }

    /// The stain ends where its cloth holds the whole drop.
    #[test]
    fn a_stain_holds_its_drop() {
        let (r, last) = stain(1e5, 60e-9, 2e-3, 3e-6);
        assert!((r - last).abs() < 1e-12);
        assert!((PI * r * r * 3.2e-4 * 0.65 / 60e-9 - 1.0).abs() < 1e-9);
        // On the way: t = [R²(2 ln(R/r) − 1) + r²]/(4a), the integral of Darcy's radial flow.
        let (r, _) = stain(3.0, 60e-9, 2e-3, 3e-6);
        let f = 2e-3f64;
        let t = (r * r * (2.0 * (r / f).ln() - 1.0) + f * f) / (4.0 * 3e-6);
        assert!((t / 3.0 - 1.0).abs() < 0.05, "{t}");
    }

    #[test]
    fn dust_covers_at_random() {
        // 10 µg/m³ of 10 µm grains: 1.3 ng each, settling at 7.5 mm/s.
        let flux = 10e-9 / 1.309e-12 * 7.53e-3;
        let c = dusted(30.0 * 86_400.0, 10e-9);
        assert!(
            (c - (1.0 - (-flux * PI * 1e-10 * 30.0 * 86_400.0f64).exp())).abs() < 1e-3,
            "{c}"
        );
    }

    /// Without soap the oil lies flat; with it, it stands on the dish like a ball. The cap keeps its volume.
    #[test]
    fn soap_rolls_up_the_oil() {
        let (water, soap) = (grease(0.0), grease(8.0));
        assert!((water.1.to_degrees() - 53.13).abs() < 0.1);
        assert!(soap.1.to_degrees() > 100.0 && soap.0 < 0.4 * water.0 && soap.2 > 10.0 * water.2);
        let (r, up) = cap(1e-9, soap.1);
        let h = r + up;
        assert!((PI * h * h * (3.0 * r - h) / 3.0 / 1e-9 - 1.0).abs() < 1e-9);
    }

    /// The three glasses keep their water and end level.
    #[test]
    fn walking_water_ends_level() {
        for t in [0.0, 3000.0, 1e7] {
            let (full, middle) = levels(0.07, t, 2.0, 3e-3, 1e-7);
            assert!((2.0 * full + middle - 0.14).abs() < 1e-12);
        }
        let (full, middle) = levels(0.07, 1e7, 2.0, 3e-3, 1e-7);
        assert!((full - middle).abs() < 1e-9);
    }
}
