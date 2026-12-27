//! An eye from near and long hair from behind.
//!
//! Terms: PH-16-004, PH-15-027, PH-15-028, PH-15-043, PH-08-083

use std::f64::consts::PI;

use echo_body::musculoskeletal::pupil_steady_diameter_mm;
use echo_body::skin_optics::hair::length_after;
use echo_core::rng::Rng;
use echo_core::units::{Length, Time, Velocity};
use echo_light::integrator::extended::ScalarField;

use super::tools::{
    SEED, Skin, bell, ground, liquid, mix, sheet, skin_ground, smooth, still, text, times,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal, grain};
use crate::surfaces::{bare, layer};
use crate::{Cx, Group, Parts, Phenomenon, input, library};

/// Height of the middle of the eye above the ground.
const HIGH: f64 = 0.30;
/// Radius of the eyeball (m).
const BALL: f64 = 0.0121;

/// How far the lid is shut (0 open, 1 shut) `t` seconds after a blink begins: down in 75 ms, up in 170 ms
/// (order of magnitude, unverified).
///
/// Terms: PH-15-027
fn shut(t: f64) -> f64 {
    smooth(0.0, 0.075, t) - smooth(0.095, 0.265, t)
}

/// Diameter of the pupil (mm) at the time `t` when the light goes from `dim` to `bright` (cd/m²) at `from`:
/// after a latency of 0.25 s it closes with a time constant of 0.35 s (unverified).
///
/// Terms: PH-16-004
fn pupil(dim: f64, bright: f64, from: f64, t: f64) -> Result<f64, String> {
    let a = pupil_steady_diameter_mm(dim, 1.0).map_err(text)?;
    let b = pupil_steady_diameter_mm(bright, 1.0).map_err(text)?;
    let late = (t - from - 0.25).max(0.0);
    Ok(b + (a - b) * (-late / 0.35).exp())
}

/// Opening between the lids: height of the upper and the lower edge (m) at `x` from −1 (inner corner) to 1.
fn slit(x: f64, close: f64) -> (f64, f64) {
    let q = (1.0 - x * x).max(0.0);
    // The corner at the nose lies a little lower.
    let line = 0.0007 * x;
    let low = line - 0.0048 * q.powf(0.70) * (1.0 + 0.10 * x);
    let high = line + 0.0062 * q.powf(0.62) * (1.0 - 0.14 * x);
    (high + (low + 0.0002 - high) * close, low - 0.0003 * close)
}

const HALF: f64 = 0.0140;

/// Front of the eyeball at (x, y), a little outside of it for the lids that lie on it.
fn front(x: f64, y: f64, out: f64) -> f64 {
    let r = BALL + out;
    // Beyond the ball the face goes on flat.
    let q = (x * x + y * y) / (r * r);
    // Smooth from the sphere to a slope that ends.
    r * (1.0 - q * (1.0 + (q / 0.9).powi(4)).powf(-0.25))
        .max(0.0)
        .sqrt()
        - BALL
}

fn eye_closeup(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xE1E);
    let skin = Skin::new();
    let melanin = cx.get("melanin");
    // The lamp comes on after one second; blinks at a quarter and three quarters of the ten seconds.
    let dark = 0.5 * pupil(cx.get("dim"), cx.get("bright"), 1.0, cx.time)? * 1e-3;
    let every = 60.0 / cx.get("blinks").max(0.1);
    let since = (cx.time - 2.5).rem_euclid(every);
    let close = shut(since);
    let at = |x: f64, y: f64, z: f64| v(x, HIGH + y, z);
    let iris = 0.0056;
    // White of the eye with its small vessels; they come from the corners.
    let ball = sheet(
        [220, 160],
        |u, w| {
            let (x, y) = ((2.0 * u - 1.0) * 0.0165, (1.0 - 2.0 * w) * 0.0115);
            let p = v(x, y, front(x, y, 0.0) + BALL);
            // Opening for the iris.
            let r = p.x.hypot(p.y);
            let back = if r < iris {
                0.004 * (1.0 - (r / iris).powi(6))
            } else {
                0.0
            };
            at(p.x, p.y, p.z - BALL - back)
        },
        [2400, 1750],
        |u, w| {
            let p = v((2.0 * u - 1.0) * 16.5, (1.0 - 2.0 * w) * 11.5, 0.0);
            let r = p.x.hypot(p.y);
            let shade = noise(seed + 1, p * 0.22, 3);
            let mut c = mix([0.72, 0.655, 0.60], [0.80, 0.765, 0.73], 0.5 + shade);
            let side = smooth(6.4, 12.0, r);
            // Thin crooked lines where a noise crosses zero, stretched towards the iris.
            for (k, f) in [(0u64, 0.55), (1, 1.1), (2, 2.1)] {
                let warp = 0.55 * noise(seed + 20 + k, p * 0.9, 3);
                let n = noise(seed + 10 + k, v(p.x * 0.16 * f, (p.y + warp) * f, 0.0), 2);
                let wide = 0.030 * side + 0.006;
                let line = (1.0 - (n / wide).abs()).max(0.0)
                    * side
                    * smooth(-0.1, 0.4, noise(seed + 30 + k, p * 0.35, 2));
                c = mix(c, [0.60, 0.13, 0.10], (0.75 - 0.15 * k as f64) * line);
            }
            c = mix(c, [0.66, 0.30, 0.26], 0.45 * smooth(9.5, 13.0, r));
            // Soft dark ring where the clear front begins.
            mix(c, [0.10, 0.085, 0.075], smooth(6.05, 5.45, r))
        },
        ground(
            0.04,
            0.003,
            1.38,
            grain(0.10, (0.05, 0.3), vec![]),
            vec![fractal([0.0009; 3], 2, 1.5e-5, 1801)],
            1800,
        )
        .made()?,
    )?;
    // Iris: a disc with fibres that crowd together as the pupil opens.
    let hue = cx.get("iris");
    let disc = sheet(
        [256, 40],
        |u, w| {
            let r = dark + (iris + 0.0003 - dark) * w;
            let (s, c) = (2.0 * PI * u).sin_cos();
            let folds = 6.0e-5 * noise(seed + 41, v(c * 14.0, s * 14.0, w * 3.0), 3);
            at(
                r * c,
                r * s,
                front(0.0, 0.0, 0.0) - 0.0021 - 0.0005 * w + folds,
            )
        },
        [3000, 500],
        |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let f = |k: f64, n: u64, q: f64| noise(seed + n, v(c * k, s * k, w * q), 3);
            let fibre = 0.5 + 0.9 * f(26.0, 42, 1.6) + 0.45 * f(60.0, 43, 2.5);
            let pit = smooth(0.18, 0.42, f(4.5, 44, 4.0)) * bell(w, 0.45, 0.22);
            // The inner part is browner; it ends in a wavy collar at a third of the width.
            let collar = 0.30 + 0.07 * f(7.0, 45, 0.0);
            let inner = smooth(collar + 0.06, collar - 0.04, w);
            let outer = mix([0.055, 0.105, 0.135], [0.30, 0.40, 0.42], fibre);
            let brown = mix([0.040, 0.017, 0.006], [0.26, 0.125, 0.042], fibre);
            let base = mix(outer, brown, hue.max(0.75 * inner));
            let c = times(base, 1.0 - 0.6 * pit);
            let c = times(c, 1.0 + 0.7 * bell(w, collar, 0.035));
            // Dark edge outside and the ruff of the pupil.
            let c = mix(c, [0.012, 0.012, 0.014], 0.85 * smooth(0.80, 1.0, w));
            mix(c, [0.012, 0.006, 0.003], smooth(0.05, 0.0, w))
        },
        ground(
            0.05,
            0.001,
            1.38,
            grain(0.45, (0.2, 0.8), vec![]),
            vec![fractal([0.0002; 3], 2, 1.2e-5, 1811)],
            1810,
        )
        .made()?,
    )?;
    let hole = Surf::grid(64, 1, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        at(iris * w * c, iris * w * s, -0.0032)
    });
    // Clear front with the film of tears. Its index is that of water; light goes straight on behind it.
    let water = library::clear("water")?;
    let mut clear = Surf::grid(120, 40, true, |u, w| {
        let r = 0.0064 * w;
        let (s, c) = (2.0 * PI * u).sin_cos();
        // Radius of curvature 7.8 mm in front of a ball of 12.1 mm.
        let edge = front(0.0064, 0.0, 0.0);
        let bulge =
            (0.0078f64.powi(2) - r * r).sqrt() - (0.0078f64.powi(2) - 0.0064f64.powi(2)).sqrt();
        at(r * c, r * s, edge + bulge + 1e-5)
    });
    clear.map(|p| p);
    let tears = move |l: Length| water.refractive_index(l).unwrap_or(f64::NAN);
    let cornea = clear.round(bare(vec![layer(tears, ScalarField::Uniform(5.0e-4))]))?;
    // Pool of tears along the lower lid.
    let pool: Vec<V> = (0..=60)
        .map(|i| {
            let x = -0.93 + 1.86 * f64::from(i) / 60.0;
            let y = slit(x, close).1 + 0.00012;
            at(x * HALF, y, front(x * HALF, y, 0.0) + 0.00012)
        })
        .collect();
    let thick = 0.00032 * cx.get("tears").sqrt();
    let pool = Surf::tube(&pool, 14, |i| {
        thick * (PI * (i as f64 / 60.0)).sin().max(0.05).powf(0.4)
    });
    // Face around the opening: rings of the shape of the slit that grow to the edge of the picture.
    let face = |u: f64, w: f64| -> (V, f64, f64) {
        // u runs around, w outwards. Angle zero lies at the outer corner.
        let t = 2.0 * PI * u;
        let x = t.cos();
        let up = t.sin() >= 0.0;
        let (hi, lo) = slit(x, close);
        let y0 = if up { hi } else { lo };
        let far = v(0.050 * x, 0.036 * t.sin(), 0.0);
        let k = w * w * 0.8 + 0.2 * w;
        let (px, py) = (HALF * x + (far.x - HALF * x) * k, y0 + (far.y - y0) * k);
        // Thickness of the lid, then its curve over the ball, then brow, nose and cheek.
        let rim = 0.0017 * smooth(0.0, 0.028, w);
        let ball = front(px, py, 0.0) + 0.0002 + rim;
        let brow = 0.0045 * smooth(0.008, 0.024, py)
            - 0.0035 * smooth(-0.006, -0.020, py) * smooth(-0.036, -0.012, py)
            - 0.004;
        let nose = 0.017 * smooth(-0.016, -0.046, px);
        let side = -0.012 * smooth(0.018, 0.05, px);
        let plain = brow + nose + side;
        let m = smooth(0.0085, 0.0165, (px * 0.62).hypot(py * 1.12));
        let mut z = ball * (1.0 - m) + plain * m;
        // Crease of the upper lid; it opens when the lid is shut.
        let crease = 0.0105 - 0.00016 * (px * 1e3).powi(2) * 0.25;
        let d = py - crease - 0.0004 * noise(seed + 51, v(px * 300.0, 0.0, 0.0), 2);
        z -= 0.0022 * (1.0 - 0.75 * close) * bell(d, 0.0, 0.0009) * smooth(0.020, 0.012, px.abs());
        z +=
            0.0010 * (1.0 - 0.6 * close) * bell(d, 0.0022, 0.0018) * smooth(0.020, 0.012, px.abs());
        // Fine lines under the eye.
        let under = smooth(-0.0065, -0.010, py) * smooth(-0.022, -0.014, py);
        let line = noise(
            seed + 52,
            v(px * 60.0, (py + 0.10 * px.abs()) * 900.0, 0.0),
            2,
        );
        z += 0.00016 * under * line + 0.00006 * noise(seed + 53, v(px, py, 0.0) * 900.0, 3);
        (at(px, py, z), px, py)
    };
    let around = sheet(
        [800, 420],
        |u, w| face(u, w).0,
        [2600, 1100],
        |u, w| {
            let (p, x, y) = face(u, w);
            let n = noise(seed + 60, p * 90.0, 3);
            let fine = noise(seed + 61, p * 800.0, 3);
            // The lids are thin and let the blood show.
            let thin = smooth(0.014, 0.006, x.hypot(y));
            let red = (0.016 + 0.020 * thin) * (1.0 + 0.4 * n + 0.35 * fine);
            let blue = 0.005 + 0.010 * smooth(-0.004, -0.009, y) * smooth(-0.020, -0.010, y);
            let c = skin.at(melanin, red.max(0.0), blue);
            // Wet inner edge.
            let edge = smooth(0.040, 0.018, w);
            let c = mix(c, [0.62, 0.30, 0.255], 0.75 * edge);
            let pore = smooth(0.42, 0.55, noise(seed + 62, p * 2100.0, 1));
            times(c, 1.0 - 0.15 * pore * smooth(0.03, 0.2, w))
        },
        skin_ground(0.40, 0.7, 1820).made()?,
    )?;
    // Pink lump in the inner corner.
    let lump = Surf::grid(24, 16, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let (q, h) = (0.5 * PI * w).sin_cos();
        let x = -0.0131 + 0.0020 * q * c;
        let y = -0.0011 + 0.0014 * q * s;
        let r = 1.0 + 0.10 * noise(seed + 70, v(3.0 * q * c, 3.0 * q * s, 0.0), 2);
        at(x, y, front(-0.0125, 0.0, 0.0) + 0.0016 * h * r - 0.0006)
    });
    // Lashes, and the brow above.
    let mut lashes = Surf::default();
    for i in 0..330u32 {
        let u = |c| rng.uniform_f64(i, 0, c);
        let upper = i < 215;
        let x = if upper {
            -0.86 + 1.82 * u(0)
        } else {
            -0.70 + 1.60 * u(0)
        };
        let (hi, lo) = slit(x, close);
        let (y, sign) = if upper { (hi, 1.0) } else { (lo, -1.0) };
        let px = HALF * x;
        let root = at(
            px,
            y + sign * (0.0002 + 0.0007 * u(1)),
            front(px, y, 0.0) + 0.0018,
        );
        let long = if upper { 0.0085 } else { 0.0050 } * (0.65 + 0.5 * u(2)) * (0.8 + 0.25 * x);
        // They bow away from the eye; those of a shut lid point down.
        let lean = 0.62 * x + 0.35 * (u(3) - 0.5);
        let first = if upper { -0.35 - 0.7 * close } else { -0.25 };
        let turn = if upper { 1.75 } else { -0.9 };
        let n = 9;
        let mut p = root;
        let mut path = vec![p];
        for j in 0..n {
            let a = first + turn * f64::from(j) / f64::from(n);
            p = p + v(lean, a.sin(), a.cos()).normalized() * (long / f64::from(n));
            path.push(p);
        }
        lashes.add(Surf::tube(&path, 5, |j| 4.6e-5 * (1.0 - 0.09 * j as f64)));
    }
    for i in 0..620u32 {
        let u = |c| rng.uniform_f64(i, 1, c);
        let t = u(0);
        let x = -0.019 + 0.050 * t;
        let wide = 0.0042 * (1.0 - 0.72 * t);
        let y = 0.0215 + 0.0065 * (PI * (0.10 + 0.75 * t)).sin() - 0.0035 * t
            + wide * (2.0 * u(1) - 1.0);
        let z = 0.0025 - 0.012 * smooth(0.018, 0.05, x) + 0.017 * smooth(-0.016, -0.046, x);
        let steep = 1.25 - 1.45 * t + 0.4 * (u(2) - 0.5);
        let long = 0.0065 + 0.004 * u(3);
        let path: Vec<V> = (0..=6)
            .map(|j| {
                let q = f64::from(j) / 6.0;
                let a = steep - 0.5 * q;
                at(x, y, z - 0.0004)
                    + v(a.cos() * q, a.sin() * q, 0.30 * q * (1.0 - 0.75 * q)) * long
            })
            .collect();
        lashes.add(Surf::tube(&path, 5, |j| 3.6e-5 * (1.0 - 0.13 * j as f64)));
    }
    Ok(vec![
        ball,
        disc,
        hole.round(crate::surfaces::matte([0.002, 0.002, 0.002]))?,
        cornea,
        pool.round(liquid(still("water")?, None))?,
        around,
        lump.round(stuff::glaze([0.62, 0.27, 0.22], 0.12, 1830)?)?,
        lashes.round(stuff::glaze([0.030, 0.017, 0.010], 0.28, 1832)?)?,
    ]
    .into())
}

pub(super) const EYE_CLOSEUP: Phenomenon = Phenomenon {
    id: "eye_closeup",
    label: "瞳とまばたき",
    group: Group::Life,
    terms: &["PH-16-004", "PH-15-027", "PH-15-028"],
    about: "1 秒目に周りが明るくなり、0.25 秒遅れて瞳が縮む。落ち着く大きさは明るさの測定式（Watson & Yellott 2012 の簡略形）。上まぶたは 0.08 秒で閉じ 0.17 秒で開く。黒目の前は水の屈折率の膜で、窓明かりを映す。下まぶたの縁に涙がたまる。絵の明るさは変えていない。まぶた、虹彩の模様、血管、まつ毛は決めた形と乱数で、角膜による像の拡大は入れない。速さは代表値（未照合）",
    inputs: &[
        input("dim", "はじめの明るさ", "cd/m²", 1.0, 0.01, 10_000.0),
        input("bright", "後の明るさ", "cd/m²", 300.0, 0.01, 10_000.0),
        input("iris", "虹彩の茶色（0 は青灰）", "1", 0.35, 0.0, 1.0),
        input("tears", "涙の量（ふだんを 1）", "1", 1.0, 0.1, 5.0),
        input("blinks", "まばたき", "1/分", 12.0, 0.0, 60.0),
        MELANIN,
        SEED,
    ],
    duration: Some(8.0),
    view: View::new(
        [0.012, HIGH + 0.004, 0.130],
        [0.001, HIGH + 0.0035, 0.0],
        19.5,
        Light::Bare(28.0, 190.0),
    ),
    build: eye_closeup,
};

const MELANIN: crate::Input = input(
    "melanin",
    "肌の色（メラニン、淡い肌を 1）",
    "1",
    1.4,
    0.2,
    8.0,
);

// ---------------------------------------------------------------- hair

/// Length (m) of hair that was cut to `first` after the time `t` (s), at `speed` (m/s).
///
/// Terms: PH-15-043
fn grown(first: f64, speed: f64, t: f64) -> f64 {
    length_after(Length::new(first), Velocity::new(speed), Time::new(t)).value()
}

fn hair(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x4A1);
    let speed = cx.si("body.hair.growth_rate")?;
    let long = grown(0.01 * cx.get("cut"), speed, cx.time);
    // Head from behind: an egg on a neck and shoulders in a knitted jumper.
    let c = v(0.0, 0.46, 0.0);
    let h = v(0.076, 0.112, 0.093);
    let skin = Skin::new();
    let mut skull = super::tools::ball(c, h * 0.985, 40);
    skull.add(Surf::tube(
        &[v(0.0, 0.42, 0.0), v(0.0, 0.33, 0.004), v(0.0, 0.25, 0.012)],
        40,
        |i| [0.055, 0.052, 0.062][i],
    ));
    // Shoulders: height and depth of the back at a place.
    let back = |x: f64, y: f64| {
        let top = 0.305 - 0.42 * (x.abs() - 0.05).max(0.0).powf(1.35);
        let d = (top - y).max(0.0);
        // Rounds over from the top into the back.
        (
            top,
            0.098 * (1.0 - (-(d / 0.045)).exp()).powf(0.6)
                - 0.022 * smooth(0.0, 0.03, 0.03 - x.abs()),
        )
    };
    let cloth = Surf::grid(200, 160, false, |u, w| {
        let x = 0.26 * (2.0 * u - 1.0);
        let (top, _) = back(x, 0.0);
        let y = top - 0.40 * w * w;
        let fold = 0.0035 * noise(seed + 3, v(x * 14.0, y * 5.0, 0.0), 3);
        v(x, y, back(x, y).1 - 0.004 + fold)
    });
    let wall = Surf::block(v(-3.0, 0.0, -0.92), v(3.0, 2.5, -0.9), 0.001);
    // Strands grow all over the skull, are combed down from the parting and hang.
    let count = cx.count("strands") as u32;
    let steps = 26u32;
    // Length over which a hanging hair bends under its weight, (E I / (ρ g A))^(1/3), with 4 GPa and
    // 1300 kg/m³ for keratin (handbook values, unverified).
    let radius = 0.5e-6 * cx.get("thick");
    let stiff = (4.0e9 * radius * radius / (4.0 * 1300.0 * 9.81)).cbrt();
    let mut strands = Surf::default();
    for i in 0..count {
        let u = |c| rng.uniform_f64(i, 0, c);
        // Root on the upper and rear part of the head; the parting runs along the middle.
        let side = if u(0) < 0.5 { -1.0 } else { 1.0 };
        let across = side * 1.25 * u(1);
        let along = -0.5 + 2.35 * u(2);
        let n = v(
            across.sin(),
            across.cos() * along.cos(),
            across.cos() * along.sin(),
        );
        let mut p = c + v(n.x * h.x, n.y * h.y, n.z * h.z);
        if p.y < c.y - 0.055 {
            continue;
        }
        // Locks: strands with near roots lean the same way.
        let lock = noise(seed + 5, v(across * 5.0, along * 5.0, 0.0), 2);
        let layer = 0.0008 + 0.011 * u(3) * u(3);
        let size = long * (0.93 + 0.09 * u(4)) * if u(5) < 0.05 { 0.6 + 0.4 * u(6) } else { 1.0 };
        let ds = size / f64::from(steps);
        // Combed: it starts along the skin, a little away from the parting.
        let comb = v(0.55 * side, -0.9, 0.35);
        let mut d = ((comb - n * comb.dot(n)).normalized() + n * 0.10).normalized();
        let mut path = Vec::with_capacity(steps as usize + 1);
        path.push(p);
        let mut length = 0.0f64;
        for _ in 0..steps {
            // Weight turns the strand down over the length `stiff`.
            let sway = v(
                0.16 * lock + 0.12 * noise(seed + 6, v(across * 9.0, along * 9.0, length * 9.0), 2),
                -1.0,
                0.0,
            );
            let k = (ds / stiff).min(0.8);
            d = (d * (1.0 - k) + sway * k).normalized();
            p = p + d * ds;
            length += ds;
            // Out of the head.
            for _ in 0..2 {
                let q = p - c;
                let r = v(
                    q.x / (h.x + layer),
                    q.y / (h.y + layer),
                    q.z / (h.z + layer),
                )
                .norm();
                if r < 1.0 {
                    p = c + q * (1.0 / r);
                }
            }
            // Out of the neck, and over the shoulders.
            let q = p.x.hypot(p.z);
            if p.y < c.y - 0.05 && p.y > 0.29 && q < 0.056 + layer {
                p = v(p.x * (0.056 + layer) / q, p.y, p.z * (0.056 + layer) / q);
            }
            let (top, z) = back(p.x, p.y);
            if p.y < top + 0.01 && p.z < z + 0.003 + layer {
                p = v(p.x, p.y, z + 0.003 + layer);
            }
            path.push(p);
        }
        let r = 0.5e-6 * cx.get("thick") * (0.85 + 0.3 * u(7));
        strands.add(Surf::tube(&path, 3, |j| {
            if j == steps as usize { 0.6 * r } else { r }
        }));
    }
    let tone = mix([0.030, 0.014, 0.007], [0.42, 0.24, 0.10], cx.get("blond"));
    let mut knit = stuff::glaze([0.3, 0.3, 0.3], 0.8, 1851)?;
    if let Ok(m) = stuff::upholstery([0.16, 0.22, 0.27], 1851) {
        knit = m;
    }
    // Scales of the cuticle make a strand rough along its length.
    let mut fibre = ground(
        0.35,
        0.02,
        1.55,
        grain(0.22, (0.1, 0.5), vec![fractal([0.01; 3], 2, 0.04, 1861)]),
        vec![],
        1860,
    );
    fibre.tones = [0.75, 1.0, 1.35]
        .map(|k| crate::rgb::reflectance(times(tone, k)))
        .to_vec();
    Ok(vec![
        skull.round(crate::surfaces::matte(mix(
            skin.at(1.4, 0.016, 0.006),
            times(tone, 0.6),
            0.9,
        )))?,
        cloth.round(knit)?,
        wall.with(stuff::plaster([0.50, 0.47, 0.43], 1855)?)?,
        strands.round(fibre.made()?)?,
    ]
    .into())
}

pub(super) const HAIR: Phenomenon = Phenomenon {
    id: "hair",
    label: "伸びる髪のつや",
    group: Group::Life,
    terms: &["PH-15-043", "PH-08-083"],
    about: "後ろから見た髪。切りそろえた髪が月に 1 cm ほどの一定の速さで伸びる。一本ずつが細い円柱なので、光の帯が毛の向きと直角に伸びて見える（形から出る異方性の反射）。毛の曲がりは、櫛でとかした向きから、太さとかたさと重さで決まる長さ（約 5 cm）で下へ向く簡単な規則で、色は決めた値、毛どうしの押し合いは入れない。本数は実物（10 万本ほど）より少ない。毛の中を通る光は入れない",
    inputs: &[
        input("cut", "切った長さ", "cm", 20.0, 3.0, 60.0),
        input("thick", "毛の太さ", "µm", 95.0, 40.0, 150.0),
        input("strands", "本数", "1", 11_500.0, 1000.0, 30_000.0),
        input("blond", "明るさ（0 黒褐色、1 金色）", "1", 0.30, 0.0, 1.0),
        SEED,
    ],
    duration: Some(2.0 * 31_557_600.0),
    view: View::new([0.26, 0.60, 0.95], [0.0, 0.42, 0.0], 19.0, Light::Studio),
    build: hair,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pupil_shrinks_after_the_latency() {
        let d = |t| pupil(1.0, 300.0, 1.0, t).unwrap();
        // Watson & Yellott 2012: about 3.8 mm at 1 cd/m² and 2.2 mm at 300 cd/m² in the simple form.
        assert!((d(1.2) - 3.76).abs() < 0.05, "{}", d(1.2));
        assert!((d(9.0) - 2.27).abs() < 0.08, "{}", d(9.0));
    }

    #[test]
    fn a_blink_shuts_and_opens() {
        assert_eq!(shut(0.0), 0.0);
        assert!((shut(0.085) - 1.0).abs() < 1e-12);
        assert!(shut(0.3).abs() < 1e-12);
        let (hi, lo) = slit(0.0, 1.0);
        assert!(hi - lo < 6e-4);
    }

    #[test]
    fn hair_grows_a_centimetre_a_month() {
        let l = grown(0.2, 4.05e-9, 30.44 * 86_400.0) - 0.2;
        assert!((l - 0.0107).abs() < 3e-4, "{l}");
    }
}
