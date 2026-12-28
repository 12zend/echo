//! Leaves that wilt and fold, pores, bubbles of oxygen.

use std::f64::consts::PI;

use echo_bio::membranes;
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Pressure, Temperature};
use echo_light::integrator::Primitive;

use super::tools::{
    ALL, Lamina, SEED, Sheets, ball, blade_ground, mix, picture, pinnate, sheet, smooth, times,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal};
use crate::{Cx, Group, Parts, Phenomenon, input};

const ROOM: Light = Light::Bare(28.0, 190.0);
const UP: V = Vec3 {
    x: 0.0,
    y: 1.0,
    z: 0.0,
};

// ---------------------------------------------------------------- flower

// ---------------------------------------------------------------- beans

fn leaf_colour(
    seed: u64,
    deep: [f64; 3],
    pale: [f64; 3],
    pairs: f64,
    slant: f64,
    x: f64,
    w: f64,
) -> [f64; 3] {
    let vein = pinnate(x, w, pairs, slant);
    let net = noise(seed, v(x * 24.0, w * 30.0, 0.0), 3).abs();
    let blotch = noise(seed + 1, v(x * 3.0, w * 3.0, 0.0), 3);
    let c = mix(
        deep,
        pale,
        0.35 + 0.30 * blotch + 0.35 * (0.16 - net).max(0.0) / 0.16,
    );
    mix(c, times(pale, 1.35), 0.8 * vein)
}

// ---------------------------------------------------------------- pores

// ---------------------------------------------------------------- mimosa

/// Turgor (MPa) that is left in the lower half of a joint `t` seconds after the signal came: the cells let
/// their salts out within a second (`tau`), and the water follows.
///
/// Terms: PH-14-062
fn joint(t: f64, tau: f64) -> f64 {
    // 500 mol/m³ of dissolved things, of which 40 % leave (orders of magnitude, unverified).
    let sap = |c: f64| {
        let c = echo_core::units::Quantity::new(c);
        -membranes::solute_potential(c, 1.0, Temperature::new(298.15)).value() * 1e-6
    };
    let left = 1.0 - 0.4 * (1.0 - (-t.max(0.0) / tau).exp());
    // The water of the tissue around is held with 0.2 MPa.
    (sap(500.0 * left) - 0.2).max(0.0)
}

/// Turn of a joint (rad) from open to closed: both halves press against each other like equal springs, and it
/// stops when the parts it moves touch, at `most`.
fn folded(t: f64, tau: f64, most: f64) -> f64 {
    let full = joint(-1.0, tau);
    let lost = 1.0 - joint(t, tau) / full;
    // Closed when a third of the pressure is gone.
    most * (lost / 0.33).min(1.0)
}

fn mimosa(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let speed = 1e-3 * cx.get("speed");
    let tau = 0.8;
    let touch = 0.8;
    let mut leaves = Sheets::default();
    let mut stalks = Surf::default();
    let rng = Rng::new(seed, 0x313);
    let mut parts = Vec::new();
    // Stem with leaves on alternate sides; only the first one is touched, at the tip of its second arm.
    let stem = |t: f64| v(0.012 * (3.0 * t).sin(), 0.05 + 0.17 * t, -0.012 * t);
    let path: Vec<V> = (0..=30).map(|i| stem(f64::from(i) / 30.0)).collect();
    stalks.add(Surf::tube(&path, 12, |i| 0.0021 - 0.00003 * i as f64));
    // Azimuth, place on the stem, length of the stalk, touched.
    let fronds = [
        (0.75f64, 0.66, 0.060, true),
        (3.35, 0.74, 0.056, false),
        (2.15, 0.52, 0.058, false),
        (5.2, 0.84, 0.050, false),
        (4.1, 0.40, 0.062, false),
        (1.7, 0.95, 0.036, false),
        (5.9, 0.28, 0.058, false),
        (3.0, 0.20, 0.050, false),
        (0.1, 0.985, 0.026, false),
    ];
    for (f, (azimuth, on, stalk, touched)) in fronds.into_iter().enumerate() {
        let u = |j: u32, c: u32| rng.uniform_f64(j, f as u32, c);
        let foot = stem(on);
        let arm = 0.070 * (0.85 + 0.3 * u(0, 0)) * (stalk / 0.06f64).sqrt();
        // Time since the signal passed a place at the distance `d` along the way from the tip.
        let since = |d: f64| {
            if touched {
                cx.time - touch - d / speed
            } else {
                -1.0
            }
        };
        let droop = folded(since(arm + stalk), tau, 0.95);
        let out = v(azimuth.cos(), 0.0, azimuth.sin());
        let up = 0.62 - droop;
        let dir = out * up.cos() + UP * up.sin();
        let bow = |t: f64| foot + dir * (stalk * t) - UP * (0.10 * stalk * t * t);
        let path: Vec<V> = (0..=16).map(|i| bow(f64::from(i) / 16.0)).collect();
        stalks.add(Surf::tube(
            &path,
            9,
            |i| if i < 2 { 0.00125 } else { 0.0008 },
        ));
        let end = bow(1.0);
        let side = out.cross(UP).normalized();
        for (k, spread) in [-0.75f64, -0.25, 0.25, 0.75].into_iter().enumerate() {
            // The way to the other arms leads through the end of the stalk.
            let hit = k == 1;
            let near = folded(since(arm), tau, 0.65);
            let wide = spread * (1.0 - near);
            let low = (up * 0.35 - 0.12).min(0.3);
            let along = (out * wide.cos() + side * wide.sin()) * low.cos() + UP * low.sin();
            let across = along.cross(UP).normalized();
            let over = across.cross(along).normalized();
            let rib = |t: f64| end + along * (arm * t) - UP * (0.22 * arm * t * t);
            let path: Vec<V> = (0..=20).map(|i| rib(f64::from(i) / 20.0)).collect();
            stalks.add(Surf::tube(&path, 7, |i| 0.00050 - 0.000012 * i as f64));
            let pairs = 17u32;
            for j in 0..pairs {
                let t = 0.10 + 0.90 * f64::from(j) / f64::from(pairs - 1);
                let d = if hit { arm * (1.0 - t) } else { arm + arm * t };
                let x = folded(since(d), tau, 1.0);
                for h in [-1.0, 1.0] {
                    let own = |c| u(100 + 40 * k as u32 + 2 * j + u32::from(h > 0.0), c);
                    // From flat out to upright, leaning to the tip, face to face.
                    let lift = 0.06 + 0.10 * own(0) + (1.36 - 0.10 * own(0)) * x;
                    let fore = 0.16 + 0.62 * x;
                    let flat = across * (h * lift.cos()) + over * lift.sin();
                    let dir = (flat * fore.cos() + along * fore.sin()).normalized();
                    let face = over * lift.cos() - across * (h * lift.sin());
                    let long =
                        0.0088 * (1.0 - 0.45 * (2.0 * t - 1.0).powi(4)) * (0.92 + 0.16 * own(1));
                    let leaf = Lamina {
                        base: rib(t) + across * (h * 0.0005) + over * 0.0002,
                        dir,
                        up: face,
                        long,
                        half: 0.00135,
                        bend: 0.15 + 0.2 * own(2),
                        fold: 0.05,
                        wave: 0.0002,
                        seed: seed + 3,
                    };
                    leaves.add([6, 12], ALL, |a, w| {
                        leaf.at(a, w, |w| {
                            (1.0 - (2.0 * w - 1.0).abs().powf(3.2)).max(0.0).sqrt()
                        })
                    });
                }
            }
        }
    }
    // Pot with soil.
    let wall = [
        (0.0, 0.001),
        (0.030, 0.001),
        (0.032, 0.004),
        (0.041, 0.058),
        (0.044, 0.059),
        (0.0455, 0.062),
        (0.0455, 0.071),
        (0.0445, 0.072),
        (0.041, 0.072),
        (0.040, 0.064),
        (0.0, 0.062),
    ];
    parts.push(Surf::lathe(&wall, 100).round(stuff::glaze([0.42, 0.40, 0.36], 0.35, 1661)?)?);
    let soil = Surf::grid(110, 50, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let q = v(0.0408 * (1.0 - w) * c, 0.0, -0.0408 * (1.0 - w) * s);
        q + UP * (0.066 + 0.0030 * noise(seed + 1, q * 130.0, 4))
    });
    parts.push(soil.round(stuff::soil(0.5, 1663)?)?);
    let green = picture([128, 384], |a, w| {
        let x = 2.0 * a - 1.0;
        leaf_colour(
            seed + 5,
            [0.045, 0.135, 0.022],
            [0.10, 0.24, 0.045],
            7.0,
            0.3,
            x,
            w,
        )
    })?;
    parts.push(leaves.made(&green, blade_ground(0.40, 5e-5, 0.30, 1665)?, false)?);
    parts.push(stalks.round(stuff::glaze([0.25, 0.24, 0.09], 0.40, 1667)?)?);
    Ok(parts.into())
}

pub(super) const MIMOSA: Phenomenon = Phenomenon {
    id: "mimosa",
    label: "触れると閉じるオジギソウ",
    group: Group::Life,
    terms: &["PH-14-062"],
    about: "0.8 秒に手前の葉の先に触れる（指は描かない）。知らせが葉の軸を伝わり、着いた所から順に、小葉の付け根のふくらみ（葉枕）の片側の細胞が塩類と水を出して膨圧を失い、反対側の細胞に押されて小葉が閉じ、最後に葉柄が下がる。膨圧はファントホッフの式、角度は両側をばねとしたつり合い。知らせの速さ 25 mm/s、塩類の減り方、閉じきる膨圧は桁の代表値（未照合）。葉の形と閉じた角度は決めた形",
    inputs: &[
        input("speed", "知らせの伝わる速さ", "mm/s", 25.0, 5.0, 100.0),
        SEED,
    ],
    duration: Some(9.0),
    view: View::new([0.10, 0.315, 0.26], [0.022, 0.158, 0.015], 32.0, ROOM),
    build: mimosa,
};

/// Water that a leaf with 200 pores per mm² of the length 10 µm and the width `wide` loses into air of the
/// relative humidity `rh` at 25 °C, mol m⁻² s⁻¹. Vapour diffuses through the pore, spreads out in front of it
/// and crosses the still air at the leaf (as in the lab of `echo-bio`).
///
/// Terms: PH-14-060, PH-14-061
#[cfg(test)]
fn water_loss(wide: f64, rh: f64) -> f64 {
    let area = PI * 5e-6 * 0.5 * wide;
    if area <= 0.0 {
        return 0.0;
    }
    let pores = 2.0e8 * 2.5e-5 * area / (2.0e-5 + 0.5 * (PI * area).sqrt());
    let vapour = 3169.0 / (461.5 * 298.15) * (1.0 - rh);
    vapour / (1.0 / pores + 1.0 / 0.02) / 0.018
}

/// Width of the pore between guard cells with the turgor `bar`: about 1 µm for each 2 bar above the push of
/// the neighbours, up to 7 µm (order of magnitude after Franks et al. 1998; unverified).
fn pore_width(bar: f64) -> f64 {
    7.0e-6 * (1.0 - (-(bar - 4.0).max(0.0) / 11.0).exp())
}

fn leaf_stomata(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x570);
    let um = 1e-6;
    let (a, b) = (150.0, 118.0);
    // Turgor of the guard cells follows the light with a time constant of ten minutes.
    let bar = 3.0 + cx.get("light") * 17.0 * (1.0 - (-cx.time / 600.0).exp());
    let open = pore_width(bar) / um;
    // Pores keep a distance: one cell at least lies between two of them.
    let mut pores: Vec<[f64; 4]> = Vec::new();
    for i in 0..3000u32 {
        let u = |c| rng.uniform_f64(i, 0, c);
        let (x, z) = (1.15 * a * (2.0 * u(0) - 1.0), 1.15 * b * (2.0 * u(1) - 1.0));
        if pores.iter().all(|p| (p[0] - x).hypot(p[1] - z) > 54.0) {
            pores.push([x, z, PI * u(2), 0.85 + 0.3 * u(3)]);
        }
    }
    // Pavement cells grow around jittered points; their walls run in waves and interlock.
    let cell = 34.0;
    let warp = |x: f64, z: f64| {
        let q = v(x, 0.0, z) * (1.0 / 13.0);
        (
            x + 7.5 * noise(seed + 5, q, 1),
            z + 7.5 * noise(seed + 6, q + v(31.0, 7.0, 0.0), 1),
        )
    };
    let site = |i: i64, j: i64| {
        let u = |c: u32| rng.uniform_f64((i + 500) as u32, (j + 500) as u32, 20 + c);
        (
            (i as f64 + 0.85 * u(0)) * cell,
            (j as f64 + 0.85 * u(1)) * cell * 0.9,
        )
    };
    // Distance to the wall and the number of the cell.
    let wall = |x: f64, z: f64| {
        let (p, q) = warp(x, z);
        let (i0, j0) = ((p / cell).floor() as i64, (q / (0.9 * cell)).floor() as i64);
        let (mut best, mut next, mut id) = (f64::MAX, f64::MAX, 0u32);
        for i in i0 - 2..=i0 + 2 {
            for j in j0 - 2..=j0 + 2 {
                let (sx, sz) = site(i, j);
                let d = (p - sx).hypot(q - sz);
                if d < best {
                    next = best;
                    best = d;
                    id = ((i + 500) * 1000 + j) as u32;
                } else if d < next {
                    next = d;
                }
            }
        }
        (0.5 * (next - best), id)
    };
    // Pair of guard cells: distance to the middle line of a bent sausage, and what lies in its middle.
    let guard = |x: f64, z: f64| -> Option<(f64, f64, f64)> {
        let p = pores.iter().min_by(|p, q| {
            (p[0] - x)
                .hypot(p[1] - z)
                .total_cmp(&(q[0] - x).hypot(q[1] - z))
        })?;
        let (s, c) = p[2].sin_cos();
        let (dx, dz) = ((x - p[0]) / p[3], (z - p[1]) / p[3]);
        let (l, t) = (dx * c + dz * s, dz * c - dx * s);
        if l.abs() > 20.0 || t.abs() > 16.0 {
            return None;
        }
        // The middle lines are arcs that meet at the ends, 4.2 µm thick at the waist.
        let q = (l / 12.5).clamp(-1.0, 1.0);
        let gap = 0.5 * open * (1.0 - q * q);
        let line = gap + 4.4 * (1.0 - q.powi(4)).max(0.0).sqrt();
        let beyond = (l.abs() - 12.5).max(0.0);
        let d = (t.abs() - line).hypot(beyond);
        let slit = gap - t.abs() - 4.0 * beyond;
        Some((4.6 - d, slit, t.abs() - line))
    };
    let height = |x: f64, z: f64| {
        let (w, id) = wall(x, z);
        let puff = 3.0 + 2.5 * rng.uniform_f64(id, 9, 0);
        let mut y =
            puff * (1.0 - (-w / 3.2).exp()) + 0.30 * noise(seed + 7, v(x, 0.0, z) * 0.35, 3);
        if let Some((d, slit, _)) = guard(x, z) {
            // The neighbours slope down to the guard cells.
            y *= smooth(3.5, -7.0, d);
            if d > 0.0 {
                y = y.max(1.2 + 4.2 * (1.0 - ((4.6 - d) / 4.6).powi(2)).max(0.0).sqrt());
            }
            if slit > 0.0 {
                y = 1.0 - 9.0 * smooth(0.0, 1.6, slit);
            }
        }
        y
    };
    let rows = 850;
    let colour = |u: f64, w: f64| {
        let (x, z) = (a * (2.0 * u - 1.0), b * (1.0 - 2.0 * w));
        let (d, id) = wall(x, z);
        let own = rng.uniform_f64(id, 9, 1);
        // The epidermis is clear: the green comes from the tissue under it, out of focus.
        let deep = noise(seed + 8, v(x, 0.0, z) * 0.055, 3);
        let mut c = mix(
            [0.115, 0.235, 0.055],
            [0.29, 0.46, 0.13],
            0.5 + 0.8 * deep + 0.25 * (own - 0.5),
        );
        c = mix([0.46, 0.60, 0.27], c, smooth(0.0, 2.0, d));
        if let Some((d, slit, side)) = guard(x, z) {
            if d > 0.0 {
                // Guard cells hold green grains of 2 to 3 µm.
                let grains = noise(seed + 9, v(x, 0.0, z) * 0.62, 2);
                let body = mix(
                    [0.34, 0.52, 0.16],
                    [0.065, 0.19, 0.025],
                    smooth(-0.10, 0.35, grains),
                );
                c = mix(c, body, smooth(0.0, 1.0, d));
                c = mix(c, [0.55, 0.66, 0.34], 0.7 * smooth(-3.4, -4.3, side));
            }
            c = mix(c, [0.006, 0.014, 0.004], smooth(-0.3, 0.5, slit));
        }
        c
    };
    let mut ground = super::tools::ground(
        0.10,
        12.0 * um,
        1.43,
        stuff::grain(
            0.30,
            (0.1, 0.6),
            vec![fractal([9.0 * um; 3], 3, 0.10, 1551)],
        ),
        vec![fractal([2.2 * um; 3], 3, 0.16 * um, 1552)],
        1550,
    );
    ground.through = 0.25;
    let leaf = sheet(
        [1080, rows],
        |u, w| {
            let (x, z) = (a * (2.0 * u - 1.0), b * (1.0 - 2.0 * w));
            v(x, height(x, z), z) * um
        },
        [1536, 1208],
        colour,
        ground.made()?,
    )?;
    Ok(vec![leaf].into())
}

pub(super) const LEAF_STOMATA: Phenomenon = Phenomenon {
    id: "leaf_stomata",
    label: "葉の裏の気孔（実物の大きさ、幅 0.3 mm）",
    group: Group::Life,
    terms: &["PH-14-061"],
    about: "落射照明の顕微鏡で見る葉の裏。光が当たると孔辺細胞の膨圧が上がり、二つの細胞が反って間の孔が開く。膨圧と幅の関係は代表値（未照合）。蒸散の速さは孔の幅から計算できる（試験で確かめる）が、水蒸気は見えない。細胞の並び、壁の波、葉緑体の粒は乱数",
    inputs: &[
        input("light", "光の強さ（晴れの日を 1）", "1", 1.0, 0.0, 1.0),
        SEED,
    ],
    duration: Some(3000.0),
    view: View::new(
        [-1.5e-5, 4.2e-4, 1.35e-4],
        [0.0, 0.0, 4.0e-6],
        23.0,
        Light::Studio,
    ),
    build: leaf_stomata,
};

// ---------------------------------------------------------------- wilting

/// Turgor of the leaf cells (MPa) when the water in the soil is held with `soil` (MPa, below zero), from the
/// sap of the cells (0.35 mol/kg of dissolved things).
///
/// Terms: PH-14-062
fn turgor(soil: f64) -> f64 {
    let sap = echo_core::units::Quantity::new(350.0);
    let sap = membranes::solute_potential(sap, 1.0, Temperature::new(298.15)).value() * 1e-6;
    // On the way up another 0.2 MPa is lost.
    let leaf = soil - 0.2;
    let p = (leaf - sap).max(0.0);
    debug_assert!(
        p == 0.0
            || (membranes::water_potential(Pressure::new(sap), Pressure::new(p)).value() - leaf)
                .abs()
                < 1e-9
    );
    p
}

/// Water potential of a pot (MPa) `days` after the last watering: a loam dries by a tenth of its volume in
/// a day, `ψ = −ψₑ (θ/θₛ)^−b` (Campbell 1974) with the values for loam (Clapp & Hornberger 1978, unverified).
fn soil_potential(days: f64, share: f64) -> f64 {
    let theta = (1.0 - share * days).max(0.12);
    -4.7e-3 * theta.powf(-5.39)
}

/// Angles from the vertical along a stalk that carries a weight at its end. `load` is `W L² / (E I)`, `first`
/// the angle at the foot.
fn sag(load: f64, first: f64, n: usize) -> Vec<f64> {
    let ds = 1.0 / n as f64;
    let mut angle = vec![first; n];
    // The moment at `s` is the weight times the distance to the tip.
    for _ in 0..400 {
        let mut arm = 0.0;
        let mut arms = vec![0.0; n];
        for i in (0..n).rev() {
            arm += angle[i].sin() * ds;
            arms[i] = arm;
        }
        let mut a = first;
        for i in 0..n {
            a += load * arms[i] * ds;
            angle[i] += 0.15 * (a.min(PI) - angle[i]);
        }
    }
    angle
}

/// Pot with soil, and a plant with the turgor `p` (MPa). Returns the leaves on the picture.
fn potted(
    at: V,
    p: f64,
    wet: f64,
    seed: u64,
    leaves: &mut Sheets,
    stalks: &mut Surf,
) -> Result<Vec<Primitive>, String> {
    let rng = Rng::new(seed, 0x9017);
    let rim = 0.105;
    let wall = [
        (0.0, 0.001),
        (0.040, 0.001),
        (0.0425, 0.004),
        (0.0545, 0.080),
        (0.0555, 0.081),
        (0.0610, 0.082),
        (0.0625, 0.084),
        (0.0645, rim - 0.002),
        (0.0630, rim),
        (0.0585, rim),
        (0.0565, 0.090),
        (0.0, 0.088),
    ];
    let mut pot = Surf::lathe(&wall, 110);
    pot.map(|q| q + at);
    let mut soil = Surf::grid(120, 60, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let r = 0.0575 * (1.0 - w);
        let q = v(r * c, 0.0, -r * s);
        // Dry soil shrinks from the wall and cracks.
        q + UP
            * (0.094 + 0.004 * noise(seed + 1, q * 110.0, 4)
                - 0.004 * (1.0 - wet) * smooth(0.05, 0.0575, r))
    });
    soil.map(|q| q + at);
    // Stiffness: the pressed cells carry most, the wood of the stalks the rest.
    let full = 0.65;
    let firm = 0.10 + 0.90 * (p / full).min(1.2);
    let n = 30;
    for k in 0..19u32 {
        let u = |c| rng.uniform_f64(k, 0, c);
        let a = 2.4 * f64::from(k) + 0.5 * u(0);
        let t = f64::from(k) / 18.0;
        let long = (0.150 - 0.050 * t) * (0.85 + 0.3 * u(1));
        let first = 0.62 - 0.50 * t + 0.12 * (u(2) - 0.5);
        let angle = sag(0.55 / firm, first, n);
        let out = v(a.cos(), 0.0, a.sin());
        let mut q = at + UP * 0.093 + out * (0.012 * (1.0 - 0.6 * t));
        let mut path = vec![q];
        for x in &angle {
            q = q + (out * x.sin() + UP * x.cos()) * (long / n as f64);
            // A limp stalk lies on the rim and hangs along the pot.
            let r = v(q.x - at.x, 0.0, q.z - at.z);
            if r.norm() < 0.068 && q.y < at.y + rim + 0.004 {
                q.y = at.y + rim + 0.004;
            }
            q.y = q.y.max(at.y + 0.006);
            path.push(q);
        }
        stalks.add(Surf::tube(&path, 9, |i| {
            0.0021 - 0.0009 * i as f64 / n as f64
        }));
        let dir = (path[n] - path[n - 3]).normalized();
        let size = (0.080 - 0.022 * t) * (0.9 + 0.25 * u(3));
        // The blade hangs from its stalk; without pressure it folds along the rib and curls.
        let up = (UP - dir * dir.y) + out * (-0.35 * f64::from(u8::from(dir.y > 0.8)));
        let limp = 1.0 - firm.min(1.0);
        let leaf = Lamina {
            base: q,
            dir,
            up: if up.norm() > 0.05 {
                up.normalized()
            } else {
                out
            },
            long: size * (1.0 - 0.10 * limp),
            half: 0.30 * size,
            bend: 0.7 + 1.0 * limp + 0.3 * (u(4) - 0.5),
            fold: 0.22 - 1.25 * limp,
            wave: 0.004 + 0.012 * limp,
            seed: seed + 200 + u64::from(k),
        };
        let part = [0.5 * f64::from(k % 2), 0.0, 0.5, 1.0];
        leaves.add([24, 40], part, |x, w| {
            let mut q = leaf.at(x, w, |w| (PI * w.powf(0.72)).sin().max(0.0).powf(0.85));
            // Nothing sinks into the table.
            q.y =
                q.y.max(at.y + 0.0015 + 0.001 * noise(seed + 9, q * 90.0, 2).abs());
            q
        });
    }
    Ok(vec![
        pot.round(stuff::plaster([0.47, 0.205, 0.115], 1561)?)?,
        soil.round(stuff::soil(wet, 1563)?)?,
    ])
}

fn wilted_plant(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let days = cx.time / 86_400.0;
    let dry = soil_potential(days, 0.01 * cx.get("loss"));
    let mut leaves = Sheets::default();
    let mut stalks = Surf::default();
    let mut parts = potted(
        v(0.105, 0.0, 0.0),
        turgor(dry),
        smooth(-0.9, -0.01, dry),
        seed,
        &mut leaves,
        &mut stalks,
    )?;
    parts.extend(potted(
        v(-0.115, 0.0, -0.03),
        turgor(soil_potential(0.0, 0.0)),
        0.9,
        seed + 1000,
        &mut leaves,
        &mut stalks,
    )?);
    let green = picture([1024, 512], |a, w| {
        let k = f64::from(u8::from(a > 0.5));
        let x = 2.0 * (2.0 * a - k) - 1.0;
        leaf_colour(
            seed + 5 + k as u64,
            [0.035, 0.105, 0.022],
            [0.10, 0.215, 0.045],
            9.0,
            0.30,
            x,
            w,
        )
    })?;
    parts.push(leaves.made(&green, blade_ground(0.30, 1.6e-4, 0.26, 1565)?, false)?);
    parts.push(stalks.round(stuff::glaze([0.20, 0.32, 0.10], 0.38, 1567)?)?);
    Ok(parts.into())
}

pub(super) const WILTED_PLANT: Phenomenon = Phenomenon {
    id: "wilted_plant",
    label: "しおれる鉢植え（左は水をやった鉢）",
    group: Group::Life,
    terms: &["PH-14-062"],
    about: "土が乾くと水を引く力が強くなり、細胞の中の圧力（膨圧）が 0 に近づく。葉柄の硬さを膨圧に比例させ（一割は繊維の分）、葉の重さで曲がる形を棒の式で解く（重さと硬さの比は、水のある鉢の姿に合わせて決めた値）。土の水分と引く力の関係は壌土の代表値（未照合）。葉の形、縁の波、たれた葉が鉢の縁に載る扱いは簡単に決めたもの",
    inputs: &[input("loss", "1 日に失う土の水", "%", 8.5, 1.0, 20.0), SEED],
    duration: Some(14.0 * 86_400.0),
    view: View::new([0.02, 0.33, 0.74], [-0.005, 0.105, 0.0], 32.0, ROOM),
    build: wilted_plant,
};

// ---------------------------------------------------------------- autumn

// ---------------------------------------------------------------- bubbles

/// Rate at which the plant gives off oxygen, mol/s, for `light` in µmol of photons m⁻² s⁻¹ on leaves of the
/// area `area`, from the rate of photosynthesis of the leaf (Farquhar) at the CO₂ of the water.
///
/// Terms: PH-14-034
fn oxygen(light: f64, area: f64) -> f64 {
    use echo_bio::metabolism::{FarquharParams, net_assimilation};
    use echo_core::units::Quantity;
    let q = |x: f64| Quantity::new(x * 1e-6);
    // Water plants reach a quarter of the rate of a crop leaf: 25 µmol m⁻² s⁻¹ of Rubisco turnover instead of
    // 100 (order of magnitude, unverified). Kinetic constants of Bernacchi et al. 2001, 25 °C.
    let p = FarquharParams {
        v_cmax: q(25.0),
        j_max: q(45.0),
        alpha: 0.24,
        theta: 0.7,
        r_d: q(0.5),
        k_c: Quantity::new(40.5),
        k_o: Quantity::new(27_840.0),
        o_i: Quantity::new(21_000.0),
        gamma_star: Quantity::new(4.28),
    };
    let rate = net_assimilation(Quantity::new(25.0), q(light), &p);
    rate.value().max(0.0) * area
}

/// Rise speed (m/s) of a small bubble of the diameter `d` in water: weight against the drag of Schiller and
/// Naumann, for a face held still by dirt.
fn rise(d: f64) -> f64 {
    let mut w: f64 = 0.05;
    for _ in 0..60 {
        let re = (w * d / 1.0e-6).max(1e-6);
        let cd = 24.0 / re * (1.0 + 0.15 * re.powf(0.687));
        w = 0.5 * w + 0.5 * (4.0 / 3.0 * 9.81 * d / cd).sqrt();
    }
    w
}

fn photosynthesis_bubbles(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0C2);
    let mut green = Sheets::default();
    let mut stems = Surf::default();
    let mut bubbles = Surf::default();
    let shoots = [
        (0.000, 0.012, 0.118, 0.10),
        (-0.003, 0.004, 0.119, -0.02),
        (0.024, 0.008, 0.1155, 0.03),
        (-0.034, -0.012, 0.150, -0.12),
        (0.036, -0.045, 0.185, 0.05),
        (-0.062, -0.040, 0.170, 0.10),
        (0.068, -0.048, 0.165, -0.10),
        (-0.018, -0.060, 0.200, -0.05),
        (0.100, -0.075, 0.180, 0.10),
        (-0.100, -0.075, 0.190, 0.02),
        (-0.045, -0.095, 0.210, 0.12),
        (0.040, -0.100, 0.220, -0.06),
        (0.005, -0.110, 0.230, 0.09),
        (-0.080, -0.115, 0.215, -0.04),
        (0.078, -0.115, 0.225, 0.03),
        (0.120, -0.105, 0.200, -0.10),
    ];
    let long = 0.017;
    let mut tops = Vec::new();
    for (k, (x, z, high, lean)) in shoots.into_iter().enumerate() {
        let s = seed + 20 * k as u64;
        let n = 60;
        let at = |t: f64| {
            v(
                x + lean * high * t * t + 0.004 * noise(s, v(3.0 * t, 0.0, 0.0), 2) * t,
                high * t,
                z + 0.005 * noise(s + 1, v(3.0 * t, 0.0, 0.0), 2) * t,
            )
        };
        let path: Vec<V> = (0..=n).map(|i| at(f64::from(i) / f64::from(n))).collect();
        stems.add(Surf::tube(&path, 9, |_| 0.0012));
        tops.push(path[n as usize]);
        // Whorls of four small leaves, closer together at the tip.
        let mut t: f64 = 0.10;
        let mut j = 0u32;
        while t < 1.0 {
            let foot = at(t);
            let axis = (at((t + 0.01).min(1.0)) - at(t - 0.01)).normalized();
            let e = crate::shapes::perpendicular(axis);
            let f = axis.cross(e);
            let young = smooth(0.80, 1.0, t);
            for i in 0..5u32 {
                let u = |c| rng.uniform_f64(j * 8 + i, 1 + k as u32, c);
                let a =
                    2.0 * PI * (f64::from(i) / 5.0 + 0.1 * f64::from(j % 2)) + 0.3 * (u(0) - 0.5);
                let out = e * a.cos() + f * a.sin();
                let dir = (out + axis * (0.35 + 1.6 * young + 0.25 * (u(1) - 0.5))).normalized();
                let leaf = Lamina {
                    base: foot + out * 0.001,
                    dir,
                    up: (axis - dir * axis.dot(dir)).normalized(),
                    long: long * (1.0 - 0.45 * young) * (0.85 + 0.3 * u(2)),
                    half: 0.0016,
                    bend: 0.9 + 0.5 * u(3) - 1.4 * young,
                    fold: 0.18,
                    wave: 0.0006,
                    seed: s + u64::from(j * 8 + i),
                };
                green.add([4, 12], ALL, |x, w| {
                    leaf.at(x, w, |w| {
                        (1.0 - w.powi(3)).max(0.0) * (0.7 + 0.6 * w).min(1.0)
                    })
                });
                // Small bubbles sit on the leaves where gas comes out.
                for b in 0..4u32 {
                    let q = |c| u(20 + 5 * b + c);
                    if q(0) > 0.28 * cx.get("light").min(1000.0) / 400.0 {
                        continue;
                    }
                    let p = leaf.at(0.5 + 0.7 * (q(1) - 0.5), 0.15 + 0.75 * q(2), |_| 1.0);
                    let r = 0.00012 + 0.00036 * q(3).powi(3);
                    bubbles.add(ball(p + UP * (0.92 * r), v(r, r, r), 6));
                }
            }
            t += (0.0050 - 0.0034 * young) / high;
            j += 1;
        }
    }
    // Streams from the cut ends: the gas of the whole shoot leaves there.
    let area = 0.006;
    let rate = oxygen(cx.get("light"), area);
    let gas = rate * 8.314 * 298.15 / 101_325.0;
    let d = 1.0e-3 * cx.get("bubble");
    let each = gas / (PI / 6.0 * d.powi(3));
    let w = rise(d);
    for (k, top) in tops.iter().enumerate() {
        let gap = 1.0 / each.max(1e-9);
        let offset = rng.uniform_f64(k as u32, 90, 0);
        let first = (cx.time / gap + offset).fract() * gap;
        for i in 0..400u32 {
            let y = (first + f64::from(i) * gap) * w;
            if y > 0.30 || cx.time < first + f64::from(i) * gap - gap {
                break;
            }
            let id = (cx.time / gap + offset).floor() as i64 - i64::from(i);
            let u = |c| rng.uniform_f64((id + 100_000) as u32, 91 + k as u32, c);
            let s = 0.9 + 0.2 * u(0);
            // They wobble a little on the way.
            let q = *top
                + v(
                    0.0022 * (y * 160.0 + 6.0 * u(1)).sin() * (y / 0.03).min(1.0),
                    y + 0.6 * d,
                    0.0022 * (y * 140.0 + 6.0 * u(2)).cos() * (y / 0.03).min(1.0),
                );
            bubbles.add(ball(q, v(0.52, 0.47, 0.52) * (d * s), 14));
        }
    }
    let leaf = picture([64, 256], |a, w| {
        let x = 2.0 * a - 1.0;
        let c = mix(
            [0.055, 0.19, 0.025],
            [0.15, 0.36, 0.05],
            0.5 + 0.8 * noise(seed + 3, v(x * 2.0, w * 5.0, 0.0), 3),
        );
        mix(c, [0.24, 0.42, 0.10], 0.6 * (-(x / 0.12).powi(2)).exp())
    })?;
    let mut parts = vec![
        green.made(&leaf, blade_ground(0.35, 5e-5, 0.45, 1581)?, false)?,
        stems.round(stuff::glaze([0.18, 0.33, 0.07], 0.35, 1584)?)?,
    ];
    if !bubbles.t.is_empty() {
        // Gas inside, water outside: beyond 48.6° the face is a perfect mirror.
        parts.push(bubbles.round(super::tools::gas_in_water()?)?);
    }
    // Gravel on the floor of the tank and a dark back wall with algae.
    let mut stones = Surf::default();
    for i in 0..2600u32 {
        let u = |c| rng.uniform_f64(i, 80, c);
        let (x, z) = (0.34 * (u(0) - 0.5), 0.075 - 0.20 * u(1));
        let r = 0.0016 + 0.0024 * u(2).powi(2);
        let mut b = ball(v(0.0, 0.0, 0.0), v(r, 0.7 * r, r * (0.7 + 0.3 * u(3))), 6);
        let a = 2.0 * PI * u(4);
        b.map(|p| {
            super::tools::spun(
                p * (1.0 + 0.25 * noise(u64::from(i), p * (0.8 / r), 2)),
                a,
                v(x, 0.4 * r - 0.003 * u(5), z),
            )
        });
        stones.add(b);
    }
    parts.push(stones.round(stuff::stone("rock_limestone", 1586)?)?);
    parts.push(
        Surf::grid(1, 1, false, |a, b| {
            v(0.6 * (2.0 * a - 1.0), -0.002, 0.3 - 0.45 * b)
        })
        .with(stuff::gravel_bed(0.004, 1588)?)?,
    );
    parts.push(sheet(
        [8, 8],
        |a, b| v(0.16 * (2.0 * a - 1.0), 0.28 * b - 0.01, -0.145),
        [512, 512],
        |a, b| {
            let n = noise(seed + 8, v(a * 14.0, b * 14.0, 0.0), 5);
            mix(
                [0.004, 0.014, 0.012],
                [0.022, 0.060, 0.030],
                0.4 + 0.9 * n + 0.5 * (b - 0.3),
            )
        },
        super::tools::ground(
            0.1,
            0.02,
            1.0,
            echo_light::integrator::extended::grain::Grain::even(0.8),
            Vec::new(),
            1590,
        )
        .made()?,
    )?);
    Ok(parts.into())
}

pub(super) const PHOTOSYNTHESIS_BUBBLES: Phenomenon = Phenomenon {
    id: "photosynthesis_bubbles",
    label: "光を浴びた水草の酸素の泡",
    group: Group::Life,
    terms: &["PH-14-034"],
    about: "水の中のカメラで茎の先に寄り、斜め後ろから日が差す。光の強さから光合成の速さ（ファーカーのモデル、係数は水草の桁の代表値で未照合）を求め、茎の先の切り口から出る酸素の泡の数を決める。泡は重さと抵抗の釣り合う速さで昇り、水から気体への全反射で銀色に光る。泡の直径は入力、ゆれの形と葉に付く小さい泡の場所は決めた形と乱数。水の色と水面は入れない",
    inputs: &[
        input(
            "light",
            "光の強さ（光合成有効光）",
            "µmol/m²/s",
            800.0,
            0.0,
            2000.0,
        ),
        input("bubble", "泡の直径", "mm", 0.6, 0.3, 3.0),
        SEED,
    ],
    duration: Some(20.0),
    view: View::new(
        [0.016, 0.128, 0.090],
        [0.0155, 0.1265, 0.0],
        13.5,
        Light::Bare(35.0, 330.0),
    ),
    build: photosynthesis_bubbles,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_pores_lose_a_few_millimoles() {
        // Well-watered leaves lose 2 to 6 mmol m⁻² s⁻¹ in air of 50 % humidity (gas exchange, textbook).
        let e = water_loss(pore_width(20.0), 0.5) * 1e3;
        assert!((2.0..7.5).contains(&e), "{e}");
        assert_eq!(water_loss(pore_width(3.0), 0.5), 0.0);
        assert!(water_loss(5e-6, 1.0).abs() < 1e-12);
    }

    #[test]
    fn stalks_sag_like_a_beam() {
        // Small load on a level stalk: the end turns by W L² / (2 E I).
        let a = sag(0.01, 0.5 * PI, 400);
        assert!(
            ((a[399] - 0.5 * PI) / 0.005 - 1.0).abs() < 0.02,
            "{}",
            a[399]
        );
        assert!(turgor(-0.01) > 0.5 && turgor(-0.8) == 0.0);
    }

    #[test]
    fn a_shoot_gives_some_bubbles_a_second() {
        // Millimetre bubbles rise with 0.11 m/s (Clift, Grace & Weber 1978, dirty water).
        assert!((rise(1e-3) - 0.11).abs() < 0.015, "{}", rise(1e-3));
        // Stokes for the small: g d² / 18 ν.
        assert!((rise(4e-5) / (9.81 * 1.6e-9 / 18e-6) - 1.0).abs() < 0.05);
        assert!(oxygen(0.0, 1.0) == 0.0 && oxygen(800.0, 1.0) > 3e-6);
    }

    #[test]
    fn joints_lose_their_pressure() {
        // 0.5 osmol/l at 25 °C presses with 1.24 MPa.
        assert!((joint(-1.0, 1.0) - (1.2394 - 0.2)).abs() < 0.002);
        assert_eq!(folded(-0.1, 1.0, 1.0), 0.0);
        assert!(folded(0.5, 0.8, 1.0) < 1.0 && folded(5.0, 0.8, 1.0) == 1.0);
    }
}
