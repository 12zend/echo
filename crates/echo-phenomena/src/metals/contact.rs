//! Surfaces that touch: oil between them, a finger on glass, rust from small slips.
//!
//! Terms: PH-25-001, PH-25-003, PH-25-004, PH-25-005, PH-25-007, PH-08-080

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::complex::Complex64;
use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Dimensionless, Length, Pressure, Quantity};
use echo_light::integrator::extended::surface::{Backing, Extended, Film, FilmLayer};
use echo_light::integrator::extended::{ScalarField, ToLocal};
use echo_mech::tribology::{ehl, gw};
use echo_mech::wear::{fretting, lubrication};
use echo_observer::output::xyz_to_linear_srgb;
use echo_optmat::thinfilm::Polarization;
use echo_optmat::wave_optics::multilayer;

use super::kit::{
    EYEPIECE, SEED, canvas, coloured, even, eyepiece, face, iso, joined, mix, panel, put, smooth,
    text, wall, workshop,
};
use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{matte, metal, special};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, library, rgb, stuff};

// ---------------------------------------------------------------- oil under a ball

/// Ball of steel that rolls on glass with oil between.
pub(super) struct Rolling {
    /// Radius of the contact, m.
    pub(super) contact: f64,
    /// Film in the middle and at its thinnest, m.
    pub(super) middle: f64,
    pub(super) least: f64,
    radius: f64,
}

/// Reduced modulus of steel (207 GPa, 0.3) on glass (75 GPa, 0.22), Pa.
const STEEL_ON_GLASS: f64 = 1.0 / ((1.0 - 0.09) / 207.0e9 + (1.0 - 0.0484) / 75.0e9);

pub(super) fn rolling(cx: &Cx) -> Result<Rolling, String> {
    let radius = 0.5e-3 * cx.get("ball");
    let load = cx.get("load");
    let contact = (0.75 * load * radius / STEEL_ON_GLASS).cbrt();
    let g = ehl::ehl_groups(
        Quantity::new(cx.get("viscosity")),
        Quantity::new(cx.get("speed")),
        Quantity::new(2.0e-8),
        ehl::plane_strain_modulus(Pressure::new(STEEL_ON_GLASS)),
        Length::new(radius),
        Quantity::new(load),
    );
    // Hamrock & Dowson 1977, round contact.
    let least = ehl::hamrock_dowson_min_film(g, Length::new(radius), 1.0).value();
    let (u, m, w) = (g.speed.value(), g.material.value(), g.load.value());
    let middle = 2.69
        * u.powf(0.67)
        * m.powf(0.53)
        * w.powf(-0.067)
        * (1.0 - 0.61 * (-0.73f64).exp())
        * radius;
    Ok(Rolling {
        contact,
        middle,
        least,
        radius,
    })
}

impl Rolling {
    /// Film (m) at the place `(x, y)` in units of the contact radius; the oil comes from `−x`.
    pub(super) fn film(&self, x: f64, y: f64) -> f64 {
        let r = x.hypot(y);
        // Dry gap around the flattened spot (Hertz).
        let gap = if r > 1.0 {
            self.contact * self.contact / (PI * self.radius)
                * ((r * r - 1.0).sqrt() + (r * r - 2.0) * (1.0 / r).acos())
        } else {
            0.0
        };
        // Horseshoe where the pressure falls: thinnest at the two sides, less so at the way out.
        let turn = if r > 0.0 { x / r } else { 0.0 };
        let ring = (-((r - 0.88) / 0.10).powi(2)).exp();
        let around = smooth(-0.45, 0.05, turn) * (1.0 - 0.45 * smooth(0.35, 0.95, turn));
        self.middle - (self.middle - self.least) * ring * around + gap
    }
}

/// Linear sRGB of the light that glass, a chromium film, oil of each thickness and steel send back.
pub(super) fn colours(step: f64, n: usize) -> Result<Vec<[f64; 3]>, String> {
    let (cr, fe) = (library::metal("Cr")?, library::metal("Fe")?);
    let waves: Vec<Length> = (0..75)
        .map(|i| Length::new((385.0 + 5.0 * f64::from(i)) * 1e-9))
        .collect();
    let y: f64 = waves
        .iter()
        .map(|&l| rgb::d65(l) * cie1931_2deg().eval(l)[1])
        .sum();
    (0..n)
        .map(|i| {
            let mut xyz = [0.0; 3];
            for &l in &waves {
                let stack = multilayer::Stack {
                    incident: Complex64::new(1.52, 0.0),
                    films: vec![
                        multilayer::Film {
                            index: Complex64::new(cr.0.eval(l), -cr.1.eval(l)),
                            thickness: Length::new(6.0e-9),
                        },
                        multilayer::Film {
                            index: Complex64::new(1.48, 0.0),
                            thickness: Length::new(step * i as f64),
                        },
                    ],
                    substrate: Complex64::new(fe.0.eval(l), -fe.1.eval(l)),
                };
                let r = multilayer::respond(&stack, 0.0, l, Polarization::S)
                    .map_err(text)?
                    .reflectance;
                let c = cie1931_2deg().eval(l);
                (0..3).for_each(|k| xyz[k] += r * rgb::d65(l) * c[k] / y);
            }
            Ok(xyz_to_linear_srgb(xyz).map(|c| c.max(0.0)))
        })
        .collect()
}

fn oil_rings(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let r = rolling(cx)?;
    let step = 2.0e-9;
    let table = colours(step, 2000)?;
    let last = table[table.len() - 1];
    let half = 0.5e-6 * cx.get("width") / r.contact;
    // Mean over the band of films where the fringes are too fine for the lamp.
    let grey = (0..3).fold(0.0, |s, k| s + last[k] / 3.0);
    // Brightness of the lamp: white is a mirror that sends back 62 %.
    let scale = 1.6;
    eyepiece(|x, y| {
        let p = [x * half, y * half];
        let film = r.film(p[0], p[1]);
        let q = film / step;
        let i = q as usize;
        let mut c = if i + 1 < table.len() {
            mix(table[i], table[i + 1], q - i as f64)
        } else {
            [grey; 3]
        };
        // Behind the contact the oil tears into fingers with air between: seen as paler streaks.
        let behind = p[0] - (1.0 - p[1] * p[1]).max(0.0).sqrt() * 1.06;
        if behind > 0.0 && p[1].abs() < 1.0 + 0.10 * p[0] {
            let finger = noise(seed, v(p[1] * 7.0, 0.35 * p[0], 0.0), 2);
            let edge = smooth(0.0, 0.10, behind + 0.12 * finger);
            let air = smooth(-0.10, 0.25, finger + 0.10) * edge;
            c = mix(c, [0.62, 0.62, 0.60].map(|t| t / scale), 0.75 * air);
        }
        c.map(|c| c * scale)
    })
}

pub(super) const OIL_RINGS: Phenomenon = Phenomenon {
    id: "oil_rings",
    label: "転がる玉とガラスの間の油膜",
    group: Group::Light,
    terms: &["PH-25-004"],
    about: "薄いクロム膜を付けたガラス円板に鋼の玉を押しつけて転がし、間の油膜を白い光の干渉で見た顕微鏡の像。接眼レンズの視野の大きさで置く。左から入る油は圧力で粘くなり、玉とガラスを平らに押し広げて、同じ厚さの膜の円ができる。両脇と出口は膜が薄い馬蹄形になる。中央と最小の膜の厚さはハムロックとダウソンの式（未照合）、接触の円とまわりのすき間はヘルツの式、色はガラス・クロム 6 nm・油・鋼の反射の計算。馬蹄形の幅と、出口で油が裂けてできる空気の筋は決めた形で、圧力の分布は解いていない",
    inputs: &[
        input("speed", "油を引き込む速さ", "m/s", 0.55, 0.01, 5.0),
        input("load", "押す力", "N", 30.0, 1.0, 100.0),
        input("viscosity", "油の粘度", "Pa s", 0.08, 0.005, 1.0),
        input("ball", "玉の直径", "mm", 19.05, 5.0, 50.0),
        input("width", "視野の幅", "µm", 760.0, 200.0, 2000.0),
        SEED,
    ],
    duration: None,
    view: EYEPIECE,
    build: oil_rings,
};

// ---------------------------------------------------------------- bearing with tubes

/// Pressure (Pa) in the middle plane of a bearing filled with oil, at `n` places around it from the widest gap,
/// in the direction of turning. Reynolds' equation with open ends, by relaxation.
pub(super) fn bearing(
    (radius, gap, long): (f64, f64, f64),
    eccentric: f64,
    viscosity: f64,
    speed: f64,
    n: usize,
) -> Vec<f64> {
    let m = 13;
    let (da, dz) = (2.0 * PI / n as f64, 0.5 * long / (m - 1) as f64);
    let h = |i: f64| gap * (1.0 + eccentric * (i * da).cos());
    let mut p = vec![0.0; n * m];
    // Relaxation factor of a grid with `n` cells around.
    let w = 1.85;
    let dx = radius * da;
    for _ in 0..6000 {
        let mut most = 0.0f64;
        for i in 0..n {
            let (a, b) = ((i + n - 1) % n, (i + 1) % n);
            let c = i as f64;
            let (hm, hp, h0) = (
                h(c - 0.5).powi(3) / (dx * dx),
                h(c + 0.5).powi(3) / (dx * dx),
                h(c).powi(3) / (dz * dz),
            );
            let wedge = 6.0 * viscosity * speed * (h(c + 0.5) - h(c - 0.5)) / dx;
            // Middle plane at 0 by symmetry, open end at m − 1.
            for k in 0..m - 1 {
                let low = p[i * m + if k == 0 { 1 } else { k - 1 }];
                let sum = hm * p[a * m + k] + hp * p[b * m + k] + h0 * (low + p[i * m + k + 1]);
                let new = (sum - wedge) / (hm + hp + 2.0 * h0);
                let d = new - p[i * m + k];
                p[i * m + k] += w * d;
                most = most.max(d.abs());
            }
        }
        let top = p.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        if most < 1e-7 * top {
            break;
        }
    }
    (0..n).map(|i| p[i * m]).collect()
}

const TUBES: usize = 12;

/// Height (m) of the oil in each tube above the middle of the bearing.
pub(super) fn heads(cx: &Cx) -> Result<Vec<f64>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let radius = 0.025;
    let speed = 2.0 * PI * radius * cx.get("turns") / 60.0;
    let p = bearing(
        (radius, 1e-3 * cx.get("gap"), 0.06),
        cx.get("eccentric"),
        cx.get("viscosity"),
        speed,
        72,
    );
    // Mineral oil, 870 kg/m³, fed from a tank whose level stands `feed` above the bearing. A tube cannot stand
    // lower than the bearing itself: air comes in there.
    Ok((0..TUBES)
        .map(|i| (cx.get("feed") + p[i * 72 / TUBES] / (870.0 * g)).max(0.0))
        .collect())
}

fn oil_tubes(cx: &Cx) -> Result<Parts, String> {
    let heads = heads(cx)?;
    let (axis, back) = (0.13, -0.06);
    let mut parts = Vec::new();
    // Board with the tubes, and its feet.
    let top = axis + 0.92;
    let mut board = Surf::block(v(-0.27, 0.0, back - 0.018), v(0.27, top, back), 0.003);
    board.add(Surf::block(
        v(-0.29, 0.0, -0.14),
        v(-0.27, 0.035, 0.16),
        0.003,
    ));
    board.add(Surf::block(
        v(0.27, 0.0, -0.14),
        v(0.29, 0.035, 0.16),
        0.003,
    ));
    parts.push(board.with(stuff::glaze([0.80, 0.80, 0.77], 0.25, 811)?)?);
    // Lines every centimetre and longer ones every ten.
    let mut lines = Surf::default();
    for i in 0..=80 {
        let y = axis + 0.10 + 0.01 * f64::from(i);
        let long = if i % 10 == 0 { 0.25 } else { 0.235 };
        let t = if i % 10 == 0 { 7e-4 } else { 3e-4 };
        lines.add(Surf::cuboid(
            v(-long, y - t, back),
            v(long, y + t, back + 1.5e-4),
        ));
    }
    parts.push(lines.with(matte([0.03; 3]))?);
    let place = |i: usize| -0.22 + 0.04 * i as f64;
    let (ro, ri) = (0.0055, 0.0040);
    let z = back + 0.014;
    let (mut glass, mut oil, mut hoses, mut clips) = (
        Surf::default(),
        Surf::default(),
        Surf::default(),
        Surf::default(),
    );
    let foot = axis + 0.085;
    for (i, &head) in heads.iter().enumerate() {
        let x = place(i);
        let tube = Surf::lathe(
            &[
                (ri, foot),
                (ro, foot),
                (ro, top - 0.02),
                (ri, top - 0.02),
                (ri, foot),
            ],
            28,
        );
        glass.add(put(tube, 0.0, v(x, 0.0, z)));
        let level = (axis + head).clamp(foot + 0.002, top - 0.03);
        // Meniscus of oil that wets the glass.
        let mut p = vec![(0.0, foot + 1e-4), (ri - 2e-5, foot + 1e-4)];
        p.push((ri - 2e-5, level + 0.0016));
        for k in 1..=8 {
            let q = 1.0 - f64::from(k) / 8.0;
            p.push((
                (ri - 2e-5) * q,
                level + 0.0016 * (1.0 - (1.0 - q * q).sqrt()),
            ));
        }
        oil.add(put(Surf::lathe(&p, 24), 0.0, v(x, 0.0, z)));
        // Hose from the hole in the bearing to the foot of the tube.
        let a = 2.0 * PI * i as f64 / TUBES as f64;
        let out = v(-a.sin(), a.cos(), 0.0);
        let from = v(0.0, axis, 0.0) + out * 0.040;
        let to = v(x, foot, z);
        let (p1, p2) = (from + out * 0.055, to - v(0.0, 0.06, 0.0));
        let path: Vec<V> = (0..=40)
            .map(|k| {
                let t = f64::from(k) / 40.0;
                let s = 1.0 - t;
                from * (s * s * s)
                    + p1 * (3.0 * s * s * t)
                    + p2 * (3.0 * s * t * t)
                    + to * (t * t * t)
            })
            .collect();
        hoses.add(Surf::tube(&path, 16, |_| 0.0036));
        clips.add(Surf::tube(
            &[to - v(0.0, 0.006, 0.0), to + v(0.0, 0.010, 0.0)],
            20,
            |_| 0.0068,
        ));
        clips.add(Surf::tube(
            &[from - out * 0.004, from + out * 0.006],
            16,
            |_| 0.0048,
        ));
        clips.add(Surf::block(
            v(x - 0.008, top - 0.10, back),
            v(x + 0.008, top - 0.09, z + ro + 0.002),
            6e-4,
        ));
    }
    // Shell of clear plastic with the shaft in it, off its middle.
    let (radius, gap) = (0.025, 1e-3 * cx.get("gap"));
    let bore = radius + gap;
    let lie = |s: Surf, c: V| {
        let mut s = s;
        s.map(|p| c + v(p.x, p.z, p.y));
        // The turn of the axes mirrors the body.
        s.t.iter_mut().for_each(|t| t.swap(1, 2));
        s
    };
    let ring = lie(
        Surf::lathe(
            &[
                (bore, -0.03),
                (0.040, -0.03),
                (0.040, 0.03),
                (bore, 0.03),
                (bore, -0.03),
            ],
            96,
        ),
        v(0.0, axis, 0.0),
    );
    // The widest gap is above the shaft, where the first tube sits.
    let off = v(0.0, -cx.get("eccentric") * gap, 0.0);
    let film = lie(
        Surf::lathe(
            &[
                (0.0, -0.0299),
                (bore - 2e-5, -0.0299),
                (bore - 2e-5, 0.0299),
                (0.0, 0.0299),
            ],
            96,
        ),
        v(0.0, axis, 0.0),
    );
    let shaft = lie(
        Surf::lathe(
            &[
                (0.0, -0.0297),
                (radius, -0.0297),
                (radius, 0.0297),
                (0.0, 0.0297),
            ],
            96,
        ),
        v(0.0, axis, 0.0) + off,
    );
    let stub = lie(
        Surf::lathe(
            &[
                (0.0, 0.031),
                (0.010, 0.031),
                (0.010, 0.052),
                (0.009, 0.053),
                (0.0, 0.053),
            ],
            48,
        ),
        v(0.0, axis, 0.0) + off,
    );
    let mut stand = Surf::block(v(-0.05, 0.0, -0.028), v(0.05, axis - 0.0405, 0.028), 0.002);
    stand.add(Surf::block(
        v(-0.09, 0.0, -0.045),
        v(0.09, 0.012, 0.045),
        0.002,
    ));
    // Oil: 1.48, amber. It leaves these colours of white light after 1 cm (unverified).
    let left = [0.86, 0.50, 0.07];
    let amber = echo_light::volume::MediumSpec::new(
        rgb::sampled(|l| -rgb::mix(left, rgb::basis_at(l)).clamp(1e-3, 1.0).ln() / 0.01),
        flat(0.0),
        0.0,
    )
    .map_err(text)?;
    parts.extend([
        glass.round(wall())?,
        oil.round(face(1.48, None).with_interior(amber.clone()))?,
        hoses.round(stuff::glaze([0.46, 0.25, 0.05], 0.12, 812)?)?,
        clips.round(metal("Cu", 0.25)?)?,
        ring.with(face(1.49, None))?,
        film.with(face(1.48, None).with_interior(amber))?,
        shaft.with(metal("Fe", 0.10)?)?,
        stub.with(metal("Fe", 0.14)?)?,
        stand.with(metal("Al", 0.28)?)?,
    ]);
    workshop(parts.into(), stuff::oak(0.5, 813)?, 0.6, 3000.0)
}

pub(super) const OIL_TUBES: Phenomenon = Phenomenon {
    id: "oil_tubes",
    label: "軸受の油の圧力を示す管の列",
    group: Group::Matter,
    terms: &["PH-25-003"],
    about: "透明な軸受の中で軸が回ると、狭まるすき間に油が引き込まれて圧力が上がり、軸を浮かせる。軸受の周り 12 か所の穴から細い管が出ていて、油の柱の高さがそこの圧力を示す。圧力は、両端の開いた軸受のレイノルズ方程式を周方向と幅の方向に解いたもの。すき間が狭まる側で高く、広がる側では供給の高さより低い（空洞ができることは入れていない）。左端の管が一番広いすき間の所。軸のずれは荷重から求めず入力で決める。油の色は決めた値（未照合）、装置の形は実験の教材をまねた決まった形",
    inputs: &[
        input("turns", "軸の回転", "1/min", 900.0, 0.0, 3000.0),
        input("viscosity", "油の粘度", "Pa s", 0.10, 0.001, 1.0),
        input("eccentric", "軸のずれ ÷ すき間", "1", 0.5, 0.0, 0.9),
        input("gap", "すき間（半径）", "mm", 2.0, 0.5, 4.0),
        input("feed", "油だめの高さ", "m", 0.45, 0.1, 0.8),
    ],
    duration: None,
    view: View::new([0.10, 0.56, 1.55], [0.0, 0.50, 0.0], 40.0, Light::Void),
    build: oil_tubes,
};

// ---------------------------------------------------------------- finger on glass

/// Contact of a finger under `newton`: half axes of the flattened oval (m), distance of the mean planes of skin and
/// glass on a ridge (m), and the share of the ridge that really touches.
pub(super) fn pressed(newton: f64) -> ([f64; 2], f64, f64) {
    // Pad with the radii 8 and 14 mm and a modulus of 0.1 MPa (order of magnitude, unverified).
    let (e, r) = (1.0e5, (8.0e-3f64 * 14.0e-3).sqrt());
    let a = (0.75 * newton * r / e).cbrt();
    let stretch = (14.0f64 / 8.0).powf(1.0 / 3.0);
    let half = [a * stretch, a / stretch];
    let ridges = 0.5 * PI * half[0] * half[1];
    // Horny skin: hills of 2 µm rms and 20 µm radius, 2e9 per m², reduced modulus 1 MPa when moist (unverified).
    let surface = gw::GwSurface {
        asperity_density: Quantity::new(2.0e9),
        asperity_radius: Length::new(2.0e-5),
        reduced_modulus: Pressure::new(1.0e6),
        nominal_area: Quantity::new(ridges),
    };
    let at = |d: f64| {
        gw::gw_contact(
            surface,
            hills,
            Length::new(d),
            Length::new(6.0 * ROUGH),
            400,
        )
    };
    let (mut lo, mut hi) = (-3.0 * ROUGH, 5.9 * ROUGH);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if at(mid).load.value() > newton {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (half, lo, (at(lo).real_area.value() / ridges).min(1.0))
}

/// Rms height of the skin on a ridge, m.
const ROUGH: f64 = 2.0e-6;

fn hills(z: f64) -> f64 {
    (-0.5 * (z / ROUGH).powi(2)).exp() / (ROUGH * (2.0 * PI).sqrt())
}

fn finger_glass(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let ([a, b], _, share) = pressed(cx.get("force"));
    let pitch = 1e-3 * cx.get("ridge");
    let top = 0.20;
    // Hills of the skin on a ridge: the highest `share` of the places touches.
    let hill = |x: f64, z: f64| noise(seed + 5, v(x / 9.0e-5, 0.0, z / 9.0e-5), 2);
    let mut all: Vec<f64> = (0..40_000)
        .map(|i| hill(3.1e-5 * f64::from(i % 200), 3.1e-5 * f64::from(i / 200)))
        .collect();
    all.sort_by(f64::total_cmp);
    let spread = (all.iter().map(|h| h * h).sum::<f64>() / all.len() as f64).sqrt();
    let level = all[((1.0 - share) * (all.len() - 1) as f64) as usize] / spread * ROUGH;
    // Sweat gathers in the narrowest gaps between ridge and glass: they are filled up to the width where all of it is
    // used. For the light a filled gap is a contact.
    let sweat = 1e-6 * cx.get("sweat");
    let mut narrow = 0.0;
    let mut used = 0.0;
    for h in all.iter().rev() {
        narrow = (level - ROUGH / spread * h).max(0.0);
        used += narrow / all.len() as f64;
        if used > sweat {
            break;
        }
    }
    let rough = |x: f64, z: f64| ROUGH / spread * hill(x, z);
    let gap = move |x: f64, z: f64| {
        let r = (x / a).hypot(z / b);
        // Whorl: arcs around a point near the tip.
        let q = v(x + 0.0010, 0.0, z);
        let warp = 0.0011 * noise(seed, q * 260.0, 2);
        let phase = ((q.x * 0.72).hypot(q.z * 1.12) + warp) / pitch;
        let wave = (2.0 * PI * phase).cos();
        // Pores of the sweat glands sit on the ridges, one about every half millimetre.
        let along = (q.z * 1.12).atan2(q.x * 0.72) * (q.x.hypot(q.z) / 6.0e-4).round().max(1.0);
        let pore = smooth(0.9, 0.97, wave) * smooth(0.90, 0.97, (along * PI).cos());
        let valley = 6.0e-5 * smooth(0.12, -0.55, wave) + 2.0e-5 * pore;
        let away = if r > 1.0 {
            // Hertz's gap around the flattened oval.
            a * b / (PI * 1.06e-2) * ((r * r - 1.0).sqrt() + (r * r - 2.0) * (1.0 / r).acos())
        } else {
            0.0
        };
        // The pressure falls to nothing at the edge, so fewer hills touch there.
        let press = (1.0 - r * r).max(0.0).sqrt();
        let lift = level + 2.2 * ROUGH * (1.0 - press).powi(2);
        // Light does not cross a gap of a few wavelengths, and thicker ones overflow the film formula.
        {
            let gap = valley + away + (lift - rough(x, z)).max(0.0);
            if gap <= narrow { 0.0 } else { gap.min(3.0e-6) }
        }
    };
    let (hx, hz) = (0.0110, 0.0085);
    let n = 760;
    let step = 2.0 * hx / (n - 1) as f64;
    let field = tabulate(
        v(-hx, top - 0.5 * step, -hz),
        v(hx, top + 0.5 * step, hz),
        n,
        |p| gap(p.x, p.z),
    )?;
    let (glass, skin) = (cx.get("index"), 1.45);
    let film = Film {
        layers: vec![FilmLayer {
            n: flat(1.0),
            k: flat(0.0),
            thickness: ScalarField::Grid(Arc::new(field)),
        }],
        backing: Backing::Clear {
            outside: Some(even(skin)),
            inside: Some(even(glass)),
        },
        alpha: 0.0,
        to_local: ToLocal::identity(),
    };
    let sheet = |x: (f64, f64), z: (f64, f64), y: f64| {
        Surf::grid(1, 1, false, |u, w| {
            v(x.0 + (x.1 - x.0) * u, y, z.1 + (z.0 - z.1) * w)
        })
    };
    let (long, s) = (0.028, 0.017);
    // Prism with its long face up; the patch under the finger is the film.
    let mut prism = Surf::default();
    for (x, z) in [
        ((-long, -hx), (-s, s)),
        ((hx, long), (-s, s)),
        ((-hx, hx), (-s, -hz)),
        ((-hx, hx), (hz, s)),
    ] {
        prism.add(sheet(x, z, top));
    }
    let quad = |p: [V; 4]| Surf {
        v: p.to_vec(),
        t: vec![[0, 1, 2], [0, 2, 3]],
    };
    let at = |x: f64, k: usize| [v(x, top, s), v(x, top - s, 0.0), v(x, top, -s)][k];
    prism.add(quad([at(-long, 0), at(-long, 1), at(long, 1), at(long, 0)]));
    prism.add(quad([at(-long, 1), at(-long, 2), at(long, 2), at(long, 1)]));
    let end = |x: f64| Surf {
        v: vec![at(x, 0), at(x, 1), at(x, 2)],
        t: vec![if x > 0.0 { [0, 1, 2] } else { [0, 2, 1] }],
    };
    prism.add(end(long));
    prism.add(end(-long));
    // Finger from the right, bent a little upwards.
    let r = 0.0080;
    let lift = 6.0e-5;
    let body = |p: V| {
        let q = p - v(0.0, top + lift, 0.0);
        let seg = |a: V, b: V, ra: f64, rb: f64| {
            let d = b - a;
            let t = ((q - a).dot(d) / d.dot(d)).clamp(0.0, 1.0);
            ra + (rb - ra) * t - (q - a - d * t).norm()
        };
        let one = seg(
            v(-0.003, 0.0072, 0.0),
            v(0.022, 0.0125, 0.0),
            r - 4e-4,
            0.0084,
        );
        let two = seg(v(0.022, 0.0125, 0.0), v(0.075, 0.034, 0.0), 0.0084, 0.0092);
        let k = 0.004;
        let t = (k - (one - two).abs()).max(0.0) / k;
        let f = one.max(two) + 0.25 * t * t * k;
        // Folds over the joint.
        let fold =
            1.6e-4 * (-((q.x - 0.0235) / 0.0035).powi(2)).exp() * (q.x * 5200.0).sin().max(0.0);
        // Flat where it lies on the glass; the pad bulges at the sides.
        (f - if q.y > 0.012 { fold } else { 0.0 }).min(q.y)
    };
    let finger = iso(
        v(-0.014, top, -0.012),
        v(0.080, top + 0.047, 0.012),
        4.0e-4,
        body,
    );
    let nail = {
        let mut s = Surf::heights((0.0058, 0.0056), (30, 24), |x, z| {
            let q = (x / 0.0058).powi(4) + (z / 0.0056).powi(4);
            0.0014 - 0.0030 * (z / 0.0056).powi(2) - 0.0008 * q.min(1.0)
        });
        let (sn, cs) = 0.10f64.sin_cos();
        // Rounded at both ends.
        s.t.retain(|t| {
            t.iter().all(|&i| {
                let p = s.v[i as usize];
                (p.x / 0.0058).powi(4) + (p.z / 0.0056).powi(4) < 1.0
            })
        });
        s.map(|p| {
            v(
                -0.0035 + p.x * cs - p.y * sn,
                top + 0.0136 + p.y * cs + p.x * sn,
                p.z,
            )
        });
        s
    };
    let tone = [0.60, 0.33, 0.24];
    let skin_like = |c: [f64; 3], sd: u32| -> Result<_, String> {
        stuff::Kit {
            tones: vec![rgb::reflectance(c.map(|x| 0.86 * x)), rgb::reflectance(c)],
            tone: stuff::grain(
                0.6,
                (0.0, 1.0),
                vec![stuff::fractal([0.004; 3], 5, 0.4, sd)],
            ),
            index: 1.44,
            alpha: stuff::grain(0.42, (0.2, 0.7), vec![]),
            relief: Some(stuff::grain(
                0.0,
                (-1.0, 1.0),
                vec![stuff::fractal([0.0009; 3], 3, 2.5e-5, sd + 1)],
            )),
            through: 0.0,
            lying: false,
        }
        .made()
    };
    // Holders at the ends of the prism, on a black base.
    let mut holder = Surf::default();
    for x in [-1.0, 1.0] {
        let (a, b) = (x * long, x * (long + 0.008));
        holder.add(Surf::block(
            v(a.min(b), 0.0, -0.020),
            v(a.max(b), top - 0.0005, 0.020),
            8e-4,
        ));
    }
    holder.add(Surf::block(
        v(-0.06, 0.0, -0.05),
        v(0.06, 0.010, 0.05),
        0.0015,
    ));
    let light = panel(
        v(0.0, 0.085, -0.17),
        v(0.13, 0.0, 0.0),
        v(0.0, 0.075, -0.02),
        420.0,
    )?;
    // Blood is pressed out of the pad: a paler skin lies behind the film.
    let mut pad = sheet((-hx, hx), (-hz, hz), top + 3.0e-5);
    pad.t.iter_mut().for_each(|t| t.swap(1, 2));
    Ok(vec![
        prism.with(face(glass, None))?,
        sheet((-hx, hx), (-hz, hz), top).with(special(Extended::Film(film)))?,
        pad.with(matte([0.66, 0.42, 0.32]))?,
        finger.round(skin_like(tone, 821)?)?,
        nail.round(stuff::glaze([0.66, 0.42, 0.35], 0.16, 823)?)?,
        holder.with(stuff::glaze([0.03; 3], 0.3, 824)?)?,
        light,
    ]
    .into())
}

pub(super) const FINGER_GLASS: Phenomenon = Phenomenon {
    id: "finger_glass",
    label: "プリズムに押した指の指紋",
    group: Group::Light,
    terms: &["PH-25-001", "PH-08-080"],
    about: "ガラスのプリズムの上の面を、下から斜めに見る。面は全反射で向こうの明るい板を映して銀色に光る。指で押すと、皮膚の山がガラスに光の波長より近づいた所だけ、面の外へしみ出た光（エバネッセント波）が皮膚へ移り、反射が消えて指紋が見える。すき間の厚さを場所ごとに与え、反射は薄い空気の膜の式。接触の楕円はヘルツの式、山の中で本当に触れている割合は、でこぼこの高さの分布から求める（グリーンウッドとウィリアムソン）。汗は狭いすき間から順に埋め、そこも光が抜ける。強く押すほど広がる。指紋の形、でこぼこの並びは決めた式と乱数。汗の量、湿った皮膚の硬さとでこぼこの大きさ、色は桁の代表値（未照合）",
    inputs: &[
        input("force", "押す力", "N", 1.5, 0.02, 10.0),
        input("sweat", "汗の膜の平均の厚さ", "µm", 0.8, 0.0, 5.0),
        input("ridge", "指紋の山の間隔", "mm", 0.48, 0.3, 0.8),
        input("index", "ガラスの屈折率", "1", 1.517, 1.42, 1.9),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.004, 0.122, 0.128],
        [0.004, 0.2025, 0.0],
        10.0,
        Light::Studio,
    ),
    build: finger_glass,
};

// ---------------------------------------------------------------- track of a ball

/// Share of the load that solid contact carries, the ratio of film to roughness, and the width (m) of the track that a
/// ball leaves on a turning disc.
pub(super) fn track(cx: &Cx) -> Result<(f64, f64, f64), String> {
    let load = cx.get("load");
    let radius = 0.003;
    // Steel on steel: 207 GPa and 0.3 on both sides.
    let e = 207.0e9 / (2.0 * 0.91);
    let g = ehl::ehl_groups(
        Quantity::new(cx.get("viscosity")),
        // The ball stands still: the oil is drawn in at half of the speed of the disc.
        Quantity::new(0.5 * cx.get("speed")),
        Quantity::new(2.0e-8),
        ehl::plane_strain_modulus(Pressure::new(e)),
        Length::new(radius),
        Quantity::new(load),
    );
    let film = ehl::hamrock_dowson_min_film(g, Length::new(radius), 1.0);
    let rq: Length = cx.param("mech.wear.rq1")?;
    // The ball is ten times smoother than the ground disc.
    let ratio = lubrication::film_thickness_ratio(film, rq, rq * 0.1).map_err(text)?;
    let share = match lubrication::lubrication_regime(ratio).map_err(text)? {
        lubrication::LubricationRegime::Boundary => 1.0,
        lubrication::LubricationRegime::Mixed => {
            // From all of the load at 1 to nothing at 3.
            0.5 * (3.0 - ratio.value())
        }
        _ => 0.0,
    };
    let hard: Pressure = cx.param("continuum.granular_flow.wear_hardness")?;
    let way = cx.get("speed") * 3600.0 * cx.get("hours");
    // Oil with an additive that holds a skin on the steel: 1e-6 (order of magnitude, unverified).
    let worn = fretting::archard_wear_volume(
        Dimensionless::new(1.0e-6 * share),
        Quantity::new(load),
        Length::new(way),
        hard,
    )
    .map_err(text)?
    .value();
    // Section of a groove left by a round ball: w³ / 12 R.
    let section = worn / (2.0 * PI * TRACK);
    Ok((share, ratio.value(), (12.0 * radius * section).cbrt()))
}

/// Radius of the track, m.
const TRACK: f64 = 0.019;

fn wear_track(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (_, _, wide) = track(cx)?;
    let (r, top) = (0.030, 0.034);
    let half = 0.5 * wide;
    let ring = |a: f64, b: f64, n: usize, rough: f64, pitch: f64| {
        Surf::grid(720, n, true, |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let q = b + (a - b) * w;
            let h = rough * noise(seed + 1, v(q / pitch, 1.3 * c, 1.3 * s), 2);
            let sunk = if half > 0.0 {
                (half * half - (q - TRACK).powi(2)).max(0.0) / 0.006
            } else {
                0.0
            };
            v(q * c, top + h - sunk, -q * s)
        })
    };
    // Finely ground disc: faint circles.
    let disc = vec![
        ring(0.0, TRACK - half, 260, 1.5e-7, 9.0e-5),
        ring(TRACK + half, r - 4e-4, 160, 1.5e-7, 9.0e-5),
    ];
    let side = Surf::lathe(
        &[
            (0.0, top - 0.008),
            (r - 4e-4, top - 0.008),
            (r, top - 0.0076),
            (r, top - 4e-4),
            (r - 4e-4, top),
        ],
        240,
    );
    let mut parts = vec![
        echo_light::integrator::Primitive::new(joined(disc)?, metal("Fe", 0.09)?),
        side.with(metal("Fe", 0.13)?)?,
    ];
    if half > 2e-6 {
        let scar = ring(TRACK - half, TRACK + half, 36, 9.0e-7, 1.8e-5);
        parts.push(scar.round(metal("Fe", 0.2)?)?);
    }
    // Spindle with its screw, and the bath around.
    let mut spindle = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.02, 0.0),
            (0.02, top - 0.0082),
            (0.0, top - 0.0082),
        ],
        96,
    );
    spindle.add(Surf::lathe(
        &[
            (0.0, top),
            (0.0055, top),
            (0.0055, top + 0.003),
            (0.005, top + 0.0035),
            (0.0, top + 0.0035),
        ],
        6,
    ));
    let bath = Surf::lathe(
        &[
            (0.0, 0.001),
            (0.05, 0.001),
            (0.052, 0.003),
            (0.052, 0.022),
            (0.0535, 0.023),
            (0.055, 0.022),
            (0.055, 0.001),
            (0.054, 0.0),
            (0.0, 0.0),
        ],
        160,
    );
    // Arm with the ball at its end, lifted off to the right rear.
    let ball = echo_light::geometry::icosphere(0.003, 5).map_err(text)?;
    let turn = 0.75f64;
    let spot = v(TRACK * turn.cos(), top + 0.003, -TRACK * turn.sin());
    let mut round = Surf {
        v: ball.vertices,
        t: ball.triangles,
    };
    round.map(|p| p + spot);
    let mut arm = Surf::tube(
        &[spot + v(0.0, 0.0004, 0.0), spot + v(0.0, 0.014, 0.0)],
        40,
        |_| 0.0046,
    );
    let d = v(0.75, 0.0, -0.66).normalized();
    arm.add(Surf::tube(
        &[
            spot + v(0.0, 0.0145, 0.0) - d * 0.010,
            spot + v(0.0, 0.0145, 0.0) + d * 0.14,
        ],
        32,
        |_| 0.0052,
    ));
    // Film of oil on the ring: drops that stand on the disc.
    let mut drops = Surf::default();
    let rng = echo_core::rng::Rng::new(seed, 0x01B0);
    for i in 0..26u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (q, a) = (r * (0.25 + 0.68 * u(0)), 2.0 * PI * u(1));
        let size = 0.0004 + 0.0016 * u(2).powi(2);
        let c = v(q * a.cos(), top, -q * a.sin());
        // Flat caps: oil meets steel at about 20°.
        let cap = Surf::grid(32, 10, true, |s, w| {
            let (sn, cs) = (2.0 * PI * s).sin_cos();
            let k = 1.0 - w;
            c + v(
                size * k * cs,
                0.17 * size * (1.0 - k * k) + 2e-6,
                -size * k * sn,
            )
        });
        drops.add(cap);
    }
    parts.extend([
        spindle.with(metal("Fe", 0.2)?)?,
        bath.round(metal("Al", 0.25)?)?,
        round.round(metal("Cr", 0.02)?)?,
        arm.round(metal("Fe", 0.16)?)?,
        drops.round(special(Extended::Film(Film {
            // Seen from above a drop of oil on steel is a second, smooth face over the metal.
            layers: vec![FilmLayer {
                n: flat(1.48),
                k: flat(0.0),
                thickness: ScalarField::Uniform(2.0e-5),
            }],
            backing: Backing::Metal {
                n: library::metal("Fe")?.0,
                k: library::metal("Fe")?.1,
            },
            alpha: 0.03,
            to_local: ToLocal::identity(),
        })))?,
    ]);
    workshop(parts.into(), stuff::oak(0.4, 814)?, 0.30, 3500.0)
}

pub(super) const WEAR_TRACK: Phenomenon = Phenomenon {
    id: "wear_track",
    label: "油が足りずに付いた円い摩耗の跡",
    group: Group::Matter,
    terms: &["PH-25-005"],
    about: "回る鋼の円板に玉を押しつける摩耗試験機。ゆっくり回すと油の膜が面のでこぼこより薄くなり、薄い吸着膜だけで隔てられた山どうしが触れて、円い跡が磨り減る。速く回すと厚い膜が玉を浮かせ、跡は付かない。膜の厚さはハムロックとダウソンの式、膜とでこぼこの比が 1 以下なら全部、3 以上なら 0 の荷重を固体の接触が受けるとし、間は直線でつないだ。減った量はアーチャードの式で、係数 10⁻⁶ は添加剤入りの油の桁の代表値（未照合）。跡の幅は玉の丸みから。跡の中の筋、油の滴の場所は乱数、試験機の形は決まった形",
    inputs: &[
        input("speed", "円板の速さ", "m/s", 0.05, 0.001, 10.0),
        input("hours", "時間", "h", 300.0, 0.0, 500.0),
        input("load", "押す力", "N", 40.0, 1.0, 200.0),
        input("viscosity", "油の粘度", "Pa s", 0.08, 0.005, 1.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [-0.004, 0.100, 0.085],
        [0.003, 0.033, -0.001],
        31.0,
        Light::Void,
    ),
    build: wear_track,
};

// ---------------------------------------------------------------- fretting

/// Clamped joint: pressure (Pa) at the distance `r` from the axis of the bolt, and the outer radius (m) of the part
/// that is pressed together.
pub(super) fn clamp(newton: f64, hole: f64, thick: f64) -> (impl Fn(f64) -> f64, f64) {
    // The load spreads in a cone of 30° from the edge of the head, 1.7 times the bolt.
    let far = 0.85 * 2.0 * hole + thick * 30f64.to_radians().tan();
    // Falls evenly to nothing at the edge; total load kept.
    let volume = PI * (far * far - hole * hole)
        - 2.0 * PI / (far - hole)
            * ((far.powi(3) - hole.powi(3)) / 3.0 - hole * (far * far - hole * hole) / 2.0);
    let most = newton / volume;
    (
        move |r: f64| {
            if r < hole || r > far {
                0.0
            } else {
                most * (far - r) / (far - hole)
            }
        },
        far,
    )
}

/// Radius (m) outside of which the clamped plates slip under the shear force `shear`.
pub(super) fn sticking(cx: &Cx, hole: f64, thick: f64) -> Result<(f64, f64), String> {
    let mu = cx.si("mech.wear.fretting_friction")?;
    let (p, far) = clamp(1e3 * cx.get("clamp"), hole, thick);
    // Shear spread evenly over the pressed part.
    let q = 1e3 * cx.get("shear") / (PI * (far * far - hole * hole));
    let (mut lo, mut hi) = (hole, far);
    if mu * p(hole) < q {
        return Ok((hole, far));
    }
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if mu * p(mid) > q { lo = mid } else { hi = mid }
    }
    Ok((lo, far))
}

fn fretting_plates(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (hole, thick, half) = (0.0065, 0.010, 0.036);
    let (stick, far) = sticking(cx, hole, thick)?;
    let (p, _) = clamp(1e3 * cx.get("clamp"), hole, thick);
    let slip = 1e-6 * cx.get("slip");
    let hard: Pressure = cx.param("continuum.granular_flow.wear_hardness")?;
    let k = cx.si("mech.wear.archard_coefficient")?;
    let cycles = 1e6 * cx.get("cycles");
    // Depth that is worn off (m): four slips to a cycle.
    let depth = |r: f64| {
        if r < stick || r > far {
            return 0.0;
        }
        let way = 4.0 * slip * (r - stick) / (far - stick) * cycles;
        k * p(r) * way / hard.value()
    };
    let most = (0..200)
        .map(|i| depth(hole + (far - hole) * f64::from(i) / 199.0))
        .fold(0.0, f64::max);
    // Iron turned to oxide takes twice its room; it hides the steel when it is a few micrometres thick.
    let cover = |x: f64, z: f64| {
        let r = x.hypot(z);
        let q = v(x, 0.0, z);
        let uneven = 1.0 + 1.1 * noise(seed, q * 420.0, 5) + 0.7 * noise(seed + 1, q * 95.0, 3);
        let wander = r + 0.0016 * noise(seed + 2, q * 130.0, 4);
        let inside = 2.1 * depth(wander) * uneven.max(0.0);
        // Powder is squeezed out of the joint and stains the steel around.
        let out = 0.25
            * 2.1
            * most
            * (-((r - far).max(0.0) / 0.0035)).exp()
            * smooth(far - 0.002, far, wander);
        inside + out * uneven.max(0.0)
    };
    let steel = library::metal_color("Fe");
    let colour = move |x: f64, z: f64| {
        let t = cover(x, z);
        let q = v(x, 0.0, z);
        let share = 1.0 - (-t / 2.5e-6).exp();
        // Fresh powder is red-brown, the pressed part of it nearly black.
        let dark = smooth(
            0.0,
            0.5,
            noise(seed + 3, q * 260.0, 4) + 0.25 * (far - x.hypot(z)) / far,
        );
        let rust = mix([0.25, 0.075, 0.028], [0.055, 0.026, 0.018], dark);
        // Marks of the milling cutter.
        let mill = 0.9 + 0.1 * noise(seed + 4, v(x * 160.0, 0.0, z * 9000.0), 2);
        mix(steel.map(|c| c * mill), rust, share)
    };
    // Top of the plate in fine cells: bare steel, and powder.
    let (na, nr) = (720, 260);
    let edge = |a: f64| {
        let (s, c) = a.sin_cos();
        half / s.abs().max(c.abs())
    };
    let whole = Surf::grid(na, nr, true, |u, w| {
        let a = 2.0 * PI * u;
        let (s, c) = a.sin_cos();
        let q = (hole + 4e-4) + (edge(a) - 5e-4 - hole - 4e-4) * (1.0 - w).powf(1.3);
        v(q * c, thick, -q * s)
    });
    let sort = crate::ground::sorted(&whole, 2, |[a, b, c]| {
        let m = (a + b + c) * (1.0 / 3.0);
        usize::from(cover(m.x, m.z) > 1.4e-6)
    });
    let mut faces = sort.into_iter();
    let (bare, red) = (
        faces.next().unwrap_or_default(),
        faces.next().unwrap_or_default(),
    );
    // Sides and the wall of the hole.
    let outline = |inset: f64, y: f64| {
        move |a: f64| {
            let (s, c) = a.sin_cos();
            let q = edge(a) - inset;
            v(q * c, y, -q * s)
        }
    };
    let mut side = Surf::default();
    for (a, b) in [
        ((0.0, 0.0), (0.0, thick - 5e-4)),
        ((0.0, thick - 5e-4), (5e-4, thick)),
    ] {
        let (lo, hi) = (outline(a.0, a.1), outline(b.0, b.1));
        side.add(Surf::grid(na, 1, true, |u, w| {
            let t = 2.0 * PI * u;
            lo(t) * (1.0 - w) + hi(t) * w
        }));
    }
    side.add(Surf::lathe(
        &[(hole + 4e-4, thick), (hole, thick - 4e-4), (hole, 0.0)],
        120,
    ));
    let at = |p: V| [(p.x + half) / (2.0 * half), (p.z + half) / (2.0 * half)];
    let paint = |u: f64, w: f64| colour((2.0 * u - 1.0) * half, (2.0 * w - 1.0) * half);
    let place = |s: Surf, m: f64, to: V| {
        let mut s = put(s, m, v(0.0, 0.0, 0.0));
        s.map(|p| p + to);
        s
    };
    // The plate leans on its partner, whose back shows.
    let lean = |mut s: Surf| {
        let (sn, cs) = 0.62f64.sin_cos();
        s.map(|p| {
            let q = v(p.x, p.y - thick, p.z - half);
            v(
                q.x,
                q.y * cs - q.z * sn + 0.5 * thick * 1.62 + 0.0002,
                q.y * sn + q.z * cs + 0.032,
            )
        });
        s
    };
    let mut parts = Vec::new();
    if !bare.t.is_empty() {
        parts.push(lean(bare).with(metal("Fe", 0.2)?)?);
    }
    if !red.t.is_empty() {
        let mut m = coloured(
            red.clone(),
            [1400, 1400],
            paint,
            at,
            canvas(0.002, 1.5, 0.55, 6.0e-6, 831)?,
        )?;
        // The picture is laid on before the plate is moved.
        let moved = lean(red).mesh(true)?;
        m.shape = echo_light::integrator::PrimitiveShape::from(moved);
        parts.push(m);
    }
    parts.push(lean(side).with(metal("Fe", 0.24)?)?);
    let mut partner = Surf::block(v(-half, 0.0, -half), v(half, thick, half), 6e-4);
    partner = place(partner, 0.12, v(0.012, 0.0, -0.030));
    parts.push(partner.with(metal("Fe", 0.26)?)?);
    // Bolt and nut that held them.
    let mut bolt = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.0105, 0.0),
            (0.0110, 0.0006),
            (0.0110, 0.0070),
            (0.0100, 0.0078),
            (0.0, 0.0078),
        ],
        6,
    );
    let mut p = vec![(0.0055, 0.0078)];
    for i in 0..160 {
        let q = (i % 8) as f64 / 8.0;
        p.push((
            0.0060 - 9.0e-4 * (1.0 - (2.0 * q - 1.0).abs()),
            0.0125 + 1.75e-3 * f64::from(i) / 8.0,
        ));
    }
    p.push((0.0045, 0.0480));
    p.push((0.0, 0.0480));
    bolt.add(Surf::lathe(&p, 64));
    let m = crate::places::upright(v(0.86, 0.0, 0.5), 0.3);
    bolt.map(|p| m.mul_vec(p) + v(0.043, 0.0096, 0.018));
    parts.push(bolt.with(metal("Fe", 0.27)?)?);
    workshop(parts.into(), stuff::concrete(832)?, 0.35, 3500.0)
}

pub(super) const FRETTING: Phenomenon = Phenomenon {
    id: "fretting",
    label: "ボルトの継手をはがすと出る赤い錆",
    group: Group::Matter,
    terms: &["PH-25-007"],
    about: "ボルトで締めて長い間揺すられた 2 枚の鋼の板をはがした面。ボルトの近くは強く押されて動かず、光ったまま残る。押す力の弱い外側では目に見えないほど小さく往復して滑り、削れた鉄が酸化して赤茶色の粉になる。押す力は頭の縁から 30° に広がる円錐で外へ直線的に減るとし、横の力が摩擦を超える半径から外が滑る。削れる深さはアーチャードの式（係数は未照合）。粉の色（未照合）、むら、板の外ににじんだ粉は決めた値と乱数",
    inputs: &[
        input("clamp", "ボルトの締める力", "kN", 25.0, 1.0, 80.0),
        input("shear", "揺する力", "kN", 5.0, 0.0, 30.0),
        input("slip", "縁の滑りの幅", "µm", 12.0, 0.0, 100.0),
        input("cycles", "揺れた回数", "百万回", 2.0, 0.0, 100.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [-0.030, 0.105, 0.150],
        [0.008, 0.018, 0.0],
        32.0,
        Light::Void,
    ),
    build: fretting_plates,
};
