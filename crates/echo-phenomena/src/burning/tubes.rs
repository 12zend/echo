//! Flames in clear vessels: a flame that runs through a tube of mixed gas, and a flame without weight.

use std::f64::consts::PI;

use echo_chem::flame_phenomena::buoyant_speed;
use echo_core::units::{Acceleration, Length, Temperature};
use echo_light::integrator::Primitive;

use super::flames::{
    blank, burning, chaos, desk, lamp, mix, panel, pictured, radicals, shift, smooth, text,
};
use super::small::wall;
use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self, fractal};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Burning speed of methane and air, m/s: a parabola through the values around the best mixture after Gu,
/// Haq, Lawes & Woolley (2000), as in the gas burner of this catalogue (unverified).
pub(super) fn burning_speed(ratio: f64) -> f64 {
    (0.36 - 1.4 * (ratio - 1.06).powi(2)).max(0.05)
}

/// Area of a flame shaped like half an ellipsoid of the radius `r` and the depth `d`, over that of the tube.
///
/// Terms: PH-12-002
pub(super) fn stretch(r: f64, d: f64) -> f64 {
    const N: u32 = 400;
    let step = 1.0 / f64::from(N);
    (0..N)
        .map(|i| {
            let q = (f64::from(i) + 0.5) * step;
            let slope = d / r * q / (1.0 - q * q).sqrt();
            2.0 * q * (1.0 + slope * slope).sqrt() * step
        })
        .sum()
}

fn flame_front(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let (long, bore) = (0.90, 0.024);
    let ratio = cx.get("ratio");
    let slow = burning_speed(ratio);
    // The front is a bowl: more area burns more gas, and the bowl moves faster than a flat flame.
    let bowl = cx.get("bowl") * bore;
    let speed = slow * stretch(bore, bowl);
    let head = -0.5 * long + 0.05 + speed * cx.time;
    let y = 0.135;
    let turn = |s: Surf| {
        let mut s = s;
        s.map(|p| v(p.y - 0.5 * long, y - p.x, p.z));
        s
    };
    let mut primitives: Vec<Primitive> = vec![
        turn(Surf::lathe(
            &[(bore + 0.0012, 0.0), (bore + 0.0012, long)],
            160,
        ))
        .round(wall(0.0024)?)?,
    ];
    // Stoppers and rims at the ends.
    let plug = [
        (0.0, -0.014),
        (bore + 0.004, -0.014),
        (bore + 0.003, 0.004),
        (bore, 0.0045),
        (bore - 0.0012, 0.016),
        (0.0, 0.016),
    ];
    primitives.push(turn(Surf::lathe(&plug, 96)).round(stuff::glaze(
        [0.10, 0.10, 0.105],
        0.5,
        921,
    )?)?);
    for x in [0.0, long] {
        let ring: Vec<V> = (0..=120)
            .map(|i| {
                let (s, co) = (2.0 * PI * f64::from(i) / 120.0).sin_cos();
                v(
                    x - 0.5 * long,
                    y + (bore + 0.0012) * co,
                    (bore + 0.0012) * s,
                )
            })
            .collect();
        primitives.push(Surf::tube(&ring, 12, |_| 0.0018).round(matte([0.55, 0.62, 0.61]))?);
    }
    // Two stands with forks.
    let mut iron = Surf::default();
    let mut feet = Surf::default();
    for x in [-0.28, 0.28] {
        iron.add(Surf::tube(
            &[v(x, 0.010, 0.0), v(x, y - bore - 0.004, 0.0)],
            24,
            |_| 0.0055,
        ));
        let fork: Vec<V> = (0..=40)
            .map(|i| {
                let a = PI * (1.0 + f64::from(i) / 40.0);
                v(x, y + (bore + 0.0055) * a.sin(), (bore + 0.0055) * a.cos())
            })
            .collect();
        iron.add(Surf::tube(&fork, 14, |_| 0.0032));
        feet.add(Surf::block(
            v(x - 0.045, 0.0, -0.075),
            v(x + 0.045, 0.013, 0.075),
            0.002,
        ));
    }
    primitives.push(iron.round(metal("Cr", 0.22)?)?);
    primitives.push(feet.with(stuff::glaze([0.055, 0.075, 0.070], 0.35, 922)?)?);
    primitives.extend(desk(cx, cx.get("lamp"), 0.50, [0.13, 0.14, 0.16])?);
    // Blue sheet, a tenth of a millimetre thick in life; drawn a little thicker with the same light in all.
    let real = 0.00035;
    let thick = 0.0008;
    let heat = 1.17 * slow * 1100.0 * 1850.0;
    let light = heat * 2.0e-5 / (4.0 * PI) / (real * (2.0 * PI).sqrt()) * real / thick;
    let face = |p: V| {
        let (dy, dz) = ((p.y - y) / bore, p.z / bore);
        let q = (dy * dy + dz * dz).min(1.0);
        // Hot gas rises: the front leans, its upper side ahead.
        let lean = 0.55 * bore * dy;
        let folds = 0.0022 * c.sum(v(dy * 1.6, dz * 1.6, 2.0 * cx.time) + o, 2, 1.0);
        head - bowl * (1.0 - (1.0 - q).sqrt()) + lean + folds
    };
    let slope = |p: V| {
        let e = 2e-4;
        let d = |a: V| (face(p + a) - face(p - a)) / (2.0 * e);
        (1.0 + d(v(0.0, e, 0.0)).powi(2) + d(v(0.0, 0.0, e)).powi(2)).sqrt()
    };
    let inside = |p: V| (p.y - y).hypot(p.z) < bore - 0.0004;
    let mut volumes = Vec::new();
    let (a, b) = (
        (head - 1.6 * bore - bowl).max(-0.5 * long),
        (head + 0.9 * bore).min(0.5 * long),
    );
    if b > a + 0.004 {
        let sheet = tabulate(v(a, y - bore, -bore), v(b, y + bore, bore), 230, |p| {
            if !inside(p) {
                return 0.0;
            }
            let d = (p.x - face(p)) / slope(p) / thick;
            (-0.5 * d * d).exp()
        })?;
        volumes.push(radicals(
            sheet,
            light,
            ((ratio - 0.7) / 0.5).clamp(0.05, 2.5),
        )?);
        // Burnt gas behind: CO that burns out gives a weak blue-violet light that fades.
        let tail = (head - 0.30).max(-0.5 * long);
        if head > tail + 0.02 {
            let glow = tabulate(v(tail, y - bore, -bore), v(b, y + bore, bore), 200, |p| {
                let d = face(p) - p.x;
                if !inside(p) || d < 0.0 {
                    return 0.0;
                }
                (-d / 0.055).exp() * (1.0 + 0.5 * c.sum(p * 55.0 + o, 3, 1.0)).max(0.0)
            })?;
            volumes.push(radicals(glow, 0.0011 * light, 0.45)?);
        }
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const FLAME_FRONT: Phenomenon = Phenomenon {
    id: "flame_front",
    label: "管の中を進む炎",
    group: Group::Fire,
    terms: &["PH-12-002", "PH-12-003", "PH-12-007"],
    about: "先に空気と混ざったガスの中を、薄い青い火炎面が進む。平らな炎の燃焼速度に、お椀形になって増えた面積の比を掛けた速さで動く。お椀の深さ、上側が先に出る傾き、しわは決まった形と乱数。面は実際の厚さより厚く、全体の光の量は同じに描く",
    inputs: &[
        input("ratio", "当量比（燃料の濃さ）", "1", 1.05, 0.7, 1.4),
        input(
            "bowl",
            "お椀の深さ（管の半径に対する比）",
            "1",
            1.1,
            0.0,
            3.0,
        ),
        input("lamp", "明かりの輝度", "cd/m²", 220.0, 0.0, 20000.0),
        SEED,
    ],
    duration: Some(1.2),
    view: View::new([0.10, 0.25, 0.80], [0.0, 0.115, 0.0], 32.0, Light::Void),
    build: flame_front,
};

/// Radius of the flame around a drop over that of the drop, for steady burning: `ln(1+B)/ln(1+1/ν)` with the
/// transfer number `B` and `ν` kilograms of air for one of fuel (Spalding).
///
/// Terms: PH-12-019
pub(super) fn standoff(transfer: f64, air: f64) -> f64 {
    transfer.ln_1p() / (1.0 / air).ln_1p()
}

fn microgravity_flame(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    // The drop shrinks as its surface burns off: d² falls evenly.
    let start = cx.get("drop") * 1e-3;
    let rate = cx.get("rate") * 1e-6;
    let drop = 0.5
        * (start * start - rate * cx.time)
            .max(0.04 * start * start)
            .sqrt();
    // The full ratio is only reached after a long time; flames in chambers stand at about a quarter of it.
    let full = standoff(cx.get("transfer"), 15.1);
    let grown = 0.27 * (1.0 - (-(cx.time + 0.12) / 0.35).exp());
    let r = drop * (full * grown).max(1.6);
    let weight = cx.get("gravity");
    // What weight is left draws the flame upwards at the speed of buoyancy.
    let pull = if weight > 0.0 {
        let u = buoyant_speed(
            Acceleration::new(9.806_65 * weight),
            Temperature::new(1900.0),
            Temperature::new(300.0),
            Length::new(2.0 * r),
        )
        .map_err(text)?
        .value();
        // Diffusion spreads at 2 α / r.
        u / (2.0 * 2.0e-4 / r)
    } else {
        0.0
    };
    let mid = v(0.0, 0.075, 0.0);
    let longer = 1.0 + (0.9 * pull).min(4.0);
    let round = |p: V| {
        let q = p - mid;
        let y = if q.y > 0.0 {
            q.y / longer
        } else {
            q.y * (1.0 + 0.2 * pull.min(2.0))
        };
        v(q.x, y, q.z).norm()
    };
    let box_ = (
        mid - v(1.35 * r, 1.35 * r, 1.35 * r),
        mid + v(1.35 * r, 1.35 * r * longer, 1.35 * r),
    );
    let thin = 0.055 * r;
    let blue = tabulate(box_.0, box_.1, 170, |p| {
        let d = (round(p) - r) / thin;
        // The outer side fades more slowly than the inner one.
        let w = if d > 0.0 { 1.7 } else { 1.0 };
        (-(d / w).powi(2)).exp() + 0.05 * smooth(1.30 * r, 0.6 * r, round(p))
    })?;
    let mut volumes = vec![radicals(blue, cx.get("light"), 0.35)?];
    // A faint shell of soot inside the flame, where the gas drifts neither in nor out.
    let soot = cx.get("soot");
    if soot > 0.0 {
        volumes.push(burning(cx, box_, 130, |p| {
            let d = (round(p) - 0.52 * r) / (0.09 * r);
            let n = 0.7 + 0.8 * c.sum((p - mid) * (3.0 / r) + o, 3, 1.0);
            (soot * 1e-6 * (-d * d).exp() * n.max(0.0), 1330.0)
        })?);
    }
    let ball = echo_light::geometry::icosphere(1.0, 5).map_err(text)?;
    let mut bead = Surf {
        v: ball.vertices,
        t: ball.triangles,
    };
    bead.map(|p| mid + v(p.x * 1.05, p.y, p.z) * drop);
    let mut primitives = vec![bead.round(crate::surfaces::clear("water")?)?];
    // Crossed fibres of silicon carbide hold the drop.
    let mut fibres = Surf::tube(
        &[
            mid + v(-0.055, 0.004, -0.030),
            mid,
            mid + v(0.055, -0.004, 0.030),
        ],
        8,
        |_| 5e-5,
    );
    fibres.add(Surf::tube(
        &[
            mid + v(-0.055, -0.004, 0.030),
            mid,
            mid + v(0.055, 0.004, -0.030),
        ],
        8,
        |_| 5e-5,
    ));
    primitives.push(fibres.with(matte([0.16, 0.16, 0.17]))?);
    // Frame that holds the fibres, igniters drawn back.
    let mut frame = Surf::default();
    for (x, z) in [
        (-0.055, -0.030),
        (0.055, 0.030),
        (-0.055, 0.030),
        (0.055, -0.030),
    ] {
        frame.add(Surf::tube(
            &[v(x, 0.016, z), v(x, mid.y + 0.012, z)],
            16,
            |i| 0.0016 - 0.0006 * i as f64,
        ));
    }
    primitives.push(frame.round(metal("Cr", 0.18)?)?);
    let mut wires = Surf::default();
    for k in [-1.0, 1.0] {
        let root = mid + v(k * 0.034, -0.040, 0.012);
        let coil: Vec<V> = (0..=160)
            .map(|i| {
                let s = f64::from(i) / 160.0;
                let (sn, co) = (2.0 * PI * 6.0 * s).sin_cos();
                root + v(0.0022 * co, 0.018 + 0.010 * s, 0.0022 * sn)
            })
            .collect();
        wires.add(Surf::tube(&coil, 8, |_| 2.4e-4));
        wires.add(Surf::tube(
            &[root - v(0.0, 0.019, 0.0), root + v(0.0022, 0.018, 0.0)],
            10,
            |_| 5e-4,
        ));
    }
    primitives.push(wires.round(metal("Cu", 0.25)?)?);
    // Chamber: brushed plates with bolts and a round window behind.
    let (w, high, deep) = (0.105, 0.155, 0.085);
    let brushed = |s: u32| -> Result<echo_light::integrator::Material, String> {
        blank(0.32, vec![fractal([0.03, 0.0004, 0.03], 3, 6e-6, s)], 0.0)
    };
    let plate = |lo: V, hi: V, seed: u32| -> Result<Primitive, String> {
        let s = Surf::block(lo, hi, 0.0008);
        let uv: Vec<[f64; 2]> =
            s.v.iter()
                .map(|p| [(p.x + p.z) / 0.4 + 0.5, p.y / 0.4 + 0.3])
                .collect();
        let k = f64::from(seed);
        pictured(
            s,
            &uv,
            [500, 500],
            |u, w| {
                let streak = c.sum(v(u * 9.0, w * 380.0, k), 3, 1.0);
                let stain = c.sum(v(u * 7.0, w * 7.0, k + 5.0), 4, 1.0);
                mix(
                    [0.20, 0.205, 0.215],
                    [0.34, 0.345, 0.355],
                    0.5 + 0.35 * streak + 0.4 * stain,
                )
            },
            brushed(seed)?,
        )
    };
    primitives.push(plate(v(-w, 0.0, -deep), v(w, 0.012, deep), 931)?);
    primitives.push(plate(v(-w, high, -deep), v(w, high + 0.012, deep), 932)?);
    primitives.push(plate(
        v(-w - 0.010, 0.0, -deep),
        v(-w, high + 0.012, deep),
        933,
    )?);
    primitives.push(plate(
        v(w, 0.0, -deep),
        v(w + 0.010, high + 0.012, deep),
        934,
    )?);
    primitives.push(plate(
        v(-w, 0.0, -deep - 0.010),
        v(w, high + 0.012, -deep),
        935,
    )?);
    let port = v(0.038, 0.098, -deep);
    let flange = Surf::lathe(
        &[
            (0.030, 0.0),
            (0.030, 0.007),
            (0.0285, 0.0085),
            (0.0205, 0.0085),
            (0.0195, 0.0070),
            (0.0195, 0.001),
        ],
        120,
    );
    let mut ring = flange;
    ring.map(|p| port + v(p.x, p.z, p.y).turned());
    primitives.push(ring.round(metal("Al", 0.20)?)?);
    let mut pane = Surf::lathe(&[(0.0, 0.003), (0.0196, 0.003)], 90);
    pane.map(|p| port + v(p.x, p.z, p.y).turned());
    primitives.push(pane.with(stuff::glaze([0.012, 0.014, 0.018], 0.02, 936)?)?);
    let mut bolts = Surf::default();
    let mut bolt = |at: V, r: f64| {
        let mut b = Surf::lathe(
            &[
                (r, 0.0),
                (r, 0.7 * r),
                (0.85 * r, 0.9 * r),
                (0.45 * r, 0.9 * r),
                (0.45 * r, 0.3 * r),
                (0.0, 0.3 * r),
            ],
            24,
        );
        b.map(|p| at + v(p.x, p.z, p.y).turned());
        bolts.add(b);
    };
    for i in 0..8 {
        let (s, co) = (2.0 * PI * (f64::from(i) + 0.5) / 8.0).sin_cos();
        bolt(port + v(0.0252 * co, 0.0252 * s, 0.0085), 0.0020);
    }
    for x in [-0.092, -0.046, 0.0, 0.092] {
        for y in [0.024, 0.143] {
            bolt(v(x, y, -deep), 0.0026);
        }
    }
    primitives.push(bolts.round(metal("Fe", 0.22)?)?);
    primitives.push(panel(
        v(-0.05, high - 0.001, 0.045),
        v(-0.02, 0.0, -0.02),
        0.016,
        lamp(cx, cx.get("lamp"), 5200.0)?,
    )?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

/// Keeps the outside of a lathed body outside when its axis is laid along `z`.
trait Turned {
    fn turned(self) -> Self;
}

impl Turned for V {
    fn turned(self) -> Self {
        // `(x, z, y)` mirrors; mirroring `y` as well makes it a rotation.
        v(self.x, -self.y, self.z)
    }
}

pub(super) const MICROGRAVITY_FLAME: Phenomenon = Phenomenon {
    id: "microgravity_flame",
    label: "無重力の丸い炎",
    group: Group::Fire,
    terms: &["PH-12-019", "PH-12-010"],
    about: "重さのない所では熱いガスが昇らず、燃料の滴を球の炎が包む。滴の直径の 2 乗は一定の速さで減り、炎の半径は Spalding の式の比から決める（比に達するまでの遅れの係数は unverified）。重力を入れると浮力と拡散の速さの比だけ上へ伸びる。実験装置の中の細い糸に滴を止めた姿。装置の形は決まった形",
    inputs: &[
        input("drop", "はじめの滴の直径", "mm", 2.6, 0.5, 5.0),
        input("rate", "直径の 2 乗の減る速さ", "mm²/s", 0.75, 0.1, 3.0),
        input("transfer", "物質移動数", "1", 7.0, 1.0, 12.0),
        input("gravity", "重力（地上との比）", "1", 0.0, 0.0, 1.0),
        input("light", "炎の面の光", "W/(m³·sr)", 1.6, 0.0, 200.0),
        input("soot", "すすの量", "ppm", 0.02, 0.0, 5.0),
        input("lamp", "装置の明かりの輝度", "cd/m²", 160.0, 0.0, 50000.0),
        SEED,
    ],
    duration: Some(6.0),
    view: View::new([0.03, 0.088, 0.225], [0.0, 0.076, 0.0], 32.0, Light::Void),
    build: microgravity_flame,
};
