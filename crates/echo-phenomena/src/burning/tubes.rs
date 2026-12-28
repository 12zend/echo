//! A flame that runs through a tube of mixed gas.

use std::f64::consts::PI;

use echo_light::integrator::Primitive;

use super::flames::{chaos, desk, radicals, shift};
use super::small::wall;
use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self};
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
