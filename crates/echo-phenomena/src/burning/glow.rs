//! The marks that a detonation leaves in soot.

use std::f64::consts::PI;

use echo_light::integrator::Primitive;

use super::flames::{blank, chaos, desk, mix, pictured, shift, smooth};

use crate::gallery::{Light, View};
use crate::shapes::{Surf, v};
use crate::stuff::fractal;
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, input};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Angle between the marks and the way of the detonation: cells are about 0.6 times as wide as long
/// (hydrogen and oxygen; Strehlow 1968, unverified).
pub(super) const CELL_RATIO: f64 = 0.6;

fn soot_foil(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let (long, wide) = (0.24, 0.11);
    let cell = cx.get("cell") * 1e-3;
    let uneven = cx.get("uneven");
    // Two families of triple points cross the front, one up and one down.
    let shade = |x: f64, z: f64| {
        let step = cell / CELL_RATIO;
        let bend = |s: f64| {
            uneven
                * (0.42 * c.sum(v(x / step * 0.55, s, z / cell * 0.55) + o, 2, 1.0)
                    + 0.10 * c.at(v(x / step * 2.1, s + 5.0, z / cell * 2.1) + o))
        };
        let a = z / cell + x / step + bend(3.0);
        let b = z / cell - x / step + bend(13.0);
        let line = |q: f64, k: f64| {
            let r = q - q.round();
            // Marks are sharp on the side that the wave came from and soft behind it.
            let w = 0.030 + 0.012 * c.at(v(x * 300.0, k, z * 300.0));
            let strong = 0.65 + 0.35 * c.at(v(q.round() * 1.7, k, x / step * 0.4) + o);
            strong * (-(r / w).powi(2)).exp()
        };
        let marks = line(a, 1.0).max(line(b, 2.0));
        // In a cell the front is strong after the waves have met and fades until they meet again.
        let along = 0.5 * (a.rem_euclid(1.0) + 1.0 - b.rem_euclid(1.0));
        let swept = (-3.2 * along).exp();
        // Finer waves scratch the first part of each cell.
        let fine = 0.5
            + 0.5
                * ((a * 7.0 + 1.5 * bend(23.0)) * 2.0 * PI)
                    .cos()
                    .max(((b * 7.0 + 1.5 * bend(33.0)) * 2.0 * PI).cos());
        (marks, swept, fine.powi(6) * swept)
    };
    let bow = |x: f64| 0.0012 + 0.006 * (x / (0.5 * long)).powi(2);
    let foil = Surf::heights((0.5 * long, 0.5 * wide), (240, 110), |x, _| bow(x));
    let uv: Vec<[f64; 2]> = foil
        .v
        .iter()
        .map(|p| [p.x / long + 0.5, p.z / wide + 0.5])
        .collect();
    let colour = |u: f64, w: f64| {
        let (x, z) = ((u - 0.5) * long, (w - 0.5) * wide);
        let (marks, swept, fine) = shade(x, z);
        let speck = c.sum(v(x * 2300.0, 3.0, z * 2300.0), 2, 1.0);
        let blotch = c.sum(v(x * 45.0, 6.0, z * 45.0) + o, 4, 1.0);
        let soot = [0.016, 0.0155, 0.015];
        // Where the soot has been swept off, the aluminium shows.
        let bare = 1.05 * marks + 0.07 * swept + 0.12 * fine + 0.035 * blotch + 0.03 * speck;
        // Handled edges and the clip have lost their soot.
        let rim = (0.5 * long - x.abs()).min(0.5 * wide - z.abs());
        let worn = smooth(
            0.0035,
            0.0015,
            rim + 0.0016 * c.at(v(x * 330.0, 2.0, z * 330.0)),
        );
        mix(soot, [0.50, 0.50, 0.495], (bare + worn).clamp(0.0, 1.0))
    };
    let mut primitives: Vec<Primitive> = vec![pictured(
        foil,
        &uv,
        [2400, 1100],
        colour,
        blank(0.42, vec![fractal([0.0009; 3], 3, 6e-6, 871)], 0.0)?,
    )?];
    let under = Surf::heights((0.5 * long, 0.5 * wide), (60, 2), |x, _| bow(x) - 0.0010);
    primitives.push(under.with(metal("Al", 0.25)?)?);
    primitives.extend(desk(cx, cx.get("lamp"), 0.34, [0.42, 0.40, 0.36])?);
    Ok(primitives.into())
}

pub(super) const SOOT_FOIL: Phenomenon = Phenomenon {
    id: "soot_foil",
    label: "爆轟がすすに残したうろこ模様",
    group: Group::Fire,
    terms: &["PH-12-014"],
    about: "爆轟の波面には横向きの波が何本も走り、その交点が、すすを塗った金属板にひし形の模様を残す。上向きと下向きの波の跡を重ねて描く。模様の大きさは入力で、縦横の比は 0.6（unverified）。乱れは乱数。見た目だけを扱い、爆轟そのものは計算しない",
    inputs: &[
        input("cell", "模様の幅", "mm", 16.0, 3.0, 60.0),
        input("uneven", "乱れ", "1", 1.0, 0.0, 2.0),
        input("lamp", "明かりの輝度", "cd/m²", 9000.0, 1.0, 100000.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.02, 0.22, 0.17], [0.0, 0.0, 0.004], 36.0, Light::Void),
    build: soot_foil,
};
