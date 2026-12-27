//! A lived-in room: daylight through sheer curtains, cloth that hangs, sags and folds, and the things of a
//! day on the table.
//!
//! Terms: PH-04-063, PH-08-007, PH-08-011, PH-08-085

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::{Portal, Primitive};
use echo_optmat::wave_optics::bessel::j0;

use crate::gallery::{Light, View};
use crate::ice::around;
use crate::places::{boards, herd};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{bare, layer, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// Heading of a cloth whose folds take `fullness` metres of cloth per metre of rail: the root of
/// `J0(θ) = 1/fullness`, for folds with the sine-generated shape, which has the least bending for its
/// length (Langbein & Leopold 1966).
fn heading(fullness: f64) -> f64 {
    let goal = 1.0 / fullness.max(1.0);
    let (mut lo, mut hi) = (0.0, 2.3);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if j0(mid) > goal {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Measures of a hanging cloth.
pub(crate) struct Hanging {
    /// Ends of the rail on `x`, at the top and at the hem.
    pub(crate) top: (f64, f64),
    pub(crate) hem: (f64, f64),
    /// Heights of the rail and the hem.
    pub(crate) y: (f64, f64),
    /// Metres of cloth per metre of rail.
    pub(crate) fullness: f64,
    /// Cloth between two pleats at the rail, m.
    pub(crate) pleat: f64,
    /// Depth of the rail, m.
    pub(crate) z: f64,
}

/// Curtain. The rail fixes narrow pleats. Farther down the cloth is free of them, and a wide fold costs less
/// bending than two narrow ones: pleats join in pairs, over a length that grows with their width
/// (Vandeparre et al. 2011, *PRL* 106, 224301: the width of folds in hanging curtains grows with the
/// distance from the rail).
///
/// Terms: PH-04-063
pub(crate) fn curtain(h: &Hanging, seed: u64) -> Surf {
    let long = h.fullness * (h.top.1 - h.top.0).abs();
    let pairs = (long / h.pleat).round().max(2.0);
    let (nu, nw) = ((pairs * 22.0) as usize, 70usize);
    let most = heading(h.fullness);
    let mut s = Surf::default();
    for j in 0..=nw {
        let down = j as f64 / nw as f64;
        // Share of the joined folds.
        let wide = (down / 0.55).min(1.0).powf(0.8);
        let (mut x, mut z) = (0.0, 0.0);
        let mut row = Vec::with_capacity(nu + 1);
        for i in 0..=nu {
            row.push((x, z));
            let u = (i as f64 + 0.5) / nu as f64;
            // Folds wander, and no two are alike.
            let wander = 1.6 * noise(seed, v(u * pairs * 0.35, 0.35 * down, 0.0), 3) * (0.3 + down);
            let a = 2.0 * PI * u * pairs + wander;
            let size = 1.0 + 0.45 * noise(seed + 1, v(u * pairs * 0.6, 0.8 * down, 3.0), 2);
            let turn =
                most * size * ((1.0 - 0.75 * wide) * a.sin() + 0.95 * wide * (0.5 * a + 0.6).sin());
            let ds = long / nu as f64;
            x += turn.cos() * ds;
            z += turn.sin() * ds;
        }
        let (width, drift) = (x, z);
        let (a, b) = (
            h.top.0 + (h.hem.0 - h.top.0) * down.powf(1.4),
            h.top.1 + (h.hem.1 - h.top.1) * down.powf(1.4),
        );
        let y = h.y.0 + (h.y.1 - h.y.0) * down;
        for (i, (x, z)) in row.into_iter().enumerate() {
            let u = i as f64 / nu as f64;
            let sway = 0.02 * down * noise(seed + 2, v(3.0 * u, down, 0.0), 2);
            let hem = 0.006 * noise(seed + 3, v(u * pairs * 0.4, 0.0, 0.0), 2) * down;
            s.v.push(v(
                a + (b - a) * x / width,
                y + hem,
                h.z + z - drift * u + sway,
            ));
        }
    }
    let cols = nu + 1;
    for j in 0..nw {
        for i in 0..nu {
            let at = |i: usize, j: usize| (j * cols + i) as u32;
            s.push(at(i, j), at(i, j + 1), at(i + 1, j + 1));
            s.push(at(i, j), at(i + 1, j + 1), at(i + 1, j));
        }
    }
    s
}

/// Stuffed body: a box with the half sizes `h` whose faces bulge and whose edges are round to the power `p`,
/// with the dents and wrinkles `soft` (m) of a cover that is a little too large.
fn stuffed(c: V, h: V, p: f64, soft: f64, seed: u64) -> Surf {
    let mut s = Surf::grid(150, 90, true, |a, b| {
        let (sin, cos) = (2.0 * PI * a).sin_cos();
        let (sb, cb) = (PI * (b - 0.5)).sin_cos();
        let pow = |x: f64| x.signum() * x.abs().powf(2.0 / p);
        v(pow(cb) * pow(cos), pow(sb), -pow(cb) * pow(sin))
    });
    s.map(|q| {
        let at = v(q.x * h.x, q.y * h.y, q.z * h.z);
        let out = v(q.x / h.x, q.y / h.y, q.z / h.z).normalized();
        // Wrinkles are ridges: the fold of a sheet is sharp and the cloth between is slack.
        let ridge = |k: f64, s: u64| 1.0 - 2.2 * noise(s, at * k, 3).abs();
        let dent = 1.6 * noise(seed, at * 5.0, 2);
        c + at + out * (soft * (dent + 0.45 * ridge(9.0, seed + 1) + 0.2 * ridge(24.0, seed + 2)))
    });
    s
}

/// Pillow: two sheets sewn at the edge and filled. Its height falls to nothing at the seam, and the corners
/// stand out.
fn pillow(half: f64, high: f64, seed: u64) -> Surf {
    let side = |up: f64| {
        Surf::heights((1.0, 1.0), (80, 80), |x, z| {
            let e = ((1.0 - x * x) * (1.0 - z * z)).max(0.0);
            let near = (-(e / 0.10)).exp();
            let pucker = 0.10 * near * (14.0 * (x.abs() - z.abs()) * PI).cos();
            up * (e.powf(0.42) * (1.0 + 0.16 * noise(seed, v(x, up, z) * 2.2, 3))
                + pucker * e.sqrt())
        })
    };
    let mut s = side(1.0);
    let mut under = side(-1.0);
    under.t.iter_mut().for_each(|t| t.swap(1, 2));
    s.add(under);
    s.map(|p| {
        // The filling draws the middle of the sides in.
        let draw = |a: f64, b: f64| a * (1.0 - 0.10 * (1.0 - b * b));
        v(half * draw(p.x, p.z), high * p.y, half * draw(p.z, p.x))
    });
    s
}

/// Quilt over a low table: flat on top, over a round edge and down to the floor in folds that widen.
fn quilt(half: (f64, f64), floor: f64, seed: u64) -> Surf {
    let (n, m) = (560usize, 90usize);
    let edge = 0.05;
    let mut s = Surf::default();
    for j in 0..=m {
        let t = j as f64 / m as f64;
        for i in 0..n {
            let a = 2.0 * PI * i as f64 / n as f64;
            // Outline of the table: a rounded rectangle.
            let (sin, cos) = a.sin_cos();
            let k = 9.0;
            let r = ((cos / half.0).abs().powf(k) + (sin / half.1).abs().powf(k)).powf(-1.0 / k);
            let rim = v(r * cos, 0.0, r * sin);
            let out = v(
                (cos / half.0).abs().powf(k - 1.0) * cos.signum() / half.0,
                0.0,
                (sin / half.1).abs().powf(k - 1.0) * sin.signum() / half.1,
            )
            .normalized();
            // Way along the cloth from inside of the rim to the floor and out on it.
            let fall = -floor;
            let long = 0.12 + fall + 0.34;
            let w = long * t - 0.12;
            let (reach, y) = if w < 0.0 {
                (w, 0.0)
            } else {
                // Round edge, a slope that leans outwards, and a sweep onto the floor.
                let lean = 0.42;
                let down = |w: f64| fall * (1.0 - (-(w / (0.62 * fall)).powf(1.6)).exp()) / 0.93;
                let y = down(w).min(fall - 0.012);
                (lean * w + 0.25 * (w - 0.8 * fall).max(0.0) + 0.3 * edge, -y)
            };
            // Corners have cloth to spare, which stands in deep folds; the sides hang in shallow ones.
            let corner = (2.0 * a).sin().abs().powf(3.0);
            let round = v(rim.x, 0.0, rim.z) * 2.2;
            let swing = noise(seed, round + v(0.0, 0.25 * t, 0.0), 2)
                + 0.5 * noise(seed + 1, round * 2.3 + v(0.0, 0.8 * t, 0.0), 2);
            let loose = (w.max(0.0) / fall).min(1.2);
            let folds =
                0.085 * (0.45 + corner) * loose * swing + 0.05 * corner * loose * (22.0 * a).sin();
            let sag = 0.010 * noise(seed + 2, v(rim.x, y, rim.z) * 7.0, 3);
            let puff = 0.008 * noise(seed + 3, v(rim.x + reach, y, rim.z) * 3.0, 2);
            s.v.push(rim + out * (reach + folds + sag) + v(0.0, y - 0.012 + puff, 0.0));
        }
    }
    for j in 0..m {
        for i in 0..n {
            let at = |i: usize, j: usize| (j * n + i % n) as u32;
            s.push(at(i, j), at(i + 1, j + 1), at(i, j + 1));
            s.push(at(i, j), at(i + 1, j), at(i + 1, j + 1));
        }
    }
    s
}

/// Sheet of paper or a magazine with a slight curl.
fn paper(size: (f64, f64), thick: f64, curl: f64, turn: f64, at: V, seed: u64) -> Surf {
    let n = 14;
    let h = |x: f64, z: f64| {
        let q = v(x, 0.0, z) * 4.0;
        curl * ((x / size.0 + 1.0).powi(3) / 8.0 + 0.5 * noise(seed, q, 2).abs())
    };
    let mut top = Surf::heights(size, (n, n), |x, z| h(x, z) + thick);
    let mut under = Surf::heights(size, (n, n), h);
    under.t.iter_mut().for_each(|t| t.swap(1, 2));
    // Edges between the two faces.
    let row = n as u32 + 1;
    let base = top.v.len() as u32;
    let mut rim: Vec<u32> = (0..=n as u32).collect();
    rim.extend((1..=n as u32).map(|j| j * row + row - 1));
    rim.extend((0..n as u32).rev().map(|i| n as u32 * row + i));
    rim.extend((0..n as u32).rev().map(|j| j * row));
    top.add(under);
    for e in rim.windows(2) {
        top.t.push([e[0], e[0] + base, e[1] + base]);
        top.t.push([e[0], e[1] + base, e[1]]);
    }
    let (s, c) = turn.sin_cos();
    top.map(|p| at + v(p.x * c - p.z * s, p.y, p.x * s + p.z * c));
    top
}

fn moved(mut s: Surf, turn: f64, tip: f64, at: V) -> Surf {
    let ((s1, c1), (s2, c2)) = (turn.sin_cos(), tip.sin_cos());
    s.map(|p| {
        let q = v(p.x, p.y * c2 - p.z * s2, p.y * s2 + p.z * c2);
        at + v(q.x * c1 + q.z * s1, q.y, q.z * c1 - q.x * s1)
    });
    s
}

fn living_room(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x40E3);
    // The top of the low table is the ground of the things on it.
    let floor = -0.40;
    let (lo, hi) = (v(-2.7, floor, -2.55), v(2.5, floor + 2.4, 3.0));
    let t = 0.2;
    let (xa, xb) = (-1.45, 1.35);
    let (ya, yb) = (floor + 0.06, floor + 2.05);
    let mut walls = Surf::default();
    for (a, b) in [
        (v(lo.x - t, lo.y, lo.z - t), v(xa, hi.y, lo.z)),
        (v(xb, lo.y, lo.z - t), v(hi.x + t, hi.y, lo.z)),
        (v(xa, yb, lo.z - t), v(xb, hi.y, lo.z)),
        (v(xa, lo.y, lo.z - t), v(xb, ya, lo.z)),
        (v(lo.x - t, lo.y, lo.z), v(lo.x, hi.y, hi.z + t)),
        (v(hi.x, lo.y, lo.z), v(hi.x + t, hi.y, hi.z + t)),
        (v(lo.x, lo.y, hi.z), v(hi.x, hi.y, hi.z + t)),
    ] {
        walls.add(Surf::cuboid(a, b));
    }
    let ceiling = Surf::cuboid(v(lo.x - t, hi.y, lo.z - t), v(hi.x + t, hi.y + t, hi.z + t));
    // Sliding window: frame, two sashes and their panes.
    let bar = |a: V, b: V| Surf::block(a, b, 0.004);
    let mut frame = Surf::default();
    let mid = 0.5 * (xa + xb);
    let mut panes = Vec::new();
    for (a, b, z) in [(xa, mid + 0.03, -0.10), (mid - 0.03, xb, -0.06)] {
        let z = lo.z + z;
        let (w, d) = (0.055, 0.016);
        for (p, q) in [
            (v(a, ya, z - d), v(a + w, yb, z + d)),
            (v(b - w, ya, z - d), v(b, yb, z + d)),
            (v(a + w, ya, z - d), v(b - w, ya + 0.08, z + d)),
            (v(a + w, yb - w, z - d), v(b - w, yb, z + d)),
        ] {
            frame.add(bar(p, q));
        }
        panes.push(Surf::grid(1, 1, false, |u, h| {
            v(
                a + w + (b - a - 2.0 * w) * u,
                ya + 0.08 + (yb - ya - 0.08 - w) * h,
                z,
            )
        }));
    }
    for (a, b) in [
        (v(xa - 0.05, ya - 0.03, lo.z), v(xb + 0.05, ya, lo.z + 0.03)),
        (v(xa - 0.06, yb, lo.z), v(xb + 0.06, yb + 0.06, lo.z + 0.02)),
        (v(xa - 0.06, ya, lo.z), v(xa, yb, lo.z + 0.02)),
        (v(xb, ya, lo.z), v(xb + 0.06, yb, lo.z + 0.02)),
    ] {
        frame.add(bar(a, b));
    }
    for (a, b) in [
        (
            v(lo.x, floor, lo.z),
            v(xa - 0.06, floor + 0.07, lo.z + 0.012),
        ),
        (
            v(xb + 0.06, floor, lo.z),
            v(hi.x, floor + 0.07, lo.z + 0.012),
        ),
        (v(lo.x, floor, lo.z), v(lo.x + 0.012, floor + 0.07, hi.z)),
        (v(hi.x - 0.012, floor, lo.z), v(hi.x, floor + 0.07, hi.z)),
    ] {
        frame.add(bar(a, b));
    }
    let glass = crate::library::clear("N-BK7")?;
    let pane = || {
        let g = glass.clone();
        bare(vec![layer(
            move |l| g.refractive_index(l).unwrap_or(f64::NAN),
            ScalarField::Uniform(3e-3),
        )])
    };
    let (fm, fc) = boards(
        &rng,
        1,
        ([lo.x, lo.z], [hi.x, hi.z]),
        floor,
        (0.09, 1.8, 0.02),
    )?;
    let mut parts: Vec<Primitive> = vec![
        walls.with(stuff::plaster([0.60, 0.59, 0.57], 171)?)?,
        ceiling.with(stuff::plaster([0.80, 0.79, 0.77], 172)?)?,
        frame.with(stuff::glaze([0.78, 0.78, 0.76], 0.18, 173)?)?,
        herd(fm, fc, stuff::oak(0.6, 174)?),
    ];
    for p in panes {
        parts.push(p.with(pane())?);
    }
    // Curtains: sheer ones that leave a gap which widens towards the hem, and heavy ones pushed aside.
    let rail = floor + 2.18;
    let gap = cx.get("gap");
    let mut veil = Surf::default();
    for (k, top, hem) in [
        (0, (xa - 0.12, mid - 0.01), (xa - 0.10, mid - 0.55 * gap)),
        (1, (mid + 0.01, xb + 0.12), (mid + 0.45 * gap, xb + 0.10)),
    ] {
        veil.add(curtain(
            &Hanging {
                top,
                hem,
                y: (rail, floor + 0.02),
                fullness: 1.9,
                pleat: 0.13,
                z: lo.z + 0.10,
            },
            seed * 31 + k,
        ));
    }
    let mut heavy = Surf::default();
    for (k, top, hem) in [
        (7, (xa - 0.42, xa + 0.02), (xa - 0.40, xa - 0.04)),
        (8, (xb - 0.02, xb + 0.42), (xb + 0.05, xb + 0.40)),
    ] {
        heavy.add(curtain(
            &Hanging {
                top,
                hem,
                y: (rail, floor + 0.015),
                fullness: 2.6,
                pleat: 0.17,
                z: lo.z + 0.20,
            },
            seed * 37 + k,
        ));
    }
    let open = cx.get("open") * 1e-2;
    parts.push(veil.round(stuff::sheer([0.93, 0.93, 0.91], open, 175)?)?);
    parts.push(heavy.round(stuff::upholstery([0.060, 0.072, 0.105], 176)?)?);
    let mut pelmet = bar(
        v(xa - 0.46, rail - 0.01, lo.z),
        v(xb + 0.46, rail + 0.045, lo.z + 0.27),
    );
    pelmet.add(bar(
        v(xa - 0.46, rail - 0.06, lo.z + 0.25),
        v(xb + 0.46, rail + 0.045, lo.z + 0.27),
    ));
    parts.push(pelmet.with(stuff::glaze([0.70, 0.69, 0.66], 0.3, 177)?)?);
    // Low table with a quilt under its top.
    parts.push(
        quilt((0.56, 0.42), floor, seed + 50).round(stuff::fleece([0.62, 0.60, 0.54], 178)?)?,
    );
    let top = Surf::block(v(-0.60, -0.024, -0.45), v(0.60, 0.0, 0.45), 0.006);
    parts.push(top.with(stuff::walnut(0.85, 179)?)?);
    // Rug.
    let mut rug = Surf::heights((1.45, 1.15), (120, 100), |x, z| {
        let e = ((1.45 - x.abs()).min(1.15 - z.abs()) / 0.02).clamp(0.0, 1.0);
        0.014 * e.sqrt() + 0.003 * noise(seed + 9, v(x, 0.0, z) * 4.0, 2)
    });
    rug.map(|p| p + v(0.0, floor, 0.1));
    parts.push(rug.round(stuff::fleece([0.36, 0.35, 0.33], 180)?)?);
    // Sofa along the right wall.
    let dark = stuff::velvet([0.115, 0.120, 0.135], 181)?;
    let mut sofa = Surf::default();
    for (k, c, h, p) in [
        (0, v(1.93, floor + 0.20, -0.35), v(0.46, 0.13, 0.98), 9.0),
        (1, v(1.84, floor + 0.38, -0.80), v(0.40, 0.085, 0.47), 6.0),
        (2, v(1.84, floor + 0.38, 0.12), v(0.40, 0.085, 0.45), 6.0),
        (3, v(2.26, floor + 0.60, -0.80), v(0.15, 0.27, 0.46), 5.0),
        (4, v(2.26, floor + 0.60, 0.12), v(0.15, 0.27, 0.46), 5.0),
        (5, v(1.90, floor + 0.36, -1.40), v(0.45, 0.26, 0.12), 5.0),
        (6, v(1.90, floor + 0.36, 0.70), v(0.45, 0.26, 0.12), 5.0),
    ] {
        sofa.add(stuffed(c, h, p, 0.011, seed + 60 + 5 * k));
    }
    parts.push(sofa.round(dark)?);
    let rest = moved(
        pillow(0.23, 0.085, seed + 90),
        -0.75,
        1.12,
        v(1.86, floor + 0.665, -1.0),
    );
    parts.push(rest.round(stuff::upholstery([0.74, 0.72, 0.66], 182)?)?);
    // Television on a low board at the left.
    let mut board = Surf::default();
    let (bx, bz) = ((-2.66, -1.42), (-2.42, -2.02));
    board.add(bar(
        v(bx.0, floor + 0.40, bz.0),
        v(bx.1, floor + 0.425, bz.1),
    ));
    board.add(bar(
        v(bx.0, floor + 0.12, bz.0),
        v(bx.1, floor + 0.14, bz.1),
    ));
    for x in [bx.0, bx.1 - 0.02] {
        board.add(bar(
            v(x, floor + 0.14, bz.0),
            v(x + 0.02, floor + 0.40, bz.1),
        ));
    }
    for k in 0..2 {
        let a = bx.0 + 0.024 + 0.606 * f64::from(k);
        board.add(bar(
            v(a, floor + 0.144, bz.1 - 0.022),
            v(a + 0.602, floor + 0.396, bz.1 - 0.004),
        ));
        for z in [bz.0 + 0.05, bz.1 - 0.08] {
            let x = if k == 0 { bx.0 + 0.05 } else { bx.1 - 0.08 };
            board.add(bar(v(x, floor, z), v(x + 0.03, floor + 0.12, z + 0.03)));
        }
    }
    parts.push(board.with(stuff::walnut(0.5, 183)?)?);
    let (sx, sy) = ((-2.62, -1.52), (floor + 0.475, floor + 1.09));
    let mut set = Surf::block(v(sx.0, sy.0, -2.26), v(sx.1, sy.1, -2.215), 0.004);
    set.add(Surf::block(
        v(-2.3, floor + 0.425, -2.33),
        v(-1.85, floor + 0.437, -2.12),
        0.003,
    ));
    set.add(Surf::block(
        v(-2.12, floor + 0.43, -2.25),
        v(-2.02, floor + 0.50, -2.225),
        0.003,
    ));
    parts.push(set.with(stuff::glaze([0.018, 0.018, 0.02], 0.35, 184)?)?);
    let screen = Surf::block(
        v(sx.0 + 0.008, sy.0 + 0.014, -2.2155),
        v(sx.1 - 0.008, sy.1 - 0.008, -2.2135),
        0.0005,
    );
    parts.push(screen.with(stuff::glaze([0.008, 0.008, 0.009], 0.10, 185)?)?);
    // Bin.
    let mut bin = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.105, 0.0),
            (0.135, 0.31),
            (0.130, 0.31),
            (0.100, 0.006),
            (0.0, 0.006),
        ],
        72,
    );
    bin.map(|p| p + v(-1.23, floor, -1.95));
    parts.push(bin.round(stuff::glaze([0.46, 0.36, 0.34], 0.45, 186)?)?);
    // Notes on the wall at the right of the window.
    let mut notes = [Surf::default(), Surf::default()];
    for i in 0..7u32 {
        let u = |k| rng.uniform_f64(i, 33, k);
        let size = if u(0) > 0.5 {
            (0.074, 0.105)
        } else {
            (0.105, 0.074)
        };
        let sheet = paper(
            size,
            3e-4,
            0.014 * u(1),
            0.0,
            v(0.0, 0.0, 0.0),
            40 + u64::from(i),
        );
        let tilt = 0.16 * (u(2) - 0.5);
        let at = v(
            1.98 + 0.34 * (u(3) - 0.35),
            floor + 1.30 + 0.42 * (u(4) - 0.5),
            lo.z + 0.004 + 0.0025 * f64::from(i),
        );
        let (s, c) = tilt.sin_cos();
        let mut sheet = sheet;
        sheet.map(|p| at + v(p.x * c + p.z * s, p.x * s - p.z * c, p.y));
        notes[(i % 3 == 0) as usize].add(sheet);
    }
    let [white, cream] = notes;
    parts.push(white.round(stuff::leaf_of_paper([0.80, 0.80, 0.78], 187)?)?);
    parts.push(cream.round(stuff::leaf_of_paper([0.78, 0.72, 0.56], 188)?)?);
    if cx.get("clutter") > 0.5 {
        parts.extend(clutter(&rng, seed)?);
    }
    // Outside: a yard and the house across it.
    let ground = floor - 0.45;
    let far = -9.5;
    parts.push(around(0.02, ground, 3000.0).with(stuff::concrete(189)?)?);
    let mut house = Surf::cuboid(v(-7.0, ground, far - 6.0), v(-0.35, ground + 5.6, far));
    house.add(Surf::cuboid(
        v(-7.3, ground + 5.6, far - 6.3),
        v(-0.05, ground + 5.75, far + 0.35),
    ));
    parts.push(house.with(stuff::plaster([0.20, 0.23, 0.26], 190)?)?);
    let mut trim = Surf::default();
    for (x, y, w, h) in [
        (-1.9, 1.0, 0.8, 1.1),
        (-4.6, 1.0, 1.6, 1.1),
        (-3.2, 3.7, 1.2, 1.0),
    ] {
        trim.add(bar(
            v(x, ground + y, far),
            v(x + w, ground + y + h, far + 0.05),
        ));
    }
    parts.push(trim.with(stuff::glaze([0.62, 0.63, 0.64], 0.1, 191)?)?);
    let mut fence = Surf::default();
    for i in 0..70 {
        let x = -8.0 + 0.25 * f64::from(i);
        fence.add(bar(v(x, ground, -6.02), v(x + 0.22, ground + 1.15, -6.0)));
    }
    parts.push(fence.with(stuff::pine(0.0, 192)?)?);
    Ok(Parts {
        primitives: parts,
        portals: vec![Portal::new(
            v(xa, ya, lo.z - 0.5 * t),
            v(xb - xa, 0.0, 0.0),
            v(0.0, yb - ya, 0.0),
        )],
        ..Parts::default()
    })
}

/// Magazines, papers, a mug, a remote control, pens and a soft toy, where hands have left them.
fn clutter(rng: &Rng, seed: u64) -> Result<Vec<Primitive>, String> {
    let mut parts = Vec::new();
    let mut piles: Vec<Surf> = vec![Surf::default(); 4];
    let mut high = 0.0;
    for (i, (x, z, turn, w, d, thick)) in [
        (-0.17, -0.24, 0.12, 0.105, 0.148, 0.004),
        (-0.15, -0.25, -0.10, 0.105, 0.148, 0.006),
        (-0.34, -0.20, 0.55, 0.074, 0.105, 0.0006),
        (0.02, -0.10, 1.45, 0.092, 0.128, 0.014),
        (-0.36, -0.05, -0.35, 0.105, 0.148, 0.0004),
        (0.13, -0.30, 0.80, 0.074, 0.105, 0.003),
        (0.27, -0.27, 0.15, 0.105, 0.148, 0.0004),
    ]
    .into_iter()
    .enumerate()
    {
        let y = 0.0006 + 0.0035 * i as f64;
        high = y + thick;
        let curl = if thick < 0.002 { 0.016 } else { 0.004 };
        piles[i % 4].add(paper(
            (w, d),
            thick,
            curl,
            turn,
            v(x, y, z),
            seed + 200 + i as u64,
        ));
    }
    let tones = [
        [0.76, 0.76, 0.74],
        [0.16, 0.30, 0.36],
        [0.70, 0.66, 0.55],
        [0.52, 0.13, 0.13],
    ];
    for (k, (pile, tone)) in piles.into_iter().zip(tones).enumerate() {
        parts.push(pile.round(stuff::leaf_of_paper(tone, 210 + k as u32)?)?);
    }
    // Mug with a handle.
    let mut mug = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.030, 0.0),
            (0.036, 0.004),
            (0.040, 0.02),
            (0.041, 0.084),
            (0.0395, 0.086),
            (0.038, 0.084),
            (0.037, 0.02),
            (0.030, 0.006),
            (0.0, 0.006),
        ],
        72,
    );
    let ear: Vec<V> = (0..=24)
        .map(|i| {
            let a = PI * (f64::from(i) / 24.0 - 0.5);
            v(0.039 + 0.026 * a.cos(), 0.045 + 0.027 * a.sin(), 0.0)
        })
        .collect();
    mug.add(Surf::tube(&ear, 14, |_| 0.0048));
    parts.push(
        moved(mug, 0.7, 0.0, v(0.37, 0.0, -0.10)).round(stuff::glaze(
            [0.72, 0.72, 0.69],
            0.06,
            214,
        )?)?,
    );
    // Remote control and pens.
    let remote = moved(
        Surf::block(v(-0.022, 0.0, -0.085), v(0.022, 0.017, 0.085), 0.005),
        1.05,
        0.0,
        v(-0.42, high, -0.27),
    );
    parts.push(remote.with(stuff::glaze([0.02, 0.02, 0.022], 0.35, 215)?)?);
    let mut pens = Surf::default();
    for i in 0..3u32 {
        let u = |k| rng.uniform_f64(i, 44, k);
        let (s, c) = (PI * u(0)).sin_cos();
        let at = v(0.18 + 0.12 * u(1), 0.0042, 0.02 + 0.10 * u(2));
        pens.add(Surf::tube(
            &[
                at - v(c, 0.0, s) * 0.070,
                at,
                at + v(c, 0.0, s) * 0.058,
                at + v(c, 0.0, s) * 0.070,
            ],
            16,
            |k| if k == 3 { 0.0008 } else { 0.0041 },
        ));
    }
    parts.push(pens.with(stuff::glaze([0.10, 0.16, 0.34], 0.12, 216)?)?);
    // Soft toy: a sitting bear.
    let mut bear = Surf::default();
    for (k, c, h) in [
        (0, v(0.0, 0.062, 0.0), v(0.052, 0.062, 0.046)),
        (1, v(0.0, 0.150, 0.008), v(0.044, 0.041, 0.041)),
        (2, v(0.0, 0.142, 0.048), v(0.018, 0.014, 0.014)),
        (3, v(-0.034, 0.186, 0.004), v(0.015, 0.016, 0.009)),
        (4, v(0.034, 0.186, 0.004), v(0.015, 0.016, 0.009)),
        (5, v(-0.040, 0.020, 0.055), v(0.020, 0.020, 0.042)),
        (6, v(0.040, 0.020, 0.055), v(0.020, 0.020, 0.042)),
        (7, v(-0.056, 0.078, 0.022), v(0.016, 0.036, 0.017)),
        (8, v(0.056, 0.078, 0.022), v(0.016, 0.036, 0.017)),
    ] {
        bear.add(stuffed(c, h, 2.2, 0.0018, seed + 300 + 5 * k));
    }
    parts.push(
        moved(bear, 0.35, 0.0, v(0.02, high, -0.22))
            .round(stuff::fleece([0.50, 0.36, 0.22], 217)?)?,
    );
    let mut eyes = Surf::default();
    for x in [-0.016, 0.016, 0.0] {
        let y = if x == 0.0 { 0.148 } else { 0.160 };
        let z = if x == 0.0 { 0.061 } else { 0.047 };
        eyes.add(stuffed(v(x, y, z), v(0.0042, 0.0042, 0.0032), 2.0, 0.0, 1));
    }
    parts.push(
        moved(eyes, 0.35, 0.0, v(0.02, high, -0.22)).round(stuff::glaze(
            [0.01, 0.01, 0.01],
            0.05,
            218,
        )?)?,
    );
    // Spoon.
    let spoon = Surf::tube(
        &[
            v(0.40, 0.004, 0.05),
            v(0.46, 0.006, 0.08),
            v(0.50, 0.004, 0.10),
        ],
        14,
        |k| if k == 2 { 0.009 } else { 0.0025 },
    );
    parts.push(spoon.round(metal("Cr", 0.08)?)?);
    Ok(parts)
}

pub(crate) static ENTRIES: &[Phenomenon] = &[Phenomenon {
    id: "living_room",
    label: "レースのカーテン越しに日の入る居間",
    group: Group::Place,
    terms: &["PH-04-063", "PH-08-007", "PH-08-011", "PH-08-085"],
    about: "レースは織り目を抜ける光と、繊維で広がる光に分ける。カーテンのひだは下ほど幅が広がる。毛布・ソファ・ぬいぐるみは毛羽の光り方を計算する。低い机の上面が高さ 0。布の形は式で決めたもので、力の釣り合いは解かない",
    inputs: &[
        input("open", "レースの織り目のすき間", "%", 24.0, 0.0, 90.0),
        input("gap", "カーテンの合わせ目のすき間", "m", 0.22, 0.0, 1.5),
        input("clutter", "机の上の物（0 か 1）", "1", 1.0, 0.0, 1.0),
        input("seed", "配置の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: None,
    view: View::new(
        [-0.16, 0.33, 1.72],
        [0.05, 0.17, -0.6],
        52.0,
        Light::Bare(34.0, -68.0),
    ),
    build: living_room,
}];

#[cfg(test)]
mod tests {
    use super::*;

    /// The rail holds as much cloth as was asked for, and folds get wider towards the hem.
    #[test]
    fn a_curtain_has_its_cloth_and_its_folds() {
        assert!((j0(heading(2.0)) - 0.5).abs() < 1e-9);
        let h = Hanging {
            top: (0.0, 1.4),
            hem: (0.0, 1.4),
            y: (2.0, 0.0),
            fullness: 1.9,
            pleat: 0.13,
            z: 0.0,
        };
        let s = curtain(&h, 3);
        let cols = s.v.iter().take_while(|p| p.y > 1.999).count();
        let row = |j: usize| &s.v[j * cols..(j + 1) * cols];
        let long: f64 = row(0).windows(2).map(|w| (w[1] - w[0]).norm()).sum();
        assert!((long / 1.4 - 1.9).abs() < 0.35, "{long}");
        // Crossings of the middle line count the folds.
        let folds = |r: &[V]| {
            let mean = r.iter().map(|p| p.z).sum::<f64>() / r.len() as f64;
            r.windows(2)
                .filter(|w| (w[0].z - mean) * (w[1].z - mean) < 0.0)
                .count()
        };
        let (top, hem) = (folds(row(0)), folds(row(70)));
        assert!(hem < top, "{top} {hem}");
    }
}
