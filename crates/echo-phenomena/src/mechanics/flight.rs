//! Things that fly or glide: pucks that collide on an air table.

use echo_core::units::{Mass, Velocity};
use echo_mech::kinematics::impulse::collide_1d;

use super::text;
use crate::shapes::{Surf, V, v};
use crate::surfaces::{coat, matte};
use crate::{Cx, Parts, rgb};

/// Positions of two pucks on a level table without friction at `time`. The first, of the mass
/// `ma`, starts at `pa` with the velocity `va`; the second rests at `pb`. They meet with the
/// restitution `e` along the line of their centres; across it nothing changes.
pub(super) fn pucks(
    (ma, ra, pa, va): (f64, f64, V, V),
    (mb, rb, pb): (f64, f64, V),
    e: f64,
    time: f64,
) -> Result<(V, V), String> {
    // First touch: `|pa + va t − pb| = ra + rb`.
    let d = pa - pb;
    let (a, b, c) = (va.dot(va), 2.0 * d.dot(va), d.dot(d) - (ra + rb).powi(2));
    let disc = b * b - 4.0 * a * c;
    let hit = (disc > 0.0)
        .then(|| (-b - disc.sqrt()) / (2.0 * a))
        .filter(|t| *t > 0.0);
    match hit {
        Some(t) if t < time => {
            let (qa, qb) = (pa + va * t, pb);
            let n = (qb - qa).normalized();
            let along = collide_1d(
                Mass::new(ma),
                Mass::new(mb),
                Velocity::new(va.dot(n)),
                Velocity::new(0.0),
                e,
            )
            .map_err(text)?;
            let across = va - n * va.dot(n);
            let ua = across + n * along.velocity_a.value();
            let ub = n * along.velocity_b.value();
            Ok((qa + ua * (time - t), qb + ub * (time - t)))
        }
        _ => Ok((pa + va * time, pb)),
    }
}

pub(super) fn ballistic_trail(cx: &Cx) -> Result<Parts, String> {
    // Pucks of 70 mm: the light one weighs 60 g.
    let r = 0.035;
    let (ma, mb) = (cx.get("ratio") * 0.06, 0.06);
    let speed = cx.get("speed");
    let e = cx.get("restitution");
    let every = cx.get("flash") * 1e-3;
    let (half_x, half_z) = (0.55, 0.38);
    let pa = v(-0.45, 0.0, 0.0);
    let pb = v(-0.05, 0.0, -cx.get("offset") * 1e-3);
    let va = v(speed, 0.0, 0.0);
    let (mut a, mut b) = (Surf::default(), Surf::default());
    let (mut dots, mut t) = (Surf::default(), 0.0);
    let puck = |c: V, s: &mut Surf, dots: &mut Surf| {
        let mut p = Surf::lathe(
            &[
                (0.0, 0.0012),
                (r - 0.002, 0.0012),
                (r, 0.003),
                (r, 0.009),
                (r - 0.002, 0.011),
                (0.0, 0.011),
            ],
            64,
        );
        p.map(|q| q + c);
        s.add(p);
        let mut d = Surf::lathe(&[(0.0, 0.0112), (0.004, 0.0112), (0.0, 0.0113)], 24);
        d.map(|q| q + c);
        dots.add(d);
    };
    let inside = |p: V| p.x.abs() < half_x - r && p.z.abs() < half_z - r;
    while t <= cx.time + 1e-9 {
        let (qa, qb) = pucks((ma, r, pa, va), (mb, r, pb), e, t)?;
        if inside(qa) {
            puck(qa, &mut a, &mut dots);
        }
        if inside(qb) {
            puck(qb, &mut b, &mut dots);
        }
        t += every;
    }
    // Air table: a dark plate with holes every 25 mm (the holes are drawn as darker dots).
    let table = Surf::block(
        v(-half_x - 0.03, -0.03, -half_z - 0.03),
        v(half_x + 0.03, 0.0, half_z + 0.03),
        0.003,
    );
    let mut rim = Surf::default();
    for (lo, hi) in [
        (
            v(-half_x - 0.03, 0.0, -half_z - 0.03),
            v(half_x + 0.03, 0.02, -half_z),
        ),
        (
            v(-half_x - 0.03, 0.0, half_z),
            v(half_x + 0.03, 0.02, half_z + 0.03),
        ),
        (v(-half_x - 0.03, 0.0, -half_z), v(-half_x, 0.02, half_z)),
        (v(half_x, 0.0, -half_z), v(half_x + 0.03, 0.02, half_z)),
    ] {
        rim.add(Surf::block(lo, hi, 0.002));
    }
    let mut holes = Surf::default();
    let pitch = 0.025;
    let (nx, nz) = ((half_x / pitch) as i32, (half_z / pitch) as i32);
    for i in -nx..=nx {
        for k in -nz..=nz {
            let c = v(f64::from(i) * pitch, 0.0002, f64::from(k) * pitch);
            let mut h = Surf::lathe(&[(0.0, 0.0), (0.0008, 0.0), (0.0, 0.0001)], 8);
            h.map(|q| q + c);
            holes.add(h);
        }
    }
    Ok(vec![
        table.with(coat(
            rgb::reflectance([0.12, 0.13, 0.14]),
            "N-BK7",
            Vec::new(),
            0.25,
        )?)?,
        rim.with(matte([0.35, 0.36, 0.37]))?,
        holes.with(matte([0.0, 0.0, 0.0]))?,
        a.round(coat(
            rgb::reflectance([0.55, 0.06, 0.03]),
            "N-BK7",
            Vec::new(),
            0.1,
        )?)?,
        b.round(coat(
            rgb::reflectance([0.04, 0.16, 0.45]),
            "N-BK7",
            Vec::new(),
            0.1,
        )?)?,
        dots.with(matte([0.85, 0.85, 0.82]))?,
    ]
    .into())
}

/// Air at 20 °C, kg/m³.
pub(super) const AIR: f64 = 1.204;

/// Flight of a table-tennis ball (2.7 g, 40 mm, ITTF rules) launched at `speed` m/s and `angle` with
/// topspin `spin` rad/s: points `(x, y)` every `every` s until it falls to `floor`.
///
/// Drag `½ρC_D A v²` with `C_D` 0.5, lift `½ρC_L A v²` across the path with `C_L = 1/(2 + 1/S)`,
/// `S = rω/v` (Sawicki, Hubbard and Stronge 2003, fitted for baseballs; unverified for table-tennis
/// balls). The spin is taken as constant over the flight.
pub(crate) fn spun_flight(
    g: f64,
    (speed, angle, spin): (f64, f64, f64),
    start: (f64, f64),
    every: f64,
    floor: f64,
) -> Vec<(f64, f64)> {
    let (m, r) = (2.7e-3, 0.02);
    let area = std::f64::consts::PI * r * r;
    let accel = |u: f64, w: f64| -> (f64, f64) {
        let s = u.hypot(w);
        let q = 0.5 * AIR * area * s / m;
        let lift = if spin == 0.0 {
            0.0
        } else {
            1.0 / (2.0 + s / (r * spin.abs())) * spin.signum()
        };
        // Topspin pushes down across the path (the path turns clockwise seen from +z).
        (-q * (0.5 * u - lift * w), -g - q * (0.5 * w + lift * u))
    };
    let (mut x, mut y) = start;
    let (mut u, mut w) = (speed * angle.cos(), speed * angle.sin());
    let dt = 1e-4;
    let per = (every / dt).round().max(1.0) as usize;
    let mut out = vec![(x, y)];
    let mut i = 0usize;
    while y > floor && out.len() < 400 {
        let (ax, ay) = accel(u, w);
        let (hx, hy) = (u + 0.5 * dt * ax, w + 0.5 * dt * ay);
        let (bx, by) = accel(hx, hy);
        x += dt * hx;
        y += dt * hy;
        u += dt * bx;
        w += dt * by;
        i += 1;
        if i % per == 0 && y > floor {
            out.push((x, y));
        }
    }
    out
}

pub(super) fn curve_ball(cx: &Cx) -> Result<Parts, String> {
    let g = super::gravity(cx)?;
    let speed = cx.get("speed");
    let angle = cx.get("angle").to_radians();
    let spin = 2.0 * std::f64::consts::PI * cx.get("spin");
    let every = 1.0 / cx.get("flash");
    // Table of 2.74 × 1.525 m with its top at 0.76 m; net 15.25 cm high (ITTF).
    let (long, wide, top) = (2.74, 1.525, 0.76);
    let r = 0.02;
    let start = (-0.5 * long - 0.25, top + 0.3);
    let mut parts = Vec::new();
    let mut balls = [Surf::default(), Surf::default()];
    for (k, w) in [0.0, spin].into_iter().enumerate() {
        let path = spun_flight(g, (speed, angle, w), start, every, top + r);
        let lane = if k == 0 { -0.25 } else { 0.25 };
        let shown = (cx.time / every).floor() as usize + 1;
        for &(x, y) in path.iter().take(shown) {
            if x > 0.5 * long + 0.6 {
                break;
            }
            let mut b = Surf::lathe(
                &(0..=16)
                    .map(|i| {
                        let a = std::f64::consts::PI * (f64::from(i) / 16.0 - 0.5);
                        (r * a.cos(), r * a.sin())
                    })
                    .collect::<Vec<_>>(),
                24,
            );
            b.map(|p| p + v(x, y, lane));
            balls[k].add(b);
        }
    }
    let blue = coat(
        rgb::reflectance([0.03, 0.09, 0.24]),
        "N-BK7",
        Vec::new(),
        0.3,
    )?;
    let board = Surf::block(
        v(-0.5 * long, top - 0.025, -0.5 * wide),
        v(0.5 * long, top, 0.5 * wide),
        0.002,
    );
    let mut lines = Surf::default();
    let y = top + 0.0002;
    for (lo, hi) in [
        (
            v(-0.5 * long, y, -0.5 * wide),
            v(0.5 * long, y + 1e-4, -0.5 * wide + 0.02),
        ),
        (
            v(-0.5 * long, y, 0.5 * wide - 0.02),
            v(0.5 * long, y + 1e-4, 0.5 * wide),
        ),
        (
            v(-0.5 * long, y, -0.5 * wide),
            v(-0.5 * long + 0.02, y + 1e-4, 0.5 * wide),
        ),
        (
            v(0.5 * long - 0.02, y, -0.5 * wide),
            v(0.5 * long, y + 1e-4, 0.5 * wide),
        ),
        (v(-0.5 * long, y, -0.0015), v(0.5 * long, y + 1e-4, 0.0015)),
    ] {
        lines.add(Surf::cuboid(lo, hi));
    }
    let net = Surf::block(
        v(-0.002, top, -0.5 * wide - 0.15),
        v(0.002, top + 0.1525, 0.5 * wide + 0.15),
        0.0005,
    );
    let mut legs = Surf::default();
    for x in [-0.5 * long + 0.3, 0.5 * long - 0.3] {
        for z in [-0.5 * wide + 0.15, 0.5 * wide - 0.15] {
            legs.add(Surf::block(
                v(x - 0.025, 0.0, z - 0.025),
                v(x + 0.025, top - 0.025, z + 0.025),
                0.003,
            ));
        }
    }
    parts.push(board.with(blue)?);
    parts.push(lines.with(matte([0.8, 0.8, 0.78]))?);
    parts.push(net.with(matte([0.03, 0.03, 0.035]))?);
    parts.push(legs.with(matte([0.05, 0.05, 0.05]))?);
    // Orange for the ball without spin, white for the spun one.
    let orange = coat(
        rgb::reflectance([0.75, 0.25, 0.02]),
        "N-BK7",
        Vec::new(),
        0.2,
    )?;
    let white = coat(
        rgb::reflectance([0.8, 0.79, 0.74]),
        "N-BK7",
        Vec::new(),
        0.2,
    )?;
    let [plain, spun] = balls;
    parts.push(plain.round(orange)?);
    parts.push(spun.round(white)?);
    Ok(parts.into())
}
