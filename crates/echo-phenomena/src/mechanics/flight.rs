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
