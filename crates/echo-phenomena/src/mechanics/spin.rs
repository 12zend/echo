//! Turning things: water in a turning glass, a top, wheels down a ramp.

use std::f64::consts::PI;

use echo_core::units::Length;

use super::gravity;
use crate::shapes::{Surf, V, v};
use crate::surfaces::{clear, matte, metal, with_medium};
use crate::{Cx, Parts, stuff};

/// Height of the water surface over the bottom at the radius `r` in a glass of the radius `big`
/// filled to `fill` that turns at `omega`: the paraboloid `z₀ + ω² r²/(2g)` that keeps the volume.
/// Where the middle would reach the bottom, the bottom is dry and the surface is cut off there.
pub(super) fn bucket_surface(g: f64, big: f64, fill: f64, omega: f64, r: f64) -> f64 {
    let c = omega * omega / (2.0 * g);
    // Volume `π R² fill` = `π R² z₀ + π c R⁴ / 2`.
    let z0 = fill - 0.5 * c * big * big;
    if z0 >= 0.0 {
        return z0 + c * r * r;
    }
    // Dry middle of the radius `d`: `fill R² = c (R² − d²)² / 2`.
    let d2 = big * big - (2.0 * fill * big * big / c).sqrt();
    (c * (r * r - d2)).max(0.0)
}

pub(super) fn rotating_bucket(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let omega = 2.0 * PI * cx.get("turns") / 60.0;
    let (big, wall, tall) = (0.045, 0.0025, 0.16);
    let fill = cx.get("fill") * 1e-2;
    let floor = 0.032 + 0.006;
    let mut outline = vec![(0.0, floor + 1e-4), (big - 2e-4, floor + 1e-4)];
    for i in (0..=60).rev() {
        let r = (big - 2e-4) * f64::from(i) / 60.0;
        let h = bucket_surface(g, big, fill, omega, r).max(1e-4);
        outline.push((r, floor + h.min(tall - 0.004)));
    }
    let water = Surf::lathe(&outline, 120);
    let glass = Surf::lathe(
        &[
            (0.0, 0.032),
            (big + wall, 0.032),
            (big + wall, floor + tall),
            (big + 0.5 * wall, floor + tall + 0.5 * wall),
            (big, floor + tall),
            (big, floor),
            (0.0, floor),
        ],
        120,
    );
    // Platter of a turntable: an aluminium disc with a rubber mat on a dark box.
    let platter = Surf::lathe(
        &[(0.0, 0.026), (0.12, 0.026), (0.12, 0.032), (0.0, 0.032)],
        120,
    );
    let box_ = Surf::block(v(-0.16, 0.0, -0.15), v(0.16, 0.026, 0.15), 0.004);
    // Water with a few drops of blue food dye: red is absorbed.
    let dye = |l: Length| {
        let nm = l.value() * 1e9;
        60.0 * (-((nm - 630.0) / 45.0).powi(2)).exp()
    };
    Ok(vec![
        water.with(with_medium("water", dye, |_| 0.0, 0.0)?)?,
        glass.with(clear("N-BK7")?)?,
        platter.with(matte([0.03, 0.03, 0.03]))?,
        Surf::lathe(
            &[(0.0, 0.024), (0.122, 0.024), (0.122, 0.026), (0.0, 0.026)],
            120,
        )
        .with(metal("Al", 0.15)?)?,
        box_.with(stuff::walnut(0.7, 43)?)?,
    ]
    .into())
}

/// Outline `(r, y)` of a wooden top from the tip up.
pub(super) const TOP: [(f64, f64); 12] = [
    (0.0, 0.0),
    (0.0012, 0.0015),
    (0.0035, 0.006),
    (0.012, 0.012),
    (0.024, 0.019),
    (0.031, 0.025),
    (0.0325, 0.029),
    (0.03, 0.033),
    (0.012, 0.037),
    (0.0045, 0.039),
    (0.0045, 0.068),
    (0.0, 0.07),
];

/// Tilt at which the widest part of [`TOP`] touches the table.
pub(super) fn lie() -> f64 {
    TOP.iter()
        .skip(1)
        .map(|&(r, y)| (y / r).atan())
        .fold(f64::INFINITY, f64::min)
}

/// Mass (kg), distance from the tip to the centre of mass (m), moments of inertia about the axis
/// and across it through the tip (kg m²) of a solid of revolution of the density `rho`.
pub(super) fn turned_inertia(outline: &[(f64, f64)], rho: f64) -> [f64; 4] {
    let (mut m, mut first, mut axial, mut across) = (0.0, 0.0, 0.0, 0.0);
    for w in outline.windows(2) {
        let n = 200;
        for i in 0..n {
            let k = (f64::from(i) + 0.5) / f64::from(n);
            let r = w[0].0 + (w[1].0 - w[0].0) * k;
            let y = w[0].1 + (w[1].1 - w[0].1) * k;
            let dm = rho * PI * r * r * (w[1].1 - w[0].1) / f64::from(n);
            m += dm;
            first += dm * y;
            axial += 0.5 * dm * r * r;
            across += dm * (0.25 * r * r + y * y);
        }
    }
    [m, first / m, axial, across]
}

/// Heavy symmetric top on a fixed tip: axis `u`, angular momentum `l` and the angle turned about the
/// axis after `time`. `y` is up. Beyond the tilt `lie` the rim touches the table and the top lies
/// there.
pub(super) fn top_motion(
    g: f64,
    [m, arm, axial, across]: [f64; 4],
    spin: f64,
    tilt: f64,
    lie: f64,
    time: f64,
) -> ([f64; 3], [f64; 3], f64) {
    let load = m * g * arm;
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // The axis turns with the part of the momentum across it; the weight at the centre twists the
    // momentum by `l u × (−m g ŷ)`.
    let rate = |y: [f64; 6]| -> [f64; 6] {
        let u = [y[0], y[1], y[2]];
        let du = cross([y[3] / across, y[4] / across, y[5] / across], u);
        let dl = cross(u, [0.0, -load, 0.0]);
        [du[0], du[1], du[2], dl[0], dl[1], dl[2]]
    };
    let u0 = [tilt.sin(), tilt.cos(), 0.0];
    let mut y = [u0[0], u0[1], u0[2], 0.0, 0.0, 0.0];
    (3..6).for_each(|k| y[k] = y[k - 3] * axial * spin);
    let dt = 2e-5;
    let steps = (time / dt).round() as usize;
    let add = |a: [f64; 6], b: [f64; 6], h: f64| std::array::from_fn(|k| a[k] + h * b[k]);
    for _ in 0..steps {
        let k1 = rate(y);
        let k2 = rate(add(y, k1, 0.5 * dt));
        let k3 = rate(add(y, k2, 0.5 * dt));
        let k4 = rate(add(y, k3, dt));
        y = std::array::from_fn(|k| y[k] + dt / 6.0 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]));
        let n = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
        (0..3).for_each(|k| y[k] /= n);
        // The rim touches the table: the top lies there.
        if y[1] < lie.cos() {
            let side = y[0].hypot(y[2]);
            let (s, c) = lie.sin_cos();
            return ([s * y[0] / side, c, s * y[2] / side], [0.0; 3], spin * time);
        }
    }
    // The spin `l·u / I₃` stays the same without friction.
    ([y[0], y[1], y[2]], [y[3], y[4], y[5]], spin * time)
}

pub(super) fn spinning_top(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    // Beech, 720 kg/m³ (Wood Handbook, FPL-GTR-190, at 12 % moisture, unverified); the steel tip is
    // left out of the mass.
    let body = turned_inertia(&TOP, 720.0);
    let spin = 2.0 * PI * cx.get("spin");
    let (u, _, turned) = top_motion(g, body, spin, cx.get("tilt").to_radians(), lie(), cx.time);
    let up = v(u[0], u[1], u[2]);
    let turn = crate::places::upright(up, turned);
    let place = |mut s: Surf| {
        s.map(|p| turn.mul_vec(p));
        s
    };
    // Sectors painted red and left bare, so that the turn shows.
    let (mut red, mut bare) = (Surf::default(), Surf::default());
    let body_outline = &TOP[2..];
    for k in 0..8 {
        let n = body_outline.len() - 1;
        let s = Surf::grid(12, n, false, |a, w| {
            let (r, y) = body_outline[(w * n as f64).round() as usize];
            let (sin, cos) = (2.0 * PI * (f64::from(k) + a) / 8.0).sin_cos();
            v(r * cos, y, -r * sin)
        });
        if k % 2 == 0 {
            red.add(s);
        } else {
            bare.add(s);
        }
    }
    let tip = Surf::lathe(&TOP[..3], 24);
    Ok(vec![
        place(red).round(crate::surfaces::coat(
            crate::rgb::reflectance([0.42, 0.03, 0.02]),
            "N-BK7",
            Vec::new(),
            0.06,
        )?)?,
        place(bare).round(stuff::pine(0.8, 44)?)?,
        place(tip).round(metal("Fe", 0.2)?)?,
    ]
    .into())
}

/// `I / (m R²)` for the bodies of the ramp: a solid ball, a disc and a ring of round wire of the
/// radius `a` about the middle line of the radius `big` (rolling on the outer edge).
pub(super) fn rolling_factor(body: usize, big: f64, a: f64) -> f64 {
    match body {
        0 => 0.4,
        1 => 0.5,
        // Torus: `I = m (R² + 3a²/4)`, rolling radius `R + a`.
        _ => (big * big + 0.75 * a * a) / ((big + a) * (big + a)),
    }
}

pub(super) fn race_down_ramp(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let slope = cx.get("slope").to_radians();
    let long = 1.2;
    let (dir, normal) = (
        v(slope.cos(), -slope.sin(), 0.0),
        v(slope.sin(), slope.cos(), 0.0),
    );
    let top = v(-0.5 * long * slope.cos(), 0.03 + long * slope.sin(), 0.0);
    let thick = 0.018;
    // Plank and two rails between the lanes.
    let mut wood = Surf::block(v(0.0, -thick, -0.17), v(long, 0.0, 0.17), 0.002);
    for z in [-0.06, 0.06] {
        wood.add(Surf::block(
            v(0.0, 0.0, z - 0.004),
            v(long, 0.012, z + 0.004),
            0.001,
        ));
    }
    wood.add(Surf::block(
        v(long - 0.02, 0.0, -0.17),
        v(long, 0.03, 0.17),
        0.002,
    ));
    let lay = |p: V| top + dir * p.x + normal * p.y + v(0.0, 0.0, p.z);
    wood.map(lay);
    let mut parts = vec![wood.with(stuff::pine(0.6, 45)?)?];
    // Blocks under the high end.
    let lift = top.y - thick * slope.cos();
    parts.push(
        Surf::block(v(top.x, 0.0, -0.16), v(top.x + 0.08, lift, 0.16), 0.002)
            .with(stuff::oak(0.4, 46)?)?,
    );
    let (big, wire) = (0.035, 0.004);
    let radii = [0.02, 0.04, big + wire];
    let room = long - 0.02 - 0.04;
    let mut steel = Vec::new();
    let mut disc_s = Surf::default();
    let mut ring_s = Surf::default();
    for (body, &r) in radii.iter().enumerate() {
        let kappa = rolling_factor(body, big, wire);
        let a = g * slope.sin() / (1.0 + kappa);
        let s = (0.5 * a * cx.time * cx.time).min(room - r);
        let turned = s / r;
        let z = 0.12 * (body as f64 - 1.0);
        let centre = lay(v(0.04 + s, r, z));
        let spin = |p: V| {
            // Turn about z by −s/r: it rolls along +x of the plank.
            let (sn, cs) = (-turned).sin_cos();
            let q = v(p.x * cs - p.y * sn, p.x * sn + p.y * cs, p.z);
            centre + dir * q.x + normal * q.y + v(0.0, 0.0, q.z)
        };
        match body {
            0 => steel.push(super::ball(centre, r, &metal("Fe", 0.08)?)),
            1 => {
                // Disc with its axis along z: an outline turned about y, then laid on its side.
                let mut d = Surf::lathe(
                    &[
                        (0.0, -0.006),
                        (r - 0.001, -0.006),
                        (r, -0.005),
                        (r, 0.005),
                        (r - 0.001, 0.006),
                        (0.0, 0.006),
                    ],
                    96,
                );
                d.map(|p| spin(v(p.x, -p.z, p.y)));
                disc_s.add(d);
            }
            _ => {
                let path: Vec<V> = (0..=96)
                    .map(|i| {
                        let (sn, cs) = (2.0 * PI * f64::from(i) / 96.0).sin_cos();
                        spin(v(big * cs, big * sn, 0.0))
                    })
                    .collect();
                ring_s.add(Surf::tube(&path, 16, |_| wire));
            }
        }
    }
    parts.extend(steel);
    parts.push(disc_s.round(stuff::walnut(0.7, 47)?)?);
    parts.push(ring_s.round(metal("Cu", 0.15)?)?);
    Ok(parts.into())
}
