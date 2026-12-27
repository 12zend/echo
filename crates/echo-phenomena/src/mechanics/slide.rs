//! Friction of things that rest or slide: a stone on a board that is tilted slowly.

use echo_core::units::{Acceleration, Dimensionless};
use echo_mech::contact_motion::friction::{incline_acceleration, static_threshold_angle};

use super::{gravity, text};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Parts, stuff};

/// Tilt (rad) and distance slid (m) of a block on a board tilted at `rate` rad/s up to `most`, after
/// `time`. It rests while `tan θ ≤ μ_s` (static friction holds it), then slides with
/// `g (sin θ − μ_k cos θ)` until it has gone `room`.
pub(super) fn tilted_block(
    g: f64,
    (mu_s, mu_k): (f64, f64),
    (rate, most): (f64, f64),
    room: f64,
    time: f64,
) -> Result<(f64, f64), String> {
    let tilt = |t: f64| (rate * t).min(most);
    let slip = static_threshold_angle(mu_s).map_err(text)?.value();
    let start = slip / rate;
    if time <= start || most <= slip {
        return Ok((tilt(time), 0.0));
    }
    let (mut s, mut u, mut t) = (0.0, 0.0, start);
    let dt = 1e-4;
    while t < time && s < room {
        let a = incline_acceleration(Dimensionless::new(tilt(t)), mu_k, Acceleration::new(g))
            .map_err(text)?
            .value()
            .max(0.0);
        u += a * dt;
        s += u * dt;
        t += dt;
    }
    Ok((tilt(time), s.min(room)))
}

pub(super) fn rock_on_slope(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let mu = (cx.get("static"), cx.get("kinetic"));
    let rate = cx.get("rate").to_radians();
    let long = 0.7;
    // The stone starts with its lower face 0.45 m up the board; a stop at the hinge.
    let start = 0.45;
    let (tilt, slid) = tilted_block(g, mu, (rate, 50f64.to_radians()), start - 0.03, cx.time)?;
    let (s, c) = tilt.sin_cos();
    let hinge = v(-0.35, 0.03, 0.0);
    let lay = |p: V| hinge + v(p.x * c - p.y * s, p.x * s + p.y * c, p.z);
    let thick = 0.018;
    let mut board = Surf::block(v(0.0, -thick, -0.1), v(long, 0.0, 0.1), 0.002);
    board.add(Surf::block(v(0.0, 0.0, -0.1), v(0.02, 0.025, 0.1), 0.002));
    board.map(lay);
    // Hinge on a base board.
    let mut base = Surf::block(v(-0.4, 0.0, -0.12), v(0.45, 0.03 - thick, 0.12), 0.003);
    base.add(Surf::block(
        v(-0.4, 0.0, -0.12),
        v(-0.34, 0.03, 0.12),
        0.003,
    ));
    // A lab jack holds the far end: a steel screw and a carriage.
    let end = lay(v(long - 0.03, -thick, 0.0));
    let screw = Surf::tube(&[v(end.x, 0.012, -0.13), v(end.x, 0.55, -0.13)], 16, |_| {
        0.006
    });
    let carriage = Surf::block(
        v(end.x - 0.02, end.y - 0.02, -0.15),
        v(end.x + 0.02, end.y, 0.11),
        0.002,
    );
    let foot = Surf::block(
        v(end.x - 0.05, 0.0, -0.18),
        v(end.x + 0.05, 0.012, -0.08),
        0.002,
    );
    // Cut stone with faces a little uneven (noise of 0.4 mm; the shape is made, not measured).
    let x0 = start - slid;
    let mut stone = Surf::block(v(0.0, 0.0, -0.05), v(0.1, 0.06, 0.05), 0.005);
    stone.map(|p| {
        let bump = 4e-4 * noise(61, p * 90.0, 3);
        let q = p + v(bump, if p.y > 1e-3 { bump } else { 0.0 }, bump);
        lay(v(x0 + q.x, q.y, q.z))
    });
    Ok(vec![
        board.with(stuff::pine(0.3, 53)?)?,
        base.with(stuff::oak(0.5, 54)?)?,
        screw.round(metal("Cr", 0.2)?)?,
        carriage.with(metal("Al", 0.3)?)?,
        foot.with(metal("Fe", 0.4)?)?,
        stone.with(stuff::stone("rock_limestone", 55)?)?,
    ]
    .into())
}
