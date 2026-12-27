//! Pendulums and springs: two pendulums that hand their swing to each other, a row of springs shaken
//! at one frequency, and a rod that stands upside down on a shaking pivot.

use std::f64::consts::PI;

use echo_core::units::{Force, Length, Mass, Quantity, Time, Velocity};
use echo_mech::oscillation::{
    AngularFrequency, CoupledOscillator, ForcedOscillator, LinearOscillator,
};

use super::{gravity, helix, post_frame, text};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Parts, stuff};

/// Horizontal swing of two pendulums of the length `long` with bobs of `mass` joined by a spring
/// `k`, the first let go at `start`, after `time`: positions and velocities (small angles).
pub(super) fn coupled_swing(
    g: f64,
    long: f64,
    mass: f64,
    k: f64,
    start: f64,
    time: f64,
) -> Result<[f64; 4], String> {
    let own = mass * g / long;
    let system = CoupledOscillator::new(
        vec![Mass::new(mass); 2],
        vec![
            vec![Quantity::new(own + k), Quantity::new(-k)],
            vec![Quantity::new(-k), Quantity::new(own + k)],
        ],
    )
    .map_err(text)?;
    let mut x = [Length::new(start), Length::new(0.0)];
    let mut u = [Velocity::new(0.0); 2];
    let dt = 1e-3;
    let steps = (time / dt).round() as usize;
    for _ in 0..steps {
        system
            .verlet_step(&mut x, &mut u, Time::new(dt))
            .map_err(text)?;
    }
    Ok([x[0].value(), x[1].value(), u[0].value(), u[1].value()])
}

pub(super) fn coupled_pendulums(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let long = cx.get("length");
    let k = cx.get("spring");
    // Steel balls of 40 mm: 0.26 kg.
    let r = 0.02;
    let mass = 7850.0 * 4.0 / 3.0 * PI * r * r * r;
    let start = cx.get("swing") * 1e-2;
    // The spring hangs at four fifths of the length: on the bobs it acts as `k (4/5)²`.
    let hook = 0.8;
    let [x1, x2, ..] = coupled_swing(g, long, mass, k * hook * hook, start, cx.time)?;
    let (gap, high) = (0.22, long + 0.12);
    let mut parts = vec![post_frame(gap + 0.16, high, 0.16).with(stuff::walnut(0.6, 41)?)?];
    let steel = metal("Fe", 0.1)?;
    let mut strings = Surf::default();
    let mut ends = Vec::new();
    for (side, x) in [(-1.0, x1), (1.0, x2)] {
        let top = v(0.5 * side * gap, high, 0.0);
        let a = (x / long).asin();
        let end = top + v(long * a.sin(), -long * a.cos(), 0.0);
        strings.add(Surf::tube(&[top, end + v(0.0, r, 0.0)], 6, |_| 6e-4));
        parts.push(super::ball(end, r, &steel));
        ends.push(top + (end - top) * hook);
    }
    parts.push(strings.with(matte([0.75, 0.72, 0.66]))?);
    let coil = helix(ends[0], ends[1], 0.008, 8e-4, 16);
    parts.push(coil.with(metal("Cr", 0.15)?)?);
    Ok(parts.into())
}

/// Spring of the length `l`, mass `m` and stiffness `k` with viscous damping `zeta`, hung from a bar
/// that moves up and down by `a cos Ωt`: distance below its place of rest after `time`.
pub(super) fn shaken_spring(
    m: f64,
    k: f64,
    zeta: f64,
    a: f64,
    omega: f64,
    time: f64,
) -> Result<f64, String> {
    let c = 2.0 * zeta * (k * m).sqrt();
    let o =
        LinearOscillator::new(Mass::new(m), Quantity::new(k), Quantity::new(c)).map_err(text)?;
    // The bar pulls through the spring with `k a cos Ωt`; the drag of the moving bar on the damper
    // is left out (a few per cent of the drive for small damping).
    let driven = ForcedOscillator::new(o, Force::new(k * a)).map_err(text)?;
    let (mut x, mut u) = (Length::new(0.0), Velocity::new(0.0));
    let dt = 2e-3;
    let steps = (time / dt).round() as usize;
    for i in 0..steps {
        (x, u) = driven
            .step(
                x,
                u,
                Time::new(i as f64 * dt),
                Time::new(dt),
                AngularFrequency::new(omega),
            )
            .map_err(text)?;
    }
    Ok(x.value())
}

pub(super) fn driven_springs(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let k = cx.get("stiffness");
    let zeta = cx.get("damping");
    let a = cx.get("stroke") * 1e-3;
    let omega = 2.0 * PI * cx.get("drive");
    let masses = [0.05, 0.1, 0.15, 0.2, 0.25];
    // The bar moves with the drive; the frame stands still.
    let bar_y = 0.62 + a * (omega * cx.time).cos();
    let wide = 0.5;
    let mut parts = vec![post_frame(wide + 0.08, 0.66, 0.18).with(stuff::oak(0.5, 42)?)?];
    let bar = Surf::block(
        v(-0.5 * wide, bar_y - 0.01, 0.03),
        v(0.5 * wide, bar_y + 0.01, 0.05),
        0.002,
    );
    parts.push(bar.with(metal("Al", 0.25)?)?);
    let mut springs = Surf::default();
    let mut weights = Surf::default();
    for (i, &m) in masses.iter().enumerate() {
        let x = wide * (i as f64 + 0.5) / masses.len() as f64 - 0.5 * wide;
        let rest = 0.12 + m * g / k;
        let low = shaken_spring(m, k, zeta, a, omega, cx.time)?;
        let top = v(x, bar_y - 0.01, 0.04);
        let end = v(x, 0.62 - rest + low, 0.04);
        springs.add(helix(top, end, 0.01, 7e-4, 22));
        // Slotted brass weights of 50 g: 30 mm wide, 9 mm thick.
        let count = (m / 0.05).round() as usize;
        for j in 0..count {
            let y = end.y - 0.004 - 0.0095 * (j + 1) as f64;
            let mut disc = Surf::lathe(
                &[
                    (0.0, y),
                    (0.0145, y),
                    (0.015, y + 0.0005),
                    (0.015, y + 0.0085),
                    (0.0145, y + 0.009),
                    (0.0, y + 0.009),
                ],
                48,
            );
            disc.map(|p| p + v(x, 0.0, 0.04));
            weights.add(disc);
        }
        weights.add(Surf::tube(
            &[end, end - v(0.0, 0.0045 + 0.0095 * count as f64, 0.0)],
            8,
            |_| 0.002,
        ));
    }
    parts.push(springs.with(metal("Cr", 0.15)?)?);
    parts.push(weights.round(metal("Cu", 0.12)?)?);
    Ok(parts.into())
}

/// Angle from the upright (rad) and its rate of a rod of the length `long` on a pivot that moves up
/// and down by `a cos Ωt`, after `time`.
pub(super) fn kapitza(g: f64, long: f64, a: f64, omega: f64, start: f64, time: f64) -> [f64; 2] {
    // Uniform rod on its end: `θ'' = 3/(2L) (g − aΩ² cos Ωt) sin θ − damping`. A little friction in
    // the pivot (unverified) lets the slow swing die away.
    let rate = |t: f64, th: f64, w: f64| {
        1.5 / long * (g - a * omega * omega * (omega * t).cos()) * th.sin() - 0.15 * w
    };
    let dt = (2.0 * PI / omega / 40.0).min(1e-3);
    let steps = (time / dt).round() as usize;
    let (mut th, mut w) = (start, 0.0);
    for i in 0..steps {
        let t = i as f64 * dt;
        let k1 = (w, rate(t, th, w));
        let k2 = (
            w + 0.5 * dt * k1.1,
            rate(t + 0.5 * dt, th + 0.5 * dt * k1.0, w + 0.5 * dt * k1.1),
        );
        let k3 = (
            w + 0.5 * dt * k2.1,
            rate(t + 0.5 * dt, th + 0.5 * dt * k2.0, w + 0.5 * dt * k2.1),
        );
        let k4 = (w + dt * k3.1, rate(t + dt, th + dt * k3.0, w + dt * k3.1));
        th += dt / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
        w += dt / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
        // The rod lies on the base once it has fallen.
        if th.abs() > 0.5 * PI {
            return [0.5 * PI * th.signum(), 0.0];
        }
    }
    [th, w]
}

pub(super) fn parametric(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let long = cx.get("length");
    let a = cx.get("stroke") * 1e-3;
    let omega = 2.0 * PI * cx.get("drive");
    let [th, _] = kapitza(g, long, a, omega, cx.get("tilt").to_radians(), cx.time);
    // Motor box, a guide and the slide that carries the pivot.
    let lift = a * (omega * cx.time).cos();
    let pivot = v(0.0, 0.16 + lift, 0.0);
    let mut parts = vec![
        Surf::block(v(-0.07, 0.0, -0.05), v(0.07, 0.09, 0.05), 0.004).with(
            crate::surfaces::coat(
                crate::rgb::reflectance([0.05, 0.18, 0.34]),
                "N-BK7",
                Vec::new(),
                0.12,
            )?,
        )?,
        Surf::block(v(-0.012, 0.09, -0.012), v(0.012, 0.135, 0.012), 0.001)
            .with(matte([0.04, 0.04, 0.045]))?,
    ];
    let slide = Surf::block(
        v(-0.008, 0.11 + lift, -0.008),
        v(0.008, pivot.y + 0.008, 0.008),
        0.001,
    );
    parts.push(slide.with(metal("Cr", 0.08)?)?);
    let pin = Surf::tube(
        &[pivot - v(0.0, 0.0, 0.012), pivot + v(0.0, 0.0, 0.016)],
        12,
        |_| 0.002,
    );
    parts.push(pin.with(metal("Fe", 0.2)?)?);
    let up = v(th.sin(), th.cos(), 0.0);
    let rod: Vec<V> = (0..=20)
        .map(|i| pivot + v(0.0, 0.0, 0.01) + up * (long * f64::from(i) / 20.0))
        .collect();
    parts.push(Surf::tube(&rod, 16, |_| 0.003).with(metal("Al", 0.2)?)?);
    Ok(parts.into())
}
