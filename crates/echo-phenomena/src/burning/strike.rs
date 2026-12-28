//! Match in the moment in which its head flares up.
//!
//! Terms: PH-12-001

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_light::integrator::extended::ScalarField;

use super::churn::Churn;
use super::flame::{NOTHING, black, evening, heat, show};
use crate::fields::{cloud, tabulate};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::stuff::{glaze, leaf_of_paper, pine};
use crate::surfaces::{glow, matte};
use crate::{Cx, Parts, flat, phases, rgb};

/// Middle of the head and the way down the stick, which leaves the picture at the right.
const HEAD: V = V {
    x: -0.006,
    y: 0.0265,
    z: 0.0,
};
const DOWN: V = V {
    x: 0.93,
    y: -0.33,
    z: 0.16,
};

/// Fall of a spark with the drag of the air on a small ball (Stokes), `t` seconds after it left with `u`.
/// `rest` is the time in which it takes on the speed of the air.
fn flight(u: V, rest: f64, t: f64) -> V {
    let fall = v(0.0, -9.81 * rest, 0.0);
    (u - fall) * (rest * (1.0 - (-t / rest).exp())) + fall * t
}

/// Time in which a ball of the diameter `d` and the density `rho` takes on the speed of the air, s: `ρ d²/(18 μ)`.
fn relaxation(d: f64, rho: f64) -> f64 {
    rho * d * d / (18.0 * 1.85e-5)
}

/// Share of the full flame `t` seconds after the head has caught: the front eats inwards from the surface at
/// a constant speed and is through the head after `all` seconds; the flame grows with the root of the heat.
fn growth(t: f64, all: f64) -> f64 {
    let left = (1.0 - t / all).clamp(0.0, 1.0);
    // Burning surface times speed, and the burnt gas that has not yet blown away.
    let started = 1.0 - (-t / 0.03).exp();
    started * (0.45 + 0.55 * left * left).sqrt()
}

/// Box of matches with rounded cardboard edges, whose side towards the camera carries the rubbing surface.
fn matchbox() -> Result<Vec<echo_light::integrator::Primitive>, String> {
    let (lo, hi) = (v(-0.047, 0.0, -0.047), v(0.006, 0.0150, -0.0105));
    let sleeve = Surf::block(lo, hi, 0.0006);
    // The tray sticks out a little at the right.
    let tray = Surf::block(
        lo + v(0.002, 0.0009, 0.0009),
        hi + v(0.0045, -0.0009, -0.0009),
        0.0003,
    );
    // Rough brown paint with red phosphorus and glass dust, printed in dots, worn by many strikes.
    let (nx, ny) = (420usize, 110usize);
    let mut bumps = Surf::grid(nx, ny, false, |a, b| {
        let (x, y) = (lo.x + 0.0012 + (0.0506) * a, 0.0012 + 0.0126 * b);
        let pitch = 0.00085;
        let row = (y / (0.866 * pitch)).round();
        let shift = if row as i64 % 2 == 0 {
            0.0
        } else {
            0.5 * pitch
        };
        let dx = (x - shift) - ((x - shift) / pitch).round() * pitch;
        let dy = y - row * 0.866 * pitch;
        let dot = (1.0 - (dx.hypot(dy) / (0.46 * pitch)).powi(4)).max(0.0);
        // Fresh streak of this strike and older ones.
        let worn = [
            (0.0062, 0.05, 0.0011),
            (0.0101, -0.03, 0.0007),
            (0.0035, 0.02, 0.0006),
        ]
        .iter()
        .map(|(at, slope, wide)| (-((y - at - slope * x) / wide).powi(2)).exp())
        .fold(0.0, f64::max);
        let rough = noise(71, v(x, y, 0.0) * 9000.0, 2);
        v(
            x,
            y,
            hi.z + 0.00004 + 0.00007 * dot * (1.0 - 0.8 * worn) + 0.000018 * rough,
        )
    });
    bumps.t.iter_mut().for_each(|_| {});
    Ok(vec![
        sleeve.with(leaf_of_paper([0.62, 0.10, 0.06], 171)?)?,
        tray.with(leaf_of_paper([0.72, 0.66, 0.55], 172)?)?,
        bumps.round(glaze([0.060, 0.026, 0.020], 0.55, 173)?)?,
    ])
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x91_41);
    let churn = Churn::new(seed + 23);
    let t = cx.time;
    let down = DOWN.normalized();
    let side = perpendicular(down);
    let other = down.cross(side);
    // Head: a drop of the dried mass, thicker towards the tip, blistered where it burns.
    let head = |a: f64, b: f64| {
        // `b` runs from the tip (0) to the stick (1).
        let s = -0.0021 + 0.0050 * b;
        let r = 0.00165
            * (1.0 - (1.0 - (b / 0.42).min(1.0)).powi(2)).max(0.0).sqrt()
            * (1.0 - 0.30 * ((b - 0.42).max(0.0) / 0.58).powi(2));
        let dir = side * a.cos() + other * a.sin();
        let q = dir * r + down * s;
        let burnt = (t / 0.15).min(1.0);
        q * (1.0 + (0.05 + 0.14 * burnt) * noise(seed + 4, q * 1300.0, 3))
    };
    let mut knob = Surf::grid(72, 60, true, |u, w| HEAD + head(2.0 * PI * u, w));
    knob.t.iter_mut().for_each(|t| t.swap(1, 2));
    // Square stick, split from aspen: not quite straight, with a fuzz of fibres left to the grain of the wood.
    let half = 0.00105;
    let stick = Surf::grid(24, 160, true, |u, w| {
        let a = 2.0 * PI * u;
        let (s, c) = a.sin_cos();
        // Square with small round edges.
        let k = (c.abs().powi(8) + s.abs().powi(8)).powf(-0.125) * half;
        let l = 0.0008 + 0.0460 * w;
        let wave = 0.00006 * noise(seed + 6, v(3.0 * c, 3.0 * s, l * 260.0), 3);
        HEAD + down * l + (side * c + other * s) * (k + wave)
    });
    // The flame. It bursts out of the head on all sides and is soon bent upwards.
    let size = cx.get("size") * 1e-3 * growth(t, 0.45);
    let peak = cx.get("temperature");
    let soot = cx.get("soot") * 1e-6;
    let sheet = 0.10;
    let gas = |p: V| {
        let d = p - HEAD;
        // Lift: gas that has been on its way longer is farther up.
        let far = d.norm() / size;
        let q = d - v(0.0, 0.42 * size * far.min(1.8).powi(2), 0.0);
        let r = q.norm();
        if r < 0.0012 {
            return NOTHING;
        }
        let dir = q * (1.0 / r);
        // Jets of gas from cracks of the head, and the eddies that they make on their way.
        let bent = churn.push(q * (2.0 / size), 2) * (0.35 * (r / size).min(1.5));
        let jet = churn.at((dir + bent) * 1.9 + v(0.37, 0.61, 1.3 * t), 3);
        let reach = size * (0.72 + 0.85 * jet).max(0.22) * (1.0 + 0.45 * dir.y.max(0.0));
        let wrinkle = churn.at(q * (4.2 / size) - dir * (22.0 * t), 4);
        let x = 1.9 * (1.0 - r / reach) + 0.85 * wrinkle * (r / reach).min(1.2);
        if x < -0.2 {
            return NOTHING;
        }
        let z = sheet * (1.0 + x);
        let band = (x + 0.2) / 1.9;
        let near = (1.0 - 0.7 * (-(r / (0.35 * size)).powi(2)).exp()).max(0.0);
        [
            soot * near * 4.0 * (band * (1.0 - band)).max(0.0),
            heat(z, sheet, 900.0, peak) - 250.0 * (r / size).min(1.6),
            (-0.5 * (x / 0.2).powi(2)).exp(),
        ]
    };
    let w = 2.9 * size;
    let mut volumes = Vec::new();
    // At the instant of the strike there is neither flame nor smoke.
    if t > 0.0 {
        volumes = show(
            cx,
            (
                HEAD - v(0.75 * w, 0.62 * w, 0.75 * w),
                HEAD + v(0.75 * w, 1.25 * w, 0.75 * w),
            ),
            230,
            (6.0, 0.4),
            gas,
        )?;
        // White smoke of potassium chloride and sulphur dioxide droplets: a third of the head of 6 mg becomes
        // smoke (unverified), first thrown out all around and then carried up.
        let (burnt, grams) = ((t / 0.45).min(1.0), 6e-3 * 0.33);
        let puff = |p: V| {
            let d = p - HEAD - v(0.004, 0.018 + 0.05 * t, -0.002);
            let r = v(d.x, 0.62 * d.y, d.z).norm();
            let reach = 0.017 + 0.05 * t;
            let warp = churn.push(p * 60.0 - v(0.0, 9.0 * t, 0.0), 3) * 0.35;
            let q = p * 95.0 + warp * 2.2 - v(0.0, 16.0 * t, 0.0);
            // Rolled-up sheets: thin where the fresh air has got in.
            let folds = 1.0 - (3.0 * churn.at(q, 4)).abs();
            let clear = ((p - HEAD).norm() / size - 0.75).clamp(0.0, 1.0);
            (-(r / reach).powi(4)).exp() * folds.max(0.0) * clear
        };
        let (lo, hi) = (HEAD - v(0.045, 0.012, 0.030), HEAD + v(0.050, 0.075, 0.030));
        let shape = tabulate(lo, hi, 150, puff)?;
        let sum: f64 = shape.nodes().map(|(_, s)| s).sum::<f64>() * shape.spacing().powi(3);
        let shade = grams * burnt * crate::air::PALE.0 / sum.max(1e-12);
        volumes.push(cloud(
            shape,
            flat(0.02 * shade),
            flat(0.98 * shade),
            phases::hg(0.55)?,
        )?);
    }
    // Hot crust of the head where the front has been.
    let crust = tabulate(
        HEAD - v(1.0, 1.0, 1.0) * 0.005,
        HEAD + v(1.0, 1.0, 1.0) * 0.005,
        41,
        |p| {
            let n = noise(seed + 8, p * 900.0, 3);
            (1080.0 + 330.0 * n - 60_000.0 * ((p - HEAD).dot(down) - 0.0008).max(0.0)).max(300.0)
        },
    )?;
    let mut primitives = matchbox()?;
    primitives.push(knob.round(
        matte([0.055, 0.020, 0.018]).with_thermal(glow(cx, ScalarField::Grid(Arc::new(crust)))?),
    )?);
    primitives.push(stick.round(pine(0.75, 174)?)?);
    // Grains that were torn off the head and the rubbing surface and burn in flight, seen for 1/250 s.
    let mut sets = [Surf::default(), Surf::default(), Surf::default()];
    for i in 0..cx.count("sparks") as u32 {
        let u = |k: u32| rng.uniform_f64(i, 7, k);
        let (a, h) = (2.0 * PI * u(0), 2.0 * u(1) - 0.75);
        let flat_ = (1.0 - h.min(1.0).powi(2)).max(0.0).sqrt();
        let speed = v(flat_ * a.cos() - 0.25, h, flat_ * a.sin()) * (0.8 + 3.2 * u(2) * u(2));
        let d = 3.0e-5 + 7.0e-5 * u(3) * u(3);
        let rest = relaxation(d, 2000.0);
        // Thrown off at any time since the strike; each burns for some hundredths of a second.
        let age = (t * u(4)).min(0.035);
        let path: Vec<V> = (0..=6)
            .map(|k| HEAD + flight(speed, rest, age + 0.004 * f64::from(k) / 6.0))
            .collect();
        let k = (3.0 * u(5)) as usize;
        sets[k.min(2)].add(Surf::tube(&path, 5, |_| 0.5 * d));
    }
    for (s, kelvin) in sets.into_iter().zip([1500.0, 1750.0, 2000.0]) {
        if s.t.is_empty() {
            continue;
        }
        let light = black(cx, kelvin)?;
        let light = rgb::sampled(|l| 0.7 * light.eval(l));
        primitives.push(s.with(matte([0.0; 3]).with_emission_spectrum(light))?);
    }
    primitives.push(evening(cx, 500.0)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the equation of motion in small steps, and Stokes' final speed: a drop of water of 20 µm falls
    /// 1.2 cm a second.
    #[test]
    fn sparks_fly_as_newton_says() {
        let rest = relaxation(8e-5, 2000.0);
        let (mut p, mut u) = (V::zero(), v(2.0, 1.0, -0.5));
        let end = flight(u, rest, 0.03);
        let dt = 1e-6;
        for _ in 0..30_000 {
            p = p + u * dt;
            u = u + (v(0.0, -9.81, 0.0) - u * (1.0 / rest)) * dt;
        }
        assert!((p - end).norm() < 1e-5, "{p:?} {end:?}");
        assert!((9.81 * relaxation(2e-5, 1000.0) / 0.012 - 1.0).abs() < 0.03);
    }
}
