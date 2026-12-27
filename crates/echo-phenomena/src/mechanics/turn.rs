//! Turning by torque and by keeping the angular momentum: weights pulled in on a spinning rod, and a
//! train of gears driven by a falling weight.

use std::f64::consts::PI;

use echo_core::units::Time;
use echo_mech::contact_motion::inertia::simulate_variable_inertia;
use echo_mech::contact_motion::{AngularVelocity, MomentOfInertia, Torque};

use super::{gravity, text};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Parts, stuff};

/// Steel, kg/m³.
const STEEL: f64 = 7850.0;

/// Rod of the turntable: aluminium tube of 10 mm with a wall of 1 mm, 0.6 m long, and a hub; its
/// moment of inertia about the shaft, kg m².
fn rod_inertia() -> f64 {
    let long = 0.6;
    let tube = 2700.0 * PI * (0.005f64.powi(2) - 0.004f64.powi(2)) * long;
    // Hub: a steel cylinder of 20 mm radius and 30 mm height.
    let hub = STEEL * PI * 0.02f64.powi(2) * 0.03;
    tube * long * long / 12.0 + 0.5 * hub * 0.02 * 0.02
}

/// Sliding weight: steel cylinder of the radius 15 mm and the length 30 mm round the rod.
pub(super) fn slider() -> (f64, f64) {
    let (a, l) = (0.015, 0.03);
    let m = STEEL * PI * (a * a - 0.005 * 0.005) * l;
    // Own moment about the line across its axis through its middle.
    (m, m * (3.0 * (a * a + 0.005 * 0.005) + l * l) / 12.0)
}

/// Moment of inertia of the turntable with the two weights at the distance `r`.
pub(super) fn turntable_inertia(r: f64) -> f64 {
    let (m, own) = slider();
    rod_inertia() + 2.0 * (m * r * r + own)
}

/// Angle turned and the turn rate after `time` of a turntable that starts at `omega` with the weights
/// at `out`; from `begin` they are pulled to `inn` over `pull` s. No friction in the bearing.
pub(super) fn spin_up(
    omega: f64,
    (out, inn): (f64, f64),
    (begin, pull): (f64, f64),
    time: f64,
) -> Result<(f64, f64, f64), String> {
    let (i1, i2) = (turntable_inertia(out), turntable_inertia(inn));
    if time <= begin {
        return Ok((omega * time, omega, out));
    }
    // The inertia follows the smooth profile of the library, `I₁ + (I₂ − I₁)(1 − cos πs)/2`.
    let steps = 2000;
    let trail = simulate_variable_inertia(
        MomentOfInertia::new(i1),
        MomentOfInertia::new(i2),
        AngularVelocity::new(omega),
        Time::new(pull),
        Torque::new(0.0),
        steps,
    )
    .map_err(text)?;
    let during = (time - begin).min(pull);
    let mut angle = omega * begin;
    let mut now = trail.points[0];
    for w in trail.points.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (ta, tb) = (a.time.value(), b.time.value());
        if ta >= during {
            break;
        }
        let k = ((during - ta) / (tb - ta)).min(1.0);
        let wb = a.omega.value() + k * (b.omega.value() - a.omega.value());
        angle += 0.5 * (a.omega.value() + wb) * k * (tb - ta);
        now = b;
        now.omega = AngularVelocity::new(wb);
        let ib = a.inertia.value() + k * (b.inertia.value() - a.inertia.value());
        now.inertia = MomentOfInertia::new(ib);
    }
    let (m, own) = slider();
    let r = ((now.inertia.value() - rod_inertia() - 2.0 * own) / (2.0 * m)).sqrt();
    let w = now.omega.value();
    if time > begin + pull {
        return Ok((angle + w * (time - begin - pull), w, r));
    }
    Ok((angle, w, r))
}

pub(super) fn spin_faster(cx: &Cx) -> Result<Parts, String> {
    let omega = 2.0 * PI * cx.get("spin");
    let (out, inn) = (cx.get("out") * 1e-2, cx.get("in") * 1e-2);
    let (angle, _, r) = spin_up(omega, (out, inn), (1.0, cx.get("pull")), cx.time)?;
    let high = 0.27;
    // Base of cast iron painted black, a steel shaft and the hub at the top.
    let base = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.1, 0.0),
            (0.1, 0.012),
            (0.09, 0.02),
            (0.02, 0.025),
            (0.0, 0.025),
        ],
        96,
    );
    let shaft = Surf::lathe(
        &[
            (0.0, 0.02),
            (0.006, 0.02),
            (0.006, high - 0.015),
            (0.0, high - 0.015),
        ],
        32,
    );
    let hub = Surf::lathe(
        &[
            (0.0, high - 0.015),
            (0.02, high - 0.015),
            (0.02, high + 0.015),
            (0.0, high + 0.015),
        ],
        48,
    );
    let (s, c) = angle.sin_cos();
    let along = v(c, 0.0, -s);
    let turn = |p: V| v(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
    let mut hub = hub;
    hub.map(turn);
    let rod = Surf::tube(
        &[
            along * -0.3 + v(0.0, high, 0.0),
            along * 0.3 + v(0.0, high, 0.0),
        ],
        24,
        |_| 0.005,
    );
    let mut weights = Surf::default();
    let mut string = Surf::default();
    for side in [-1.0, 1.0] {
        let mut w = Surf::lathe(
            &[
                (0.0051, -0.015),
                (0.014, -0.015),
                (0.015, -0.014),
                (0.015, 0.014),
                (0.014, 0.015),
                (0.0051, 0.015),
            ],
            48,
        );
        // Axis of the weight along the rod.
        let across = along.cross(v(0.0, 1.0, 0.0));
        w.map(|p| v(0.0, high + p.x, 0.0) + across * p.z + along * (p.y + side * r));
        weights.add(w);
        // The string runs from the inner face of the weight into the hub.
        string.add(Surf::tube(
            &[
                along * side * (r - 0.015) + v(0.0, high, 0.0),
                along * side * 0.02 + v(0.0, high, 0.0),
            ],
            6,
            |_| 4e-4,
        ));
    }
    Ok(vec![
        base.round(matte([0.025, 0.025, 0.027]))?,
        shaft.round(metal("Cr", 0.08)?)?,
        hub.round(metal("Fe", 0.15)?)?,
        rod.round(metal("Al", 0.12)?)?,
        weights.round(metal("Fe", 0.1)?)?,
        string.round(matte([0.8, 0.78, 0.7]))?,
    ]
    .into())
}

/// Involute function `tan α − α`.
fn involute(a: f64) -> f64 {
    a.tan() - a
}

/// Radius of the outline of a spur gear of `teeth` teeth and the module `module` (pressure angle
/// 20°, addendum one module, dedendum 1.25 modules; no fillet, a radial flank below the base
/// circle) at the angle `phi` from the middle of a tooth.
pub(super) fn gear_radius(teeth: usize, module: f64, phi: f64) -> f64 {
    let n = teeth as f64;
    let pitch = 0.5 * module * n;
    let press = 20f64.to_radians();
    let base = pitch * press.cos();
    let (tip, root) = (pitch + module, pitch - 1.25 * module);
    // Half the angular thickness of the tooth at the radius `r`.
    let half = |r: f64| {
        let a = (base / r.max(base)).acos();
        PI / (2.0 * n) + involute(press) - involute(a)
    };
    let tooth = 2.0 * PI / n;
    let f = (phi.rem_euclid(tooth) - 0.5 * tooth).abs();
    let f = 0.5 * tooth - f;
    if f <= half(tip) {
        return tip;
    }
    if f >= half(root.max(base)) {
        return root;
    }
    let (mut lo, mut hi) = (root.max(base), tip);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if half(mid) > f {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Spur gear in the plane `xy` with its axis along `z`, `thick` thick, with a bore.
fn gear(teeth: usize, module: f64, thick: f64, bore: f64, turn: f64) -> Surf {
    let n = teeth * 28;
    let at = |u: f64, r: Option<f64>, z: f64| {
        let a = 2.0 * PI * u;
        let r = r.unwrap_or_else(|| gear_radius(teeth, module, a));
        let (s, c) = (a + turn).sin_cos();
        v(r * c, r * s, z)
    };
    let h = 0.5 * thick;
    let mut s = Surf::grid(n, 1, true, |u, w| {
        let r = gear_radius(teeth, module, 2.0 * PI * u);
        at(u, Some(bore + w * (r - bore)), h)
    });
    s.add(Surf::grid(n, 1, true, |u, w| {
        let r = gear_radius(teeth, module, 2.0 * PI * (1.0 - u));
        at(1.0 - u, Some(bore + w * (r - bore)), -h)
    }));
    s.add(Surf::grid(n, 1, true, |u, w| at(u, None, -h + w * thick)));
    s.add(Surf::grid(48, 1, true, |u, w| {
        at(1.0 - u, Some(bore), -h + w * thick)
    }));
    s
}

/// Gear train: `(teeth, teeth)` of the gears, the module, the radius of the drum (m), the mass of
/// the weight (kg) and the moments of inertia (kg m²) of the shafts: the drum's with the big gear and
/// the flywheel's with the small one.
pub(super) struct Train {
    pub(super) teeth: (usize, usize),
    pub(super) drum: f64,
    pub(super) weight: f64,
    pub(super) inertia: (f64, f64),
}

impl Train {
    /// Angular acceleration of the drum: the torque of the string `T r` turns both shafts, the small
    /// one faster by the ratio of the teeth, `α = m g r / (m r² + I₁ + (N₁/N₂)² I₂)`; no friction.
    pub(super) fn accel(&self, g: f64) -> f64 {
        let ratio = self.teeth.0 as f64 / self.teeth.1 as f64;
        let m = self.weight;
        m * g * self.drum
            / (m * self.drum * self.drum + self.inertia.0 + ratio * ratio * self.inertia.1)
    }
}

/// Moment of inertia of a steel disc about its axis.
fn disc(r: f64, thick: f64) -> f64 {
    0.5 * STEEL * PI * r * r * thick * r * r
}

pub(super) fn gear_train(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let module = 2.0e-3;
    let (n1, n2) = (60, 15);
    let (r1, r2) = (0.5 * module * n1 as f64, 0.5 * module * n2 as f64);
    let thick = 0.01;
    let fly = (cx.get("flywheel") * 1e-2, 0.012);
    let drum = 0.012;
    let train = Train {
        teeth: (n1, n2),
        drum,
        weight: cx.get("weight"),
        // Gears as discs at the pitch circle; drum 20 mm long.
        inertia: (
            disc(r1, thick) + disc(drum, 0.02),
            disc(r2, thick) + disc(fly.0, fly.1),
        ),
    };
    let alpha = train.accel(g);
    let fall = (0.5 * alpha * cx.time * cx.time * drum).min(0.2);
    let turned = fall / drum;
    let centre1 = v(-0.04, 0.4, 0.012);
    let centre2 = centre1 + v(r1 + r2, 0.0, 0.0);
    let ratio = n1 as f64 / n2 as f64;
    let mut big = gear(n1, module, thick, 0.004, turned);
    big.map(|p| p + centre1);
    // Teeth of the small gear in the gaps of the big one where they meet.
    let mut small = gear(
        n2,
        module,
        thick,
        0.003,
        PI + PI / n2 as f64 - ratio * turned,
    );
    small.map(|p| p + centre2);
    let mut parts = vec![big.with(metal("Fe", 0.3)?)?, small.with(metal("Fe", 0.3)?)?];
    // Flywheel in front of the small gear, the drum in front of the big one, and the shafts.
    let mut wheel = Surf::lathe(
        &[
            (0.003, 0.0),
            (fly.0 - 0.001, 0.0),
            (fly.0, 0.001),
            (fly.0, fly.1 - 0.001),
            (fly.0 - 0.001, fly.1),
            (0.003, fly.1),
        ],
        128,
    );
    let face = |p: V, c: V, z: f64| c + v(p.x, -p.z, p.y + z);
    wheel.map(|p| face(p, centre2, 0.03));
    let mut spool = Surf::lathe(
        &[
            (0.004, 0.0),
            (drum + 0.006, 0.0),
            (drum + 0.006, 0.002),
            (drum, 0.003),
            (drum, 0.019),
            (drum + 0.006, 0.02),
            (drum + 0.006, 0.022),
            (0.004, 0.022),
        ],
        96,
    );
    spool.map(|p| face(p, centre1, 0.006));
    parts.push(wheel.round(metal("Fe", 0.3)?)?);
    // A bolt in the face of the flywheel shows how far it has turned.
    let (bs, bc) = (PI + PI / n2 as f64 - ratio * turned).sin_cos();
    let mut bolt = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.004, 0.0),
            (0.004, 0.003),
            (0.003, 0.004),
            (0.0, 0.004),
        ],
        6,
    );
    bolt.map(|p| {
        face(
            p,
            centre2 + v(0.7 * fly.0 * bc, 0.7 * fly.0 * bs, 0.0),
            0.03 + fly.1,
        )
    });
    parts.push(bolt.with(metal("Cr", 0.2)?)?);
    parts.push(spool.round(metal("Al", 0.2)?)?);
    let mut shafts = Surf::default();
    for (c, long) in [(centre1, 0.04), (centre2, 0.05)] {
        let mut s = Surf::lathe(
            &[(0.0, -0.014), (0.004, -0.014), (0.004, long), (0.0, long)],
            24,
        );
        s.map(|p| face(p, c, 0.0));
        shafts.add(s);
    }
    parts.push(shafts.round(metal("Cr", 0.1)?)?);
    // Weight: a steel cylinder on the string from the left of the drum.
    let mass = train.weight;
    let wr = 0.02;
    let wl = mass / (STEEL * PI * wr * wr);
    let top = 0.24 - fall;
    let x = centre1.x - drum;
    let z = centre1.z + 0.006 + 0.011;
    let mut weight = Surf::lathe(
        &[
            (0.0, top - wl),
            (wr - 0.001, top - wl),
            (wr, top - wl + 0.001),
            (wr, top - 0.001),
            (wr - 0.001, top),
            (0.0, top),
        ],
        64,
    );
    weight.map(|p| p + v(x, 0.0, z));
    parts.push(weight.round(metal("Fe", 0.25)?)?);
    let hook = Surf::tube(&[v(x, top, z), v(x, centre1.y, z)], 6, |_| 4e-4);
    parts.push(hook.round(matte([0.75, 0.72, 0.64]))?);
    // Board of oak standing on a foot.
    let mut board = Surf::block(v(-0.16, 0.0, -0.02), v(0.16, 0.52, 0.0), 0.003);
    board.add(Surf::block(
        v(-0.18, 0.0, -0.12),
        v(0.18, 0.025, 0.02),
        0.003,
    ));
    parts.push(board.with(stuff::pine(0.4, 52)?)?);
    Ok(parts.into())
}
