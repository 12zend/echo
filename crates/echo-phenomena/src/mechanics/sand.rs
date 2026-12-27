//! A pendulum that pours sand: the swing turns with the earth beneath it.

use std::f64::consts::PI;

use echo_core::units::{Dimensionless, Velocity};
use echo_mech::flight::Vector3;
use echo_mech::flight::rotating::{AngularVelocity, coriolis_acceleration, rotation_vector_local};

use super::gravity;
use crate::shapes::{Surf, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Parts, stuff};

/// Path `(x east, y north)` of the bob of a pendulum of the length `long` let go at `swing` m east,
/// at the latitude `lat`, on the earth turning at `spin` rad/s, sampled every `every` s up to
/// `time`. Small swings; air slows the swing with the time constant `tau` s.
pub(super) fn foucault_path(
    g: f64,
    long: f64,
    swing: f64,
    (lat, spin): (f64, f64),
    tau: f64,
    every: f64,
    time: f64,
) -> Vec<(f64, f64)> {
    let earth = rotation_vector_local(Dimensionless::new(lat), AngularVelocity::new(spin));
    let w2 = g / long;
    let acc = |p: [f64; 4]| -> [f64; 4] {
        let c = coriolis_acceleration(
            earth,
            Vector3::new(Velocity::new(p[2]), Velocity::new(p[3]), Velocity::new(0.0)),
        );
        [
            p[2],
            p[3],
            -w2 * p[0] + c.x.value() - p[2] / tau,
            -w2 * p[1] + c.y.value() - p[3] / tau,
        ]
    };
    let dt = 2.0 * PI / w2.sqrt() / 200.0;
    let mut p = [swing, 0.0, 0.0, 0.0];
    let mut out = vec![(p[0], p[1])];
    let (mut t, mut next) = (0.0, every);
    let add = |a: [f64; 4], b: [f64; 4], h: f64| std::array::from_fn(|k| a[k] + h * b[k]);
    while t < time {
        let k1 = acc(p);
        let k2 = acc(add(p, k1, 0.5 * dt));
        let k3 = acc(add(p, k2, 0.5 * dt));
        let k4 = acc(add(p, k3, dt));
        p = std::array::from_fn(|k| p[k] + dt / 6.0 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]));
        t += dt;
        if t >= next {
            out.push((p[0], p[1]));
            next += every;
        }
    }
    out
}

pub(super) fn foucault(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let spin = cx.si("env.planet.angular_velocity")?;
    let long = cx.get("length");
    let swing = cx.get("swing") * 1e-2;
    let lat = cx.get("latitude").to_radians();
    // Air takes the swing down in about an hour (a heavy bob, unverified).
    let tau = 3600.0;
    let every = 0.01;
    let path = foucault_path(g, long, swing, (lat, spin), tau, every, cx.time);
    // Sand runs out at a steady rate: each sample leaves the same volume, spread as a heap of the
    // width of the stream; dry sand of 1600 kg/m³ (unverified).
    let volume = cx.get("flow") * 1e-3 / 1600.0 * every;
    let (half, n) = (0.3, 600usize);
    let cell = 2.0 * half / n as f64;
    let mut sand = vec![0.0f64; (n + 1) * (n + 1)];
    let width: f64 = 0.0025;
    let reach = (3.0 * width / cell).ceil() as i64;
    let norm = volume / (2.0 * PI * width * width);
    // East is +x, north is −z.
    for &(x, y) in &path {
        let (cx0, cz0) = ((x + half) / cell, (-y + half) / cell);
        let (i0, k0) = (cx0.round() as i64, cz0.round() as i64);
        for di in -reach..=reach {
            for dk in -reach..=reach {
                let (i, k) = (i0 + di, k0 + dk);
                if i < 0 || k < 0 || i > n as i64 || k > n as i64 {
                    continue;
                }
                let dx = (i as f64 - cx0) * cell;
                let dz = (k as f64 - cz0) * cell;
                sand[k as usize * (n + 1) + i as usize] +=
                    norm * (-(dx * dx + dz * dz) / (2.0 * width * width)).exp();
            }
        }
    }
    // A heap is no steeper than the angle of repose; this caps the ridges where much has fallen.
    let tray = 0.02;
    let height = |x: f64, z: f64| {
        let i = (((x + half) / cell).round() as usize).min(n);
        let k = (((z + half) / cell).round() as usize).min(n);
        tray + sand[k * (n + 1) + i].min(0.012) - 1e-4
    };
    let mut top = Surf::heights((half, half), (n, n), height);
    // Only where sand lies: the black board shows elsewhere.
    let bare = tray + 1e-4;
    let keep: Vec<[u32; 3]> = top
        .t
        .iter()
        .copied()
        .filter(|t| t.iter().any(|&i| top.v[i as usize].y > bare))
        .collect();
    top.t = keep;
    let wall = 0.012;
    let mut wood = Surf::block(
        v(-half - wall, 0.0, -half - wall),
        v(half + wall, tray - 0.004, half + wall),
        0.002,
    );
    for (lo, hi) in [
        (
            v(-half - wall, tray, -half - wall),
            v(half + wall, tray + 0.03, -half),
        ),
        (
            v(-half - wall, tray, half),
            v(half + wall, tray + 0.03, half + wall),
        ),
        (v(-half - wall, tray, -half), v(-half, tray + 0.03, half)),
        (v(half, tray, -half), v(half + wall, tray + 0.03, half)),
    ] {
        wood.add(Surf::block(lo, hi, 0.002));
    }
    // The bob: a brass funnel 6 cm wide a little above the sand, with its wire.
    let (x, y) = path.last().copied().unwrap_or((swing, 0.0));
    let c = v(x, tray + 0.05, -y);
    let mut bob = Surf::lathe(
        &[
            (0.0, -0.035),
            (0.003, -0.035),
            (0.004, -0.02),
            (0.03, 0.01),
            (0.03, 0.03),
            (0.0, 0.032),
        ],
        64,
    );
    bob.map(|p| c + p);
    let string = Surf::tube(
        &[
            c + v(0.0, 0.03, 0.0),
            c + v(-x * 0.6 / long, 0.63, y * 0.6 / long),
        ],
        8,
        |_| 6e-4,
    );
    let board = Surf::block(v(-half, tray - 0.004, -half), v(half, tray, half), 0.001);
    Ok(vec![
        board.with(crate::surfaces::coat(
            crate::rgb::reflectance([0.02, 0.02, 0.022]),
            "N-BK7",
            Vec::new(),
            0.35,
        )?)?,
        top.round(stuff::sand("sand_del2_dry", 49)?)?,
        wood.with(stuff::walnut(0.5, 50)?)?,
        bob.round(metal("Cu", 0.2)?)?,
        string.with(matte([0.7, 0.68, 0.62]))?,
    ]
    .into())
}
