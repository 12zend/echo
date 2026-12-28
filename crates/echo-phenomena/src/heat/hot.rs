//! Things that change when they are hot: glass that stiffens while it is blown, iron that lets go of a
//! magnet, and air that is squeezed until cotton flashes.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::units::{Energy, Pressure, Temperature, Volume as Room};
use echo_light::integrator::extended::volume::VolumeEmission;
use echo_light::integrator::{Material, Primitive};
use echo_thermo::kinetic::adiabatic::{
    ideal_gas_adiabatic_pressure, ideal_gas_adiabatic_temperature,
};
#[cfg(test)]
use echo_thermo::transitions::glass::vft_temperature_for_log10_viscosity;
use echo_thermo::transitions::glass::vft_viscosity;
use echo_thermo::transitions::magnetic::{curie_temperature, mean_field_magnetization};

use super::kit::{
    BACKDROP, Desk, SEED, ZERO, along, can, clear, moved, paint, panel, plain, smooth, solid,
    still, text, white,
};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{glow, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, stuff};

// ---------------------------------------------------------------- blown glass

/// State of a hollow ball of glass while air is pressed into it.
#[derive(Clone, Copy)]
pub(super) struct Blown {
    /// Outer radius, m.
    pub(super) outer: f64,
    /// Inner radius, m.
    pub(super) inner: f64,
    /// Temperature, K.
    pub(super) kelvin: f64,
}

/// Viscosity law of the glass: the three numbers of Vogel, Fulcher and Tammann.
#[derive(Clone, Copy)]
pub(super) struct Law {
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) t0: f64,
}

impl Law {
    fn of(cx: &Cx) -> Result<Self, String> {
        Ok(Self {
            a: cx.si("thermo.glass.a")?,
            b: cx.si("thermo.glass.b")?,
            t0: cx.si("thermo.glass.t0")?,
        })
    }

    fn viscosity(self, kelvin: f64) -> Result<f64, String> {
        // Below the transition it no longer flows in the time of the work.
        let t = kelvin.max(self.t0 + 120.0);
        vft_viscosity(
            self.a,
            Temperature::new(self.b),
            Temperature::new(self.t0),
            Temperature::new(t),
        )
        .map(|x| x.value())
        .map_err(text)
    }

    /// Temperature (K) of the viscosity 10¹² Pa s, where the glass is called solid.
    ///
    /// Terms: PH-06-027
    #[cfg(test)]
    pub(super) fn transition(self) -> Result<f64, String> {
        vft_temperature_for_log10_viscosity(
            self.a,
            Temperature::new(self.b),
            Temperature::new(self.t0),
            12.0,
        )
        .map(|t| t.value())
        .map_err(text)
    }
}

/// Glass of the volume `body` (m³) around a hollow of the radius `hollow`, blown with `push` Pa from `kelvin`
/// for `seconds`. A thick shell of a viscous liquid opens as `dR/dt = P R / (4 η (1 − R³/S³))` (R inside, S
/// outside), and it loses heat by radiation from its outer face.
///
/// Terms: PH-06-027
pub(super) fn blow(
    law: Law,
    sigma: f64,
    (body, hollow): (f64, f64),
    push: f64,
    kelvin: f64,
    seconds: f64,
) -> Result<Blown, String> {
    // Density, heat and emissivity of hot soda-lime glass: typical, unverified.
    let (rho, c, dull) = (2450.0, 1350.0, 0.85);
    let shell = 3.0 * body / (4.0 * PI);
    let (mut r, mut t) = (hollow, kelvin);
    let n = 4000;
    let dt = seconds / f64::from(n);
    for _ in 0..n {
        let s = (r.powi(3) + shell).cbrt();
        let rate = push * r / (4.0 * law.viscosity(t)? * (1.0 - (r / s).powi(3)));
        // The surface of the bubble pulls it together.
        let hold = 2.0 * 0.3 * (1.0 / r + 1.0 / s) / push;
        // He stops before the wall gets thinner than 0.8 mm.
        if s - r > 0.8e-3 {
            r += rate * (1.0 - hold).max(0.0) * dt;
        }
        t -= dull * sigma * (t.powi(4) - 300f64.powi(4)) * 4.0 * PI * s * s / (rho * c * body) * dt;
    }
    Ok(Blown {
        outer: (r.powi(3) + shell).cbrt(),
        inner: r,
        kelvin: t,
    })
}

fn glass_blowing(cx: &Cx) -> Result<Parts, String> {
    let law = Law::of(cx)?;
    let body = cx.get("glass") * 1e-3 / 2450.0;
    let state = blow(
        law,
        cx.si("const.sigma_SB")?,
        (body, 0.009),
        cx.get("breath"),
        cx.get("start") + ZERO,
        cx.time,
    )?;
    // Axis of the pipe along x, a little downwards; the glass hangs at its right end.
    let tilt: f64 = -0.07;
    let (s, c) = tilt.sin_cos();
    let mouth = v(-0.045, 0.30, 0.0);
    let axis = v(c, s, 0.0);
    // Along the axis: the neck at the pipe, then the ball. It is a little longer than wide: the pipe is held
    // down and swung.
    let (pipe, bore) = (0.0095, 0.0032);
    let (big, small) = (state.outer, state.inner);
    let long = 1.18;
    let mid = long * big + 0.012;
    // Radius of a face at the distance x from the mouth, for a ball of the radius r and a neck of the
    // radius q.
    let face = |r: f64, q: f64, x: f64| {
        let d = (x - mid) / (long * r);
        let ball = r * (1.0 - d * d).max(0.0).sqrt();
        let neck = q * (1.0 - smooth(mid - 0.75 * long * r, mid, x));
        // Rounded seam.
        let k = 0.010;
        let t = (k - (ball - neck).abs()).max(0.0) / k;
        ball.max(neck) + 0.25 * k * t * t * (1.0 - smooth(mid - 0.2 * r, mid, x))
    };
    let profile = |r: f64, q: f64, from: f64| -> Vec<(f64, f64)> {
        let end = mid + long * r;
        (0..=140)
            .map(|i| {
                // Close steps at the round end.
                let t = (0.5 * PI * f64::from(i) / 140.0).sin();
                let x = from + (end - from) * t;
                (if i == 140 { 0.0 } else { face(r, q, x) }, x)
            })
            .collect()
    };
    let place = |s: Surf| along(s, mouth, axis);
    let skin = profile(big, pipe + 0.0045, 0.0);
    let hollow = profile(small, bore, -0.004);
    let clear_glass = still("N-BK7")?;
    let turn = |line: &[(f64, f64)]| {
        // Axis coordinate grows with the profile, as for a lathe that starts at its foot.
        Surf::lathe(line, 160)
    };
    let mut parts = vec![place(turn(&skin)).round(clear(clear_glass.clone(), None, None))?];
    // Bottom ring where the glass sits on the pipe.
    let mut ring = vec![
        (pipe, -0.014),
        (pipe + 0.0030, -0.013),
        (pipe + 0.0044, -0.008),
    ];
    ring.push(skin[0]);
    parts.push(place(turn(&ring)).round(clear(clear_glass.clone(), None, None))?);
    parts.push(place(turn(&hollow)).round(clear(plain(1.0), Some(clear_glass), None))?);
    // Hot glass absorbs a little light and gives the glow of its temperature. It is hottest in the thick end
    // and cools where the pipe carries heat away.
    let (lo, hi) = (
        mouth - v(0.03, long * big + 0.03, big + 0.03),
        mouth + v(mid + long * big + 0.02, big + 0.03, big + 0.03),
    );
    let heat = state.kelvin;
    let shape = |p: V| {
        let d = p - mouth;
        let x = d.dot(axis);
        (x, (d - axis * x).norm())
    };
    let within = |p: V| {
        let (x, q) = shape(p);
        if x < -0.012 {
            return false;
        }
        q < face(big, pipe + 0.0045, x) - 2e-4
            && (q > face(small, bore, x) + 2e-4 || x > mid + long * small)
    };
    let share = tabulate(lo, hi, 190, |p| if within(p) { 1.0 } else { 0.0 })?;
    let kelvin = tabulate(lo, hi, 90, |p| {
        let (x, _) = shape(p);
        let near = 1.0 - smooth(-0.01, 0.9 * mid, x);
        let far = smooth(mid, mid + long * big, x);
        heat * (1.0 - 0.17 * near + 0.025 * far)
    })?;
    let dim = cx.get("absorb");
    let volumes = vec![
        cloud(share, flat(dim), flat(0.0), phases::hg(0.0)?)?
            .with_emission(VolumeEmission::Thermal(Arc::new(kelvin), cx.planck()?)),
    ];
    // Pipe with scale near the glass, on a rest with two rollers.
    let start = mouth + axis * -1.05;
    let mut tube = Surf::lathe(&[(pipe, 0.0), (pipe, 1.052)], 64);
    tube.add(Surf::lathe(&[(pipe, 1.052), (bore, 1.052)], 64));
    parts.push(along(tube, start, axis).round(metal("Fe", 0.28)?)?);
    let rest = mouth + axis * -0.30;
    let mut iron = Vec::new();
    for side in [-1.0, 1.0] {
        let at = rest + v(0.0, -pipe - 0.0085, side * 0.0135);
        for part in can(0.0125, -0.010, 0.010, 0.001, 48) {
            iron.push(along(part, at, axis));
        }
        for x in [-0.013, 0.013] {
            iron.push(Surf::block(
                at + v(x - 0.002, -0.05, -0.008),
                at + v(x + 0.002, 0.006, 0.008),
                0.0006,
            ));
        }
    }
    iron.push(Surf::block(
        rest + v(-0.022, -0.072, -0.030),
        rest + v(0.022, -0.055, 0.030),
        0.002,
    ));
    iron.push(Surf::tube(
        &[rest + v(0.0, -0.07, 0.0), rest + v(0.0, -0.45, 0.0)],
        32,
        |_| 0.013,
    ));
    parts.push(solid(iron, stuff::glaze([0.06, 0.058, 0.056], 0.45, 501)?)?);
    if cx.get("backdrop") >= 0.5 {
        workshop(cx, &mut parts)?;
    }
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

/// Brick furnace with a round glowing mouth, in the dim light of a workshop.
fn workshop(cx: &Cx, parts: &mut Vec<Primitive>) -> Result<(), String> {
    let z = -0.85;
    let (cx0, cy0, r) = (-0.40, 0.47, 0.16);
    // Wall of bricks with a round hole.
    let far = 3.0;
    let wall = Surf::grid(160, 24, true, |u, w| {
        let a = 2.0 * PI * u;
        let (s, c) = a.sin_cos();
        let edge = far / s.abs().max(c.abs());
        let q = r + 0.05 + (edge - r - 0.05) * w * w;
        v(cx0 + q * c, cy0 + q * s, z)
    });
    let mut wall = wall;
    let facing = wall.t.first().map(|t| {
        let [a, b, c] = t.map(|i| wall.v[i as usize]);
        (b - a).cross(c - a).z
    });
    if facing.is_some_and(|n| n < 0.0) {
        wall.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    parts.push(wall.with(stuff::bricks(511)?)?);
    // Ring of cast refractory and the hot inside.
    let ring = Surf::lathe(
        &[
            (r + 0.055, 0.0),
            (r + 0.055, 0.030),
            (r + 0.045, 0.040),
            (r + 0.010, 0.040),
            (r, 0.030),
            (r, -0.30),
        ],
        120,
    );
    let at = v(cx0, cy0, z);
    let hot = echo_light::integrator::extended::ScalarField::Axial {
        origin: at + v(0.0, 0.0, 0.04),
        axis: v(0.0, 0.0, -1.0),
        step: 0.02,
        values: (0..=20)
            .map(|i| 700.0 + (cx.get("furnace") + ZERO - 700.0) * smooth(0.0, 5.0, f64::from(i)))
            .collect::<Vec<f64>>()
            .into(),
    };
    parts.push(
        along(ring, at, v(0.0, 0.0, 1.0))
            .with(stuff::concrete(512)?.with_thermal(glow(cx, hot)?))?,
    );
    let back = Surf::lathe(&[(r + 0.02, -0.28), (0.0, -0.28)], 60);
    parts.push(along(back, at, v(0.0, 0.0, 1.0)).with(
        Material::lambertian(flat(0.2)).with_thermal(glow(
            cx,
            echo_light::integrator::extended::ScalarField::Uniform(cx.get("furnace") + ZERO),
        )?),
    )?);
    // Floor and a lamp high above.
    let floor = Surf::cuboid(v(-3.0, -0.75, z), v(3.0, -0.70, 3.0));
    parts.push(floor.with(stuff::concrete(513)?)?);
    let lamp = cx.get("lamp");
    parts.push(panel(
        v(1.1, 2.1, 0.9),
        v(0.0, 0.0, 0.5),
        v(0.45, 0.0, 0.0),
        white(lamp),
    )?);
    parts.push(panel(
        v(-0.5, 1.6, 2.6),
        v(1.6, 0.0, 0.0),
        v(0.0, 1.0, 0.0) * -1.0,
        white(0.05 * lamp),
    )?);
    Ok(())
}

pub(super) const GLASS_BLOWING: Phenomenon = Phenomenon {
    id: "glass_blowing",
    label: "吹きガラス",
    group: Group::Fire,
    terms: &["PH-06-027"],
    about: "千度ほどのガラスを竿の先で吹く。ふくらむ速さは粘性の球殻の式、粘度は VFT の式、冷え方は表面からの放射で計算する。冷えると粘度が何桁も上がり、息を吹き続けても形が止まる。光るのは温度の熱放射で、熱いガラスの吸収係数、比熱、放射率は代表値（unverified）。縦長の割合、首の形、首が冷える割合は決まった形。壁が 0.8 mm より薄くなる前に息を止める。竿は回しているので垂れないとする",
    inputs: &[
        input("start", "はじめの温度", "°C", 1000.0, 700.0, 1300.0),
        input("breath", "息の圧力", "Pa", 300.0, 100.0, 6000.0),
        input("glass", "ガラスの量", "g", 260.0, 60.0, 800.0),
        input("absorb", "熱いガラスの吸収係数", "1/m", 25.0, 0.0, 300.0),
        input("furnace", "炉の温度", "°C", 1050.0, 600.0, 1400.0),
        input("lamp", "工房の明かりの輝度", "cd/m²", 9000.0, 0.0, 50000.0),
        BACKDROP,
    ],
    duration: Some(40.0),
    view: View::new([0.14, 0.36, 0.50], [-0.015, 0.310, 0.0], 30.0, Light::Void),
    build: glass_blowing,
};

// ---------------------------------------------------------------- magnet

/// Course of an iron bob that a magnet holds beside its place of rest while a flame heats it.
pub(super) struct Release {
    /// Temperature, K.
    pub(super) kelvin: f64,
    /// Angle from the vertical, rad; positive towards the magnet.
    pub(super) angle: f64,
}

/// `reach` is the angle at the magnet, `grip` the pull there at 0 K over the force that brings the bob back,
/// `swing` the angular frequency of the free pendulum. `gain` (K/s) is the heating of the cold bob in the
/// flame of `flame` K. The pull goes with the square of the magnetization.
///
/// Terms: PH-06-029
pub(super) fn release(
    curie: f64,
    (reach, grip, swing): (f64, f64, f64),
    (flame, gain): (f64, f64),
    seconds: f64,
) -> Result<Release, String> {
    let share = |t: f64| -> Result<f64, String> {
        Ok(
            mean_field_magnetization(Temperature::new(t), Temperature::new(curie))
                .map_err(text)?
                .powi(2),
        )
    };
    let cold = share(293.0)?;
    let (mut t, mut a, mut w) = (293.0f64, reach, 0.0f64);
    let steps = (seconds / 2e-3).ceil().max(1.0) as u32;
    let dt = seconds / f64::from(steps);
    let mut free = false;
    for _ in 0..steps {
        let near = (-((a - reach) / (0.45 * reach)).powi(2)).exp();
        // Radiation takes a part of the heat; outside of the flame the bob cools.
        let lost = gain * 0.45 * ((t / 1200.0).powi(4) - (293.0f64 / 1200.0).powi(4));
        t += dt * (gain * near * (flame - t) / (flame - 293.0) - lost);
        let p = share(t)?;
        if free {
            // The pull falls off steeply with the distance.
            let far = 1.0 + 6.0 * ((reach - a) / reach).max(0.0);
            let force = swing * swing * (-a + reach * grip * p / cold / far.powi(4));
            w += dt * (force - 0.5 * w);
            a += dt * w;
            if a >= reach {
                (a, w, free) = (reach, 0.0, false);
            }
        } else if grip * p / cold < 1.0 {
            free = true;
        }
    }
    Ok(Release {
        kelvin: t,
        angle: a,
    })
}

/// Half the thickness of the iron disc, m.
const HALF: f64 = 0.0016;

/// Bar with a rectangular section along a path that lies level: half width `w`, half height `h`.
fn bar(path: &[V], w: f64, h: f64) -> Vec<Surf> {
    let n = path.len();
    let across = |i: usize| {
        let t = (path[(i + 1).min(n - 1)] - path[i.max(1) - 1]).normalized();
        v(-t.z, 0.0, t.x)
    };
    let at = |u: f64| ((u * (n - 1) as f64).round() as usize).min(n - 1);
    let face = |a: (f64, f64), b: (f64, f64)| {
        Surf::grid(n - 1, 1, false, |u, q| {
            let i = at(u);
            let (x, y) = (a.0 + (b.0 - a.0) * q, a.1 + (b.1 - a.1) * q);
            path[i] + across(i) * x + v(0.0, y, 0.0)
        })
    };
    let mut out = vec![
        face((w, -h), (w, h)),
        face((w, h), (-w, h)),
        face((-w, h), (-w, -h)),
        face((-w, -h), (w, -h)),
    ];
    for (i, flip) in [(0, false), (n - 1, true)] {
        let s = Surf::grid(1, 1, false, |u, q| {
            let u = if flip { 1.0 - u } else { u };
            path[i] + across(i) * (w * (1.0 - 2.0 * u)) + v(0.0, h * (2.0 * q - 1.0), 0.0)
        });
        out.push(s);
    }
    out
}

fn curie_release(cx: &Cx) -> Result<Parts, String> {
    let curie = curie_temperature(
        cx.si("thermo.magnetic.coordination")?,
        cx.param::<Energy>("thermo.magnetic.exchange")?,
        cx.si("const.k_B")?,
    )
    .map_err(text)?
    .value()
        * cx.si("thermo.magnetic.tc_scale")?;
    let g = cx.si("env.planet.surface_gravity")?;
    let long: f64 = 0.17;
    let reach = 0.20;
    let state = release(
        curie,
        (reach, cx.get("grip"), (g / long).sqrt()),
        (1950.0, cx.get("gain")),
        cx.time,
    )?;
    // The bob hangs in the flame while it is held: that place is x = 0.
    let bob_y = 0.128;
    let pivot = v(long * f64::sin(reach), bob_y + long * f64::cos(reach), 0.0);
    let (s, c) = state.angle.sin_cos();
    let hang = v(-s, -c, 0.0);
    let bob = pivot + hang * long;
    let mut parts = super::kit::burner(cx, v(0.0, 0.0, 0.0))?;
    // Bob: an iron disc of 3 mm seen from its edge by the magnet.
    let kelvin = echo_light::integrator::extended::ScalarField::Uniform(state.kelvin);
    let hot =
        |m: Material| -> Result<Material, String> { Ok(m.with_thermal(glow(cx, kelvin.clone())?)) };
    let side = v(c, -s, 0.0);
    let disc: Vec<Surf> = can(0.0085, -HALF, HALF, 0.0003, 64)
        .into_iter()
        .map(|p| along(p, bob, side))
        .collect();
    // Scale covers iron that has been in a flame.
    parts.primitives.push(solid(
        disc,
        hot(stuff::glaze([0.085, 0.08, 0.082], 0.5, 521)?)?,
    )?);
    let wire = Surf::tube(
        &[
            bob - hang * 0.0083 + side * 0.0004,
            bob - hang * 0.05,
            pivot,
        ],
        10,
        |_| 0.00032,
    );
    parts.primitives.push(wire.round(metal("Fe", 0.2)?)?);
    let hook: Vec<V> = (0..=30)
        .map(|i| {
            let a = 2.0 * PI * f64::from(i) / 30.0;
            pivot + v(0.0, 0.0024 * a.cos() + 0.0014, 0.0024 * a.sin())
        })
        .collect();
    parts
        .primitives
        .push(Surf::tube(&hook, 8, |_| 0.0005).round(metal("Fe", 0.2)?)?);
    // Horseshoe magnet that lies level, poles beside the bob.
    let gap = 0.0016;
    let tip = -gap - HALF;
    let (arm, half) = (0.055, 0.0135);
    let y = bob_y;
    let line = |from: f64| -> Vec<V> {
        let mut p: Vec<V> = Vec::new();
        for i in 0..=6 {
            let x = tip - from - (arm - from) * f64::from(i) / 6.0;
            p.push(v(x, y, half));
        }
        for i in 1..24 {
            let a = PI * f64::from(i) / 24.0;
            p.push(v(tip - arm - half * a.sin(), y, half * a.cos()));
        }
        for i in 0..=6 {
            let x = tip - arm + (arm - from) * f64::from(i) / 6.0;
            p.push(v(x, y, -half));
        }
        p
    };
    parts.primitives.push(solid(
        bar(&line(0.012), 0.0055, 0.0065),
        paint([0.50, 0.016, 0.012], 0.12)?,
    )?);
    let mut poles = Vec::new();
    for z in [-half, half] {
        poles.push(Surf::block(
            v(tip - 0.0121, y - 0.0063, z - 0.0053),
            v(tip, y + 0.0063, z + 0.0053),
            0.0004,
        ));
    }
    parts.primitives.push(solid(poles, metal("Fe", 0.2)?)?);
    // Block of wood that carries the magnet, and a stand with an arm for the wire.
    let mut wood = Surf::block(v(-0.092, 0.0, -0.024), v(-0.046, y - 0.0066, 0.024), 0.0015);
    wood.add(Surf::block(
        v(-0.110, 0.0, -0.032),
        v(-0.030, 0.010, 0.032),
        0.0015,
    ));
    parts.primitives.push(wood.with(stuff::pine(0.25, 522)?)?);
    let post = v(0.110, 0.0, -0.030);
    let mut rod = Vec::new();
    rod.extend(
        can(0.005, 0.010, pivot.y + 0.045, 0.0008, 40)
            .into_iter()
            .map(|p| moved(p, post)),
    );
    let tipped = v(pivot.x, pivot.y + 0.0042, 0.0);
    let back = v(post.x, tipped.y, post.z);
    let way = (tipped - back).normalized();
    rod.push(Surf::tube(
        &[
            tipped + way * 0.006,
            (tipped + back) * 0.5,
            back - way * 0.022,
        ],
        24,
        |_| 0.0028,
    ));
    parts.primitives.push(solid(rod, metal("Fe", 0.12)?)?);
    let mut iron = Surf::block(
        back - v(0.010, 0.010, 0.010),
        back + v(0.010, 0.010, 0.010),
        0.002,
    );
    iron.add(Surf::block(
        v(0.055, 0.0, -0.075),
        v(0.175, 0.010, 0.030),
        0.002,
    ));
    parts
        .primitives
        .push(iron.with(stuff::glaze([0.05, 0.065, 0.06], 0.4, 523)?)?);
    let mut desk = Desk::new()?;
    desk.wall = [0.12, 0.13, 0.14];
    desk.back = 0.6;
    let lamp = cx.get("lamp");
    desk.nits = (lamp, 0.35 * lamp);
    desk.around(cx, parts)
}

pub(super) const CURIE_RELEASE: Phenomenon = Phenomenon {
    id: "curie_release",
    label: "熱すると磁石から離れる鉄",
    group: Group::Electric,
    terms: &["PH-06-029"],
    about: "磁石に引かれて斜めに吊られた鉄の円板を炎で熱する。キュリー温度に近づくと磁化が急に消えて引く力がなくなり、円板は離れて振り子のように戻る。冷えれば磁化は戻る。キュリー温度と磁化は平均場の式、離れてからは振り子の運動。引く力は磁化の 2 乗に比例し、距離で減る形と、熱の入り方は仮定。円板の赤い光は温度の熱放射",
    inputs: &[
        input(
            "grip",
            "冷たいときの引く力（戻る力との比）",
            "1",
            9.0,
            1.5,
            100.0,
        ),
        input("gain", "炎に入れた直後の温まり", "K/s", 38.0, 5.0, 400.0),
        input("lamp", "窓の明かりの輝度", "cd/m²", 260.0, 0.0, 20000.0),
        BACKDROP,
    ],
    duration: Some(64.0),
    view: View::new([0.20, 0.215, 0.36], [0.004, 0.150, 0.0], 25.0, Light::Void),
    build: curie_release,
};

// ---------------------------------------------------------------- fire piston

/// Temperature (K) and pressure (Pa) of air at 20 °C and one atmosphere, squeezed quickly to `1/ratio` of its
/// volume.
///
/// Terms: PH-06-041
pub(super) fn squeezed(gamma: f64, ratio: f64) -> Result<(f64, f64), String> {
    let (a, b) = (Room::new(ratio), Room::new(1.0));
    let t = ideal_gas_adiabatic_temperature(Temperature::new(293.15), a, b, gamma).map_err(text)?;
    let p = ideal_gas_adiabatic_pressure(Pressure::new(101_325.0), a, b, gamma).map_err(text)?;
    Ok((t.value(), p.value()))
}

fn fire_syringe(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let gamma = cx.si("thermo.adiabatic.gamma")?;
    let full = cx.get("ratio");
    let (bore, out, tall) = (0.0050, 0.0125, 0.105);
    let base = 0.014;
    let room = tall - 0.012;
    // The hand drives the piston down in 60 ms and holds it.
    let push = smooth(0.0, 0.06, cx.time);
    let gap = room * (1.0 - (1.0 - 1.0 / full) * push);
    let (hot, _) = squeezed(gamma, room / gap)?;
    let lit = cx.get("spark") + ZERO;
    // Moment at which the air passes the temperature where cotton lights.
    let need = (lit / 293.15).powf(1.0 / (gamma - 1.0));
    let burning = if need < full {
        let depth = (1.0 - 1.0 / need) / (1.0 - 1.0 / full);
        let (mut a, mut b) = (0.0, 0.06);
        for _ in 0..50 {
            let m = 0.5 * (a + b);
            if smooth(0.0, 0.06, m) < depth {
                a = m;
            } else {
                b = m;
            }
        }
        let age = cx.time - a;
        if age > 0.0 {
            smooth(0.0, 0.006, age) * (-(age / 0.045).powi(2)).exp()
        } else {
            0.0
        }
    } else {
        0.0
    };
    // Cylinder of clear acrylic: a thick wall with a round bottom inside.
    let acrylic = plain(1.49);
    let faces: Vec<Vec<(f64, f64)>> = vec![
        vec![(0.0, base), (out - 0.0006, base)],
        vec![(out - 0.0006, base), (out, base + 0.0006)],
        vec![(out, base + 0.0006), (out, base + tall - 0.0006)],
        vec![(out, base + tall - 0.0006), (out - 0.0006, base + tall)],
        vec![(out - 0.0006, base + tall), (bore + 0.0006, base + tall)],
        vec![(bore + 0.0006, base + tall), (bore, base + tall - 0.0006)],
        vec![(bore, base + tall - 0.0006), (bore, base + 0.0125)],
        vec![(bore, base + 0.0125), (bore - 0.0005, base + 0.012)],
        vec![(bore - 0.0005, base + 0.012), (0.0, base + 0.012)],
    ];
    let mut parts = vec![solid(
        faces.iter().map(|f| Surf::lathe(f, 96)).collect(),
        clear(acrylic, None, None),
    )?];
    // Piston rod with two rubber rings and a round knob.
    let foot = base + 0.012 + gap;
    let q = bore - 0.00025;
    let mut steel = Vec::new();
    for line in [
        vec![(0.0, foot), (q - 0.0004, foot)],
        vec![(q - 0.0004, foot), (q, foot + 0.0004)],
        vec![(q, foot + 0.0004), (q, foot + 0.0024)],
        vec![(q, foot + 0.0024), (q - 0.0012, foot + 0.0024)],
        vec![(q - 0.0012, foot + 0.0024), (q - 0.0012, foot + 0.0046)],
        vec![(q - 0.0012, foot + 0.0046), (q, foot + 0.0046)],
        vec![(q, foot + 0.0046), (q, foot + 0.0070)],
        vec![(q, foot + 0.0070), (q - 0.0014, foot + 0.0078)],
        vec![
            (q - 0.0014, foot + 0.0078),
            (q - 0.0014, foot + room + 0.010),
        ],
    ] {
        steel.push(Surf::lathe(&line, 64));
    }
    parts.push(solid(steel, metal("Fe", 0.10)?)?);
    let ring: Vec<V> = (0..=80)
        .map(|i| {
            let a = 2.0 * PI * f64::from(i) / 80.0;
            v(
                (bore - 0.0011) * a.cos(),
                foot + 0.0035,
                (bore - 0.0011) * a.sin(),
            )
        })
        .collect();
    parts.push(Surf::tube(&ring, 12, |_| 0.00108).round(paint([0.02; 3], 0.4)?)?);
    let knob_y = foot + room + 0.010;
    let knob = [
        (0.0045, knob_y - 0.001),
        (0.0125, knob_y),
        (0.0165, knob_y + 0.004),
        (0.0175, knob_y + 0.010),
        (0.0160, knob_y + 0.016),
        (0.0110, knob_y + 0.0205),
        (0.0, knob_y + 0.0225),
    ];
    parts.push(Surf::lathe(&knob, 96).round(paint([0.025, 0.025, 0.028], 0.12)?)?);
    // Foot of anodized metal.
    let stand = [
        vec![(0.0, 0.0), (0.030, 0.0)],
        vec![(0.030, 0.0), (0.031, 0.001)],
        vec![(0.031, 0.001), (0.031, 0.006)],
        vec![(0.031, 0.006), (0.030, 0.007)],
        vec![(0.030, 0.007), (out + 0.004, 0.0085)],
        vec![(out + 0.004, 0.0085), (out + 0.004, base + 0.003)],
        vec![(out + 0.004, base + 0.003), (out + 0.003, base + 0.004)],
        vec![(out + 0.003, base + 0.004), (out + 0.0002, base + 0.004)],
    ];
    parts.push(solid(
        stand.iter().map(|f| Surf::lathe(f, 96)).collect(),
        stuff::glaze([0.03, 0.05, 0.11], 0.25, 531)?,
    )?);
    // Tuft of cotton: loose fibres; the flash burns it.
    let left = if burning > 0.0 || (need < full && cx.time > 0.05) {
        0.35
    } else {
        1.0
    };
    let rng = echo_core::rng::Rng::new(seed, 0xC077);
    let mut tuft = Surf::default();
    for i in 0..(260.0 * left) as u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let r = 0.0032 * u(0).sqrt();
        let a = 2.0 * PI * u(1);
        let c = v(
            r * a.cos(),
            base + 0.0122 + 0.0032 * u(2) * (1.0 - (r / 0.0036).powi(2)),
            r * a.sin(),
        );
        let path: Vec<V> = (0..10)
            .map(|k| {
                let t = 0.0045 * (f64::from(k) / 9.0 - 0.5);
                let d = |s: u64| noise(seed + s, v(t * 500.0, f64::from(i) * 3.7, 0.0), 2);
                let p = c
                    + v(t * (7.0 * u(3)).cos(), 0.0, t * (7.0 * u(3)).sin())
                    + v(d(1), 0.5 * d(2), d(3)) * 0.0011;
                let w = p.x.hypot(p.z).max(1e-9);
                let k = (w.min(bore - 0.0003)) / w;
                v(p.x * k, p.y.max(base + 0.0121), p.z * k)
            })
            .collect();
        tuft.add(Surf::tube(&path, 5, |_| 0.000028));
    }
    parts.push(tuft.with(crate::surfaces::matte([0.86, 0.85, 0.82]))?);
    let mut volumes = Vec::new();
    if burning > 1e-3 {
        // Yellow flame of the cotton that fills the squeezed air.
        let (lo, hi) = (
            v(-bore, base + 0.012, -bore),
            v(bore, base + 0.012 + gap, bore),
        );
        let inside = |p: V| p.x.hypot(p.z) < bore - 0.0002;
        let folds = |p: V| {
            0.5 + 0.8
                * noise(
                    seed + 9,
                    v(p.x * 420.0, p.y * 260.0 - 30.0 * cx.time, p.z * 420.0),
                    3,
                )
        };
        let ppm = cx.get("soot") * 1e-6 * burning;
        let share = tabulate(lo, hi, 70, |p| {
            if inside(p) {
                ppm * folds(p).max(0.0)
            } else {
                0.0
            }
        })?;
        let kelvin = tabulate(lo, hi, 40, |p| {
            1450.0 + 0.35 * hot + 260.0 * folds(p).clamp(0.0, 1.0)
        })?;
        volumes.push(crate::fire::sooty(cx, share, kelvin)?);
    }
    let mut desk = Desk::new()?;
    desk.wood = stuff::walnut(0.4, 532)?;
    desk.wall = [0.07, 0.075, 0.085];
    desk.back = 0.5;
    let lamp = cx.get("lamp");
    desk.nits = (lamp, 0.35 * lamp);
    desk.around(
        cx,
        Parts {
            primitives: parts,
            volumes,
            ..Parts::default()
        },
    )
}

pub(super) const FIRE_SYRINGE: Phenomenon = Phenomenon {
    id: "fire_syringe",
    label: "押し縮めた空気で光る圧気発火器",
    group: Group::Fire,
    terms: &["PH-06-041"],
    about: "透明な筒の空気をピストンで一気に押し縮めると、熱が逃げる間がなく温度が上がり、底の綿が一瞬燃えて光る。温度は断熱圧縮の式で、綿の発火温度を超えたときだけ光る。押す速さ、光の続く時間、すすの量と炎の温度は代表値（unverified）。綿の繊維の形は乱数。学校の実験の見た目だけを扱う",
    inputs: &[
        input("ratio", "体積の比（前÷後）", "1", 18.0, 1.5, 30.0),
        input("spark", "綿の発火する温度", "°C", 407.0, 150.0, 600.0),
        input("soot", "すすの量", "ppm", 14.0, 0.0, 100.0),
        input("lamp", "窓の明かりの輝度", "cd/m²", 220.0, 0.0, 20000.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(0.14),
    view: View::new([0.03, 0.095, 0.30], [0.0, 0.068, 0.0], 26.0, Light::Void),
    build: fire_syringe,
};
