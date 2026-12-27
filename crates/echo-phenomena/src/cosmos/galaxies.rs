//! A spiral galaxy and two galaxies that pass each other.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Frequency, Length, Mass};
use echo_cosmos::cosmology::{
    comoving_distance, critical_density, nfw_from_mass_concentration, nfw_velocity,
};
use echo_light::integrator::extended::{ToLocal, Volume, VolumeEmission};
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use super::{PC, SUN_MASS, YEAR, body_shape, dust, field_stars, glowing, grid, lines, text};
use crate::fields::cloud;
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::{Cx, Parts, flat, phases};

const KPC: f64 = 1e3 * PC;
const MPC: f64 = 1e6 * PC;
/// Luminosity of the Sun, W (IAU 2015 B3).
const SUN_LUMINOSITY: f64 = 3.828e26;

/// A galaxy like M51 at 10 Mpc (8.6 Mpc, McQuinn et al. 2016; unverified).
pub(super) const SPIRAL_VIEW: View = View::new([0.0, 0.0, 10.0 * MPC], [0.0; 3], 0.21, Light::Void);
/// Two galaxies at 30 Mpc, seen from 30° above the plane of their orbit.
pub(super) const COLLISION_VIEW: View =
    View::new([0.0, -15.0 * MPC, 25.98 * MPC], [0.0; 3], 0.26, Light::Void);

/// Gravitational constant from the parameters.
fn big_g(cx: &Cx) -> Result<f64, String> {
    cx.si("const.G")
}

/// Masses of the disc and the bulge of stars (5e10 and 1e10 M☉, like the Milky Way; Bland-Hawthorn &
/// Gerhard 2016; unverified) and the scale of the bulge, m.
const DISC_MASS: f64 = 5e10 * SUN_MASS;
const BULGE_MASS: f64 = 1e10 * SUN_MASS;
const BULGE_SCALE: f64 = 0.6 * KPC;

/// Circular speed (m/s) at the radius `r` of a galaxy with an exponential disc of the scale `rd`, a
/// Hernquist bulge and an NFW halo of the mass `halo` (kg). The disc is taken as a sphere of the same
/// enclosed mass, which is good to some ten per cent.
pub(super) fn rotation(cx: &Cx, r: f64, rd: f64, halo: f64) -> Result<f64, String> {
    let g = big_g(cx)?;
    let x = r / rd;
    let disc = g * DISC_MASS * (1.0 - (1.0 + x) * (-x).exp()) / r;
    let bulge = g * BULGE_MASS * r / (r + BULGE_SCALE).powi(2);
    let dark = if halo > 0.0 {
        let rho = critical_density(Frequency::new(cx.si("cosmos.cosmology.h0")?), g)
            .map_err(text)?
            .value();
        let c = cx.si("cosmos.cosmology.dm_concentration")?;
        let (rho_s, r_s) = nfw_from_mass_concentration(Mass::new(halo), c, rho).map_err(text)?;
        nfw_velocity(Length::new(r), rho_s, r_s, g)
            .map_err(text)?
            .value()
            .powi(2)
    } else {
        0.0
    };
    Ok((disc + bulge + dark).sqrt())
}

/// Spiral galaxy.
pub(super) fn spiral_galaxy(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rd = cx.get("scale") * KPC;
    let halo = cx.get("halo") * 1e12 * SUN_MASS;
    let arms = cx.count("arms").max(1) as f64;
    let pitch = cx.get("pitch").to_radians();
    let t = cx.time * 1e7 * YEAR;
    // Angular speeds on a table of radii; the pattern turns with the gas at three disc scales
    // (corotation; unverified).
    let table: Vec<f64> = (0..=200)
        .map(|i| {
            let r = (f64::from(i) + 0.5) * 0.04 * rd;
            rotation(cx, r, rd, halo).map(|v| v / r)
        })
        .collect::<Result<_, _>>()?;
    let omega = |r: f64| table[((r / (0.04 * rd)) as usize).min(200)];
    let pattern = omega(3.0 * rd);
    // Arms: logarithmic spirals that trail. Stars and gas turn towards −φ.
    let arm = |r: f64, phi: f64, shift: f64, sharp: i32| -> f64 {
        let along = (r.max(0.2 * rd) / rd).ln() / pitch.tan();
        let a = arms * (phi + pattern * t - along - shift);
        (0.5 + 0.5 * a.cos()).powi(sharp)
    };
    let l_disc = 2.0e10 * SUN_LUMINOSITY;
    let l_bulge = 0.5e10 * SUN_LUMINOSITY;
    let l_young = 0.4e10 * SUN_LUMINOSITY;
    // Discs end at some four scale lengths (van der Kruit & Searle 1981; unverified).
    let end = |r: f64| 1.0 / (1.0 + ((r - 4.2 * rd) / (0.25 * rd)).exp());
    let exp_disc = |r: f64, z: f64, z0: f64| {
        (-r / rd).exp() * end(r) / (2.0 * PI * rd * rd) / (2.0 * z0 * (z / z0).cosh().powi(2))
    };
    let edge = 5.0 * rd;
    let depth = 1.2 * KPC;
    let fields = |p: V| -> [f64; 3] {
        let r = p.x.hypot(p.y);
        let phi = p.y.atan2(p.x);
        let s = p.norm();
        // Hernquist bulge.
        let bulge =
            l_bulge * BULGE_SCALE / (2.0 * PI * s.max(10.0 * PC) * (s + BULGE_SCALE).powi(3));
        let old = l_disc * exp_disc(r, p.z, 300.0 * PC) * (0.75 + 0.5 * arm(r, phi, 0.0, 2));
        // Young stars a little downstream of the arms, in clumps that the shear draws out.
        let turned = phi + omega(r) * t;
        let clumps = (0.5
            + 0.7
                * noise(
                    seed + 2,
                    v(r / KPC, 4.0 * turned.cos(), 4.0 * turned.sin()),
                    3,
                ))
        .max(0.0);
        let inner = 1.0 - (-(r / rd).powi(2)).exp();
        let young =
            l_young * exp_disc(r, p.z, 100.0 * PC) * arm(r, phi, -0.12, 10) * clumps * inner * 4.0;
        let gas = young * clumps.powi(3);
        [
            (old + bulge) / (4.0 * PI),
            young / (4.0 * PI),
            gas / (4.0 * PI),
        ]
    };
    let old = body_shape(cx, 4800.0)?;
    let blue = body_shape(cx, 12000.0)?;
    // Hα and its companions, as a share of the light of the young stars (unverified).
    let red = lines(
        &[
            (656.3, 0.35),
            (658.4, 0.12),
            (486.1, 0.12),
            (500.7, 0.05),
            (671.6, 0.05),
        ],
        8.0,
    );
    let (st, ct) = cx.get("tilt").to_radians().sin_cos();
    // From the scene into the frame of the disc.
    let tilt = ToLocal {
        linear: Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, ct, st], [0.0, -st, ct]]),
        translation: v(0.0, 0.0, 0.0),
    };
    let mut volumes: Vec<Volume> = glowing(
        (v(-edge, -edge, -depth), v(edge, edge, depth)),
        301,
        4,
        fields,
        [old, blue, red],
    )?
    .into_iter()
    .map(|w| w.placed(&tilt))
    .collect();
    // Dust in a thin layer, gathered on the inner edges of the arms: an optical depth of about one
    // across the disc near its middle (unverified).
    let amount = cx.get("dust");
    if amount > 0.0 {
        let z0 = 120.0 * PC;
        let (field, map) = grid(
            (v(-edge, -edge, -0.6 * KPC), v(edge, edge, 0.6 * KPC)),
            [301, 301, 25],
            |p| {
                let r = p.x.hypot(p.y);
                let phi = p.y.atan2(p.x);
                let lanes = 0.15 + 3.0 * arm(r, phi, 0.15, 16);
                let speck = (0.6 + 0.6 * noise(seed + 7, p * (1.0 / (0.7 * KPC)), 2)).max(0.0);
                amount * (-r / (1.5 * rd)).exp() * end(r) / (2.0 * z0 * (p.z / z0).cosh().powi(2))
                    * lanes
                    * speck
            },
        )?;
        volumes.push(dust((field, map))?.placed(&tilt));
    }
    Ok(Parts {
        primitives: field_stars(cx, &SPIRAL_VIEW, 60.0, 20.0, 120, seed)?,
        volumes,
        ..Parts::default()
    })
}

/// Acceleration towards a Plummer sphere of the mass `m` and the scale `a` at the offset `d`.
pub(super) fn plummer(g: f64, m: f64, a: f64, d: V) -> V {
    let r2 = d.dot(d) + a * a;
    d * (-g * m / (r2 * r2.sqrt()))
}

/// Course of a passage: places of the two centres at every step, and of the stars at the end.
pub(super) struct Passage {
    /// Centres at each step.
    pub centres: Vec<[V; 2]>,
    /// Stars at the end, with the galaxy they started in.
    pub stars: Vec<(V, usize)>,
    /// Radius of the discs at the start, m.
    #[cfg_attr(not(test), allow(dead_code))]
    pub disc: [f64; 2],
}

/// Two Plummer spheres of the masses `m` (kg) on a parabolic orbit with the pericentre `q` (m),
/// `before` (s) ahead of it, followed for `span` (s). Each carries a disc of `count` test stars; the
/// second disc is tilted by `tilt` (rad) against the plane of the orbit (Toomre & Toomre 1972).
pub(super) fn passage(
    g: f64,
    m: [f64; 2],
    q: f64,
    tilt: [f64; 2],
    (before, span): (f64, f64),
    count: usize,
    seed: u64,
) -> Passage {
    // Scales grow with the cube root of the mass: 3 kpc for 1e11 M☉ (unverified).
    let a = m.map(|m| 3.0 * KPC * (m / (1e11 * SUN_MASS)).cbrt());
    let soft = a[0].hypot(a[1]);
    let total = m[0] + m[1];
    // Start on the parabola at the true anomaly where it is `before` from pericentre (Barker's
    // equation), with no softening.
    let p = 2.0 * q;
    let n = (g * total / (p * p * p)).sqrt();
    let target = -n * before;
    let mut tau = 0.0f64;
    for _ in 0..60 {
        let f = 0.5 * tau + tau.powi(3) / 6.0 - target;
        tau -= f / (0.5 + 0.5 * tau * tau);
    }
    let nu = 2.0 * tau.atan();
    let r0 = p / (1.0 + nu.cos());
    let rel = v(r0 * nu.cos(), r0 * nu.sin(), 0.0);
    let speed = (g * total / p).sqrt();
    let vel = v(-nu.sin(), 1.0 + nu.cos(), 0.0) * speed;
    let w = [m[1] / total, -m[0] / total];
    let mut x = [rel * w[0], rel * w[1]];
    let mut u = [vel * w[0], vel * w[1]];
    let dt = 1.0e6 * YEAR;
    let steps = (span / dt).ceil() as usize;
    let mut centres = Vec::with_capacity(steps + 1);
    centres.push(x);
    for _ in 0..steps {
        let f = |x: &[V; 2]| {
            let d = x[0] - x[1];
            [plummer(g, m[1], soft, d), plummer(g, m[0], soft, d * -1.0)]
        };
        let k = f(&x);
        u = [u[0] + k[0] * (0.5 * dt), u[1] + k[1] * (0.5 * dt)];
        x = [x[0] + u[0] * dt, x[1] + u[1] * dt];
        let k = f(&x);
        u = [u[0] + k[0] * (0.5 * dt), u[1] + k[1] * (0.5 * dt)];
        centres.push(x);
    }
    let disc = a.map(|a| 4.0 * a);
    let rng = Rng::new(seed, 0x7007);
    let stars = (0..2 * count)
        .into_par_iter()
        .map(|i| {
            let k = i % 2;
            let uu = |j| rng.uniform_f64(i as u32, 0, j);
            // Rings with as many stars in each radius out to the edge, slightly favouring the middle.
            let r = disc[k] * (0.15 + 0.85 * uu(0).powf(0.8));
            let phi = 2.0 * PI * uu(1);
            let (st, ct) = tilt[k].sin_cos();
            let around = |p: V| v(p.x, ct * p.y - st * p.z, st * p.y + ct * p.z);
            let speed = (g * m[k] * r * r / (r * r + a[k] * a[k]).powf(1.5)).sqrt();
            let mut s = centres[0][k] + around(v(r * phi.cos(), r * phi.sin(), 0.0));
            let mut sv = u_start(&centres, k, dt) + around(v(-phi.sin(), phi.cos(), 0.0) * speed);
            for step in 0..steps {
                let acc = |s: V, c: &[V; 2]| {
                    plummer(g, m[0], a[0], s - c[0]) + plummer(g, m[1], a[1], s - c[1])
                };
                sv = sv + acc(s, &centres[step]) * (0.5 * dt);
                s = s + sv * dt;
                sv = sv + acc(s, &centres[step + 1]) * (0.5 * dt);
            }
            (s, k)
        })
        .collect();
    Passage {
        centres,
        stars,
        disc,
    }
}

/// Velocity of a centre at the start, from the first step.
fn u_start(c: &[[V; 2]], k: usize, dt: f64) -> V {
    match c.get(1) {
        Some(next) => (next[k] - c[0][k]) * (1.0 / dt),
        None => v(0.0, 0.0, 0.0),
    }
}

/// Two galaxies that pass each other.
pub(super) fn galaxy_collision(cx: &Cx) -> Result<Parts, String> {
    let g = big_g(cx)?;
    let seed = cx.count("seed") as u64;
    let m1 = cx.get("mass") * 1e11 * SUN_MASS;
    let m = [m1, m1 * cx.get("ratio")];
    let q = cx.get("peri") * KPC;
    let before = 250e6 * YEAR;
    let span = (cx.time * 20e6 * YEAR).max(1e6 * YEAR);
    let run = passage(
        g,
        m,
        q,
        [0.0, cx.get("tilt").to_radians()],
        (before, span),
        60_000,
        seed,
    );
    // Stars into a lattice of 1 kpc, smoothed over the neighbouring cells.
    let h = 1.0 * KPC;
    let lo = v(-110.0 * KPC, -110.0 * KPC, -45.0 * KPC);
    let dims = [221, 221, 91];
    let mut light = [
        vec![0.0; dims[0] * dims[1] * dims[2]],
        vec![0.0; dims[0] * dims[1] * dims[2]],
    ];
    let index = |p: V| -> Option<usize> {
        let k = [(p.x - lo.x) / h, (p.y - lo.y) / h, (p.z - lo.z) / h].map(|x| x.round());
        (0..3)
            .all(|a| k[a] >= 1.0 && (k[a] as usize) + 1 < dims[a])
            .then(|| k[0] as usize + dims[0] * (k[1] as usize + dims[1] * k[2] as usize))
    };
    let last = run.centres.last().copied().unwrap_or([v(0.0, 0.0, 0.0); 2]);
    // Luminosity of a galaxy of 1e11 M☉ about 2e10 L☉ (unverified), in old and young stars.
    let per = 2e10 * SUN_LUMINOSITY / run.stars.len() as f64 * 2.0;
    for (s, k) in &run.stars {
        if let Some(i) = index(*s) {
            let share = m[*k] / m[0] * per;
            light[0][i] += 0.6 * share;
            light[1][i] += 0.4 * share;
        }
    }
    let smooth = |f: &[f64]| -> Vec<f64> {
        (0..f.len())
            .into_par_iter()
            .map(|i| {
                let (x, y, z) = (i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1]));
                let mut sum = 0.0;
                for dz in 0..3 {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let (a, b, c) = (
                                (x + dx).wrapping_sub(1),
                                (y + dy).wrapping_sub(1),
                                (z + dz).wrapping_sub(1),
                            );
                            if a < dims[0] && b < dims[1] && c < dims[2] {
                                sum += f[a + dims[0] * (b + dims[1] * c)];
                            }
                        }
                    }
                }
                sum / 27.0 / (h * h * h) / (4.0 * PI)
            })
            .collect()
    };
    // The bright middles: Plummer spheres of light, a third of each galaxy.
    let a = m.map(|m| 3.0 * KPC * (m / (1e11 * SUN_MASS)).cbrt());
    let cores = |i: usize| -> f64 {
        let p = lo
            + v(
                (i % dims[0]) as f64,
                (i / dims[0] % dims[1]) as f64,
                (i / (dims[0] * dims[1])) as f64,
            ) * h;
        (0..2)
            .map(|k| {
                let b = 0.3 * a[k];
                let r2 = (p - last[k]).dot(p - last[k]);
                0.4 * 2e10 * SUN_LUMINOSITY * m[k] / m[0] * 3.0
                    / (4.0 * PI * b.powi(3))
                    / (1.0 + r2 / (b * b)).powf(2.5)
                    / (4.0 * PI)
            })
            .sum()
    };
    let old: Vec<f64> = smooth(&light[0])
        .into_par_iter()
        .enumerate()
        .map(|(i, x)| x + cores(i))
        .collect();
    let young = smooth(&light[1]);
    let lattice = |values: Vec<f64>| {
        Lattice::new(lo, Length::new(h), dims, values).map_err(|e| format!("{e:?}"))
    };
    let (old, young) = (lattice(old)?, lattice(young)?);
    let volume = cloud(old.clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(
            Arc::new(old),
            body_shape(cx, 4500.0)?,
        ))
        .with_emission(VolumeEmission::Field(
            Arc::new(young),
            body_shape(cx, 9000.0)?,
        ));
    Ok(Parts {
        primitives: field_stars(cx, &COLLISION_VIEW, 50.0, 20.0, 150, seed)?,
        volumes: vec![volume],
        ..Parts::default()
    })
}

/// A deep field 1′ high, looking along −z from the origin.
pub(super) const DEEP_VIEW: View = View::new([0.0; 3], [0.0, 0.0, -MPC], 0.0167, Light::Void);

/// Distances of the flat universe of the parameters at `z`: comoving (transverse) and angular
/// diameter, m.
pub(super) fn distances(cx: &Cx, z: f64) -> Result<(f64, f64), String> {
    let h0 = Frequency::new(cx.si("cosmos.cosmology.h0")?);
    let dm = comoving_distance(
        z,
        h0,
        cx.si("cosmos.cosmology.omega_m")?,
        cx.si("cosmos.cosmology.w0")?,
        cx.si("cosmos.cosmology.wa")?,
        cx.si("const.c")?,
    )
    .map_err(text)?
    .value();
    Ok((dm, dm / (1.0 + z)))
}

/// Spectral radiance seen of a surface that sends `rest(λ)` at the redshift `z`: every wavelength is
/// stretched by 1 + z, and the radiance per wavelength falls with (1 + z)⁵ (Tolman: four powers for the
/// bolometric surface brightness, one for the wider band).
pub(super) fn redshifted(rest: impl Fn(f64) -> f64, z: f64, l: f64) -> f64 {
    rest(l / (1.0 + z)) / (1.0 + z).powi(5)
}

/// Deep field.
pub(super) fn redshift_field(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let zmax = cx.get("zmax");
    let (h, c, k) = super::constants(cx)?;
    // Number of galaxies in each step of z: the comoving volume, D_M² dD_M.
    let steps = 300;
    let table: Vec<(f64, f64, f64)> = (0..=steps)
        .map(|i| {
            let z = zmax * f64::from(i) / f64::from(steps);
            distances(cx, z).map(|(dm, da)| (z, dm, da))
        })
        .collect::<Result<_, _>>()?;
    let mut cdf = vec![0.0];
    for w in table.windows(2) {
        let shell = w[1].1.powi(3) - w[0].1.powi(3);
        cdf.push(cdf.last().copied().unwrap_or(0.0) + shell);
    }
    let all = cdf.last().copied().unwrap_or(1.0);
    // One galaxy: an exponential disc of 3 kpc with a bulge, 2e10 L☉ (unverified), on a small lattice.
    let rd = 3.0 * KPC;
    let e = 4.5 * rd;
    let template = crate::fields::tabulate(v(-e, -e, -0.25 * e), v(e, e, 0.25 * e), 41, |p| {
        let r = p.x.hypot(p.y);
        let disc = (-r / rd).exp()
            / (2.0 * PI * rd * rd)
            / (2.0 * 0.4 * KPC * (p.z / (0.4 * KPC)).cosh().powi(2));
        let s = p.norm().max(0.05 * KPC);
        let bulge = 0.3 * BULGE_SCALE / (2.0 * PI * s * (s + BULGE_SCALE).powi(3));
        (0.7 * disc + bulge) * 2e10 * SUN_LUMINOSITY / (4.0 * PI)
    })?;
    let rng = Rng::new(seed, 0xDEE9);
    let half = (0.5 * DEEP_VIEW.fov).to_radians();
    let shape = |t: f64| {
        let peak = planck_with_rest(h, c, k, t);
        move |l: f64| super::planck_with(h, c, k, l, t) / peak
    };
    let mut volumes = Vec::new();
    for i in 0..cx.count("count") as u32 {
        let u = |j| rng.uniform_f64(i, 0, j);
        let want = u(0) * all;
        let j = cdf
            .iter()
            .position(|&x| x >= want)
            .unwrap_or(steps as usize)
            .max(1);
        let (z, _, da) = table[j];
        let z = z.max(1e-3);
        // Direction in the picture, and the turn of the galaxy.
        let (x, y) = (
            (2.0 * u(1) - 1.0) * 1.6 * half,
            (2.0 * u(2) - 1.0) * 1.1 * half,
        );
        let dir = v(x.tan(), y.tan(), -1.0).normalized();
        let at = dir * da;
        let (a, b) = (2.0 * PI * u(3), (2.0 * u(4) - 1.0).acos());
        let (sa, ca) = a.sin_cos();
        let (sb, cb) = b.sin_cos();
        let turn = Mat3::from_rows([
            [ca, sa, 0.0],
            [-sa * cb, ca * cb, sb],
            [sa * sb, -ca * sb, cb],
        ]);
        let map = ToLocal {
            linear: turn,
            translation: turn.mul_vec(at) * -1.0,
        };
        // A third are old and red, the others mix old stars with young blue ones (unverified).
        let (old, young) = if u(5) < 0.3 { (1.0, 0.0) } else { (0.6, 0.4) };
        let (o, y) = (shape(4500.0), shape(15000.0));
        let spectrum = crate::rgb::sampled(|l| {
            redshifted(|l| old * o(l) + young * y(l), z, l.value()) / 400e-9
        });
        let field = Arc::new(template.clone());
        volumes.push(
            cloud(template.clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
                .with_emission(VolumeEmission::Field(field, spectrum))
                .placed(&map),
        );
    }
    Ok(Parts {
        primitives: field_stars(cx, &DEEP_VIEW, 60.0, 24.0, 12, seed)?,
        volumes,
        ..Parts::default()
    })
}

/// Planck's law at 550 nm at the rest frame, for scaling shapes.
fn planck_with_rest(h: f64, c: f64, k: f64, t: f64) -> f64 {
    super::planck_with(h, c, k, 550e-9, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cx() -> Cx<'static> {
        Cx::new(crate::library::params(), &[], &[], 0.0).unwrap()
    }

    /// A galaxy like the Milky Way turns at some 200–250 km/s at 8 kpc (Bland-Hawthorn & Gerhard
    /// 2016 give 238 km/s), and the dark halo keeps the curve flat further out; without it the speed
    /// falls like Kepler's.
    ///
    /// Terms: PH-18-024, PH-18-025
    #[test]
    fn rotation_curve_is_flat() {
        let cx = cx();
        let rd = 3.0 * KPC;
        let halo = 1e12 * SUN_MASS;
        let sun = rotation(&cx, 8.0 * KPC, rd, halo).unwrap() / 1e3;
        assert!((180.0..260.0).contains(&sun), "{sun}");
        let (near, far) = (
            rotation(&cx, 10.0 * KPC, rd, halo).unwrap(),
            rotation(&cx, 25.0 * KPC, rd, halo).unwrap(),
        );
        assert!((far / near - 1.0).abs() < 0.15, "{}", far / near);
        let bare = rotation(&cx, 25.0 * KPC, rd, 0.0).unwrap()
            / rotation(&cx, 10.0 * KPC, rd, 0.0).unwrap();
        assert!(bare < 0.8, "{bare}");
    }

    /// The force in the plane is the Plummer force of `echo-cosmos`.
    ///
    /// Terms: PH-18-050
    #[test]
    fn plummer_force_agrees() {
        let g = 6.674e-11;
        let d = v(3.0 * KPC, -2.0 * KPC, 0.0);
        let mine = plummer(g, 1e41, 2.0 * KPC, d);
        let theirs =
            echo_cosmos::cosmology::plummer_acceleration([d.x, d.y], 1e41, 2.0 * KPC, g).unwrap();
        assert!(
            (mine.x / theirs[0] - 1.0).abs() < 1e-12 && (mine.y / theirs[1] - 1.0).abs() < 1e-12
        );
    }

    /// The centres pass at about the pericentre asked for, and a disc that turns with the orbit loses
    /// far more stars into tails than one that turns against it (Toomre & Toomre 1972).
    ///
    /// Terms: PH-18-050
    #[test]
    fn prograde_discs_grow_tails() {
        let g = 6.674e-11;
        let m = [1e11 * SUN_MASS, 1e11 * SUN_MASS];
        let run = |tilt: f64| {
            passage(
                g,
                m,
                18.0 * KPC,
                [tilt, tilt],
                (250e6 * YEAR, 600e6 * YEAR),
                3000,
                1,
            )
        };
        let pro = run(0.0);
        let closest = pro
            .centres
            .iter()
            .map(|c| (c[0] - c[1]).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(
            (closest / (18.0 * KPC) - 1.0).abs() < 0.3,
            "{}",
            closest / KPC
        );
        let flung = |p: &Passage| {
            let end = p.centres.last().unwrap();
            p.stars
                .iter()
                .filter(|(s, k)| (*s - end[*k]).norm() > 2.0 * p.disc[*k])
                .count() as f64
                / p.stars.len() as f64
        };
        let retro = run(PI);
        let (a, b) = (flung(&pro), flung(&retro));
        assert!(a > 0.05 && a > 3.0 * b, "{a} {b}");
    }
    /// The angular diameter distance of the Planck universe is largest near z = 1.6, some 1.75 Gpc,
    /// and the comoving distance to z = 1 is about 3.4 Gpc (Wright's calculator; unverified).
    ///
    /// Terms: PH-18-012
    #[test]
    fn distances_of_the_expanding_universe() {
        let cx = cx();
        let (dm1, _) = distances(&cx, 1.0).unwrap();
        assert!((dm1 / (1e3 * MPC) - 3.4).abs() < 0.15, "{}", dm1 / MPC);
        let peak = (1..60)
            .map(|i| f64::from(i) * 0.1)
            .max_by(|a, b| {
                distances(&cx, *a)
                    .unwrap()
                    .1
                    .total_cmp(&distances(&cx, *b).unwrap().1)
            })
            .unwrap();
        assert!((1.3..2.0).contains(&peak), "{peak}");
    }

    /// Over all wavelengths the surface brightness falls with (1 + z)⁴ (Tolman), and the peak of a
    /// black body moves to (1 + z) times its wavelength.
    ///
    /// Terms: PH-18-010
    #[test]
    fn redshift_dims_and_reddens() {
        let (h, c, k) = (6.626_070_15e-34, 299_792_458.0, 1.380_649e-23);
        let rest = |l: f64| super::super::planck_with(h, c, k, l, 6000.0);
        let total = |z: f64| -> f64 {
            (1..40000)
                .map(|i| f64::from(i) * 1e-9)
                .map(|l| redshifted(rest, z, l) * 1e-9)
                .sum()
        };
        let ratio = total(1.5) / total(0.0);
        assert!((ratio * 2.5f64.powi(4) - 1.0).abs() < 0.01, "{ratio}");
        let peak = |z: f64| {
            (200..3000)
                .map(|i| f64::from(i) * 1e-9)
                .max_by(|a, b| redshifted(rest, z, *a).total_cmp(&redshifted(rest, z, *b)))
                .unwrap()
        };
        assert!((peak(1.0) / peak(0.0) - 2.0).abs() < 0.01);
    }
}
