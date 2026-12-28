//! Smoke drawn into a jet, a vortex that bursts, air and water in one pipe, and a melt that swells at its die.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Frequency, Length, Velocity};
use echo_fluid::instabilities::vortex::centerline_velocity_sq_asymptotic;
use echo_fluid::jets_plumes::{
    TwoPhasePattern, drift_flux_void_fraction, integrate_jet, two_phase_pattern,
};
use echo_fluid::rheology::NEWTONIAN_CREEPING_SWELL_RATIO;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;

use super::kit::{GLASS, WATER, ball, face, slab};
use super::tools::{light_pad, text, tint};
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

const WATER_NU: f64 = 1.004e-6;

/// Turns a body of revolution about `y` so that its axis lies along `x`.
fn lay(mut s: Surf, by: V) -> Surf {
    s.map(|p| v(p.y, -p.x, p.z) + by);
    s
}

/// Distance from the axis at `x` of smoke that left the comb at `from` and `start` off the axis. The wind `drift`
/// carries it along the jet, and the jet, which begins at `x = 0`, draws it in as a line of sinks: far down the
/// speed towards the axis is `α b w / r`, and `pull = α b w` does not change along a jet.
///
/// Terms: PH-05-055
fn drawn(start: f64, from: f64, x: f64, pull: f64, drift: f64) -> f64 {
    // Stokes stream function: U r² / 2 + (pull / 2) (√(x² + r²) + x).
    let s = start.hypot(from);
    let c = drift * start * start + pull * (s + from);
    let b = pull * x - drift * x * x - c;
    let s = (-pull + (pull * pull - 4.0 * drift * b).max(0.0).sqrt()) / (2.0 * drift);
    (s * s - x * x).max(0.0).sqrt()
}

fn entrained(cx: &Cx) -> Result<Parts, String> {
    let (speed, drift) = (cx.get("speed"), cx.get("drift"));
    let (b0, y) = (0.5e-3 * cx.get("nozzle"), 0.16);
    let density = cx.si("fluid.jets_plumes.jet_density")?;
    let alpha = cx.si("fluid.jets_plumes.entrainment_coefficient")?;
    let flux = density * PI * b0 * b0 * speed * speed;
    let long = 0.36;
    let jet = integrate_jet(flux, density, alpha, 0.0, b0, long, 360).map_err(text)?;
    let at = |x: f64| {
        let k = ((x / long * 360.0).max(0.0) as usize).min(360);
        &jet[k]
    };
    let pull = alpha * b0 * speed;
    let seed = cx.count("seed") as u64;
    let first = -0.055;
    let thin = 1.3e-3;
    let lines: Vec<f64> = (1..=6)
        .flat_map(|k| {
            let r = 0.0165 * f64::from(k);
            [r, -r]
        })
        .collect();
    // Where each line meets the edge of the jet.
    let meets: Vec<f64> = lines
        .iter()
        .map(|r| {
            (0..=360)
                .map(|k| long * f64::from(k) / 360.0)
                .find(|&x| drawn(r.abs(), first, x, pull, drift) <= at(x).half_width)
                .unwrap_or(f64::INFINITY)
        })
        .collect();
    let dark = cx.get("smoke");
    let smoke = |p: V| {
        let x = p.x;
        let up = p.y - y;
        lines
            .iter()
            .zip(&meets)
            .map(|(r, meet)| {
                // Smoke lingers at the edge for a moment before the eddies tear it up.
                let fade = ((meet + 0.012 - x) / 0.02).clamp(0.0, 1.0);
                let sway = 6e-4
                    * noise(
                        seed + 5,
                        v((x - drift * cx.time) * 22.0, *r * 300.0, 0.0),
                        2,
                    );
                let c = r.signum() * drawn(r.abs(), first, x, pull, drift) + sway;
                let d2 = ((up - c).powi(2) + p.z * p.z) / (thin * thin);
                fade * (-d2).exp()
            })
            .sum::<f64>()
    };
    let threads = stretched(
        (v(first, y - 0.105, -0.004), v(long, y + 0.105, 0.004)),
        [900, 480, 9],
        smoke,
        flat(0.0),
        rgb::sampled(|l| dark * 0.55e-6 / l.value()),
        phases::hg(0.5)?,
    )?;
    // Smoke that has been taken up, spread over all of the air that the jet now carries.
    let one = PI * thin * thin * drift;
    let taken = |x: f64| {
        let n: f64 = meets.iter().map(|m| ((x - m) / 0.03).clamp(0.0, 1.0)).sum();
        n * one / at(x).volume_flux
    };
    let most = 0.055;
    let torn = |p: V| {
        let x = p.x.max(1e-4);
        let j = at(x);
        let b = j.half_width;
        // Eddies grow with the jet and move at half the speed of its middle.
        let along = (x + b0 / (2.0 * alpha)).ln() * 7.0 - 0.5 * j.center_speed * cx.time / b;
        let q = v(along, (p.y - y) / b * 1.6, p.z / b * 1.6);
        let r = (p.y - y).hypot(p.z) / b;
        let edge = 1.25 + 0.55 * noise(seed, q, 4);
        let lump = (0.62 + 1.5 * noise(seed + 1, q * 1.7, 5)).max(0.0);
        taken(x) * ((edge - r) / 0.18).clamp(0.0, 1.0) * lump
    };
    let mixed = stretched(
        (v(0.0, y - most, -most), v(long, y + most, most)),
        [420, 130, 130],
        torn,
        flat(0.0),
        rgb::sampled(|l| dark * 0.55e-6 / l.value()),
        phases::hg(0.5)?,
    )?;
    // Nozzle on a hose, and the comb that lets out the smoke.
    let mut nozzle = lay(
        Surf::lathe(
            &[
                (b0, -0.045),
                (3.2 * b0, -0.050),
                (3.2 * b0, -0.028),
                (b0 + 0.0012, -0.004),
                (b0 + 0.0010, 0.0),
                (b0, 0.0),
                (b0, -0.045),
            ],
            64,
        ),
        v(0.0, y, 0.0),
    );
    let hose: Vec<V> = (0..=40)
        .map(|i| {
            let t = f64::from(i) / 40.0;
            v(-0.048 - 0.09 * t, y - (y - 0.008) * t * t, -0.10 * t)
        })
        .collect();
    let hose = Surf::tube(&hose, 28, |_| 2.6 * b0);
    let mut comb = Surf::tube(
        &[v(first - 0.004, 0.0, 0.0), v(first - 0.004, y + 0.115, 0.0)],
        24,
        |_| 0.0024,
    );
    for r in &lines {
        comb.add(Surf::tube(
            &[v(first - 0.004, y + r, 0.0), v(first + 0.002, y + r, 0.0)],
            14,
            |_| 0.0011,
        ));
    }
    comb.add(slab(
        [first - 0.03, 0.0, -0.03],
        [first + 0.022, 0.006, 0.03],
        0.001,
    ));
    nozzle.add(Surf::tube(
        &[v(-0.036, 0.0, 0.0), v(-0.036, y - 2.0 * b0, 0.0)],
        20,
        |_| 0.003,
    ));
    Ok(Parts {
        primitives: vec![
            nozzle.with(metal("Cu", 0.18)?)?,
            hose.round(stuff::glaze([0.05, 0.05, 0.05], 0.3, 5201)?)?,
            comb.with(metal("Cr", 0.15)?)?,
            slab([-0.6, 0.0, -0.22], [0.9, 0.8, -0.21], 0.001)
                .with(stuff::velvet([0.012, 0.012, 0.015], 5202)?)?,
        ],
        volumes: vec![threads, mixed],
        ..Parts::default()
    })
}

/// Swirling water in a tube that widens: the stream slows down as `1/R²`, the core keeps its circulation and
/// widens with the tube.
struct Swirl {
    radius: f64,
    widening: f64,
    speed: f64,
    core: f64,
    omega: f64,
}

impl Swirl {
    fn wide(&self, x: f64) -> f64 {
        1.0 + self.widening * x.max(0.0) / self.radius
    }

    /// Square of the speed on the axis at `x` (m²/s²); below zero the water there would run back.
    ///
    /// Terms: PH-05-069
    fn axis(&self, x: f64) -> Result<f64, String> {
        let k = self.wide(x);
        centerline_velocity_sq_asymptotic(
            Frequency::new(self.omega / (k * k)),
            Length::new(self.core * k),
            Velocity::new(self.speed / (k * k)),
            1.0,
            400,
        )
        .map_err(text)
    }

    /// Where the vortex bursts.
    fn bursts(&self, long: f64) -> Result<Option<f64>, String> {
        let n = 600;
        for i in 0..=n {
            let x = long * f64::from(i) / f64::from(n);
            if self.axis(x)? <= 0.0 {
                return Ok(Some(x));
            }
        }
        Ok(None)
    }
}

fn burst(cx: &Cx) -> Result<Parts, String> {
    let radius = 0.020;
    let core = 0.30 * radius;
    let speed = 1e-2 * cx.get("speed");
    let s = Swirl {
        radius,
        widening: cx.get("widening").to_radians().tan(),
        speed,
        core,
        omega: cx.get("swirl") * speed / core,
    };
    let (from, to) = (-0.075, 0.245);
    let y = 0.075;
    let seed = cx.count("seed") as u64;
    let place = s.bursts(to)?;
    let first = s.axis(0.0)?.max(1e-6 * speed * speed).sqrt();
    let thread = 0.9e-3;
    let table: Vec<f64> = (0..=600)
        .map(|i| s.axis(to * f64::from(i) / 600.0))
        .collect::<Result<_, _>>()?;
    let end = place.unwrap_or(f64::INFINITY);
    let dye = |p: V| {
        let (q, z) = (p.y - y, p.z);
        let r = q.hypot(z);
        let k = s.wide(p.x);
        let rc = core * k;
        // The thread carries the same dye everywhere: it swells as the water on the axis slows down.
        if p.x < end {
            let i = ((p.x / to * 600.0).max(0.0) as usize).min(600);
            let w = table[i].max(0.0).sqrt();
            let a = (thread * (first / w.max(1e-9)).sqrt()).min(0.72 * rc);
            let shell = ((a - r) / 2.5e-4 + 0.5).clamp(0.0, 1.0);
            // Same dye over a wider thread.
            return shell * (thread / a).powi(2).max(0.10);
        }
        // Bubble with a skin of dye, then a tail that winds up and falls apart.
        let long = 3.4 * core * s.wide(end);
        let t = (p.x - end) / long;
        let angle = z.atan2(q);
        let turn = s.omega / (k * k) * cx.time;
        if t < 1.0 {
            let a = (0.72 * rc).max(0.95 * rc * (PI * (0.18 + 0.82 * t)).sin().max(0.0).sqrt())
                * (1.0 - 0.45 * t.powi(4));
            let fold = 0.10
                * noise(
                    seed,
                    v(
                        3.0 * t,
                        1.2 * (angle - turn).cos(),
                        1.2 * (angle - turn).sin(),
                    ),
                    3,
                );
            let d = (r - a * (1.0 + fold)) / 7e-4;
            let inside = if r < a {
                0.10 + 0.10 * noise(seed + 1, p * 260.0, 4)
            } else {
                0.0
            };
            return 0.42 * (-d * d).exp() + inside.max(0.0);
        }
        let far = t - 1.0;
        let bend = rc * (0.55 + 0.25 * far).min(1.1);
        // A thread wound against the way of the stream, left behind by the turning core.
        let wind = turn - 2.0 * PI * far * 1.05;
        let c = [bend * wind.cos(), bend * wind.sin()];
        let shake = 0.5 * rc * far.min(1.6);
        let jitter = |m: u64| {
            shake
                * noise(
                    seed + m,
                    v(far * 3.4 - 1.5 * cx.time, q * 90.0, z * 90.0),
                    4,
                )
        };
        let d = (q - c[0] + jitter(2)).hypot(z - c[1] + jitter(3));
        let a = 1.6e-3 + 2.8e-3 * far;
        let cloud =
            (0.5 + 1.6 * noise(seed + 4, v(p.x - 0.5 * speed * cx.time, q, z) * 300.0, 5)).max(0.0);
        let haze = (-(r / (1.3 * rc)).powi(2)).exp() * 0.10 * far.min(1.0) * cloud;
        (0.62 * (-(d / a).powi(2)).exp() / (1.0 + 1.2 * far)) * (0.45 + 0.55 * cloud) + haze
    };
    let half = 0.0185;
    let volume = stretched(
        (v(from, y - half, -half), v(to, y + half, half)),
        [900, 105, 105],
        |p| {
            if (p.y - y).hypot(p.z) < s.radius * s.wide(p.x) - 5e-4 {
                dye(p)
            } else {
                0.0
            }
        },
        rgb::sampled(tint([0.75, 0.02, 0.03], 0.0016)),
        flat(0.0),
        phases::hg(0.0)?,
    )?;
    let wall = 0.002;
    let outline = |gap: f64| -> Vec<(f64, f64)> {
        let mut o = vec![(0.0, from)];
        for i in 0..=60 {
            let x = from + (to - from) * f64::from(i) / 60.0;
            o.push((radius * s.wide(x) + gap, x));
        }
        o.push((0.0, to));
        o
    };
    // `lay` turns the tube over; the outside stays outside.
    let mut parts = vec![
        lay(Surf::lathe(&outline(wall), 128), v(0.0, y, 0.0)).round(face(GLASS, None, |_| 0.0)?)?,
        lay(
            Surf::lathe(
                &outline(0.0)
                    .iter()
                    .map(|&(r, x)| (r, x.clamp(from + 1e-4, to - 1e-4)))
                    .collect::<Vec<_>>(),
                128,
            ),
            v(0.0, y, 0.0),
        )
        .round(face(WATER, Some(GLASS), |_| 0.0)?)?,
    ];
    // Vanes that make the water turn, around a slim body that lets out the dye.
    let mut vanes = Surf::default();
    for k in 0..12 {
        let a = 2.0 * PI * f64::from(k) / 12.0;
        let mut one = Surf::grid(10, 6, false, |p, q| {
            let r = 0.0045 + (radius - 0.0052) * q;
            let x = -0.068 + 0.026 * p;
            let t = a + 0.75 * p * p;
            v(x, y + r * t.cos(), r * t.sin())
        });
        let back = Surf::grid(10, 6, false, |p, q| {
            let r = 0.0045 + (radius - 0.0052) * (1.0 - q);
            let x = -0.068 + 0.026 * p;
            let t = a + 0.75 * p * p + 0.0007 / r;
            v(x, y + r * t.cos(), r * t.sin())
        });
        one.add(back);
        vanes.add(one);
    }
    parts.push(vanes.with(stuff::glaze([0.75, 0.75, 0.73], 0.2, 5211)?)?);
    let body = lay(
        Surf::lathe(
            &[
                (0.0, -0.0745),
                (0.0045, -0.0745),
                (0.0047, -0.050),
                (0.0038, -0.038),
                (0.0012, -0.018),
                (0.0007, -0.016),
                (0.0, -0.016),
            ],
            48,
        ),
        v(0.0, y, 0.0),
    );
    parts.push(body.round(metal("Cu", 0.15)?)?);
    let mut ends = Surf::default();
    for (x, k) in [(from, 1.0), (to, s.wide(to))] {
        ends.add(Surf::tube(
            &[v(x - 0.012, y, 0.0), v(x + 0.012, y, 0.0)],
            72,
            |_| radius * k + 0.009,
        ));
        ends.add(slab(
            [x - 0.010, 0.0, -0.022],
            [x + 0.010, y - 0.5 * radius, 0.022],
            0.001,
        ));
    }
    parts.push(ends.with(stuff::glaze([0.035, 0.035, 0.038], 0.3, 5212)?)?);
    parts.push(light_pad(v(-0.14, 0.0, -0.085), v(0.32, 0.19, -0.078))?);
    Ok(Parts {
        primitives: parts,
        volumes: vec![volume],
        ..Parts::default()
    })
}

/// Inner radius of the pipes for air and water, m.
const RISER: f64 = 0.013;

/// Rising speed of a long bubble in a pipe of still water: 0.35 √(g D) (Dumitrescu 1943; Davies & Taylor 1950;
/// coefficient cited from memory).
fn slug_rise(g: f64) -> f64 {
    0.35 * (2.0 * g * RISER).sqrt()
}

/// Radius of a long bubble at the depth `z` below its nose: the water beside it falls freely, and thins to a film
/// that its viscosity holds back.
///
/// Terms: PH-05-081
fn long_bubble(z: f64, g: f64) -> f64 {
    let fall = slug_rise(g);
    let film = (1.5 * WATER_NU * RISER * fall / g).cbrt();
    let most = RISER - film;
    if z <= 0.0 {
        return 0.0;
    }
    // Round nose of the radius 0.75 R, then what continuity and free fall leave.
    let cap = (1.5 * RISER * z - z * z).max(0.0).sqrt();
    let free = (1.0 - fall / (fall * fall + 2.0 * g * z).sqrt())
        .max(0.0)
        .sqrt()
        * RISER;
    let k: f64 = if z < 0.75 * RISER {
        cap.max(free)
    } else {
        free.max(0.75 * RISER)
    };
    k.min(most)
}

fn two_phase(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let c0 = cx.si("fluid.jets_plumes.twophase_c0")?;
    let drift = cx.si("fluid.jets_plumes.twophase_drift_velocity")?;
    let liquid = cx.get("water");
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x2FA5);
    let (tall, base) = (0.44, 0.05);
    let mut parts: Vec<Primitive> = Vec::new();
    let mut ends = Surf::default();
    let air = || face(1.000_27, Some(WATER), |_| 0.0);
    let mut dots: Vec<HerdCopy> = Vec::new();
    let mut gas = Surf::default();
    for (k, key) in ["bubbles", "slugs", "core"].into_iter().enumerate() {
        let x = 0.044 * (k as f64 - 1.0);
        let axis = v(x, 0.0, 0.0);
        let (a, b) = (v(x, base, 0.0), v(x, base + tall, 0.0));
        parts.extend(super::kit::filled_tube(a, b, RISER, 0.002, WATER)?);
        for y in [base, base + tall] {
            ends.add(Surf::tube(
                &[v(x, y - 0.02, 0.0), v(x, y + 0.012, 0.0)],
                48,
                |_| RISER + 0.0065,
            ));
        }
        let flow = cx.get(key);
        let j = flow + liquid;
        let mut dot = |at: V, d: f64, u: f64| {
            // Bubbles of a few millimetres are flat and tumble.
            let tip = v(0.5 * (u - 0.5), 1.0, 0.7 * ((7.0 * u).fract() - 0.5));
            dots.push(HerdCopy {
                mesh: if d > 1.6e-3 { 0 } else { 1 },
                rotation: upright(tip, 6.0 * u),
                scale: 0.5 * d,
                position: at,
            });
        };
        let slug = c0 * j + slug_rise(g);
        let share = drift_flux_void_fraction(flow, j, c0, drift).map_err(text)?;
        match two_phase_pattern(share).map_err(text)? {
            TwoPhasePattern::Bubbly => {
                let rise = c0 * j + drift;
                let volume = PI * RISER * RISER * tall;
                let (mut held, mut i) = (0.0, 0u32);
                let mut list: Vec<(V, f64)> = Vec::new();
                while held < share * volume && i < 20_000 {
                    i += 1;
                    let u = |n| rng.uniform_f64(i, 1, n);
                    let d = 2.0e-3 + 2.6e-3 * u(0);
                    let r = (RISER - 0.62 * d) * u(1).sqrt();
                    let y = base + 0.004 + (tall * u(2) + rise * cx.time).rem_euclid(tall - 0.008);
                    let (s, c) = (2.0 * PI * u(3) + 6.0 * cx.time).sin_cos();
                    let p = v(r * c, y, r * s);
                    if list.iter().all(|(q, e)| (*q - p).norm() > 0.62 * (d + e)) {
                        held += PI / 6.0 * d.powi(3);
                        list.push((p, d));
                        dot(axis + p, d, u(4));
                    }
                }
            }
            TwoPhasePattern::Slug => {
                // Slugs of water of about eight diameters keep apart (representative).
                let water = 8.0 * 2.0 * RISER;
                let hold = (long_bubble(0.1, g) / RISER).powi(2);
                let q = (share / hold).min(0.85);
                let bubble = water * q / (1.0 - q);
                let unit = water + bubble;
                let shift = (0.40 * unit + slug * cx.time).rem_euclid(unit);
                for n in -2..4 {
                    let nose = base + f64::from(n) * unit + shift + 0.5 * bubble;
                    let mut outline = Vec::new();
                    let rows = 160;
                    for i in 0..=rows {
                        let z = bubble * (1.0 - f64::from(i) / f64::from(rows));
                        // The film runs down in ripples; the tail is flat and shaken.
                        let r = long_bubble(z.max(0.0), g)
                            - 2.5e-4
                                * (z / bubble)
                                * (1.0 + noise(seed, v(z * 260.0, f64::from(n), 0.0), 2));
                        outline.push((r.max(0.0), nose - z));
                    }
                    outline.insert(0, (0.0, nose - bubble + 0.002));
                    let (lo, hi) = (base + 0.002, base + tall - 0.002);
                    if nose < lo || nose - bubble > hi {
                        continue;
                    }
                    let mut s = Surf::lathe(
                        &outline
                            .iter()
                            .map(|&(r, y)| (r, y.clamp(lo, hi)))
                            .collect::<Vec<_>>(),
                        96,
                    );
                    s.map(|p| {
                        let deep = ((nose - p.y) / bubble).clamp(0.0, 1.0);
                        let w =
                            0.0022 * deep.powi(8) * noise(seed + 2, v(p.x, 0.0, p.z) * 300.0, 2);
                        axis + p + v(0.0, w, 0.0)
                    });
                    gas.add(s);
                    // The jet of the film whips small bubbles into the water behind.
                    for i in 0..260u32 {
                        let u = |m| rng.uniform_f64(i, 40 + (n + 2) as u32, m);
                        let y = nose - bubble - 0.004 - 0.055 * u(0) * u(1);
                        if y < lo + 0.003 || y > hi - 0.003 {
                            continue;
                        }
                        let d = 0.9e-3 + 2.4e-3 * u(2) * u(2);
                        let r = (RISER - 0.62 * d) * u(3).sqrt();
                        let (s, c) = (2.0 * PI * u(4)).sin_cos();
                        dot(axis + v(r * c, y, r * s), d, u(5));
                    }
                }
            }
            TwoPhasePattern::Annular => {
                let r = RISER * share.sqrt();
                let film = RISER - r;
                let rows = 420;
                let mut s = Surf::grid(120, rows, true, |a, b| {
                    let y = base + 0.002 + (tall - 0.004) * b;
                    let (sin, cos) = (2.0 * PI * a).sin_cos();
                    // Waves of the film, several times as long as it is thick, driven by the gas.
                    let q = v(0.7 * cos, (y - 1.2 * cx.time) / (7.0 * film), 0.7 * sin);
                    let w = 0.38 * film * noise(seed + 3, q, 3)
                        + 0.10 * film * noise(seed + 4, q * 5.0, 2);
                    let e = r + w;
                    v(x + e * cos, y, -e * sin)
                });
                // Lids.
                for (row, up) in [(0u32, false), (rows as u32, true)] {
                    let m = s.v.len() as u32;
                    s.v.push(v(x, s.v[(row * 120) as usize].y, 0.0));
                    for i in 0..120u32 {
                        let (p, q) = (row * 120 + i, row * 120 + (i + 1) % 120);
                        s.t.push(if up { [m, p, q] } else { [m, q, p] });
                    }
                }
                gas.add(s);
            }
        }
    }
    let flatter = |e: f64| {
        let mut b = ball(v(0.0, 0.0, 0.0), 1.0, 12);
        b.map(|p| {
            v(
                p.x * e.powf(-1.0 / 3.0),
                p.y * e.powf(2.0 / 3.0),
                p.z * e.powf(-1.0 / 3.0),
            )
        });
        shared(b, true)
    };
    if !dots.is_empty() {
        parts.push(herd(vec![flatter(0.62)?, flatter(0.95)?], dots, air()?));
    }
    if !gas.t.is_empty() {
        parts.push(gas.round(air()?)?);
    }
    parts.push(ends.with(stuff::glaze([0.04, 0.04, 0.043], 0.3, 5221)?)?);
    parts.push(
        slab([-0.13, 0.0, -0.05], [0.13, 0.031, 0.05], 0.002).with(stuff::glaze(
            [0.30, 0.33, 0.35],
            0.35,
            5222,
        )?)?,
    );
    parts.push(light_pad(v(-0.085, 0.05, -0.13), v(0.085, 0.49, -0.12))?);
    Ok(parts.into())
}

/// Width of the strand over that of the die: Tanner (1970), `0.13 + (1 + ½ S²)^(1/6)` with the recoverable shear
/// `S = N₁/2τ` at the wall (cited from memory, unverified). Without elasticity 1.13 is left.
///
/// Terms: PH-05-078
fn swell(recoverable: f64) -> f64 {
    NEWTONIAN_CREEPING_SWELL_RATIO - 1.0 + (1.0 + 0.5 * recoverable * recoverable).powf(1.0 / 6.0)
}

/// Speeds of a hanging strand at even steps over `long` metres, `first` m/s at the top: its weight stretches it
/// against three times the viscosity (Trouton), `(ln u)″ = −k / u` with `k = ρ g / 3 η`, and nothing pulls at its
/// foot. Solved by `u = k / 2a² cos²(a (L − x))`.
fn hanging(first: f64, long: f64, rho_g: f64, viscosity: f64, n: usize) -> Vec<f64> {
    let k = rho_g / (3.0 * viscosity);
    let at = |a: f64, x: f64| k / (2.0 * a * a) * (a * (long - x)).cos().powi(2);
    let (mut lo, mut hi) = (1e-6, 0.5 * PI / long);
    for _ in 0..200 {
        let a = 0.5 * (lo + hi);
        if at(a, 0.0) > first {
            lo = a;
        } else {
            hi = a;
        }
    }
    (0..=n)
        .map(|i| at(lo, long * i as f64 / n as f64))
        .collect()
}

fn die(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (polymer, solvent) = (
        cx.si("fluid.existing_s05_c.polymer_viscosity")?,
        cx.si("fluid.existing_s05_c.solvent_viscosity")?,
    );
    let viscosity = cx.get("viscosity");
    let radius = 0.5e-3 * cx.get("die");
    let speed = 1e-3 * cx.get("speed");
    // Oldroyd B in a round pipe: N₁ / 2τ = λ γ̇ η_p / η, with γ̇ = 4 U / R at the wall.
    let strain = cx.get("memory") * 4.0 * speed / radius * polymer / (polymer + solvent);
    let (lip, dish) = (0.115, 0.006);
    let mut steel = Surf::default();
    let mut barrel = Surf::default();
    let mut strands = Vec::new();
    for (x, ratio) in [(-0.021, swell(0.0)), (0.021, swell(strain))] {
        let n = 200;
        let long = lip - dish - 0.004;
        let first = speed / (ratio * ratio);
        let u = hanging(first, long, 1000.0 * g, viscosity, n);
        let wide = |i: usize| {
            let z = long * i as f64 / n as f64;
            // The strand reaches its width within about a diameter of the die.
            let grown = 1.0 + (ratio - 1.0) * (1.0 - (-z / (0.8 * radius)).exp());
            radius * grown * (first / u[i]).sqrt()
        };
        let mut path: Vec<V> = (0..=n)
            .map(|i| v(x, lip - long * i as f64 / n as f64, 0.0))
            .collect();
        let thin = wide(n);
        // At the bottom it lays itself down in a coil.
        let turns = 5.0;
        let ring = 3.2 * thin;
        for i in 1..=240 {
            let a = 2.0 * PI * turns * f64::from(i) / 240.0;
            let out = ring * (0.25 + 0.75 * (a / 5.0).min(1.0)) * (1.0 + 0.12 * a / (2.0 * PI));
            let y = (lip - long) - 0.8 * thin * (a / 3.0).min(1.0) + 0.1 * thin * (a * 0.4).sin();
            path.push(v(x + out * a.cos() - 0.25 * ring, y, out * a.sin()));
        }
        strands.push(Surf::tube(&path, 40, |i| wide(i.min(n))));
        let wall = 0.55e-3;
        let mut tip = Surf::lathe(
            &[
                (radius, lip),
                (radius + wall, lip),
                (radius + wall, lip + 0.026),
                (0.0052, lip + 0.034),
                (0.0052, lip + 0.040),
                (0.0, lip + 0.040),
                (0.0, lip + 0.002),
                (radius, lip + 0.002),
                (radius, lip),
            ],
            64,
        );
        tip.map(|p| p + v(x, 0.0, 0.0));
        steel.add(tip);
        let mut b = Surf::lathe(
            &[
                (0.0, lip + 0.038),
                (0.0085, lip + 0.038),
                (0.0095, lip + 0.042),
                (0.0095, lip + 0.12),
                (0.0, lip + 0.12),
            ],
            64,
        );
        b.map(|p| p + v(x, 0.0, 0.0));
        barrel.add(b);
    }
    // Two plates under the strands.
    let mut plates = Surf::default();
    for x in [-0.021, 0.021] {
        let mut p = Surf::lathe(
            &[
                (0.0, 0.0),
                (0.013, 0.0),
                (0.0185, 0.0045),
                (0.0185, 0.0055),
                (0.0180, 0.0055),
                (0.0125, 0.0018),
                (0.0, 0.0018),
            ],
            80,
        );
        p.map(|q| q + v(x, 0.0, 0.0));
        plates.add(p);
    }
    let clear = rgb::sampled(tint([0.90, 0.55, 0.12], 0.004));
    let right = strands.pop().ok_or("no strand")?;
    let left = strands.pop().ok_or("no strand")?;
    let holder = slab(
        [-0.05, lip + 0.055, -0.024],
        [0.05, lip + 0.085, -0.009],
        0.001,
    );
    let mut post = Surf::tube(&[v(0.0, 0.0, -0.045), v(0.0, 0.26, -0.045)], 28, |_| 0.004);
    post.add(slab([-0.05, 0.0, -0.09], [0.05, 0.008, -0.03], 0.001));
    post.add(slab(
        [-0.006, lip + 0.062, -0.05],
        [0.006, lip + 0.078, -0.02],
        0.0008,
    ));
    Ok(vec![
        left.round(face(1.49, None, move |l| clear.eval(l))?)?,
        right.round(coat(
            rgb::reflectance([0.80, 0.79, 0.74]),
            "water",
            Vec::new(),
            0.0,
        )?)?,
        steel.with(metal("Cr", 0.08)?)?,
        barrel.with(stuff::glaze([0.72, 0.73, 0.72], 0.12, 5231)?)?,
        plates.round(stuff::glaze([0.055, 0.07, 0.10], 0.05, 5232)?)?,
        holder.with(stuff::glaze([0.04, 0.04, 0.045], 0.3, 5233)?)?,
        post.with(metal("Fe", 0.15)?)?,
    ]
    .into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) const ENTRAINED: Phenomenon = Phenomenon {
    id: "jet_entrainment",
    label: "噴流に吸い込まれる煙",
    group: Group::Air,
    terms: &["PH-05-055"],
    about: "細い噴流が周りの空気を引き込み、静かに流れる煙の筋が次々と曲がって吸い込まれる。引き込む速さは噴流の式（中心の速さに比例）で、筋の道筋は解いた式で求める。吸い込まれた煙は噴流の運ぶ空気の量だけ薄まる。噴流の中の渦の形は乱数で、乱流は解かない",
    inputs: &[
        input("speed", "噴流の速さ", "m/s", 7.0, 0.5, 30.0),
        input("nozzle", "吹き出し口の直径", "mm", 7.0, 2.0, 20.0),
        input("drift", "周りの空気の流れ", "m/s", 0.16, 0.05, 1.0),
        input("smoke", "煙の濃さ", "1/m", 700.0, 0.0, 5000.0),
        SEED,
    ],
    duration: Some(0.5),
    view: View::new(
        [0.115, 0.17, 0.62],
        [0.115, 0.158, 0.0],
        24.0,
        Light::Studio,
    ),
    build: entrained,
};

pub(super) const BURST: Phenomenon = Phenomenon {
    id: "vortex_breakdown",
    label: "旋回する水の渦がはじける",
    group: Group::Water,
    terms: &["PH-05-069"],
    about: "回りながら流れる水を、しだいに広がるガラス管に通す。中心に流した赤い染料の糸は、軸の流れが遅くなるにつれて太り、流れが止まる所で急に膨らんで、らせんに乱れる。はじける場所と糸の太さは、渦の遠心力と圧力の釣り合い（ガウス形の渦の式）から求める。はじけた後の泡と、らせんの尾の形は決めた形と乱数で、流れは解かない",
    inputs: &[
        input("speed", "入口の流れの速さ", "cm/s", 12.0, 1.0, 100.0),
        input(
            "swirl",
            "旋回の強さ（回る速さ／流れる速さ）",
            "1",
            1.12,
            0.1,
            1.4,
        ),
        input("widening", "管の広がりの角度", "°", 2.4, 0.0, 6.0),
        SEED,
    ],
    duration: Some(2.0),
    view: View::new(
        [0.075, 0.12, 0.52],
        [0.075, 0.077, 0.0],
        24.0,
        Light::Studio,
    ),
    build: burst,
};

pub(super) const TWO_PHASE: Phenomenon = Phenomenon {
    id: "two_phase_pipes",
    label: "空気と水の混ざった流れ三通り",
    group: Group::Water,
    terms: &["PH-05-081"],
    about: "空気の量を増やすと、管の中は小さな泡の流れ、管いっぱいの長い泡の流れ、壁に水の膜が残り真ん中を空気が吹き抜ける流れへ変わる。空気の占める割合はドリフトフラックスの式、長い泡の形は落ちる水の速さと粘性から求める。小さな泡の位置と膜の波は乱数。水だけの区間の長さは代表値。泡の合体と分裂は解かない",
    inputs: &[
        input("water", "水の流量", "m/s", 0.10, 0.02, 0.5),
        input("bubbles", "左の管の空気の流量", "m/s", 0.045, 0.005, 0.08),
        input("slugs", "中の管の空気の流量", "m/s", 0.35, 0.15, 1.5),
        input("core", "右の管の空気の流量", "m/s", 14.0, 13.0, 40.0),
        SEED,
    ],
    duration: Some(0.5),
    view: View::new([0.05, 0.29, 0.62], [0.0, 0.255, 0.0], 14.5, Light::Studio),
    build: two_phase,
};

pub(super) const DIE: Phenomenon = Phenomenon {
    id: "die_swell",
    label: "口から出て膨らむ高分子の液",
    group: Group::Matter,
    terms: &["PH-05-078"],
    about: "同じ太さの口から同じ速さで押し出した二本。左の水あめのような液はほとんど膨らまず、右の高分子の液は、口の中で伸ばされていた分子が縮んで二倍ほどに膨らむ。膨らみはタナーの式（未照合）、粘度は代表値、その先は自分の重さで伸びて細くなる釣り合いを解く。膨らみきるまでの距離と、皿の上のとぐろの形は決めた値",
    inputs: &[
        input("die", "口の直径", "mm", 3.0, 1.0, 5.0),
        input("speed", "押し出す速さ", "mm/s", 24.0, 1.0, 80.0),
        input("viscosity", "粘度", "Pa·s", 300.0, 100.0, 3000.0),
        input("memory", "分子が形を覚えている時間", "s", 0.5, 0.0, 2.0),
    ],
    duration: None,
    view: View::new([0.02, 0.115, 0.27], [0.0, 0.074, 0.0], 32.0, Light::Studio),
    build: die,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// All the air that crosses a cylinder around the jet goes into the jet.
    #[test]
    fn a_jet_takes_what_flows_to_it() {
        let (b, w, alpha) = (3.5e-3, 7.0, 0.083);
        let jet = integrate_jet(1.2 * PI * b * b * w * w, 1.2, alpha, 0.0, b, 0.3, 300).unwrap();
        let grown = (jet[200].volume_flux - jet[100].volume_flux) / (jet[200].x - jet[100].x);
        // Slope of the path of the smoke at the radius r is the speed inwards over the drift.
        let (r, drift, e) = (0.004, 0.2, 1e-5);
        let inward = -(drawn(r, 2.0, 2.0 + e, alpha * b * w, drift) - r) / e * drift;
        assert!(
            (2.0 * PI * r * inward / grown - 1.0).abs() < 0.01,
            "{grown} {inward}"
        );
    }

    /// The Gaussian vortex bursts where ω R / U = √2 (exact for this model).
    #[test]
    fn the_vortex_bursts_at_the_critical_swirl() {
        let s = Swirl {
            radius: 0.02,
            widening: 0.04,
            speed: 0.1,
            core: 0.006,
            omega: 1.1 * 0.1 / 0.006,
        };
        let x = s.bursts(0.3).unwrap().unwrap();
        // The swirl grows as the radius of the tube.
        let want = (2f64.sqrt() / 1.1 - 1.0) * 0.02 / 0.04;
        assert!((x - want).abs() < 1.5e-3, "{x} {want}");
        let weak = Swirl { omega: 1.0, ..s };
        assert!(weak.bursts(0.3).unwrap().is_none());
    }

    /// The film beside a long bubble carries what the nose pushes aside, and is about 0.7 mm thick.
    #[test]
    fn the_film_beside_a_long_bubble_falls_as_fast_as_it_is_fed() {
        let g = 9.80665;
        let film = RISER - long_bubble(1.0, g);
        let down = g * film.powi(3) / (3.0 * WATER_NU) * 2.0 * PI * RISER;
        assert!((down / (PI * RISER * RISER * slug_rise(g)) - 1.0).abs() < 1e-6);
        assert!((6e-4..8e-4).contains(&film), "{film}");
        // 18 cm/s in a pipe of 26 mm.
        assert!((slug_rise(g) - 0.177).abs() < 1e-3);
    }

    /// Without memory 13 %; and a strand that hangs carries the same flow all along while its weight is held.
    #[test]
    fn strands_swell_and_stretch() {
        assert!((swell(0.0) - 1.13).abs() < 1e-12);
        assert!(swell(10.0) > 1.9 && swell(10.0) < 2.1, "{}", swell(10.0));
        let (n, long, rho_g, eta) = (400, 0.1, 9806.65, 300.0);
        let u = hanging(0.01, long, rho_g, eta, n);
        assert!((u[0] / 0.01 - 1.0).abs() < 1e-9);
        // The pull 3 η A u′ at each height, over the flow A u, is the weight that hangs below it.
        let h = long / n as f64;
        for i in [1, 50, 200, 350] {
            let pull = 3.0 * eta * (u[i + 1] - u[i - 1]) / (2.0 * h) / u[i];
            let below: f64 = u[i..]
                .windows(2)
                .map(|w| 0.5 * rho_g * h * (1.0 / w[0] + 1.0 / w[1]))
                .sum();
            assert!((pull / below - 1.0).abs() < 2e-3, "{i}: {pull} {below}");
        }
    }
}
