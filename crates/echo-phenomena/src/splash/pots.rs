//! Water that boils, drains, pours and tears, and a paste that hardens when it is shaken.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Density, Pressure, Quantity, Temperature};
use echo_fluid::dispersed::cavitation_inception;
use echo_fluid::flow_structures::free_surface_drop;
use echo_fluid::phase_change::boiling::saturation_pressure;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::{Material, Scattering, SpectralSurface};
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use super::tools::{blend, iso, light_pad, painted, plain_glass, plain_water, text};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Vapour or air inside of water, with one index for all colours.
fn hollow() -> Material {
    Material::surface(SpectralSurface::Dielectric {
        glass: Glass::from_function("vapour", [0.3, 0.9], |_| 1.000_27),
        alpha: 0.0,
        exterior: Some(Glass::from_function("water", [0.3, 0.9], |_| 1.333)),
        scattering: Scattering::Single,
    })
}

/// Ball pressed flat to the ratio `e` of its height to its width, with the volume of the unit ball.
fn oblate(e: f64, rows: usize, segments: usize) -> Surf {
    let a = e.powf(-1.0 / 3.0);
    Surf::lathe(
        &(0..=rows)
            .map(|i| {
                let (s, c) = (PI * (i as f64 / rows as f64 - 0.5)).sin_cos();
                (if i % rows == 0 { 0.0 } else { a * c }, a * e * s)
            })
            .collect::<Vec<_>>(),
        segments,
    )
}

/// Water and steam at 100 °C (IAPWS, rounded): densities, surface tension, heat of vaporisation.
const HOT: (f64, f64, f64, f64) = (958.0, 0.598, 0.0589, 2.257e6);

/// Diameter of a bubble when it leaves a hot wall: Fritz (1935), `0.0208 θ √(σ / g Δρ)` with the contact
/// angle in degrees.
fn leaving(g: f64, angle: f64) -> f64 {
    let (rho, steam, tension, _) = HOT;
    0.0208 * angle * (tension / (g * (rho - steam))).sqrt()
}

/// Speed of a steam bubble of the radius `a` (of the ball of its volume) that is too large to stay round:
/// `√(σ / ρ a + g a)`, Mendelson (1967), *AIChE J.* 13, 250 (cited from memory, unverified); for wide caps it goes over into the law of Davies
/// & Taylor (1950), `0.707 √(g d)`. It holds above a diameter of about 1.3 mm; boiling bubbles are larger.
fn rising(g: f64, a: f64) -> f64 {
    let (rho, _, tension, _) = HOT;
    (tension / (rho * a) + g * a).sqrt()
}

fn boiling(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (rho, steam, tension, latent) = HOT;
    let power = cx.get("power");
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB011);
    let (r, tall, wall) = (0.088, 0.115, 0.0028);
    let bottom = 0.006;
    let fill = 0.078;
    // All the heat makes steam once the water boils: volume per second.
    let supply = power / (latent * steam);
    let small = leaving(g, 40.0);
    // Rate of one place after Zuber (1963): `f D = 0.59 (σ g Δρ / ρ²)^(1/4)`.
    let beat = 0.59 * (tension * g * (rho - steam) / (rho * rho)).powf(0.25) / small;
    let sites = supply / (beat * PI / 6.0 * small.powi(3));
    let mut copies = Vec::new();
    let shapes = [1.0, 0.8, 0.6, 0.45];
    let meshes = shapes
        .iter()
        .map(|&e| shared(oblate(e, 14, 24), true))
        .collect::<Result<Vec<_>, _>>()?;
    let put = |copies: &mut Vec<HerdCopy>, p: V, a: f64, tilt: V| {
        // Flattened by the drag: Wellek et al. (1966), E = 1 / (1 + 0.163 Eo^0.757).
        let eo = g * (rho - steam) * 4.0 * a * a / tension;
        let e = 1.0 / (1.0 + 0.163 * eo.powf(0.757));
        let k = shapes
            .iter()
            .enumerate()
            .min_by(|x, y| (x.1 - e).abs().total_cmp(&(y.1 - e).abs()))
            .map_or(0, |x| x.0);
        copies.push(HerdCopy {
            mesh: k as u32,
            rotation: upright(v(tilt.x, 1.0, tilt.z), 0.0),
            scale: a,
            position: p,
        });
    };
    // Bubbles that still sit on the bottom and grow, `a ∝ √t`.
    let mut taken: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..(sites.min(1600.0)) as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let q = 0.95 * r * u(0).sqrt();
        let (s, c) = (2.0 * PI * u(1)).sin_cos();
        let part = (cx.time * beat * (0.7 + 0.6 * u(3)) + u(2)).fract();
        let a = 0.5 * small * part.sqrt().max(0.12) * (0.7 + 0.5 * u(4));
        let (x, z) = (q * c, q * s);
        if taken
            .iter()
            .any(|t| (t.0 - x).hypot(t.1 - z) < 1.05 * (t.2 + a))
        {
            continue;
        }
        taken.push((x, z, a));
        put(&mut copies, v(x, bottom + 2e-4 + a, z), a, v(0.0, 0.0, 0.0));
    }
    // Above, bubbles have run together. The gas on its way holds `supply × time to rise`; the sizes are
    // spread evenly in their logarithm between the leaving size and the largest stable cap.
    let depth = fill - bottom;
    let mut gas = 0.0;
    let mut mounds: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut held: Vec<(V, f64)> = Vec::new();
    for i in 0..5000u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let a = 0.5 * small * (4.2f64).powf(u(0).powf(1.4)) * 1.1;
        // The water between them is drawn along at some 0.08 m/s.
        let speed = rising(g, a) + 0.08;
        let goal = supply * depth / 0.32;
        if gas > goal {
            break;
        }
        let life = depth / speed;
        let part = (cx.time / life + u(1)).fract();
        let y = bottom + 0.004 + a + part * depth;
        // Streams of bubbles draw together towards the middle as they rise.
        let q = 0.93 * (r - a) * u(2).sqrt() * (1.0 - 0.15 * part);
        let turn = 2.0 * PI * u(3) + 0.5 * (9.0 * part + 6.0 * u(4)).sin() * (0.004 / (q + 0.004));
        let p = v(q * turn.cos(), y, q * turn.sin());
        gas += 4.0 / 3.0 * PI * a.powi(3);
        if y + 0.6 * a > fill - 0.004 {
            // At the surface: a dome of water with a skin.
            mounds.push((p.x, p.z, a, ((y - fill + 0.004) / (1.6 * a) + 0.4).min(1.0)));
            continue;
        }
        if held.iter().any(|(c, b)| (*c - p).norm() < 1.02 * (a + b)) {
            continue;
        }
        held.push((p, a));
        put(
            &mut copies,
            p,
            a,
            v(0.5 * (u(5) - 0.5), 0.0, 0.5 * (u(6) - 0.5)),
        );
    }
    // Surface thrown up by the bubbles that arrive: rough by the head of their rise, u² / 2g.
    let swell = (0.5 * 0.35f64.powi(2) / g).min(0.012) * (power / 1500.0).powf(0.4);
    let top = |x: f64, z: f64| {
        let mut h = fill
            + swell * 1.5 * noise(seed + 1, v(x * 38.0, 6.0 * cx.time, z * 38.0), 3)
            + 0.35 * swell * noise(seed + 2, v(x * 150.0, 14.0 * cx.time, z * 150.0), 2);
        for (mx, mz, a, up) in &mounds {
            let d = ((x - mx).powi(2) + (z - mz).powi(2)) / (a * a);
            if d < 6.0 {
                h += 0.75 * a * up * (1.0 - d / 1.7).max(0.0).sqrt() + 0.12 * a * (-d).exp();
            }
        }
        h.clamp(fill - 0.02, tall + bottom - 0.004)
    };
    let gap = 2.5e-5;
    let (na, nr) = (420usize, 170usize);
    let mut water = Surf::grid(na, nr, true, |a, b| {
        let q = (r - gap) * (1.0 - b);
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (x, z) = (q * c, -q * s);
        v(x, top(x, z), z)
    });
    // Side and bottom of the water.
    water.add(Surf::grid(na, 12, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (x, z) = ((r - gap) * c, -(r - gap) * s);
        let foot = bottom + gap;
        v(x, foot + (top(x, z) - foot) * b, z)
    }));
    water.add(Surf::grid(na, 1, true, |a, b| {
        let q = (r - gap) * b;
        let (s, c) = (2.0 * PI * a).sin_cos();
        v(q * c, bottom + gap, -q * s)
    }));
    let mut pot = Surf::lathe(
        &[
            (0.0, 0.0),
            (r - 0.004, 0.0),
            (r + wall, 0.006),
            (r + wall, tall),
            (r + wall + 0.003, tall + 0.002),
            (r + wall + 0.002, tall + 0.005),
            (r, tall + 0.003),
            (r, bottom + 0.0),
            (0.0, bottom),
        ],
        220,
    );
    let handle: Vec<V> = (0..=24)
        .map(|i| {
            let q = PI * f64::from(i) / 24.0;
            v(r + wall + 0.034 * q.sin(), 0.075 + 0.022 * q.cos(), 0.0)
        })
        .collect();
    for side in [1.0, -1.0] {
        let mut h = Surf::tube(&handle, 20, |_| 0.0048);
        h.map(|p| v(side * p.x, p.y, side * p.z));
        pot.add(h);
    }
    // Hob: black glass over the coil.
    let base = 0.012;
    let hob = Surf::block(v(-0.16, 0.0, -0.15), v(0.16, base, 0.15), 0.002);
    let ring = Surf::lathe(&[(0.094, base + 6e-5), (0.097, base + 6e-5)], 160);
    let mut ring = ring;
    ring.t.iter_mut().for_each(|t| t.swap(1, 2));
    let up = v(0.0, base + 2e-4, 0.0);
    pot.map(|p| p + up);
    water.map(|p| p + up);
    copies.iter_mut().for_each(|c| c.position = c.position + up);
    let mut parts = Parts::from(vec![
        pot.round(plain_glass()?)?,
        water.round(plain_water()?)?,
        herd(meshes, copies, hollow()),
        hob.with(stuff::glaze([0.012, 0.012, 0.013], 0.04, 881)?)?,
        ring.with(matte([0.45, 0.45, 0.45]))?,
        light_pad(v(-0.30, 0.0, -0.25), v(0.26, 0.34, -0.242))?,
    ]);
    // Steam: the room takes it up; drops form where it cools.
    let rim = [0.0, tall + base + 0.004, 0.0];
    let mut source = crate::air::open_water(rim, r, 99.0, 21.0, 0.45);
    source.vapour = power / latent;
    source.heat += 0.03 * power;
    let solid = echo_atmos::air::Obstacle::Can([0.0; 3], [0.0, tall + base, 0.0], r + wall);
    if cx.air.is_some() {
        parts.sources.push(source);
        parts.obstacles.push(solid);
    } else if cx.get("steam") > 0.5 {
        let setup = crate::air::Setup {
            lo: [-0.2, 0.0, -0.2],
            hi: [0.2, 0.56, 0.2],
            cells: 40,
            celsius: 21.0,
            humidity: 0.45,
            nuclei: 5e10,
            time: 1.2 + cx.time,
            start: (seed, 0.05),
            wind: [0.03, 0.0],
            ..crate::air::Setup::default()
        };
        let (seen, _) = setup.share(cx.params, &[source], &[solid])?;
        parts.volumes.extend(seen.volumes);
    }
    Ok(parts)
}

/// Dark blue-green glaze of the basin: the shine of the water stands out on it.
const BASIN: [f64; 3] = [0.035, 0.085, 0.10];

fn vortex(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let circulation = 1e-4 * cx.get("circulation");
    let level = 0.01 * cx.get("depth");
    let floor = 0.020;
    let (hole, rim) = (0.017, 0.155);
    let seed = cx.count("seed") as u64;
    // Free vortex: the surface falls by Γ² / (8 π² g r²). Close to the axis viscosity makes the water turn
    // like a solid; that core, of the width √(4ν/a) (Burgers), is narrower than the hollow here.
    let fall = |q: f64| free_surface_drop(circulation, g, q).map_err(text);
    // Hollow core where the surface reaches the drain.
    let open = {
        let (mut lo, mut hi) = (1e-5, rim);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if fall(mid)? > level + 0.03 {
                lo = mid
            } else {
                hi = mid
            }
        }
        hi
    };
    let through = open < 0.8 * hole;
    let bowl = |q: f64| {
        // Basin: nearly level bottom that dips into the drain, walls that curve up.
        floor + 0.006 * (q / rim).powi(2) + 0.075 * ((q - 0.105).max(0.0) / 0.05).powf(2.2)
    };
    let gap = 3e-5;
    // Edge where the water meets the wall.
    let (mut lo, mut hi) = (0.05, rim + 0.02);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if bowl(mid) < floor + level {
            lo = mid
        } else {
            hi = mid
        }
    }
    let shore = lo;
    let turn = |q: f64| circulation / (2.0 * PI * q * q);
    let ripple = |x: f64, z: f64| {
        let q = x.hypot(z).max(1e-4);
        // Small waves that the turning water winds up into spirals.
        let a = z.atan2(x) + 0.028 / (q + 0.012) - turn(q.max(0.02)) * cx.time * 0.2;
        let u = v(q * 42.0, 1.8 * a.cos(), 1.8 * a.sin());
        0.00075
            * noise(seed, u, 3)
            * ((q - open) / 0.02).clamp(0.0, 1.0)
            * ((shore - q) / 0.02).clamp(0.0, 1.0)
    };
    let (na, nr) = (480usize, 300usize);
    let inner = if through { open } else { 1e-4 };
    let mut falls = Vec::with_capacity(nr + 1);
    for j in 0..=nr {
        let b = j as f64 / nr as f64;
        let q = inner + (shore - 2.0 * gap - inner) * (1.0 - b).powf(1.7);
        falls.push((q, fall(q.max(0.6 * open))?.min(level + 0.03)));
    }
    let water = Surf::grid(na, nr, true, |a, b| {
        let (q, down) = falls[(b * nr as f64).round() as usize];
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (x, z) = (q * c, -q * s);
        v(x, floor + level - down + ripple(x, z), z)
    });
    let mut basin = vec![
        (hole + 0.003, floor - 0.05),
        (hole + 0.02, floor - 0.012),
        (0.11, floor - 0.012),
    ];
    for i in 0..=20 {
        let q = 0.115 + (rim + 0.012 - 0.115) * f64::from(i) / 20.0;
        basin.push((q + 0.009, bowl(q) - 0.006));
    }
    let (er, ey) = (rim + 0.012, bowl(rim + 0.012));
    basin.push((er + 0.016, ey + 0.004));
    basin.push((er + 0.012, ey + 0.009));
    basin.push((er + 0.004, ey + 0.007));
    for i in 0..=60 {
        let q = er + (hole + 0.010 - er) * f64::from(i) / 60.0;
        basin.push((q, bowl(q)));
    }
    let basin = Surf::lathe(&basin, 240);
    let drain = Surf::lathe(
        &[
            (hole + 0.012, bowl(hole + 0.012) + 2e-5),
            (hole + 0.009, floor + 0.0009),
            (hole + 0.002, floor + 0.0007),
            (hole, floor - 0.002),
            (hole, floor - 0.05),
            (0.0, floor - 0.05),
        ],
        120,
    );
    // Shavings of wood: they float round with the water, and show which way it goes.
    let leaf = shared(
        Surf::block(v(-1.0, -0.09, -0.30), v(1.0, 0.09, 0.30), 0.05),
        false,
    )?;
    let rng = Rng::new(seed, 0x7EA);
    let mut leaves = Vec::new();
    for i in 0..cx.count("leaves") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let q = (open.max(0.006) + 0.004) + (shore - 0.02) * u(0).powf(0.75);
        if q > shore - 0.006 {
            continue;
        }
        let a = 2.0 * PI * u(1) - turn(q) * cx.time;
        let (s, c) = a.sin_cos();
        let (x, z) = (q * c, q * s);
        let e = 1e-4;
        let slope = (fall(q)? - fall(q + e)?) / e;
        // The surface falls towards the axis.
        let up = v(-slope * c, 1.0, -slope * s);
        leaves.push(HerdCopy {
            mesh: 0,
            rotation: upright(up, 1.2 * u(2) - a + 0.5 * PI),
            scale: 0.0011 + 0.0016 * u(3),
            position: v(x, floor + level - fall(q)? + ripple(x, z) + 2.2e-4, z),
        });
    }
    // The basin hangs in a worktop of stone.
    let up = v(0.0, 0.05, 0.0);
    let brink = er + 0.011;
    let top = Surf::grid(160, 1, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let q = if b < 0.5 {
            0.62 / s.abs().max(c.abs())
        } else {
            brink
        };
        v(q * c, up.y + ey + 0.0035, -q * s)
    });
    let mut parts = Vec::new();
    // The water is drawn as a clear layer on what is seen through it from straight above: basin, steel ring,
    // open pipe. The bending of the view at a slant is left out; paths would find the bottom too rarely.
    let mut water = water;
    let slope_shift = |q: f64| {
        // Where a ray from above meets the bottom behind the sloping surface: Snell for small angles.
        let e = 1e-4;
        let depth = (floor + level - fall(q).unwrap_or(0.0)) - bowl(q);
        let tilt = (fall(q).unwrap_or(0.0) - fall(q + e).unwrap_or(0.0)) / e;
        q + depth.max(0.0) * (tilt.atan() - (tilt.atan().sin() / 1.333).asin()).tan()
    };
    let shades = [
        [0.004, 0.005, 0.005],
        [0.16, 0.17, 0.17],
        [0.13, 0.135, 0.135],
        BASIN.map(|c| 0.88 * c),
        BASIN,
    ];
    water.map(|p| p + up);
    painted(
        &mut parts,
        &water,
        shades.len(),
        |p| {
            let q = p.x.hypot(p.z);
            let at = if q < 1.3 * open.max(0.004) {
                0.5 * q
            } else {
                slope_shift(q)
            };
            let deep = p.y - up.y - bowl(q);
            let k = if at < hole {
                0
            } else if at < hole + 0.002 || (at - hole - 0.0062).abs() < 0.0006 {
                1
            } else if at < hole + 0.007 {
                2
            } else if deep > 0.018 {
                3
            } else {
                4
            };
            (f64::from(k) + 0.5) / 5.0
        },
        |t| {
            let k = ((t * 5.0) as usize).min(4);
            coat(rgb::reflectance(shades[k]), "water", Vec::new(), 0.0)
        },
    )?;
    for (mut s, m) in [
        (basin, stuff::glaze(BASIN, 0.05, 882)?),
        (drain, metal("Cr", 0.09)?),
    ] {
        s.map(|p| p + up);
        parts.push(s.round(m)?);
    }
    parts.push(top.with(stuff::stone("rock_limestone", 883)?)?);
    leaves.iter_mut().for_each(|c| c.position = c.position + up);
    if !leaves.is_empty() {
        parts.push(herd(vec![leaf], leaves, matte([0.62, 0.50, 0.33])));
    }
    Ok(parts.into())
}

/// Stream from a tap onto a level dish and the round jump around the place where it lands.
struct Pour {
    mouth: f64,
    flow: f64,
    fall: f64,
    gravity: f64,
}

/// Kinematic viscosity of water at 20 °C.
const NU: f64 = 1.004e-6;

impl Pour {
    fn speed(&self, down: f64) -> f64 {
        let u = self.flow / (PI * self.mouth * self.mouth);
        (u * u + 2.0 * self.gravity * down).sqrt()
    }

    fn radius(&self, down: f64) -> f64 {
        (self.flow / (PI * self.speed(down))).sqrt()
    }

    fn reynolds(&self) -> f64 {
        2.0 * self.flow / (PI * self.mouth * NU)
    }

    /// Radius of the round hydraulic jump: Bohr et al. (1993), `0.73 q^(5/8) ν^(-3/8) g^(-1/8)` with the
    /// flow over 2π.
    fn jump(&self) -> f64 {
        0.73 * (self.flow / (2.0 * PI)).powf(0.625) * NU.powf(-0.375) * self.gravity.powf(-0.125)
    }
}

fn taps(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let seed = cx.count("seed") as u64;
    let floor = 0.007;
    let fall = 0.075;
    let mut water = Surf::default();
    let mut pools = Surf::default();
    let mut dishes = Surf::default();
    let mut spouts = Surf::default();
    let rim = 0.041;
    for (n, (x0, key)) in [(-0.049, "slow"), (0.049, "fast")].into_iter().enumerate() {
        let p = Pour {
            mouth: 0.5e-3 * cx.get("mouth"),
            flow: 1e-6 * cx.get(key),
            fall,
            gravity: g,
        };
        let top = floor + p.fall;
        let re = p.reynolds();
        // Between about 2300 and 4000 the flow in the pipe turns from smooth to turbulent.
        let rough = ((re - 2300.0) / 1700.0).clamp(0.0, 1.0);
        let jump = p.jump().min(0.93 * rim);
        let (thin, deep) = (3.5e-4, 0.0034);
        let r_end = p.radius(p.fall);
        // Depth of the water on the dish.
        let film = |q: f64| {
            // Boundary layer and the liquid outside of it (Watson 1964): about r_end²/2q, then growing.
            let run = r_end * r_end / (2.0 * q) + 0.9 * NU * q * q / (p.flow / (2.0 * PI));
            let step = 1.0 / (1.0 + (-(q - jump) / 0.0011).exp());
            let before = run.max(thin);
            before
                + (deep - before).max(0.0) * step
                + 0.0006 * (-((q - jump - 0.004) / 0.0025).powi(2)).exp()
        };
        let edge = rim - 3e-5;
        let foot = 1.5 * r_end;
        let sheet: Vec<(f64, f64)> = (0..=150)
            .map(|i| {
                let q = edge + (foot - edge) * f64::from(i) / 150.0;
                (q, floor + film(q))
            })
            .collect();
        // The stream meets the dish with a small fillet.
        let mut outline = vec![
            (0.0, floor + 2e-5),
            (foot, floor + 2e-5),
            (foot, floor + film(foot)),
        ];
        for i in 1..=8 {
            let a = 0.5 * PI * f64::from(i) / 8.0;
            let q = foot - 0.5 * r_end * a.sin();
            outline.push((q, floor + film(foot) + 0.5 * r_end * (1.0 - a.cos())));
        }
        let start = floor + film(1.5 * r_end) + 0.5 * r_end;
        let rows = 420;
        for i in 1..=rows {
            let y = start + (top - start) * f64::from(i) / f64::from(rows);
            outline.push((p.radius(top - y), y));
        }
        outline.push((0.0, top));
        let mut s = Surf::lathe(&outline, 150);
        let u0 = p.speed(0.0);
        let stir = |w: &mut V| {
            let q = w.x.hypot(w.z);
            let a = w.z.atan2(w.x);
            if w.y > start - 1e-6 && w.y < top - 1e-6 {
                let down = top - w.y;
                // Eddies of the pipe push the surface once the wall no longer holds it: their height grows to
                // about a tenth of the radius within some widths. Those of the size of the stream are the
                // strongest (−5/3 law below). They ride with the water: phase in the time since the mouth.
                let clock = (p.speed(down) - u0) / g;
                let ride = (cx.time - clock) * u0 / p.mouth;
                let grow = (down / (6.0 * p.mouth)).min(1.0);
                let e = 0.17
                    * rough
                    * grow
                    * noise(
                        seed + n as u64,
                        v(1.5 * a.cos(), 1.05 * ride, 1.5 * a.sin()),
                        4,
                    );
                w.x *= 1.0 + e;
                w.z *= 1.0 + e;
            } else if w.y > floor + 1e-4 && q > 1.3 * r_end && q < edge - 0.001 {
                let far = 1.0 / (1.0 + (-(q - jump) / 0.002).exp());
                let k = v(w.x * 260.0, 9.0 * cx.time, w.z * 260.0);
                let turn = v(3.0 * a.cos(), 26.0 * (q * 14.0 - cx.time), 3.0 * a.sin());
                w.y += (0.00005 + 0.0009 * rough) * far * noise(seed + 5, k, 3)
                    + 0.00022 * rough * (1.0 - far) * noise(seed + 6, turn, 3).max(-0.6);
            }
        };
        s.v.par_iter_mut().for_each(stir);
        // The film on the dish is drawn as a clear layer on its glaze, the stream as clear water.
        let mut film_ = Surf::lathe(&sheet, 300);
        film_.v.par_iter_mut().for_each(stir);
        film_.map(|w| w + v(x0, 0.0, 0.0));
        s.map(|w| w + v(x0, 0.0, 0.0));
        pools.add(film_);
        water.add(s);
        let mut dish = Surf::lathe(
            &[
                (0.0, 0.0),
                (0.7 * rim, 0.0),
                (rim + 0.004, 0.004),
                (rim + 0.007, 0.0135),
                (rim + 0.0055, 0.015),
                (rim + 0.0035, 0.0135),
                (rim, floor + 0.0015),
                (rim - 0.002, floor),
                (0.0, floor),
            ],
            200,
        );
        dish.map(|w| w + v(x0, 0.0, 0.0));
        dishes.add(dish);
        let m = p.mouth;
        let mut spout = Surf::lathe(
            &[
                (m + 2e-5, top - 0.002),
                (m + 0.0016, top - 0.002),
                (m + 0.0022, top - 0.001),
                (m + 0.0022, top + 0.016),
                (m + 0.0032, top + 0.018),
                (m + 0.0032, top + 0.10),
                (0.0, top + 0.10),
                (0.0, top + 2e-4),
                (m + 2e-5, top + 2e-4),
            ],
            64,
        );
        spout.map(|w| w + v(x0, 0.0, 0.0));
        spouts.add(spout);
    }
    Ok(vec![
        water.round(plain_water()?)?,
        pools.round(coat(
            rgb::reflectance([0.10, 0.17, 0.24]),
            "water",
            Vec::new(),
            0.0,
        )?)?,
        dishes.round(stuff::glaze([0.10, 0.17, 0.24], 0.05, 884)?)?,
        spouts.round(metal("Cr", 0.06)?)?,
        // Dark board behind, light from both sides: the edges and the waves of clear water stand out.
        Surf::block(v(-0.16, 0.0, -0.13), v(0.16, 0.26, -0.127), 0.0005)
            .with(stuff::plaster([0.012, 0.013, 0.015], 888)?)?,
        light_pad(v(-0.168, 0.0, -0.12), v(-0.160, 0.22, 0.06))?,
        light_pad(v(0.160, 0.0, -0.12), v(0.168, 0.22, 0.06))?,
    ]
    .into())
}

fn cornstarch(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let n = cx.si("fluid.existing_s05_c.thickening_exponent")?;
    let (hertz, swing) = (cx.get("frequency"), 1e-3 * cx.get("swing"));
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC057);
    let speed = 2.0 * PI * hertz * swing;
    let push = 2.0 * PI * hertz * speed / g;
    let deep = 0.009;
    // Shear in the layer in one swing against that where the paste starts to thicken, about 5 /s
    // (Fall et al. 2008); its viscosity grows with the power n − 1.
    let shear = speed / deep;
    let stiff = 2.0 * (shear / 5.0).max(1.0).powf(n - 1.0);
    // Fingers keep standing if the paste sinks by less than itself in the time of some swings.
    let tall =
        (speed * speed / (2.0 * g) + 1.2e-6 * stiff * push * push / (g * deep) * 100.0).min(0.045);
    // The layer breaks up above some ten times gravity (Merkt et al. 2004, PRL 92, 184501).
    let alive = ((push - 6.0) / 6.0).clamp(0.0, 1.0);
    let r = 0.075;
    let floor = 0.012;
    let shake = swing * (2.0 * PI * hertz * cx.time).sin();
    struct Finger {
        path: Vec<(V, f64)>,
    }
    let clock = 0.9 * cx.time;
    let mut fingers = Vec::new();
    for i in 0..cx.count("fingers") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let q = 0.72 * r * (0.08 + 0.92 * u(0)).sqrt();
        let a = 2.0 * PI * (f64::from(i) * 0.381_966 + 0.10 * u(1));
        let life = (0.5 + 0.5 * (clock * (1.5 + u(2)) + 2.0 * PI * u(3)).sin()).powf(0.7);
        let high = alive * tall * (0.45 + 0.75 * u(4)) * (0.35 + 0.65 * life);
        let thick = 0.0036 + 0.0034 * u(5);
        let foot = v(q * a.cos(), floor + 0.4 * deep, q * a.sin());
        let steps = 14;
        let path = (0..=steps)
            .map(|k| {
                let s = f64::from(k) / f64::from(steps);
                let w = v(3.1 * s + 7.0 * f64::from(i), 1.3 * clock, 0.0);
                let bend = 0.42 * high * s * s;
                let p = foot
                    + v(
                        bend * noise(seed + 2, w, 2) * 2.0,
                        high * s * (1.0 + 0.12 * noise(seed + 3, w, 2)),
                        bend * noise(seed + 4, w, 2) * 2.0,
                    );
                // Wide foot, waist, heavy head.
                let t = thick
                    * (1.0 + 1.1 * (1.0 - s).powi(4) - 0.35 * (PI * s).sin()
                        + 0.10 * (s - 0.75).max(0.0) * 4.0
                        + 0.22 * noise(seed + 6, w * 1.7, 2));
                (p, t)
            })
            .collect();
        fingers.push(Finger { path });
    }
    // Holes that stay open, a few layer depths wide.
    let holes: Vec<(f64, f64, f64)> = (0..5u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 9, k);
            let q = 0.75 * r * u(0).sqrt();
            let a = 2.0 * PI * u(1);
            (q * a.cos(), q * a.sin(), alive * deep * (0.5 + 0.7 * u(2)))
        })
        .collect();
    let body = |p: V| {
        let q = p.x.hypot(p.z);
        let wave = alive * 0.0034 * noise(seed + 7, v(p.x * 75.0, 1.6 * clock, p.z * 75.0), 3);
        let mut top = floor + deep + wave;
        for (x, z, w) in &holes {
            let d = (p.x - x).hypot(p.z - z);
            top -= 1.25 * deep * (1.0 - smooth((d - w) / (0.7 * deep)))
                - 0.0022 * alive * (-((d - w - 0.8 * deep) / (0.4 * deep)).powi(2)).exp();
        }
        let mut d = top - p.y;
        for f in &fingers {
            let first = f.path[0].0;
            if (p.x - first.x).hypot(p.z - first.z) > 0.055 {
                continue;
            }
            let mut near = -1.0f64;
            for w in f.path.windows(2) {
                near = near.max(super::tools::rod(p, w[0].0, w[1].0, w[0].1, w[1].1));
            }
            d = blend(d, near, 0.011);
        }
        d.min(r - 4e-4 - q).min(p.y - floor + 2e-4)
    };
    let edge = r + 0.0016;
    let mut paste = iso(
        v(-edge, floor - 0.0020, -edge),
        v(edge, floor + deep + 1.9 * tall + 0.022, edge),
        cx.get("grain") * 1e-3,
        body,
    );
    paste.map(|p| p + v(0.0, shake, 0.0));
    let mut dish = Surf::lathe(
        &[
            (0.0, floor - 0.004),
            (r + 0.003, floor - 0.004),
            (r + 0.003, floor + 0.020),
            (r + 0.0015, floor + 0.021),
            (r, floor + 0.020),
            (r, floor),
            (0.0, floor),
        ],
        200,
    );
    dish.map(|p| p + v(0.0, shake, 0.0));
    // Loudspeaker under the dish.
    let speaker = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.092, 0.0),
            (0.095, 0.003),
            (0.095, 0.010),
            (0.092, 0.013),
            (0.087, 0.0145),
            (0.082, 0.012),
            (0.0795, 0.008),
            (0.0, 0.006),
        ],
        200,
    );
    // Starch in water: white, slightly warm, with a wet gloss.
    let white = coat(
        rgb::reflectance([0.80, 0.77, 0.69]),
        "water",
        Vec::new(),
        0.03,
    )?;
    Ok(vec![
        paste.round(white)?,
        dish.round(stuff::glaze([0.02, 0.02, 0.022], 0.2, 885)?)?,
        speaker.round(stuff::glaze([0.03, 0.03, 0.03], 0.35, 886)?)?,
    ]
    .into())
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Radius (m) of the hollow core of a line vortex: where the pressure `p − ρ Γ² / (8 π² r²)` has fallen to
/// that of the vapour.
fn hollow_core(density: f64, circulation: f64, above_vapour: f64) -> f64 {
    circulation / (2.0 * PI) * (density / (2.0 * above_vapour)).sqrt()
}

fn propeller(cx: &Cx) -> Result<Parts, String> {
    let r = 0.125;
    let turns = cx.get("turns");
    let omega = 2.0 * PI * turns;
    let ambient = 1e3 * cx.get("pressure");
    let vapour = saturation_pressure(Temperature::new(293.15))
        .map_err(text)?
        .value();
    let density = cx.si("fluid.existing_s05_b.water_density")?;
    let advance = 0.75 * turns * 2.0 * r;
    let tip = (omega * r).hypot(advance);
    let blades = 4;
    // Thrust coefficient of a common propeller at this advance (0.18, unverified); the lift of each blade,
    // ρ Γ ω r, adds up to the thrust.
    let thrust = 0.18 * density * turns * turns * (2.0 * r).powi(4);
    let circulation =
        2.0 * thrust / (f64::from(blades) * density * omega * r * r * (1.0 - 0.2f64.powi(2)));
    let core = hollow_core(density, circulation, (ambient - vapour).max(1.0));
    // Suction side near the tip: pressure coefficient −0.55 (unverified).
    let torn = cavitation_inception(
        Pressure::new(ambient),
        Pressure::new(vapour),
        Density::new(density),
        Quantity::new(tip),
        Quantity::new(-0.55),
    )
    .map_err(text)?;
    let spin = omega * cx.time;
    let axis = 0.20;
    let seed = cx.count("seed") as u64;
    // The flow goes along +x. Blade: chord, thickness, skew and pitch against the radius.
    let blade = |k: i32| {
        let phase = 2.0 * PI * f64::from(k) / f64::from(blades);
        Surf::grid(56, 60, true, |a, b| {
            let q = 0.17 + 0.83 * b;
            let rad = r * q;
            let round = (1.0 - ((q - 0.17) / 0.83).powi(8)).max(0.0).sqrt();
            let chord = r * (0.42 + 0.62 * (PI * ((q - 0.17) / 0.83).powf(0.85)).sin()) * round;
            let thick = r * 0.055 * (1.0 - 0.85 * q) * round.max(0.05);
            let pitch = (1.05 * 2.0 * r / (2.0 * PI * rad)).atan();
            let (s, c) = (2.0 * PI * a).sin_cos();
            // Section: thin lens, thicker ahead.
            let along = 0.5 * chord * c;
            let across = thick * s * (1.0 + 0.35 * c) + 0.035 * chord * (1.0 - c * c);
            let skew = 0.55 * (q - 0.17).powi(2);
            let turn = phase + skew + along * pitch.cos() / rad;
            let x = along * pitch.sin() - across * pitch.cos() + 0.05 * r * q;
            let (ts, tc) = turn.sin_cos();
            v(x, rad * tc, rad * ts)
        })
    };
    let turned = |p: V| {
        let (s, c) = spin.sin_cos();
        v(p.x, axis + p.y * c - p.z * s, p.y * s + p.z * c)
    };
    let mut bronze = Surf::default();
    for k in 0..blades {
        bronze.add(blade(k));
    }
    let mut hub = Surf::lathe(
        &[
            (0.0, -0.034),
            (0.012, -0.033),
            (0.019, -0.026),
            (0.0235, -0.012),
            (0.0245, 0.010),
            (0.0225, 0.028),
            (0.0, 0.0281),
        ],
        64,
    );
    // The cap points downstream.
    hub.map(|p| v(-p.y, p.x, p.z));
    bronze.add(hub);
    bronze.map(turned);
    let shaft = Surf::tube(&[v(-0.60, axis, 0.0), v(-0.0282, axis, 0.0)], 48, |_| {
        0.0125
    });
    // Tip vortices: helices that leave each tip and go back with the water.
    let mut hollows = Surf::default();
    let mut bubbles = Vec::new();
    let rng = Rng::new(seed, 0xCA41);
    let steps = 900;
    let far = 2.1;
    for k in 0..blades {
        let phase = 2.0 * PI * f64::from(k) / f64::from(blades) + 0.55 * 0.83f64.powi(2);
        let at = |q: f64| {
            let turn = 2.0 * PI * far * q;
            // The wake draws in by a few per cent behind the propeller.
            let rad = r * (0.985 - 0.055 * (1.0 - (-turn / 1.5).exp()));
            let (s, c) = (phase - turn).sin_cos();
            let sway = 0.0035 * (turn / 6.0).min(1.0);
            let w = v(turn * 1.3, 0.0, 4.0 * f64::from(k));
            v(
                0.05 * r + 0.75 * 2.0 * r * turn / (2.0 * PI) + sway * noise(seed, w, 2),
                (rad + sway * noise(seed + 1, w, 2)) * c,
                (rad + sway * noise(seed + 2, w, 2)) * s,
            )
        };
        let path: Vec<V> = (0..=steps)
            .map(|i| turned(at(f64::from(i) / f64::from(steps))))
            .collect();
        if core > 5e-5 {
            let fat = |i: usize| {
                let q = i as f64 / f64::from(steps);
                let turn = 2.0 * PI * far * q;
                // Rolls up behind the tip, then waves run along the hollow core and it dies out as the
                // vortex spreads.
                let a = core * (turn / 0.35).min(1.0).powf(0.6) * (1.0 - 0.45 * q);
                a * (1.0 + 0.16 * noise(seed + 3, v(turn * 9.0, 0.0, 5.0 * f64::from(k)), 3))
            };
            let mut tube = Surf::tube(&path, 22, fat);
            // The core is not round: it is wrung like a rope.
            for (i, ring) in tube.v.chunks_mut(22).enumerate() {
                let c = path[i.min(path.len() - 1)];
                for (j, p) in ring.iter_mut().enumerate() {
                    let a = 2.0 * PI * j as f64 / 22.0 * 2.0 + i as f64 * 0.10;
                    *p = c + (*p - c) * (1.0 + 0.16 * a.cos());
                }
            }
            hollows.add(tube);
        }
        if torn {
            // Cloud of bubbles that the sheet on the suction side sheds near the tip.
            for i in 0..2600u32 {
                let u = |j| rng.uniform_f64(i, k as u32, j);
                let late = u(0).powf(1.8);
                let turn = -0.42 + 2.1 * late;
                let rad = r * (0.985 - 0.30 * u(1).powf(1.6) * (1.0 - 0.6 * late));
                let (s, c) = (phase - turn).sin_cos();
                let x = 0.05 * r
                    + 0.75 * 2.0 * r * turn / (2.0 * PI)
                    + 0.010 * (u(2) - 0.35) * (1.0 + 2.0 * late);
                let size = 0.0012 * (0.12f64).powf(u(3)) * (1.0 - 0.55 * late);
                bubbles.push(HerdCopy {
                    mesh: 0,
                    rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                    scale: size,
                    position: turned(v(
                        x,
                        rad * c + 0.004 * (u(4) - 0.5),
                        rad * s + 0.004 * (u(5) - 0.5),
                    )),
                });
            }
        }
    }
    // Wall of the tunnel far behind, painted dark blue.
    let wall = Surf::grid(1, 1, false, |a, b| {
        v(3.0 * (2.0 * a - 1.0), 2.4 * b - 0.6, -0.42)
    });
    let mut parts = vec![
        bronze.round(metal("Cu", 0.20)?)?,
        shaft.round(metal("Cr", 0.12)?)?,
        wall.with(stuff::plaster([0.012, 0.045, 0.075], 887)?)?,
    ];
    if !hollows.t.is_empty() {
        parts.push(hollows.round(hollow())?);
    }
    if !bubbles.is_empty() {
        parts.push(herd(
            vec![shared(oblate(1.0, 8, 12), true)?],
            bubbles,
            hollow(),
        ));
    }
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) const BOILING: Phenomenon = Phenomenon {
    id: "boiling_pot",
    label: "沸騰する鍋",
    group: Group::Water,
    terms: &["PH-05-018", "PH-06-025", "PH-05-082", "PH-05-046"],
    about: "火の強さから蒸気の量を出し、底の泡の離れる大きさと数、昇る速さ、つぶれ方を式で決める。上では泡が合わさって大きい。泡の位置、大きさの散らばり、水面の波は乱数",
    inputs: &[
        input("power", "水に入る熱", "W", 300.0, 50.0, 3000.0),
        input("steam", "湯気（1 で計算する）", "1", 1.0, 0.0, 1.0),
        SEED,
    ],
    duration: Some(1.0),
    view: View::new([0.05, 0.155, 0.34], [0.0, 0.072, 0.0], 30.0, Light::Studio),
    build: boiling,
};

pub(super) const VORTEX: Phenomenon = Phenomenon {
    id: "sink_vortex",
    label: "排水口の渦",
    group: Group::Water,
    terms: &["PH-05-070", "PH-05-005"],
    about: "回る勢いを保ったまま集まる水は中心ほど速く、水面が漏斗の形に下がる（自由渦の式）。漏斗が口に届くと空気の芯ができる。水面の細かい波と木くずの位置は乱数。水の下の洗面器は、真上から見た位置に描く近似",
    inputs: &[
        input(
            "circulation",
            "渦の強さ（循環）",
            "cm²/s",
            380.0,
            10.0,
            600.0,
        ),
        input("depth", "水の深さ", "cm", 5.0, 2.0, 7.0),
        input("leaves", "木くずの数", "1", 90.0, 0.0, 400.0),
        SEED,
    ],
    duration: Some(2.0),
    view: View::new([0.0, 0.27, 0.20], [0.0, 0.10, 0.004], 26.0, Light::Studio),
    build: vortex,
};

pub(super) const TAPS: Phenomenon = Phenomenon {
    id: "jet_transition",
    label: "滑らかな水と乱れた水",
    group: Group::Water,
    terms: &["PH-05-002", "PH-05-004", "PH-05-067"],
    about: "同じ太さの口から、左はゆっくり、右は速く出す。レイノルズ数が約 2300 を超えると表面が乱れる。皿の上の段差（跳水）の半径は Bohr の式。乱れの形は乱数、高さは決めた値",
    inputs: &[
        input("mouth", "口の直径", "mm", 12.0, 4.0, 16.0),
        input("slow", "左の流量", "mL/s", 18.0, 2.0, 200.0),
        input("fast", "右の流量", "mL/s", 90.0, 2.0, 200.0),
        SEED,
    ],
    duration: Some(1.0),
    view: View::new([0.0, 0.085, 0.24], [0.0, 0.043, 0.0], 28.0, Light::Studio),
    build: taps,
};

pub(super) const PASTE: Phenomenon = Phenomenon {
    id: "cornstarch",
    label: "震えて立つ片栗粉の水",
    group: Group::Matter,
    terms: &["PH-05-074", "PH-05-072"],
    about: "強く揺すると粘りが増して、指のように立ち、穴が閉じなくなる。揺れの強さと粘りのべき則から高さと、崩れ始める条件を出す。指と穴の形・並びは乱数",
    inputs: &[
        input("frequency", "揺れの速さ", "Hz", 60.0, 10.0, 200.0),
        input("swing", "揺れの幅（片側）", "mm", 1.3, 0.0, 3.0),
        input("fingers", "指の数", "1", 15.0, 0.0, 30.0),
        input("grain", "計算の細かさ", "mm", 0.6, 0.35, 2.0),
        SEED,
    ],
    duration: Some(4.0),
    view: View::new([0.03, 0.14, 0.25], [0.0, 0.028, 0.0], 32.0, Light::Studio),
    build: cornstarch,
};

pub(super) const PROPELLER: Phenomenon = Phenomenon {
    id: "propeller_cavitation",
    label: "羽根の先から伸びる空洞",
    group: Group::Water,
    terms: &["PH-05-017", "PH-05-005"],
    about: "水槽で回る模型の羽根。先から出る渦の中心は圧力が下がり、蒸気の圧力を割った太さまで水が沸いて空洞の糸になる。羽根の形は決めた形、泡の群れの位置は乱数。カメラは水の中",
    inputs: &[
        input("turns", "回転", "1/s", 25.0, 5.0, 50.0),
        input("pressure", "水の圧力（絶対）", "kPa", 20.0, 4.0, 200.0),
        SEED,
    ],
    duration: Some(0.04),
    view: View::new([0.40, 0.26, 0.44], [0.12, 0.195, 0.0], 32.0, Light::Studio),
    build: propeller,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Bubbles leave a hot plate at 2 to 3 mm (Fritz).
    #[test]
    fn steam_bubbles_leave_at_some_millimetres() {
        let d = leaving(9.8, 40.0);
        assert!(d > 1.8e-3 && d < 3.2e-3, "{d}");
    }

    /// Bubbles of some millimetres rise at 0.2 to 0.3 m/s in water whatever their size (Clift, Grace & Weber
    /// 1978), slowest where the pull of the skin and the weight are alike; wide caps follow Davies & Taylor.
    #[test]
    fn steam_bubbles_rise_as_measured() {
        for d in [2e-3, 4e-3, 8e-3, 12e-3] {
            let u = rising(9.81, 0.5 * d);
            assert!(u > 0.18 && u < 0.32, "{d} {u}");
        }
        let d = 0.05;
        let cap = 0.707 * (9.81f64 * d).sqrt();
        assert!((rising(9.81, 0.5 * d) / cap - 1.0).abs() < 0.01);
    }

    /// The surface of a free vortex at the edge of its hollow core lies lower by v²/2g.
    #[test]
    fn the_funnel_follows_bernoulli() {
        let (g, turn, r) = (9.8, 0.019, 0.01);
        let speed = turn / (2.0 * PI * r);
        let down = free_surface_drop(turn, g, r).unwrap();
        assert!((down / (speed * speed / (2.0 * g)) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn the_slow_tap_is_smooth_and_the_fast_one_is_not() {
        let tap = |ml: f64| Pour {
            mouth: 6e-3,
            flow: ml * 1e-6,
            fall: 0.075,
            gravity: 9.8,
        };
        assert!(tap(18.0).reynolds() < 2300.0 && tap(90.0).reynolds() > 4000.0);
        // Volume that passes is the same at every height.
        let t = tap(18.0);
        let q = PI * t.radius(0.07).powi(2) * t.speed(0.07);
        assert!((q / 18e-6 - 1.0).abs() < 1e-12);
        // Kitchen sinks: a jump some centimetres from the stream.
        assert!(t.jump() > 0.015 && t.jump() < 0.06, "{}", t.jump());
    }

    /// At the edge of the hollow core the pressure is that of the vapour.
    #[test]
    fn the_hollow_core_is_at_the_pressure_of_vapour() {
        let (rho, turn, p) = (998.0, 0.1, 2e4);
        let r = hollow_core(rho, turn, p);
        let speed = turn / (2.0 * PI * r);
        // Free vortex: p∞ − p = ρ v² / 2.
        assert!((0.5 * rho * speed * speed / p - 1.0).abs() < 1e-9);
    }
}
