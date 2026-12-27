//! Soft matter: a rubber band under a weight, putty that flows, gel that drinks.

use std::f64::consts::PI;

use echo_continuum::inelastic::viscoelasticity::{PronyBranch, ViscoelasticModel};
use echo_continuum::metallurgy::hyperelasticity::solve_uniaxial_stretch;
use echo_continuum::porous_drying::{
    GelParameters, flory_rehner_equilibrium, swelling_volume_ratio,
};
use echo_core::units::{Pressure, Seconds};
use echo_light::integrator::{Material, Primitive};
use echo_optmat::dispersion::Glass;

use super::{medium, text};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain};
use crate::surfaces::metal;
use crate::{Cx, Parts, rgb, stuff};

/// Stretch of a band whose two strands of the section `area` (m²) carry `load` (N).
pub(super) fn stretch(shear: f64, load: f64, area: f64) -> Result<f64, String> {
    if load <= 0.0 {
        return Ok(1.0);
    }
    Ok(solve_uniaxial_stretch(
        Pressure::new(shear),
        Pressure::new(0.5 * load / area),
        1e-10,
    )
    .map_err(text)?
    .value())
}

/// Smooth material of one colour with a slight unevenness.
fn soft(c: [f64; 3], alpha: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: vec![rgb::reflectance(c.map(|x| 0.88 * x)), rgb::reflectance(c)],
        tone: grain(0.5, (0.0, 1.0), vec![fractal([0.01; 3], 5, 0.5, seed)]),
        index: 1.45,
        alpha: grain(
            alpha,
            (0.08, 0.8),
            vec![fractal([0.006; 3], 4, 0.08, seed + 1)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.0035; 3], 3, 9.0e-6, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

pub(super) fn rubber_band(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let shear = 1e6 * cx.get("modulus") * cx.si("continuum.rubber.network_density.scale")?;
    let (w0, t0) = (1e-3 * cx.get("width"), 1e-3 * cx.get("thickness"));
    let flat = 1e-2 * cx.get("loop");
    let whole = 1e-3 * cx.get("mass");
    let rod = 0.004;
    // The posts are high enough for the heaviest weight.
    let far = 2.0 * flat * stretch(shear, whole * g, w0 * t0)? * 0.5;
    let tall = 6.0 * (whole / (7850.0 * 3.0 * PI)).cbrt() * 0.5;
    let bar = (far + tall + 0.05).max(0.262);
    let (mut rubber, mut ink, mut steel) = (Surf::default(), Surf::default(), Surf::default());
    for (x, share) in [(-0.05, 0.0), (0.0, 0.5), (0.05, 1.0)] {
        let mass = whole * share;
        let l = stretch(shear, mass * g, w0 * t0)?;
        // Rubber keeps its volume.
        let (w, t) = (w0 / l.sqrt(), t0 / l.sqrt());
        let around = 2.0 * flat * l;
        let (top, pin) = (rod + 0.5 * t, 0.0022 + 0.5 * t);
        // Two half circles and two straight strands, nearly upright.
        let straight = 0.5 * (around - PI * (top + pin));
        let drop = (straight * straight - (top - pin).powi(2)).max(0.0).sqrt();
        let (c1, c2) = (bar, bar - drop);
        let loose = mass <= 0.0;
        let at = |s: f64| -> (f64, f64) {
            // (z, y) along the loop from the top of the rod.
            let s = s.rem_euclid(around);
            let q = 0.5 * PI * top;
            let e = 0.5 * PI * pin;
            let half = 0.5 * around;
            let (s, side) = if s <= half {
                (s, 1.0)
            } else {
                (around - s, -1.0)
            };
            let (z, y) = if s < q {
                let a = s / top;
                (top * a.sin(), c1 + top * a.cos())
            } else if s < q + straight {
                let f = (s - q) / straight;
                // Without a weight the strands bulge.
                let bulge = if loose { 0.0035 * (PI * f).sin() } else { 0.0 };
                (top + (pin - top) * f + bulge, c1 + (c2 - c1) * f)
            } else {
                let a = 0.5 * PI + ((s - q - straight) / e).min(1.0) * 0.5 * PI;
                (pin * a.sin(), c2 + pin * a.cos())
            };
            (side * z, y)
        };
        let n = 900;
        let point = |i: usize| {
            let s = around * i as f64 / n as f64;
            let ds = around / n as f64;
            let (a, b) = (at(s - ds), at(s + ds));
            let (z, y) = at(s);
            let d = v(0.0, b.1 - a.1, b.0 - a.0).normalized();
            (v(x, y, z), d.cross(v(1.0, 0.0, 0.0)))
        };
        let ring: Vec<(V, V)> = (0..n).map(point).collect();
        for i in 0..n {
            // Marks of 1.5 mm every centimetre of the band as it was.
            let own = 2.0 * flat * i as f64 / n as f64;
            let marked = (own % 0.01) < 0.0015;
            let s = if marked { &mut ink } else { &mut rubber };
            let k = s.v.len() as u32;
            for (p, out) in [ring[i], ring[(i + 1) % n]] {
                let (a, b) = (v(0.5 * w, 0.0, 0.0), out * (0.5 * t));
                let c = 0.18;
                for (f, h) in [
                    (-1.0, -1.0 + c),
                    (-1.0 + c * t / w, -1.0),
                    (1.0 - c * t / w, -1.0),
                    (1.0, -1.0 + c),
                    (1.0, 1.0 - c),
                    (1.0 - c * t / w, 1.0),
                    (-1.0 + c * t / w, 1.0),
                    (-1.0, 1.0 - c),
                ] {
                    s.v.push(p + a * f + b * h);
                }
            }
            for j in 0..8u32 {
                let q = (j + 1) % 8;
                s.push(k + j, k + 8 + q, k + q);
                s.push(k + j, k + 8 + j, k + 8 + q);
            }
        }
        if mass > 0.0 {
            // Steel cylinder of that mass with a hook.
            let r = (mass / (7850.0 * 3.0 * PI)).cbrt();
            let high = mass / (7850.0 * PI * r * r);
            let neck = c2 - 0.022;
            let c = 0.0012;
            let profile = [
                (0.0, 0.0),
                (r - c, 0.0),
                (r, c),
                (r, high - c),
                (r - c, high),
                (0.004, high),
                (0.0035, high + 0.004),
                (0.0, high + 0.004),
            ];
            let mut body = Surf::lathe(&profile, 120);
            body.map(|p| p + v(x, neck - high, 0.0));
            steel.add(body);
            // Open hook in the plane across the pin of the band: the wire runs through the loop along x.
            let ring = 0.0065;
            let mut path = vec![v(x, neck, 0.0), v(x, neck + 0.006, 0.0)];
            let mid = v(x, c2 - ring, 0.0);
            for i in 0..=30 {
                let a = -0.45 * PI + 1.55 * PI * f64::from(i) / 30.0;
                path.push(mid + v(ring * a.cos(), ring * a.sin(), 0.0));
            }
            steel.add(Surf::tube(&path, 14, |_| 0.0016));
        }
    }
    // Rod on two posts.
    let rail = Surf::tube(&[v(-0.1, bar, 0.0), v(0.1, bar, 0.0)], 28, |_| rod);
    let mut wood = Surf::default();
    for x in [-0.095, 0.095] {
        wood.add(Surf::block(
            v(x - 0.009, 0.0, -0.012),
            v(x + 0.009, bar + 0.018, 0.012),
            0.0012,
        ));
    }
    wood.add(Surf::block(
        v(-0.12, 0.0, -0.05),
        v(0.12, 0.014, 0.05),
        0.002,
    ));
    Ok(vec![
        rubber.with(soft([0.60, 0.07, 0.035], 0.4, 901)?)?,
        ink.with(soft([0.03, 0.03, 0.035], 0.4, 905)?)?,
        steel.round(metal("Fe", 0.17)?)?,
        rail.round(metal("Fe", 0.12)?)?,
        wood.with(stuff::pine(0.4, 911)?)?,
    ]
    .into())
}

/// Viscosity (Pa s) of a Maxwell body from the steady creep under a small shear stress.
pub(super) fn creep(shear: f64, relax: f64) -> Result<f64, String> {
    let m = ViscoelasticModel::new(
        Pressure::new(2.0e9),
        Pressure::new(0.0),
        vec![PronyBranch {
            shear_modulus: Pressure::new(shear),
            relaxation_time: Seconds::new(relax),
        }],
    )
    .map_err(text)?;
    let mut state = m.initial_state();
    let (stress, dt) = (100.0, 0.02 * relax);
    let mut last = [0.0; 2];
    for _ in 0..200 {
        let g = m
            .shear_stress_step(&mut state, Pressure::new(stress), Seconds::new(dt))
            .map_err(text)?;
        last = [last[1], g.value()];
    }
    Ok(stress * dt / (last[1] - last[0]))
}

/// Stretch of the section with the length `below` (m) of unstretched putty under it, after `t` seconds:
/// `dλ/dt = λ² ρ g Z / (3 η)`.
pub(super) fn sag(below: f64, t: f64, weight: f64, eta: f64) -> f64 {
    1.0 / (1.0 - weight * below * t / (3.0 * eta))
}

pub(super) fn silly_putty(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let eta = creep(
        1e3 * cx.get("modulus") * cx.si("continuum.viscoelastic.modulus.scale")?,
        cx.get("relax") * cx.si("continuum.viscoelastic.relaxation_time.scale")?,
    )?;
    let weight = 1100.0 * g;
    let hang = 1e-3 * cx.get("hang");
    let (a, board, t) = (0.014, 0.175, 0.012);
    // The thread thins without end at t* = 3η/(ρ g Z); it is drawn up to a stretch of 60.
    let time = cx
        .time
        .min(3.0 * eta / (weight * hang) * (1.0 - 1.0 / 60.0));
    // The strand is a rod with a round lower end.
    let first = |z: f64| {
        let q = (1.0 - z / a).clamp(0.0, 1.0);
        a * (1.0 - q * q).max(0.0).sqrt()
    };
    let n = 400;
    let dz = hang / n as f64;
    let mut below = Vec::with_capacity(n + 1);
    // From the lower end up. Volume under a section, as a length of the full rod.
    let (mut y, mut load) = (0.0, 0.0);
    for i in 0..=n {
        let z = i as f64 * dz;
        let r0 = first(z);
        let share = (r0 / a).powi(2).max(1e-6);
        let l = sag(load / share, time, weight, eta);
        below.push((r0 / l.sqrt(), y));
        y += l * dz;
        load += share * dz;
    }
    let long = y;
    let top = board - t;
    // It reaches the table and piles up there: the part that would lie below becomes a flat cake.
    let mut under: Vec<(f64, f64)> = below.iter().map(|&(r, y)| (r, top - long + y)).collect();
    let lost: f64 = under
        .windows(2)
        .filter(|w| w[0].1 < 0.0)
        .map(|w| PI * w[0].0.powi(2) * (w[1].1 - w[0].1))
        .sum();
    let mut profile: Vec<(f64, f64)> = Vec::new();
    if lost > 0.0 {
        under.retain(|p| p.1 > 0.0);
        let wide = (lost / (PI * 0.35)).cbrt().max(a);
        let high = lost / (PI * wide * wide) * 1.5;
        profile.push((0.0, 0.0));
        for i in 0..=16 {
            let b = 0.5 * PI * f64::from(i) / 16.0;
            profile.push((wide * b.cos().max(0.12).powf(0.5), high * b.sin()));
        }
        under.retain(|p| p.1 > high * 1.02);
    } else if let Some(p) = under.first_mut() {
        p.0 = 0.0;
    }
    profile.extend(under);
    // Through the hole, and the lump on the board.
    let start = profile.last().map_or(0.0, |p| p.1).max(top);
    let (r0, h0) = (0.026, 0.034);
    let flat = 1.0 + weight * h0 * cx.time / (6.0 * eta);
    let high = h0 / flat;
    let wide = r0 * flat.sqrt();
    profile.push((a, start + 1e-4));
    profile.push((a, board));
    for i in 0..=60 {
        let b = 0.5 * PI * f64::from(i) / 60.0;
        // Rounded cake: a superellipse that starts at the edge of the hole.
        let r = wide * b.cos().max(0.0).powf(0.7);
        let y = board + 1e-4 + high * b.sin().powf(0.8);
        profile.push((if i == 60 { 0.0 } else { r }, y));
    }
    let mut putty = Surf::lathe(&profile, 160);
    putty.map(|p| {
        // Finger marks fade as it flows.
        let k = 1.0 + 0.05 * noise(5, p * 60.0, 2) / flat;
        v(p.x * k, p.y, p.z * k)
    });
    // Board with the hole on two blocks.
    let mut wood = Surf::default();
    let (hx, hz) = (0.13, 0.055);
    let sides = 96;
    let ring = |k: usize, y: f64, edge: bool| {
        let (s, c) = (2.0 * PI * k as f64 / sides as f64).sin_cos();
        if edge {
            let q = (hx / c.abs().max(1e-9)).min(hz / s.abs().max(1e-9));
            v(q * c, y, -q * s)
        } else {
            v((a + 2e-4) * c, y, -(a + 2e-4) * s)
        }
    };
    let faces = [
        (true, top, true, board),
        (true, board, false, board),
        (false, board, false, top),
        (false, top, true, top),
    ];
    for (e0, y0, e1, y1) in faces {
        wood.add(Surf::grid(sides, 1, true, |u, w| {
            let k = (u * sides as f64).round() as usize;
            if w < 0.5 {
                ring(k, y0, e0)
            } else {
                ring(k, y1, e1)
            }
        }));
    }
    for x in [-0.115, 0.115] {
        wood.add(Surf::block(
            v(x - 0.014, 0.0, -0.045),
            v(x + 0.014, top, 0.045),
            0.0015,
        ));
    }
    Ok(vec![
        putty.round(soft([0.74, 0.33, 0.25], 0.3, 921)?)?,
        wood.with(stuff::pine(0.45, 925)?)?,
    ]
    .into())
}

/// Volume of a swollen gel over that of the dry one, and its diffusion coefficient (m²/s).
pub(super) fn swelling(cx: &Cx) -> Result<(f64, f64), String> {
    let gel = GelParameters::new(
        cx.get("chi"),
        1.8e-5,
        cx.get("links") * cx.si("continuum.gel.crosslink.scale")?,
        Pressure::new(1.0e4),
        1.0e13 * cx.si("continuum.gel.friction.scale")?,
    )
    .map_err(text)?;
    let phi = flory_rehner_equilibrium(&gel).map_err(text)?;
    let ratio = swelling_volume_ratio(phi).map_err(text)?;
    Ok((ratio.value(), gel.cooperative_diffusivity()))
}

/// Share of the way from the dry to the full radius after the time `t` over `τ = R²/(π² D)`:
/// `1 − (6/π²) Σ n⁻² e^(−n² t/τ)` (Tanaka & Fillmore 1979, *J. Chem. Phys.* 70, 1214).
pub(super) fn swollen(t: f64) -> f64 {
    let sum: f64 = (1..400)
        .map(|n| f64::from(n * n))
        .map(|q| (-q * t).exp() / q)
        .sum();
    (1.0 - 6.0 / (PI * PI) * sum).clamp(0.0, 1.0)
}

pub(super) fn swollen_gel(cx: &Cx) -> Result<Parts, String> {
    let r0 = 0.5e-3 * cx.get("dry");
    let (ratio, d) = swelling(cx)?;
    let full = r0 * ratio.cbrt();
    let t = cx.time * PI * PI * d / (full * full);
    let r = r0 + (full - r0) * swollen(t);
    let thinner = (r / r0).powi(3);
    // Dyes: absorption per metre of the dry bead in red, green and blue bands.
    let dyes = [
        [900.0, 260.0, 20.0],
        [700.0, 40.0, 500.0],
        [15.0, 800.0, 420.0],
        [10.0, 90.0, 900.0],
        [2.0, 2.0, 2.0],
        [3.0, 1.0, 0.5],
    ];
    let gel = |dye: [f64; 3], thin: f64| -> Result<Material, String> {
        let spec = echo_light::volume::MediumSpec::new(
            rgb::sampled(|l| {
                let x = l.value() * 1e9;
                let band = |c: f64, w: f64| (-0.5 * ((x - c) / w).powi(2)).exp();
                10.0 * (dye[0] * band(630.0, 45.0)
                    + dye[1] * band(540.0, 35.0)
                    + dye[2] * band(450.0, 35.0))
                    / thin
            }),
            rgb::sampled(|_| 0.0),
            0.0,
        )
        .map_err(text)?;
        // Between water and the polymer.
        let n = 1.333 + 0.17 / thin;
        Ok(medium(Glass::from_function("gel", [0.3, 0.9], move |_| n), None).with_interior(spec))
    };
    let mut wet: Vec<Surf> = vec![Surf::default(); dyes.len()];
    let mut dry: Vec<Surf> = vec![Surf::default(); dyes.len()];
    let bead = |r: f64, n: usize| {
        Surf::lathe(
            &(0..=n)
                .map(|i| {
                    let a = PI * i as f64 / n as f64;
                    (
                        if i == 0 || i == n { 0.0 } else { r * a.sin() },
                        -r * a.cos(),
                    )
                })
                .collect::<Vec<_>>(),
            2 * n,
        )
    };
    let floor = 0.0032;
    // Places in the dish, far enough apart for the full size.
    let pitch = 2.03 * full;
    let reach = 0.052;
    let mut count = 0usize;
    for j in -12i32..=12 {
        for i in -12i32..=12 {
            let x = pitch * (f64::from(i) + 0.5 * f64::from(j & 1));
            let z = pitch * 0.866 * f64::from(j);
            if x.hypot(z) + full > reach {
                continue;
            }
            count += 1;
            let k = (count * 7 + (count * count) / 3) % dyes.len();
            let mut s = bead(r, 40);
            s.map(|p| p + v(x, floor + r + 2e-5, z - 0.012));
            wet[k].add(s);
        }
    }
    // A pinch of dry ones on the table.
    for i in 0..34u32 {
        let u = |k| echo_core::rng::Rng::new(3, 0x6E1).uniform_f64(i, 0, k);
        let a = 2.0 * PI * u(0);
        let q = 0.016 * u(1).sqrt();
        let mut s = bead(r0 * (0.9 + 0.2 * u(2)), 16);
        s.map(|p| p + v(0.055 + 1.3 * q * a.cos(), r0 * 1.1, 0.062 + q * a.sin()));
        dry[(5.0 * u(3)) as usize].add(s);
    }
    let dish = Surf::lathe(
        &[
            (0.0, 0.0012),
            (0.034, 0.0012),
            (0.036, 0.0),
            (0.040, 0.0),
            (0.044, 0.0022),
            (0.058, 0.0125),
            (0.0602, 0.0165),
            (0.0596, 0.0172),
            (0.0588, 0.0168),
            (0.0562, 0.0128),
            (0.0525, floor + 0.0012),
            (0.047, floor),
            (0.0, floor),
        ],
        200,
    );
    let mut dish = dish;
    dish.map(|p| p - v(0.0, 0.0, 0.012));
    let mut parts: Vec<Primitive> =
        vec![dish.round(stuff::glaze([0.78, 0.77, 0.74], 0.08, 931)?)?];
    for (list, thin) in [(wet, thinner), (dry, 1.0)] {
        for (s, dye) in list.into_iter().zip(dyes) {
            if !s.t.is_empty() {
                parts.push(s.with(gel(dye, thin)?)?);
            }
        }
    }
    super::glass::on_a_table(parts)
}
