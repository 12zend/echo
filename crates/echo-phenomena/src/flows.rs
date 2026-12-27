//! Wakes, bores, liquids in tubes and up a rod, smoke rings, and sound made visible.

use std::f64::consts::PI;

use echo_acoustics::instruments::plate::FreeSquarePlate;
use echo_acoustics::nonlinear_sound::{gorkov_factors, standing_wave_force};
use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Length, Pressure, Quantity, Velocity,
};
use echo_em::discharges::arc::solve_arc_column;
use echo_em::discharges::spectra::{CORONA_AIR, line_spectrum};
use echo_fluid::capillary::{Liquid, tube::tube_meniscus};
use echo_fluid::incompressible::{Grid, KinematicViscosity, PeriodicFlow};
use echo_fluid::jets_plumes::advance_vortex_ring;
use echo_fluid::rheology::viscoelastic::weissenberg_climb_height;
use echo_geo::seismic::fault::strike_slip_surface_displacement;
use echo_hydro::coastal::bore::{BoreSolver, conjugate_depth, conjugate_velocity};
use echo_hydro::river::meander::{Centerline, Point2, sine_generated};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Material;
use echo_light::integrator::extended::ScalarField;
use echo_light::volume::heterogeneous::Lattice;
use echo_optmat::emission::planck::spectral_radiance;
use rayon::prelude::*;

use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::ground::sorted;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{bare, clear, coat, matte, metal, soapy, with_medium};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Cells along the diameter of the rod.
const FINE: usize = 12;

/// Flow past a rod between even streams, solved in two dimensions for `spans` diameters of travel: share of
/// the liquid that has touched the rod, and the height (0 to 1) at which the liquid came in, on `nx × ny`
/// cells of `d / FINE`, row by row.
///
/// Terms: PH-05-011, PH-05-009
fn wake(reynolds: f64, spans: f64) -> Result<([Vec<f64>; 2], usize, usize), String> {
    let (nx, ny) = (20 * FINE, 8 * FINE);
    // Lengths in diameters and speeds in those of the stream. The rows lie along z, which the solver
    // shares out among the processors.
    let h = 1.0 / FINE as f64;
    let grid = Grid::new([nx, 1, ny], [Length::new(h); 3], [true; 3]).map_err(text)?;
    let nu = KinematicViscosity::new(1.0 / reynolds);
    let mut flow =
        PeriodicFlow::new(&grid, nu, KinematicViscosity::new(0.2 / reynolds), 2).map_err(text)?;
    flow.velocity[0].fill(1.0);
    let (cx, cy) = (4.0, 0.5 * ny as f64 * h);
    let inside = |i: usize| {
        let (x, y) = (
            ((i % nx) as f64 + 0.5) * h - cx,
            ((i / nx) as f64 + 0.5) * h - cy,
        );
        0.5 - x.hypot(y)
    };
    let solid: Vec<f64> = (0..nx * ny)
        .map(|i| (inside(i) / h + 0.5).clamp(0.0, 1.0))
        .collect();
    // The ends of the box let the stream in anew.
    let fresh: Vec<f64> = (0..nx * ny)
        .map(|i| (((i % nx) as f64 / nx as f64 - 0.93) / 0.03).clamp(0.0, 1.0))
        .collect();
    let height = |i: usize| ((i / nx) as f64 + 0.5) / ny as f64;
    flow.scalars[1] = (0..nx * ny).map(height).collect();
    let dt = 0.4 * h / 1.7;
    let steps = (spans / dt) as usize;
    for step in 0..steps {
        let s = &mut flow.scalars[0];
        for i in 0..s.len() {
            s[i] = (s[i] * (1.0 - 0.5 * fresh[i])).max(solid[i]);
        }
        let level = &mut flow.scalars[1];
        for (i, l) in level.iter_mut().enumerate() {
            *l += 0.5 * fresh[i] * (height(i) - *l);
        }
        let u = &flow.velocity;
        // A short push to one side at the start lets the wake choose a side.
        let push = if step < steps / 12 { 0.3 } else { 0.0 };
        let force: [Vec<f64>; 3] = std::array::from_fn(|c| {
            let still = if c == 0 { 1.0 } else { 0.0 };
            (0..nx * ny)
                .map(|i| {
                    let brake = 0.7 * solid[i] * u[c][i] + 0.4 * fresh[i] * (u[c][i] - still);
                    let near = c == 2 && inside(i) > -1.0;
                    f64::from(u8::from(near)) * push - brake / dt
                })
                .collect()
        });
        flow.step(dt, &force);
    }
    let share = |k: usize| flow.scalars[k].iter().map(|s| s.clamp(0.0, 1.0)).collect();
    Ok(([share(0), share(1)], nx, ny))
}

fn karman_film(cx: &Cx) -> Result<Parts, String> {
    let ([s, level], nx, ny) = wake(cx.get("reynolds"), 46.0 + cx.time * cx.get("speed") / 0.01)?;
    let d = 0.01;
    let h = d / FINE as f64;
    // Only the part between the ends is shown.
    let (from, to) = (nx / 10, nx * 9 / 10);
    let (wide, high) = ((to - from) as f64 * h, ny as f64 * h);
    let foot = 0.04;
    let thick = cx.get("thickness") * 1e-9;
    // Liquid that has rubbed along the rod carries a thinner film; the film is thicker lower down,
    // and the flow carries these differences along.
    let values: Vec<f64> = (0..2 * nx * ny)
        .map(|k| {
            let i = k % (nx * ny);
            thick * (1.35 - 0.7 * level[i]) * (1.0 - 0.3 * s[i])
        })
        .collect();
    let corner = v(-(from as f64) * h - 0.5 * wide, foot, -0.5 * h);
    let field = Lattice::new(corner, Length::new(h), [nx, ny, 2], values).map_err(text)?;
    let film = soapy(ScalarField::Grid(std::sync::Arc::new(field)))?;
    let sheet = Surf::grid(8, 8, false, |a, b| {
        v(wide * (a - 0.5), foot + high * b, 0.0)
    });
    let (l, r) = (-0.5 * wide, 0.5 * wide);
    let mut frame = Surf::default();
    for (a, b) in [
        (v(l, foot, 0.0), v(r, foot, 0.0)),
        (v(l, foot + high, 0.0), v(r, foot + high, 0.0)),
        (v(l, 0.0, 0.0), v(l, foot + high, 0.0)),
        (v(r, 0.0, 0.0), v(r, foot + high, 0.0)),
    ] {
        frame.add(Surf::tube(&[a, b], 20, |_| 0.0012));
    }
    let x = (4 * FINE - from) as f64 * h - 0.5 * wide;
    let y = foot + 0.5 * high;
    let rod = Surf::tube(&[v(x, y, -0.012), v(x, y, 0.012)], 48, |_| 0.5 * d);
    // Black board behind, so that only the light reflected by the film is seen.
    let board = Surf::block(
        v(-0.8 * wide, 0.0, -0.062),
        v(0.8 * wide, foot + 1.35 * high, -0.06),
        0.0005,
    );
    Ok(vec![
        board.with(matte([0.012; 3]))?,
        sheet.with(bare(vec![film]))?,
        frame.round(metal("Fe", 0.1)?)?,
        rod.with(stuff::glaze([0.75, 0.12, 0.05], 0.1, 31)?)?,
    ]
    .into())
}

fn tidal_bore(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (d1, froude) = (cx.get("depth"), cx.get("froude"));
    let d2 = conjugate_depth(Length::new(d1), froude);
    let c = froude * (g * d1).sqrt();
    let behind = c - conjugate_velocity(Velocity::new(c), Length::new(d1), d2).value();
    // The front starts upstream of the view and has run to the middle of it.
    let (long, wide) = (320.0, 0.5 * cx.get("width"));
    let n = 1600usize;
    let dx = 2.0 * long / n as f64;
    let run = 6.0;
    let start = long - c * (run + cx.time);
    let state = |i: usize| (i as f64 + 0.5) * dx < start;
    let depth: Vec<Length> = (0..n)
        .map(|i| if state(i) { d2 } else { Length::new(d1) })
        .collect();
    let speed: Vec<Velocity> = (0..n)
        .map(|i| Velocity::new(if state(i) { behind } else { 0.0 }))
        .collect();
    let mut flow = BoreSolver::new(&depth, &speed, Length::new(dx), Acceleration::new(g));
    let until = run + cx.time;
    while flow.time() < until - 1e-9 {
        let dt = flow.stable_dt(0.45).min(until - flow.time());
        flow.step(dt);
    }
    let h: Vec<f64> = flow.depths().iter().map(|d| d.value()).collect();
    let at = |x: f64| {
        let q = ((x + long) / dx - 0.5).clamp(0.0, (n - 2) as f64);
        let i = q as usize;
        h[i] + (h[i + 1] - h[i]) * (q - i as f64)
    };
    let seed = cx.count("seed") as u64;
    let high = d2.value() - d1;
    // The middle runs ahead of the sides, where the river is shallow; the roller on the front is as long
    // as about five times its height (Hager 1992), rough and white.
    let front = |z: f64| {
        -0.10 * wide * (z / wide).powi(2)
            + 1.2 * high * noise(seed, v(0.0, z / (4.0 * high), 0.0), 3)
    };
    let roller = 5.0 * high;
    let place = |x: f64, z: f64| {
        let s = x - front(z);
        let back = (-s / roller).clamp(0.0, 1.0);
        let boil = if s < 0.4 * high && s > -roller {
            (1.0 - back).powf(0.7)
        } else {
            0.0
        };
        (s, boil)
    };
    let shape = |x: f64, z: f64| {
        let (s, boil) = place(x, z);
        let p = v(x, z, 0.3 * cx.time);
        let calm = if s > 0.0 { 0.015 } else { 0.05 };
        at(s) - d1
            + calm * noise(seed + 1, p * 0.9, 4)
            + 0.30 * high * boil * noise(seed + 2, p * (1.6 / high), 5)
            + 0.10 * high * (-((s + 2.4 * high) / (1.2 * high)).powi(2)).exp()
    };
    let near = 70.0;
    let water = Surf::heights((near, wide), (1100, 520), shape);
    let parts = sorted(&water, 2, |[a, b, c]| {
        let m = (a + b + c) * (1.0 / 3.0);
        let (s, boil) = place(m.x, m.z);
        let trail = (-(-s / (5.0 * roller)).max(0.0)).exp() * f64::from(u8::from(s < 0.0));
        let white = 1.7 * boil + 0.45 * trail - 0.75;
        usize::from(white + 0.9 * noise(seed + 3, v(m.x, m.z, 0.0) * 1.4, 4) > 0.0)
    });
    // River silt: brown water that hides its bed.
    let river = |alpha| {
        coat(
            rgb::sampled(|l| 0.05 + 0.13 * ((l.value() * 1e9 - 430.0) / 220.0).clamp(0.0, 1.0)),
            "water",
            Vec::new(),
            alpha,
        )
    };
    let mut primitives = Vec::new();
    for (s, m) in parts
        .into_iter()
        .zip([river(0.03)?, matte([0.72, 0.68, 0.60])])
    {
        if !s.t.is_empty() {
            primitives.push(s.round(m)?);
        }
    }
    // Water and banks beyond.
    let mut rest = Surf::default();
    for (a, b, y) in [(-3000.0, -near, high), (near, 3000.0, 0.0)] {
        rest.add(Surf::grid(1, 1, false, |u, w| {
            v(a + (b - a) * u, y, wide * (1.0 - 2.0 * w))
        }));
    }
    primitives.push(rest.with(river(0.08)?)?);
    let mut banks = Surf::default();
    for side in [-1.0, 1.0] {
        let s = Surf::grid(400, 60, false, |u, w| {
            let w = if side > 0.0 { 1.0 - w } else { w };
            let out = 0.6 * (900.0f64 / 0.6).powf(w) - 0.6;
            let x = 600.0 * (2.0 * u - 1.0).powi(3) + 100.0 * (2.0 * u - 1.0);
            let rise = 3.2 * (1.0 - (-(out / 7.0)).exp());
            let rough = 0.5 * noise(seed + 7, v(x, 0.0, out) * 0.25, 4) * (out / 4.0).min(1.0);
            v(x, -0.6 + rise + rough, side * (wide - 1.5 + out))
        });
        banks.add(s);
    }
    let green = sorted(&banks, 2, |[a, b, c]| {
        let m = (a + b + c) * (1.0 / 3.0);
        usize::from(m.y > 1.9 + 0.5 * noise(seed + 8, m * 0.4, 3))
    });
    for (s, m) in green
        .into_iter()
        .zip([stuff::soil(0.7, 32)?, stuff::turf(33)?])
    {
        if !s.t.is_empty() {
            primitives.push(s.round(m)?);
        }
    }
    Ok(primitives.into())
}

fn capillary_tubes(cx: &Cx) -> Result<Parts, String> {
    let liquid = Liquid::new(
        Quantity::new(cx.get("tension") * 1e-3),
        Density::new(998.2),
        Acceleration::new(cx.si("env.planet.surface_gravity")?),
    );
    let angle = Dimensionless::new(cx.get("angle").to_radians());
    let level = 0.018;
    let tall = 0.085;
    let (mut glass, mut water) = (Surf::default(), Surf::default());
    let first = 0.5e-3 * cx.get("bore");
    for i in 0..5 {
        let r = first * 1.6f64.powi(i);
        let wall = 0.45e-3 + 0.12 * r;
        let x = 0.013 * (f64::from(i) - 2.0);
        let mut tube = Surf::lathe(
            &[
                (r, level + 1e-4),
                (r + wall, level + 1e-4),
                (r + wall, tall),
                (r + 0.5 * wall, tall + 0.4 * wall),
                (r, tall),
                (r, level + 1e-4),
            ],
            64,
        );
        tube.map(|p| p + v(x, 0.0, 0.0));
        glass.add(tube);
        let m = tube_meniscus(&liquid, Length::new(r), angle).map_err(text)?;
        // The column ends a hair inside of the glass, and at the mouth of the tube.
        let gap = 0.012 * r;
        let mut outline = vec![(0.0, level + 2e-4), (r - gap, level + 2e-4)];
        let count = m.profile.len();
        let every = (count / 30).max(1);
        outline.extend(
            m.profile
                .iter()
                .enumerate()
                .filter(|(k, _)| k % every == 0 || k + 1 == count)
                .map(|(_, (a, z))| (a.value().min(r - gap), (level + z.value()).min(tall - 1e-4)))
                .rev(),
        );
        if outline.iter().skip(2).any(|p| p.1 < level + 4e-4) {
            continue;
        }
        if let Some(tip) = outline.last_mut() {
            tip.0 = 0.0;
        }
        let mut column = Surf::lathe(&outline, 64);
        column.map(|p| p + v(x, 0.0, 0.0));
        water.add(column);
    }
    let (a, b) = (0.045, 0.018);
    let dish = [
        Surf::block(v(-a, 0.0, -b), v(a, 0.004, b), 0.001),
        Surf::block(v(-a, 0.0, -b), v(a, 0.022, -b + 0.003), 0.001),
        Surf::block(v(-a, 0.0, b - 0.003), v(a, 0.022, b), 0.001),
        Surf::block(v(-a, 0.0, -b), v(-a + 0.003, 0.022, b), 0.001),
        Surf::block(v(a - 0.003, 0.0, -b), v(a, 0.022, b), 0.001),
    ]
    .into_iter()
    .fold(Surf::default(), |mut s, x| {
        s.add(x);
        s
    });
    let bath = Surf::grid(1, 1, false, |u, w| {
        v(
            0.96 * a * (2.0 * u - 1.0),
            level,
            0.92 * b * (1.0 - 2.0 * w),
        )
    });
    // Food dye: red light passes.
    let dyed = |l: Length| 900.0 / (1.0 + ((l.value() * 1e9 - 590.0) / 10.0).exp());
    let mut parts = vec![
        glass.with(clear("N-BK7")?)?,
        dish.with(stuff::glaze([0.80, 0.80, 0.78], 0.08, 34)?)?,
        bath.with(coat(
            rgb::sampled(|l| 0.35 / (1.0 + (-(l.value() * 1e9 - 610.0) / 10.0).exp())),
            "water",
            Vec::new(),
            0.0,
        )?)?,
    ];
    if !water.t.is_empty() {
        parts.push(water.with(with_medium("water", dyed, |_| 0.0, 0.0)?)?);
    }
    // White card behind the tubes.
    let card = Surf::block(v(-0.055, 0.0, -0.045), v(0.055, 0.11, -0.043), 0.0005);
    parts.push(card.with(matte([0.82, 0.82, 0.80]))?);
    Ok(parts.into())
}

fn rod_climbing(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (a, bowl) = (0.5e-2 * cx.get("rod"), 0.05);
    let turn = 2.0 * PI * cx.get("turns");
    let polymer = cx.si("fluid.existing_s05_c.polymer_viscosity")?;
    let relax = cx.get("memory");
    // Around a rod in a wide bowl the shear falls as 2ω a²/r². The tension along the circles of flow,
    // N₁ = 2 η λ γ̇² (Oldroyd B), squeezes the liquid towards the rod; whirling thrown out is `ω² a⁴/(2 g r²)`.
    let fill = 0.035;
    let height = |r: f64| -> Result<f64, String> {
        let rate = 2.0 * turn * a * a / (r * r);
        let n1 = 2.0 * polymer * relax * rate * rate;
        let up = weissenberg_climb_height(
            Quantity::new(n1),
            Density::new(1000.0),
            Acceleration::new(g),
        )
        .map_err(text)?
        .value();
        Ok((up - turn * turn * a.powi(4) / (2.0 * g * r * r)).clamp(-0.8 * fill, 0.055))
    };
    let mut outline = Vec::new();
    for i in 0..=90 {
        let r = bowl * (a / bowl).powf(f64::from(i) / 90.0);
        outline.push((r, fill + height(r)?));
    }
    let top = outline.last().map_or(fill, |p| p.1);
    let mut liquid = Surf::lathe(&outline, 120);
    // Slightly uneven, as a turning liquid is.
    liquid.map(|p| {
        let r = p.x.hypot(p.z);
        p + v(
            0.0,
            0.02 * (p.y - fill) * noise(3, p * 160.0, 2) * (r / bowl).min(1.0),
            0.0,
        )
    });
    let wall = 0.004;
    let cup = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.75 * bowl, 0.0),
            (bowl + wall, 0.02),
            (bowl + wall, 0.052),
            (bowl + 0.5 * wall, 0.054),
            (bowl, 0.052),
            (bowl, 0.02),
            (0.7 * bowl, wall),
            (0.0, wall),
        ],
        120,
    );
    let rod = Surf::lathe(
        &[
            (0.0, 0.01),
            (a, 0.01),
            (a, top.max(fill) + 0.09),
            (0.0, top.max(fill) + 0.09),
        ],
        64,
    );
    let honey = rgb::sampled(|l| 0.04 + 0.52 * ((l.value() * 1e9 - 480.0) / 130.0).clamp(0.0, 1.0));
    Ok(vec![
        liquid.round(coat(honey, "water", Vec::new(), 0.0)?)?,
        cup.round(stuff::glaze([0.78, 0.80, 0.82], 0.06, 35)?)?,
        rod.with(metal("Cr", 0.12)?)?,
    ]
    .into())
}

fn smoke_ring(cx: &Cx) -> Result<Parts, String> {
    let (radius, core) = (1e-2 * cx.get("radius"), 1e-2 * cx.get("core"));
    let circulation = cx.get("circulation") * 1e-2;
    let nu = 1.5e-5;
    let steps = 200;
    let ring = advance_vortex_ring(circulation, radius, core, nu, cx.time.max(1e-3), steps)
        .map_err(text)?;
    let last = ring.last().ok_or("no steps")?;
    let (far, core_now) = (last.z, last.core);
    let y = 0.25;
    let start = -0.25;
    let c = v(start + far, y, 0.0);
    // Smoke does not spread as the rotation does: it stays wound up in the core.
    let rolled = circulation / (2.0 * PI * core * core) * cx.time;
    let seed = cx.count("seed") as u64;
    let half = radius + 4.0 * core;
    let field = tabulate(
        v(c.x - 5.0 * core - 0.6 * radius, y - half, -half),
        v(c.x + 5.0 * core, y + half, half),
        220,
        |p| {
            let q = p - c;
            let r = q.y.hypot(q.z);
            let around = q.z.atan2(q.y);
            let (s, co) = around.sin_cos();
            // The ring sways a little (Widnall): eight waves around it.
            let sway = 0.12 * core * (8.0 * around + 1.0).sin();
            let (a, b) = (r - radius - sway, q.x - 0.5 * sway);
            let d = a.hypot(b) / core_now;
            // Sheets of smoke and air wound up in a spiral.
            let turn = b.atan2(a) + rolled.min(40.0) * (-0.5 * d * d).exp();
            let lump = noise(seed, v(2.5 * s, 2.5 * co, 0.4 * cx.time), 3);
            let sheet = 0.72 + 0.28 * (turn + 3.0 * d).cos();
            let body = (-(d / 1.05).powi(4)).exp() * sheet * (1.0 + 0.35 * lump);
            // Wisps left behind.
            let trail = (-(r / (0.8 * radius)).powi(2) - (b / (0.5 * radius)).powi(2)).exp()
                * f64::from(u8::from(b < 0.0))
                * 0.05
                * (1.0 + 2.0 * noise(seed + 1, p * (3.0 / radius), 4)).max(0.0);
            body + trail
        },
    )?;
    let s = cx.get("smoke") / core;
    Ok(Parts {
        volumes: vec![cloud(
            field,
            flat(0.0),
            rgb::sampled(|l| s * 0.55e-6 / l.value()),
            phases::hg(0.5)?,
        )?],
        ..Parts::default()
    })
}

fn chladni(cx: &Cx) -> Result<Parts, String> {
    let side = 0.24;
    let plate = FreeSquarePlate::solve(9, cx.si("acoustics.structure_sound.poisson")?);
    // The first three have no nodal lines that hold sand: the plate moves as a whole.
    let mode = 2 + cx.count("mode").max(1);
    if mode >= plate.lambda_sq.len() / 2 {
        return Err("この振動の番号は計算の範囲の外".into());
    }
    let n = 161usize;
    let shape: Vec<f64> = (0..n * n)
        .into_par_iter()
        .map(|k| {
            plate.deflection(
                mode,
                (k % n) as f64 / (n - 1) as f64,
                (k / n) as f64 / (n - 1) as f64,
            )
        })
        .collect();
    let most = shape.iter().map(|w| w.abs()).fold(0.0, f64::max);
    let at = |x: f64, y: f64| {
        let (a, b) = (x * (n - 1) as f64, y * (n - 1) as f64);
        let (i, j) = ((a as usize).min(n - 2), (b as usize).min(n - 2));
        let (s, t) = (a - i as f64, b - j as f64);
        let q = |i: usize, j: usize| shape[i + n * j] / most;
        (q(i, j) * (1.0 - s) + q(i + 1, j) * s) * (1.0 - t)
            + (q(i, j + 1) * (1.0 - s) + q(i + 1, j + 1) * s) * t
    };
    // Grains hop where the plate throws them faster than gravity brings them back; they come to rest
    // where it hardly moves.
    let rng = Rng::new(cx.count("seed") as u64, 0xC41A);
    let calm = 0.055 / cx.get("drive").max(0.05);
    let (high, thick) = (0.10, 0.002);
    let grains: Vec<HerdCopy> = (0..cx.count("grains") as u32)
        .into_par_iter()
        .filter_map(|i| {
            for hop in 0..400u32 {
                let u = |k| rng.uniform_f64(i, hop, k);
                let (x, y) = (u(0), u(1));
                let w = at(x, y).abs() / calm;
                if u(2) < (-w * w).exp() {
                    let size = (0.13 + 0.10 * u(3)) * 1e-3;
                    return Some(HerdCopy {
                        mesh: i % 4,
                        rotation: upright(v(u(4) - 0.5, u(5), u(6) - 0.5), 6.0 * u(7)),
                        scale: size,
                        position: v(
                            side * (x - 0.5),
                            high + size * (0.8 + 1.6 * u(8) * u(9)),
                            side * (y - 0.5),
                        ),
                    });
                }
            }
            None
        })
        .collect();
    let stones = (0..4u64)
        .map(|k| {
            let mut s = Surf::lathe(
                &(0..=5)
                    .map(|i| {
                        let (s, c) = (PI * (f64::from(i) / 5.0 - 0.5)).sin_cos();
                        (if i % 5 == 0 { 0.0 } else { c }, s)
                    })
                    .collect::<Vec<_>>(),
                7,
            );
            s.map(|p| p * (1.0 + 0.3 * noise(400 + k, p * 1.5, 2)));
            shared(s, true)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let h = 0.5 * side;
    let top = Surf::block(v(-h, high - thick, -h), v(h, high, h), 0.0004);
    let stem = Surf::tube(&[v(0.0, 0.0, 0.0), v(0.0, high - thick, 0.0)], 32, |_| {
        0.006
    });
    let foot = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.05, 0.0),
            (0.05, 0.04),
            (0.045, 0.045),
            (0.0, 0.045),
        ],
        64,
    );
    Ok(vec![
        top.with(stuff::glaze([0.012, 0.012, 0.014], 0.18, 36)?)?,
        stem.with(metal("Fe", 0.15)?)?,
        foot.with(stuff::glaze([0.05, 0.05, 0.055], 0.25, 37)?)?,
        herd(stones, grains, matte([0.72, 0.62, 0.45])),
    ]
    .into())
}

fn acoustic_levitation(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (rho, c) = (Density::new(1.204), Velocity::new(343.0));
    let r = 0.5e-3 * cx.get("bead");
    let bead = Density::new(cx.get("density"));
    let k = 2.0 * PI * cx.get("frequency") * 1e3 / 343.0;
    let factors = gorkov_factors(bead, Velocity::new(1000.0), rho, c).map_err(text)?;
    let weight = 4.0 / 3.0 * PI * r.powi(3) * bead.value() * g;
    let push = |x: f64| {
        standing_wave_force(
            Length::new(x),
            Pressure::new(cx.get("pressure") * 1e3),
            k,
            rho,
            c,
            Length::new(r),
            factors,
        )
        .map(|f| f.value())
        .map_err(text)
    };
    // The pressure is largest at the lower face. A bead hangs a little under a node of the pressure, where
    // the sound carries its weight; with too little sound it falls.
    let half = PI / k;
    let strongest = push(0.25 * half)?.abs();
    let count = cx.count("nodes").max(2);
    let gap = half * count as f64;
    let foot = 0.05;
    let mut beads = Vec::new();
    for i in 0..count {
        let node = (i as f64 + 0.5) * half;
        let y = if strongest > weight {
            let (mut lo, mut hi) = (node - 0.25 * half, node);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if push(mid)? > weight {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            foot + lo
        } else {
            foot + r
        };
        let aside = if strongest > weight {
            0.0
        } else {
            2.3 * r * (i as f64 - 0.5 * count as f64)
        };
        beads.push((v(aside, y, 0.0), i));
    }
    let horn = |up: bool| {
        let (wide, thin) = (0.017, 0.009);
        let mut s = Surf::lathe(
            &[
                (0.0, 0.0),
                (thin, 0.0),
                (thin, 0.028),
                (wide, 0.038),
                (wide, 0.0495),
                (wide - 0.0005, 0.05),
                (0.0, 0.05),
            ],
            96,
        );
        if up {
            s.map(|p| v(p.x, 2.0 * foot + gap - p.y, -p.z));
        }
        s
    };
    let mut metalwork = horn(false);
    metalwork.add(horn(true));
    let mut stand = Surf::block(v(-0.04, 0.0, -0.075), v(0.04, 0.008, 0.03), 0.001);
    let tall = 2.0 * foot + gap + 0.02;
    stand.add(Surf::block(
        v(-0.008, 0.0, -0.07),
        v(0.008, tall, -0.058),
        0.001,
    ));
    stand.add(Surf::block(
        v(-0.008, tall - 0.02, -0.07),
        v(0.008, tall - 0.008, 0.004),
        0.001,
    ));
    let mut primitives = vec![
        metalwork.with(metal("Al", 0.12)?)?,
        stand.with(stuff::glaze([0.03, 0.03, 0.035], 0.3, 38)?)?,
    ];
    let ball = Surf::lathe(
        &(0..=32)
            .map(|i| {
                let (s, c) = (PI * (f64::from(i) / 32.0 - 0.5)).sin_cos();
                (if i % 32 == 0 { 0.0 } else { c }, s)
            })
            .collect::<Vec<_>>(),
        48,
    );
    let tones = [[0.85, 0.85, 0.83], [0.8, 0.25, 0.08], [0.1, 0.35, 0.7]];
    for (kind, tone) in tones.into_iter().enumerate() {
        let copies: Vec<HerdCopy> = beads
            .iter()
            .filter(|b| b.1 % 3 == kind)
            .map(|b| HerdCopy {
                mesh: 0,
                rotation: Mat3::identity(),
                scale: r,
                position: b.0,
            })
            .collect();
        if !copies.is_empty() {
            primitives.push(herd(vec![shared(ball.clone(), true)?], copies, matte(tone)));
        }
    }
    Ok(primitives.into())
}

fn climbing_arc(cx: &Cx) -> Result<Parts, String> {
    let k = |id: &str| cx.si(&format!("em.discharges.{id}"));
    // Arc column in balance: heat of the current against conduction and radiation.
    let arc = solve_arc_column(
        Quantity::new(k("arc_conductivity")?),
        Quantity::new(k("arc_field")?),
        Quantity::new(k("arc_kappa")?),
        Quantity::new(k("arc_radiation_coefficient")?),
        Quantity::new(k("arc_wall_temperature")?),
        Length::new(k("arc_radius")?),
        64,
    )
    .map_err(text)?;
    // Light comes from where the gas is nearly as hot as in the middle.
    let hot = arc.temperature[0].value();
    let bright = arc
        .radius
        .iter()
        .zip(&arc.temperature)
        .take_while(|(_, t)| t.value() > 0.85 * hot)
        .last()
        .map_or(3e-4, |(r, _)| r.value())
        .max(2e-4);
    let (foot, tall) = (0.06, 0.30);
    let (narrow, open) = (0.008, 1e-2 * cx.get("opening"));
    let width = |q: f64| narrow + (open - narrow) * q.powf(1.6);
    // Hot gas carries the arc up; at the top it breaks and strikes again below.
    let period = tall / cx.get("climb");
    let seed = cx.count("seed") as u64;
    let q = (cx.time / period).fract();
    let y = foot + tall * q;
    let gap = width(q);
    let line = |j: u32| -> Vec<V> {
        (0..=60)
            .map(|i| {
                let s = f64::from(i) / 60.0;
                let bow = 4.0 * s * (1.0 - s);
                let p = v(4.0 * s, f64::from(j), 9.0 * cx.time);
                let shake = |k: u64| gap * 0.10 * bow * noise(seed + k, p, 4);
                v(gap * (s - 0.5), y + 0.42 * gap * bow + shake(1), shake(2))
            })
            .collect()
    };
    let mut light = Surf::default();
    light.add(Surf::tube(&line(0), 10, |i| {
        bright * (1.0 + 0.3 * noise(seed + 5, v(i as f64 * 0.2, 0.0, 0.0), 2))
    }));
    let area = 2.0 * PI * bright * gap * 1.4;
    let watts = cx.get("power") * 0.04;
    // Bands of nitrogen and, as strong, the even light of the hot gas.
    let planck = cx.planck()?;
    let gas = Quantity::new(hot.clamp(3500.0, 7000.0));
    let shapes: [Box<dyn Fn(f64) -> f64>; 2] = [
        Box::new(|nm| line_spectrum(CORONA_AIR, 8.0, nm)),
        Box::new(|nm| spectral_radiance(&planck, Length::new(nm * 1e-9), gas).value()),
    ];
    let sums = shapes
        .each_ref()
        .map(|f| (360..=830).map(|nm| f(f64::from(nm))).sum::<f64>() * 1e-9);
    let glow = rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        0.5 * watts / (PI * area) * (shapes[0](nm) / sums[0] + shapes[1](nm) / sums[1])
    });
    let mut rods = Surf::default();
    for side in [-1.0, 1.0] {
        let path: Vec<V> = (0..=40)
            .map(|i| {
                let q = f64::from(i) / 40.0;
                if i == 0 {
                    v(side * 0.02, 0.03, 0.0)
                } else {
                    v(
                        side * (0.5 * width(q) + 0.0016),
                        foot + tall * 1.05 * q,
                        0.0,
                    )
                }
            })
            .collect();
        rods.add(Surf::tube(&path, 20, |_| 0.0016));
    }
    let base = Surf::block(v(-0.06, 0.0, -0.04), v(0.06, 0.03, 0.04), 0.002);
    Ok(vec![
        light.with(Material::lambertian(flat(0.0)).with_emission_spectrum(glow))?,
        rods.round(metal("Cu", 0.15)?)?,
        base.with(stuff::walnut(0.7, 39)?)?,
    ]
    .into())
}

fn fault_offset(cx: &Cx) -> Result<Parts, String> {
    let slip = cx.get("slip");
    let deep = Length::new(cx.get("depth") * 1e3);
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xFA17);
    // Both sides have moved by half of the slip at the crack, less far away, where the rock below the
    // locked zone has not followed.
    let shift = |z: f64| -> Result<f64, String> {
        let far = strike_slip_surface_displacement(Length::new(z), deep, Length::new(slip))
            .map_err(text)?
            .value();
        Ok(0.5 * slip * z.signum() - far)
    };
    let mut wood = Surf::default();
    let mut posts = Vec::new();
    let n = 17;
    for i in -n..=n {
        let z = 1.8 * f64::from(i) + 0.9;
        let u = |k| rng.uniform_f64((i + n) as u32, 0, k);
        let x = shift(z)? + 0.05 * (u(0) - 0.5);
        let near = (-(z / 1.6).powi(2)).exp();
        let lean = v(
            0.05 * (u(1) - 0.5) + 0.25 * near * z.signum(),
            1.0,
            0.05 * (u(2) - 0.5),
        );
        let top = v(x, 0.0, z) + lean * 1.15;
        let mut post = Surf::block(v(-0.05, -0.3, -0.05), v(0.05, 1.18, 0.05), 0.006);
        let turn = upright(lean, 0.0);
        post.map(|p| turn.mul_vec(p) + v(x, 0.0, z));
        wood.add(post);
        posts.push((v(x, 0.0, z), top));
    }
    for (i, w) in posts.windows(2).enumerate() {
        let torn = (w[0].0.z < 0.0) != (w[1].0.z < 0.0) && slip.abs() > 0.35;
        for (k, share) in [0.35, 0.68, 0.98].into_iter().enumerate() {
            let a = w[0].0 + (w[0].1 - w[0].0) * share + v(0.06, 0.0, 0.0);
            let mut b = w[1].0 + (w[1].1 - w[1].0) * share + v(0.06, 0.0, 0.0);
            if torn {
                // The boards across the crack have come off at one end.
                let fallen = a + v(0.35 * (k as f64 - 1.0), 0.0, 1.0).normalized() * 1.75;
                b = v(fallen.x, 0.04 + 0.05 * k as f64, fallen.z);
            }
            let along = (b - a).normalized();
            let long = (b - a).norm();
            let mut board =
                Surf::block(v(-0.012, -0.06, -0.06), v(0.012, 0.06, long + 0.06), 0.003);
            let side = v(0.0, 1.0, 0.0).cross(along).normalized();
            let up = along.cross(side);
            let jog = 0.004 * (i % 3) as f64;
            board.map(|p| a + side * (p.x + jog) + up * p.y + along * p.z);
            wood.add(board);
        }
    }
    // The torn strip: turf pushed up between cracks that lie across the motion.
    let strip = Surf::grid(1500, 60, false, |u, w| {
        let x = 60.0 * (2.0 * u - 1.0);
        let z = 1.1 * (1.0 - 2.0 * w) + 0.35 * noise(seed + 3, v(x * 0.12, 0.0, 0.0), 3);
        let edge = (1.0 - (2.0 * w - 1.0).powi(4)).max(0.0);
        let way = if slip >= 0.0 { 1.0 } else { -1.0 };
        let stripe = noise(
            seed + 4,
            v((x + way * 1.0 * (1.0 - 2.0 * w)) * 1.3, 0.0, 0.0),
            3,
        );
        let clods = noise(seed + 5, v(x, 0.0, z) * 5.0, 4);
        let y = edge * (0.14 + (0.30 * stripe + 0.14 * clods) * (slip.abs() / 3.0).min(1.5)) - 0.02;
        v(x, y, z)
    });
    Ok(vec![
        wood.with(stuff::pine(0.0, 40)?)?,
        strip.round(stuff::soil(0.35, 41)?)?,
    ]
    .into())
}

fn meander(cx: &Cx) -> Result<Parts, String> {
    let wide = cx.get("width");
    let seed = cx.count("seed") as u64;
    // Wavelength of bends against the width of the river (Leopold & Wolman 1960).
    let wave = 10.9 * wide.powf(1.01);
    let swing = cx.get("swing").to_radians();
    // The wavelength counts along the river, which is longer than the valley.
    let sinuous = 1.0 / echo_optmat::wave_optics::bessel::j0(swing).max(0.12);
    let periods = 5.0;
    let line = sine_generated(swing, Length::new(wave * sinuous), periods, 900).map_err(text)?;
    let raw = line.points();
    let (end, mean) = (
        raw[raw.len() - 1].x.value(),
        raw.iter().map(|p| p.y.value()).sum::<f64>() / raw.len() as f64,
    );
    // No two bends are alike.
    let bent: Vec<Point2> = raw
        .iter()
        .map(|p| {
            let (x, y) = (p.x.value() - 0.5 * end, p.y.value() - mean);
            let q = v(x, 0.0, y) * (0.9 / wave);
            Point2 {
                x: Length::new(x + 0.22 * wave * noise(seed, q, 2)),
                y: Length::new(
                    y * (1.0 + 0.5 * noise(seed + 1, v(q.x, 0.0, 0.0), 2))
                        + 0.55 * wave * noise(seed + 2, q * 0.5, 2),
                ),
            }
        })
        .collect();
    let line = Centerline::new(bent).map_err(text)?;
    // Where two arms come closer than this the river has cut through the neck. The search takes any two
    // points that are not next to each other, so it gets points farther apart than the neck is wide.
    let before: Vec<(f64, f64)> = line
        .points()
        .iter()
        .map(|p| (p.x.value(), p.y.value()))
        .collect();
    let neck = cx.get("neck") * wide;
    let step = wave * sinuous * periods / (before.len() - 1) as f64;
    let every = ((1.3 * neck / step) as usize).max(1);
    let coarse: Vec<Point2> = line.points().iter().copied().step_by(every).collect();
    let (mut river, mut lake) = (before.clone(), Vec::new());
    if let Some(cut) = Centerline::new(coarse.clone())
        .map_err(text)?
        .neck_cutoff(Length::new(neck))
    {
        let kept = cut.centerline.points();
        let from = coarse.iter().zip(kept).take_while(|(a, b)| a == b).count() - 1;
        let to = from + 1 + coarse.len() - kept.len();
        let (from, to) = (from * every, to * every);
        lake = before[from..=to].to_vec();
        river.drain(from + 1..to);
    }
    // The mouths of the old loop have silted up.
    let plug = (1.6 * wide / step) as usize;
    let lake = if lake.len() > 3 * plug {
        lake[plug..lake.len() - plug].to_vec()
    } else {
        Vec::new()
    };
    // Distance to a line, positive on its left, and the turning of the line there.
    let turning: Vec<f64> = line_turning(&river);
    let distance = |x: f64, z: f64, path: &[(f64, f64)]| {
        let mut best = (f64::INFINITY, 0usize, 1.0);
        for (i, w) in path.windows(2).enumerate() {
            let (dx, dz) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let l = (dx * dx + dz * dz).max(1e-12);
            let t = (((x - w[0].0) * dx + (z - w[0].1) * dz) / l).clamp(0.0, 1.0);
            let (px, pz) = (x - w[0].0 - t * dx, z - w[0].1 - t * dz);
            let d = px.hypot(pz);
            if d < best.0 {
                best = (d, i, (dx * pz - dz * px).signum());
            }
        }
        best
    };
    let half = 0.42 * end;
    let n = 760usize;
    // Height of the land and kind of the ground: 0 woods and meadows, 1 sand of a point bar.
    let land: Vec<(f64, f64)> = (0..(n + 1) * (n + 1))
        .into_par_iter()
        .map(|k| {
            let (x, z) = (
                half * (2.0 * (k % (n + 1)) as f64 / n as f64 - 1.0),
                half * (1.0 - 2.0 * (k / (n + 1)) as f64 / n as f64),
            );
            let rough = noise(seed + 5, v(x, 0.0, z) * (1.0 / (0.8 * wide)), 4);
            let (d, i, side) = distance(x, z, &river);
            let bank = 0.5 * wide * (1.0 + 0.12 * rough);
            let bend = turning[i.min(turning.len() - 1)] * wide;
            // Slack water inside of a bend drops its sand there.
            let bar = (bend * side * 6.0).clamp(0.0, 1.0) * 0.75 * wide;
            let old = if lake.is_empty() {
                f64::INFINITY
            } else {
                distance(x, z, &lake).0
            };
            let edge = (d - bank).min(old - 0.42 * wide * (1.0 + 0.15 * rough));
            let sand = if edge < 0.0 {
                0.0
            } else {
                ((bar - (d - bank)) / (0.10 * wide)).clamp(0.0, 1.0)
            };
            let rise = 0.05 * wide * (1.0 - (-edge.max(0.0) / (0.12 * wide)).exp());
            // Scars of older bends: low ridges beside the river.
            let scars =
                0.004 * wide * (2.0 * PI * d / (0.55 * wide)).sin() * (-d / (4.0 * wide)).exp();
            let y = if edge < 0.0 {
                (0.25 * edge).max(-0.06 * wide)
            } else {
                (rise * (1.0 - 0.80 * sand)
                    + scars * (1.0 - sand)
                    + 0.006 * wide * rough * (1.0 - sand))
                    .max(0.02 * edge)
            };
            (y, sand)
        })
        .collect();
    let s = Surf::grid(n, n, false, |u, w| {
        let (i, j) = (
            (u * n as f64).round() as usize,
            (w * n as f64).round() as usize,
        );
        v(
            half * (2.0 * u - 1.0),
            land[j * (n + 1) + i].0,
            half * (1.0 - 2.0 * w),
        )
    });
    let mark = |p: V| {
        let i = ((p.x / half + 1.0) * 0.5 * n as f64)
            .round()
            .clamp(0.0, n as f64) as usize;
        let j = ((1.0 - p.z / half) * 0.5 * n as f64)
            .round()
            .clamp(0.0, n as f64) as usize;
        land[j * (n + 1) + i].1
    };
    let kinds = sorted(&s, 2, |t| {
        usize::from(t.iter().map(|p| mark(*p)).sum::<f64>() > 1.5)
    });
    let mut primitives = Vec::new();
    for (s, m) in kinds
        .into_iter()
        .zip([stuff::hillside(42)?, stuff::sand("sand_del2_dry", 43)?])
    {
        if !s.t.is_empty() {
            primitives.push(s.round(m)?);
        }
    }
    // Plain beyond the river.
    primitives.push(crate::ice::around(half, 0.04 * wide, 60_000.0).with(stuff::hillside(42)?)?);
    let y = -0.004 * wide;
    let water = Surf::grid(1, 1, false, |u, w| {
        v(half * (2.0 * u - 1.0), y, half * (1.0 - 2.0 * w))
    });
    let green = rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        0.018 + 0.030 * (-0.5 * ((nm - 570.0) / 60.0).powi(2)).exp()
    });
    primitives.push(water.with(coat(green, "water", Vec::new(), 0.02)?)?);
    Ok(primitives.into())
}

/// Turning of a line per metre, positive to the left (from `x` to `z`), smoothed over a few points.
fn line_turning(path: &[(f64, f64)]) -> Vec<f64> {
    let k = 8;
    (0..path.len())
        .map(|i| {
            let (a, b, c) = (
                path[i.saturating_sub(k)],
                path[i],
                path[(i + k).min(path.len() - 1)],
            );
            let (u, w) = ((b.0 - a.0, b.1 - a.1), (c.0 - b.0, c.1 - b.1));
            let long = 0.5 * (u.0.hypot(u.1) + w.0.hypot(w.1));
            if long <= 0.0 {
                0.0
            } else {
                (u.0 * w.1 - u.1 * w.0).atan2(u.0 * w.0 + u.1 * w.1) / long
            }
        })
        .collect()
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "karman_film",
        label: "棒の後ろの渦の列（流れる石けん膜）",
        group: Group::Water,
        terms: &["PH-05-011", "PH-05-009", "PH-08-052"],
        about: "棒の後ろで左右交互に渦が離れる。膜の中の流れを二次元で解き、棒に触れた液の薄さを干渉色で見せる。厚さと液の対応は仮定",
        inputs: &[
            input("reynolds", "レイノルズ数", "1", 140.0, 10.0, 300.0),
            input("speed", "流れの速さ", "m/s", 0.3, 0.05, 2.0),
            input("thickness", "膜の厚さ", "nm", 700.0, 100.0, 2000.0),
        ],
        duration: Some(0.5),
        view: View::new([0.0, 0.085, 0.30], [0.0, 0.080, 0.0], 22.0, Light::Overcast),
        build: karman_film,
    },
    Phenomenon {
        id: "tidal_bore",
        label: "川をさかのぼる潮津波",
        group: Group::Water,
        terms: &["PH-10-023", "PH-05-067"],
        about: "満ち潮が段になって川を上る。段の高さと速さは質量と運動量の保存で決まる。白く砕ける部分の形は乱数",
        inputs: &[
            input("depth", "川の深さ", "m", 1.2, 0.3, 6.0),
            input("froude", "段の速さ（フルード数）", "1", 1.7, 1.05, 3.0),
            input("width", "川幅", "m", 90.0, 20.0, 400.0),
            SEED,
        ],
        duration: Some(6.0),
        view: View::new(
            [34.0, 5.5, 47.0],
            [-6.0, 0.4, 0.0],
            40.0,
            Light::Bare(35.0, 60.0),
        ),
        build: tidal_bore,
    },
    Phenomenon {
        id: "capillary_tubes",
        label: "細い管を昇る水",
        group: Group::Water,
        terms: &["PH-04-020", "PH-04-021"],
        about: "細い管ほど水が高く昇る。高さと水面の丸みは表面張力と重力の釣り合いから求める",
        inputs: &[
            input("bore", "一番細い管の内径", "mm", 0.5, 0.2, 2.0),
            input("tension", "表面張力", "mN/m", 72.8, 5.0, 500.0),
            input("angle", "接触角", "°", 10.0, 0.0, 89.0),
        ],
        duration: None,
        view: View::new([0.0, 0.065, 0.26], [0.0, 0.048, 0.0], 24.0, Light::Studio),
        build: capillary_tubes,
    },
    Phenomenon {
        id: "rod_climbing",
        label: "棒を這い上がる液（ワイゼンベルク効果）",
        group: Group::Water,
        terms: &["PH-05-077"],
        about: "長い分子の入った液は、回る棒に引き寄せられて昇る。高さは法線応力からの見積もりで、係数は確かめられていない",
        inputs: &[
            input("turns", "棒の回転", "回/s", 2.0, 0.0, 8.0),
            input("rod", "棒の直径", "cm", 1.2, 0.3, 3.0),
            input("memory", "液が形を覚えている時間", "s", 0.35, 0.0, 3.0),
        ],
        duration: None,
        view: View::new([0.0, 0.16, 0.30], [0.0, 0.048, 0.0], 26.0, Light::Studio),
        build: rod_climbing,
    },
    Phenomenon {
        id: "smoke_ring",
        label: "煙の輪",
        group: Group::Air,
        terms: &["PH-05-007"],
        about: "輪になった渦は自分の流れで進む。速さと芯の太り方は渦輪の式から求める。芯の中の巻きは描くための形",
        inputs: &[
            input("radius", "輪の半径", "cm", 5.0, 1.0, 50.0),
            input("core", "芯の半径", "cm", 0.8, 0.1, 10.0),
            input("circulation", "循環", "10⁻² m²/s", 3.0, 0.1, 100.0),
            input("smoke", "煙の濃さ", "1", 2.5, 0.05, 10.0),
            SEED,
        ],
        duration: Some(3.0),
        view: View::new([0.30, 0.30, 0.42], [-0.08, 0.25, 0.0], 32.0, Light::Studio),
        build: smoke_ring,
    },
    Phenomenon {
        id: "chladni",
        label: "振動する板の砂模様（クラドニ図形）",
        group: Group::Matter,
        terms: &["PH-17-037"],
        about: "板の振動の形を解き、砂を動かない線の上に集める。砂の跳ね方そのものは解かない",
        inputs: &[
            input("mode", "振動の番号（低い音から）", "1", 14.0, 1.0, 40.0),
            input("drive", "揺らす強さ", "倍", 1.0, 0.1, 5.0),
            input("grains", "砂粒の数", "1", 26_000.0, 100.0, 200_000.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.0, 0.42, 0.30], [0.0, 0.09, 0.005], 34.0, Light::Studio),
        build: chladni,
    },
    Phenomenon {
        id: "acoustic_levitation",
        label: "音で浮く玉",
        group: Group::Matter,
        terms: &["PH-17-046", "PH-17-021"],
        about: "上下から出した超音波の定在波が、軽い玉を等しい間隔で支える。音が弱いと落ちる",
        inputs: &[
            input("frequency", "音の高さ", "kHz", 28.0, 15.0, 80.0),
            input("pressure", "音圧", "kPa", 3.0, 0.1, 10.0),
            input("bead", "玉の直径", "mm", 2.6, 0.2, 4.0),
            input("density", "玉の密度", "kg/m³", 30.0, 10.0, 3000.0),
            input("nodes", "節の数", "1", 5.0, 2.0, 12.0),
        ],
        duration: None,
        view: View::new([0.02, 0.080, 0.20], [0.0, 0.0655, 0.0], 15.0, Light::Studio),
        build: acoustic_levitation,
    },
    Phenomenon {
        id: "climbing_arc",
        label: "昇るアーク放電",
        group: Group::Electric,
        terms: &["PH-07-050", "PH-05-029"],
        about: "二本の棒の間のアークが熱い空気に運ばれて昇り、上で切れて下からやり直す。光る太さは熱の釣り合いから求める。昇る速さは与える。色は窒素の光と熱い気体の連続光を半分ずつとする",
        inputs: &[
            input("power", "電力", "W", 300.0, 10.0, 5000.0),
            input("opening", "上の隙間", "cm", 7.0, 1.0, 20.0),
            input("climb", "昇る速さ", "m/s", 0.5, 0.05, 3.0),
            SEED,
        ],
        duration: Some(0.9),
        view: View::new([0.10, 0.25, 0.75], [0.0, 0.20, 0.0], 32.0, Light::Dark),
        build: climbing_arc,
    },
    Phenomenon {
        id: "fault_offset",
        label: "地震の断層でずれた柵",
        group: Group::Earth,
        terms: &["PH-13-004"],
        about: "地面が断層を境に横へずれ、まっすぐだった柵が食い違う。遠くほどずれが小さくなる形は弾性体の解から求める",
        inputs: &[
            input("slip", "ずれ", "m", 2.6, -8.0, 8.0),
            input("depth", "固着した層の深さ", "km", 10.0, 0.02, 40.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-8.5, 3.4, 9.5],
            [0.3, 0.3, -1.0],
            44.0,
            Light::Day(38.0, 120.0),
        ),
        build: fault_offset,
    },
    Phenomenon {
        id: "meander",
        label: "蛇行する川と三日月湖",
        group: Group::Earth,
        terms: &["PH-10-028"],
        about: "曲がりの間隔は川幅で決まる。首が細くなると近道ができ、古い曲がりが湖として残る。曲がりが育つ過程は計算しない",
        inputs: &[
            input("width", "川幅", "m", 60.0, 5.0, 800.0),
            input("swing", "曲がりの強さ", "°", 114.0, 10.0, 120.0),
            input(
                "neck",
                "近道ができる首の幅（川幅の倍数）",
                "倍",
                3.0,
                1.2,
                6.0,
            ),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-150.0, 900.0, 1150.0],
            [0.0, 0.0, 0.0],
            42.0,
            Light::Bare(40.0, 200.0),
        ),
        build: meander,
    },
];
