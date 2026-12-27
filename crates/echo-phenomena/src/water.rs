//! Waves, running water, drops, bubbles and floating ice.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Frequency, Length, Quantity, Time};
use echo_fluid::capillary::{Liquid, sessile::sessile_drop};
use echo_fluid::dispersed::instability::{most_unstable_mode, plateau_rayleigh_growth_rate};
use echo_fluid::dispersed::terminal_velocity::{BubbleInterface, bubble_terminal_velocity};
use echo_hydro::glacier::iceberg::floating_draft;
use echo_hydro::shallow_water::{
    BoundaryCondition, Grid, ManningRoughness, ShallowWaterConfig, solver::ShallowWater2D,
};
use echo_hydro::waves::dispersion::{FluidProperties, WaterDepth, angular_frequency};
use echo_hydro::waves::field::SeaState;
use echo_hydro::waves::spectrum::{CosPowerSpread, JonswapSpectrum};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_optmat::dispersion::Glass;
use echo_optmat::ocean::water_body::WaterBody;
use echo_optmat::wave_optics::bessel::j0;
use rayon::prelude::*;

use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{clear, coat, matte};
use crate::{Cx, Group, Parts, Phenomenon, input, library, rgb};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

fn gravity(cx: &Cx) -> Result<f64, String> {
    cx.si("env.planet.surface_gravity")
}

/// Water in air.
fn water(cx: &Cx) -> Result<Liquid, String> {
    Ok(Liquid::new(
        Quantity::new(cx.si("fluid.existing_s05_b.surface_tension")?),
        Density::new(cx.si("fluid.existing_s05_b.water_density")?),
        Acceleration::new(gravity(cx)?),
    ))
}

/// Share of the light that deep water sends back, `0.33 b_b / (a + b_b)` (Morel & Prieur 1977), for a
/// concentration of chlorophyll in mg/m³: pure water with the absorption and scattering that Morel
/// (1988) found to go with plankton (coefficients unverified).
///
/// Terms: PH-08-022, PH-08-010
fn deep_water(chlorophyll: f64) -> Result<echo_core::spectral::Spectrum, String> {
    let c = chlorophyll.max(1e-3);
    for nm in [360.0, 830.0] {
        WaterBody::pure_water(Length::new(nm * 1e-9), 20.0).map_err(text)?;
    }
    Ok(rgb::sampled(|l| {
        let Ok(w) = WaterBody::pure_water(l, 20.0) else {
            return 0.0;
        };
        let nm = l.value() * 1e9;
        let plankton = (-0.5 * ((nm - 440.0) / 40.0).powi(2)).exp()
            + 0.45 * (-0.5 * ((nm - 675.0) / 12.0).powi(2)).exp();
        let a =
            w.c() - w.b() + 0.06 * c.powf(0.65) * (plankton + 0.2 * (-(nm - 440.0) / 70.0).exp());
        let back = 0.5 * w.b() + 0.3 * c.powf(0.62) * 0.01 * 550.0 / nm;
        0.33 * back / (a + back)
    }))
}

/// Sea state for a wind (m/s) over a stretch of water (km): JONSWAP, Hasselmann et al. (1973).
fn sea_state(
    cx: &Cx,
    wind: f64,
    fetch: f64,
    seed: u64,
    finest: f64,
) -> Result<(SeaState, f64), String> {
    let g = gravity(cx)?;
    let far = fetch * 1e3;
    // Not below the peak of the fully grown sea of Pierson and Moskowitz.
    let peak = (22.0 * (g * g / (wind * far)).cbrt()).max(0.855 * g / wind);
    let alpha = 0.076 * (wind * wind / (far * g)).powf(0.22);
    let one = echo_core::units::Dimensionless::new;
    let spectrum = JonswapSpectrum::new(
        Frequency::new(peak),
        Acceleration::new(g),
        one(alpha),
        one(3.3),
        one(0.07),
        one(0.09),
    )
    .map_err(text)?;
    let spread = CosPowerSpread::new(6.0, 0.0).map_err(text)?;
    let highest = (2.0 * PI * g / finest).sqrt().clamp(1.5 * peak, 8.0 * peak);
    let state = SeaState::from_spectrum(
        &spectrum,
        &spread,
        &FluidProperties {
            gravity: Acceleration::new(g),
            density: Density::new(1025.0),
            surface_tension: Quantity::new(0.074),
        },
        WaterDepth::Infinite,
        (Frequency::new(0.5 * peak), Frequency::new(highest)),
        (40, 14),
        seed,
    )
    .map_err(text)?;
    Ok((state, spectrum.significant_wave_height().value()))
}

/// Reflectance of dense foam: about 0.55 in the visible (Koepke 1984; as commonly quoted, unverified).
const FOAM: [f64; 3] = [0.54, 0.55, 0.55];

/// Life of the foam that a breaking crest leaves (s): e-folding time of whitecaps, 3.85 s in salt water
/// (Monahan & Zietlow 1969; as commonly quoted, unverified).
const FOAM_LIFE: f64 = 3.85;

/// Foam on each of `m × m` pieces of still water over `|x|, |z| ≤ half`, 0 to 1. A crest breaks where the
/// waves press the surface together most. The foam stays on the water, which moves in circles, while the
/// crest runs on, and fades. The limit of breaking is chosen so that foam covers the share `cover`.
fn foam_left(waves: &[[f64; 6]], half: f64, m: usize, cover: f64) -> Vec<f64> {
    if cover <= 0.0 {
        return vec![0.0; m * m];
    }
    // Long waves carry the crests that break; the finest ones only cost time.
    let (moments, step) = (9, 0.9);
    let pressed: Vec<[f32; 9]> = (0..m * m)
        .into_par_iter()
        .map(|i| {
            let at = |j: usize| half * (2.0 * (j as f64 + 0.5) / m as f64 - 1.0);
            let (x, z) = (at(i % m), at(i / m));
            let mut sums = [[0.0f64; 3]; 9];
            for [kx, kz, phase, a, k, w] in waves {
                // Turn by the wave's own angle from one moment to the one before.
                let (mut sin, mut cos) = (kx * x + kz * z + phase).sin_cos();
                let (ds, dc) = (w * step).sin_cos();
                for t in &mut sums {
                    let c = a * cos / k;
                    t[0] += c * kx * kx;
                    t[1] += c * kz * kz;
                    t[2] += c * kx * kz;
                    (sin, cos) = (sin * dc + cos * ds, cos * dc - sin * ds);
                }
            }
            sums.map(|[xx, zz, xz]| ((1.0 - xx) * (1.0 - zz) - xz * xz) as f32)
        })
        .collect();
    let fade: Vec<f64> = (0..moments)
        .map(|j| (-(f64::from(j) * step) / FOAM_LIFE).exp())
        .collect();
    let foam = |limit: f64| -> Vec<f64> {
        pressed
            .par_iter()
            .map(|p| {
                p.iter()
                    .zip(&fade)
                    .map(|(&p, f)| ((limit - f64::from(p)) / 0.08).clamp(0.0, 1.0) * f)
                    .fold(0.0, f64::max)
            })
            .collect()
    };
    let (mut lo, mut hi) = (-1.0, 1.5);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if foam(mid).iter().sum::<f64>() > cover * (m * m) as f64 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    foam(lo)
}

/// Surface of a sea as a mesh with `n` cells over the width `2 half`, and the foam on it as another.
fn sea_mesh(state: &SeaState, half: f64, n: usize, time: f64, foam: f64) -> (Surf, Surf, f64) {
    let waves: Vec<[f64; 6]> = state
        .components()
        .iter()
        .map(|c| {
            let (s, cs) = c.direction.sin_cos();
            let k = c.wavenumber.value();
            let w = c.frequency.value();
            [k * cs, k * s, c.phase - w * time, c.amplitude.value(), k, w]
        })
        .collect();
    let flat = Surf::heights((half, half), (n, n), |_, _| 0.0);
    let mut s = flat.clone();
    // Particles of the surface move in circles: sharp crests and flat troughs.
    s.v.par_iter_mut().for_each(|p| {
        let q = *p;
        for [kx, kz, phase, a, k, _] in &waves {
            let (sin, cos) = (kx * q.x + kz * q.z + phase).sin_cos();
            p.y += a * cos;
            p.x -= a * sin * kx / k;
            p.z -= a * sin * kz / k;
        }
    });
    let slope: f64 = waves.iter().map(|w| 0.5 * (w[3] * w[4]).powi(2)).sum();
    let m = (n / 2).max(1);
    let left = foam_left(&waves, half, m, foam);
    // Foam at a point of still water, between the pieces.
    let at = |q: V| {
        let g = |x: f64| ((x / half + 1.0) * 0.5 * m as f64 - 0.5).clamp(0.0, (m - 1) as f64);
        let (x, z) = (g(q.x), g(q.z));
        let (i, j) = (x as usize, z as usize);
        let (f, e) = (x - i as f64, z - j as f64);
        let (i1, j1) = ((i + 1).min(m - 1), (j + 1).min(m - 1));
        (left[j * m + i] * (1.0 - f) + left[j * m + i1] * f) * (1.0 - e)
            + (left[j1 * m + i] * (1.0 - f) + left[j1 * m + i1] * f) * e
    };
    // Old foam is a lace of threads around holes: it covers the share that is left. The pattern of the
    // holes is random.
    let cell = 2.0 * half / n as f64;
    let size = (2.0 * cell).max(0.35);
    let white = |q: V| {
        let c = at(q);
        if c < 0.06 {
            return false;
        }
        let web = |k: f64, d: f64| noise(7, v(q.x + d, 0.0, q.z - d) * (k / size), 2).abs();
        let threads = (web(1.0, 0.0) + 0.6 * web(2.7, 31.0)).min(1.0);
        threads < c.powf(0.8) * 0.9
    };
    let fine = 4usize;
    let (mut sea, mut crest) = (
        Surf {
            v: s.v.clone(),
            t: Vec::new(),
        },
        Surf::default(),
    );
    for t in &s.t {
        let [a, b, c] = t.map(|i| flat.v[i as usize]);
        if [a, b, c].iter().all(|q| at(*q) < 0.06) {
            sea.t.push(*t);
            continue;
        }
        let [pa, pb, pc] = t.map(|i| s.v[i as usize]);
        // Pieces of the triangle, on the same plane.
        let mix = |a: V, b: V, c: V, i: usize, j: usize| {
            a + (b - a) * (i as f64 / fine as f64) + (c - a) * (j as f64 / fine as f64)
        };
        let mut piece = |k: [(usize, usize); 3]| {
            let q = k
                .iter()
                .fold(V::zero(), |q, &(i, j)| q + mix(a, b, c, i, j) * (1.0 / 3.0));
            let to = if white(q) { &mut crest } else { &mut sea };
            let first = to.v.len() as u32;
            to.v.extend(k.map(|(i, j)| mix(pa, pb, pc, i, j)));
            to.t.push([first, first + 1, first + 2]);
        };
        for i in 0..fine {
            for j in 0..fine - i {
                piece([(i, j), (i + 1, j), (i, j + 1)]);
                if i + j + 2 <= fine {
                    piece([(i + 1, j), (i + 1, j + 1), (i, j + 1)]);
                }
            }
        }
    }
    (sea, crest, slope)
}

/// The sea around the square `|x|, |z| ≤ half` out to the horizon and beyond, on the round Earth. Its cells
/// grow with the distance; each wave fades out where the cells no longer show it.
fn far_sea(state: &SeaState, half: f64, time: f64, radius: f64) -> Surf {
    let waves: Vec<[f64; 6]> = state
        .components()
        .iter()
        .map(|c| {
            let (s, cs) = c.direction.sin_cos();
            let k = c.wavenumber.value();
            let w = c.frequency.value();
            [k * cs, k * s, c.phase - w * time, c.amplitude.value(), k, w]
        })
        .collect();
    let (inner, outer) = (120usize, 90usize);
    let cell = 2.0 * half / inner as f64;
    let reach = 4.0e4f64.max(4.0 * half);
    // Steps that grow evenly from the cell of the middle to the far end.
    let sum = |q: f64| cell * q * (q.powi(outer as i32) - 1.0) / (q - 1.0);
    let (mut lo, mut hi) = (1.0 + 1e-6, 2.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if sum(mid) < reach - half {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut line = vec![half];
    let mut step = cell;
    for _ in 0..outer {
        step *= lo;
        line.push(line[line.len() - 1] + step);
    }
    let line: Vec<f64> = line
        .iter()
        .rev()
        .map(|x| -x)
        .chain((1..inner).map(|i| cell * i as f64 - half))
        .chain(line.iter().copied())
        .collect();
    let n = line.len();
    let width = |i: usize| line[(i + 1).min(n - 1)] - line[i.saturating_sub(1)];
    let v: Vec<V> = (0..n * n)
        .into_par_iter()
        .map(|i| {
            let (a, b) = (i % n, i / n);
            let q = v(line[a], 0.0, line[b]);
            let coarse = 0.5 * width(a).max(width(b));
            let mut p = q;
            for [kx, kz, phase, a, k, _] in &waves {
                // Full above eight cells per wave, gone below four.
                let seen = (2.0 * PI / k / coarse / 4.0 - 1.0).clamp(0.0, 1.0);
                if seen > 0.0 {
                    let (sin, cos) = (kx * q.x + kz * q.z + phase).sin_cos();
                    p.y += seen * a * cos;
                    p.x -= seen * a * sin * kx / k;
                    p.z -= seen * a * sin * kz / k;
                }
            }
            p.y -= (q.x * q.x + q.z * q.z) / (2.0 * radius);
            p
        })
        .collect();
    let mut t = Vec::new();
    for b in 0..n - 1 {
        for a in 0..n - 1 {
            if (outer..outer + inner).contains(&a) && (outer..outer + inner).contains(&b) {
                continue;
            }
            let i = |a: usize, b: usize| (b * n + a) as u32;
            t.push([i(a, b), i(a, b + 1), i(a + 1, b + 1)]);
            t.push([i(a, b), i(a + 1, b + 1), i(a + 1, b)]);
        }
    }
    Surf { v, t }
}

/// Material of the sea: the waves finer than the mesh are its roughness.
fn sea_surface(cx: &Cx, wind: f64, resolved: f64) -> Result<Material, String> {
    // Cox and Munk (1954): variance of the slope 0.003 + 0.00512 U.
    let rest = (0.003 + 0.005_12 * wind - resolved).max(0.0005);
    coat(
        deep_water(cx.get("chlorophyll"))?,
        "water",
        Vec::new(),
        rest.sqrt(),
    )
}

/// Share of the sea under foam: Monahan and O'Muircheartaigh (1980).
fn whitecaps(wind: f64) -> f64 {
    (3.84e-6 * wind.powf(3.41)).min(0.5)
}

fn sea(cx: &Cx) -> Result<Parts, String> {
    let wind = cx.of_air("wind", |a| a.wind[0].hypot(a.wind[1]))?.max(0.5);
    let half = 0.5 * cx.get("size");
    let n = 700;
    let cell = 2.0 * half / n as f64;
    let seed = cx.count("seed") as u64;
    let (state, _) = sea_state(cx, wind, cx.get("fetch"), seed, 4.0 * cell)?;
    let (sea, foam, slope) = sea_mesh(&state, half, n, cx.time, whitecaps(wind));
    let far = far_sea(&state, half, cx.time, cx.si("env.planet.mean_radius")?);
    let mut parts = vec![
        sea.with(sea_surface(cx, wind, slope)?)?,
        // Far away most waves are finer than the mesh.
        far.round(sea_surface(cx, wind, 0.2 * slope)?)?,
    ];
    if !foam.t.is_empty() {
        parts.push(foam.with(matte(FOAM))?);
    }
    Ok(parts.into())
}

fn pond(cx: &Cx) -> Result<Parts, String> {
    let half = 0.5 * cx.get("size");
    let (deep, wide) = (cx.get("drop") * 1e-3, 1.5 * cx.get("drop") * 1e-3);
    let count = cx.count("count").max(1);
    let l = water(cx)?;
    let fluid = FluidProperties {
        gravity: l.gravity,
        density: l.density,
        surface_tension: Quantity::new(l.surface_tension.value()),
    };
    let nu = 1.0e-6;
    // Linear waves from a hollow `−d e^(−r²/2w²)`: `η = −d w² ∫ e^(−k²w²/2) J0(kr) cos(ωt) k dk`, each
    // wave losing height to viscosity as `e^(−2νk²t)`.
    let steps = 900;
    let top = 6.0 / wide;
    let dk = top / f64::from(steps);
    let modes: Vec<[f64; 3]> = (0..steps)
        .map(|i| {
            let k = (f64::from(i) + 0.5) * dk;
            let w = angular_frequency(
                Quantity::new(k),
                &fluid,
                WaterDepth::Finite(Length::new(0.3)),
            );
            [k, w.value(), (-0.5 * (k * wide).powi(2)).exp() * k * dk]
        })
        .collect();
    let rng = Rng::new(cx.count("seed") as u64, 0x90_4D);
    let drops: Vec<(f64, f64, f64)> = (0..count as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k) - 0.5;
            if i == 0 {
                (0.0, 0.0, cx.time)
            } else {
                (1.8 * half * u(0), 1.8 * half * u(1), cx.time + 0.6 * u(2))
            }
        })
        .filter(|d| d.2 > 0.0)
        .collect();
    // `J0` on a table: its integral is slow.
    let fine = 0.02;
    let bessel: Vec<f64> = (0..(top * 3.0 * half / fine) as usize + 3)
        .into_par_iter()
        .map(|i| j0(i as f64 * fine))
        .collect();
    let j0 = |x: f64| {
        let i = (x / fine) as usize;
        bessel[i] + (bessel[i + 1] - bessel[i]) * (x / fine - i as f64)
    };
    let samples = 1200;
    let dr = 3.0 * half / f64::from(samples);
    let rings: Vec<Vec<f64>> = drops
        .par_iter()
        .map(|&(_, _, t)| {
            (0..=samples)
                .map(|i| {
                    let r = f64::from(i) * dr;
                    let sum: f64 = modes
                        .iter()
                        .map(|[k, w, a]| {
                            a * j0(k * r) * (w * t).cos() * (-2.0 * nu * k * k * t).exp()
                        })
                        .sum();
                    -deep * wide * wide * sum
                })
                .collect()
        })
        .collect();
    let n = 500;
    let mut s = Surf::heights((half, half), (n, n), |_, _| 0.0);
    s.v.par_iter_mut().for_each(|p| {
        for (d, ring) in drops.iter().zip(&rings) {
            let x = (p.x - d.0).hypot(p.z - d.1) / dr;
            let i = x as usize;
            if i + 1 < ring.len() {
                p.y += ring[i] + (ring[i + 1] - ring[i]) * (x - i as f64);
            }
        }
        p.y += deep;
    });
    let m = coat(deep_water(cx.get("chlorophyll"))?, "water", Vec::new(), 0.0)?;
    Ok(vec![s.with(m)?].into())
}

/// Water over a bed as a closed body: the free surface, a bottom just under the bed, and the sides.
fn pool(top: &Surf, bed: &Surf, n: (usize, usize), sink: f64) -> Surf {
    let mut s = top.clone();
    let under = s.v.len() as u32;
    s.v.extend(bed.v.iter().map(|p| *p - v(0.0, sink, 0.0)));
    s.t.extend(
        bed.t
            .iter()
            .map(|&[a, b, c]| [a + under, c + under, b + under]),
    );
    let row = n.0 as u32 + 1;
    let mut edge: Vec<u32> = (0..=n.0 as u32).collect();
    edge.extend((1..=n.1 as u32).map(|j| j * row + row - 1));
    edge.extend((0..n.0 as u32).rev().map(|i| n.1 as u32 * row + i));
    edge.extend((0..n.1 as u32).rev().map(|j| j * row));
    for e in edge.windows(2) {
        let (a, b) = (e[0], e[1]);
        s.t.push([a, a + under, b + under]);
        s.t.push([a, b + under, b]);
    }
    s
}

/// Cells of the tank along and across, their size (m), and the pillars (x, z).
pub(crate) const TANK: (usize, usize, f64) = (200, 100, 0.01);
const PILLARS: [(f64, f64); 3] = [(0.1, 0.0), (0.45, 0.24), (0.45, -0.24)];

/// Water in the tank when the gate opens. Row 0 is at the side of +z.
pub(crate) fn released(cx: &Cx) -> Result<ShallowWater2D, String> {
    let (nx, nz, h) = TANK;
    let (long, wide) = (nx as f64 * h, nz as f64 * h);
    let size = Length::new;
    let grid = Grid::new(nx, nz, size(h), size(h)).map_err(text)?;
    let r = 0.5 * cx.get("pillar");
    let place = |i: usize, j: usize| {
        (
            (i as f64 + 0.5) * h - 0.5 * long,
            0.5 * wide - (j as f64 + 0.5) * h,
        )
    };
    let in_pillar = |x: f64, z: f64| PILLARS.iter().any(|p| (x - p.0).hypot(z - p.1) < r);
    let cells = |f: &dyn Fn(f64, f64) -> f64| -> Vec<Length> {
        (0..nx * nz)
            .map(|q| {
                let (x, z) = place(q % nx, q / nx);
                size(f(x, z))
            })
            .collect()
    };
    let bed = cells(&|x, z| if in_pillar(x, z) { 1.0 } else { 0.0 });
    let mut config = ShallowWaterConfig::new(Acceleration::new(gravity(cx)?));
    config.manning = Some(ManningRoughness::new(0.010));
    config.boundaries.east = BoundaryCondition::Transmissive;
    config.dry_threshold = size(1e-5);
    let mut flow = ShallowWater2D::new(grid, &bed, config).map_err(text)?;
    let (full, gate, film) = (cx.get("depth"), -0.5, 1e-3 * cx.get("film"));
    let start = cells(&|x, z| match (x < gate, in_pillar(x, z)) {
        (true, _) => full,
        (_, true) => 0.0,
        _ => film,
    });
    flow.set_depth(&start).map_err(text)?;
    Ok(flow)
}

fn dam_break(cx: &Cx) -> Result<Parts, String> {
    let (nx, nz, h) = TANK;
    let (long, wide) = (nx as f64 * h, nz as f64 * h);
    let r = 0.5 * cx.get("pillar");
    let full = cx.get("depth");
    let place = |i: usize, j: usize| {
        (
            (i as f64 + 0.5) * h - 0.5 * long,
            0.5 * wide - (j as f64 + 0.5) * h,
        )
    };
    let in_pillar = |x: f64, z: f64| PILLARS.iter().any(|p| (x - p.0).hypot(z - p.1) < r);
    let mut flow = released(cx)?;
    flow.advance(Time::new(cx.time)).map_err(text)?;
    // Heights at the corners between the cells: means over the wet ones that touch it.
    let eta = |u: f64, w: f64| {
        let (a, b) = (u * nx as f64, w * nz as f64);
        let (mut sum, mut all) = (0.0, 0.0);
        for (di, dj) in [(-1, -1), (0, -1), (-1, 0), (0, 0)] {
            let (i, j) = (a.round() as i64 + di, b.round() as i64 + dj);
            if (0..nx as i64).contains(&i) && (0..nz as i64).contains(&j) {
                let (i, j) = (i as usize, j as usize);
                let (x, z) = place(i, j);
                if !in_pillar(x, z) {
                    sum += flow.depth_at(i, j).value();
                    all += 1.0;
                }
            }
        }
        if all > 0.0 { sum / all } else { 0.0 }
    };
    let floor = 0.02;
    let corner = |u: f64, w: f64, y: f64| v(long * (u - 0.5), y, wide * (0.5 - w));
    let top = Surf::grid(nx, nz, false, |u, w| {
        let d = eta(u, w);
        corner(u, w, floor + if d > 2e-4 { d } else { -2e-4 })
    });
    let bottom = Surf::grid(nx, nz, false, |u, w| corner(u, w, floor));
    let body = pool(&top, &bottom, (nx, nz), 4e-4);
    let mut base = Surf::cuboid(
        v(-0.5 * long - 0.03, 0.0, -0.5 * wide - 0.03),
        v(0.5 * long, floor, 0.5 * wide + 0.03),
    );
    let high = floor + 1.15 * full;
    for (lo, hi) in [
        (
            v(-0.5 * long - 0.03, floor, -0.5 * wide - 0.03),
            v(0.5 * long, high, -0.5 * wide),
        ),
        (
            v(-0.5 * long - 0.03, floor, -0.5 * wide),
            v(-0.5 * long, high, 0.5 * wide),
        ),
    ] {
        base.add(Surf::cuboid(lo, hi));
    }
    let mut posts = Surf::default();
    for (x, z) in PILLARS {
        let mut p = Surf::lathe(
            &[(0.0, 0.0), (r, 0.0), (r, 1.3 * full), (0.0, 1.3 * full)],
            48,
        );
        p.map(|q| q + v(x, floor, z));
        posts.add(p);
    }
    Ok(vec![
        body.with(clear("water")?)?,
        base.with(crate::stuff::concrete(51)?)?,
        posts.round(crate::stuff::glaze([0.6, 0.12, 0.06], 0.12, 52)?)?,
    ]
    .into())
}

/// Drop at rest on a flat solid, its foot a little under `y = 0`.
fn resting_drop(l: &Liquid, angle: f64, microlitres: f64) -> Result<(Surf, f64), String> {
    let shape = sessile_drop(
        l,
        Quantity::new(angle.to_radians()),
        Quantity::new(microlitres * 1e-9),
    )
    .map_err(text)?;
    let high = shape.height.value();
    let n = shape.profile.len();
    let every = (n / 48).max(1);
    let mut p: Vec<(f64, f64)> = shape
        .profile
        .iter()
        .enumerate()
        .filter(|(i, _)| i % every == 0 || i + 1 == n)
        .map(|(_, (r, z))| (r.value(), z.value() + high))
        .collect();
    p.reverse();
    let a = shape.contact_radius.value();
    let sink = 2e-3 * high;
    let mut outline = vec![(0.0, -sink), (a, -sink)];
    outline.extend(p);
    if let Some(tip) = outline.last_mut() {
        tip.0 = 0.0;
    }
    let widest = outline.iter().map(|p| p.0).fold(0.0, f64::max);
    Ok((Surf::lathe(&outline, 48), widest))
}

fn leaf_drops(cx: &Cx) -> Result<Parts, String> {
    let l = water(cx)?;
    let (angle, biggest) = (cx.get("angle"), cx.get("volume"));
    let rng = Rng::new(cx.count("seed") as u64, 0xD409);
    let half = 0.02;
    let (mut water, mut placed) = (Surf::default(), Vec::<(f64, f64, f64)>::new());
    for i in 0..900u32 {
        if placed.len() >= cx.count("count") {
            break;
        }
        let u = |k| rng.uniform_f64(i, 0, k);
        // Many small drops and a few large ones; the first is the largest.
        let volume = if i == 0 {
            biggest
        } else {
            biggest * (0.004f64).powf(u(0))
        };
        let (mut drop, r) = resting_drop(&l, angle, volume)?;
        let (x, z) = if i == 0 {
            (0.002, 0.002)
        } else {
            (1.7 * half * (u(1) - 0.5), 1.7 * half * (u(2) - 0.5))
        };
        // Drops that touch have run together.
        if placed
            .iter()
            .any(|p| (p.0 - x).hypot(p.1 - z) < 1.05 * (p.2 + r))
        {
            continue;
        }
        placed.push((x, z, r));
        drop.map(|p| p + v(x, 1e-3, z));
        water.add(drop);
    }
    let leaf = Surf::cuboid(v(-half, 0.0, -half), v(half, 1e-3, half));
    Ok(vec![
        water.with(clear("water")?)?,
        leaf.with(Material::lambertian(library::surface("leaf_maple")?))?,
    ]
    .into())
}

fn tap_stream(cx: &Cx) -> Result<Parts, String> {
    let l = water(cx)?;
    let g = l.gravity.value();
    let (r0, flow) = (0.5e-3 * cx.get("nozzle"), cx.get("flow") * 1e-6);
    let u0 = flow / (PI * r0 * r0);
    let high = cx.get("height");
    let speed = |s: f64| (u0 * u0 + 2.0 * g * s).sqrt();
    let radius = |s: f64| r0 * (u0 / speed(s)).sqrt();
    let clock = |s: f64| (speed(s) - u0) / g;
    // The wave that grows fastest at the mouth, carried and stretched by the fall. The growth follows the
    // thread as it gets thinner.
    let mode = most_unstable_mode(Length::new(r0), l.density, l.surface_tension).map_err(text)?;
    let beat = u0 * mode.wavenumber.value();
    let ds = high / 3000.0;
    let (mut s, mut grown) = (0.0, (cx.get("shake") * 1e-3).ln());
    let phase = |s: f64| beat * (cx.time - clock(s));
    let mut thread = Vec::new();
    while s < high && grown < -0.03 {
        let a = radius(s);
        let k = beat / speed(s);
        let rate = plateau_rayleigh_growth_rate(
            Quantity::new(k),
            Length::new(a),
            l.density,
            l.surface_tension,
        )
        .map_or(0.0, |r| r.value());
        grown += rate * ds / speed(s);
        thread.push((s, a * (1.0 + grown.exp() * phase(s).cos())));
        s += ds;
    }
    let broken = s < high;
    // The thread ends in the thinnest place next to the break.
    if broken
        && let Some(cut) = (thread.len() * 4 / 5..thread.len())
            .min_by(|&i, &j| thread[i].1.total_cmp(&thread[j].1))
    {
        thread.truncate(cut);
    }
    let end = thread.last().map_or(0.0, |p| p.0);
    let mut outline = vec![(0.0, high - end)];
    outline.extend(
        thread
            .iter()
            .rev()
            .step_by(3)
            .map(|&(s, a)| (a.max(1e-5), high - s)),
    );
    outline.push((r0, high));
    outline.push((0.0, high));
    let mut water = Surf::lathe(&outline, 40);
    if broken {
        // One drop per wave: the volume that passes in one beat.
        let ball = (3.0 * flow * 2.0 * PI / beat / (4.0 * PI)).cbrt();
        // Drops leave the break as they swing: the lowest shape of Rayleigh, 2 to 3 per cent damping
        // per swing is left out.
        let swing = (8.0 * l.surface_tension.value() / (l.density.value() * ball.powi(3))).sqrt();
        let first = (phase(end) / (2.0 * PI)).ceil();
        for n in 0..400 {
            let t = cx.time - (first - f64::from(n)) * 2.0 * PI / beat;
            let s = u0 * t + 0.5 * g * t * t;
            if s < end + 1.1 * ball {
                continue;
            }
            if s > high - 0.5 * ball {
                break;
            }
            let e = 0.25 * (swing * (t - clock(end))).cos();
            let mut drop = Surf::lathe(
                &(0..=24)
                    .map(|i| {
                        let (sin, cos) = (PI * (f64::from(i) / 24.0 - 0.5)).sin_cos();
                        let q = ball * (1.0 + e * 0.5 * (3.0 * sin * sin - 1.0));
                        (if i % 24 == 0 { 0.0 } else { q * cos }, q * sin)
                    })
                    .collect::<Vec<_>>(),
                32,
            );
            drop.map(|p| p + v(0.0, high - s, 0.0));
            water.add(drop);
        }
    }
    let spout = Surf::lathe(
        &[
            (0.0, high + 0.0005),
            (r0 + 0.0003, high + 0.0005),
            (r0 + 0.0003, high - 0.003),
            (r0 + 0.002, high - 0.003),
            (r0 + 0.002, high + 0.04),
            (0.0, high + 0.04),
        ],
        48,
    );
    Ok(vec![
        water.with(clear("water")?)?,
        spout.with(crate::surfaces::metal("Cr", 0.05)?)?,
    ]
    .into())
}

/// Air inside of water.
fn bubble_wall() -> Result<Material, String> {
    let air = Glass::from_function("air", [0.3, 0.9], |_| 1.000_27);
    Ok(Material::surface(SpectralSurface::Dielectric {
        glass: air,
        alpha: 0.0,
        exterior: Some(library::clear("water")?),
        scattering: Scattering::Single,
    }))
}

fn soda(cx: &Cx) -> Result<Parts, String> {
    let l = water(cx)?;
    let (r, high, wall) = (0.03, 0.12, 0.002);
    let fill = 0.1;
    let air = Density::new(1.8);
    let rise = |a: f64| -> Result<f64, String> {
        Ok(bubble_terminal_velocity(
            Length::new(a),
            l.density,
            air,
            l.gravity,
            Quantity::new(1.0e-3),
            Quantity::new(1.8e-5),
            BubbleInterface::Contaminated,
        )
        .map_err(text)?
        .value())
    };
    let glass = Surf::lathe(
        &[
            (0.0, 0.0),
            (r + wall, 0.0),
            (r + wall, high),
            (r + 0.5 * wall, high + 0.0008),
            (r, high),
            (r, 0.006),
            (0.0, 0.006),
        ],
        96,
    );
    // The water ends a hair inside of the glass, with a thin layer of air between them.
    let gap = 2e-5;
    let drink = Surf::lathe(
        &[
            (0.0, 0.006 + gap),
            (r - gap, 0.006 + gap),
            (r - gap, fill + 0.0015),
            (r - 0.001, fill + 0.0006),
            (r - 0.003, fill),
            (0.0, fill),
        ],
        96,
    );
    // Trains of bubbles from specks on the wall and the bottom. A bubble leaves with a radius of about
    // 0.1 mm and takes up gas on its way: `dr/dt` is nearly even (Liger-Belair 2002: 0.1 to 0.5 mm/s).
    let growth = cx.get("fizz") * 1e-3;
    let rng = Rng::new(cx.count("seed") as u64, 0x50DA);
    let mut parts = vec![glass.with(clear("N-BK7")?)?, drink.with(clear("water")?)?];
    let m = bubble_wall()?;
    for i in 0..cx.count("trains") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (sin, cos) = (2.0 * PI * u(0)).sin_cos();
        let at_wall = u(1) < 0.4;
        let q = if at_wall {
            r - 0.001
        } else {
            0.9 * r * u(2).sqrt()
        };
        let start = if at_wall { 0.01 + 0.06 * u(3) } else { 0.0066 };
        let every = 0.03 + 0.12 * u(4);
        // One path for all bubbles of the train: height and radius against time.
        let (mut t, mut y, mut a) = (0.0, start, 1.0e-4);
        let mut path = vec![(t, y, a)];
        while y + a < fill - 2e-4 {
            let dt = 2e-3;
            y += rise(a)? * dt;
            a += growth * dt;
            t += dt;
            path.push((t, y, a));
        }
        let shift = (cx.time / every + u(5)).fract() * every;
        let mut age = shift;
        while age < t {
            let k = ((age / 2e-3) as usize).min(path.len() - 1);
            let (_, y, a) = path[k];
            let ball = Shape::Sphere(Sphere::new(v(q * cos, y, q * sin), a));
            parts.push(Primitive::new(ball, m.clone()));
            age += every;
        }
    }
    Ok(Parts {
        primitives: parts,
        obstacles: vec![echo_atmos::air::Obstacle::Can(
            [0.0; 3],
            [0.0, high, 0.0],
            r + wall,
        )],
        ..Parts::default()
    })
}

fn iceberg(cx: &Cx) -> Result<Parts, String> {
    let (tall, beam) = (cx.get("height"), cx.get("beam"));
    let seed = cx.count("seed") as u64;
    let draft = floating_draft(
        Length::new(tall),
        cx.param("hydro.s10b.iceberg_ice_density")?,
        cx.param("hydro.s10b.iceberg_water_density")?,
    )
    .map_err(text)?
    .value();
    // Broken block: a rounded box cut by flat faces. The mean draft holds for blocks with even sides.
    let faces: Vec<(V, f64)> = {
        let rng = Rng::new(seed, 0x1CE);
        (0..26u32)
            .map(|i| {
                let u = |k| 2.0 * rng.uniform_f64(i, 0, k) - 1.0;
                (v(u(0), 0.7 * u(1), u(2)).normalized(), 0.95 + 0.2 * u(3))
            })
            .collect()
    };
    let block = Surf::grid(240, 160, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (sb, cb) = (PI * (b - 0.5)).sin_cos();
        let d = v(cb * c, sb, -cb * s);
        let cube =
            1.0 / (d.x.abs().powi(6) + d.y.abs().powi(6) + d.z.abs().powi(6)).powf(1.0 / 6.0);
        let cut = faces
            .iter()
            .map(|(n, far)| {
                let k = n.dot(d);
                if k > 1e-6 { far / k } else { f64::INFINITY }
            })
            .fold(cube, f64::min);
        let q = d * cut;
        let rough = 0.07 * noise(seed, q * 2.5, 6);
        let p = q * (1.0 + rough);
        v(
            0.5 * beam * p.x,
            0.5 * tall * p.y + 0.5 * tall - draft,
            0.42 * beam * p.z,
        )
    });
    let wind = cx.of_air("wind", |a| a.wind[0].hypot(a.wind[1]))?.max(0.5);
    let half = 4.0 * beam;
    let n = 420;
    let (state, _) = sea_state(cx, wind, 50.0, seed, 8.0 * half / n as f64)?;
    let (sea, foam, slope) = sea_mesh(&state, half, n, cx.time, whitecaps(wind));
    let snow = Material::lambertian(library::surface("snow_melting_mSnw01a")?);
    let far = far_sea(&state, half, cx.time, cx.si("env.planet.mean_radius")?);
    let mut parts = vec![
        block.with(snow)?,
        sea.with(sea_surface(cx, wind, slope)?)?,
        far.round(sea_surface(cx, wind, 0.2 * slope)?)?,
    ];
    if !foam.t.is_empty() {
        parts.push(foam.with(matte(FOAM))?);
    }
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
const PLANKTON: crate::Input = input(
    "chlorophyll",
    "植物プランクトン（クロロフィル）",
    "mg/m³",
    0.2,
    0.01,
    30.0,
);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "sea",
        label: "風が立てる海の波",
        group: Group::Water,
        terms: &["PH-10-008", "PH-05-037", "PH-08-078"],
        about: "風の強さと吹く距離から波のスペクトルを決めて重ね合わせる。砕けた波頭の泡は水に残り、4 秒ほどで薄れる。泡の面積は風で決まり、泡の穴の模様は乱数",
        inputs: &[
            input("wind", "風", "m/s", 8.0, 0.5, 25.0),
            input("fetch", "風が吹く距離", "km", 100.0, 1.0, 1000.0),
            input("size", "海面の一辺", "m", 200.0, 20.0, 2000.0),
            PLANKTON,
            SEED,
        ],
        duration: Some(20.0),
        view: View::new(
            [-85.0, 9.0, 40.0],
            [0.0, 0.0, -5.0],
            38.0,
            Light::Sky(35.0, 60.0),
        ),
        build: sea,
    },
    Phenomenon {
        id: "pond_ripples",
        label: "水面に落ちた滴の波紋",
        group: Group::Water,
        terms: &["PH-05-036", "PH-05-035", "PH-05-037"],
        about: "表面張力と重力の波の分散関係から波紋を求める。細かい波ほど速く先に進む",
        inputs: &[
            input("drop", "くぼみの深さ", "mm", 6.0, 0.5, 20.0),
            input("count", "滴の数", "1", 1.0, 1.0, 40.0),
            input("size", "水面の一辺", "m", 0.8, 0.1, 5.0),
            PLANKTON,
            SEED,
        ],
        duration: Some(1.6),
        view: View::new(
            [0.0, 0.17, 0.6],
            [0.0, 0.0, 0.05],
            34.0,
            Light::Sky(35.0, 300.0),
        ),
        build: pond,
    },
    Phenomenon {
        id: "dam_break",
        label: "柱の間を流れる水",
        group: Group::Water,
        terms: &["PH-05-068", "PH-05-001", "PH-10-029"],
        about: "せき止めた水を放す。浅い水の流れを二次元で解き、柱に当たって盛り上がる。しぶきは扱わない",
        inputs: &[
            input("depth", "はじめの水の深さ", "m", 0.2, 0.05, 0.5),
            input("film", "下流の水の深さ", "mm", 5.0, 0.0, 50.0),
            input("pillar", "柱の太さ", "m", 0.12, 0.04, 0.25),
        ],
        duration: Some(1.6),
        view: View::new(
            [0.8, 0.95, 1.6],
            [0.05, 0.05, 0.0],
            42.0,
            Light::Day(50.0, 60.0),
        ),
        build: dam_break,
    },
    Phenomenon {
        id: "leaf_drops",
        label: "葉の上の水滴",
        group: Group::Water,
        terms: &["PH-04-022", "PH-04-021", "PH-04-019"],
        about: "表面張力と重力の釣り合いで形が決まる。小さい滴は丸く、大きい滴はつぶれる",
        inputs: &[
            input("angle", "接触角（はじきやすさ）", "°", 115.0, 10.0, 170.0),
            input("volume", "一番大きい滴", "µL", 60.0, 1.0, 400.0),
            input("count", "滴の数", "1", 26.0, 1.0, 80.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.0, 0.022, 0.05],
            [0.0, 0.0025, 0.002],
            30.0,
            Light::Day(50.0, 210.0),
        ),
        build: leaf_drops,
    },
    Phenomenon {
        id: "tap_stream",
        label: "蛇口から落ちる水",
        group: Group::Water,
        terms: &["PH-05-060", "PH-05-040", "PH-05-041"],
        about: "落ちるほど細くなり、表面張力で波打って滴に分かれる。滴は縦横に震える",
        inputs: &[
            input("nozzle", "口の直径", "mm", 4.0, 1.0, 12.0),
            input("flow", "流量", "mL/s", 6.0, 1.0, 60.0),
            input("height", "落ちる高さ", "m", 0.25, 0.05, 1.0),
            input(
                "shake",
                "はじめの揺れ（半径の千分率）",
                "‰",
                10.0,
                0.01,
                100.0,
            ),
        ],
        duration: Some(0.5),
        view: View::new([0.0, 0.17, 0.42], [0.0, 0.16, 0.0], 17.0, Light::Overcast),
        build: tap_stream,
    },
    Phenomenon {
        id: "soda",
        label: "炭酸水の泡",
        group: Group::Water,
        terms: &["PH-05-082", "PH-05-044", "PH-11-063"],
        about: "壁の傷から泡が列になって出て、育ちながら速くなって昇る",
        inputs: &[
            input("trains", "泡の列の数", "1", 30.0, 0.0, 120.0),
            input("fizz", "泡の育つ速さ", "mm/s", 0.35, 0.0, 1.0),
            SEED,
        ],
        duration: Some(2.0),
        view: View::new([0.0, 0.10, 0.36], [0.0, 0.058, 0.0], 24.0, Light::Overcast),
        build: soda,
    },
    Phenomenon {
        id: "iceberg",
        label: "海に浮かぶ氷山",
        group: Group::Water,
        terms: &["PH-10-017", "PH-03-030", "PH-10-008"],
        about: "氷と海水の密度の比で沈む深さが決まり、約九割が水の下になる。氷の中の透けた青は扱わない",
        inputs: &[
            input(
                "height",
                "氷の厚さ（水の下も含む）",
                "m",
                150.0,
                10.0,
                400.0,
            ),
            input("beam", "幅", "m", 160.0, 10.0, 600.0),
            input("wind", "風", "m/s", 6.0, 0.5, 25.0),
            PLANKTON,
            SEED,
        ],
        duration: Some(20.0),
        view: View::new(
            [0.0, 26.0, 420.0],
            [0.0, 4.0, 0.0],
            26.0,
            Light::Sky(28.0, 60.0),
        ),
        build: iceberg,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The foam covers the share that the wind asks for.
    #[test]
    fn foam_covers_what_the_wind_asks_for() {
        let waves: Vec<[f64; 6]> = (0..30)
            .map(|i| {
                let k = 0.05 * 1.12f64.powi(i);
                let d = 0.6 * (f64::from(i) * 2.4).sin();
                let w = (9.81 * k).sqrt();
                [k * d.cos(), k * d.sin(), f64::from(i * i), 0.066 / k, k, w]
            })
            .collect();
        for cover in [0.005, 0.03] {
            let foam = foam_left(&waves, 100.0, 120, cover);
            let mean = foam.iter().sum::<f64>() / foam.len() as f64;
            assert!((mean / cover - 1.0).abs() < 0.05, "{mean} {cover}");
        }
        assert!(foam_left(&waves, 100.0, 20, 0.0).iter().all(|&f| f == 0.0));
    }
}
