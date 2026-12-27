//! Hot glass on a blowpipe: it glows by its own thickness, and its viscosity lets it droop.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::Temperature;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::{ScalarField, ToLocal, VolumeEmission};
use echo_light::integrator::{Material, Primitive};
use echo_thermo::transitions::glass::vft_viscosity;

use crate::fields::{cloud, tabulate};
use crate::metals::{grimy, sooty_bricks};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{clear, glow, matte};
use crate::{Cx, Parts, flat, phases, rgb, stuff};

const DENSITY: f64 = 2450.0;
/// Radius of the pipe (m) and the length of it that the glass holds.
const PIPE: f64 = 0.0115;
const HELD: f64 = 0.036;

/// Viscosity (Pa s) of soda-lime glass at `kelvin`: `log₁₀ η = −2.626 + 4239 / (T − 265.7 °C)`, the curve of
/// the reference glass NIST SRM 710 (constants quoted from memory, unverified).
pub(super) fn viscosity(kelvin: f64) -> f64 {
    vft_viscosity(
        -2.626,
        Temperature::new(4239.0),
        Temperature::new(538.85),
        Temperature::new(kelvin.max(700.0)),
    )
    .map_or(f64::INFINITY, |e| e.value())
}

/// Temperature (K) of a wall `thick` metres thick that left the fire at `start` K, after `seconds`: it
/// radiates like a body of the emissivity 0.9 and gives some heat to the air, on the outside only (heat
/// capacity 1250 J kg⁻¹ K⁻¹ and 12 W m⁻² K⁻¹ of the air, unverified).
pub(super) fn cooled(sigma: f64, start: f64, thick: f64, seconds: f64) -> f64 {
    let (n, air) = (200, 300.0);
    let dt = seconds / f64::from(n);
    (0..n).fold(start, |t, _| {
        let loss = |t: f64| {
            (0.9 * sigma * (t.powi(4) - f64::powi(air, 4)) + 12.0 * (t - air))
                / (DENSITY * 1250.0 * thick)
        };
        let half = t - 0.5 * dt * loss(t);
        t - dt * loss(half)
    })
}

/// Rate (rad/s) at which a glass tube of the length `long` and the radii `outer` and `inner` bends under
/// the moment `moment` (N m): a beam with the viscosity `3 η` in place of Young's modulus (Trouton).
pub(super) fn droop(eta: f64, moment: f64, long: f64, outer: f64, inner: f64) -> f64 {
    let i = 0.25 * PI * (outer.powi(4) - inner.powi(4));
    moment * long / (3.0 * eta * i)
}

/// Half section of the bulb, `(radius, distance from the end of the pipe)`, for its greatest radius `r`
/// and the wall `wall` in its middle: outside and inside.
fn section(r: f64, wall: f64) -> [Vec<(f64, f64)>; 2] {
    // Shape after photographs of a gather that was blown and pulled a little.
    const KNOTS: [(f64, f64); 12] = [
        (0.40, -0.12),
        (0.38, 0.0),
        (0.37, 0.10),
        (0.45, 0.28),
        (0.68, 0.62),
        (0.88, 1.04),
        (0.99, 1.50),
        (0.98, 1.92),
        (0.83, 2.28),
        (0.55, 2.50),
        (0.25, 2.59),
        (0.0, 2.61),
    ];
    let n = 90;
    let at = |k: usize| {
        let t = k as f64 / n as f64 * (KNOTS.len() - 2) as f64;
        let i = (t as usize).min(KNOTS.len() - 3) + 1;
        let f = t - (i - 1) as f64;
        // The curve goes on as its mirror image beyond the axis.
        let knot = |j: usize| {
            KNOTS
                .get(j)
                .copied()
                .unwrap_or((-KNOTS[KNOTS.len() - 2].0, KNOTS[KNOTS.len() - 2].1))
        };
        let (a, b, c, d) = (knot(i - 1), knot(i), knot(i + 1), knot(i + 2));
        let mix = |a: f64, b: f64, c: f64, d: f64| {
            0.5 * (2.0 * b
                + (c - a) * f
                + (2.0 * a - 5.0 * b + 4.0 * c - d) * f * f
                + (3.0 * b - a - 3.0 * c + d) * f * f * f)
        };
        (
            r * mix(a.0, b.0, c.0, d.0).max(0.0),
            r * mix(a.1, b.1, c.1, d.1),
        )
    };
    let mut outside: Vec<(f64, f64)> = (0..=n).map(at).collect();
    outside[n].0 = 0.0;
    let inside = (0..=n)
        .map(|k| {
            let (p, q) = (outside[k.saturating_sub(1)], outside[(k + 1).min(n)]);
            let (dr, ds) = (q.0 - p.0, q.1 - p.1);
            let l = dr.hypot(ds).max(1e-12);
            let u = k as f64 / n as f64;
            // Thicker at the neck and at the tip, where the glass was gathered.
            let w = wall
                * (1.0
                    + 0.9 * (1.0 - u / 0.3).max(0.0)
                    + 1.3 * ((u - 0.62) / 0.38).max(0.0).powi(2));
            let (a, b) = outside[k];
            if k == n {
                return (0.0, b - w);
            }
            ((a - w * ds / l).max(0.0), (b + w * dr / l).max(0.0016))
        })
        .collect();
    [outside, inside]
}

/// Volume inside the curve, m³.
fn content(c: &[(f64, f64)]) -> f64 {
    c.windows(2)
        .map(|w| {
            let (a, b) = (w[0], w[1]);
            PI / 3.0 * (a.0 * a.0 + a.0 * b.0 + b.0 * b.0) * (b.1 - a.1)
        })
        .sum()
}

/// Greatest radius and wall (m) of a bulb of `glass` m³ of glass round `air` m³ of breath.
pub(super) fn blow(glass: f64, air: f64) -> (f64, f64) {
    let solve = |f: &dyn Fn(f64) -> bool, mut lo: f64, mut hi: f64| {
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if f(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let radius = |wall: f64| solve(&|r| content(&section(r, wall)[1]) > air, 0.012, 0.2);
    let wall = solve(
        &|w| {
            let [o, i] = section(radius(w), w);
            content(&o) - content(&i) > glass
        },
        2e-4,
        0.012,
    );
    (radius(wall), wall)
}

/// Distance (m) from the closed line `c`, negative inside.
fn outside_of(c: &[(f64, f64)], r: f64, s: f64) -> f64 {
    let (mut near, mut inside) = (f64::MAX, false);
    for k in 0..c.len() {
        let (a, b) = (c[k], c[(k + 1) % c.len()]);
        let (x, y) = (b.0 - a.0, b.1 - a.1);
        let (p, q) = (r - a.0, s - a.1);
        let t = ((p * x + q * y) / (x * x + y * y).max(1e-18)).clamp(0.0, 1.0);
        near = near.min((p - t * x).hypot(q - t * y));
        if (a.1 > s) != (b.1 > s) && r < a.0 + x * (s - a.1) / y {
            inside = !inside;
        }
    }
    if inside { -near } else { near }
}

pub(super) fn blown_glass(cx: &Cx) -> Result<Parts, String> {
    let sigma = cx.si("const.sigma_SB")?;
    let g = cx.si("env.planet.surface_gravity")?;
    let start = cx.get("hot") + 273.15;
    let seconds = cx.get("seconds") + cx.time;
    let glass = 1e-3 * cx.get("glass") / DENSITY;
    let (r, wall) = blow(glass, 1e-6 * cx.get("air"));
    let [outside, inside] = section(r, wall);
    let long = outside[outside.len() - 1].1;
    // Course of the temperature along the piece. The cold pipe draws heat out of the neck (its reach and
    // depth are after photographs, unverified).
    let n = 64;
    let step = (long + HELD) / f64::from(n);
    let course: Vec<f64> = (0..=n)
        .map(|k| {
            let s = f64::from(k) * step - HELD;
            let i = outside
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1.1 - s).abs().total_cmp(&(b.1.1 - s).abs()))
                .map_or(0, |a| a.0);
            let w = (outside[i].0 - inside[i].0)
                .hypot(outside[i].1 - inside[i].1)
                .max(0.5 * wall);
            let t = cooled(sigma, start, w, seconds);
            t - 0.42 * (t - 300.0) * (-(s + 0.4 * HELD).max(0.0) / 0.028).exp()
        })
        .collect();
    let kelvin = |s: f64| {
        let x = ((s + HELD) / step).clamp(0.0, f64::from(n) - 1e-6);
        let (i, f) = (x as usize, x.fract());
        course[i] * (1.0 - f) + course[i + 1] * f
    };
    // While the pipe is not turned, the neck bends under the weight of the bulb.
    let neck = 0.030;
    let eta = viscosity(kelvin(0.5 * neck));
    let moment = glass * DENSITY * g * 1.45 * r;
    let sag =
        (droop(eta, moment, neck, 0.38 * r, 0.38 * r - 1.7 * wall) * cx.get("still")).min(0.7);
    let bend = |s: f64| {
        let t = (s / neck).clamp(0.0, 1.0);
        sag * t * t * (3.0 - 2.0 * t)
    };
    // The piece: `y` along the pipe towards the tip, `x` down when it is turned into place.
    let pivot = 0.5 * neck;
    let bent = |p: V| {
        let (sin, cos) = bend(p.y).sin_cos();
        let q = p.y - pivot;
        v(p.x * cos + q * sin, pivot + q * cos - p.x * sin, p.z)
    };
    let straight = |p: V| {
        // Undone with the angle of the place that it finds, twice.
        let mut q = p;
        for _ in 0..3 {
            let (sin, cos) = bend(q.y).sin_cos();
            let (x, y) = (p.x, p.y - pivot);
            q = v(x * cos - y * sin, pivot + y * cos + x * sin, p.z);
        }
        q
    };
    let mut line = vec![(PIPE + 0.0008, -HELD), (PIPE + 0.0026, -HELD + 0.002)];
    line.push((PIPE + 0.0040, -0.5 * HELD));
    line.extend(outside.iter().copied().filter(|p| p.1 > -0.3 * HELD));
    line.extend(inside.iter().rev().copied());
    line.extend([(0.0042, 0.0014), (0.0042, 0.0002), (PIPE + 0.0001, 0.0002)]);
    line.push((PIPE + 0.0001, -HELD));
    let axis = v(0.93, 0.10, -0.30).normalized();
    let down = (v(0.0, -1.0, 0.0) + axis * axis.y).normalized();
    let side = down.cross(axis);
    let turn = Mat3::from_rows([
        [down.x, axis.x, side.x],
        [down.y, axis.y, side.y],
        [down.z, axis.z, side.z],
    ]);
    let end = v(-0.045, 1.0, 0.0);
    let world = |p: V| turn.mul_vec(p) + end;
    // The breath and the tools left the outline not quite round.
    let uneven = |p: V| {
        let k = (p.y / 0.03).clamp(0.0, 1.0);
        let q = p * (1.0 / r);
        1.0 + k * (0.020 * noise(5501, q * 0.9, 2) + 0.0035 * noise(5502, q * 4.0, 2))
    };
    let mut loop_line = line.clone();
    loop_line.push(line[0]);
    let mut body = Surf::lathe(&loop_line, 180);
    body.map(|p| {
        let k = uneven(p);
        world(bent(v(p.x * k, p.y, p.z * k)))
    });
    // The glow comes from all of the glass, `σ_a B(T)` along the way through it (Kirchhoff).
    let (lo, hi) = (
        v(-1.35 * r, -HELD - 0.004, -1.2 * r),
        v(1.35 * r + 0.8 * sag * long, long + 0.012, 1.2 * r),
    );
    let cells = 150;
    let h = (hi.y - lo.y).max(hi.x - lo.x) / (cells - 1) as f64;
    let local = |p: V| {
        let q = straight(p);
        let k = uneven(q);
        (q.x.hypot(q.z) / k, q.y)
    };
    let density = tabulate(lo, hi, cells, |p| {
        let (r, s) = local(p);
        (0.5 - outside_of(&line, r, s) / h).clamp(0.0, 1.0)
    })?;
    let heat = tabulate(lo, hi, cells, |p| kelvin(local(p).1))?;
    let back = turn.transpose();
    let map = ToLocal {
        linear: back,
        translation: back.mul_vec(end) * -1.0,
    };
    let shine = cloud(density, flat(cx.get("dark")), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Thermal(Arc::new(heat), cx.planck()?))
        .placed(&map);
    let mut parts = vec![body.round(clear("N-BK7")?)?];

    // Pipe of steel, hot only where it holds the glass.
    let bore = 0.0040;
    let mut pipe = Surf::lathe(
        &[
            (PIPE, -1.3),
            (PIPE, -0.9),
            (PIPE, -0.4),
            (PIPE, -0.15),
            (PIPE, -0.0005),
            (PIPE - 0.0005, 0.0),
            (bore, 0.0),
            (bore, -0.06),
            (0.0, -0.06),
        ],
        64,
    );
    pipe.map(world);
    let warm = ScalarField::Axial {
        origin: world(v(0.0, -0.20, 0.0)),
        axis,
        step: 0.01,
        values: (0..=21)
            .map(|k| {
                let s = 0.01 * f64::from(k) - 0.20;
                300.0 + (kelvin(0.0) - 340.0) * ((s + 0.004).min(0.0) / 0.035).exp()
            })
            .collect(),
    };
    let steel = |seed| {
        grimy(
            &[
                [0.035, 0.030, 0.028],
                [0.095, 0.085, 0.078],
                [0.24, 0.22, 0.20],
            ],
            0.03,
            0.30,
            8e-5,
            seed,
        )
    };
    parts.push(pipe.round(steel(5510)?.with_thermal(glow(cx, warm)?))?);
    parts.extend(workshop(cx)?);
    Ok(Parts {
        primitives: parts,
        volumes: vec![shine],
        ..Parts::default()
    })
}

/// Glass workshop in dull daylight: the fire in its brick arch, a steel table with tools, chains.
fn workshop(cx: &Cx) -> Result<Vec<Primitive>, String> {
    let rng = Rng::new(5520, 0x0627);
    let mut out: Vec<Primitive> = Vec::new();
    // Furnace: a wall of bricks with an arched mouth.
    let (cx0, cy0, wide, z0) = (0.38, 0.86, 0.125, -1.55);
    let mouth = |a: f64| -> (f64, f64) {
        let (s, c) = a.sin_cos();
        if s >= 0.0 {
            (wide * c, wide * s)
        } else {
            let k = (wide / c.abs().max(1e-9)).min(0.085 / -s);
            (k * c, k * s)
        }
    };
    let (left, right, low, high) = (-0.30, 0.95, -0.95, 0.75);
    let mut bricks = Surf::grid(360, 1, true, |a, b| {
        let t = 2.0 * PI * a;
        let (s, c) = t.sin_cos();
        let (x, y) = mouth(t);
        let kx = if c > 0.0 {
            right / c
        } else {
            left / c.min(-1e-9)
        };
        let ky = if s > 0.0 {
            high / s
        } else {
            low / s.min(-1e-9)
        };
        let k = kx.abs().min(ky.abs());
        v(cx0 + x + (k * c - x) * b, cy0 + y + (k * s - y) * b, z0)
    });
    bricks.t.iter_mut().for_each(|t| t.swap(1, 2));
    bricks.add(Surf::cuboid(
        v(cx0 + left, 0.0, z0 - 0.9),
        v(cx0 + left + 0.02, cy0 + high, z0),
    ));
    out.push(bricks.with(sooty_bricks(5521)?)?);
    // Lintel and sill of iron, and the lining that glows.
    let fire = cx.get("furnace") + 273.15;
    let mut lining = Surf::grid(120, 8, true, |a, b| {
        let (x, y) = mouth(2.0 * PI * a);
        v(cx0 + x, cy0 + y, z0 - 0.45 * b)
    });
    let mut twin = lining.clone();
    twin.t.iter_mut().for_each(|t| t.swap(1, 2));
    lining.add(twin);
    lining.add(Surf::cuboid(
        v(cx0 - 0.3, cy0 - 0.3, z0 - 0.50),
        v(cx0 + 0.3, cy0 + 0.3, z0 - 0.45),
    ));
    let clay = matte([0.35, 0.30, 0.25]);
    let deep = ScalarField::Axial {
        origin: v(0.0, 0.0, z0),
        axis: v(0.0, 0.0, -1.0),
        step: 0.05,
        values: (0..=10)
            .map(|k| fire - 330.0 * (-f64::from(k) * 0.05 / 0.07).exp())
            .collect(),
    };
    out.push(lining.with(clay.with_thermal(glow(cx, deep)?))?);
    let mut iron = Surf::block(
        v(cx0 - 0.20, cy0 - 0.115, z0 - 0.01),
        v(cx0 + 0.20, cy0 - 0.083, z0 + 0.10),
        0.004,
    );
    // The iron arch round the mouth.
    let rim: Vec<V> = (0..=40)
        .map(|k| {
            let (s, c) = (PI * f64::from(k) / 40.0).sin_cos();
            v(
                cx0 + (wide + 0.022) * c,
                cy0 + (wide + 0.022) * s,
                z0 + 0.005,
            )
        })
        .collect();
    iron.add(Surf::tube(&rim, 10, |_| 0.013));

    // Room.
    let dirt = |k: f64, size: f64, seed: u32| {
        grimy(
            &[
                [0.020 * k, 0.018 * k, 0.016 * k],
                [0.060 * k, 0.054 * k, 0.048 * k],
                [0.140 * k, 0.128 * k, 0.112 * k],
            ],
            size,
            0.6,
            1.5e-3,
            seed,
        )
    };
    let mut walls = Surf::cuboid(v(-3.0, 0.0, -2.6), v(3.0, 3.0, -2.45));
    walls.add(Surf::cuboid(v(-3.1, 0.0, -2.6), v(-3.0, 3.0, 2.6)));
    walls.add(Surf::cuboid(v(3.0, 0.0, -2.6), v(3.1, 3.0, 2.6)));
    walls.add(Surf::cuboid(v(-3.0, 0.0, 2.5), v(3.0, 3.0, 2.6)));
    walls.add(Surf::cuboid(v(-3.0, 3.0, -2.6), v(3.0, 3.1, 2.6)));
    walls.add(Surf::cuboid(v(-3.0, -0.1, -2.6), v(3.0, 0.0, 2.6)));
    out.push(walls.with(dirt(1.6, 0.5, 5530)?)?);
    // Window of small panes behind the camera on the left, and a skylight (dull daylight, unverified).
    let dull = |k: f64| rgb::sampled(move |l| k * rgb::d65(l) * 1.62e7 / 100.0);
    let mut panes = Surf::default();
    for i in 0..3 {
        for j in 0..4 {
            let (x, y) = (-1.75 + 0.42 * f64::from(i), 1.15 + 0.40 * f64::from(j));
            panes.add(Surf::grid(1, 1, false, |a, b| {
                v(x + 0.38 * (1.0 - a), y + 0.36 * b, 1.7)
            }));
        }
    }
    out.push(panes.with(matte([0.0; 3]).with_emission_spectrum(dull(0.65)))?);
    let sky = Surf::grid(1, 1, false, |a, b| v(-1.3 + 1.5 * a, 2.95, -2.0 + 0.5 * b));
    out.push(sky.with(matte([0.0; 3]).with_emission_spectrum(dull(0.45)))?);

    // Steel table that the glass is rolled on, with tools lying on it.
    let top = 0.80;
    let mut table = Surf::block(v(-0.75, top - 0.022, -0.95), v(0.42, top, -0.22), 0.003);
    for (x, z) in [(-0.70, -0.90), (0.36, -0.90), (-0.70, -0.28), (0.36, -0.28)] {
        table.add(Surf::cuboid(
            v(x - 0.02, 0.0, z - 0.02),
            v(x + 0.02, top - 0.02, z + 0.02),
        ));
    }
    out.push(table.with(grimy(
        &[
            [0.045, 0.042, 0.040],
            [0.12, 0.115, 0.11],
            [0.30, 0.29, 0.28],
        ],
        0.12,
        0.20,
        1.2e-4,
        5540,
    )?)?);
    let put = |mut s: Surf, turn: f64, at: V| {
        let (sin, cos) = turn.sin_cos();
        s.map(|p| v(p.x * cos + p.z * sin, p.y, p.z * cos - p.x * sin) + at);
        s
    };
    // Jacks: two blades that spring from one bow.
    let mut jacks = Surf::default();
    for s in [-1.0, 1.0] {
        let path: Vec<V> = (0..=40)
            .map(|k| {
                let t = f64::from(k) / 40.0;
                let open = 0.030 * (t * PI * 0.62).sin().powf(0.7);
                v(-0.17 + 0.36 * t, 0.010, s * open)
            })
            .collect();
        jacks.add(Surf::tube(&path, 12, |k| {
            let t = k as f64 / 40.0;
            0.0045 + 0.0035 * (-((t - 0.25) / 0.16).powi(2)).exp() - 0.0022 * t
        }));
    }
    iron.add(put(jacks, 0.35, v(0.10, top, -0.36)));
    let mut shears = Surf::default();
    for s in [-1.0, 1.0] {
        let bow: Vec<V> = (0..=48)
            .map(|k| {
                let (sin, cos) = (2.0 * PI * f64::from(k) / 48.0).sin_cos();
                v(-0.115 + 0.030 * cos, 0.007, s * 0.026 + 0.019 * sin)
            })
            .collect();
        shears.add(Surf::tube(&bow, 10, |_| 0.0042));
        let blade = [
            v(-0.088, 0.007, s * 0.018),
            v(-0.02, 0.008, s * 0.004),
            v(0.02, 0.008, -s * 0.004),
            v(0.105, 0.007, -s * 0.013),
        ];
        shears.add(Surf::tube(&blade, 10, |k| {
            [0.0042, 0.0065, 0.0080, 0.0015][k]
        }));
    }
    iron.add(put(shears, -0.5, v(-0.17, top, -0.30)));
    // Pipes and rods that wait in their rack.
    for k in 0..9u32 {
        let u = |i| rng.uniform_f64(k, 2, i);
        let x = -0.98 + 0.075 * f64::from(k) + 0.02 * u(0);
        let foot = v(x, 0.02, -1.75);
        let head = v(x + 0.05 * (u(1) - 0.5), 1.45 + 0.25 * u(2), -2.35);
        iron.add(Surf::tube(&[foot, head], 14, |_| 0.007 + 0.006 * u(3)));
    }
    iron.add(Surf::block(
        v(-1.15, 1.10, -2.26),
        v(-0.25, 1.15, -2.20),
        0.004,
    ));
    out.push(iron.round(grimy(
        &[
            [0.030, 0.026, 0.023],
            [0.080, 0.070, 0.063],
            [0.20, 0.185, 0.17],
        ],
        0.04,
        0.30,
        1.0e-4,
        5550,
    )?)?);
    // Paddle and block of wet cherry wood, black where they burnt.
    let mut wood = put(
        Surf::block(v(-0.085, 0.0, -0.035), v(0.085, 0.014, 0.035), 0.004),
        0.9,
        v(-0.36, top, -0.45),
    );
    let handle = Surf::tube(
        &[
            v(0.08, 0.008, 0.0),
            v(0.16, 0.012, 0.0),
            v(0.27, 0.012, 0.0),
        ],
        14,
        |k| [0.008, 0.010, 0.011][k],
    );
    wood.add(put(handle, 0.9, v(-0.36, top, -0.45)));
    out.push(wood.with(stuff::wood(
        [0.16, 0.085, 0.045],
        [0.05, 0.028, 0.016],
        0.15,
        5560,
    )?)?);
    // Chains that carry the doors.
    let ring: Vec<V> = (0..=32)
        .map(|k| {
            let (s, c) = (2.0 * PI * f64::from(k) / 32.0).sin_cos();
            v(0.55 * c, 0.9 * s, 0.0)
        })
        .collect();
    let link = shared(Surf::tube(&ring, 10, |_| 0.17), true)?;
    let mut links = Vec::new();
    for (j, (x, z, low)) in [
        (-0.42, -1.25, 0.72),
        (-0.34, -1.32, 0.95),
        (0.02, -1.50, 1.02),
    ]
    .into_iter()
    .enumerate()
    {
        for k in 0..64u32 {
            let y = low + 0.0258 * f64::from(k);
            let sway = 0.006 * noise(5570 + j as u64, v(0.0, y * 9.0, 0.0), 2);
            links.push(HerdCopy {
                mesh: 0,
                rotation: upright(
                    v(0.05 * sway, 1.0, 0.0),
                    f64::from(k % 2) * 0.5 * PI + 0.35 + 30.0 * sway,
                ),
                scale: 0.0178,
                position: v(x + sway, y, z),
            });
        }
    }
    out.push(herd(vec![link], links, chain()?));
    Ok(out)
}

fn chain() -> Result<Material, String> {
    grimy(
        &[[0.05, 0.046, 0.043], [0.14, 0.13, 0.12], [0.33, 0.31, 0.29]],
        0.6,
        0.28,
        1e-3,
        5571,
    )
}
