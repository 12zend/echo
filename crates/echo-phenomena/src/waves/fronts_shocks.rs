//! Shock waves and expansion of air that can be seen: cloud around a jet near the speed of sound, bright
//! diamonds in a fast exhaust, and a bullet in a schlieren picture.

use std::f64::consts::PI;

use echo_light::integrator::Primitive;
use rayon::prelude::*;

use super::gas::{Edge, Gas, State};
use super::ripples::{dim_room, glowing, white};
use crate::fields::{stretched, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, stuff};

/// Specific gas constant of air, J kg⁻¹ K⁻¹.
fn air(cx: &Cx) -> Result<f64, String> {
    Ok(cx.gas_constant()? / 28.9647e-3)
}

/// Radius of a profile `(x, r)` with straight pieces; negative beyond its ends.
fn profile(points: &[(f64, f64)], x: f64) -> f64 {
    let i = points.partition_point(|p| p.0 <= x);
    if i == 0 || i == points.len() {
        return -1.0;
    }
    let (a, b) = (points[i - 1], points[i]);
    a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
}

/// Outline of a bullet of the calibre 7.62 mm, from its nose (m): ogive, cylinder and tapered tail. Lengths of
/// the usual ball round of 9.5 g (unverified).
fn bullet() -> Vec<(f64, f64)> {
    let (r, ogive, body, all) = (3.9e-3, 15.0e-3, 24.0e-3, 28.5e-3);
    let blunt = 0.6e-3;
    let mut p: Vec<(f64, f64)> = (0..=8)
        .map(|i| {
            let a = 0.5 * PI * f64::from(i) / 8.0;
            (blunt * (1.0 - a.cos()), blunt * a.sin())
        })
        .collect();
    // Tangent ogive: a circle that ends along the cylinder.
    let (l, d) = (ogive - blunt, r - blunt);
    let big = (l * l + d * d) / (2.0 * d);
    p.extend((1..=24).map(|i| {
        let x = l * f64::from(i) / 24.0;
        (
            blunt + x,
            blunt + d - big + (big * big - (l - x).powi(2)).sqrt(),
        )
    }));
    p.push((body, r));
    p.push((all, r - (all - body) * 9f64.to_radians().tan()));
    p
}

/// Flow past the bullet at the Mach number `mach`, with density and pressure of the still air as units.
fn past_bullet(mach: f64) -> Result<Gas, String> {
    let shape = bullet();
    let end = shape[shape.len() - 1].0;
    let gamma = 1.4;
    let stream = [1.0, mach * f64::sqrt(gamma), 0.0, 1.0];
    let mut gas = Gas::new((190, 80), 0.5e-3, -21e-3, gamma, |_, _| stream);
    let distance = |x: f64, r: f64| {
        let side = r - profile(&shape, x.clamp(0.0, end - 1e-9));
        side.max(-x).max(x - end)
    };
    for steps in [560, 320] {
        gas.run(steps, distance, |_| stream, (Edge::Open, Edge::Open))?;
        if steps == 560 {
            gas = gas.finer();
        }
    }
    Ok(gas)
}

/// Deflection (rad) of light that crosses the flow at the height `y` beside the axis: `∫ ∂n/∂y dz`.
/// `gladstone` is `K ρ₀`, the refractivity of the still air.
fn deflection(gas: &Gas, x: f64, y: f64, gladstone: f64) -> f64 {
    let far = gas.h * (gas.nr as f64 - 1.0);
    if y.abs() >= far {
        return 0.0;
    }
    let long = (far * far - y * y).sqrt();
    let n = (long / (0.7 * gas.h)).ceil();
    let step = long / n;
    let e = 0.5 * gas.h;
    let mut sum = 0.0;
    for i in 0..n as usize {
        let z = (i as f64 + 0.5) * step;
        let r = y.hypot(z);
        let slope = (gas.at(x, r + e)[0] - gas.at(x, (r - e).abs())[0]) / (2.0 * e);
        sum += slope * y / r * step;
    }
    2.0 * gladstone * sum
}

/// Terms: PH-05-015, PH-05-012
fn schlieren(cx: &Cx) -> Result<Parts, String> {
    let kelvin = 273.15 + cx.get("temperature");
    let speed = cx.get("speed");
    let sound = (1.4 * air(cx)? * kelvin).sqrt();
    if speed < 1.15 * sound {
        return Err("弾が音より十分に速くないと、衝撃波の計算ができない".into());
    }
    let gas = past_bullet(speed / sound)?;
    // Gladstone–Dale constant of air near 550 nm, m³/kg (unverified).
    let still = 2.27e-4 * 101_325.0 / (air(cx)? * kelvin);
    let (focal, slit) = (cx.get("focal"), cx.get("slit") * 1e-3);
    // The round mirror is the field of view.
    let field = 0.5 * cx.get("mirror") * 1e-3;
    // Deflections at the corners of the cells, on one side of the axis.
    let (nx, nr) = (gas.nx, gas.nr);
    let table: Vec<f64> = (0..nx * nr)
        .into_par_iter()
        .map(|i| {
            let x = gas.x0 + (i % nx) as f64 * gas.h;
            deflection(&gas, x, (i / nx) as f64 * gas.h, still)
        })
        .collect();
    let bend = |x: f64, y: f64| {
        let (u, w) = ((x - gas.x0) / gas.h, y.abs() / gas.h);
        if u < 2.0 || u >= nx as f64 - 2.0 || w >= nr as f64 - 1.0 {
            return 0.0;
        }
        let (i, j, a, b) = (u as usize, w as usize, u.fract(), w.fract());
        let q = |i: usize, j: usize| table[j * nx + i];
        let side = (q(i, j) * (1.0 - a) + q(i + 1, j) * a) * (1.0 - b)
            + (q(i, j + 1) * (1.0 - a) + q(i + 1, j + 1) * a) * b;
        side * y.signum()
    };
    let (columns, rows) = (720usize, 576usize);
    let (wide, high) = (0.60, 0.48);
    let scale = 2.08 * field / high;
    let outline = bullet();
    let ahead = -speed * (cx.time - 0.5 * FLIGHT) - 0.016;
    // White of the screen where nothing stands in the way, cd/m².
    const BRIGHT: f64 = 22.0;
    const SUB: usize = 2;
    let shown: Vec<f64> = (0..columns * rows)
        .into_par_iter()
        .map(|i| {
            let mut sum = 0.0;
            for k in 0..SUB * SUB {
                let (a, b) = (
                    ((k % SUB) as f64 + 0.5) / SUB as f64,
                    ((k / SUB) as f64 + 0.5) / SUB as f64,
                );
                let px = (((i % columns) as f64 + a) / columns as f64 - 0.5) * wide * scale;
                let py = (0.5 - ((i / columns) as f64 + b) / rows as f64) * high * scale;
                if px.hypot(py) > field {
                    continue;
                }
                let x = px - ahead;
                if py.abs() < profile(&outline, x) {
                    continue;
                }
                // The knife covers half of the image of the slit; light that is bent up passes over it.
                sum += (0.5 + bend(x, py) * focal / slit).clamp(0.0, 1.0);
            }
            2.0 * BRIGHT * 0.5 * sum / (SUB * SUB) as f64
        })
        .collect();
    let (low, back) = (0.10, 0.0);
    let mut parts = vec![glowing(
        [v(-0.5 * wide, low, back), v(0.5 * wide, low + high, back)],
        (columns, rows),
        &shown,
    )?];
    // Frame of the screen on two feet.
    let mut frame = Surf::default();
    let (x, t) = (0.5 * wide, 0.022);
    for (a, b) in [
        (v(-x - t, low - t, -0.02), v(x + t, low, 0.006)),
        (
            v(-x - t, low + high, -0.02),
            v(x + t, low + high + t, 0.006),
        ),
        (v(-x - t, low, -0.02), v(-x, low + high, 0.006)),
        (v(x, low, -0.02), v(x + t, low + high, 0.006)),
        (v(-x, low, -0.02), v(x, low + high, -0.004)),
        (v(-0.20, 0.0, -0.016), v(-0.17, low, 0.0)),
        (v(0.17, 0.0, -0.016), v(0.20, low, 0.0)),
        (v(-0.215, 0.0, -0.11), v(-0.155, 0.012, 0.09)),
        (v(0.155, 0.0, -0.11), v(0.215, 0.012, 0.09)),
    ] {
        frame.add(Surf::block(a, b, 2e-3));
    }
    parts.push(frame.with(stuff::walnut(0.4, 41)?)?);
    parts.extend(mirror_on_stand(v(0.42, 0.0, 0.13), field)?);
    parts.extend(dim_room()?);
    Ok(parts.into())
}

/// Hollow mirror of the radius `r` in its ring on a foot at `at`.
fn mirror_on_stand(at: V, r: f64) -> Result<Vec<Primitive>, String> {
    let turn = |p: V| {
        // Lies about `y`; stands up and looks to the front left.
        let q = v(p.x, p.z, p.y);
        let (s, c) = (-0.5f64).sin_cos();
        v(q.x * c + q.z * s, q.y, q.z * c - q.x * s) + at + v(0.0, 0.17, 0.0)
    };
    let disc: Vec<(f64, f64)> = (0..=16)
        .rev()
        .map(|i| {
            let q = r * f64::from(i) / 16.0;
            (q, q * q / 6.0)
        })
        .collect();
    let mut glass = Surf::lathe(&disc, 64);
    glass.map(turn);
    let ring = [
        (r, -0.012),
        (r + 0.007, -0.012),
        (r + 0.007, 0.008),
        (r, 0.008),
        (r, -0.012),
    ];
    let mut mount = Surf::lathe(&ring, 64);
    mount.map(turn);
    mount.add(Surf::tube(
        &[at + v(0.0, 0.01, 0.0), at + v(0.0, 0.17 - r - 0.005, 0.0)],
        20,
        |_| 6e-3,
    ));
    mount.add(Surf::block(
        at + v(-0.04, 0.0, -0.04),
        at + v(0.04, 0.012, 0.04),
        2e-3,
    ));
    Ok(vec![
        glass.round(metal("Al", 0.0)?)?,
        mount.with(stuff::glaze([0.06, 0.06, 0.065], 0.3, 42)?)?,
    ])
}

/// Exhaust that leaves a nozzle of the radius 1 with the Mach number `mach`, `press` times the pressure of the
/// air around and `heat` times its temperature. Units: density and pressure of that air.
fn exhaust(mach: f64, press: f64, heat: f64, gamma: f64) -> Result<Gas, String> {
    let density = press / heat;
    let out = [density, mach * (gamma * press / density).sqrt(), 0.0, press];
    let still: State = [1.0, 0.05, 0.0, 1.0];
    let left = |r: f64| if r < 1.0 { out } else { still };
    let mut gas = Gas::new((230, 46), 0.1, 0.0, gamma, |_, r| {
        if r < 1.0 { out } else { still }
    });
    let empty = |_: f64, _: f64| 1.0;
    gas.run(900, empty, left, (Edge::Fixed(still), Edge::Open))?;
    gas = gas.finer();
    gas.run(400, empty, left, (Edge::Fixed(still), Edge::Open))?;
    Ok(gas)
}

/// Terms: PH-05-053, PH-05-016, PH-05-015
fn diamonds(cx: &Cx) -> Result<Parts, String> {
    let kelvin = 273.15 + cx.get("air");
    let gamma = 1.28;
    let (mach, press) = (cx.get("mach"), cx.get("pressure"));
    // Still gas of the afterburner cools on its way out of the nozzle.
    let out = cx.get("temperature") / (1.0 + 0.5 * (gamma - 1.0) * mach * mach);
    let gas = exhaust(mach, press, out / kelvin, gamma)?;
    let r0 = 0.5 * cx.get("nozzle") * 1e-2;
    let start = gas.at(0.05, 0.05);
    let total = |q: State| gamma / (gamma - 1.0) * q[3] / q[0] + 0.5 * (q[1] * q[1] + q[2] * q[2]);
    let (cold, hot) = (gamma / (gamma - 1.0), total(start));
    // Share of exhaust in the mixture: heat and motion mix alike (Crocco).
    let share = |q: State| ((total(q) - cold) / (hot - cold)).clamp(0.0, 1.0);
    let axis = 1.25;
    let long = 22.0 * r0;
    let wide = 2.6 * r0;
    let n = 260;
    let lo = v(0.0, axis - wide, -wide);
    let hi = v(long, axis + wide, wide);
    let at = |p: V| gas.at(p.x / r0, (p.y - axis).hypot(p.z) / r0);
    let soot = cx.get("soot") * 1e-9;
    let grains = tabulate(lo, hi, n, |p| {
        let q = at(p);
        // Fades at the end of the box.
        let end = ((long - p.x) / (0.25 * long)).clamp(0.0, 1.0);
        soot * share(q) * q[0] / start[0] * end
    })?;
    let warm = tabulate(lo, hi, n, |p| {
        let q = at(p);
        kelvin * q[3] / q[0]
    })?;
    let volumes = vec![crate::fire::sooty(cx, grains, warm)?];

    // Nozzle of overlapping petals, the pipe behind it, and the stand.
    let mut petals = Surf::default();
    for k in 0..18 {
        let a = 2.0 * PI * f64::from(k) / 18.0;
        let half = PI / 18.0 * 1.10;
        let lift = if k % 2 == 0 { 0.0 } else { 0.012 * r0 / 0.25 };
        let mut s = Surf::grid(6, 10, false, |u, w| {
            let t = a + half * (2.0 * u - 1.0);
            let r = r0 * (1.02 + 0.42 * (1.0 - w).powf(1.4)) + lift;
            v(-1.7 * r0 * (1.0 - w), axis + r * t.sin(), r * t.cos())
        });
        let mut inner = s.clone();
        inner.map(|p| {
            let d = v(0.0, p.y - axis, p.z);
            p - d * (0.035 * r0 / d.norm())
        });
        inner.t.iter_mut().for_each(|t| t.swap(1, 2));
        s.add(inner);
        petals.add(s);
    }
    let along = |list: &[(f64, f64)]| {
        let mut s = Surf::lathe(list, 72);
        s.map(|p| v(p.y, axis + p.x, p.z));
        s
    };
    let pipe = along(&[
        (1.30 * r0, -9.0 * r0),
        (1.62 * r0, -8.0 * r0),
        (1.62 * r0, -2.1 * r0),
        (1.55 * r0, -2.0 * r0),
        (1.46 * r0, -1.65 * r0),
        (1.36 * r0, -1.65 * r0),
        (0.95 * r0, -2.6 * r0),
    ]);
    let glow = along(&[(0.95 * r0, -2.6 * r0), (0.05 * r0, -3.0 * r0)]);
    let mut stand = Surf::default();
    for x in [-7.0 * r0, -3.2 * r0] {
        for z in [-1.0, 1.0] {
            stand.add(Surf::tube(
                &[v(x, axis - 1.1 * r0, z * 1.1 * r0), v(x, 0.0, z * 2.4 * r0)],
                14,
                |_| 0.045,
            ));
        }
        let ring: Vec<V> = (0..=40)
            .map(|i| {
                let (s, c) = (2.0 * PI * f64::from(i) / 40.0).sin_cos();
                v(x, axis + 1.68 * r0 * s, 1.68 * r0 * c)
            })
            .collect();
        stand.add(Surf::tube(&ring, 10, |_| 0.03));
    }
    // Wall behind, and lamps of the yard on the camera's side.
    let wall = Surf::cuboid(v(-6.0, 0.0, -4.4), v(14.0, 4.5, -4.0));
    let mut lamp = Surf::grid(1, 1, false, |a, b| v(-3.0 + 2.0 * a, 6.0, 6.0 - 1.0 * b));
    lamp.t.iter_mut().for_each(|t| t.swap(1, 2));
    Ok(Parts {
        primitives: vec![
            petals.with(metal("Ti", 0.35)?)?,
            pipe.round(metal("Fe", 0.35)?)?,
            glow.with(matte([0.03; 3]))?,
            stand.with(stuff::glaze([0.45, 0.33, 0.06], 0.3, 43)?)?,
            wall.with(stuff::concrete(44)?)?,
            lamp.with(matte([0.5; 3]).with_emission_spectrum(white(9000.0)))?,
        ],
        volumes,
        ..Parts::default()
    })
}

/// Length of the jet, m.
const JET: f64 = 17.0;

/// Radius of the body of revolution with the cross-sections of a fighter with its wings (area rule), at `x` from
/// the nose. The numbers are of the right size for a twin-engined fighter, not of a certain type.
fn area_body(x: f64) -> f64 {
    let q = x / JET;
    if !(0.0..=1.0).contains(&q) {
        return -1.0;
    }
    // Fuselage, and the wings from 45 % to 85 % of the length; engines end open.
    let hull = 2.7 * (4.0 * q * (1.0 - 0.80 * q)).clamp(0.0, 1.0).powf(1.3);
    let wing = if (0.42..0.88).contains(&q) {
        1.7 * (PI * (q - 0.42) / 0.46).sin().powi(2)
    } else {
        0.0
    };
    ((hull + wing) / PI).sqrt()
}

fn past_jet(mach: f64) -> Result<Gas, String> {
    let gamma = 1.4;
    let stream = [1.0, mach * f64::sqrt(gamma), 0.0, 1.0];
    let distance = |x: f64, r: f64| {
        let e = 0.05;
        let c = x.clamp(0.0, JET - 1e-9);
        let slope = (area_body((c + e).min(JET - 1e-9)) - area_body((c - e).max(0.0))) / (2.0 * e);
        ((r - area_body(c)) / 1f64.hypot(slope))
            .max(-x)
            .max(x - JET)
    };
    let mut gas = Gas::new((110, 60), 0.4, -12.0, gamma, |_, _| stream);
    let edges = (Edge::Fixed(stream), Edge::Open);
    gas.run(900, distance, |_| stream, edges)?;
    gas = gas.finer();
    gas.run(700, distance, |_| stream, edges)?;
    Ok(gas)
}

/// Pressure of saturated vapour over water, Pa (Magnus formula with the numbers of Alduchov & Eskridge 1996).
fn saturation(kelvin: f64) -> f64 {
    let c = kelvin - 273.15;
    610.94 * (17.625 * c / (c + 243.04)).exp()
}

/// Water that turns to drops (kg per kg of air) when air with the share `vapour` is brought to `kelvin` and
/// `pressure` without heat from outside. The heat of the drops warms the air.
fn condensed(vapour: f64, kelvin: f64, pressure: f64) -> f64 {
    let held = |t: f64| 0.622 * saturation(t) / (pressure - saturation(t));
    if held(kelvin) >= vapour {
        return 0.0;
    }
    let (mut a, mut b) = (0.0, vapour);
    for _ in 0..30 {
        let w = 0.5 * (a + b);
        if held(kelvin + 2.45e6 / 1005.0 * w) < vapour - w {
            a = w;
        } else {
            b = w;
        }
    }
    0.5 * (a + b)
}

/// Fighter with its nose at the origin and its tail towards `+x`: hull and canopy.
fn fighter() -> (Surf, Surf) {
    let mut s = Surf::default();
    let half = |x: f64| {
        let q: f64 = x / 15.8;
        (0.16 + 1.05 * (q / 0.42).min(1.0).powf(0.75)) * (1.0 - 0.22 * ((q - 0.7) / 0.3).max(0.0))
    };
    let mut hull = Surf::grid(40, 60, true, |u, w| {
        let x = 15.8 * w;
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        let (h, wide) = (half(x), 0.82 + 0.62 * ((x - 5.5) / 3.0).clamp(0.0, 1.0));
        // Flat sides where the engines lie beside each other.
        let p = 1.0 - 0.35 * ((x - 5.5) / 3.0).clamp(0.0, 1.0);
        let shape = |c: f64| c.signum() * c.abs().powf(p);
        v(x, 0.72 * h * shape(sin), -h * wide * shape(cos))
    });
    hull.add(Surf::tube(
        &[v(-1.2, 0.0, 0.0), v(0.05, 0.0, 0.0)],
        24,
        |i| [0.02, 0.16][i],
    ));
    s.add(hull);
    let wing = |s: &mut Surf, root: V, tip: V, chords: (f64, f64), thick: f64| {
        let span = (tip - root).normalized();
        let up = v(1.0, 0.0, 0.0).cross(span).normalized();
        s.add(Surf::grid(28, 10, true, |a, b| {
            let (sin, cos) = (2.0 * PI * a).sin_cos();
            let c = chords.0 + (chords.1 - chords.0) * b;
            // Thickest in front of the middle, sharp behind.
            let t = thick * c * sin * (0.75 - 0.45 * cos);
            root + (tip - root) * b + v(0.5 * c * cos, 0.0, 0.0) + up * t
        }));
    };
    for z in [-1.0, 1.0] {
        wing(
            &mut s,
            v(9.6, 0.25, 0.8 * z),
            v(10.9, 0.15, 5.9 * z),
            (4.9, 1.9),
            0.024,
        );
        // Strake in front of the wing.
        wing(
            &mut s,
            v(6.2, 0.35, 0.5 * z),
            v(8.0, 0.33, 1.7 * z),
            (5.4, 0.4),
            0.012,
        );
        wing(
            &mut s,
            v(14.6, 0.0, 0.9 * z),
            v(16.1, -0.05, 3.3 * z),
            (2.6, 1.2),
            0.022,
        );
        wing(
            &mut s,
            v(12.6, 0.5, 0.85 * z),
            v(14.1, 3.1, 1.75 * z),
            (3.0, 1.3),
            0.022,
        );
        let pipe: Vec<V> = (0..=6)
            .map(|i| v(15.2 + 0.2 * f64::from(i), 0.0, 0.55 * z))
            .collect();
        s.add(Surf::tube(&pipe, 24, |i| 0.52 - 0.025 * i as f64));
        s.add(Surf::block(
            v(5.9, -0.62, z * 1.05 - 0.36),
            v(9.5, 0.12, z * 1.05 + 0.36),
            0.12,
        ));
    }
    let canopy = Surf::grid(24, 24, true, |u, w| {
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        let q = PI * w;
        let r = q.sin();
        v(4.2 - 1.9 * q.cos(), 0.45 + 0.68 * r * sin, -0.42 * r * cos)
    });
    (s, canopy)
}

/// Terms: PH-06-040, PH-05-014, PH-05-015, PH-05-016
fn vapour_cone(cx: &Cx) -> Result<Parts, String> {
    let kelvin = 273.15 + cx.get("temperature");
    let mach = cx.get("mach");
    let gas = past_jet(mach)?;
    let p0 = 101_325.0;
    let e = cx.get("humidity") * 1e-2 * saturation(kelvin);
    let vapour = 0.622 * e / (p0 - e);
    let rho = p0 / (air(cx)? * kelvin);
    let seed = cx.count("seed") as u64;
    let sound = (1.4 * air(cx)? * kelvin).sqrt();
    let place = v(
        -mach * sound * (cx.time - 0.5 * PASS) - 0.55 * JET,
        cx.get("altitude"),
        0.0,
    );
    // Extinction per kg of drops in a cubic metre, less the light that they send almost straight on
    // (δ scaling, as for deep clouds).
    const FORWARD: f64 = 0.75;
    let drop = cx.get("drop") * 1e-6;
    let sigma = 3.0 / (2.0 * 1000.0 * drop) * (1.0 - FORWARD);
    let wide = 11.0;
    let (lo, hi) = (v(1.0, -wide, -wide), v(21.0, wide, wide));
    let field = |p: V| {
        let r = p.y.hypot(p.z);
        let q = gas.at(p.x, r);
        if r < 0.8 * area_body(p.x) || r > wide {
            return 0.0;
        }
        let (t, press) = (kelvin * q[3] / q[0], p0 * q[3]);
        // Far from the dew point no patch is damp enough.
        if condensed(1.25 * vapour, t, press) == 0.0 {
            return 0.0;
        }
        // Air is not equally damp everywhere; the flow draws the patches out along its way.
        let damp =
            1.0 + cx.get("patches") * 1e-2 * noise(seed, v(p.x / 14.0, p.y / 1.3, p.z / 1.3), 4);
        condensed(vapour * damp, t, press) * rho * q[0]
    };
    let volume = stretched(
        (lo + place, hi + place),
        [170, 170, 170],
        |p| field(p - place),
        flat(0.0),
        flat(sigma),
        phases::hg((0.80 - FORWARD) / (1.0 - FORWARD))?,
    )?;
    let (mut hull, mut canopy) = fighter();
    hull.map(|p| p + place);
    canopy.map(|p| p + place);
    Ok(Parts {
        primitives: vec![
            hull.round(stuff::glaze([0.30, 0.33, 0.36], 0.35, 45)?)?,
            canopy.round(stuff::glaze([0.03, 0.035, 0.04], 0.03, 46)?)?,
        ],
        volumes: vec![volume],
        ..Parts::default()
    })
}

/// Length of the picture sequences, s.
const FLIGHT: f64 = 60e-6;
const PASS: f64 = 0.06;

pub(in crate::waves) const CONE: Phenomenon = Phenomenon {
    id: "vapour_cone",
    label: "音速に近い飛行機の雲（ベイパーコーン）",
    group: Group::Air,
    terms: &[
        "PH-06-040",
        "PH-05-014",
        "PH-05-015",
        "PH-05-016",
        "PH-05-012",
    ],
    about: "湿った空気が機体のふくらみを過ぎて広がり、熱の出入りなしに冷えて露点を下回った所に雲ができ、衝撃波で圧縮された所で消える。圧力と温度は、機体と翼の断面積を持つ回転体（面積則）のまわりのオイラー方程式から、水の量は飽和水蒸気圧と潜熱から。雲は軸対称で、翼ごとの形は出ない。粒の大きさは仮の値、湿り気のむらは乱数、機体は特定の機種ではない",
    inputs: &[
        input("mach", "マッハ数", "1", 0.98, 0.90, 1.10),
        input("temperature", "気温", "°C", 25.0, 0.0, 40.0),
        input("humidity", "相対湿度", "%", 66.0, 10.0, 99.0),
        input("altitude", "高さ", "m", 22.0, 12.0, 1000.0),
        input("drop", "雲の粒の半径", "µm", 1.0, 0.3, 5.0),
        input("patches", "湿り気のむら", "%", 5.0, 0.0, 20.0),
        input("seed", "むらの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(PASS),
    view: View::new(
        [-26.0, 15.0, 58.0],
        [0.8, 21.6, 0.0],
        18.5,
        Light::Day(38.0, 125.0),
    ),
    build: vapour_cone,
};

pub(in crate::waves) const DIAMONDS: Phenomenon = Phenomenon {
    id: "shock_diamonds",
    label: "噴流のショックダイヤモンド",
    group: Group::Fire,
    terms: &["PH-05-053", "PH-05-015", "PH-05-016", "PH-05-012"],
    about: "まわりの空気より高い圧力で出た超音速の排気が、広がりすぎては衝撃波で押し戻され、圧縮されて熱くなった所が並んで光る。流れは軸対称のオイラー方程式、光は計算した温度での煤の熱放射（キルヒホッフの法則）。煤の量は仮の値。排気が空気と混ざって燃える分と、乱れた渦は入れていない",
    inputs: &[
        input("mach", "出口のマッハ数", "1", 1.6, 1.05, 3.0),
        input(
            "pressure",
            "出口の圧力（まわりの何倍）",
            "倍",
            1.6,
            0.6,
            3.0,
        ),
        input("temperature", "再燃焼器の温度", "K", 2050.0, 900.0, 2400.0),
        input("nozzle", "出口の直径", "cm", 50.0, 5.0, 150.0),
        input("soot", "煤の体積の割合", "ppb", 20.0, 0.0, 1000.0),
        input("air", "気温", "°C", 15.0, -30.0, 45.0),
    ],
    duration: None,
    view: View::new([1.3, 1.65, 6.4], [1.35, 1.15, 0.0], 34.0, Light::Dark),
    build: diamonds,
};

pub(in crate::waves) const BULLET: Phenomenon = Phenomenon {
    id: "schlieren_bullet",
    label: "シュリーレンで見た弾の衝撃波",
    group: Group::Air,
    terms: &["PH-05-015", "PH-05-012", "PH-05-016"],
    about: "音より速い弾の前と後ろに立つ衝撃波を、凹面鏡とナイフの縁の光学系（シュリーレン法）で映写幕に映した像。空気の密度は軸対称のオイラー方程式、光の曲がりは屈折率の勾配を光の道に沿って足した角度、明るさはナイフの縁が光源の像を隠す割合から。幕の像は計算した明るさで、光学系の光をシーンの中で追ってはいない。弾の後ろの乱れた渦と回折は入れていない",
    inputs: &[
        input("speed", "弾の速さ", "m/s", 840.0, 400.0, 1500.0),
        input("temperature", "気温", "°C", 20.0, -40.0, 50.0),
        input("mirror", "鏡の直径（視野）", "mm", 66.0, 40.0, 76.0),
        input("focal", "鏡の焦点距離", "m", 1.5, 0.2, 5.0),
        input("slit", "光源の像の幅", "mm", 3.0, 0.1, 10.0),
    ],
    duration: Some(FLIGHT),
    view: View::new([-0.10, 0.42, 1.25], [0.05, 0.32, 0.0], 33.0, Light::Void),
    build: schlieren,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Pressure behind a detached shock on the axis against the normal shock (Rankine & Hugoniot), and the
    /// distant bow wave against the Mach angle.
    #[test]
    fn the_bow_wave_of_a_bullet() {
        let mach: f64 = 2.45;
        let gas = past_bullet(mach).unwrap();
        // At the nose the gas is at rest behind the normal shock.
        let g: f64 = 1.4;
        let m2 = mach * mach;
        let want = (0.5 * (g + 1.0) * m2).powf(g / (g - 1.0))
            * ((g + 1.0) / (2.0 * g * m2 - (g - 1.0))).powf(1.0 / (g - 1.0));
        let most = (0..200)
            .map(|i| gas.at(-2e-3 + 1e-5 * f64::from(i), 0.0)[3])
            .fold(0.0, f64::max);
        assert!((most / want - 1.0).abs() < 0.12, "{most} {want}");
        // Between two heights far out the front climbs a little steeper than the Mach angle.
        let front = |r: f64| {
            (0..9000)
                .map(|i| -0.02 + 1e-5 * f64::from(i))
                .find(|&x| gas.at(x, r)[3] > 1.04)
                .unwrap()
        };
        let slope = (0.030 - 0.020) / (front(0.030) - front(0.020));
        let mach_angle = (1.0 / mach).asin();
        assert!(
            slope.atan() > 0.97 * mach_angle && slope.atan() < 1.3 * mach_angle,
            "{} {}",
            slope.atan().to_degrees(),
            mach_angle.to_degrees()
        );
    }

    /// Length of the cells against Prandtl's theory of 1904 for a slightly stronger jet:
    /// `L = 1.306 D √(M_j² − 1)`, with the Mach number and the diameter of the fully expanded jet.
    #[test]
    fn diamonds_stand_at_the_known_distance() {
        let (mach, press, gamma) = (1.6f64, 1.3f64, 1.28f64);
        let gas = exhaust(mach, press, 4.6, gamma).unwrap();
        let k = 0.5 * (gamma - 1.0);
        let total = press * (1.0 + k * mach * mach).powf(gamma / (gamma - 1.0));
        let full = (total.powf((gamma - 1.0) / gamma) - 1.0) / k;
        // The jet widens until its pressure is that of the air: the same mass through a larger section.
        let area = mach / full.sqrt()
            * ((1.0 + k * full) / (1.0 + k * mach * mach))
                .powf(0.5 * (gamma + 1.0) / (gamma - 1.0));
        let want = 2.0 * area.sqrt() * 1.306 * (full - 1.0).sqrt();
        // Prandtl's length is that of the lowest standing wave across the jet, `J₀(2.405 r/R)`: follow the
        // share of that wave in the pressure, and find the distance after which it comes back.
        let j0 = |x: f64| {
            let q = -0.25 * x * x;
            1.0 + q * (1.0 + q / 4.0 * (1.0 + q / 9.0 * (1.0 + q / 16.0 * (1.0 + q / 25.0))))
        };
        let share: Vec<f64> = (0..300)
            .map(|i| {
                (0..40)
                    .map(|j| {
                        let r = (f64::from(j) + 0.5) / 40.0;
                        let wave = j0(2.405 * r);
                        (gas.at(0.05 * f64::from(i), r)[3] - 1.0) * wave * r
                    })
                    .sum()
            })
            .collect();
        let mean = share.iter().sum::<f64>() / share.len() as f64;
        let like = |lag: usize| {
            let n = share.len() - lag;
            (0..n)
                .map(|i| (share[i] - mean) * (share[i + lag] - mean))
                .sum::<f64>()
                / n as f64
        };
        let lag = (40..130)
            .max_by(|&a, &b| like(a).total_cmp(&like(b)))
            .unwrap();
        assert!(like(lag) > 0.3 * like(0), "no cells");
        let cell = 0.05 * lag as f64;
        assert!((cell / want - 1.0).abs() < 0.12, "{cell} {want}");
    }

    /// Air at 25 °C and 78 % holds 15.5 g/kg. Water is kept when drops form, and the rest is saturated.
    #[test]
    fn drops_form_below_the_dew_point() {
        let e: f64 = 0.78 * saturation(298.15);
        // Table of the vapour pressure of water: 3169 Pa at 25 °C.
        assert!((e / (0.78 * 3169.0) - 1.0).abs() < 0.005);
        let r = 0.622 * e / (101_325.0 - e);
        assert_eq!(condensed(r, 298.0, 101_325.0), 0.0);
        let (t, p) = (280.0, 81_000.0);
        let w = condensed(r, t, p);
        let warm = t + 2.45e6 / 1005.0 * w;
        let held = 0.622 * saturation(warm) / (p - saturation(warm));
        assert!(w > 1e-3 && (held + w - r).abs() < 1e-6, "{w}");
        // The jet makes the air cold enough.
        let gas = past_jet(0.98).unwrap();
        let coldest = gas
            .q
            .iter()
            .map(|q| 298.15 * q[3] / q[0])
            .fold(f64::INFINITY, f64::min);
        assert!((230.0..292.0).contains(&coldest), "{coldest}");
    }
}
