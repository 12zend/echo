//! Metal that yields, necks, tires, remembers its shape, shows its grains and rusts.

use std::f64::consts::PI;

use echo_continuum::inelastic::fracture::{StressIntensity, edge_crack_k};
use echo_continuum::inelastic::necking::PowerLawHardening;
use echo_continuum::metallurgy::grain_growth::{burke_turnbull_k, grain_growth_diameter};
use echo_continuum::metallurgy::quench::lumped_cooling;
use echo_continuum::metallurgy::recrystallization::arrhenius_rate;
use echo_continuum::metallurgy::shape_memory::{residual_strain, reverse_fraction};
use echo_continuum::metallurgy::twinning::{FCC_TWIN_SHEAR, twin_shear_strain};
use echo_core::rng::Rng;
use echo_core::units::{Density, Dimensionless, Length, Pressure, Quantity, Temperature, Time};
use echo_everyday::ageing::corrosion::{
    TafelBranch, mixed_potential_oxygen_limited, oxygen_limiting_current_density,
    thickness_loss_rate,
};
use echo_light::integrator::Material;
use echo_light::integrator::extended::grain::{Grain, Pattern};

use super::{cut, text};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain, term};
use crate::surfaces::metal;
use crate::{Cx, Parts, rgb, stuff};

/// Bar after the pull: radius and height along it from the middle of the gauge length to its end, at the
/// strain `e` in the middle. The bar stretches evenly until the load peaks; after that only the neck goes on.
/// `(height, radius)` in m for even steps of the unstretched bar.
pub(super) fn pulled(law: &PowerLawHardening, r0: f64, half: f64, e: f64) -> Vec<(f64, f64)> {
    let even = law.necking_strain().value().min(e);
    let n = 160;
    let dz = half / n as f64;
    let mut y = 0.0;
    (0..=n)
        .map(|i| {
            // The neck is about as long as the bar is thick (typical of test bars, unverified).
            let z = (i as f64 / (0.36 * 2.0 * r0) * dz).powi(2);
            let strain = |z: f64| even + (e - even) * (-z).exp();
            let s = strain(z);
            let at = y;
            y += s.exp() * dz;
            (at, r0 * (-0.5 * s).exp())
        })
        .collect()
}

/// Turns a body built along `y` so that `y` points to `to`, and moves its origin.
fn aim(s: &mut Surf, to: V, at: V) {
    let m = crate::places::upright(to, 0.0);
    s.map(|p| m.mul_vec(p) + at);
}

pub(super) fn necked_bar(cx: &Cx) -> Result<Parts, String> {
    // Mild steel (Kalpakjian & Schmid, *Manufacturing Processes*: K 530 MPa, n 0.26 for annealed steel).
    let law = PowerLawHardening::new(
        Pressure::new(530.0e6 * cx.si("continuum.necking.strength.scale")?),
        Dimensionless::new(cx.get("hardening") * cx.si("continuum.necking.hardening.scale")?),
    )
    .map_err(text)?;
    let seed = cx.count("seed") as u64;
    let r0 = 0.5e-3 * cx.get("diameter");
    let half = 5.0 * r0;
    let e = -(1.0 - 1e-2 * cx.get("reduction")).ln();
    let e = e.max(law.necking_strain().value());
    let shape = pulled(&law, r0, half, e);
    let neck = shape[0].1;
    // Pores join to a flat rough floor in the middle; the ring that is left shears off at 45°.
    let core = 0.62 * neck;
    let lip = |x: f64, z: f64| {
        let q = x.hypot(z);
        let a = z.atan2(x);
        let from = core * (1.0 + 0.14 * noise(seed, v(1.4 * a.cos(), 1.4 * a.sin(), 0.0), 3));
        let rise = (q - from).max(0.0);
        let rough = 1.0 - 0.7 * (rise / (0.12 * neck)).min(1.0);
        rise * 0.95
            + rough * 0.085 * neck * noise(seed + 1, v(x, 0.0, z) * (5.5 / neck), 5)
            + 0.012 * neck * noise(seed + 2, v(9.0 * a, 1.5 * q / neck, 0.0), 2)
    };
    let segments = 150;
    let head = 1.55 * r0;
    // One half; `way` is 1 for the cup and −1 for the cone.
    let piece = |way: f64| {
        let mut p: Vec<(f64, f64)> = Vec::new();
        let long = shape.last().map_or(0.0, |x| x.0);
        // From the head up to the break.
        let grip = 3.2 * r0;
        p.push((0.0, 0.0));
        p.push((head - 5e-4, 0.0));
        let threads = (grip / 1.5e-3) as usize;
        for i in 0..threads * 6 {
            let q = (i % 6) as f64 / 6.0;
            let deep = 4.6e-4 * (1.0 - (2.0 * q - 1.0).abs());
            p.push((head - deep, 5e-4 + (i as f64 / 6.0) * 1.5e-3));
        }
        let end = p.last().map_or(0.0, |x| x.1);
        // Fillet between head and gauge length.
        let r1 = shape.last().map_or(r0, |x| x.1);
        let f = head - r1;
        for i in 0..=14 {
            let a = 0.5 * PI * f64::from(i) / 14.0;
            p.push((head - f * a.sin(), end + 1e-4 + f * (1.0 - a.cos()) * 1.3));
        }
        let start = end + 1e-4 + 1.3 * f;
        for &(y, r) in shape.iter().rev().skip(1) {
            p.push((r, start + long - y));
        }
        let top = start + long;
        let mut body = Surf::lathe(&p, segments);
        // The end follows the edge of the break.
        body.map(|q| {
            let near = ((q.y - top) / (0.35 * neck) + 1.0).clamp(0.0, 1.0);
            let r = q.x.hypot(q.z).max(1e-9);
            let h = way * lip(q.x * neck / r, q.z * neck / r);
            v(q.x, q.y + h * near, q.z)
        });
        let face = Surf::grid(segments, 46, true, |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let q = neck * (1.0 - w);
            let (x, z) = (q * c, -q * s);
            v(x, top + way * lip(x, z), z)
        });
        (body, face, top)
    };
    let (mut bars, mut faces) = (Surf::default(), Surf::default());
    for (way, turn, to) in [(-1.0, -1.0, -0.021), (1.0, 1.0, 0.0)] {
        let (mut b, mut f, top) = piece(way);
        // Side by side, with both breaks towards the camera and the window.
        let d = v(-0.55 - 0.06 * turn, 0.0, 1.0).normalized();
        let tip = v(to * r0 / 5e-3, head, 0.012 + 0.004 * turn);
        aim(&mut b, d, tip - d * top);
        aim(&mut f, d, tip - d * top);
        bars.add(b);
        faces.add(f);
    }
    // One that was not pulled.
    let straight = pulled(&law, r0, half, 0.0);
    let mut p: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    let grip = 3.2 * r0;
    let mut side = vec![(head - 5e-4, 0.0)];
    for i in 0..(grip / 1.5e-3) as usize * 6 {
        let q = (i % 6) as f64 / 6.0;
        let deep = 4.6e-4 * (1.0 - (2.0 * q - 1.0).abs());
        side.push((head - deep, 5e-4 + (i as f64 / 6.0) * 1.5e-3));
    }
    let end = side.last().map_or(0.0, |x| x.1);
    let f = head - r0;
    for i in 0..=14 {
        let a = 0.5 * PI * f64::from(i) / 14.0;
        side.push((head - f * a.sin(), end + 1e-4 + f * (1.0 - a.cos()) * 1.3));
    }
    let long = straight.last().map_or(0.0, |x| x.0);
    let whole = 2.0 * (end + 1e-4 + 1.3 * f + long);
    p.extend(side.iter().copied());
    p.extend(side.iter().rev().map(|&(r, y)| (r, whole - y)));
    p.push((0.0, whole));
    let mut b = Surf::lathe(&p, segments);
    let d = v(-0.5, 0.0, 1.0).normalized();
    aim(&mut b, d, v(0.048 * r0 / 5e-3, head, -0.022) - d * whole);
    bars.add(b);
    Ok(vec![
        bars.round(metal("Fe", 0.2)?)?,
        faces.round(metal("Fe", 0.42)?)?,
    ]
    .into())
}

/// Shape of a spoon along its length (m from the end of the handle): half width, thickness, depth of the
/// dish.
fn spoon(s: f64, long: f64) -> (f64, f64, f64) {
    let q = s / long;
    let ease = |a: f64, b: f64, x: f64| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // Handle, narrowing to the neck, then the bowl from 0.7 on.
    let handle = 0.0098 - 0.0066 * ease(0.05, 0.6, q);
    let start = (1.0 - (1.0 - q / 0.055).max(0.0).powi(2)).sqrt();
    let b = ((q - 0.845) / 0.155).clamp(-1.0, 1.0);
    let bowl = 0.0185 * (1.0 - b * b).max(0.0).powf(0.55) * (1.0 - 0.1 * b);
    let w = if q < 0.69 {
        handle * start
    } else {
        bowl.max(handle * (1.0 - ease(0.7, 0.78, q)))
    };
    let t = 0.0017 + 0.0009 * ease(0.2, 0.6, q) - 0.0015 * ease(0.68, 0.8, q);
    let dish = 0.0085 * ease(0.7, 0.86, q) * (1.0 - ease(0.88, 1.02, q)) + 2e-4;
    (w.max(2e-4), t, dish)
}

/// Bend (1/m) that stays after a moment `m` on a bar of the width `w` and the thickness `t` whose stress
/// goes as `k ε^n`, and the bend under the load. The unloading is elastic.
pub(super) fn set_bend(m: f64, w: f64, t: f64, k: f64, n: f64, e: f64) -> (f64, f64) {
    let elastic = m / (e * w * t.powi(3) / 12.0);
    // Moment of the power law: 2 w K κⁿ (t/2)^(n+2) / (n+2).
    let plastic = (m * (n + 2.0) / (2.0 * w * k * (0.5 * t).powf(n + 2.0))).powf(1.0 / n);
    let loaded = elastic.max(plastic);
    (loaded - elastic, loaded)
}

/// Body with elliptic sections along a curve in the plane `x`, `y`.
fn spoon_body(long: f64, bend: impl Fn(f64) -> f64) -> Surf {
    let n = 420;
    let ds = long / n as f64;
    let mut line = Vec::with_capacity(n + 1);
    // From the tip of the bowl back to the handle, so that the bowl stays put.
    let (mut p, mut a) = (v(0.0, 0.0, 0.0), 0.0f64);
    for i in (0..=n).rev() {
        let s = i as f64 * ds;
        line.push((s, p, a));
        // A spoon is not flat: the neck lifts the handle.
        let own = -4.3 * (-((s / long - 0.72) / 0.045).powi(2)).exp() * 2.0
            + 2.6 * (-((s / long - 0.3) / 0.25).powi(2)).exp();
        a += (bend(s) - own * 1.6) * ds;
        p = p + v(a.cos(), a.sin(), 0.0) * ds;
    }
    let m = 56;
    let mut body = Surf::grid(m, n, true, |u, w| {
        let (s, p, a) = line[(w * n as f64).round() as usize];
        let (half, t, dish) = spoon(s, long);
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        let across = half * cos;
        let q = across / half;
        // Rounded edge, even thickness between.
        let up = 0.5 * t * sin.signum() * sin.abs().powf(0.45) - dish * (1.0 - q * q);
        p + v(-a.sin(), a.cos(), 0.0) * up + v(0.0, 0.0, across)
    });
    let low = body.v.iter().fold(f64::INFINITY, |m, p| m.min(p.y));
    body.map(|p| p - v(0.0, low, 0.0));
    body
}

/// Bend of the spoon along its length under a push of `force` (N) across the end of the handle: load and
/// what stays.
pub(super) fn spoon_bend(cx: &Cx, long: f64, force: f64, s: f64) -> Result<(f64, f64), String> {
    // Annealed 304 stainless steel: K 1275 MPa, n 0.45 (Kalpakjian & Schmid), E 193 GPa.
    let k = 1275.0e6 * cx.si("continuum.plasticity.yield.scale")?;
    let e = 193.0e9 * cx.si("continuum.elastic.modulus.scale")?;
    // The bowl is held.
    if s > 0.72 * long {
        return Ok((0.0, 0.0));
    }
    let (w, t, _) = spoon(s, long);
    let b = set_bend(force * s, 2.0 * w, t, k, 0.45, e);
    Ok((b.1, b.0))
}

pub(super) fn bent_spoon(cx: &Cx) -> Result<Parts, String> {
    let long = 1e-2 * cx.get("length");
    let force = cx.get("force");
    let table: Vec<f64> = (0..=500)
        .map(|i| spoon_bend(cx, long, force, long * f64::from(i) / 500.0).map(|b| b.1))
        .collect::<Result<_, _>>()?;
    let bent = spoon_body(long, |s| {
        table[((s / long * 500.0).round() as usize).min(500)]
    });
    let place = |mut s: Surf, turn: f64, to: V| {
        let (sin, cos) = turn.sin_cos();
        s.map(|p| to + v(p.x * cos + p.z * sin, p.y, -p.x * sin + p.z * cos));
        s
    };
    let mut both = place(bent, -0.35, v(-0.075, 0.0, 0.0));
    both.add(place(
        spoon_body(long, |_| 0.0),
        -0.22,
        v(-0.095, 0.0, 0.058),
    ));
    Ok(vec![both.round(metal("Fe", 0.09)?)?].into())
}

/// Mean width of a grain (m) after `hours` at `celsius`.
pub(super) fn grain_size(cx: &Cx, celsius: f64, hours: f64) -> Result<f64, String> {
    // Boundaries move faster when hot. Mobility fitted to grains of millimetres after a long anneal near
    // the melting point, activation energy of boundary diffusion in copper 104 kJ/mol (unverified).
    let mobility = arrhenius_rate(
        1.6e-7 * cx.si("continuum.metallurgy.grain_growth_mobility_scale")?,
        1.04e5,
        cx.gas_constant()?,
        Temperature::new(273.15 + celsius),
    )
    .map_err(text)?;
    let k = burke_turnbull_k(mobility, 0.6).map_err(text)?;
    Ok(
        grain_growth_diameter(Length::new(3.0e-5), k, 2.0, Time::new(3600.0 * hours))
            .map_err(text)?
            .value(),
    )
}

/// Rotation by chance, even over all orientations: columns are the axes of the crystal.
fn orientation(u: impl Fn(u32) -> f64) -> [V; 3] {
    let (a, b, c) = (u(0), 2.0 * PI * u(1), 2.0 * PI * u(2));
    let (r, s) = ((1.0 - a).sqrt(), a.sqrt());
    let (x, y, z, w) = (r * b.sin(), r * b.cos(), s * c.sin(), s * c.cos());
    [
        v(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ),
        v(
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
        ),
        v(
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
    ]
}

/// Mirror image of an orientation in the plane with the normal `n`.
pub(super) fn mirrored(axes: [V; 3], n: V) -> [V; 3] {
    axes.map(|a| a - n * (2.0 * a.dot(n)))
}

pub(super) fn metal_grains(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x6EA1);
    let half = 0.5e-3 * cx.get("side");
    let d = grain_size(cx, cx.get("temperature"), cx.get("hours"))?;
    let n = ((2.0 * half / d).ceil() as i64).max(1);
    if n > 260 {
        return Err("粒が小さすぎて見えない（1 辺に 260 個まで）".into());
    }
    // Twins take up the squeeze: their share follows from the shear of a twin.
    let squeeze = 1e-2 * cx.get("squeeze");
    let full = twin_shear_strain(Dimensionless::new(1.0), FCC_TWIN_SHEAR)
        .map_err(text)?
        .value();
    let at = |i: i64, j: i64| {
        let k = ((i + 1000) * 4000 + j + 1000) as u32;
        let u = |c| rng.uniform_f64(k, 0, c);
        let h = 2.0 * half / n as f64;
        [
            -half + (i as f64 + 0.5 + 0.92 * (u(0) - 0.5)) * h,
            -half + (j as f64 + 0.5 + 0.92 * (u(1) - 0.5)) * h,
        ]
    };
    let up = v(0.0, 1.0, 0.0);
    let high = 0.006;
    // The acid leaves terraces along the cube faces of each crystal. Together they shine like a face
    // that leans towards the nearest of them.
    let lean = |axes: [V; 3]| {
        let best = axes
            .into_iter()
            .map(|a| if a.y < 0.0 { a * -1.0 } else { a })
            .max_by(|a, b| a.y.total_cmp(&b.y))
            .unwrap_or(up);
        (up + (best - up * best.y) * 0.42).normalized()
    };
    let mut faces = Surf::default();
    let mut put = |p: &[[f64; 2]], normal: V, sink: f64| {
        // Terraces: strips of the leaning face, each as high as the one before.
        let slope = [-normal.x / normal.y, normal.z / normal.y];
        let steep = slope[0].hypot(slope[1]).max(1e-9);
        let along = [slope[0] / steep, slope[1] / steep];
        let (lo, hi) = p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, q| {
            let s = q[0] * along[0] + q[1] * along[1];
            (m.0.min(s), m.1.max(s))
        });
        if p.len() < 3 {
            return;
        }
        let strips = ((hi - lo) / 1.2e-4).ceil().max(1.0);
        let wide = (hi - lo) / strips;
        for k in 0..strips as usize {
            let from = lo + k as f64 * wide;
            let q = cut(&cut(p, along, from), [-along[0], -along[1]], -(from + wide));
            let s = faces.v.len() as u32;
            for q in &q {
                let up = (q[0] * along[0] + q[1] * along[1] - from) * steep;
                faces.v.push(v(q[0], high - sink - 5e-5 + up, -q[1]));
            }
            for i in 1..q.len().saturating_sub(1) as u32 {
                faces.push(s, s + i, s + i + 1);
            }
        }
    };
    for i in -1..=n {
        for j in -1..=n {
            let c = at(i, j);
            let mut cell = vec![[-half, -half], [half, -half], [half, half], [-half, half]];
            for di in -3..=3 {
                for dj in -3..=3 {
                    if (di, dj) == (0, 0) {
                        continue;
                    }
                    let o = at(i + di, j + dj);
                    let m = [c[0] - o[0], c[1] - o[1]];
                    let l = m[0].hypot(m[1]).max(1e-12);
                    let m = [m[0] / l, m[1] / l];
                    let mid = [0.5 * (c[0] + o[0]), 0.5 * (c[1] + o[1])];
                    // The acid eats the boundary first: a groove of some micrometres.
                    cell = cut(
                        &cell,
                        m,
                        m[0] * mid[0] + m[1] * mid[1] + 0.006 * d.min(2e-3),
                    );
                    if cell.is_empty() {
                        break;
                    }
                }
            }
            if cell.len() < 3 {
                continue;
            }
            let k = ((i + 1000) * 4000 + j + 1000) as u32;
            let u = |c| rng.uniform_f64(k, 1, c);
            let axes = orientation(u);
            let sink = 2.0e-6 * u(3);
            // Twin plane {111} with the most shear (Schmid) under a squeeze along `x`.
            let load = v(1.0, 0.0, 0.0);
            let mut best = (0.0, up);
            for s in 0..4 {
                let g = |b: i32| if s >> b & 1 == 1 { -1.0 } else { 1.0 };
                let normal = (axes[0] + axes[1] * g(0) + axes[2] * g(1)).normalized();
                let c = normal.dot(load).abs();
                let m = c * (1.0 - c * c).sqrt();
                if m > best.0 {
                    best = (m, normal);
                }
            }
            let (schmid, plane) = best;
            // Strain along the load is the Schmid factor times the shear.
            let share = (squeeze / (schmid.max(0.1) * full)).min(0.5) * (0.4 + 1.2 * u(4));
            let trace = [plane.x, -plane.z];
            let l = trace[0].hypot(trace[1]);
            if share < 0.01 || l < 0.3 {
                put(&cell, lean(axes), sink);
                continue;
            }
            let trace = [trace[0] / l, trace[1] / l];
            let (lo, hi) = cell
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |m, q| {
                    let s = q[0] * trace[0] + q[1] * trace[1];
                    (m.0.min(s), m.1.max(s))
                });
            let twin = lean(mirrored(axes, plane));
            let bands = 1 + (3.0 * u(5)) as u32;
            let mut from = lo;
            let slab = |a: f64, b: f64| cut(&cut(&cell, trace, a), [-trace[0], -trace[1]], -b);
            for b in 0..bands {
                let pitch = (hi - lo) / f64::from(bands);
                let wide = pitch * share * (0.6 + 0.8 * u(10 + b));
                let a = lo + pitch * (f64::from(b) + 0.15 + 0.6 * u(20 + b));
                put(&slab(from, a), lean(axes), sink);
                put(&slab(a, (a + wide).min(hi)), twin, sink);
                from = (a + wide).min(hi);
            }
            put(&slab(from, hi), lean(axes), sink);
        }
    }
    let block = Surf::block(
        v(-half - 2e-4, 0.0, -half - 2e-4),
        v(half + 2e-4, high - 9e-5, half + 2e-4),
        2.5e-4,
    );
    Ok(vec![
        faces.with(metal("Cu", 0.14)?)?,
        block.with(metal("Cu", 0.32)?)?,
    ]
    .into())
}

/// Depth (m) of a crack in a shaft of the thickness `wide` at the end of each day of `cycles` turns, until
/// the rest breaks: `da/dN = C ΔK^m`.
pub(super) fn beach_marks(
    first: f64,
    wide: f64,
    stress: f64,
    cycles: f64,
    tough: f64,
) -> Result<Vec<f64>, String> {
    // Ferrite and pearlite steels: 6.9e-12 m/cycle with ΔK in MPa √m, m = 3 (Barsom & Rolfe).
    let (c, m) = (6.9e-12, 3.0);
    let k = |a: f64| -> Result<f64, String> {
        // Round front: 2/π of a straight one.
        let k: StressIntensity = edge_crack_k(
            Pressure::new(stress),
            Length::new(a),
            Length::new(wide / 0.6 * 1.02),
        )
        .map_err(text)?;
        Ok(2.0 / PI * k.value())
    };
    let mut a = first;
    let mut out = vec![a];
    let steps = 60;
    for _ in 0..4000 {
        for _ in 0..steps {
            let x = k(a)?;
            if x >= tough || a >= 0.97 * wide {
                out.push(a);
                return Ok(out);
            }
            a += c * (x * 1e-6).powf(m) * cycles / f64::from(steps);
        }
        out.push(a.min(wide));
    }
    Ok(out)
}

pub(super) fn fatigue_surface(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let r = 0.5e-3 * cx.get("diameter");
    let tough = 1e6 * cx.get("toughness") * cx.si("continuum.fracture.toughness.scale")?;
    let marks = beach_marks(
        1.0e-3,
        2.0 * r,
        1e6 * cx.get("stress"),
        cx.get("cycles") * 1e3,
        tough,
    )?;
    let last = *marks.last().unwrap_or(&r);
    // Fronts are arcs about a point a little outside of the shaft, where the crack began (+z side).
    let away = 1.18 * r;
    let (near, far) = (away - r, away + r);
    let high = 0.03;
    let ripple = |a: f64| {
        // Height of a step at each mark, and how dark the band is.
        let i = marks.partition_point(|&m| m < a);
        let band = 0.5 + 0.5 * noise(seed + 3, v(i as f64 * 3.7, 0.0, 0.0), 1);
        (i, band)
    };
    let height = |x: f64, z: f64| {
        let (dx, dz) = (x, away - z);
        let a = dx.hypot(dz) - near;
        let t = ((a - last) / 6e-4).clamp(0.0, 1.0);
        let turn = dx.atan2(dz);
        let (_, band) = ripple(a);
        let fine = 2.2e-5 * band
            + 1.6e-5 * noise(seed, v(x, 0.0, z) * 1500.0, 3)
            + 2.5e-4 * noise(seed + 1, v(x, 0.0, z) * 90.0, 2)
            // Steps where cracks that began side by side ran together.
            + 4e-5 * noise(seed + 2, v(30.0 * turn, 0.0, 0.0), 2) * (-a / (0.35 * r)).exp();
        let grains = 5.0e-4 * noise(seed + 5, v(x, 0.0, z) * 620.0, 5)
            // Ridges point back to where the break came from.
            + 4.0e-4 * noise(seed + 6, v(22.0 * turn, 60.0 * a, 0.0), 3);
        let edge = ((r - x.hypot(z)) / (0.1 * r)).clamp(0.0, 1.0);
        let lip = t * 0.9e-3 * (1.0 - edge).powi(2);
        high + fine * (1.0 - t) + t * (grains + lip)
    };
    let place = |rho: f64, u: f64| {
        let cos = ((rho * rho + away * away - r * r) / (2.0 * rho * away)).clamp(-1.0, 1.0);
        let b = cos.acos() * (2.0 * u - 1.0);
        let (x, z) = (rho * b.sin(), away - rho * b.cos());
        v(x, height(x, z), z)
    };
    let strip = |a: f64, b: f64, nw: usize| {
        Surf::grid(260, nw, false, |u, w| {
            place((near + a + (b - a) * w).min(far - 1e-7), u)
        })
    };
    // Bands darkened by the air to a different degree: the crack rested between the days.
    let mut bands = [Surf::default(), Surf::default(), Surf::default()];
    let mut from = 1e-6;
    for &m in &marks {
        let (_, band) = ripple(m - 1e-9);
        let rows = (((m - from) / 1.0e-4).ceil() as usize).clamp(1, 40);
        if m > from + 1e-9 {
            // A thin dark line where it stopped.
            let line = (0.22 * (m - from)).min(1.6e-4);
            bands[usize::from(band > 0.5)].add(strip(from, m - line, rows));
            bands[2].add(strip(m - line, m, 1));
        }
        from = m;
    }
    let rest = strip(last, 2.0 * r, 260);
    let side = Surf::grid(300, 40, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let (x, z) = (r * c, -r * s);
        let top = height(x, z);
        v(x, top * w, z)
    });
    let stain = |c: [f64; 3], alpha: f64| film(c, 2.2, alpha, 611);
    let [a, b, line] = bands;
    let mut parts = vec![
        rest.round(metal("Fe", 0.36)?)?,
        side.round(metal("Fe", 0.24)?)?,
    ];
    for (s, m) in [
        (a, stain([0.33, 0.305, 0.275], 0.3)?),
        (b, stain([0.23, 0.2, 0.17], 0.3)?),
        (line, stain([0.12, 0.095, 0.075], 0.35)?),
    ] {
        if !s.t.is_empty() {
            parts.push(s.round(m)?);
        }
    }
    Ok(parts.into())
}

/// Thin tarnish that hides the metal.
fn film(c: [f64; 3], index: f64, alpha: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: vec![
            rgb::reflectance(c.map(|x| 0.7 * x)),
            rgb::reflectance(c.map(|x| 1.25 * x)),
        ],
        tone: grain(0.5, (0.0, 1.0), vec![fractal([0.012; 3], 6, 0.5, seed)]),
        index,
        alpha: Grain::even(alpha),
        relief: None,
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Bends (1/m) of a paper clip along its wire: straight parts and half circles.
fn clip_bend(s: f64) -> f64 {
    // Lengths of the parts in mm: straight, half circle of radius r, ...
    let parts = [
        (22.0, 0.0),
        (PI * 3.2, 1.0 / 3.2),
        (27.0, 0.0),
        (PI * 4.0, 1.0 / 4.0),
        (34.0, 0.0),
        (PI * 4.9, 1.0 / 4.9),
        (25.0, 0.0),
    ];
    let mut left = s * 1e3;
    for (l, k) in parts {
        if left <= l {
            return k * 1e3;
        }
        left -= l;
    }
    0.0
}

/// Temperature of the wire (°C) after `t` seconds on the hot plate.
pub(super) fn wire_heat(cx: &Cx, t: f64) -> Result<f64, String> {
    // Time constant of a wire of 1 mm that lies on hot iron (order of magnitude, unverified).
    let hot = lumped_cooling(
        Temperature::new(293.15),
        Temperature::new(273.15 + cx.get("plate")),
        Time::new(4.0),
        Time::new(t),
    )
    .map_err(text)?;
    Ok(hot.value() - 273.15)
}

pub(super) fn shape_memory(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let r = 0.5e-3 * cx.get("wire");
    let long = (22.0 + 27.0 + 34.0 + 25.0 + PI * (3.2 + 4.0 + 4.9)) * 1e-3;
    let n = 1400;
    let ds = long / n as f64;
    let shift = cx.si("continuum.metallurgy.shape_memory_transition_shift")?;
    let start = 273.15 + cx.get("start") + shift;
    let done = reverse_fraction(
        Temperature::new(273.15 + wire_heat(cx, cx.time)?),
        Temperature::new(start),
        Temperature::new(start + cx.get("width")),
    )
    .map_err(text)?;
    // The bend put into the cold wire goes back as the crystals turn over.
    let most = 1e-2 * cx.get("strain");
    let left = residual_strain(Dimensionless::new(most), done)
        .map_err(text)?
        .value()
        / r;
    let line = |mix: f64, bend: f64, lift: f64| {
        let (mut p, mut a) = (v(0.0, 0.0, 0.0), 0.0f64);
        let mut out = vec![p];
        for i in 0..n {
            let s = i as f64 * ds;
            let q = v(s / 0.012, 0.0, 0.0);
            let turn = mix * clip_bend(s) + bend * noise(seed, q, 2) * 1.2;
            a += turn * ds;
            // Height of the wire above the plate: it stands off where it was bent by hand.
            let y = lift * (0.5 + 0.5 * noise(seed + 1, q * 0.4, 2));
            p = v(p.x + a.cos() * ds, y, p.z + a.sin() * ds);
            out.push(p);
        }
        out[0].y = out[1].y;
        let m = out.iter().fold(v(0.0, 0.0, 0.0), |m, p| m + *p) * (1.0 / out.len() as f64);
        out.iter()
            .map(|p| v(p.x - m.x, p.y + r + 0.0021, p.z - m.z))
            .collect::<Vec<V>>()
    };
    let share = (left * r / most.max(1e-9)).clamp(0.0, 1.0);
    // Bends of opposite sign cancel the trained shape as far as the strain reaches.
    let wire = line(1.0 - 0.82 * share, left, 0.007 * share);
    let mut body = Surf::tube(&wire, 20, |_| r);
    let (s, c) = 0.45f64.sin_cos();
    body.map(|p| v(p.x * c + p.z * s, p.y, -p.x * s + p.z * c));
    // Cast-iron griddle, warm but far from glowing.
    let plate = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.094, 0.0),
            (0.1, 0.004),
            (0.103, 0.013),
            (0.1015, 0.0145),
            (0.099, 0.0135),
            (0.0955, 0.0045),
            (0.092, 0.002),
            (0.0, 0.002),
        ],
        200,
    );
    let iron = Kit {
        tones: vec![
            rgb::reflectance([0.018; 3]),
            rgb::reflectance([0.045, 0.043, 0.041]),
        ],
        tone: grain(0.5, (0.0, 1.0), vec![fractal([0.03; 3], 6, 0.5, 621)]),
        index: 1.5,
        alpha: grain(0.36, (0.2, 0.6), vec![fractal([0.02; 3], 4, 0.12, 622)]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.0018; 3], 3, 3.5e-5, 623)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    Ok(vec![body.round(metal("Ti", 0.16)?)?, plate.round(iron)?].into())
}

/// Loss of the steel (m/s) right at the joint with copper, and the length (m) over which it falls off.
pub(super) fn galvanic(cx: &Cx) -> Result<(f64, f64), String> {
    // Air-saturated water at 25 °C: oxygen 0.25 mol/m³ with 2.0e-9 m²/s through a still layer of 0.5 mm.
    // Tafel data of iron and of oxygen on copper after Jones, *Principles and Prevention of Corrosion*
    // (orders of magnitude, unverified).
    let limit = oxygen_limiting_current_density(
        Quantity::new(2.0e-9),
        Quantity::new(0.25),
        Length::new(5e-4),
    )
    .map_err(text)?;
    // The copper lends its area to the reaction of the oxygen: twice as much current at the joint.
    let limit = Quantity::new(limit.value() * (1.0 + cx.get("copper")));
    let iron = TafelBranch {
        exchange_current_density: Quantity::new(1.0e-2),
        equilibrium_potential: Quantity::new(-0.62),
        tafel_slope: Quantity::new(0.06),
    };
    let oxygen = TafelBranch {
        exchange_current_density: Quantity::new(1.0e-6),
        equilibrium_potential: Quantity::new(0.4),
        tafel_slope: Quantity::new(0.12),
    };
    let mixed = mixed_potential_oxygen_limited(&iron, &oxygen, limit).map_err(text)?;
    let i = mixed.corrosion_current_density;
    let rate = thickness_loss_rate(i, Quantity::new(0.055_845), 2, Density::new(7874.0))
        .map_err(text)?
        .value()
        * cx.si("continuum.corrosion.rate.scale")?;
    // Reach of the current in a film of dew: √(σ d Rp) with the resistance of the reaction b/(2.3 i)
    // (Wagner 1951).
    let resistance = 0.12 / (std::f64::consts::LN_10 * i.value());
    let reach = (1e-3 * cx.get("salt") * 1e-3 * cx.get("film") * resistance).sqrt();
    Ok((rate, reach))
}

pub(super) fn corroded_pipe(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (rate, reach) = galvanic(cx)?;
    let time = cx.get("years")
        * 3.156e7
        * cx.get("wet")
        * 1e-2
        * cx.si("continuum.corrosion.exposure.scale")?;
    let own = 1.0 / (1.0 + cx.get("copper"));
    let loss = |x: f64| rate * time * (own + (1.0 - own) * (-x / reach).exp());
    let (r, y0, z0) = (0.0168, 1.2, 0.055);
    let long = 0.42;
    // Rust takes about three times the room of the iron that it was made from.
    let crust = |x: f64, a: f64| {
        let q = v(x, r * a.cos(), r * a.sin());
        let patch = 0.5 + 0.9 * noise(seed, q * 55.0, 5) + 0.35 * noise(seed + 1, q * 420.0, 3);
        // Dew hangs at the bottom.
        let low = 1.0 - 0.3 * a.sin();
        2.0 * loss(x) * low * patch.max(0.06)
    };
    let (nu, nw) = (300, 900);
    let whole = Surf::grid(nu, nw, true, |u, w| {
        let a = 2.0 * PI * u;
        let x = long * w * w.sqrt();
        let c = crust(x, a);
        // Scale that breaks away leaves pits.
        let pit = noise(seed + 2, v(x, r * a.cos(), r * a.sin()) * 130.0, 4);
        let c = c.clamp(0.0, 0.0042)
            - if pit > 0.28 {
                0.55 * c.clamp(0.0, 3e-3)
            } else {
                0.0
            };
        let d = r + c;
        v(x + 0.021, y0 + d * a.sin(), z0 + d * a.cos())
    });
    // Zinc-free steel shows where the crust is thinner than what covers it.
    let mut kinds = [Surf::default(), Surf::default(), Surf::default()];
    let mut maps = vec![[u32::MAX; 3]; whole.v.len()];
    for t in &whole.t {
        let p = whole.v[t[0] as usize];
        let (x, a) = (p.x - 0.021, (p.y - y0).atan2(p.z - z0));
        let c = crust(x, a);
        let k = if c < 1.0e-5 {
            0
        } else if c < 4.5e-4 {
            1
        } else {
            2
        };
        let s = &mut kinds[k];
        let own = t.map(|i| {
            let e = &mut maps[i as usize][k];
            if *e == u32::MAX {
                *e = s.v.len() as u32;
                s.v.push(whole.v[i as usize]);
            }
            *e
        });
        s.t.push(own);
    }
    let along = |mut s: Surf, sign: f64, from: f64| {
        // From the axis `y` to `±x`.
        s.map(|p| v(from + sign * p.y, y0 + p.x * sign, z0 + p.z));
        s
    };
    // Copper tube, soldered into a brass-like union of copper alloy.
    let tube = along(
        Surf::lathe(&[(0.0, 0.0), (0.011, 0.0), (0.011, 0.45), (0.0, 0.45)], 120),
        -1.0,
        -0.018,
    );
    let socket = along(
        Surf::lathe(
            &[
                (0.0, 0.0),
                (0.0125, 0.0),
                (0.0132, 0.0006),
                (0.0132, 0.016),
                (0.0122, 0.0172),
                (0.0, 0.0172),
            ],
            120,
        ),
        -1.0,
        -0.004,
    );
    let mut nut = Surf::default();
    let hex: Vec<[f64; 2]> = (0..6)
        .map(|i| {
            let a = PI / 3.0 * f64::from(i) + 0.2;
            [0.0225 * a.cos(), 0.0225 * a.sin()]
        })
        .collect();
    nut.add(super::plate(&hex, 0.022));
    nut.map(|p| v(p.z + 0.009, y0 + p.x, z0 + p.y));
    let mut wall = Surf::default();
    wall.add(Surf::cuboid(v(-3.0, 0.0, -0.3), v(3.0, 3.0, 0.0)));
    // Clamps that hold the pipes.
    let mut clamps = Surf::default();
    for (x, q) in [(-0.17, 0.0118), (0.27, 0.0182)] {
        let ring = Surf::grid(60, 4, true, |u, w| {
            let a = 2.0 * PI * u;
            let (d, dx) = [
                (q, -0.007),
                (q + 0.0018, -0.007),
                (q + 0.0018, 0.007),
                (q, 0.007),
                (q, -0.007),
            ][(w * 4.0).round() as usize];
            v(x + dx, y0 + d * a.sin(), z0 + d * a.cos())
        });
        clamps.add(ring);
        clamps.add(Surf::block(
            v(x - 0.005, y0 - 0.005, 0.0),
            v(x + 0.005, y0 + 0.005, z0 - q),
            0.0008,
        ));
    }
    let [bare, thin, thick] = kinds;
    let mut parts = vec![
        // Years of air leave brown oxide on the copper.
        tube.round(film([0.30, 0.135, 0.07], 1.5, 0.22, 661)?)?,
        socket.round(film([0.27, 0.125, 0.07], 1.5, 0.3, 662)?)?,
        nut.with(film([0.24, 0.12, 0.065], 1.5, 0.34, 663)?)?,
        wall.with(stuff::plaster([0.6, 0.58, 0.53], 631)?)?,
        clamps.with(metal("Fe", 0.35)?)?,
    ];
    for (s, m) in [
        (bare, metal("Fe", 0.38)?),
        (
            thin,
            rust(&[[0.09, 0.04, 0.022], [0.21, 0.085, 0.035]], 2.0e-5, 641)?,
        ),
        (
            thick,
            rust(
                &[
                    [0.06, 0.026, 0.017],
                    [0.24, 0.085, 0.028],
                    [0.42, 0.18, 0.055],
                ],
                1.6e-4,
                651,
            )?,
        ),
    ] {
        if !s.t.is_empty() {
            parts.push(s.round(m)?);
        }
    }
    Ok(parts.into())
}

/// Loose rust: goethite and lepidocrocite from yellow-brown to dark brown (colours by eye, unverified).
fn rust(tones: &[[f64; 3]], rough: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: tones.iter().map(|&c| rgb::reflectance(c)).collect(),
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.012; 3], 7, 0.55, seed),
                term(Pattern::GrainTone, 0.0006, 0.3, seed + 1),
            ],
        ),
        index: 1.6,
        alpha: Grain::even(0.75),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.0016; 3], 4, rough, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Volume (m³) of the half of a pulled bar.
#[cfg(test)]
pub(super) fn half_volume(shape: &[(f64, f64)]) -> f64 {
    shape
        .windows(2)
        .map(|w| PI * w[0].1.powi(2) * (w[1].0 - w[0].0))
        .sum()
}
