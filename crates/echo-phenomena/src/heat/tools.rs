//! Glassware and thermometers that the entries share.

use std::f64::consts::PI;

use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};

use crate::library;
use crate::shapes::{Surf, V, v};
use crate::surfaces::{clear, matte};

/// Clear body of the library whose outside is water.
pub(super) fn in_water(id: &str) -> Result<Material, String> {
    Ok(Material::surface(SpectralSurface::Dielectric {
        glass: library::clear(id)?,
        alpha: 0.0,
        exterior: Some(library::clear("water")?),
        scattering: Scattering::Single,
    }))
}

/// The triangles of `s` with their middle below `y` get `below`, the others `above`.
pub(super) fn split(
    s: Surf,
    y: f64,
    below: Material,
    above: Material,
) -> Result<Vec<Primitive>, String> {
    let (mut lo, mut hi) = (Surf::default(), Surf::default());
    lo.v.clone_from(&s.v);
    hi.v.clone_from(&s.v);
    for t in &s.t {
        let m = (s.v[t[0] as usize].y + s.v[t[1] as usize].y + s.v[t[2] as usize].y) / 3.0;
        if m < y {
            lo.t.push(*t);
        } else {
            hi.t.push(*t);
        }
    }
    let mut out = Vec::new();
    for (part, material) in [(lo, below), (hi, above)] {
        if !part.t.is_empty() {
            out.push(part.round(material)?);
        }
    }
    Ok(out)
}

/// Rounded cube of the half side `half` about the origin: the superellipsoid
/// `|x|ᵉ + |y|ᵉ + |z|ᵉ = halfᵉ`; a large `e` gives sharp edges.
pub(super) fn rounded_cube(half: f64, e: f64, n: usize) -> Surf {
    let mut s = Surf::default();
    for axis in 0..3 {
        for sign in [1.0, -1.0] {
            let face = Surf::grid(n, n, false, |u, w| {
                let (a, b) = (2.0 * u - 1.0, 2.0 * w - 1.0);
                let (a, b) = if sign > 0.0 { (a, b) } else { (b, a) };
                let mut p = [0.0; 3];
                p[axis] = sign;
                p[(axis + 1) % 3] = a;
                p[(axis + 2) % 3] = b;
                let norm = p
                    .iter()
                    .map(|c: &f64| c.abs().powf(e))
                    .sum::<f64>()
                    .powf(1.0 / e);
                v(p[0], p[1], p[2]) * (half / norm)
            });
            s.add(face);
        }
    }
    s
}

/// Capillary length of water at 0 °C, m: `√(γ/ρg)` with 75.6 mN/m.
pub(super) const CAPILLARY: f64 = 2.78e-3;

/// Height that water climbs at an upright wall which it meets at the angle `contact` (radians).
pub(super) fn climb(contact: f64) -> f64 {
    CAPILLARY * (2.0 * (1.0 - contact.sin())).sqrt()
}

/// Straight tumbler of the inner radius `r` with a wall `wall`, a bottom `base` thick and the height
/// `high`, wet inside up to `edge`: the glass itself, and the face between water and glass, with no air
/// between them.
pub(super) fn tumbler(
    r: f64,
    wall: f64,
    base: f64,
    high: f64,
    edge: f64,
) -> Result<Vec<Primitive>, String> {
    let round = 0.004;
    let turn = |k: i32, n: f64| (0.5 * PI * f64::from(k) / n).sin_cos();
    let mut inner = vec![(0.0, base)];
    inner.extend((0..=8).map(|k| {
        let (s, c) = turn(k, 8.0);
        (r - round + round * s, base + round - round * c)
    }));
    inner.push((r, edge));
    // Pressed foot with a hollow under it, rolled rim.
    let out = r + wall;
    let mut shell = vec![(0.0, 0.0022), (0.55 * r, 0.0014), (0.8 * r, 0.0)];
    shell.extend((0..=6).map(|k| {
        let (s, c) = turn(k, 6.0);
        (out - 0.003 + 0.003 * s, 0.003 - 0.003 * c)
    }));
    shell.push((out, high));
    shell.extend((1..8).map(|k| {
        let (s, c) = turn(2 * k, 8.0);
        (r + 0.5 * wall * (1.0 + c), high + 0.5 * wall * s)
    }));
    shell.extend([(r, high), (r, edge)]);
    let water = Material::surface(SpectralSurface::Dielectric {
        glass: library::clear("water")?,
        alpha: 0.0,
        exterior: Some(library::clear("N-BK7")?),
        scattering: Scattering::Single,
    });
    Ok(vec![
        Surf::lathe(&shell, 180).round(clear("N-BK7")?)?,
        Surf::lathe(&inner, 180).round(water)?,
    ])
}

/// Surface of water within the radius `r`, facing up, at `height(x, z)`; triangles whose middle is in
/// `hole` are left out.
pub(super) fn surface(r: f64, height: impl Fn(f64, f64) -> f64, hole: impl Fn(V) -> bool) -> Surf {
    let mut s = Surf::grid(320, 150, true, |u, w| {
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        // Finer towards the wall, where the surface bends.
        let q = r * (1.0 - (1.0 - w).powf(1.35));
        v(q * cos, 0.0, -q * sin)
    });
    s.map(|p| v(p.x, height(p.x, p.z), p.z));
    let v = s.v.clone();
    s.t.retain(|t| !hole((v[t[0] as usize] + v[t[1] as usize] + v[t[2] as usize]) * (1.0 / 3.0)));
    s.t.iter_mut().for_each(|t| t.swap(1, 2));
    s
}

/// Strokes of a digit in a box one wide and two high, as polylines.
fn strokes(digit: u8) -> &'static [&'static [[f64; 2]]] {
    match digit {
        b'0' => &[&[
            [0.3, 0.0],
            [0.0, 0.5],
            [0.0, 1.5],
            [0.3, 2.0],
            [0.7, 2.0],
            [1.0, 1.5],
            [1.0, 0.5],
            [0.7, 0.0],
            [0.3, 0.0],
        ]],
        b'1' => &[&[[0.2, 1.5], [0.6, 2.0], [0.6, 0.0]]],
        b'2' => &[&[
            [0.0, 1.5],
            [0.3, 2.0],
            [0.8, 2.0],
            [1.0, 1.4],
            [0.0, 0.0],
            [1.0, 0.0],
        ]],
        b'3' => &[&[
            [0.0, 1.8],
            [0.5, 2.0],
            [1.0, 1.5],
            [0.4, 1.05],
            [1.0, 0.5],
            [0.5, 0.0],
            [0.0, 0.2],
        ]],
        b'4' => &[&[[0.8, 0.0], [0.8, 2.0], [0.0, 0.6], [1.0, 0.6]]],
        b'5' => &[&[
            [0.9, 2.0],
            [0.1, 2.0],
            [0.0, 1.1],
            [0.7, 1.2],
            [1.0, 0.6],
            [0.6, 0.0],
            [0.0, 0.1],
        ]],
        b'6' => &[&[
            [0.8, 2.0],
            [0.1, 1.1],
            [0.0, 0.5],
            [0.4, 0.0],
            [1.0, 0.4],
            [0.8, 1.0],
            [0.1, 0.9],
        ]],
        b'7' => &[&[[0.0, 2.0], [1.0, 2.0], [0.4, 0.0]]],
        b'8' => &[&[
            [0.5, 1.05],
            [0.05, 1.5],
            [0.5, 2.0],
            [0.95, 1.5],
            [0.5, 1.05],
            [0.0, 0.5],
            [0.5, 0.0],
            [1.0, 0.5],
            [0.5, 1.05],
        ]],
        b'9' => &[&[
            [0.2, 0.0],
            [0.9, 0.9],
            [1.0, 1.5],
            [0.6, 2.0],
            [0.0, 1.6],
            [0.2, 1.0],
            [0.9, 1.1],
        ]],
        _ => &[&[[0.1, 1.0], [0.9, 1.0]]],
    }
}

/// Length of a liquid thermometer, m.
pub(super) const THERMOMETER: f64 = 0.30;
/// Radius of its stem, m.
pub(super) const STEM: f64 = 0.0035;

/// Height of the top of the column over the foot of the thermometer at `celsius`: −10 °C at
/// 23 mm, 2 mm per degree (a common laboratory thermometer of −10 to 110 °C).
pub(super) fn column(celsius: f64) -> f64 {
    0.023 + 0.002 * (celsius.clamp(-12.0, 112.0) + 10.0)
}

/// Spirit thermometer from `foot` along `along` (unit) with its scale towards `front`, reading
/// `celsius`. The glass below `water` (a height) touches water.
pub(super) fn thermometer(
    foot: V,
    along: V,
    front: V,
    celsius: f64,
    water: Option<f64>,
) -> Result<Vec<Primitive>, String> {
    let y = along.normalized();
    let z = (front - y * front.dot(y)).normalized();
    let x = y.cross(z);
    let at = move |p: V| foot + x * p.x + y * p.y + z * p.z;
    let mut glass = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.0018, 0.0006),
            (0.0027, 0.003),
            (0.0028, 0.014),
            (STEM, 0.019),
            (STEM, THERMOMETER - 0.003),
            (0.0025, THERMOMETER - 0.0005),
            (0.0, THERMOMETER),
        ],
        40,
    );
    glass.map(at);
    let mut red = Surf::lathe(
        &[
            (0.0, 0.0015),
            (0.0021, 0.003),
            (0.0021, 0.013),
            (0.0005, 0.016),
            (0.0005, column(celsius)),
            (0.0, column(celsius)),
        ],
        24,
    );
    red.map(at);
    // White enamel behind the bore, bent with the glass.
    let back = Surf::grid(8, 1, false, |a, b| {
        let (sin, cos) = (1.1 * (2.0 * a - 1.0)).sin_cos();
        let q = STEM - 5e-4;
        v(-q * sin, 0.020 + 0.274 * b, -q * cos)
    });
    let mut stripe = back.clone();
    // Its other side, for who looks from behind.
    let mut rear = back;
    rear.t.iter_mut().for_each(|t| t.swap(1, 2));
    rear.map(|p| v(p.x * 1.02, p.y, p.z * 1.02));
    stripe.add(rear);
    stripe.map(at);
    // Black print on the front of the glass, burnt in.
    let mut ticks = Surf::default();
    let mut line = |a: [f64; 2], b: [f64; 2], w: f64| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy).max(1e-9);
        let (tx, ty) = (dx / l * 0.5 * w, dy / l * 0.5 * w);
        let on = |x: f64, y: f64| v(x, y, ((STEM + 1.5e-5).powi(2) - x * x).max(0.0).sqrt());
        ticks.add(Surf::grid(4, 1, false, |u, q| {
            let (x, y) = (
                a[0] - tx + (dx + 2.0 * tx) * u,
                a[1] - ty + (dy + 2.0 * ty) * u,
            );
            let q = 2.0 * q - 1.0;
            on(x - ty * q, y + tx * q)
        }));
    };
    for d in -10i32..=110 {
        let long = match d {
            _ if d % 10 == 0 => 0.0020,
            _ if d % 5 == 0 => 0.0015,
            _ => 0.0010,
        };
        let h = column(f64::from(d));
        line([0.0005, h], [0.0005 + long, h], 1.7e-4);
        if d % 10 == 0 {
            let text = d.to_string();
            let (wide, gap) = (6.0e-4, 2.6e-4);
            let whole = text.len() as f64 * (wide + gap) - gap;
            for (k, c) in text.bytes().enumerate() {
                let x0 = -5.5e-4 - whole + k as f64 * (wide + gap);
                for stroke in strokes(c) {
                    for p in stroke.windows(2) {
                        let m = |q: [f64; 2]| [x0 + wide * q[0], h + wide * (q[1] - 1.0)];
                        line(m(p[0]), m(p[1]), 1.5e-4);
                    }
                }
            }
        }
    }
    ticks.map(at);
    let tinted = crate::spectrum(&[(400.0, 0.04), (560.0, 0.03), (600.0, 0.35), (700.0, 0.6)])?;
    let mut out = match water {
        Some(level) => split(glass, level, in_water("N-BK7")?, clear("N-BK7")?)?,
        None => vec![glass.round(clear("N-BK7")?)?],
    };
    out.push(red.round(Material::lambertian(tinted))?);
    out.push(stripe.with(matte([0.84, 0.83, 0.78]))?);
    out.push(ticks.with(matte([0.02, 0.02, 0.02]))?);
    Ok(out)
}
