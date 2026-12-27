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

/// Tumbler of the inner radius `r` with a wall `wall`, a bottom `base` thick and the height `high`.
pub(super) fn tumbler(r: f64, wall: f64, base: f64, high: f64) -> Surf {
    Surf::lathe(
        &[
            (0.0, 0.0),
            (r + wall - 0.001, 0.0),
            (r + wall, 0.001),
            (r + wall, high),
            (r + 0.5 * wall, high + 0.0008),
            (r, high),
            (r, base + 0.002),
            (r - 0.002, base),
            (0.0, base),
        ],
        120,
    )
}

/// Liquid that fills a tumbler of [`tumbler`] up to `level`, a hair inside of the glass, without
/// its top.
pub(super) fn contents(r: f64, base: f64, level: f64) -> Surf {
    let gap = 2e-5;
    Surf::lathe(
        &[
            (0.0, base + gap),
            (r - 0.002, base + gap),
            (r - gap, base + 0.002),
            (r - gap, level),
        ],
        120,
    )
}

/// Level disc of the radius `r` at the height `y`, facing up, without the triangles whose middle
/// is in `hole`.
pub(super) fn surface(r: f64, y: f64, hole: impl Fn(f64, f64) -> bool) -> Surf {
    let mut s = Surf::grid(160, 60, true, |u, w| {
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        v(r * w * cos, y, -r * w * sin)
    });
    let v = s.v.clone();
    s.t.retain(|t| {
        let m = (v[t[0] as usize] + v[t[1] as usize] + v[t[2] as usize]) * (1.0 / 3.0);
        !hole(m.x, m.z)
    });
    s.t.iter_mut().for_each(|t| t.swap(1, 2));
    s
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
            (0.0004, 0.016),
            (0.0004, column(celsius)),
            (0.0, column(celsius)),
        ],
        24,
    );
    red.map(at);
    // White enamel stripe behind the bore, with the scale printed on it.
    let mut stripe = Surf::cuboid(v(-0.0013, 0.016, -0.0016), v(0.0013, 0.29, -0.0011));
    stripe.map(at);
    let mut ticks = Surf::default();
    for d in -10..=110 {
        let long = if d % 10 == 0 {
            0.0011
        } else if d % 5 == 0 {
            0.0008
        } else {
            0.0005
        };
        let h = column(f64::from(d));
        ticks.add(Surf::cuboid(
            v(0.0005, h - 0.00012, -0.00112),
            v(0.0005 + long, h + 0.00012, -0.00105),
        ));
    }
    ticks.map(at);
    let tinted = crate::spectrum(&[(400.0, 0.04), (560.0, 0.03), (600.0, 0.35), (700.0, 0.6)])?;
    let mut out = match water {
        Some(level) => split(glass, level, in_water("N-BK7")?, clear("N-BK7")?)?,
        None => vec![glass.round(clear("N-BK7")?)?],
    };
    out.push(red.round(Material::lambertian(tinted))?);
    out.push(stripe.with(matte([0.8, 0.8, 0.78]))?);
    out.push(ticks.with(matte([0.02, 0.02, 0.02]))?);
    Ok(out)
}
