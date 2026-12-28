//! Street of a town after sunset in the rain, seen from a room.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_optmat::dispersion::Glass;

use crate::shapes::{Surf, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::surfaces::matte;
use crate::{Cx, rgb};

/// Clear body with a smooth face.
pub(super) fn clear_body(glass: Glass) -> Material {
    Material::surface(SpectralSurface::Dielectric {
        glass,
        alpha: 0.0,
        exterior: None,
        scattering: Scattering::Single,
    })
}

/// Light with the hue `c` and about `nits` cd/m² (for white; `683 lm/W ∫ V D65/100 dλ` = 7.3e-5).
pub(super) fn shine(c: [f64; 3], nits: f64) -> Spectrum {
    let r = rgb::reflectance(c);
    rgb::sampled(move |l| 1.37e4 * nits * r.eval(l) * rgb::d65(l) / 100.0)
}

fn lamp(c: [f64; 3], nits: f64) -> Material {
    matte([0.0; 3]).with_emission_spectrum(shine(c, nits))
}

/// Warm light of lamps.
const WARM: [f64; 3] = [1.0, 0.52, 0.14];

fn ball(c: crate::shapes::V, r: f64) -> Surf {
    let profile: Vec<(f64, f64)> = (0..=10)
        .map(|k| {
            let (s, c) = (PI * f64::from(k) / 10.0).sin_cos();
            (r * s, -r * c)
        })
        .collect();
    let mut s = Surf::lathe(&profile, 20);
    s.map(|p| p + c);
    s
}

pub(super) fn street(cx: &Cx) -> Result<Vec<Primitive>, String> {
    let rng = Rng::new(5085, 0x57EE);
    let mut out = Vec::new();
    // Overcast sky after sunset: about `dusk` cd/m² overhead, brighter and paler low in the west, which
    // lies behind the houses (shares unverified).
    let dusk = cx.get("dusk");
    let far = 400.0;
    let zones = 9;
    for k in 0..zones {
        let at = |i: f64| 0.5 * PI * (i / f64::from(zones)).powf(1.4);
        let (a, b) = (at(f64::from(k)), at(f64::from(k + 1)));
        let mid = 0.5 * (a + b);
        let low = (1.0 - mid / 0.9).max(0.0);
        let zone = Surf::grid(48, 2, true, |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let e = a + (b - a) * w;
            v(
                far * e.cos() * c,
                far * e.sin() - if k == 0 { 30.0 * (1.0 - w) } else { 0.0 },
                far * e.cos() * s,
            )
        });
        let hue = [0.28 + 0.42 * low, 0.42 + 0.22 * low, 0.80 - 0.05 * low];
        out.push(zone.with(lamp(hue, dusk * (1.0 + 1.6 * low * low)))?);
    }
    // Wet asphalt and pavement: water fills the pores and leaves a smooth face over the dark stone.
    let wet = |light: f64, seed| {
        Kit {
            tones: [0.022, 0.045, 0.075]
                .iter()
                .map(|k| rgb::reflectance([k * light, k * light, 1.04 * k * light]))
                .collect(),
            tone: grain(0.5, (0.0, 1.0), vec![fractal([0.6; 3], 6, 0.6, seed)]),
            index: 1.33,
            alpha: grain(
                0.12,
                (0.02, 0.4),
                vec![fractal([1.8; 3], 5, 0.16, seed + 1)],
            ),
            relief: None,
            through: 0.0,
            lying: true,
        }
        .made()
    };
    let half = 3.6;
    let front = 6.4;
    let road = Surf::cuboid(v(-half, -0.3, -130.0), v(half, 0.0, 3.0));
    out.push(road.with(wet(1.0, 5101)?)?);
    let mut paths = Surf::cuboid(v(-60.0, -0.3, -130.0), v(-half, 0.13, 3.0));
    paths.add(Surf::cuboid(v(half, -0.3, -130.0), v(60.0, 0.13, 3.0)));
    out.push(paths.with(wet(2.2, 5103)?)?);

    // Houses on both sides and one across the end.
    let mut faces = [Surf::default(), Surf::default(), Surf::default()];
    let mut dark = Surf::default();
    let mut lit: Vec<Surf> = vec![Surf::default(); 4];
    let mut shops: Vec<Surf> = vec![Surf::default(); 4];
    for side in [-1.0, 1.0] {
        let mut z = if side < 0.0 { -2.0 } else { -4.0 };
        let mut n = 0u32;
        while z > -112.0 {
            let set = 10 + u32::from(side > 0.0);
            let u = |k| rng.uniform_f64(n, set, k);
            let wide = 6.0 + 7.0 * u(0);
            let floors = 2 + (3.4 * u(1)) as u32;
            let high = 3.6 + 3.0 * f64::from(floors);
            let deep = front + 0.5 * u(2);
            let (x0, x1) = (side * deep, side * (deep + 11.0));
            faces[(u(3) * 3.0) as usize % 3].add(Surf::cuboid(
                v(x0.min(x1), 0.0, z - wide + 0.05),
                v(x0.max(x1), high, z),
            ));
            let quad = |into: &mut Surf, z0: f64, z1: f64, y0: f64, y1: f64| {
                let x = side * (deep - 0.02);
                let mut q = Surf::grid(1, 1, false, |a, b| {
                    v(x, y0 + (y1 - y0) * b, z0 + (z1 - z0) * a)
                });
                if side > 0.0 {
                    q.t.iter_mut().for_each(|t| t.swap(1, 2));
                }
                q.t.iter_mut().for_each(|t| t.swap(1, 2));
                into.add(q);
            };
            let shop = u(4);
            if shop < 0.75 {
                quad(
                    &mut shops[(u(5) * 4.0) as usize % 4],
                    z - 0.8,
                    z - wide + 1.0,
                    0.7,
                    2.7,
                );
            }
            let across = (wide / 2.3) as u32;
            let pitch = wide / f64::from(across);
            for i in 0..across {
                for j in 0..floors {
                    let u = |k| rng.uniform_f64(n * 64 + i, 100 * set + j, k);
                    let zc = z - pitch * (f64::from(i) + 0.5);
                    let y = 4.3 + 3.0 * f64::from(j);
                    let into = if u(0) < 0.36 {
                        &mut lit[(u(1) * 4.0) as usize % 4]
                    } else {
                        &mut dark
                    };
                    quad(into, zc + 0.55, zc - 0.55, y, y + 1.5);
                }
            }
            z -= wide;
            n += 1;
        }
    }
    faces[1].add(Surf::cuboid(v(-26.0, 0.0, -136.0), v(26.0, 15.0, -124.0)));
    for i in 0..9 {
        for j in 0..4 {
            let u = |k| rng.uniform_f64(900 + i, j, k);
            let (x, y) = (-10.0 + 2.5 * f64::from(i), 1.4 + 3.2 * f64::from(j));
            let q = Surf::grid(1, 1, false, |a, b| v(x + 1.3 * a, y + 1.6 * b, -123.9));
            if u(0) < 0.5 {
                lit[(u(1) * 4.0) as usize % 4].add(q);
            } else {
                dark.add(q);
            }
        }
    }
    for (k, (f, c)) in faces
        .into_iter()
        .zip([[0.30, 0.25, 0.21], [0.21, 0.13, 0.10], [0.36, 0.35, 0.33]])
        .enumerate()
    {
        out.push(f.with(stuff::plaster(c, 5110 + 4 * k as u32)?)?);
    }
    out.push(dark.with(stuff::glaze([0.02, 0.022, 0.025], 0.03, 5130)?)?);
    // Rooms with curtains, 100-300 cd/m², and shop windows, 200-900 cd/m² (unverified).
    for (k, s) in lit.into_iter().enumerate() {
        let hue = [
            WARM,
            [1.0, 0.72, 0.40],
            [1.0, 0.55, 0.20],
            [0.95, 0.90, 0.75],
        ][k];
        out.push(s.with(lamp(hue, [180.0, 110.0, 70.0, 230.0][k]))?);
    }
    for (k, s) in shops.into_iter().enumerate() {
        let hue = [
            [1.0, 0.80, 0.52],
            [0.95, 0.95, 0.88],
            [1.0, 0.45, 0.30],
            [0.45, 0.85, 0.80],
        ][k];
        out.push(s.with(lamp(hue, [420.0, 600.0, 220.0, 260.0][k]))?);
    }

    // Street lamps: opal globes of 45 cm on posts, 6500 lm each: `L = Φ / (π · 4 π r²)`.
    let mut globes = Surf::default();
    let mut posts = Surf::default();
    for k in 0..7 {
        for side in [-1.0, 1.0] {
            let z = -7.0 - 17.0 * f64::from(k) - if side > 0.0 { 8.0 } else { 0.0 };
            let x = side * 4.3;
            globes.add(ball(v(x, 4.7, z), 0.225));
            posts.add(Surf::tube(&[v(x, 0.0, z), v(x, 4.48, z)], 10, |_| 0.05));
        }
    }
    out.push(globes.with(lamp(WARM, 6500.0 / (4.0 * PI * PI * 0.225 * 0.225)))?);
    // Traffic light at the crossing: 20 cm lamps.
    let mut black = Surf::default();
    let face = |c: crate::shapes::V, r: f64| {
        Surf::grid(20, 1, true, |a, b| {
            let (s, k) = (2.0 * PI * a).sin_cos();
            c + v(r * b * k, r * b * s, 0.0)
        })
    };
    let turned = |mut s: Surf| {
        s.t.iter_mut().for_each(|t| t.swap(1, 2));
        s
    };
    let both = |c, r| {
        let mut s = face(c, r);
        s.add(turned(face(c, r)));
        s
    };
    black.add(Surf::cuboid(v(3.62, 2.5, -34.2), v(3.98, 3.5, -34.0)));
    posts.add(Surf::tube(
        &[v(3.8, 0.0, -34.1), v(3.8, 2.6, -34.1)],
        10,
        |_| 0.06,
    ));
    out.push(both(v(3.8, 2.67, -33.98), 0.10).with(lamp([0.05, 1.0, 0.62], 4000.0))?);
    black.add(Surf::cuboid(v(-3.98, 2.5, -41.2), v(-3.62, 3.5, -41.0)));
    posts.add(Surf::tube(
        &[v(-3.8, 0.0, -41.1), v(-3.8, 2.6, -41.1)],
        10,
        |_| 0.06,
    ));
    out.push(both(v(-3.8, 3.32, -40.98), 0.10).with(lamp([1.0, 0.05, 0.02], 4000.0))?);
    // Cars: they come on the left with dipped lamps and go on the right.
    let mut heads = Surf::default();
    let mut tails = Surf::default();
    for (x, z, comes) in [
        (-1.9, -22.0, true),
        (-1.8, -47.0, true),
        (1.7, -13.0, false),
        (1.9, -28.0, false),
        (1.8, -36.0, false),
        (-1.8, -70.0, true),
    ] {
        black.add(Surf::block(
            v(x - 0.88, 0.30, z - 4.3),
            v(x + 0.88, 0.95, z),
            0.12,
        ));
        black.add(Surf::block(
            v(x - 0.74, 0.90, z - 3.4),
            v(x + 0.74, 1.45, z - 1.1),
            0.25,
        ));
        for s in [-0.64, 0.64] {
            if comes {
                heads.add(both(v(x + s, 0.68, z + 0.02), 0.11));
            } else {
                tails.add(both(v(x + s, 0.82, z + 0.02), 0.075));
            }
        }
    }
    // Above the cut-off a dipped lamp shows some 10⁴ cd/m² (unverified).
    out.push(heads.with(lamp([1.0, 0.95, 0.86], 12_000.0))?);
    out.push(tails.with(lamp([1.0, 0.04, 0.02], 2500.0))?);
    out.push(black.round(stuff::glaze([0.03, 0.032, 0.036], 0.05, 5140)?)?);
    out.push(posts.with(matte([0.03; 3]))?);
    Ok(out)
}
