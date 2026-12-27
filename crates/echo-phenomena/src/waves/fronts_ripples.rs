//! Ripple tank: a lamp above a glass tray of water throws the waves on a frosted screen, by way of a
//! mirror under the tray. Crests gather the light and troughs spread it.
//!
//! The light on the screen is followed forwards from the lamp through the moving surface; the screen then
//! glows with it.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Acceleration, Density, Frequency, Length, Quantity, SpectralRadiance};
use echo_hydro::waves::dispersion::{
    FluidProperties, WaterDepth, angular_frequency, group_velocity, wavenumber_from_frequency,
};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};
use rayon::prelude::*;

use super::text;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{clear, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, rgb, stuff};

/// Half the width of the water, m.
const HALF: f64 = 0.12;
/// Height of the water surface, m.
const LEVEL: f64 = 0.46;
/// Height of the lamp, m.
const LAMP: f64 = LEVEL + 0.50;
/// Mirror `y + z = MIRROR`, and the screen `z = SCREEN`.
const MIRROR: f64 = 0.245;
const SCREEN: f64 = 0.225;
/// Lower and upper edge and half the width of the screen, m.
const PANE: (f64, f64, f64) = (0.025, 0.425, 0.20);
/// Luminous intensity of the lamp straight down, cd: a white diode of 300 lm that shines by the cosine law.
const CANDELA: f64 = 95.0;
/// Radius of the diode, m.
const DIODE: f64 = 1.5e-3;
/// Kinematic viscosity of water at 20 °C, m²/s.
const NU: f64 = 1.0e-6;

/// Water of the tray.
fn water(cx: &Cx) -> Result<FluidProperties, String> {
    Ok(FluidProperties {
        gravity: Acceleration::new(cx.si("env.planet.surface_gravity")?),
        density: Density::new(998.0),
        surface_tension: Quantity::new(0.0728),
    })
}

/// Free wave of one frequency.
#[derive(Debug, Clone, Copy)]
struct Wave {
    /// Angular frequency, 1/s.
    omega: f64,
    /// Wavenumber, 1/m.
    k: f64,
    /// Group speed, m/s.
    group: f64,
    /// Loss of amplitude, 1/s.
    loss: f64,
}

/// Loss of amplitude by viscosity, 1/s: in the body of the water, and in the layer at the bottom (Lamb,
/// *Hydrodynamics*; unverified).
fn loss(omega: f64, k: f64, depth: f64) -> f64 {
    2.0 * NU * k * k + k * (0.5 * NU * omega).sqrt() / (2.0 * k * depth).sinh()
}

impl Wave {
    fn new(fluid: &FluidProperties, omega: f64, depth: f64) -> Result<Self, String> {
        let h = WaterDepth::Finite(Length::new(depth));
        let k = wavenumber_from_frequency(Frequency::new(omega), fluid, h).map_err(text)?;
        Ok(Self {
            omega,
            k: k.value(),
            group: group_velocity(k, fluid, h).value(),
            loss: loss(omega, k.value(), depth),
        })
    }

    /// Loss of amplitude on the way, 1/m.
    fn decay(&self) -> f64 {
        self.loss / self.group
    }
}

/// Outgoing cylindrical wave `H₀⁽¹⁾(x)` for `x ≥ 0.8`, by its asymptotic series (error below 2 %).
fn hankel(x: f64) -> (f64, f64) {
    let x = x.max(0.8);
    let a = (2.0 / (PI * x)).sqrt();
    let (re, im) = (1.0 - 9.0 / (128.0 * x * x), -1.0 / (8.0 * x));
    let (s, c) = (x - 0.25 * PI).sin_cos();
    (a * (re * c - im * s), a * (re * s + im * c))
}

/// Wave behind a wall with gaps, for an incident wave of the height 1 that travels along `s`; the wall is at
/// `s = 0`. Rayleigh's integral over the gaps: `(k/2) ∫ H₀(kR) dx'`.
fn behind(wave: &Wave, gaps: &[f64], width: f64, x: f64, s: f64) -> (f64, f64) {
    const PARTS: usize = 14;
    let step = width / PARTS as f64;
    let mut sum = (0.0, 0.0);
    for g in gaps {
        for i in 0..PARTS {
            let r = (x - g - width * ((i as f64 + 0.5) / PARTS as f64 - 0.5)).hypot(s);
            let (a, b) = hankel(wave.k * r);
            let w = 0.5 * wave.k * step * (-wave.decay() * r).exp();
            sum.0 += w * a;
            sum.1 += w * b;
        }
    }
    sum
}

/// Heights on a square grid over the water.
struct Relief {
    n: usize,
    h: Vec<f64>,
}

impl Relief {
    fn new(n: usize, f: impl Fn(f64, f64) -> f64 + Sync) -> Self {
        let at = |i: usize| HALF * (2.0 * i as f64 / (n - 1) as f64 - 1.0);
        let h = (0..n * n)
            .into_par_iter()
            .map(|i| f(at(i % n), at(i / n)))
            .collect();
        Self { n, h }
    }

    fn at(&self, x: f64, z: f64) -> f64 {
        let u = |a: f64| {
            let t =
                ((a / HALF + 1.0) * 0.5 * (self.n - 1) as f64).clamp(0.0, self.n as f64 - 1.001);
            (t as usize, t.fract())
        };
        let ((i, a), (j, b)) = (u(x), u(z));
        let q = |i: usize, j: usize| self.h[j * self.n + i];
        (q(i, j) * (1.0 - a) + q(i + 1, j) * a) * (1.0 - b)
            + (q(i, j + 1) * (1.0 - a) + q(i + 1, j + 1) * a) * b
    }

    fn slope(&self, x: f64, z: f64) -> (f64, f64) {
        let e = 2.0 * HALF / (self.n - 1) as f64;
        (
            (self.at(x + e, z) - self.at(x - e, z)) / (2.0 * e),
            (self.at(x, z + e) - self.at(x, z - e)) / (2.0 * e),
        )
    }
}

/// Where a ray from `lamp` through the surface at `(x, z)` meets the screen, as `(x, y)`.
fn throw(relief: &Relief, lamp: V, x: f64, z: f64, index: f64) -> (f64, f64) {
    let p = v(x, LEVEL + relief.at(x, z), z);
    let d = (p - lamp).normalized();
    let (sx, sz) = relief.slope(x, z);
    let n = v(-sx, 1.0, -sz).normalized();
    let cos = -d.dot(n);
    let r = 1.0 / index;
    let inside = d * r + n * (r * cos - (1.0 - r * r * (1.0 - cos * cos)).sqrt());
    // The flat glass under the water only undoes the change of index.
    let (ox, oz) = (inside.x * index, inside.z * index);
    let down = -(1.0 - ox * ox - oz * oz).max(0.0).sqrt();
    let t = (MIRROR - p.y - p.z) / (down + oz);
    let m = v(p.x + ox * t, p.y + down * t, p.z + oz * t);
    // The mirror swaps down for forwards.
    let s = (SCREEN - m.z) / -down;
    (m.x + ox * s, m.y - oz * s)
}

/// Illuminance (lx) on `n × n` cells of the screen, rows from the top.
fn screen_light(relief: &Relief, open: impl Fn(f64, f64) -> bool + Sync, n: usize) -> Vec<f64> {
    const RAYS: usize = 1300;
    const INDEX: f64 = 1.334;
    // Fresnel losses of the two faces of the glass and of the water, and an aluminium mirror.
    const PASSED: f64 = 0.98 * 0.996 * 0.957 * 0.88;
    let (low, high, half) = PANE;
    let cell = (2.0 * half / n as f64) * ((high - low) / n as f64);
    let step = 2.0 * HALF / RAYS as f64;
    let mut sum = vec![0.0; n * n];
    // The diode is a small disc: a point in the middle and six on a ring that halves its area.
    let points: Vec<(f64, f64)> = (0..7)
        .map(|k| {
            let (s, c) = (PI * f64::from(k) / 3.0).sin_cos();
            let r = if k == 0 { 0.0 } else { 0.75 * DIODE };
            (r * c, r * s)
        })
        .collect();
    let share = 1.0 / points.len() as f64;
    for (a, b) in points {
        let lamp = v(a, LAMP, b);
        let hits: Vec<(f64, f64, f64)> = (0..RAYS * RAYS)
            .into_par_iter()
            .filter_map(|i| {
                let x = -HALF + ((i % RAYS) as f64 + 0.5) * step;
                let z = -HALF + ((i / RAYS) as f64 + 0.5) * step;
                if !open(x, z) {
                    return None;
                }
                let (dx, dz) = (x - lamp.x, z - lamp.z);
                let q = dx * dx + dz * dz + (LAMP - LEVEL).powi(2);
                let cos2 = (LAMP - LEVEL).powi(2) / q;
                let (u, w) = throw(relief, lamp, x, z, INDEX);
                Some((u, w, CANDELA * cos2 / q * step * step * PASSED * share))
            })
            .collect();
        for (x, y, lumen) in hits {
            let u = (x + half) / (2.0 * half) * n as f64 - 0.5;
            let w = (high - y) / (high - low) * n as f64 - 0.5;
            let (i, j) = (u.floor(), w.floor());
            let (a, b) = (u - i, w - j);
            for (di, dj, s) in [
                (0.0, 0.0, (1.0 - a) * (1.0 - b)),
                (1.0, 0.0, a * (1.0 - b)),
                (0.0, 1.0, (1.0 - a) * b),
                (1.0, 1.0, a * b),
            ] {
                let (i, j) = (i + di, j + dj);
                if i >= 0.0 && j >= 0.0 && i < n as f64 && j < n as f64 {
                    sum[j as usize * n + i as usize] += lumen * s / cell;
                }
            }
        }
    }
    sum
}

/// Spectral radiance (W m⁻² sr⁻¹ m⁻¹) of daylight white for 1 cd/m², as a factor of [`rgb::d65`].
fn per_candela() -> f64 {
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * rgb::d65(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    1.0 / y
}

pub(super) fn white(luminance: f64) -> Spectrum {
    let k = luminance * per_candela();
    rgb::sampled(|l| k * rgb::d65(l))
}

/// Upright screen between two corners, seen from `+z`, that sends out the luminances `shown` (cd/m²), rows from
/// the top.
pub(super) fn glowing(
    [lo, hi]: [V; 2],
    (columns, rows): (usize, usize),
    shown: &[f64],
) -> Result<Primitive, String> {
    let texels = shown
        .iter()
        .map(|&l| [l as f32, l as f32, l as f32, 1.0])
        .collect();
    let image = Image::new(columns, rows, texels).ok_or("empty screen")?;
    let pane = Surf::grid(1, 1, false, |a, b| {
        v(lo.x + (hi.x - lo.x) * a, lo.y + (hi.y - lo.y) * b, lo.z)
    });
    let uvs = pane
        .t
        .iter()
        .map(|t| {
            t.map(|i| {
                let p = pane.v[i as usize];
                [
                    ((p.x - lo.x) / (hi.x - lo.x)) as f32,
                    ((hi.y - p.y) / (hi.y - lo.y)) as f32,
                ]
            })
        })
        .collect();
    let basis: [Spectrum; 3] =
        std::array::from_fn(|k| rgb::sampled(|l| rgb::basis_at(l)[k] * rgb::d65(l)));
    let glow = Material::lambertian(flat(0.35))
        .with_emission(SpectralRadiance::new(per_candela()))
        .with_emission_map(SpectralMap {
            placement: Placement {
                image: Arc::new(image),
                uvs: Arc::new(uvs),
                transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                wrap: [Wrap::Clamp; 2],
            },
            basis: Arc::new(basis),
        });
    pane.with(glow)
}

/// The apparatus around the water.
struct Bench<'a> {
    relief: &'a Relief,
    /// Bodies in the water that stop the light: lower and upper corner `(x, z)`.
    blocks: &'a [[f64; 4]],
    /// Depth of the water, m.
    depth: f64,
    /// Further bodies.
    more: Vec<Primitive>,
}

impl Bench<'_> {
    fn build(self) -> Result<Parts, String> {
        const PIXELS: usize = 640;
        // Frosted acrylic: half of the light comes out at the front.
        const THROUGH: f64 = 0.5;
        let open = |x: f64, z: f64| {
            !self
                .blocks
                .iter()
                .any(|b| x > b[0] && x < b[2] && z > b[1] && z < b[3])
        };
        let lux = screen_light(self.relief, open, PIXELS);
        let (low, high, half) = PANE;
        let shown: Vec<f64> = lux.iter().map(|e| THROUGH * e / PI).collect();
        let mut parts = vec![glowing(
            [v(-half, low, SCREEN), v(half, high, SCREEN)],
            (PIXELS, PIXELS),
            &shown,
        )?];
        parts.extend(self.more);

        // Water in its tray of glass.
        let n = 220;
        let bottom = LEVEL - self.depth;
        let mut body = Surf::heights((HALF, HALF), (n, n), |x, z| LEVEL + self.relief.at(x, z));
        let edge = |along: usize| {
            Surf::grid(n, 1, false, |a, b| {
                let t = HALF * (2.0 * a - 1.0);
                let (x, z) = [(t, HALF), (HALF, -t), (-t, -HALF), (-HALF, t)][along];
                let top = LEVEL + self.relief.at(x, z);
                v(x, bottom + (top - bottom) * b, z)
            })
        };
        (0..4).for_each(|k| body.add(edge(k)));
        let mut floor = Surf::heights((HALF, HALF), (1, 1), |_, _| bottom);
        floor.t.iter_mut().for_each(|t| t.swap(1, 2));
        body.add(floor);
        parts.push(body.round(clear("water")?)?);
        let rim = HALF + 0.014;
        parts.push(
            Surf::block(
                v(-rim, bottom - 4.2e-3, -rim),
                v(rim, bottom - 2e-4, rim),
                4e-4,
            )
            .with(clear("N-BK7")?)?,
        );
        // Sloping foam at the edges takes the waves in.
        let mut foam = Surf::default();
        for k in 0..4 {
            let mut s = Surf::block(v(-rim, bottom, HALF), v(rim, LEVEL + 0.012, rim), 2e-3);
            let (sin, cos) = (0.5 * PI * f64::from(k)).sin_cos();
            s.map(|p| v(p.x * cos + p.z * sin, p.y, p.z * cos - p.x * sin));
            foam.add(s);
        }
        parts.push(foam.with(stuff::fleece([0.10, 0.11, 0.13], 31)?)?);

        // Frame of blackened metal, the mirror, and the arm with the lamp.
        let (wide, back) = (half + 0.012, -0.24);
        let mut frame = Surf::default();
        for (a, b) in [
            // Around the screen.
            (
                v(-wide - 0.012, 0.0, SCREEN - 0.012),
                v(-half, 0.45, SCREEN + 0.006),
            ),
            (
                v(half, 0.0, SCREEN - 0.012),
                v(wide + 0.012, 0.45, SCREEN + 0.006),
            ),
            (v(-half, 0.0, SCREEN - 0.012), v(half, low, SCREEN + 0.006)),
            (
                v(-half, high, SCREEN - 0.012),
                v(half, 0.45, SCREEN + 0.006),
            ),
            // Sides, back and bottom.
            (v(-wide - 0.006, 0.0, back), v(-wide, 0.446, SCREEN - 0.012)),
            (v(wide, 0.0, back), v(wide + 0.006, 0.446, SCREEN - 0.012)),
            (v(-wide, 0.0, back), v(wide, 0.446, back + 0.006)),
            // Lid with the opening for the tray.
            (v(-wide, 0.440, back), v(-HALF, 0.446, SCREEN - 0.012)),
            (v(HALF, 0.440, back), v(wide, 0.446, SCREEN - 0.012)),
            (v(-HALF, 0.440, back), v(HALF, 0.446, -HALF)),
            (v(-HALF, 0.440, HALF), v(HALF, 0.446, SCREEN - 0.012)),
        ] {
            frame.add(Surf::block(a, b, 1.2e-3));
        }
        let post = [v(0.0, 0.44, back + 0.02), v(0.0, LAMP + 0.05, back + 0.02)];
        let arm = [v(0.0, LAMP + 0.035, back + 0.0), v(0.0, LAMP + 0.035, 0.0)];
        let steel = metal("Fe", 0.25)?;
        parts.push(Surf::tube(&post, 24, |_| 6e-3).round(steel.clone())?);
        parts.push(Surf::tube(&arm, 24, |_| 5e-3).round(steel)?);
        parts.push(frame.with(stuff::glaze([0.20, 0.25, 0.30], 0.35, 32)?)?);
        let glass = Surf::grid(1, 1, false, |a, b| {
            let z = back + 0.01 + (SCREEN - 0.02 - back) * b;
            v(wide * (1.0 - 2.0 * a), MIRROR - z, z)
        });
        parts.push(glass.with(metal("Al", 0.0)?)?);
        let shade: Vec<(f64, f64)> = [
            (0.030, 0.0),
            (0.030, 0.045),
            (0.012, 0.055),
            (0.0, 0.055),
            (0.0, 0.052),
            (0.011, 0.052),
            (0.028, 0.044),
            (0.028, 0.0),
            (0.030, 0.0),
        ]
        .iter()
        .map(|&(r, y)| (r, y + LAMP - 0.012))
        .collect();
        parts.push(Surf::lathe(&shade, 48).with(stuff::glaze([0.05, 0.05, 0.055], 0.3, 33)?)?);
        let diode = Shape::Sphere(Sphere::new(v(0.0, LAMP, 0.0), DIODE));
        parts.push(Primitive::new(
            diode,
            matte([0.5; 3]).with_emission_spectrum(white(CANDELA / (PI * DIODE * DIODE))),
        ));
        parts.extend(dim_room()?);
        Ok(parts.into())
    }
}

/// Darkened room: a wooden bench in front of a plastered wall, and a little light from a far window
/// behind the camera on the left.
pub(super) fn dim_room() -> Result<Vec<Primitive>, String> {
    let table = Surf::block(v(-1.3, -0.04, -0.45), v(1.3, 0.0, 0.75), 3e-3);
    let wall = Surf::grid(1, 1, false, |a, b| {
        v(3.0 * (2.0 * a - 1.0), -1.0 + 3.6 * b, -0.95)
    });
    let window = Surf::grid(1, 1, false, |a, b| {
        v(-1.9 + 0.7 * a, 0.7 + 0.9 * b, 2.6 - 0.6 * a)
    });
    let mut window = window;
    window.t.iter_mut().for_each(|t| t.swap(1, 2));
    Ok(vec![
        table.with(stuff::oak(0.35, 34)?)?,
        wall.with(stuff::plaster([0.52, 0.54, 0.56], 35)?)?,
        window.with(matte([0.6; 3]).with_emission_spectrum(white(420.0)))?,
    ])
}

/// Bar that dips into the water, with the two rods that shake it.
fn dipper(z: f64) -> Result<Vec<Primitive>, String> {
    let mut bar = Surf::block(
        v(-HALF + 0.004, LEVEL - 1e-3, z - 4e-3),
        v(HALF - 0.004, LEVEL + 0.010, z + 4e-3),
        1e-3,
    );
    for x in [-0.05, 0.05] {
        bar.add(Surf::tube(
            &[v(x, LEVEL + 0.009, z), v(x, LEVEL + 0.05, z)],
            16,
            |_| 2e-3,
        ));
    }
    bar.add(Surf::block(
        v(-0.065, LEVEL + 0.05, z - 0.012),
        v(0.065, LEVEL + 0.072, z + 0.012),
        2e-3,
    ));
    Ok(vec![bar.with(metal("Al", 0.3)?)?])
}

/// Terms: PH-17-009, PH-17-010
fn tank(cx: &Cx) -> Result<Parts, String> {
    let depth = cx.get("depth") * 1e-3;
    let wave = Wave::new(&water(cx)?, 2.0 * PI * cx.get("frequency"), depth)?;
    let height = cx.get("height") * 1e-3;
    let (count, apart, width) = (
        cx.count("gaps").max(1),
        cx.get("apart") * 1e-3,
        cx.get("width") * 1e-3,
    );
    let gaps: Vec<f64> = (0..count)
        .map(|i| (i as f64 - 0.5 * (count - 1) as f64) * apart)
        .collect();
    if width >= apart && count > 1 {
        return Err("すき間の幅は、間隔より狭くする".into());
    }
    let (wall, bar) = (0.055, 0.105);
    let (sin, cos) = (wave.omega * cx.time).sin_cos();
    let relief = Relief::new(560, |x, z| {
        let s = wall - z;
        let (re, im) = if s >= 0.0 {
            behind(&wave, &gaps, width, x, s)
        } else if z < bar {
            // The wall throws the wave back, but for what goes through the gaps.
            let (a, b) = behind(&wave, &gaps, width, x, -s);
            (2.0 * (wave.k * s).cos() - a, -b)
        } else {
            (0.0, 0.0)
        };
        height * (re * cos + im * sin)
    });
    let mut blocks = Vec::new();
    let mut from = -HALF;
    for g in gaps.iter().map(|g| g - 0.5 * width) {
        blocks.push([from, wall - 4e-3, g, wall + 4e-3]);
        from = g + width;
    }
    blocks.push([from, wall - 4e-3, HALF, wall + 4e-3]);
    let mut walls = Surf::default();
    for b in blocks.iter().filter(|b| b[2] > b[0] + 1e-3) {
        walls.add(Surf::block(
            v(b[0], LEVEL - depth, b[1]),
            v(b[2], LEVEL + 0.012, b[3]),
            6e-4,
        ));
    }
    let mut more = vec![walls.with(metal("Al", 0.25)?)?];
    more.extend(dipper(bar)?);
    blocks.push([-HALF, bar - 4e-3, HALF, bar + 4e-3]);
    Bench {
        relief: &relief,
        blocks: &blocks,
        depth,
        more,
    }
    .build()
}

/// Waves of a source of the angular frequency `omega0` that moves along `x` at `speed`, by stationary phase.
/// In the frame of the source the waves stand still but for their beat, and the wave of the direction `θ`
/// has the frequency `ω(k) = ω₀ + k v cos θ`.
struct Moving {
    /// Per direction from the source, evenly from 0 to π: phase per metre, strength at 1 m, loss per metre.
    rays: Vec<[f64; 3]>,
    omega0: f64,
}

/// Wavenumber of the wave that a moving source sends towards `cos`.
fn shifted(
    fluid: &FluidProperties,
    depth: f64,
    omega0: f64,
    speed: f64,
    cos: f64,
) -> Result<Wave, String> {
    let mut wave = Wave::new(fluid, omega0, depth)?;
    let h = WaterDepth::Finite(Length::new(depth));
    // Newton on ω(k) − k v cos θ = ω₀.
    let mut k = wave.k;
    for _ in 0..60 {
        let q = echo_core::units::InverseLength::new(k);
        let miss = angular_frequency(q, fluid, h).value() - k * speed * cos - omega0;
        let slope = group_velocity(q, fluid, h).value() - speed * cos;
        if slope <= 0.0 {
            return Err("源が波に追いつく速さなので、この計算は使えない".into());
        }
        k = (k - miss / slope).max(0.2 * k);
    }
    wave.omega = omega0 + k * speed * cos;
    wave.k = k;
    wave.group = group_velocity(echo_core::units::InverseLength::new(k), fluid, h).value();
    wave.loss = loss(wave.omega, k, depth);
    Ok(wave)
}

impl Moving {
    fn new(fluid: &FluidProperties, depth: f64, omega0: f64, speed: f64) -> Result<Self, String> {
        const N: usize = 720;
        let list = (0..=N)
            .map(|i| {
                let a = PI * i as f64 / N as f64;
                shifted(fluid, depth, omega0, speed, a.cos()).map(|w| (a, w))
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Direction in which the energy leaves the source, seen from the source.
        let way = |(a, w): &(f64, Wave)| {
            let (s, c) = a.sin_cos();
            let (x, y) = (w.group * c - speed, w.group * s);
            (y.atan2(x), x.hypot(y))
        };
        let point = |(a, w): &(f64, Wave)| (w.k * a.cos(), w.k * a.sin());
        let row = |i: usize| {
            let (psi, rate) = way(&list[i]);
            let (a, w) = &list[i];
            // Curvature of the curve of wave vectors, from its normal and its length.
            let (lo, hi) = (i.saturating_sub(1), (i + 1).min(N));
            let (p, q) = (point(&list[lo]), point(&list[hi]));
            let bend = ((way(&list[hi]).0 - way(&list[lo]).0)
                / (q.0 - p.0).hypot(q.1 - p.1).max(1e-12))
            .abs();
            let push = w.k * (w.k * depth).tanh();
            let strength = push / (2.0 * w.omega * rate * (2.0 * PI * bend).sqrt());
            (psi, [w.k * (a - psi).cos(), strength, w.loss / rate])
        };
        let table: Vec<(f64, [f64; 3])> = (0..=N).map(row).collect();
        let rays = (0..=N)
            .map(|i| {
                let psi = PI * i as f64 / N as f64;
                let j = table.partition_point(|t| t.0 < psi).clamp(1, N);
                let (a, b) = (&table[j - 1], &table[j]);
                let t = ((psi - a.0) / (b.0 - a.0).max(1e-12)).clamp(0.0, 1.0);
                std::array::from_fn(|k| a.1[k] * (1.0 - t) + b.1[k] * t)
            })
            .collect();
        Ok(Self { rays, omega0 })
    }

    /// Phase per metre, strength and loss towards `(x, y)` from the source.
    fn towards(&self, x: f64, y: f64) -> [f64; 3] {
        let n = self.rays.len() - 1;
        let u = (y.abs().atan2(x) / PI * n as f64).clamp(0.0, n as f64 - 1e-9);
        let (i, t) = (u as usize, u.fract());
        std::array::from_fn(|k| self.rays[i][k] * (1.0 - t) + self.rays[i + 1][k] * t)
    }

    fn height(&self, x: f64, y: f64, time: f64, near: f64) -> f64 {
        let r = x.hypot(y);
        let [phase, strength, loss] = self.towards(x, y);
        strength / r.max(near).sqrt() * (-loss * r).exp() * (phase * r - self.omega0 * time).cos()
    }
}

/// Terms: PH-17-017
fn doppler(cx: &Cx) -> Result<Parts, String> {
    let depth = cx.get("depth") * 1e-3;
    let speed = cx.get("speed") * 1e-2;
    let fluid = water(cx)?;
    let omega0 = 2.0 * PI * cx.get("frequency");
    let moving = Moving::new(&fluid, depth, omega0, speed)?;
    // Height of the waves 3 cm beside the source.
    let scale = cx.get("height") * 1e-3 * 0.03f64.sqrt() / moving.towards(0.0, 1.0)[1];
    let ball = 3.0e-3;
    let at = -0.03 + speed * cx.time;
    let relief = Relief::new(560, |x, z| {
        scale * moving.height(x - at, z, cx.time, 2.0 * ball)
    });
    let mut arm = Surf::tube(
        &[v(at, LEVEL + 2e-3, 0.0), v(at, LEVEL + 0.045, -0.004)],
        16,
        |_| 0.9e-3,
    );
    arm.add(Surf::tube(
        &[
            v(at, LEVEL + 0.045, -0.004),
            v(at, LEVEL + 0.060, -0.10),
            v(at, LEVEL + 0.060, -0.19),
        ],
        16,
        |_| 1.6e-3,
    ));
    // Carriage on its rail behind the tray.
    let mut rail = Surf::tube(
        &[v(-0.2, LEVEL + 0.058, -0.19), v(0.2, LEVEL + 0.058, -0.19)],
        20,
        |_| 4e-3,
    );
    for x in [-0.19, 0.19] {
        rail.add(Surf::block(
            v(x - 6e-3, LEVEL - 0.016, -0.2),
            v(x + 6e-3, LEVEL + 0.066, -0.18),
            1e-3,
        ));
    }
    rail.add(Surf::block(
        v(at - 0.018, LEVEL + 0.045, -0.205),
        v(at + 0.018, LEVEL + 0.075, -0.175),
        2e-3,
    ));
    rail.add(arm);
    let bead = Shape::Sphere(Sphere::new(v(at, LEVEL + 1e-3, 0.0), ball));
    let side = 0.87 * ball;
    let blocks = [[at - side, -side, at + side, side]];
    Bench {
        relief: &relief,
        blocks: &blocks,
        depth,
        more: vec![
            rail.with(metal("Al", 0.25)?)?,
            Primitive::new(bead, metal("Fe", 0.1)?),
        ],
    }
    .build()
}

/// Plane wave from deep to shallow water: directions `(sin, cos)` to the normal of the edge in both waters and
/// the heights of the wave that goes on and of the one that is thrown back.
fn snell(deep: &Wave, shallow: &Wave, angle: f64) -> (f64, f64, f64) {
    let along = deep.k * angle.sin();
    let q = (along / shallow.k).clamp(-1.0, 1.0).asin();
    // Height and flux `c c_g ∂η/∂n` go on across the edge (mild-slope equation).
    let flux = |w: &Wave, a: f64| w.omega / w.k * w.group * w.k * a.cos();
    let (a, b) = (flux(deep, angle), flux(shallow, q));
    (q, 2.0 * a / (a + b), (a - b) / (a + b))
}

/// Terms: PH-17-008
fn refraction(cx: &Cx) -> Result<Parts, String> {
    let depth = cx.get("depth") * 1e-3;
    let above = cx.get("shallow") * 1e-3;
    if above >= 0.9 * depth {
        return Err("板の上の水は、深い所より浅くする".into());
    }
    let fluid = water(cx)?;
    let omega = 2.0 * PI * cx.get("frequency");
    let (deep, shallow) = (
        Wave::new(&fluid, omega, depth)?,
        Wave::new(&fluid, omega, above)?,
    );
    let angle = cx.get("angle").to_radians();
    let (turned, on, back) = snell(&deep, &shallow, angle);
    let height = cx.get("height") * 1e-3;
    let bar = 0.108;
    // The edge of the plate goes through the middle, turned by `angle` from the crests. `n` points into
    // the shallow water; the waves come along `−z`.
    let (sin, cos) = angle.sin_cos();
    let edge = 0.015;
    let across = move |x: f64, z: f64| (x * sin - (z - edge) * cos, x * cos + (z - edge) * sin);
    let relief = Relief::new(560, |x, z| {
        if z > bar {
            return 0.0;
        }
        let (n, t) = across(x, z);
        let along = -deep.k * angle.sin() * t;
        let start = deep.k * (bar - edge) - omega * cx.time;
        if n > 0.0 {
            let way = n / turned.cos();
            on * (-shallow.decay() * way).exp()
                * (shallow.k * turned.cos() * n + along + start).cos()
                * height
        } else {
            let k = deep.k * angle.cos();
            let echo = back * (2.0 * deep.decay() * n).exp();
            height * ((k * n + along + start).cos() + echo * (-k * n + along + start).cos())
        }
    });
    // Plate of glass on the bottom, seen by its cut edge.
    let top = LEVEL - above;
    let corner = |n: f64, t: f64, y: f64| v(n * sin + t * cos, y, edge - n * cos + t * sin);
    let inside = |p: V| p.x.abs() < HALF && p.z.abs() < HALF;
    let mut line: Vec<V> = (0..=400)
        .map(|i| corner(0.0, -0.2 + 1e-3 * f64::from(i), top))
        .filter(|&p| inside(p))
        .collect();
    line.dedup_by(|a, b| (*a - *b).norm() < 1e-6);
    let rim = Surf::tube(&line, 8, |_| 3.5e-4);
    let mut more = vec![rim.with(matte([0.25, 0.42, 0.36]))?];
    more.extend(dipper(bar)?);
    let blocks = [[-HALF, bar - 4e-3, HALF, bar + 4e-3]];
    Bench {
        relief: &relief,
        blocks: &blocks,
        depth,
        more,
    }
    .build()
}

const LOOK: View = View::new([0.30, 0.72, 1.02], [0.0, 0.285, 0.10], 34.0, Light::Void);

pub(in crate::waves) const TANK: Phenomenon = Phenomenon {
    id: "ripple_tank",
    label: "水波投影機の回折と干渉",
    group: Group::Water,
    terms: &["PH-17-009", "PH-17-010"],
    about: "浅い水槽の波が二つのすき間を抜けて広がり、重なって強め合う線と消える線を作る。波長は表面張力と重力の分散、広がりはすき間の上のレイリーの積分から。上の灯の光を水面で屈折させて鏡からすりガラスへ追い、山が集めた光が明るい縞になる。音の回折と干渉と同じ波の式を、水の波で見せる。水槽の縁からのはね返りは入れていない",
    inputs: &[
        input("frequency", "振動数", "Hz", 17.0, 8.0, 40.0),
        input("depth", "水の深さ", "mm", 6.0, 2.0, 12.0),
        input("height", "波の高さ（振幅）", "mm", 0.10, 0.0, 0.5),
        input("gaps", "すき間の数", "1", 2.0, 1.0, 5.0),
        input("apart", "すき間の間隔", "mm", 45.0, 5.0, 100.0),
        input("width", "すき間の幅", "mm", 10.0, 2.0, 80.0),
    ],
    duration: Some(0.5),
    view: LOOK,
    build: tank,
};

pub(in crate::waves) const DOPPLER: Phenomenon = Phenomenon {
    id: "doppler_ripples",
    label: "動く源の波紋（ドップラー効果）",
    group: Group::Water,
    terms: &["PH-17-017"],
    about: "水面をたたきながら進む玉の波紋。前では縞が詰まり、後ろでは開く。向きごとの波長は、源と一緒に動く見方での振動数 ω(k) = ω₀ + k v cosθ と水の波の分散から解き、強さは停留位相で出す（玉のすぐそばでは合わない）。水槽の縁からのはね返りは入れていない",
    inputs: &[
        input("frequency", "振動数", "Hz", 20.0, 10.0, 40.0),
        input("speed", "源の速さ", "cm/s", 9.0, 0.0, 16.0),
        input("depth", "水の深さ", "mm", 6.0, 3.0, 12.0),
        input(
            "height",
            "横 3 cm での波の高さ（振幅）",
            "mm",
            0.05,
            0.0,
            0.3,
        ),
    ],
    duration: Some(1.0),
    view: LOOK,
    build: doppler,
};

pub(in crate::waves) const REFRACTION: Phenomenon = Phenomenon {
    id: "ripple_refraction",
    label: "浅瀬で曲がる波",
    group: Group::Water,
    terms: &["PH-17-008"],
    about: "水槽の底に斜めに置いたガラス板の上で水が浅くなり、波が遅くなって縞が詰まり、向きを変える。波長は深い所と浅い所の分散、向きはスネルの法則、高さは縁での高さと流れの連続から。音が音速の違いで曲がるのと同じ法則を、水の波で見せる。板の上の摩擦で波は弱る",
    inputs: &[
        input("frequency", "振動数", "Hz", 10.0, 6.0, 30.0),
        input("depth", "深い所の深さ", "mm", 9.0, 3.0, 15.0),
        input("shallow", "板の上の深さ", "mm", 1.2, 0.8, 10.0),
        input("angle", "板の縁の傾き", "度", 40.0, 0.0, 65.0),
        input("height", "波の高さ（振幅）", "mm", 0.15, 0.0, 0.5),
    ],
    duration: Some(0.5),
    view: LOOK,
    build: refraction,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn fluid() -> FluidProperties {
        FluidProperties {
            gravity: Acceleration::new(9.80665),
            density: Density::new(998.0),
            surface_tension: Quantity::new(0.0728),
        }
    }

    /// `ω² = (g k + σ k³/ρ) tanh(k h)`, solved here by bisection.
    fn number(omega: f64, depth: f64) -> f64 {
        let (mut a, mut b) = (1.0, 1e5);
        for _ in 0..200 {
            let k: f64 = 0.5 * (a + b);
            let q = (9.80665 * k + 0.0728 / 998.0 * k.powi(3)) * (k * depth).tanh();
            if q < omega * omega { a = k } else { b = k }
        }
        0.5 * (a + b)
    }

    #[test]
    fn a_wide_gap_lets_the_wave_through() {
        let wave = Wave {
            loss: 0.0,
            ..Wave::new(&fluid(), 2.0 * PI * 20.0, 6e-3).unwrap()
        };
        assert!((wave.k / number(wave.omega, 6e-3) - 1.0).abs() < 1e-6);
        // Many narrow gaps side by side are one of 4 m.
        let gaps: Vec<f64> = (0..800)
            .map(|i| -2.0 + 5e-3 * (f64::from(i) + 0.5))
            .collect();
        let (re, im) = behind(&wave, &gaps, 5e-3, 0.0, 0.05);
        assert!((re.hypot(im) - 1.0).abs() < 0.08, "{re} {im}");
        // Two gaps cancel where the ways differ by half a wave.
        let (d, half) = (0.045, PI / wave.k);
        let far: f64 = 2.0;
        let sin: f64 = half / d;
        let at = |sin: f64| {
            let (a, b) = behind(
                &wave,
                &[-0.5 * d, 0.5 * d],
                0.01,
                far * sin,
                far * (1.0 - sin * sin).sqrt(),
            );
            a.hypot(b)
        };
        assert!(at(sin) < 0.03 * at(0.0), "{} {}", at(sin), at(0.0));
        assert!(at(2.0 * sin) > 0.5 * at(0.0));
    }

    /// Without dispersion the wavelengths ahead and behind are `λ (1 ∓ v/c)`; here the wave must also run
    /// at the speed of its own length.
    #[test]
    fn waves_ahead_are_shorter() {
        let (speed, depth) = (0.09, 6e-3);
        let omega0 = 2.0 * PI * 20.0;
        let m = Moving::new(&fluid(), depth, omega0, speed).unwrap();
        for (x, sign) in [(1.0, 1.0), (-1.0, -1.0)] {
            let k = m.towards(x, 0.0)[0];
            // Frequency for one who stands in the water.
            let heard = omega0 / (1.0 - sign * speed * k / number_speed(k, depth));
            assert!((number(heard, depth) / k - 1.0).abs() < 1e-3, "{k} {heard}");
        }
        let ratio = m.towards(1.0, 0.0)[0] / m.towards(-1.0, 0.0)[0];
        assert!(ratio > 1.6, "{ratio}");
        fn number_speed(k: f64, h: f64) -> f64 {
            ((9.80665 * k + 0.0728 / 998.0 * k.powi(3)) * (k * h).tanh()).sqrt()
        }
    }

    #[test]
    fn the_wave_bends_towards_the_normal() {
        let omega = 2.0 * PI * 10.0;
        let (a, b) = (
            Wave::new(&fluid(), omega, 9e-3).unwrap(),
            Wave::new(&fluid(), omega, 1.2e-3).unwrap(),
        );
        let angle = 40f64.to_radians();
        let (q, on, back) = snell(&a, &b, angle);
        let want = (angle.sin() * number(omega, 9e-3) / number(omega, 1.2e-3)).asin();
        assert!((q - want).abs() < 1e-6 && q < 0.75 * angle, "{q} {want}");
        // Energy: what comes goes on or back.
        let flux = |w: &Wave, a: f64, h: f64| h * h * w.group * a.cos();
        let sum = flux(&b, q, on) + flux(&a, angle, back);
        assert!((sum / flux(&a, angle, 1.0) - 1.0).abs() < 1e-9, "{sum}");
    }

    /// Flat water: the light on the screen follows the inverse square of the whole way.
    #[test]
    fn still_water_lights_the_screen_evenly() {
        let flat = Relief::new(8, |_, _| 0.0);
        let n = 64;
        let e = screen_light(&flat, |_, _| true, n);
        let middle = e[n / 2 * n + n / 2];
        let way = (LAMP - LEVEL) + (LEVEL - MIRROR) + SCREEN;
        let want = CANDELA / (way * way) * 0.98 * 0.996 * 0.957 * 0.88;
        assert!((middle / want - 1.0).abs() < 0.03, "{middle} {want}");
    }
}
