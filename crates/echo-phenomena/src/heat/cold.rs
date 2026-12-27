//! Ice in a glass of water, and other cold things.

use std::f64::consts::PI;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Pressure, Temperature};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_optmat::dispersion::Glass;
use echo_thermo::water::{ice, liquid, phase};

use super::tools::{
    CAPILLARY, STEM, climb, in_water, rounded_cube, split, surface, thermometer, tumbler,
};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::surfaces::{clear, matte};
use crate::{Cx, Parts, library, rgb};

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

const ATMOSPHERE: f64 = 101_325.0;

/// Water and ice of a glass that are needed for the course of its heat.
#[derive(Debug, Clone, Copy)]
pub(super) struct Mix {
    /// Ice from the freezer, kg, at `freezer` °C.
    pub ice: f64,
    pub freezer: f64,
    /// Water poured on it, kg, at `start` °C.
    pub water: f64,
    pub start: f64,
    /// Air of the room, °C.
    pub room: f64,
    /// Conductance from the room into the glass, W/K.
    pub conductance: f64,
}

/// Properties of water and ice at one atmosphere: melting point (°C), latent heat (J/kg), heat
/// capacities of water and ice (J kg⁻¹ K⁻¹).
pub(super) fn water_and_ice() -> Result<[f64; 4], String> {
    let p = Pressure::new(ATMOSPHERE);
    let melt = phase::melting_temperature(p).map_err(text)?.value();
    let latent = phase::latent_heat_of_fusion(p).map_err(text)?.value();
    let c_water = liquid::properties(Temperature::new(283.15), p)
        .map_err(text)?
        .isobaric_heat_capacity
        .value();
    let c_ice = ice::properties(Temperature::new(263.15), p)
        .map_err(text)?
        .isobaric_heat_capacity
        .value();
    Ok([melt - 273.15, latent, c_water, c_ice])
}

impl Mix {
    /// Ice (kg) and the temperature of the water (°C) `time` seconds after stirring.
    ///
    /// Stirring brings everything to one temperature at once. Then the heat from the room melts the
    /// ice at the melting point, and once it is gone the water warms towards the room.
    pub(super) fn at(&self, time: f64) -> Result<(f64, f64), String> {
        let [melt, latent, c_w, c_i] = water_and_ice()?;
        // Heat that the water gives in cooling to the melting point, and that the ice takes to warm
        // to it.
        let given = self.water * c_w * (self.start - melt);
        let taken = self.ice * c_i * (melt - self.freezer);
        let mut ice = self.ice + (taken - given) / latent;
        let total = self.ice + self.water;
        let mut celsius = melt;
        let mut gone = 0.0;
        if ice <= 0.0 {
            // Everything melts at once; the rest of the heat warms all the water.
            celsius = melt - ice * latent / (total * c_w);
            ice = 0.0;
        } else {
            ice = ice.min(total);
            let rate = self.conductance * (self.room - melt) / latent;
            gone = ice / rate.max(1e-12);
            if time < gone {
                return Ok((ice - rate * time, melt));
            }
            ice = 0.0;
        }
        let tau = total * c_w / self.conductance;
        let left = (time - gone).max(0.0);
        Ok((ice, self.room - (self.room - celsius) * (-left / tau).exp()))
    }
}

/// Heat transfer coefficient (W m⁻² K⁻¹) of a cold vertical wall of the height `high` in still
/// air: laminar free convection `1.42 (ΔT/L)^¼` (simplified relation for air, Holman, Heat
/// Transfer, table 7-2) and radiation `4 ε σ T³` with the emissivity 0.92 of glass (unverified).
pub(super) fn wall_coefficient(sigma: f64, high: f64, cold: f64, warm: f64) -> f64 {
    let dt = (warm - cold).abs().max(0.1);
    let mean = 0.5 * (warm + cold) + 273.15;
    1.42 * (dt / high).powf(0.25) + 4.0 * 0.92 * sigma * mean.powi(3)
}

/// Bubble or crack of air inside of ice.
fn hollow() -> Result<Material, String> {
    Ok(Material::surface(SpectralSurface::Dielectric {
        glass: Glass::from_function("air", [0.3, 0.9], |_| 1.0003),
        alpha: 0.0,
        exterior: Some(library::clear("ice")?),
        scattering: Scattering::Single,
    }))
}

/// Ice cube in the glass.
struct Cube {
    middle: V,
    turn: Mat3<f64>,
    seed: u32,
}

/// Air that the freezing ice pushed before it: strings of bubbles that point at the middle of the cube,
/// where the last water froze, and a few cracks from the shock of warm water. Numbers and sizes are
/// made up after tray ice.
fn trapped(rng: &Rng, cubes: &[Cube], s: f64) -> Result<Vec<Primitive>, String> {
    let ball = |long: f64| {
        Surf::lathe(
            &(0..=10)
                .map(|k| {
                    let (sin, cos) = (PI * (f64::from(k) / 10.0 - 0.5)).sin_cos();
                    (if k % 10 == 0 { 0.0 } else { cos }, long * sin)
                })
                .collect::<Vec<_>>(),
            12,
        )
    };
    let mut meshes = vec![
        shared(ball(1.0), true)?,
        shared(ball(3.0), true)?,
        shared(ball(9.0), true)?,
    ];
    // Cracks: lenses of air a hundredth of a millimetre thin, bent and with a ragged edge.
    for k in 0..6u64 {
        let mut c = Surf::lathe(
            &(0..=24)
                .map(|i| {
                    let (sin, cos) = (PI * (f64::from(i) / 24.0 - 0.5)).sin_cos();
                    (if i % 24 == 0 { 0.0 } else { cos }, 0.006 * sin)
                })
                .collect::<Vec<_>>(),
            48,
        );
        c.map(|p| {
            let edge = 1.0 + 0.5 * noise(900 + k, v(p.x, 0.0, p.z) * 1.6, 3);
            let (x, z) = (p.x * edge, p.z * edge * 0.75);
            v(x, p.y + 0.16 * noise(910 + k, v(x, 0.0, z) * 1.3, 3), z)
        });
        meshes.push(shared(c, true)?);
    }
    let mut copies = Vec::new();
    for c in cubes {
        let cloudy = 0.35 + 0.65 * rng.uniform_f64(c.seed, 8, 0);
        // The middle froze last, a little below the middle of the tray.
        let core = v(0.05, -0.08, 0.04) * s;
        for k in 0..(2600.0 * cloudy) as u32 {
            let u = |i| rng.uniform_f64(c.seed * 10_000 + k, 9, i);
            let y = 2.0 * u(0) - 1.0;
            let (sin, cos) = (2.0 * PI * u(1)).sin_cos();
            let flat = (1.0 - y * y).sqrt();
            let ray = v(flat * cos, y, flat * sin);
            let far = s * (0.02 + 0.30 * u(2).powf(0.8));
            let string = u(3) < 0.45 && far > 0.10 * s;
            let mesh = match u(4) {
                _ if !string => 0,
                x if x < 0.5 => 1,
                _ => 2,
            };
            let size = if string {
                4.5e-5 + 7e-5 * u(5)
            } else {
                4e-5 + 2.6e-4 * u(5).powi(4)
            };
            copies.push(HerdCopy {
                mesh,
                rotation: c.turn * upright(ray, 0.0),
                scale: size,
                position: c.middle + c.turn.mul_vec(core + ray * far),
            });
        }
        for k in 0..3u32 {
            let u = |i| rng.uniform_f64(c.seed * 10 + k, 10, i);
            let side = v(u(0) - 0.5, 0.8 * (u(1) - 0.5), u(2) - 0.5);
            copies.push(HerdCopy {
                mesh: 3 + (c.seed + 2 * k) % 6,
                rotation: c.turn * upright(v(u(3) - 0.5, u(4) - 0.5, u(5) - 0.5), 6.0 * u(6)),
                scale: s * (0.09 + 0.12 * u(7)),
                position: c.middle + c.turn.mul_vec(side * (0.42 * s)),
            });
        }
    }
    Ok(vec![herd(meshes, copies, hollow()?)])
}

/// Oak table by a large window on a dull day: light that has to find its way through glass and water
/// comes from all of the window, which the tracer finds more easily than the small disc of the Sun.
/// Behind the glass a bowl with more ice and a cloth, out of focus.
fn by_the_window(rng: &Rng) -> Result<Vec<Primitive>, String> {
    let mut out = Vec::new();
    // Boards of the table with a narrow joint between them.
    let mut table = Surf::default();
    for k in 0..7 {
        let z = -0.62 + 0.16 * f64::from(k);
        table.add(Surf::block(
            v(-0.75, -0.032, z + 0.0006),
            v(0.95, 0.0, z + 0.1594),
            0.0012,
        ));
    }
    out.push(table.with(stuff::oak(0.55, 941)?)?);
    // Walls, floor and ceiling of the kitchen; the window is above the picture, behind the glass, so
    // that the ice is lit from behind.
    let mut walls = Surf::default();
    for (a, b) in [
        (v(-1.3, -0.75, -1.25), v(2.4, 0.36, -1.15)),
        (v(-1.3, 1.62, -1.25), v(2.4, 1.85, -1.15)),
        (v(-1.3, 0.36, -1.25), v(-1.05, 1.62, -1.15)),
        (v(1.05, 0.36, -1.25), v(2.4, 1.62, -1.15)),
        (v(2.3, -0.75, -1.25), v(2.4, 1.85, 2.2)),
        (v(-1.3, -0.75, 2.1), v(2.4, 1.85, 2.2)),
        (v(-1.3, -0.75, -1.25), v(-1.2, 1.85, 2.2)),
    ] {
        walls.add(Surf::cuboid(a, b));
    }
    out.push(walls.with(stuff::plaster([0.52, 0.52, 0.48], 942)?)?);
    let mut rest = Surf::cuboid(v(-1.3, -0.85, -1.25), v(2.4, -0.75, 2.2));
    rest.add(Surf::cuboid(v(-1.3, 1.75, -1.25), v(2.4, 1.85, 2.2)));
    out.push(rest.with(matte([0.42, 0.40, 0.37]))?);
    let mut frame = Surf::default();
    for x in [-1.05, -0.03, 0.99] {
        frame.add(Surf::block(
            v(x, 0.36, -1.20),
            v(x + 0.06, 1.62, -1.14),
            0.004,
        ));
    }
    for y in [0.36, 1.10, 1.57] {
        frame.add(Surf::block(
            v(-1.05, y, -1.20),
            v(1.05, y + 0.045, -1.14),
            0.004,
        ));
    }
    out.push(frame.with(stuff::glaze([0.70, 0.69, 0.65], 0.3, 943)?)?);
    // A cloudy sky of some 3000 cd/m² (unverified).
    let sky = Surf::grid(1, 1, false, |a, b| {
        v(-1.05 + 2.1 * a, 0.36 + 1.26 * b, -1.23)
    });
    let dull = rgb::sampled(|l| 6.0e7 * rgb::d65(l) / 100.0);
    let mut both = sky.clone();
    both.t.iter_mut().for_each(|t| t.swap(1, 2));
    both.add(sky);
    out.push(both.with(matte([0.0; 3]).with_emission_spectrum(dull))?);
    // Bowl of white china with ice left over.
    let at = v(0.155, 0.0, -0.27);
    let mut bowl = Surf::lathe(
        &[
            (0.0, 0.004),
            (0.028, 0.004),
            (0.030, 0.0),
            (0.034, 0.0),
            (0.036, 0.007),
            (0.058, 0.024),
            (0.071, 0.052),
            (0.0735, 0.0545),
            (0.0725, 0.0565),
            (0.0695, 0.054),
            (0.055, 0.027),
            (0.032, 0.0115),
            (0.0, 0.010),
        ],
        120,
    );
    bowl.map(|p| p + at);
    out.push(bowl.round(stuff::glaze([0.76, 0.75, 0.71], 0.06, 944)?)?);
    let mut spare = Surf::default();
    for (k, p) in [
        v(-0.022, 0.030, 0.008),
        v(0.016, 0.029, -0.020),
        v(0.013, 0.034, 0.024),
        v(-0.004, 0.055, 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let u = |i| rng.uniform_f64(k as u32, 30, i) - 0.5;
        let mut c = rounded_cube(0.0115, 9.0, 16);
        let m = upright(v(0.7 * u(0), 1.0, 0.7 * u(1)), 6.0 * u(2));
        c.map(|q| m.mul_vec(q) + p + at);
        spare.add(c);
    }
    out.push(spare.round(clear("ice")?)?);
    // Cloth that somebody dropped there.
    let mut cloth = Surf::heights((0.12, 0.085), (150, 110), |x, z| {
        let p = v(x, 0.0, z);
        let fold = noise(945, v(p.x * 9.0 + p.z * 5.0, 0.0, p.z * 16.0), 3);
        let edge = ((0.12 - x.abs()).min(0.085 - z.abs()) / 0.03).clamp(0.0, 1.0);
        0.0012 + (0.005 + 0.024 * fold.abs() + 0.0015 * noise(946, p * 60.0, 2)) * edge.sqrt()
    });
    cloth.map(|p| {
        v(
            p.x + 0.35 * p.z - 0.20,
            p.y.max(0.001),
            p.z - 0.2 * p.x - 0.22,
        )
    });
    out.push(cloth.round(stuff::linen([0.20, 0.27, 0.36], 0.0009, 947)?)?);
    Ok(out)
}

pub(super) fn ice_water(cx: &Cx) -> Result<Parts, String> {
    let n = cx.count("cubes").max(1);
    let side = cx.get("side") * 1e-2;
    let rho_ice = ice::properties(Temperature::new(263.15), Pressure::new(ATMOSPHERE))
        .map_err(text)?
        .density
        .value();
    let rho_water = liquid::properties(Temperature::new(273.65), Pressure::new(ATMOSPHERE))
        .map_err(text)?
        .density
        .value();
    let one = rho_ice * side.powi(3);
    let (r, wall, base, high) = (0.036, 0.0025, 0.007, 0.11);
    let water = cx.get("water") * 1e-3;
    // The level does not change as the ice melts: floating ice displaces its own mass of water.
    let level = base + (water + n as f64 * one) / rho_water / (PI * r * r);
    let level = level.min(high - 0.004);
    let outer = r + wall;
    let wet = level - base;
    let h = wall_coefficient(cx.si("const.sigma_SB")?, wet, 0.0, cx.get("room"));
    let mix = Mix {
        ice: n as f64 * one,
        freezer: cx.get("freezer"),
        water,
        start: cx.get("start"),
        room: cx.get("room"),
        conductance: h * 2.0 * PI * outer * wet,
    };
    let (left, celsius) = mix.at(cx.time)?;
    let at_glass = climb(20f64.to_radians());
    let mut parts = tumbler(r, wall, base, high, level + at_glass)?;
    // The cubes, three to a layer, stacked as they float.
    let rng = Rng::new(cx.count("seed") as u64, 0x0610);
    let fraction = left / mix.ice;
    let s = side * fraction.cbrt();
    let sharp = 4.0 + 9.0 * fraction.powi(2);
    let mut cubes: Vec<Cube> = Vec::new();
    if left > 0.0 {
        let ring = 0.66 * side;
        for i in 0..n {
            let (layer, slot) = (i / 3, i % 3);
            let u = |k| rng.uniform_f64(i as u32, 1, k) - 0.5;
            let angle = (105.0 + 120.0 * slot as f64 + 12.0 * u(0)).to_radians();
            let radius = ring * (1.0 + 0.10 * u(1)) - 0.25 * (side - s);
            // Those on top lie more loosely.
            let loose = if i + 3 >= n { 0.32 } else { 0.10 };
            cubes.push(Cube {
                middle: v(
                    radius * angle.cos(),
                    (layer as f64 + 0.5) * 1.04 * s + 0.0024 * u(3),
                    radius * angle.sin(),
                ),
                turn: upright(v(loose * u(4), 1.0, loose * u(5)), 0.3 * u(2) - angle),
                seed: i as u32,
            });
        }
        // Height of the bottom of the stack at which the water bears the ice.
        let under = |bottom: f64| -> f64 {
            cubes
                .iter()
                .map(|c| (level - bottom - c.middle.y + 0.5 * s).clamp(0.0, s) * s * s)
                .sum()
        };
        let need = left / rho_water;
        let (mut lo, mut hi) = (base - 0.1, level);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if under(mid) > need {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let bottom = lo.max(base + 0.0008);
        for c in &mut cubes {
            c.middle.y += bottom;
        }
    }
    // Outside of the cube `c` by this much (m), along the rounded cubes round its middle.
    let half = 0.5 * s;
    let beyond = |c: &Cube, p: V| {
        let q = c.turn.transpose().mul_vec(p - c.middle);
        let norm = [q.x, q.y, q.z]
            .iter()
            .map(|x| (x.abs() / half).powf(sharp))
            .sum::<f64>()
            .powf(1.0 / sharp);
        (norm - 1.0) * half
    };
    // Water climbs the ice too, but not over its top.
    let rises: Vec<f64> = cubes
        .iter()
        .map(|c| (0.45 * (c.middle.y + half - level)).clamp(0.0, climb(0.1)))
        .collect();
    for (c, rise) in cubes.iter().zip(&rises) {
        let mut cube = rounded_cube(half, sharp, 40);
        let id = 930 + u64::from(c.seed);
        cube.map(|p| {
            // Melting hollows the faces and rounds the edges unevenly.
            let q = p * (1.0 + 0.045 * noise(id, p * (1.9 / side), 2) - 0.012);
            c.turn.mul_vec(q) + c.middle
        });
        parts.extend(split(cube, level + rise, in_water("ice")?, clear("ice")?)?);
    }
    if !cubes.is_empty() {
        parts.extend(trapped(&rng, &cubes, s)?);
    }
    // A thermometer stands in the gap of the stack and leans on the rim.
    let toward = 45f64.to_radians();
    let (dx, dz) = (toward.cos(), toward.sin());
    let foot = v(0.024 * dx, base + 0.0004, 0.024 * dz);
    let rim = v((r - STEM) * dx, high, (r - STEM) * dz);
    let along = (rim - foot).normalized();
    parts.extend(thermometer(
        foot,
        along,
        v(0.12, 0.0, 1.0),
        celsius,
        Some(level),
    )?);
    let at_level = foot + along * ((level - foot.y) / along.y);
    let height = |x: f64, z: f64| {
        let away = |d: f64| (-d.max(0.0) / CAPILLARY).exp();
        let p = v(x, level, z);
        let stem = (x - at_level.x).hypot(z - at_level.z) - STEM;
        // Round a thin stem the water climbs less than at a wall.
        let mut rise = at_glass * away(r - x.hypot(z)) + 0.0014 * away(1.6 * stem);
        for (c, up) in cubes.iter().zip(&rises) {
            rise += up * away(beyond(c, p));
        }
        level + rise.min(0.0035)
    };
    let hole = |p: V| {
        (p.x - at_level.x).hypot(p.z - at_level.z) < 0.97 * STEM
            || cubes.iter().any(|c| beyond(c, p) < -0.0006)
    };
    parts.extend(by_the_window(&rng)?);
    parts.push(surface(r, height, hole).round(clear("water")?)?);
    Ok(parts.into())
}
