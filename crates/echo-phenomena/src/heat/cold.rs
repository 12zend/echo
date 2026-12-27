//! Ice in a glass of water, and other cold things.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Pressure, Temperature};
use echo_thermo::water::{ice, liquid, phase};

use super::tools::{
    STEM, contents, in_water, rounded_cube, split, surface, thermometer, tumbler,
};
use crate::shapes::v;
use crate::surfaces::clear;
use crate::{Cx, Parts};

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
        Ok((
            ice,
            self.room - (self.room - celsius) * (-left / tau).exp(),
        ))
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
    let mut parts: Vec<echo_light::integrator::Primitive> = Vec::new();
    parts.push(tumbler(r, wall, base, high).round(clear("N-BK7")?)?);
    parts.push(contents(r, base, level).with(clear("water")?)?);
    // The cubes, three to a layer, stacked as they float.
    let rng = Rng::new(cx.count("seed") as u64, 0x0610);
    let fraction = left / mix.ice;
    let s = side * fraction.cbrt();
    let mut cubes: Vec<(f64, f64, f64, f64, usize)> = Vec::new();
    // Cubes that the water surface cuts: middle and turn.
    let mut pierce: Vec<(f64, f64, f64)> = Vec::new();
    if left > 0.0 {
        let ring = 0.66 * side;
        for i in 0..n {
            let (layer, slot) = (i / 3, i % 3);
            let u = |k| rng.uniform_f64(i as u32, 1, k) - 0.5;
            let angle = (105.0 + 120.0 * slot as f64 + 14.0 * u(0)).to_radians();
            let radius = ring * (1.0 + 0.12 * u(1)) - 0.25 * (side - s);
            cubes.push((
                radius * angle.cos(),
                radius * angle.sin(),
                angle + 0.3 * u(2),
                0.004 * u(3),
                layer,
            ));
        }
        // Height of the bottom of the stack at which the water bears the ice.
        let under = |bottom: f64| -> f64 {
            cubes
                .iter()
                .map(|c| {
                    let lo = bottom + c.4 as f64 * s + c.3;
                    (level - lo).clamp(0.0, s) * s * s
                })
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
        let bottom = lo.max(base + 0.0005);
        let sharp = 3.0 + 7.0 * fraction;
        for (i, c) in cubes.iter().enumerate() {
            let u = |k| rng.uniform_f64(i as u32, 2, k) - 0.5;
            let mut cube = rounded_cube(0.5 * s, sharp, 10);
            let (tilt_a, tilt_b) = (0.2 * u(0), 0.2 * u(1));
            let (sy, cy) = c.2.sin_cos();
            let centre = v(c.0, bottom + (c.4 as f64 + 0.5) * s + c.3, c.1);
            if (centre.y - level).abs() < 0.5 * s {
                pierce.push((c.0, c.1, c.2));
            }
            cube.map(|p| {
                // Small tilts, then the turn about the vertical.
                let p = v(p.x, p.y + tilt_a * p.x + tilt_b * p.z, p.z - tilt_b * p.y);
                v(cy * p.x - sy * p.z, p.y, sy * p.x + cy * p.z) + centre
            });
            parts.extend(split(cube, level, in_water("ice")?, clear("ice")?)?);
        }
    }
    // A thermometer stands in the gap of the stack and leans on the rim.
    let toward = 45f64.to_radians();
    let (dx, dz) = (toward.cos(), toward.sin());
    let foot = v(0.012 * dx, base + 0.0004, 0.012 * dz);
    let rim = v((r - STEM) * dx, high, (r - STEM) * dz);
    let along = (rim - foot).normalized();
    let front = v(0.3, 0.0, 1.0);
    parts.extend(thermometer(foot, along, front, celsius, Some(level))?);
    let at_level = foot + along * ((level - foot.y) / along.y);
    let s_eff = 0.5 * s * 0.97;
    let hole = |x: f64, z: f64| {
        if (x - at_level.x).hypot(z - at_level.z) < STEM / along.y {
            return true;
        }
        pierce.iter().any(|c| {
                let (sy, cy) = c.2.sin_cos();
                let (px, pz) = (x - c.0, z - c.1);
                let (lx, lz) = (cy * px + sy * pz, -sy * px + cy * pz);
            lx.abs() < s_eff && lz.abs() < s_eff
        })
    };
    parts.push(surface(r - 2e-5, level, hole).with(clear("water")?)?);
    Ok(parts.into())
}
