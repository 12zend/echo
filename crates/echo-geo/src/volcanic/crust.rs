//! One-dimensional solidification of a lava column with latent heat (enthalpy method).
//!
//! The column is `0 ≤ x ≤ depth`. `x = 0` is the surface, held at `T_s`. The far end (`x = depth`)
//! is held at the initial temperature, which stands in for the semi-infinite melt below the crust.
//! Properties (`k`, `ρ`, `c_p`, `L`) are constant and equal in the solid and liquid, so the
//! diffusivity `κ = k / (ρ c_p)` is one value.
//!
//! Volumetric enthalpy `H` (J m⁻³), measured from the solid at the melting point:
//!
//! - `H < 0`: solid, `T = T_m + H / (ρ c_p)`;
//! - `0 ≤ H ≤ ρ L`: at the melting point, `T = T_m` (the front);
//! - `H > ρ L`: liquid, `T = T_m + (H − ρ L) / (ρ c_p)`.
//!
//! With `L = 0` the front has zero width and the model is pure conduction.
//!
//! The explicit scheme is stable for `Δt ≤ Δx² / (2κ)`. The solidification front is the point
//! where `H` crosses zero, found by linear interpolation between cell centres.
//!
//! Neumann's solution for a melt at `T_m` with a surface at `T_s < T_m` gives the front at
//! `s(t) = 2 λ √(κ t)` with `√π λ e^{λ²} erf(λ) = St`, where `St = c_p (T_m − T_s) / L`. The erfc
//! solution is the limit `L = 0`: `T = T_s + (T_0 − T_s) erf(x / (2 √(κ t)))`.
//!
//! Terms: PH-13-011

use echo_core::units::{Density, Length, Temperature, Time};

use super::{AreaEnergy, SpecificEnergy, SpecificHeat, ThermalConductivity, VolcanicError};
use crate::surface_climate::Irradiance;
use echo_core::units::Quantity;

/// Physical properties of the crust and melt.
///
/// Terms: PH-13-011
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrustMaterial {
    /// Thermal conductivity `k`.
    pub conductivity: ThermalConductivity,
    /// Density `ρ`.
    pub density: Density,
    /// Specific heat `c_p`.
    pub specific_heat: SpecificHeat,
    /// Latent heat of solidification `L` (zero for pure conduction).
    pub latent_heat: SpecificEnergy,
    /// Melting temperature `T_m`.
    pub melt_temperature: Temperature,
}

/// The 1-D column and its state.
///
/// Terms: PH-13-011
#[derive(Clone, Debug)]
pub struct CrustColumn {
    k: f64,
    rho: f64,
    cp: f64,
    latent: f64,
    t_melt: f64,
    t_surface: f64,
    t_far: f64,
    dx: f64,
    enthalpy: Vec<f64>,
    time: f64,
    boundary_in: f64,
    boundary_out: f64,
}

/// Checks a value is finite and strictly positive.
fn positive(name: &str, v: f64) -> Result<f64, VolcanicError> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(VolcanicError(format!(
            "{name} must be positive and finite, got {v}"
        )))
    }
}

impl CrustColumn {
    /// Creates a column of `cells` equal cells over `depth`, uniformly at `initial`.
    ///
    /// # Errors
    /// Returns an error if a property is not positive, the latent heat is negative, `cells < 2`,
    /// or the initial temperature is not finite.
    ///
    /// Terms: PH-13-011
    pub fn new(
        material: CrustMaterial,
        depth: Length,
        cells: usize,
        initial: Temperature,
        surface: Temperature,
    ) -> Result<Self, VolcanicError> {
        let k = positive("conductivity", material.conductivity.value())?;
        let rho = positive("density", material.density.value())?;
        let cp = positive("specific heat", material.specific_heat.value())?;
        let latent = material.latent_heat.value();
        if !(latent.is_finite() && latent >= 0.0) {
            return Err(VolcanicError(format!(
                "latent heat must be non-negative, got {latent}"
            )));
        }
        let depth = positive("depth", depth.value())?;
        if cells < 2 {
            return Err(VolcanicError("at least two cells are needed".into()));
        }
        let t_melt = material.melt_temperature.value();
        let t0 = initial.value();
        if !(t_melt.is_finite() && t0.is_finite() && surface.value().is_finite()) {
            return Err(VolcanicError("temperatures must be finite".into()));
        }
        let mut column = Self {
            k,
            rho,
            cp,
            latent,
            t_melt,
            t_surface: surface.value(),
            t_far: t0,
            dx: depth / cells as f64,
            enthalpy: Vec::new(),
            time: 0.0,
            boundary_in: 0.0,
            boundary_out: 0.0,
        };
        let h0 = column.enthalpy_of(t0);
        column.enthalpy = vec![h0; cells];
        Ok(column)
    }

    /// Thermal diffusivity `κ = k / (ρ c_p)` (m² s⁻¹).
    fn kappa(&self) -> f64 {
        self.k / (self.rho * self.cp)
    }

    /// Enthalpy (J m⁻³) of the state at temperature `t`, with liquid at `T_m` counted as `ρ L`.
    fn enthalpy_of(&self, t: f64) -> f64 {
        if t < self.t_melt {
            self.rho * self.cp * (t - self.t_melt)
        } else {
            self.rho * self.latent + self.rho * self.cp * (t - self.t_melt)
        }
    }

    /// Temperature (K) from the enthalpy `h` (J m⁻³).
    fn temperature_of(&self, h: f64) -> f64 {
        let rl = self.rho * self.latent;
        if h < 0.0 {
            self.t_melt + h / (self.rho * self.cp)
        } else if h <= rl {
            self.t_melt
        } else {
            self.t_melt + (h - rl) / (self.rho * self.cp)
        }
    }

    /// Largest stable explicit time step `dx² / (2κ)`.
    ///
    /// Terms: PH-13-011
    pub fn max_stable_step(&self) -> Time {
        Time::new(self.dx * self.dx / (2.0 * self.kappa()))
    }

    /// Advances the column by `dt`.
    ///
    /// Fluxes (positive into the column from the surface, positive out at the far end) are
    /// accumulated for the energy budget.
    ///
    /// # Errors
    /// Returns an error if `dt` is not positive or exceeds `max_stable_step()`.
    ///
    /// Terms: PH-13-011
    pub fn step(&mut self, dt: Time) -> Result<(), VolcanicError> {
        let dt = dt.value();
        let max = self.max_stable_step().value();
        if !(dt > 0.0 && dt <= max * (1.0 + 1e-12)) {
            return Err(VolcanicError(format!(
                "time step {dt} s is outside (0, {max}]"
            )));
        }
        let n = self.enthalpy.len();
        let temps: Vec<f64> = self
            .enthalpy
            .iter()
            .map(|&h| self.temperature_of(h))
            .collect();
        // Flux at each interior face i+1/2 between cell i and i+1, positive in +x.
        let interior = |i: usize| self.k * (temps[i] - temps[i + 1]) / self.dx;
        let q_left = 2.0 * self.k * (self.t_surface - temps[0]) / self.dx;
        let q_right = 2.0 * self.k * (temps[n - 1] - self.t_far) / self.dx;
        for i in 0..n {
            let q_in = if i == 0 { q_left } else { interior(i - 1) };
            let q_out = if i == n - 1 { q_right } else { interior(i) };
            self.enthalpy[i] += dt / self.dx * (q_in - q_out);
        }
        self.boundary_in += dt * q_left;
        self.boundary_out += dt * q_right;
        self.time += dt;
        Ok(())
    }

    /// Temperatures of the cells, from the surface down (K).
    ///
    /// Terms: PH-13-011
    pub fn temperatures(&self) -> Vec<Temperature> {
        self.enthalpy
            .iter()
            .map(|&h| Temperature::new(self.temperature_of(h)))
            .collect()
    }

    /// Depth of the solidification front (the crust thickness), by interpolation of `H = 0`.
    ///
    /// Returns zero if the surface cell is not solid, and the column depth if no cell is liquid.
    ///
    /// Terms: PH-13-011
    pub fn front_depth(&self) -> Length {
        let n = self.enthalpy.len();
        match self.enthalpy.iter().position(|&h| h >= 0.0) {
            None => Length::new(n as f64 * self.dx),
            Some(0) => Length::new(0.0),
            Some(j) => {
                let (h0, h1) = (self.enthalpy[j - 1], self.enthalpy[j]);
                let frac = -h0 / (h1 - h0);
                Length::new((j as f64 - 0.5 + frac) * self.dx)
            }
        }
    }

    /// Elapsed simulated time.
    ///
    /// Terms: PH-13-011
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Stored energy per unit surface area `Σ H Δx` (J m⁻²), relative to the solid at `T_m`.
    ///
    /// Terms: PH-13-011
    pub fn stored_energy_per_area(&self) -> AreaEnergy {
        Quantity::new(self.enthalpy.iter().sum::<f64>() * self.dx)
    }

    /// Net energy per unit area that entered through the surface minus the far end (J m⁻²).
    ///
    /// For an exact discrete budget, `stored_energy_per_area` changes by this amount.
    ///
    /// Terms: PH-13-011
    pub fn net_boundary_energy_per_area(&self) -> AreaEnergy {
        Quantity::new(self.boundary_in - self.boundary_out)
    }

    /// Surface heat flux at the latest step, for diagnostics (W m⁻²), positive into the column.
    ///
    /// Terms: PH-13-011
    pub fn surface_flux(&self) -> Irradiance {
        let t0 = self.temperature_of(self.enthalpy[0]);
        Quantity::new(2.0 * self.k * (self.t_surface - t0) / self.dx)
    }
}

/// Error function, by the Maclaurin series for `|x| ≤ 2.5` and a continued fraction beyond.
///
/// Terms: PH-13-011
pub fn erf(x: f64) -> f64 {
    if x.abs() <= 2.5 {
        let mut sum = 0.0;
        let mut term = x; // (-1)^n x^(2n+1) / n!
        for n in 0..200 {
            sum += term / (2 * n + 1) as f64;
            term *= -x * x / (n as f64 + 1.0);
            if term.abs() < 1e-18 {
                break;
            }
        }
        return 2.0 / std::f64::consts::PI.sqrt() * sum;
    }
    let sign = x.signum();
    let ax = x.abs();
    let mut cf = ax;
    for n in (1..=80).rev() {
        cf = ax + (n as f64 / 2.0) / cf;
    }
    let erfc = (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * cf);
    sign * (1.0 - erfc)
}

/// Solves Neumann's relation `√π λ e^{λ²} erf(λ) = St` for `λ > 0` by bisection.
///
/// # Errors
/// Returns an error if `St` is not positive and finite.
///
/// Terms: PH-13-011
pub fn neumann_lambda(stefan: f64) -> Result<f64, VolcanicError> {
    if !(stefan.is_finite() && stefan > 0.0) {
        return Err(VolcanicError(format!(
            "Stefan number must be positive, got {stefan}"
        )));
    }
    let f = |l: f64| std::f64::consts::PI.sqrt() * l * (l * l).exp() * erf(l) - stefan;
    let (mut lo, mut hi) = (0.0_f64, 10.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Stefan number `St = c_p (T_m − T_s) / L` of a crust growing from a surface at `T_s`.
///
/// Terms: PH-13-011
pub fn stefan_number(material: &CrustMaterial, surface: Temperature) -> Result<f64, VolcanicError> {
    let cp = material.specific_heat.value();
    let latent = material.latent_heat.value();
    if !(latent.is_finite() && latent > 0.0) {
        return Err(VolcanicError(
            "the Stefan number needs a positive latent heat".into(),
        ));
    }
    Ok(cp * (material.melt_temperature.value() - surface.value()) / latent)
}
