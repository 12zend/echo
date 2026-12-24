//! Mantle convection: Rayleigh number, 2D free-slip linear stability and the
//! empirical Nusselt scaling.
//!
//! Terms: PH-13-023

use echo_core::units::{Acceleration, Density, Length};

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// Rayleigh number `Ra = rho g alpha Delta T d^3 / (kappa eta)`.
///
/// `rho` in kg m^-3, `alpha` in K^-1, `delta_temperature` in K, `thickness` in m,
/// `diffusivity` in m^2 s^-1, `viscosity` in Pa s.
///
/// Terms: PH-13-023
pub fn rayleigh_number(
    density: Density,
    thermal_expansion: f64,
    delta_temperature: f64,
    thickness: Length,
    diffusivity: f64,
    viscosity_pa_s: f64,
    gravity: Acceleration,
) -> Result<f64, &'static str> {
    if !positive(density.value())
        || !positive(thickness.value())
        || !positive(diffusivity)
        || !positive(viscosity_pa_s)
        || !positive(gravity.value())
    {
        return Err("invalid Rayleigh number parameters");
    }
    let d = thickness.value();
    Ok(
        density.value() * gravity.value() * thermal_expansion * delta_temperature * d * d * d
            / (diffusivity * viscosity_pa_s),
    )
}

/// Critical Rayleigh number for two free-slip boundaries:
/// `Ra_c = 27 pi^4 / 4` (Chandrasekhar 1961).
///
/// Terms: PH-13-023
pub fn critical_rayleigh_2d_free_slip() -> f64 {
    27.0 * std::f64::consts::PI.powi(4) / 4.0
}

/// Linear growth rate of a 2D free-slip convection mode in the infinite-Prandtl
/// approximation: `sigma = -S + Ra k^2 / S^2` with `S = (n pi)^2 + k^2`.
///
/// Terms: PH-13-023
pub fn linear_growth_rate(rayleigh: f64, wave_number: f64, vertical_mode: u32) -> f64 {
    let n = (vertical_mode.max(1)) as f64;
    let s = (n * std::f64::consts::PI).powi(2) + wave_number * wave_number;
    -s + rayleigh * wave_number * wave_number / (s * s)
}

/// Nusselt number from the empirical high-Ra scaling `Nu ~ (Ra / Ra_c)^(1/3)`
/// above onset, `1` below onset. The prefactor is the onset value; card
/// PH-13-023 notes that the empirical prefactor is unconfirmed.
///
/// Terms: PH-13-023
pub fn nusselt_number(rayleigh: f64) -> f64 {
    let critical = critical_rayleigh_2d_free_slip();
    if rayleigh <= critical {
        1.0
    } else {
        (rayleigh / critical).cbrt()
    }
}
