//! Linear dispersion relation of surface waves under gravity and surface tension.
//!
//! `omega^2 = (g k + sigma k^3 / rho) tanh(k h)`, for linear, inviscid, irrotational
//! potential flow with a free surface (Lamb, *Hydrodynamics*, 1932; the edition is not yet
//! verified against the text). The deep-water limit uses `tanh -> 1`.
//!
//! Terms: PH-05-035, PH-05-036, PH-05-037

use echo_core::units::{
    Acceleration, Density, Dim, Frequency, InverseLength, Length, Quantity, Velocity,
};
use typenum::{N2, P1, Z0};

/// Surface tension `sigma` (N m^-1 = kg s^-2).
///
/// Terms: PH-05-036
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Fluid and gravity constants that enter the dispersion relation.
///
/// Values are passed in, not stored as defaults. Water at 20 °C for the tests is
/// `rho = 998.2 kg m^-3` (IAPWS-IF97, unverified) and `sigma = 0.0728 N m^-1` (CRC Handbook, unverified).
///
/// Terms: PH-05-035, PH-05-036
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidProperties {
    /// Gravitational acceleration at the surface.
    pub gravity: Acceleration<f64>,
    /// Liquid density.
    pub density: Density<f64>,
    /// Surface tension against air.
    pub surface_tension: SurfaceTension<f64>,
}

/// Water depth of the basin.
///
/// Terms: PH-05-035
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaterDepth {
    /// Deep water (`k h -> infinity`).
    Infinite,
    /// Finite depth `h`.
    Finite(Length<f64>),
}

/// Errors from the dispersion functions.
///
/// Terms: PH-05-035
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispersionError {
    /// The requested angular frequency is not strictly positive.
    NonPositiveFrequency,
    /// No wavenumber bracket was found (the frequency is unreachable).
    NoBracket,
}

impl std::fmt::Display for DispersionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonPositiveFrequency => write!(f, "angular frequency must be positive"),
            Self::NoBracket => write!(f, "no wavenumber bracket for this frequency"),
        }
    }
}

impl std::error::Error for DispersionError {}

fn depth_factor(k: f64, depth: WaterDepth) -> f64 {
    match depth {
        WaterDepth::Infinite => 1.0,
        WaterDepth::Finite(h) => (k * h.value()).tanh(),
    }
}

/// `omega^2(k)` in SI units.
fn omega_squared(k: f64, fluid: &FluidProperties, depth: WaterDepth) -> f64 {
    let g = fluid.gravity.value();
    let rho = fluid.density.value();
    let sigma = fluid.surface_tension.value();
    (g * k + sigma * k * k * k / rho) * depth_factor(k, depth)
}

/// `d(omega^2)/dk` in SI units.
fn omega_squared_derivative(k: f64, fluid: &FluidProperties, depth: WaterDepth) -> f64 {
    let g = fluid.gravity.value();
    let rho = fluid.density.value();
    let sigma = fluid.surface_tension.value();
    let base = g * k + sigma * k * k * k / rho;
    let dbase = g + 3.0 * sigma * k * k / rho;
    match depth {
        WaterDepth::Infinite => dbase,
        WaterDepth::Finite(h) => {
            let t = (k * h.value()).tanh();
            let sech2 = 1.0 - t * t;
            dbase * t + base * h.value() * sech2
        }
    }
}

/// Angular frequency `omega(k)` of a linear wave with wavenumber `k >= 0`.
///
/// Terms: PH-05-035 (T1), PH-05-036 (T1), PH-05-037 (T1)
pub fn angular_frequency(
    k: InverseLength<f64>,
    fluid: &FluidProperties,
    depth: WaterDepth,
) -> Frequency<f64> {
    debug_assert!(k.value() >= 0.0, "wavenumber must be non-negative");
    Frequency::new(omega_squared(k.value(), fluid, depth).max(0.0).sqrt())
}

/// Phase speed `c = omega / k` for `k > 0`.
///
/// Terms: PH-05-035, PH-05-036, PH-05-037
pub fn phase_speed(
    k: InverseLength<f64>,
    fluid: &FluidProperties,
    depth: WaterDepth,
) -> Velocity<f64> {
    let omega = angular_frequency(k, fluid, depth).value();
    Velocity::new(omega / k.value())
}

/// Group velocity `c_g = d(omega)/dk = (d(omega^2)/dk) / (2 omega)` for `k > 0`.
///
/// Terms: PH-05-035, PH-05-037
pub fn group_velocity(
    k: InverseLength<f64>,
    fluid: &FluidProperties,
    depth: WaterDepth,
) -> Velocity<f64> {
    let omega = angular_frequency(k, fluid, depth).value();
    let d = omega_squared_derivative(k.value(), fluid, depth);
    Velocity::new(d / (2.0 * omega))
}

/// Inverts the dispersion relation: the wavenumber whose angular frequency is `omega`.
///
/// `omega^2(k)` is strictly increasing, so bisection on a bracketed interval converges
/// uniquely.
///
/// Terms: PH-05-035, PH-05-037
pub fn wavenumber_from_frequency(
    omega: Frequency<f64>,
    fluid: &FluidProperties,
    depth: WaterDepth,
) -> Result<InverseLength<f64>, DispersionError> {
    let w = omega.value();
    if w.is_nan() || w <= 0.0 {
        return Err(DispersionError::NonPositiveFrequency);
    }
    let target = w * w;
    let mut hi = 1.0;
    let mut doublings = 0;
    while omega_squared(hi, fluid, depth) < target {
        hi *= 2.0;
        doublings += 1;
        if doublings > 200 {
            return Err(DispersionError::NoBracket);
        }
    }
    let mut lo = 0.0;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if omega_squared(mid, fluid, depth) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(InverseLength::new(0.5 * (lo + hi)))
}

/// Capillary length `sqrt(sigma / (rho g))`, the scale where gravity and surface tension balance.
///
/// Terms: PH-05-036
pub fn capillary_length(fluid: &FluidProperties) -> Length<f64> {
    let sigma = fluid.surface_tension.value();
    let rho = fluid.density.value();
    let g = fluid.gravity.value();
    Length::new((sigma / (rho * g)).sqrt())
}

/// Minimum phase speed of deep-water gravity-capillary waves and its wavenumber.
///
/// `c^2 = g/k + sigma k / rho` has its minimum at `k_m = sqrt(rho g / sigma)` with
/// `c_min = (4 g sigma / rho)^(1/4)`. Derived by setting `d(c^2)/dk = 0`.
///
/// Terms: PH-05-036 (T1)
pub fn minimum_phase_speed(fluid: &FluidProperties) -> (Velocity<f64>, InverseLength<f64>) {
    let g = fluid.gravity.value();
    let rho = fluid.density.value();
    let sigma = fluid.surface_tension.value();
    let c_min = (4.0 * g * sigma / rho).powf(0.25);
    let k_m = (rho * g / sigma).sqrt();
    (Velocity::new(c_min), InverseLength::new(k_m))
}
