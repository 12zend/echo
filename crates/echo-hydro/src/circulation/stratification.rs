//! Density stratification and the buoyancy frequency (PH-10-011 T0/T1, PH-10-005 T0).
//!
//! With `z` upward, the buoyancy frequency is `N^2 = -(g / rho_0) d(rho)/dz`. With the
//! linear equation of state `rho = rho_0 [1 - alpha (T - T_0) + beta (S - S_0)]`, this
//! becomes `N^2 = g (alpha dT/dz - beta dS/dz)` (Gill, 1982; the TEOS-10 reference is
//! not used here). `N^2 > 0` is stable, and `N^2 < 0` is convectively unstable, which is
//! the sign convention of the card.
//!
//! The linear equation of state is valid for water temperature 0–30 °C and salinity
//! 30–40 g kg^-1 (card PH-10-003). The seawater coefficients `alpha` and `beta` are inputs
//! and are not given defaults here, because their sources are not verified (TEOS-10 is
//! the reference to confirm).
//!
//! Salinity is passed as a dimensionless ratio in `g kg^-1`, so `beta` is per `(g kg^-1)`.
//!
//! Terms: PH-10-011, PH-10-005

use core::fmt;

use echo_core::units::{Acceleration, Density, Dim, Dimensionless, InverseLength, Quantity};
use typenum::{N1, N2, N4, P1, Z0};

/// Thermal expansion coefficient `alpha`, in `K^-1`.
///
/// Terms: PH-10-011
pub type ThermalExpansion<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, N1, Z0, Z0>, T>;

/// Vertical temperature gradient `dT/dz`, in `K m^-1`.
///
/// Terms: PH-10-011
pub type TemperatureGradient<T = f64> = Quantity<Dim<N1, Z0, Z0, Z0, P1, Z0, Z0>, T>;

/// Vertical density gradient `d(rho)/dz`, in `kg m^-4`.
///
/// Terms: PH-10-011
pub type DensityGradient<T = f64> = Quantity<Dim<N4, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Squared buoyancy frequency `N^2`, in `s^-2`.
///
/// Terms: PH-10-011
pub type FrequencySquared<T = f64> = Quantity<Dim<Z0, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Static stability of a water column, judged from the sign of `N^2`.
///
/// Terms: PH-10-011
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stability {
    /// `N^2 > 0`: a displaced parcel returns.
    Stable,
    /// `N^2 == 0`: a displaced parcel stays where it is.
    Neutral,
    /// `N^2 < 0`: a displaced parcel keeps moving and the layer convects.
    Unstable,
}

impl fmt::Display for Stability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stable => write!(f, "stable"),
            Self::Neutral => write!(f, "neutral"),
            Self::Unstable => write!(f, "unstable"),
        }
    }
}

/// Classifies the stability of a column from `N^2`.
///
/// Terms: PH-10-011
pub fn stability(n_squared: FrequencySquared<f64>) -> Stability {
    let n2 = n_squared.value();
    if n2 > 0.0 {
        Stability::Stable
    } else if n2 < 0.0 {
        Stability::Unstable
    } else {
        Stability::Neutral
    }
}

/// Buoyancy frequency `N^2 = -(g / rho_0) d(rho)/dz` from a density profile.
///
/// Terms: PH-10-011
pub fn buoyancy_frequency_squared(
    gravity: Acceleration<f64>,
    reference_density: Density<f64>,
    density_gradient: DensityGradient<f64>,
) -> FrequencySquared<f64> {
    FrequencySquared::new(-gravity.value() / reference_density.value() * density_gradient.value())
}

/// Buoyancy frequency `N^2 = g (alpha dT/dz - beta dS/dz)` from the linear equation of
/// state.
///
/// `dsal_dz` is the vertical gradient of the salinity in `g kg^-1` per metre. `beta` is
/// the haline contraction coefficient per `g kg^-1`. Both are dimensionless ratios.
///
/// Terms: PH-10-011
pub fn linear_eos_buoyancy_squared(
    gravity: Acceleration<f64>,
    alpha: ThermalExpansion<f64>,
    beta: Dimensionless<f64>,
    dtemp_dz: TemperatureGradient<f64>,
    dsal_dz: InverseLength<f64>,
) -> FrequencySquared<f64> {
    let thermal = alpha.value() * dtemp_dz.value();
    let haline = beta.value() * dsal_dz.value();
    FrequencySquared::new(gravity.value() * (thermal - haline))
}
