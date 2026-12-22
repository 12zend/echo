//! Compile-time dimensioned physical quantities (SI base units).
//!
//! Every physical quantity is a [`Quantity`] that carries its SI dimension as a
//! type. Adding quantities of different dimensions is a compile error. Products
//! and quotients combine dimensions through `typenum` integer arithmetic.
//!
//! ```
//! use echo_core::units::{Force, Length, Energy, Mass, Acceleration};
//!
//! let f: Force = Mass::new(2.0) * Acceleration::new(3.0);
//! let e: Energy = f * Length::new(4.0);
//! assert_eq!(e.value(), 24.0);
//! ```
//!
//! Values are always stored in SI units. Spectral radiance is the one exception
//! in common use: wavelength data is usually given per nanometre, so
//! [`SpectralRadiance::from_w_per_sr_m2_nm`] and
//! [`SpectralRadiance::to_w_per_sr_m2_nm`] convert explicitly (1 nm^-1 = 10^9 m^-1).
//!
//! Terms: PH-01-040, PH-01-047

mod alias;
mod dim;
mod quantity;
mod scalar;

pub use alias::{
    Acceleration, AmountOfSubstance, AngularMomentum, Area, Density, Dimensionless, ElectricCharge,
    ElectricCurrent, Energy, Force, Frequency, InverseLength, Length, LuminousIntensity, Mass,
    Momentum, Power, Pressure, Radiance, Seconds, SpectralRadiance, Temperature, Time, Velocity,
    Volume,
};
pub use dim::{Dim, DimSig, Dimension};
pub use quantity::Quantity;
pub use scalar::Scalar;
