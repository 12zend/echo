//! Named SI quantity aliases.
//!
//! Every alias takes the scalar type as a generic parameter defaulting to `f64`,
//! so `Length` is `Length<f64>` and `Length<f32>` is the single-precision variant.
//! Dimensions are written as the exponents of (L, M, Ti, I, Th, N, J).

use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

use super::{Dim, Quantity, Scalar};

/// Length, L^1 (m).
///
/// Terms: PH-01-040
pub type Length<T = f64> = Quantity<Dim<P1, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Inverse length (`L^-1`), SI unit `m^-1`. Absorption, scattering and extinction coefficients.
///
/// Terms: PH-08-093
pub type InverseLength<T = f64> = Quantity<Dim<N1, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Area, L^2 (m^2).
///
/// Terms: PH-01-040
pub type Area<T = f64> = Quantity<Dim<P2, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Volume, L^3 (m^3).
///
/// Terms: PH-01-040
pub type Volume<T = f64> = Quantity<Dim<P3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Time, T^1 (s).
///
/// Terms: PH-01-040
pub type Time<T = f64> = Quantity<Dim<Z0, Z0, P1, Z0, Z0, Z0, Z0>, T>;

/// Alias of [`Time`] for readability at call sites that count seconds.
pub type Seconds<T = f64> = Time<T>;

/// Mass, M^1 (kg).
///
/// Terms: PH-01-040
pub type Mass<T = f64> = Quantity<Dim<Z0, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Thermodynamic temperature, Θ^1 (K).
///
/// Terms: PH-01-040
pub type Temperature<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, P1, Z0, Z0>, T>;

/// Frequency, T^-1 (Hz).
///
/// Terms: PH-01-040
pub type Frequency<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Speed or velocity, L^1 T^-1 (m s^-1).
///
/// Terms: PH-01-040
pub type Velocity<T = f64> = Quantity<Dim<P1, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Acceleration, L^1 T^-2 (m s^-2).
///
/// Terms: PH-01-040
pub type Acceleration<T = f64> = Quantity<Dim<P1, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Force, M^1 L^1 T^-2 (N = kg m s^-2).
///
/// Terms: PH-01-040
pub type Force<T = f64> = Quantity<Dim<P1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Energy, M^1 L^2 T^-2 (J = kg m^2 s^-2).
///
/// Terms: PH-01-040
pub type Energy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Power, M^1 L^2 T^-3 (W = kg m^2 s^-3).
///
/// Terms: PH-01-040
pub type Power<T = f64> = Quantity<Dim<P2, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Pressure, M^1 L^-1 T^-2 (Pa = kg m^-1 s^-2).
///
/// Terms: PH-01-040
pub type Pressure<T = f64> = Quantity<Dim<N1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Mass density, M^1 L^-3 (kg m^-3).
///
/// Terms: PH-01-040
pub type Density<T = f64> = Quantity<Dim<N3, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Linear momentum, M^1 L^1 T^-1 (kg m s^-1).
///
/// Terms: PH-01-040
pub type Momentum<T = f64> = Quantity<Dim<P1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Angular momentum, M^1 L^2 T^-1 (kg m^2 s^-1).
///
/// Terms: PH-01-040
pub type AngularMomentum<T = f64> = Quantity<Dim<P2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Electric charge, I^1 T^1 (C = A s).
///
/// Terms: PH-01-040
pub type ElectricCharge<T = f64> = Quantity<Dim<Z0, Z0, P1, P1, Z0, Z0, Z0>, T>;

/// Electric current, I^1 (A).
///
/// Terms: PH-01-040
pub type ElectricCurrent<T = f64> = Quantity<Dim<Z0, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Amount of substance, N^1 (mol).
///
/// Terms: PH-01-040
pub type AmountOfSubstance<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Luminous intensity, J^1 (cd).
///
/// Terms: PH-01-040
pub type LuminousIntensity<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, Z0, Z0, P1>, T>;

/// Radiance, W m^-2 sr^-1, which is M^1 T^-3 since the steradian is dimensionless.
///
/// Terms: PH-08-059
pub type Radiance<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Spectral radiance per unit wavelength, M^1 L^-1 T^-3.
///
/// The internal value is always in SI units: W sr^-1 m^-2 m^-1 = kg m^-1 s^-3.
/// Wavelength-resolved data is usually given per nanometre, so
/// [`SpectralRadiance::from_w_per_sr_m2_nm`] and
/// [`SpectralRadiance::to_w_per_sr_m2_nm`] convert to and from that unit.
///
/// Terms: PH-08-059
pub type SpectralRadiance<T = f64> = Quantity<Dim<N1, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Dimensionless ratio, all exponents zero.
///
/// Terms: PH-01-040
pub type Dimensionless<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Conversion factor from nm^-1 to m^-1: 1 nm^-1 = 10^9 m^-1.
const PER_NM_TO_PER_M: f64 = 1.0e9;

impl<T: Scalar> Dimensionless<T> {
    /// Extracts the plain numeric value of a dimensionless quantity.
    ///
    /// Terms: PH-01-040
    #[inline]
    pub fn into_scalar(self) -> T {
        self.value()
    }
}

impl<T: Scalar> SpectralRadiance<T> {
    /// Builds a spectral radiance from a value in W sr^-1 m^-2 nm^-1.
    ///
    /// The steradian is dimensionless, so this is W m^-2 nm^-1 per steradian.
    /// Because 1 nm^-1 = 10^9 m^-1, the stored SI value is `x * 1e9`.
    ///
    /// Terms: PH-08-059
    #[inline]
    pub fn from_w_per_sr_m2_nm(x: T) -> Self {
        Self::new(x * T::from_f64(PER_NM_TO_PER_M))
    }

    /// Returns the value in W sr^-1 m^-2 nm^-1.
    ///
    /// This divides the SI value by `1e9`, the inverse of
    /// [`SpectralRadiance::from_w_per_sr_m2_nm`].
    ///
    /// Terms: PH-08-059
    #[inline]
    pub fn to_w_per_sr_m2_nm(self) -> T {
        self.value() / T::from_f64(PER_NM_TO_PER_M)
    }
}
