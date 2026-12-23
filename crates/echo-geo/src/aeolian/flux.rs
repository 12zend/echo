//! Saltation flux, threshold friction velocity and the Bagnold law.
//!
//! Units: `MassFlux` is kg m⁻¹ s⁻¹. The Bagnold (1941) flux on a flat, uniform
//! sand bed is
//!
//! ```text
//! q = C (ρ_a / g) sqrt(D / d) (u*³ − u*_t³)   for u* > u*_t,  else 0
//! ```
//!
//! with the threshold friction velocity from Bagnold's fluid threshold
//! `u*_t = A sqrt((ρ_s − ρ_a) ρ_a⁻¹ g d)`. The coefficients `C` and `A` are
//! empirical and are supplied by the caller: the card's representative values
//! are `C ≈ 1.8` and `A ≈ 0.1` for `d ≥ 0.25 mm`, but the edition and ranges
//! have not been verified here, so they are not baked in.
//!
//! Terms: PH-13-031, PH-13-032

use typenum::consts::{N1, P1, Z0};

use echo_core::units::{Acceleration, Density, Dim, Dimensionless, Length, Quantity, Velocity};

use super::AeolianError;

/// Sand mass flux per unit width, kg m⁻¹ s⁻¹.
///
/// Terms: PH-13-031
pub type MassFlux<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Parameters of the Bagnold saltation flux (PH-13-031).
///
/// All values are explicit fields; no defaults are embedded. The coefficient
/// `C` is dimensionless; `A` of the threshold is a separate argument of
/// [`threshold_friction_velocity`]. (The card's ranges are unverified: C
/// 1.5–1.8, A ≈ 0.1 for d ≥ 0.25 mm, Bagnold 1941.)
///
/// Terms: PH-13-031
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BagnoldParams {
    /// Bagnold's dimensionless coefficient `C`.
    pub coefficient: Dimensionless,
    /// Air density `ρ_a` (kg m⁻³).
    pub air_density: Density,
    /// Surface gravity `g` (m s⁻²).
    pub gravity: Acceleration,
    /// Bagnold's reference grain diameter `D` (m), usually 0.25 mm.
    pub reference_diameter: Length,
    /// Actual sand grain diameter `d` (m).
    pub grain_diameter: Length,
    /// Threshold friction velocity `u*_t` (m s⁻¹).
    pub threshold_u_star: Velocity,
}

impl BagnoldParams {
    /// Checks that all parameters are finite and in their physical ranges.
    ///
    /// Terms: PH-13-031
    pub fn validate(&self) -> Result<(), AeolianError> {
        let vals = [
            self.coefficient.into_scalar(),
            self.air_density.value(),
            self.gravity.value(),
            self.reference_diameter.value(),
            self.grain_diameter.value(),
            self.threshold_u_star.value(),
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(AeolianError::InvalidParameter(
                "Bagnold parameter must be finite",
            ));
        }
        if self.coefficient.into_scalar() < 0.0 {
            return Err(AeolianError::InvalidParameter(
                "Bagnold coefficient must be non-negative",
            ));
        }
        if self.air_density.value() <= 0.0
            || self.gravity.value() <= 0.0
            || self.reference_diameter.value() <= 0.0
            || self.grain_diameter.value() <= 0.0
            || self.threshold_u_star.value() < 0.0
        {
            return Err(AeolianError::InvalidParameter(
                "Bagnold densities, gravity, diameters and threshold must be positive",
            ));
        }
        Ok(())
    }
}

/// Bagnold's fluid threshold friction velocity `u*_t` for dry sand.
///
/// `u*_t = A sqrt((ρ_s − ρ_a) / ρ_a · g · d)` (Bagnold 1941; the functional
/// form is the logarithmic-law fluid threshold; `A` is empirical and supplied
/// by the caller, for example ≈ 0.1 for `d ≥ 0.25 mm`, unverified here).
///
/// Terms: PH-13-031
pub fn threshold_friction_velocity(
    grain_diameter: Length,
    grain_density: Density,
    air_density: Density,
    gravity: Acceleration,
    threshold_coefficient: Dimensionless,
) -> Result<Velocity, AeolianError> {
    let d = grain_diameter.value();
    let rho_s = grain_density.value();
    let rho_a = air_density.value();
    let g = gravity.value();
    let a = threshold_coefficient.into_scalar();
    if !(d.is_finite() && rho_s.is_finite() && rho_a.is_finite() && g.is_finite() && a.is_finite())
    {
        return Err(AeolianError::InvalidParameter(
            "threshold inputs must be finite",
        ));
    }
    if d <= 0.0 || rho_a <= 0.0 || g <= 0.0 || a <= 0.0 || rho_s <= rho_a {
        return Err(AeolianError::InvalidParameter(
            "threshold requires d > 0, 0 < rho_a < rho_s, g > 0 and A > 0",
        ));
    }
    let arg = (rho_s - rho_a) / rho_a * g * d;
    Ok(Velocity::new(a * arg.sqrt()))
}

/// Bagnold-flux numerator for a validated parameter set.
///
/// Returns `K (u*³ − u*_t³)_+` where `K = C (ρ_a/g) sqrt(D/d)`. Used
/// internally by the grid solver after validating once per step.
pub(crate) fn bagnold_flux_unchecked(u_star: f64, params: &BagnoldParams) -> f64 {
    let ut = params.threshold_u_star.value();
    if u_star <= ut {
        return 0.0;
    }
    let c = params.coefficient.into_scalar();
    let k = c * params.air_density.value() / params.gravity.value()
        * (params.reference_diameter.value() / params.grain_diameter.value()).sqrt();
    k * (u_star * u_star * u_star - ut * ut * ut)
}

/// Bagnold saltation mass flux on a flat, uniform dry sand bed, with threshold.
///
/// `q = C (ρ_a / g) sqrt(D / d) (u*³ − u*_t³)` for `u* > u*_t` and zero for
/// `u* ≤ u*_t` (Bagnold 1941; the threshold subtraction is the standard
/// piecewise form in the card PH-13-031). At `C = 1.8`, `ρ_a = 1.2`,
/// `g = 9.81`, `u* = 0.5`, `d = D` and `u*_t = 0`, this gives
/// `2.7522936 × 10⁻² kg m⁻¹ s⁻¹`, the card's hand-check value.
///
/// Terms: PH-13-031
pub fn bagnold_flux(u_star: Velocity, params: &BagnoldParams) -> Result<MassFlux, AeolianError> {
    params.validate()?;
    let u = u_star.value();
    if !u.is_finite() || u < 0.0 {
        return Err(AeolianError::InvalidParameter(
            "friction velocity must be finite and non-negative",
        ));
    }
    Ok(MassFlux::new(bagnold_flux_unchecked(u, params)))
}

/// Logarithmic sensitivity `d ln q / d ln u*` of the Bagnold flux above threshold.
///
/// For `q = K (u*³ − u*_t³)` and `u* > u*_t`, this is `3 u*³ / (u*³ − u*_t³)`.
/// It is the factor that turns a fractional friction-velocity perturbation into
/// a fractional saturated-flux perturbation in the linear stability analysis.
///
/// Terms: PH-13-031, PH-13-032
pub fn flux_logarithmic_sensitivity(
    u_star: Velocity,
    params: &BagnoldParams,
) -> Result<Dimensionless, AeolianError> {
    params.validate()?;
    let u = u_star.value();
    let ut = params.threshold_u_star.value();
    if !u.is_finite() || u <= ut || u < 0.0 {
        return Err(AeolianError::OutOfRange(
            "linear flux sensitivity requires u* > u*_t",
        ));
    }
    let u3 = u * u * u;
    let ut3 = ut * ut * ut;
    Ok(Dimensionless::new(3.0 * u3 / (u3 - ut3)))
}
