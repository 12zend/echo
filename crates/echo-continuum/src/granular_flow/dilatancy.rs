//! Reynolds dilatancy of a dense granular layer in simple shear (T1).
//!
//! The simple-shear definition of the card is `d eps_v / d gamma = tan(psi)`
//! with positive dilation, dilation angle `psi`, volumetric strain `eps_v`
//! and engineering shear strain `gamma`. Bolton's plane-strain correlation
//! between peak and critical-state friction angles is
//! `phi_p - phi_cv = 0.8 psi`.
//!
//! Terms: PH-04-056

use echo_core::units::{Dimensionless, Length};

use super::{Angle, GranularFlowError, non_negative, positive};

/// Dilatancy ratio `d eps_v / d gamma = tan(psi)`.
///
/// Terms: PH-04-056
pub fn dilatancy_rate(dilation_angle: Angle) -> Result<Dimensionless, GranularFlowError> {
    let psi = non_negative("dilation_angle", dilation_angle.value())?;
    if psi >= core::f64::consts::FRAC_PI_2 {
        return Err(GranularFlowError::InvalidParameter("dilation_angle"));
    }
    Ok(Dimensionless::new(psi.tan()))
}

/// Bolton's peak friction angle `phi_p = phi_cv + 0.8 psi` (radians).
///
/// Terms: PH-04-056
pub fn peak_friction_angle(
    critical_state_angle: Angle,
    dilation_angle: Angle,
) -> Result<Angle, GranularFlowError> {
    let phi_cv = non_negative("critical_state_angle", critical_state_angle.value())?;
    let psi = non_negative("dilation_angle", dilation_angle.value())?;
    if phi_cv >= core::f64::consts::FRAC_PI_2 || psi >= core::f64::consts::FRAC_PI_2 {
        return Err(GranularFlowError::InvalidParameter("angle"));
    }
    Ok(Angle::new(phi_cv + 0.8 * psi))
}

/// Void ratio at a given engineering volumetric strain,
/// `e = e0 + (1 + e0) eps_v`.
///
/// Terms: PH-04-056
pub fn initial_void_ratio_from_height(
    initial_void_ratio: Dimensionless,
    volumetric_strain: Dimensionless,
) -> Result<Dimensionless, GranularFlowError> {
    let e0 = non_negative("initial_void_ratio", initial_void_ratio.value())?;
    let eps = volumetric_strain.value();
    if !eps.is_finite() || eps <= -1.0 {
        return Err(GranularFlowError::InvalidParameter("volumetric_strain"));
    }
    Ok(Dimensionless::new(e0 + (1.0 + e0) * eps))
}

/// One sample of the sheared layer.
///
/// Terms: PH-04-056
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShearSample {
    /// Engineering shear strain `gamma`.
    pub shear_strain: Dimensionless,
    /// Engineering volumetric strain `eps_v`.
    pub volumetric_strain: Dimensionless,
    /// Layer height `h` (m).
    pub height: Length,
    /// Void ratio `e`.
    pub void_ratio: Dimensionless,
}

/// Integrates simple shear from rest for `steps` strain increments.
///
/// Starts at height `initial_height`, void ratio `initial_void_ratio` and
/// zero volumetric strain; each step advances `gamma` by `shear_strain / steps`
/// and `eps_v` by `tan(psi) d gamma`, then updates height and void ratio.
///
/// Terms: PH-04-056
pub fn shear_layer(
    initial_height: Length,
    initial_void_ratio: Dimensionless,
    dilation_angle: Angle,
    total_shear_strain: Dimensionless,
    steps: usize,
) -> Result<Vec<ShearSample>, GranularFlowError> {
    let h0 = positive("initial_height", initial_height.value())?;
    let e0 = non_negative("initial_void_ratio", initial_void_ratio.value())?;
    let rate = dilatancy_rate(dilation_angle)?.value();
    let total = non_negative("total_shear_strain", total_shear_strain.value())?;
    if steps == 0 {
        return Err(GranularFlowError::InvalidParameter("steps"));
    }
    let dg = total / steps as f64;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(ShearSample {
        shear_strain: Dimensionless::new(0.0),
        volumetric_strain: Dimensionless::new(0.0),
        height: Length::new(h0),
        void_ratio: Dimensionless::new(e0),
    });
    for i in 1..=steps {
        let gamma = i as f64 * dg;
        let eps = gamma * rate;
        let height = h0 * (1.0 + eps);
        let void_ratio = e0 + (1.0 + e0) * eps;
        out.push(ShearSample {
            shear_strain: Dimensionless::new(gamma),
            volumetric_strain: Dimensionless::new(eps),
            height: Length::new(height),
            void_ratio: Dimensionless::new(void_ratio),
        });
    }
    Ok(out)
}
