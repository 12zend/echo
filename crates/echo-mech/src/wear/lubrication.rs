//! Boundary and mixed lubrication (PH-25-005).
//!
//! - Film-thickness ratio `Lambda = h_min / sqrt(Rq1^2 + Rq2^2)`. The regime limits 1
//!   and 3 are the card's working values and are marked unverified in the card.
//! - Mixed friction law `mu = f_b mu_b + (1 - f_b) mu_f`, where `f_b = W_a / W` is the
//!   load fraction supported by solid contact (NOT the area ratio A_r/A_n).
//! - Solid load `W_a` from the Greenwood-Williamson model of PH-25-001 (reused through
//!   [`crate::tribology::gw`]).
//!
//! Terms: PH-25-005

use echo_core::units::{Dimensionless, Force, Length};

use crate::tribology::gw::{GwContact, GwSurface, gw_contact};

use super::{
    WearError, require_finite, require_non_negative, require_positive, require_unit_interval,
};

/// Lubrication regime from the film-thickness ratio.
///
/// Terms: PH-25-005
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LubricationRegime {
    /// `Lambda < 1`: the asperity tips or adsorbed boundary film carry the load.
    Boundary,
    /// `1 <= Lambda <= 3`: mixed lubrication.
    Mixed,
    /// `Lambda > 3`: separated by a full fluid film.
    FullFilm,
}

/// Film-thickness ratio `Lambda = h_min / sqrt(Rq1^2 + Rq2^2)`.
///
/// Rejects non-positive rms roughnesses and a negative minimum film thickness.
///
/// # Errors
///
/// Returns [`WearError::InvalidInput`] for invalid roughness or film thickness.
///
/// Terms: PH-25-005
pub fn film_thickness_ratio(
    min_film: Length,
    rq1: Length,
    rq2: Length,
) -> Result<Dimensionless, WearError> {
    let h = require_non_negative(min_film.value(), "minimum film thickness")?;
    let r1 = require_positive(rq1.value(), "rms roughness 1")?;
    let r2 = require_positive(rq2.value(), "rms roughness 2")?;
    Ok(Dimensionless::new(h / (r1 * r1 + r2 * r2).sqrt()))
}

/// Classifies the lubrication regime from `Lambda` with the card's limits 1 and 3.
///
/// Terms: PH-25-005
pub fn lubrication_regime(lambda: Dimensionless) -> Result<LubricationRegime, WearError> {
    let l = require_non_negative(lambda.value(), "film-thickness ratio")?;
    if l < 1.0 {
        Ok(LubricationRegime::Boundary)
    } else if l <= 3.0 {
        Ok(LubricationRegime::Mixed)
    } else {
        Ok(LubricationRegime::FullFilm)
    }
}

/// Mixed friction coefficient `mu = f_b mu_b + (1 - f_b) mu_f`.
///
/// `load_fraction` is the fraction `f_b = W_a / W` of the normal load carried by solid
/// contact. Both friction coefficients must be finite and non-negative; `load_fraction`
/// must lie in `[0, 1]`.
///
/// # Errors
///
/// Returns [`WearError::OutOfRange`] for `load_fraction` outside `[0, 1]` and
/// [`WearError::InvalidInput`] for negative or non-finite friction coefficients.
///
/// Terms: PH-25-005
pub fn mixed_friction_coefficient(
    load_fraction: Dimensionless,
    mu_boundary: Dimensionless,
    mu_fluid: Dimensionless,
) -> Result<Dimensionless, WearError> {
    let f = require_unit_interval(load_fraction.value(), "load fraction f_b")?;
    let mu_b = require_non_negative(mu_boundary.value(), "boundary friction coefficient")?;
    let mu_f = require_non_negative(mu_fluid.value(), "fluid friction coefficient")?;
    Ok(Dimensionless::new(f * mu_b + (1.0 - f) * mu_f))
}

/// Solid-contact load from the Greenwood-Williamson sum and its fraction of `total_load`.
///
/// Returns `(load_fraction, gw_contact)` where `load_fraction = W_a / W`. A contact load
/// larger than the applied total load is outside the mixed-lubrication balance and is an
/// error rather than a clamped value.
///
/// # Errors
///
/// Rejects a non-positive total load, an invalid separation / height cutoff
/// (`z_max <= separation` or non-positive `z_max`), and `W_a > W`.
///
/// Terms: PH-25-005
pub fn load_fraction_from_gw(
    surface: GwSurface,
    pdf: impl Fn(f64) -> f64,
    separation: Length,
    z_max: Length,
    total_load: Force,
    panels: usize,
) -> Result<(Dimensionless, GwContact), WearError> {
    let d = require_non_negative(separation.value(), "separation")?;
    let zm = require_positive(z_max.value(), "height cutoff")?;
    let w = require_positive(total_load.value(), "total normal load")?;
    if zm <= d {
        return Err(WearError::OutOfRange {
            quantity: "height cutoff z_max",
            range: "z_max > separation",
        });
    }
    if panels == 0 {
        return Err(WearError::InvalidInput {
            quantity: "panels",
            reason: "must be positive",
        });
    }
    let contact = gw_contact(surface, pdf, Length::new(d), Length::new(zm), panels);
    let w_a = require_finite(contact.load.value(), "GW contact load")?;
    if w_a < 0.0 {
        return Err(WearError::InvalidInput {
            quantity: "GW contact load",
            reason: "must be non-negative",
        });
    }
    if w_a > w * (1.0 + 1.0e-12) {
        return Err(WearError::OutOfRange {
            quantity: "GW contact load",
            range: "W_a <= total normal load W",
        });
    }
    Ok((Dimensionless::new((w_a / w).min(1.0)), contact))
}

/// Friction coefficient from the load fraction and a GW load evaluation.
///
/// Convenience wrapper that evaluates `f_b = W_a / W` and applies
/// [`mixed_friction_coefficient`].
///
/// Terms: PH-25-005
pub fn mixed_friction_from_gw(
    surface: GwSurface,
    pdf: impl Fn(f64) -> f64,
    separation: Length,
    z_max: Length,
    total_load: Force,
    mu_boundary: Dimensionless,
    mu_fluid: Dimensionless,
    panels: usize,
) -> Result<Dimensionless, WearError> {
    let (f_b, _) = load_fraction_from_gw(surface, pdf, separation, z_max, total_load, panels)?;
    mixed_friction_coefficient(f_b, mu_boundary, mu_fluid)
}
