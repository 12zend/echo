//! Plastic bending and crease springback of a thin rectangular strip.
//!
//! Card PH-04-064 gives the ideal full-plastic moment per unit width
//!
//! ```text
//! M_p = σ_y t^2 / 4          [N]     (force per unit width, N·m/m)
//! D_s = E t^3 / 12           [N·m]   (strip bending rigidity per unit width)
//! κ_e = M_p / D_s = 3 σ_y / (E t)   [m^-1]
//! ```
//!
//! For a rectangular cross-section the exact moment-curvature relation of a
//! linear-elastic, perfectly plastic material (yield stress `σ_y`) is
//!
//! ```text
//! κ_y = 2 σ_y / (E t)
//! M(κ) = D_s κ                                      for |κ| <= κ_y
//! M(κ) = sign(κ) M_p [1 - (1/3) (κ_y / |κ|)^2]      for |κ| > κ_y
//! ```
//!
//! Unloading is elastic, so the residual curvature after removing the moment
//! is `κ_res = κ - M(κ) / D_s`. In the fully plastic limit this tends to
//! `κ - κ_e`, the springback relation in PH-04-064 T1(b). A wide plate under
//! plane strain uses `E -> E / (1 - ν^2)` and `σ_y -> (2/√3) σ_y`; the
//! caller can pass those transformed values (documented on the card).
//!
//! Terms: PH-04-064

use echo_core::units::{Dimensionless, Energy, Force, InverseLength, Length, Pressure};

use crate::cloth::ClothError;

fn strip_rigidity(young: f64, thickness: f64) -> f64 {
    young * thickness * thickness * thickness / 12.0
}

fn validate(young: f64, yield_stress: f64, thickness: f64) -> Result<(), ClothError> {
    if !young.is_finite()
        || young <= 0.0
        || !yield_stress.is_finite()
        || yield_stress <= 0.0
        || !thickness.is_finite()
        || thickness <= 0.0
    {
        return Err(ClothError::InvalidMaterial(
            "E, sigma_y and thickness must be positive and finite".into(),
        ));
    }
    Ok(())
}

/// Ideal full-plastic moment per unit width `M_p = σ_y t² / 4`.
///
/// Units: N (moment per unit width, PH-04-064 T1(a)).
///
/// Terms: PH-04-064
pub fn full_plastic_moment(yield_stress: Pressure, thickness: Length) -> Force {
    Force::new(yield_stress.value() * thickness.value() * thickness.value() / 4.0)
}

/// First-yield moment per unit width `M_y = σ_y t² / 6 = (2/3) M_p`.
///
/// Terms: PH-04-064
pub fn yield_moment(yield_stress: Pressure, thickness: Length) -> Force {
    Force::new(yield_stress.value() * thickness.value() * thickness.value() / 6.0)
}

/// Elastic springback curvature from the full-plastic moment:
/// `κ_e = M_p / (E t³ / 12) = 3 σ_y / (E t)`.
///
/// Terms: PH-04-064
pub fn elastic_springback_curvature(
    yield_stress: Pressure,
    young_modulus: Pressure,
    thickness: Length,
) -> InverseLength {
    let sy = yield_stress.value();
    let e = young_modulus.value();
    let t = thickness.value();
    InverseLength::new(3.0 * sy / (e * t))
}

/// Exact moment per unit width of a rectangular linear-elastic, perfectly
/// plastic cross-section under curvature `curvature`.
///
/// Terms: PH-04-064
pub fn moment_curvature(
    curvature: InverseLength,
    young_modulus: Pressure,
    yield_stress: Pressure,
    thickness: Length,
) -> Force {
    let k = curvature.value();
    let e = young_modulus.value();
    let sy = yield_stress.value();
    let t = thickness.value();
    if k == 0.0 {
        return Force::new(0.0);
    }
    let d = strip_rigidity(e, t);
    let ky = 2.0 * sy / (e * t);
    let sign = if k >= 0.0 { 1.0 } else { -1.0 };
    let mag = k.abs();
    let m = if mag <= ky {
        d * mag
    } else {
        let mp = sy * t * t / 4.0;
        mp * (1.0 - (ky / mag).powi(2) / 3.0)
    };
    Force::new(sign * m)
}

/// Residual curvature after loading to `applied_curvature` and unloading
/// elastically to zero moment.
///
/// Terms: PH-04-064
pub fn residual_curvature(
    applied_curvature: InverseLength,
    young_modulus: Pressure,
    yield_stress: Pressure,
    thickness: Length,
) -> InverseLength {
    let e = young_modulus.value();
    let t = thickness.value();
    let d = strip_rigidity(e, t);
    let k = applied_curvature.value();
    let m = moment_curvature(applied_curvature, young_modulus, yield_stress, thickness).value();
    InverseLength::new(k - m / d)
}

/// Residual fold angle of a crease of length `hinge_length` after applying
/// `applied_angle` radians over that hinge length.
///
/// The hinge length is an explicit input: PH-04-064 T1(c) treats it as of
/// order the sheet thickness but marks the basis as unconfirmed, so this
/// function does not silently choose a value.
///
/// Terms: PH-04-064
pub fn residual_crease_angle(
    applied_angle: Dimensionless,
    hinge_length: Length,
    young_modulus: Pressure,
    yield_stress: Pressure,
    thickness: Length,
) -> Result<Dimensionless, ClothError> {
    validate(
        young_modulus.value(),
        yield_stress.value(),
        thickness.value(),
    )?;
    let ell = hinge_length.value();
    if !ell.is_finite() || ell <= 0.0 {
        return Err(ClothError::InvalidMaterial(
            "hinge length must be positive and finite".into(),
        ));
    }
    let kappa = applied_angle.value() / ell;
    let k_res = residual_curvature(
        InverseLength::new(kappa),
        young_modulus,
        yield_stress,
        thickness,
    );
    Ok(Dimensionless::new(k_res.value() * ell))
}

/// Ideal elastic–perfectly-plastic full-plastic hinge (moment capacity
/// `M_p`) with a history variable for plastic curvature.
///
/// This is the T1 plastic-hinge idealisation of PH-04-064: the elastic
/// branch has rigidity `D_s = E t³/12`, the moment is capped at `M_p`, and
/// unloading is elastic with the remaining plastic curvature. It is distinct
/// from [`moment_curvature`], which resolves the gradual yielding of a
/// rectangular cross-section.
///
/// Terms: PH-04-064
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlasticHinge {
    plastic_curvature: f64,
}

impl PlasticHinge {
    /// Creates a hinge with zero initial plastic curvature.
    ///
    /// Terms: PH-04-064
    pub fn new() -> Self {
        Self {
            plastic_curvature: 0.0,
        }
    }

    /// Returns the accumulated plastic curvature.
    ///
    /// Terms: PH-04-064
    pub fn plastic_curvature(&self) -> InverseLength {
        InverseLength::new(self.plastic_curvature)
    }

    /// Applies a total hinge curvature and returns the resulting moment per
    /// unit width. If the trial elastic moment exceeds `plastic_moment` in
    /// magnitude, the moment is capped and the plastic curvature is updated
    /// by the return mapping.
    ///
    /// Terms: PH-04-064
    pub fn apply_curvature(
        &mut self,
        total_curvature: InverseLength,
        elastic_rigidity: Energy,
        plastic_moment: Force,
    ) -> Result<Force, ClothError> {
        let d = elastic_rigidity.value();
        let mp = plastic_moment.value();
        let k = total_curvature.value();
        if !d.is_finite() || d <= 0.0 || !mp.is_finite() || mp <= 0.0 || !k.is_finite() {
            return Err(ClothError::InvalidMaterial(
                "rigidity, plastic moment and curvature must be finite; rigidity and moment positive"
                    .into(),
            ));
        }
        let k_el = k - self.plastic_curvature;
        let m_trial = d * k_el;
        if m_trial.abs() <= mp {
            Ok(Force::new(m_trial))
        } else {
            let m = if m_trial >= 0.0 { mp } else { -mp };
            self.plastic_curvature = k - m / d;
            Ok(Force::new(m))
        }
    }

    /// Residual angle of a crease of `hinge_length` after the hinge returns
    /// to zero moment (the plastic curvature times hinge length).
    ///
    /// Terms: PH-04-064
    pub fn residual_angle(&self, hinge_length: Length) -> Dimensionless {
        Dimensionless::new(self.plastic_curvature * hinge_length.value())
    }
}
