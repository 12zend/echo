//! Calving of tidewater glacier fronts and ice shelves.
//!
//! PH-10-017 (T1): Nye's crevasse-depth estimate `d = sigma_t / (rho_i g)`
//! (Nye, 1955; Benn et al., 2007, *Earth-Sci. Rev.* 82; both unverified here).
//! A crevasse calves the front when its depth reaches the waterline measured
//! downward from the ice surface.
//!
//! Flotation of an ice front: a column of thickness `H` over water depth `D` floats
//! when `H <= H_f` with the flotation thickness `H_f = (rho_w / rho_i) D`. A floating
//! column has draft `draft = (rho_i / rho_w) H` and freeboard `H - draft`.
//!
//! PH-10-037: the T0 shelf threshold compares the edge height above water with a
//! supplied maximum `H_max`; T1 compares the crevasse depth with the full ice
//! thickness. Calved mass is `rho_i L W H`.
//!
//! Terms: PH-10-017, PH-10-037

use echo_core::units::{Acceleration, Area, Density, Length, Mass, Pressure, Volume};

use super::GlacierError;

/// State of an ice front column relative to hydrostatic flotation.
///
/// Terms: PH-10-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IceFrontState {
    /// The column floats freely.
    Floating {
        /// Submerged thickness below the waterline.
        draft: Length<f64>,
        /// Height of the ice surface above water.
        freeboard: Length<f64>,
    },
    /// The column extends to the bed (keel grounded).
    Grounded {
        /// Height of the ice surface above water.
        freeboard: Length<f64>,
    },
}

fn check_densities(
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<(f64, f64), GlacierError> {
    let rho_i = ice_density.value();
    let rho_w = water_density.value();
    if !rho_i.is_finite() || rho_i <= 0.0 || !rho_w.is_finite() || rho_w <= 0.0 {
        return Err(GlacierError::NonPositiveDensity);
    }
    Ok((rho_i, rho_w))
}

/// Nye crevasse depth `d = sigma_t / (rho_i g)`.
///
/// `tensile_stress` must be non-negative (tensile positive convention).
///
/// Terms: PH-10-017
pub fn crevasse_depth(
    tensile_stress: Pressure<f64>,
    ice_density: Density<f64>,
    gravity: Acceleration<f64>,
) -> Result<Length<f64>, GlacierError> {
    let sigma = tensile_stress.value();
    let rho = ice_density.value();
    let g = gravity.value();
    if !rho.is_finite() || rho <= 0.0 || !g.is_finite() || g <= 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(GlacierError::NegativeTensileStress);
    }
    Ok(Length::new(sigma / (rho * g)))
}

/// Flotation thickness `H_f = (rho_w / rho_i) D` for water depth `D`.
///
/// Terms: PH-10-017
pub fn flotation_thickness(
    water_depth: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Length<f64>, GlacierError> {
    let (rho_i, rho_w) = check_densities(ice_density, water_density)?;
    let depth = water_depth.value();
    if !depth.is_finite() || depth < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Length::new(depth * rho_w / rho_i))
}

/// Floating draft `(rho_i / rho_w) H`.
///
/// Terms: PH-10-017, PH-10-038
pub fn hydrostatic_draft(
    thickness: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Length<f64>, GlacierError> {
    let (rho_i, rho_w) = check_densities(ice_density, water_density)?;
    let h = thickness.value();
    if !h.is_finite() || h < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Length::new(h * rho_i / rho_w))
}

/// Floating freeboard `(1 - rho_i / rho_w) H`.
///
/// Terms: PH-10-017, PH-10-038
pub fn hydrostatic_freeboard(
    thickness: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Length<f64>, GlacierError> {
    let draft = hydrostatic_draft(thickness, ice_density, water_density)?;
    Ok(Length::new(thickness.value() - draft.value()))
}

/// Determines whether an ice column of thickness `H` over water depth `D` floats.
///
/// The equality `H = H_f` is reported as floating (neutral buoyancy).
///
/// Terms: PH-10-017
pub fn ice_front_state(
    thickness: Length<f64>,
    water_depth: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<IceFrontState, GlacierError> {
    let h = thickness.value();
    let depth = water_depth.value();
    if !h.is_finite() || h < 0.0 || !depth.is_finite() || depth < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    let threshold = flotation_thickness(water_depth, ice_density, water_density)?;
    if h <= threshold.value() {
        let draft = hydrostatic_draft(thickness, ice_density, water_density)?;
        Ok(IceFrontState::Floating {
            draft,
            freeboard: Length::new(h - draft.value()),
        })
    } else {
        Ok(IceFrontState::Grounded {
            freeboard: Length::new(h - depth),
        })
    }
}

/// Depth of the waterline below the ice surface for cliff or shelf calving.
///
/// For floating ice this is the draft `(rho_i / rho_w) H`; for grounded ice it is
/// `H - D`, the height of the ice surface above the water.
///
/// Terms: PH-10-017
pub fn waterline_depth(
    thickness: Length<f64>,
    water_depth: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Length<f64>, GlacierError> {
    match ice_front_state(thickness, water_depth, ice_density, water_density)? {
        IceFrontState::Floating { draft, .. } => Ok(draft),
        IceFrontState::Grounded { freeboard } => Ok(freeboard),
    }
}

/// PH-10-017 T1 calving trigger: true when the crevasse reaches the waterline.
///
/// Terms: PH-10-017
pub fn calving_triggered(
    crevasse_depth: Length<f64>,
    thickness: Length<f64>,
    water_depth: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<bool, GlacierError> {
    let d = crevasse_depth.value();
    if !d.is_finite() || d < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    let threshold = waterline_depth(thickness, water_depth, ice_density, water_density)?;
    Ok(d >= threshold.value())
}

/// PH-10-037 T0 shelf calving threshold: edge height above water exceeds `max_height`.
///
/// Terms: PH-10-037
pub fn shelf_calves_t0(
    edge_height_above_water: Length<f64>,
    max_height: Length<f64>,
) -> Result<bool, GlacierError> {
    let h = edge_height_above_water.value();
    let hmax = max_height.value();
    if !h.is_finite() || h < 0.0 || !hmax.is_finite() || hmax <= 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(h > hmax)
}

/// PH-10-037 T1 shelf calving: crevasse penetrates the full ice thickness.
///
/// Terms: PH-10-037
pub fn shelf_calves_t1(
    crevasse_depth: Length<f64>,
    thickness: Length<f64>,
) -> Result<bool, GlacierError> {
    let d = crevasse_depth.value();
    let h = thickness.value();
    if !d.is_finite() || d < 0.0 || !h.is_finite() || h <= 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(d >= h)
}

/// Mass of a calved block `m = rho_i L W H`.
///
/// Terms: PH-10-017, PH-10-037
pub fn calved_mass(
    length: Length<f64>,
    width: Length<f64>,
    thickness: Length<f64>,
    ice_density: Density<f64>,
) -> Result<Mass<f64>, GlacierError> {
    let l = length.value();
    let w = width.value();
    let h = thickness.value();
    let rho = ice_density.value();
    if !l.is_finite()
        || l < 0.0
        || !w.is_finite()
        || w < 0.0
        || !h.is_finite()
        || h < 0.0
        || !rho.is_finite()
        || rho <= 0.0
    {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Mass::new(rho * l * w * h))
}

/// Volume of a calved block `V = L W H`.
///
/// Terms: PH-10-017, PH-10-037
pub fn calved_volume(
    length: Length<f64>,
    width: Length<f64>,
    thickness: Length<f64>,
) -> Result<Volume<f64>, GlacierError> {
    let l = length.value();
    let w = width.value();
    let h = thickness.value();
    if !l.is_finite() || l < 0.0 || !w.is_finite() || w < 0.0 || !h.is_finite() || h < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Volume::new(l * w * h))
}

/// Area of a calved block face `A = L W`.
///
/// Terms: PH-10-017, PH-10-037
pub fn calved_area(length: Length<f64>, width: Length<f64>) -> Result<Area<f64>, GlacierError> {
    let l = length.value();
    let w = width.value();
    if !l.is_finite() || l < 0.0 || !w.is_finite() || w < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Area::new(l * w))
}
