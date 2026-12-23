//! Iceberg buoyancy and static stability of a floating rectangular block.
//!
//! A uniform rectangular block of width `B` (beam), length `L`, and height `H`
//! floating at density ratio `r = rho_i / rho_w` has draft `d = r H` and vertical
//! center of buoyancy `KB = d / 2` above the keel. Its center of mass is at
//! `KG = H / 2`, and the waterplane second moment about the roll axis is
//! `I = L B^3 / 12`, so the metacentric radius is `BM = I / V_sub = B^2 / (12 r H)`.
//! The metacentric height is
//!
//! `GM = KB + BM - KG = (H / 2)(r - 1) + B^2 / (12 r H)`,
//!
//! from the standard small-angle ship-stability theory (Biran & Lopez-Pulido,
//! *Ship Hydrostatics and Stability*; edition unverified). `GM > 0` is stable.
//! Setting `GM = 0` gives the critical aspect ratio `B / H = sqrt(6 r (1 - r))`.
//!
//! Terms: PH-10-038

use echo_core::units::{Density, Dimensionless, Length, Mass, Volume};

use super::GlacierError;

/// Density ratio `r = rho_i / rho_w`.
///
/// Terms: PH-10-038
pub fn density_ratio(
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Dimensionless<f64>, GlacierError> {
    let rho_i = ice_density.value();
    let rho_w = water_density.value();
    if !rho_i.is_finite() || rho_i <= 0.0 || !rho_w.is_finite() || rho_w <= 0.0 {
        return Err(GlacierError::NonPositiveDensity);
    }
    Ok(Dimensionless::new(rho_i / rho_w))
}

/// T0 floating draft `d = r H`.
///
/// Errors if `r > 1` (the block would sink) or inputs are invalid.
///
/// Terms: PH-10-038
pub fn floating_draft(
    height: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Length<f64>, GlacierError> {
    let h = height.value();
    if !h.is_finite() || h < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    let r = density_ratio(ice_density, water_density)?;
    if r.value() > 1.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Length::new(r.value() * h))
}

/// T1 metacentric height `GM` of a uniform rectangular iceberg (can be negative).
///
/// `width` is the beam `B` in the roll plane and `height` the full height `H`.
/// Returns a `Length` (negative means unstable). Errors if the block cannot float
/// (`rho_i > rho_w`) or dimensions are invalid.
///
/// Terms: PH-10-038
pub fn metacentric_height_rectangular(
    width: Length<f64>,
    height: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Length<f64>, GlacierError> {
    let b = width.value();
    let h = height.value();
    if !b.is_finite() || b < 0.0 || !h.is_finite() || h <= 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    let r = density_ratio(ice_density, water_density)?.value();
    if r > 1.0 {
        return Err(GlacierError::InvalidParameter);
    }
    let gm = 0.5 * h * (r - 1.0) + b * b / (12.0 * r * h);
    Ok(Length::new(gm))
}

/// Critical beam-to-height ratio `B / H = sqrt(6 r (1 - r))` where `GM = 0`.
///
/// Terms: PH-10-038
pub fn critical_width_over_height_rectangular(
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Dimensionless<f64>, GlacierError> {
    let r = density_ratio(ice_density, water_density)?.value();
    if r > 1.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Dimensionless::new((6.0 * r * (1.0 - r)).sqrt()))
}

/// Stability classification from the sign of `GM`.
///
/// Terms: PH-10-038
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stability {
    /// `GM > 0`: restoring moment returns the block to level.
    Stable,
    /// `GM < 0`: the level floating attitude is unstable and the block capsizes.
    Unstable,
}

/// Classifies a rectangular iceberg from its static `GM`.
///
/// The exact neutral boundary (`GM == 0`) is returned as `Stable` (zero net
/// restoring moment at first order).
///
/// Terms: PH-10-038
pub fn classify_rectangular(
    width: Length<f64>,
    height: Length<f64>,
    ice_density: Density<f64>,
    water_density: Density<f64>,
) -> Result<Stability, GlacierError> {
    let gm = metacentric_height_rectangular(width, height, ice_density, water_density)?;
    if gm.value() >= 0.0 {
        Ok(Stability::Stable)
    } else {
        Ok(Stability::Unstable)
    }
}

/// Weight of a block of volume `V` at density `rho`: `W = rho V g`.
///
/// Terms: PH-10-038
pub fn weight_force(
    density: Density<f64>,
    volume: Volume<f64>,
    gravity: echo_core::units::Acceleration<f64>,
) -> Result<echo_core::units::Force<f64>, GlacierError> {
    let rho = density.value();
    let v = volume.value();
    let g = gravity.value();
    if !rho.is_finite() || rho < 0.0 || !v.is_finite() || v < 0.0 || !g.is_finite() || g < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(echo_core::units::Force::new(rho * v * g))
}

/// Mass of a block `m = rho V`.
///
/// Terms: PH-10-038
pub fn block_mass(density: Density<f64>, volume: Volume<f64>) -> Result<Mass<f64>, GlacierError> {
    let rho = density.value();
    let v = volume.value();
    if !rho.is_finite() || rho < 0.0 || !v.is_finite() || v < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Mass::new(rho * v))
}

/// Numerically integrated submerged volume and center of buoyancy for a uniform
/// rectangular block, used to check the analytic rectangular buoyancy.
///
/// The integration uses `n_layers` horizontal slices across the full height,
/// takes the fraction of each slice below the waterline `level` above the keel,
/// and returns `(submerged_volume, center_of_buoyancy_height)`. Errors if
/// `n_layers == 0` or dimensions are invalid.
///
/// Terms: PH-10-038
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliceBuoyancy {
    /// Submerged volume in m^3.
    pub submerged_volume: Volume<f64>,
    /// Height of the center of buoyancy above the keel in m.
    pub center_height: Length<f64>,
}

/// Slices a rectangular block into `n_layers` thin layers to integrate buoyancy.
///
/// Terms: PH-10-038
pub fn integrate_rectangular_buoyancy(
    width: Length<f64>,
    length: Length<f64>,
    height: Length<f64>,
    waterline_above_keel: Length<f64>,
    n_layers: usize,
) -> Result<SliceBuoyancy, GlacierError> {
    let b = width.value();
    let l = length.value();
    let h = height.value();
    let wl = waterline_above_keel.value();
    if !b.is_finite()
        || b < 0.0
        || !l.is_finite()
        || l < 0.0
        || !h.is_finite()
        || h <= 0.0
        || !wl.is_finite()
        || wl < 0.0
        || n_layers == 0
    {
        return Err(GlacierError::InvalidParameter);
    }
    let dz = h / n_layers as f64;
    let mut volume = 0.0;
    let mut moment = 0.0;
    for k in 0..n_layers {
        let z0 = k as f64 * dz;
        let z1 = z0 + dz;
        let wet = (wl.min(z1) - z0).clamp(0.0, dz);
        let cell_volume = b * l * wet;
        let z_center = z0 + 0.5 * wet;
        volume += cell_volume;
        moment += cell_volume * z_center;
    }
    let center = if volume > 0.0 { moment / volume } else { 0.0 };
    Ok(SliceBuoyancy {
        submerged_volume: Volume::new(volume),
        center_height: Length::new(center),
    })
}
