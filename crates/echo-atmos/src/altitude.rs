//! Geometric and geopotential altitudes.
//!
//! The two altitudes are distinct types so that one cannot be passed where the other is
//! expected. Geopotential altitude `H` is the height measured in geopotential metres
//! (work per unit mass divided by the sea-level gravity), and geometric altitude `Z` is
//! the ordinary height above mean sea level. For the standard's Earth radius `r0`:
//!
//! `H = r0 Z / (r0 + Z)` and `Z = r0 H / (r0 - H)` (U.S. Standard Atmosphere 1976, doc p.8, eq. 18-19).
//!
//! Gravity is `g = g0 (r0 / (r0 + Z))^2` (eq. 17), so `g dZ = g0 dH` exactly.
//!
//! Terms: PH-09-001

use echo_core::units::Length;

/// Geometric altitude `Z`: height above mean sea level, in metres.
///
/// Terms: PH-09-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometricAltitude(Length);

impl GeometricAltitude {
    /// Creates a geometric altitude from its length.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub const fn new(z: Length) -> Self {
        Self(z)
    }

    /// Returns the altitude as a length.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn length(self) -> Length {
        self.0
    }
}

/// Geopotential altitude `H`: height in geopotential metres, the variable used by the
/// layer formulas of the standard.
///
/// Terms: PH-09-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeopotentialAltitude(Length);

impl GeopotentialAltitude {
    /// Creates a geopotential altitude from its length.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub const fn new(h: Length) -> Self {
        Self(h)
    }

    /// Returns the altitude as a length.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn length(self) -> Length {
        self.0
    }
}

/// `H = r0 Z / (r0 + Z)` in metres. `earth_radius_m` is `r0`.
///
/// Terms: PH-09-001
#[must_use]
pub fn geopotential_from_geometric_m(z_m: f64, earth_radius_m: f64) -> f64 {
    earth_radius_m * z_m / (earth_radius_m + z_m)
}

/// `Z = r0 H / (r0 - H)` in metres. Inverse of [`geopotential_from_geometric_m`].
///
/// Terms: PH-09-001
#[must_use]
pub fn geometric_from_geopotential_m(h_m: f64, earth_radius_m: f64) -> f64 {
    earth_radius_m * h_m / (earth_radius_m - h_m)
}
