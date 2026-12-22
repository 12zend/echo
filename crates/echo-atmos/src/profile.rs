//! Shell-atmosphere input: a node table of air, ozone and temperature against height.
//!
//! [`AtmosphereProfile`] is the neutral data that the optics bridge (the spherical-shell
//! atmosphere) reads. Each node has a geometric height `Z`, the air pressure `P`, the air
//! number density `n`, the ozone number density `n(O3)` and the kinetic temperature `T`.
//! Between nodes the air and ozone densities are interpolated log-linearly and the
//! temperature linearly.
//!
//! Node heights are chosen so that the log-linear interpolation of the air density agrees
//! with the standard atmosphere to `tolerance` (default `1e-4`) everywhere on `0` to `86` km.
//! The mandatory nodes are the 2 km ozone table heights (so that the ozone interpolation
//! is exact), the geometric heights of the standard's layer bases `H_b`, `0`, `86` km, and
//! a zero-ozone node 1 m above 74 km. The rest are added by bisection until the criterion
//! holds on 16 interior points of each interval.
//!
//! Counterfactual settings (defaults are the standard's own values, see
//! [`ProfileSettings::default`]):
//!
//! - `ozone_column_scale`: multiplies the ozone number density everywhere;
//! - `surface_pressure_scale`: multiplies the sea-level pressure;
//! - `temperature_offset`: adds a uniform shift to the kinetic temperature. The pressure
//!   is then integrated again from the surface with the hydrostatic equation, because the
//!   closed form of the standard no longer applies.
//!
//! Terms: PH-09-001, PH-09-060

use echo_core::units::{Length, Pressure, Temperature};

use crate::altitude::GeometricAltitude;
use crate::ozone::OzoneProfile;
use crate::us1976::{
    AtmosphereError, AtmosphereState, MolarMass, NumberDensity, UsStandardAtmosphere,
};

/// Default tolerance of the log-linear interpolation of the air density (dimensionless).
///
/// Terms: PH-09-001
pub const DEFAULT_TOLERANCE: f64 = 1.0e-4;

/// Top of the shell atmosphere in metres (geometric, 86 km).
const TOP_M: f64 = 86_000.0;

/// Height above which the ozone is zero (the table ends at 74 km).
const OZONE_TOP_M: f64 = 74_000.0;

/// Counterfactual settings of the profile. The defaults are the standard's own values.
///
/// Terms: PH-09-001, PH-09-060
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileSettings {
    /// Multiplier of the ozone number density (1 = Table 18 as printed).
    pub ozone_column_scale: f64,
    /// Multiplier of the sea-level pressure (1 = 1013.25 hPa).
    pub surface_pressure_scale: f64,
    /// Uniform shift of the kinetic temperature (0 K = the standard).
    pub temperature_offset: Temperature,
}

impl Default for ProfileSettings {
    fn default() -> Self {
        Self {
            ozone_column_scale: 1.0,
            surface_pressure_scale: 1.0,
            temperature_offset: Temperature::new(0.0),
        }
    }
}

/// One node of the profile.
///
/// Terms: PH-09-001, PH-09-060
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileNode {
    /// Geometric height of the node.
    pub altitude: GeometricAltitude,
    /// Air pressure `P`.
    pub pressure: Pressure,
    /// Kinetic temperature `T` (including the offset).
    pub temperature: Temperature,
    /// Air number density `P / (k T)`.
    pub air_number_density: NumberDensity,
    /// Ozone number density `n(O3)`.
    pub ozone_number_density: NumberDensity,
    /// Mean molar mass `M` of the air (independent of the temperature offset).
    pub molar_mass: MolarMass,
}

/// Node table of the shell atmosphere, from 0 to 86 km.
///
/// Terms: PH-09-001, PH-09-060
#[derive(Debug, Clone, PartialEq)]
pub struct AtmosphereProfile {
    nodes: Vec<ProfileNode>,
    settings: ProfileSettings,
}

impl AtmosphereProfile {
    /// Builds the profile from the standard atmosphere, the ozone table and the settings.
    ///
    /// `tolerance` is the bound on the relative error of the log-linear interpolation of
    /// the standard's air density, measured on 16 interior points of each interval.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::Data`] for a non-finite or non-positive setting, and
    /// propagates errors from the standard atmosphere.
    ///
    /// Terms: PH-09-001, PH-09-060
    pub fn build(
        atm: &UsStandardAtmosphere,
        ozone: &OzoneProfile,
        settings: ProfileSettings,
        tolerance: f64,
    ) -> Result<Self, AtmosphereError> {
        check_settings(&settings, tolerance)?;
        let ozone = ozone.with_scale(settings.ozone_column_scale)?;
        let heights = node_heights(atm, &ozone)?;
        let mut zs = Vec::new();
        for w in heights.windows(2) {
            refine_into(atm, w[0], w[1], tolerance, 0, &mut zs)?;
        }
        zs.push(*heights.last().unwrap_or(&TOP_M));

        let dt = settings.temperature_offset.value();
        let pressures = pressures_at(atm, &zs, settings.surface_pressure_scale, dt)?;

        let k = atm.constants().boltzmann_j_per_k;
        let mut nodes = Vec::with_capacity(zs.len());
        for (&z, &p) in zs.iter().zip(&pressures) {
            let s: AtmosphereState = standard_state(atm, z)?;
            let t = s.temperature.value() + dt;
            nodes.push(ProfileNode {
                altitude: GeometricAltitude::new(Length::new(z)),
                pressure: Pressure::new(p),
                temperature: Temperature::new(t),
                air_number_density: NumberDensity::new(p / (k * t)),
                ozone_number_density: ozone.number_density(GeometricAltitude::new(Length::new(z))),
                molar_mass: s.molar_mass,
            });
        }
        Ok(Self { nodes, settings })
    }

    /// The nodes in increasing height.
    ///
    /// Terms: PH-09-001, PH-09-060
    #[must_use]
    pub fn nodes(&self) -> &[ProfileNode] {
        &self.nodes
    }

    /// The settings the profile was built with.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn settings(&self) -> ProfileSettings {
        self.settings
    }

    /// Air number density at a geometric height in metres, log-linear between nodes.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::OutOfRange`] outside `[0, 86 km]`.
    ///
    /// Terms: PH-09-001
    pub fn air_number_density_m3(&self, z_m: f64) -> Result<f64, AtmosphereError> {
        let (i, w) = self.locate(z_m)?;
        let (a, b) = (
            self.nodes[i].air_number_density.value(),
            self.nodes[i + 1].air_number_density.value(),
        );
        Ok(a.powf(1.0 - w) * b.powf(w))
    }

    /// Ozone number density at a geometric height in metres. Log-linear between nodes where
    /// both ends are positive, linear otherwise (the zero tail above 74 km).
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::OutOfRange`] outside `[0, 86 km]`.
    ///
    /// Terms: PH-09-060
    pub fn ozone_number_density_m3(&self, z_m: f64) -> Result<f64, AtmosphereError> {
        let (i, w) = self.locate(z_m)?;
        let (a, b) = (
            self.nodes[i].ozone_number_density.value(),
            self.nodes[i + 1].ozone_number_density.value(),
        );
        if a > 0.0 && b > 0.0 {
            Ok(a.powf(1.0 - w) * b.powf(w))
        } else {
            Ok(a + w * (b - a))
        }
    }

    /// Kinetic temperature at a geometric height in metres, linear between nodes.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::OutOfRange`] outside `[0, 86 km]`.
    ///
    /// Terms: PH-09-001
    pub fn temperature_k(&self, z_m: f64) -> Result<f64, AtmosphereError> {
        let (i, w) = self.locate(z_m)?;
        let (a, b) = (
            self.nodes[i].temperature.value(),
            self.nodes[i + 1].temperature.value(),
        );
        Ok(a + w * (b - a))
    }

    /// Index of the node interval containing `z_m` and the fraction along it.
    fn locate(&self, z_m: f64) -> Result<(usize, f64), AtmosphereError> {
        let top = self
            .nodes
            .last()
            .map_or(TOP_M, |n| n.altitude.length().value());
        if !(0.0..=top).contains(&z_m) {
            return Err(AtmosphereError::OutOfRange {
                geopotential_m: z_m,
                min_m: 0.0,
                max_m: top,
            });
        }
        let i = self
            .nodes
            .partition_point(|n| n.altitude.length().value() <= z_m)
            .saturating_sub(1)
            .min(self.nodes.len() - 2);
        let (a, b) = (
            self.nodes[i].altitude.length().value(),
            self.nodes[i + 1].altitude.length().value(),
        );
        Ok((i, (z_m - a) / (b - a)))
    }
}

fn check_settings(settings: &ProfileSettings, tolerance: f64) -> Result<(), AtmosphereError> {
    let bad = |what: &str| AtmosphereError::Data(format!("invalid profile setting: {what}"));
    if !(settings.ozone_column_scale.is_finite() && settings.ozone_column_scale >= 0.0) {
        return Err(bad("ozone_column_scale must be finite and non-negative"));
    }
    if !(settings.surface_pressure_scale.is_finite() && settings.surface_pressure_scale > 0.0) {
        return Err(bad("surface_pressure_scale must be finite and positive"));
    }
    if !settings.temperature_offset.value().is_finite() {
        return Err(bad("temperature_offset must be finite"));
    }
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(bad("tolerance must be finite and positive"));
    }
    Ok(())
}

/// Mandatory node heights: 0 and 86 km, the 2 km table heights, the 1 m-separated pair
/// at 74 km, and the geometric heights of the layer bases `H_b`.
fn node_heights(
    atm: &UsStandardAtmosphere,
    ozone: &OzoneProfile,
) -> Result<Vec<f64>, AtmosphereError> {
    let mut zs = vec![0.0, TOP_M, OZONE_TOP_M, OZONE_TOP_M + 1.0];
    zs.extend(ozone.rows().iter().map(|r| r.z_m));
    for h in atm.layer_bases() {
        zs.push(atm.to_geometric(h).length().value());
    }
    zs.retain(|&z| (0.0..=TOP_M).contains(&z));
    zs.sort_by(|a, b| a.total_cmp(b));
    zs.dedup_by(|a, b| (*a - *b).abs() < 1.0e-6);
    Ok(zs)
}

fn standard_state(
    atm: &UsStandardAtmosphere,
    z_m: f64,
) -> Result<AtmosphereState, AtmosphereError> {
    atm.state_at_geometric(GeometricAltitude::new(Length::new(z_m)))
}

/// Relative error of the log-linear interpolation of the standard air density on the
/// interval `[a, b]`, maximised over 16 interior points (the end points are exact).
fn interval_error(atm: &UsStandardAtmosphere, a: f64, b: f64) -> Result<f64, AtmosphereError> {
    let na = standard_state(atm, a)?.number_density.value().ln();
    let nb = standard_state(atm, b)?.number_density.value().ln();
    let mut worst = 0.0_f64;
    for k in 1..16 {
        let w = k as f64 / 16.0;
        let z = a + w * (b - a);
        let exact = standard_state(atm, z)?.number_density.value();
        let interp = ((1.0 - w) * na + w * nb).exp();
        worst = worst.max((interp / exact - 1.0).abs());
    }
    Ok(worst)
}

/// Appends the left end of each accepted interval to `out` (bisection, depth-limited).
fn refine_into(
    atm: &UsStandardAtmosphere,
    a: f64,
    b: f64,
    tolerance: f64,
    depth: u32,
    out: &mut Vec<f64>,
) -> Result<(), AtmosphereError> {
    if depth < 30 && interval_error(atm, a, b)? > tolerance {
        let m = 0.5 * (a + b);
        refine_into(atm, a, m, tolerance, depth + 1, out)?;
        refine_into(atm, m, b, tolerance, depth + 1, out)?;
    } else {
        out.push(a);
    }
    Ok(())
}

/// Pressure at each node height. With no temperature offset this is the standard's closed
/// form times the surface scale; otherwise `ln P` is integrated from the surface with
/// Simpson's rule on each node interval (eight sub-intervals), using `d(ln P)/dZ = -g M / (R* T')`.
fn pressures_at(
    atm: &UsStandardAtmosphere,
    zs: &[f64],
    surface_scale: f64,
    dt: f64,
) -> Result<Vec<f64>, AtmosphereError> {
    let p0 = atm.constants().p0_pa * surface_scale;
    if dt == 0.0 {
        return zs
            .iter()
            .map(|&z| Ok(standard_state(atm, z)?.pressure.value() * surface_scale))
            .collect();
    }
    let r = atm.constants().gas_constant_j_per_mol_k;
    let rate = |z: f64| -> Result<f64, AtmosphereError> {
        let s = standard_state(atm, z)?;
        let g = atm.gravity(GeometricAltitude::new(Length::new(z))).value();
        let t = s.temperature.value() + dt;
        Ok(-g * s.molar_mass.value() / (r * t))
    };
    let mut out = vec![p0];
    let mut ln_p = p0.ln();
    for w in zs.windows(2) {
        let (a, b) = (w[0], w[1]);
        let n = 8;
        let h = (b - a) / n as f64;
        let mut sum = rate(a)? + rate(b)?;
        for k in 1..n {
            let weight = if k % 2 == 1 { 4.0 } else { 2.0 };
            sum += weight * rate(a + k as f64 * h)?;
        }
        ln_p += sum * h / 3.0;
        out.push(ln_p.exp());
    }
    Ok(out)
}
