//! U.S. Standard Atmosphere 1976 for 0 to 86 km (geometric), as layered closed forms.
//!
//! Below 86 km the standard defines the molecular-scale temperature `T_M` as a piecewise
//! linear function of geopotential altitude `H` (eq. 23, Table 4), and the pressure
//! in each layer in closed form (eq. 33a for a gradient layer, eq. 33b for an isothermal
//! one). The kinetic temperature is `T = T_M M / M0`, where `M / M0` is 1 below 79 km and
//! follows Table 8 above (doc p.9-10, eq. 22). The density is `rho = P M / (R* T)`, and
//! the number density is `n = P / (k T)`.
//!
//! Above 86 km the standard uses a different temperature profile and a number-density
//! model (eq. 25-35). That part is not implemented, and the functions return
//! [`AtmosphereError::OutOfRange`] there.
//!
//! The data are read from `data/atmos/us1976/` (see its README for sources and pages).
//!
//! Terms: PH-09-001 (pressure), PH-09-038 (temperature lapse rate)

use core::ops::{Div, Mul};
use std::fmt;

use echo_core::units::{
    Acceleration, AmountOfSubstance, Density, Energy, Length, Mass, Pressure, Temperature,
};

use crate::altitude::{
    GeometricAltitude, GeopotentialAltitude, geometric_from_geopotential_m,
    geopotential_from_geometric_m,
};
use crate::constants::{
    CONSTANTS_TOML, LAYERS_TOML, LayerTable, Us1976Constants, parse_constants, parse_layers,
};

/// Universal gas constant R* in J/(mol K).
///
/// Terms: PH-09-001
pub type GasConstant = <Energy as Div<<Temperature as Mul<AmountOfSubstance>>::Output>>::Output;

/// Molar mass in kg/mol.
///
/// Terms: PH-09-001
pub type MolarMass = <Mass as Div<AmountOfSubstance>>::Output;

/// Number density in 1/m^3.
///
/// Terms: PH-09-001
pub type NumberDensity = <Pressure as Div<Energy>>::Output;

/// Lowest geopotential altitude of the table (Table I starts at -5000 m).
const LOWEST_GEOPOTENTIAL_M: f64 = -5000.0;

/// Tolerance in metres for the range checks. Geometric 86 000 m maps to
/// H = 84 852.0458 m, which Table 8 prints as 84852.0 (rounded to 0.1 m), so the top is
/// accepted to 0.1 m. The layer formulas then extend over that 0.05 m, which is negligible.
const RANGE_EPSILON_M: f64 = 0.1;

/// Errors from building or evaluating the standard atmosphere.
#[derive(Debug, Clone, PartialEq)]
pub enum AtmosphereError {
    /// The embedded data are malformed or inconsistent.
    Data(String),
    /// The requested altitude is outside the range this model covers.
    OutOfRange {
        /// Requested geopotential altitude in metres.
        geopotential_m: f64,
        /// Lowest supported geopotential altitude in metres.
        min_m: f64,
        /// Highest supported geopotential altitude in metres (84 852 m, i.e. 86 km geometric).
        max_m: f64,
    },
}

impl fmt::Display for AtmosphereError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data(msg) => write!(f, "invalid US1976 data: {msg}"),
            Self::OutOfRange {
                geopotential_m,
                min_m,
                max_m,
            } => write!(
                f,
                "geopotential altitude {geopotential_m} m is outside [{min_m}, {max_m}] m"
            ),
        }
    }
}

impl std::error::Error for AtmosphereError {}

/// Thermodynamic state of the standard atmosphere at one altitude.
///
/// Terms: PH-09-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmosphereState {
    /// Geopotential altitude of the state.
    pub geopotential: GeopotentialAltitude,
    /// Kinetic temperature `T`.
    pub temperature: Temperature,
    /// Pressure `P`.
    pub pressure: Pressure,
    /// Mass density `rho = P M / (R* T)`.
    pub density: Density,
    /// Number density `n = P / (k T)`.
    pub number_density: NumberDensity,
    /// Mean molar mass `M` of the air.
    pub molar_mass: MolarMass,
}

/// The U.S. Standard Atmosphere 1976 for 0 to 86 km, built from the embedded data.
///
/// Terms: PH-09-001, PH-09-038
#[derive(Debug, Clone)]
pub struct UsStandardAtmosphere {
    constants: Us1976Constants,
    /// Layer bases `H_b` in metres, eight values (the last is the top).
    bases_m: Vec<f64>,
    /// Lapse rates `L_M,b` in K/m, seven values.
    lapse_k_per_m: Vec<f64>,
    /// `T_M` at each base in K.
    t_m_base_k: Vec<f64>,
    /// `P` at each base in Pa.
    p_base_pa: Vec<f64>,
    molar_mass_ratio: LayerTable,
}

impl UsStandardAtmosphere {
    /// Builds the standard atmosphere from the data embedded in the crate.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::Data`] if the embedded data are inconsistent.
    ///
    /// Terms: PH-09-001
    pub fn us1976() -> Result<Self, AtmosphereError> {
        let constants = parse_constants(CONSTANTS_TOML).map_err(AtmosphereError::Data)?;
        let layers = parse_layers(LAYERS_TOML).map_err(AtmosphereError::Data)?;
        Self::new(constants, layers)
    }

    /// Builds the standard atmosphere from explicit constants and layer tables. The bases
    /// are checked for length and order, and the base pressures are integrated from the
    /// sea level value through the layers (eq. 33a/33b).
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::Data`] if the lengths or the ordering are wrong.
    ///
    /// Terms: PH-09-001, PH-09-038
    pub fn new(constants: Us1976Constants, layers: LayerTable) -> Result<Self, AtmosphereError> {
        let bases_m = layers.base_geopotential_m.clone();
        let lapse_k_per_m = layers.lapse_k_per_m.clone();
        if bases_m.len() != 8 || lapse_k_per_m.len() != 7 {
            return Err(AtmosphereError::Data(
                "expected 8 layer bases and 7 lapse rates".to_owned(),
            ));
        }
        if bases_m.windows(2).any(|w| w[1] <= w[0]) {
            return Err(AtmosphereError::Data(
                "layer bases must increase".to_owned(),
            ));
        }
        let ratio = &layers.molar_mass_ratio;
        if ratio.h_m.len() != ratio.ratio.len() || ratio.h_m.len() < 2 {
            return Err(AtmosphereError::Data(
                "molar mass ratio table is malformed".to_owned(),
            ));
        }
        if ratio.h_m.windows(2).any(|w| w[1] <= w[0]) {
            return Err(AtmosphereError::Data(
                "molar mass ratio altitudes must increase".to_owned(),
            ));
        }

        let mut t_m_base_k = vec![constants.t0_k];
        for b in 0..7 {
            let next = t_m_base_k[b] + lapse_k_per_m[b] * (bases_m[b + 1] - bases_m[b]);
            t_m_base_k.push(next);
        }

        let mut atm = Self {
            constants,
            bases_m,
            lapse_k_per_m,
            t_m_base_k,
            p_base_pa: vec![0.0; 8],
            molar_mass_ratio: layers,
        };
        atm.p_base_pa[0] = atm.constants.p0_pa;
        for b in 0..7 {
            let h_next = atm.bases_m[b + 1];
            atm.p_base_pa[b + 1] = atm.pressure_in_layer(b, atm.p_base_pa[b], h_next);
        }
        Ok(atm)
    }

    /// The adopted constants used by this atmosphere.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn constants(&self) -> &Us1976Constants {
        &self.constants
    }

    /// Earth radius `r0` of the standard.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn earth_radius(&self) -> Length {
        Length::new(self.constants.earth_radius_m)
    }

    /// Universal gas constant R* (J/(mol K)).
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn gas_constant(&self) -> GasConstant {
        GasConstant::new(self.constants.gas_constant_j_per_mol_k)
    }

    /// Sea-level mean molar mass M0 (kg/mol).
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn sea_level_molar_mass(&self) -> MolarMass {
        MolarMass::new(self.constants.molar_mass_sea_level_kg_per_mol)
    }

    /// Layer bases `H_b`, from the sea level to the top of the 0-86 km region.
    ///
    /// Terms: PH-09-038
    #[must_use]
    pub fn layer_bases(&self) -> Vec<GeopotentialAltitude> {
        self.bases_m
            .iter()
            .map(|&h| GeopotentialAltitude::new(Length::new(h)))
            .collect()
    }

    /// Converts a geometric altitude to geopotential altitude.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn to_geopotential(&self, z: GeometricAltitude) -> GeopotentialAltitude {
        let h = geopotential_from_geometric_m(z.length().value(), self.constants.earth_radius_m);
        GeopotentialAltitude::new(Length::new(h))
    }

    /// Converts a geopotential altitude to geometric altitude.
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn to_geometric(&self, h: GeopotentialAltitude) -> GeometricAltitude {
        let z = geometric_from_geopotential_m(h.length().value(), self.constants.earth_radius_m);
        GeometricAltitude::new(Length::new(z))
    }

    /// Gravity `g(Z) = g0 (r0 / (r0 + Z))^2` (doc p.8, eq. 17).
    ///
    /// Terms: PH-09-001
    #[must_use]
    pub fn gravity(&self, z: GeometricAltitude) -> Acceleration {
        let r0 = self.constants.earth_radius_m;
        let f = r0 / (r0 + z.length().value());
        Acceleration::new(self.constants.g0_m_per_s2 * f * f)
    }

    /// Molecular-scale temperature `T_M` (eq. 23, Table 4). Equal to `T` below 79 km.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::OutOfRange`] outside the supported range.
    ///
    /// Terms: PH-09-038
    pub fn molecular_scale_temperature(
        &self,
        h: GeopotentialAltitude,
    ) -> Result<Temperature, AtmosphereError> {
        let h_m = self.check_range(h)?;
        let (b, _) = self.layer_of(h_m);
        Ok(Temperature::new(self.t_m_at(b, h_m)))
    }

    /// State of the atmosphere at a geometric altitude.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::OutOfRange`] above 86 km or below -5 km.
    ///
    /// Terms: PH-09-001, PH-09-038
    pub fn state_at_geometric(
        &self,
        z: GeometricAltitude,
    ) -> Result<AtmosphereState, AtmosphereError> {
        self.state_at_geopotential(self.to_geopotential(z))
    }

    /// State of the atmosphere at a geopotential altitude.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::OutOfRange`] above 84 852 m or below -5000 m.
    ///
    /// Terms: PH-09-001, PH-09-038
    pub fn state_at_geopotential(
        &self,
        h: GeopotentialAltitude,
    ) -> Result<AtmosphereState, AtmosphereError> {
        let h_m = self.check_range(h)?;
        let (b, _) = self.layer_of(h_m);
        let p = self.pressure_in_layer(b, self.p_base_pa[b], h_m);
        let ratio = self.molar_mass_ratio_at(h_m);
        let t_m = self.t_m_at(b, h_m);
        let t = t_m * ratio;
        let m_kg_per_mol = self.constants.molar_mass_sea_level_kg_per_mol * ratio;
        let r = self.constants.gas_constant_j_per_mol_k;
        let k = self.constants.boltzmann_j_per_k;
        Ok(AtmosphereState {
            geopotential: GeopotentialAltitude::new(Length::new(h_m)),
            temperature: Temperature::new(t),
            pressure: Pressure::new(p),
            density: Density::new(p * m_kg_per_mol / (r * t)),
            number_density: NumberDensity::new(p / (k * t)),
            molar_mass: MolarMass::new(m_kg_per_mol),
        })
    }

    /// Checks the altitude against the supported range and returns it in metres.
    fn check_range(&self, h: GeopotentialAltitude) -> Result<f64, AtmosphereError> {
        let h_m = h.length().value();
        let top = self.bases_m[7];
        if h_m < LOWEST_GEOPOTENTIAL_M - RANGE_EPSILON_M || h_m > top + RANGE_EPSILON_M {
            return Err(AtmosphereError::OutOfRange {
                geopotential_m: h_m,
                min_m: LOWEST_GEOPOTENTIAL_M,
                max_m: top,
            });
        }
        Ok(h_m)
    }

    /// Index of the layer containing `h_m` (0..=6) and the layer's base in metres.
    fn layer_of(&self, h_m: f64) -> (usize, f64) {
        let mut b = 0;
        for (i, &base) in self.bases_m.iter().take(7).enumerate() {
            if h_m >= base {
                b = i;
            }
        }
        (b, self.bases_m[b])
    }

    /// `T_M` in layer `b` at `h_m` (K).
    fn t_m_at(&self, b: usize, h_m: f64) -> f64 {
        self.t_m_base_k[b] + self.lapse_k_per_m[b] * (h_m - self.bases_m[b])
    }

    /// `M / M0` at `h_m`, linear in geopotential altitude over Table 8 and 1 below its first entry.
    fn molar_mass_ratio_at(&self, h_m: f64) -> f64 {
        let t = &self.molar_mass_ratio.molar_mass_ratio;
        let (hs, rs) = (&t.h_m, &t.ratio);
        if h_m <= hs[0] {
            return 1.0;
        }
        let last = hs.len() - 1;
        if h_m >= hs[last] {
            return rs[last];
        }
        let i = hs.partition_point(|&x| x <= h_m) - 1;
        let w = (h_m - hs[i]) / (hs[i + 1] - hs[i]);
        rs[i] + w * (rs[i + 1] - rs[i])
    }

    /// Pressure at `h_m` in layer `b`, from the pressure `p_b` at the layer base (eq. 33a, 33b).
    fn pressure_in_layer(&self, b: usize, p_b: f64, h_m: f64) -> f64 {
        let g0 = self.constants.g0_m_per_s2;
        let m0 = self.constants.molar_mass_sea_level_kg_per_mol;
        let r = self.constants.gas_constant_j_per_mol_k;
        let t_mb = self.t_m_base_k[b];
        let lapse = self.lapse_k_per_m[b];
        let dh = h_m - self.bases_m[b];
        if lapse == 0.0 {
            // Eq. 33b: isothermal molecular-scale layer.
            p_b * (-g0 * m0 * dh / (r * t_mb)).exp()
        } else {
            // Eq. 33a: gradient layer. The exponent g0' M0 / (R* L) is dimensionless.
            p_b * (t_mb / (t_mb + lapse * dh)).powf(g0 * m0 / (r * lapse))
        }
    }
}
