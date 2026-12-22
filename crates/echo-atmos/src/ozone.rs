//! Mid-latitude ozone vertical profile of the U.S. Standard Atmosphere 1976 (Table 18).
//!
//! The table gives the ozone number density `n(O3)` (m^-3) against geometric height `Z`,
//! from 2 km to 74 km at 2 km spacing (doc p.38, PDF p.54). The report also prints the
//! column density `eps` (atm-cm/km), mass density `rho`, partial pressure `p` and mass
//! mixing ratio `r`. Those printed columns are kept as data for the tests and are not used
//! by the model, which works from `n(O3)` alone.
//!
//! Outside the table the model uses the following, as stated in the README:
//!
//! - below 2 km the value at 2 km is held constant (the report gives no value there);
//! - above 74 km the ozone density is zero.
//!
//! Between table heights the density is interpolated log-linearly in `Z`. The column is
//! integrated exactly for that interpolation, so it does not depend on the step count.
//!
//! The data are read from `data/atmos/us1976/ozone_table18.csv` (see its README section).
//!
//! Terms: PH-09-060

use crate::us1976::NumberDensity;

use crate::altitude::GeometricAltitude;
use crate::us1976::AtmosphereError;

/// Molecules per square metre in one atm-cm of ozone column (STP).
///
/// One atm-cm is a 1 cm layer of gas at 1 atm and 273.15 K, i.e. `0.01 m` times the
/// Loschmidt number `2.6868e25 m^-3`. The report gives the same figure in its own
/// conversion (doc p.37: 0.345 atm-cm = 9.27e22 molecules/m^2, which implies 2.687e23).
/// The source digits of the Loschmidt number are marked "要確認" in the README.
///
/// Terms: PH-09-060
pub const MOLECULES_PER_M2_PER_ATM_CM: f64 = 2.6868e23;

/// Molar mass of ozone in kg/mol (`O3`, 47.998 g/mol).
///
/// Terms: PH-09-060
pub const OZONE_MOLAR_MASS_KG_PER_MOL: f64 = 47.998e-3;

/// Avogadro constant in 1/mol, for the mass density of the number density. The value is
/// the one the U.S. Standard Atmosphere 1976 adopts (Table 2: 6.022169e23 per mol).
///
/// Terms: PH-09-060
pub const AVOGADRO_PER_MOL_US1976: f64 = 6.022169e23;

/// Geometric height of the last table row, in metres (74 km).
const TOP_M: f64 = 74_000.0;

/// Geometric height below which the lowest table value is held constant (2 km).
const BOTTOM_M: f64 = 2_000.0;

/// One row of Table 18 as printed (exponents expanded, values in SI or as printed).
///
/// Terms: PH-09-060
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OzoneTableRow {
    /// Geometric height `Z` in metres.
    pub z_m: f64,
    /// Geopotential height `H` in metres, as printed.
    pub h_m: f64,
    /// Number density `n(O3)` in m^-3.
    pub number_density_m3: f64,
    /// Standard deviation of `n(O3)` in m^-3, as printed.
    pub sigma_m3: f64,
    /// Percent variability `100 sigma / n`, as printed.
    pub percent_variability: f64,
    /// Column density per km in atm-cm/km, as printed.
    pub column_atm_cm_per_km: f64,
    /// Mass density in kg/m^3, as printed.
    pub mass_density_kg_m3: f64,
    /// Partial pressure in mb, as printed.
    pub partial_pressure_mb: f64,
    /// Mass mixing ratio in kg/kg, as printed.
    pub mixing_ratio_kg_kg: f64,
}

/// The mid-latitude ozone profile of Table 18, with the column and density scale factor.
///
/// Terms: PH-09-060
#[derive(Debug, Clone, PartialEq)]
pub struct OzoneProfile {
    rows: Vec<OzoneTableRow>,
    scale: f64,
}

/// Embedded text of the Table 18 CSV, from `data/atmos/us1976/`.
const OZONE_TABLE18_CSV: &str = include_str!("../../../data/atmos/us1976/ozone_table18.csv");

impl OzoneProfile {
    /// Loads the mid-latitude profile of Table 18 from the embedded data.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::Data`] if the embedded data are malformed.
    ///
    /// Terms: PH-09-060
    pub fn mid_latitude_table18() -> Result<Self, AtmosphereError> {
        Self::from_csv(OZONE_TABLE18_CSV)
    }

    /// Parses the CSV text of the table (nine comma-separated columns, `#` comments).
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::Data`] if a row does not have nine numbers, or if the
    /// heights are not strictly increasing.
    ///
    /// Terms: PH-09-060
    pub fn from_csv(text: &str) -> Result<Self, AtmosphereError> {
        let mut rows = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<f64> = line
                .split(',')
                .map(|c| c.trim().parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|e| AtmosphereError::Data(format!("line {}: {e}", i + 1)))?;
            if cols.len() != 9 {
                return Err(AtmosphereError::Data(format!(
                    "line {}: expected 9 columns, found {}",
                    i + 1,
                    cols.len()
                )));
            }
            rows.push(OzoneTableRow {
                z_m: cols[0],
                h_m: cols[1],
                number_density_m3: cols[2],
                sigma_m3: cols[3],
                percent_variability: cols[4],
                column_atm_cm_per_km: cols[5],
                mass_density_kg_m3: cols[6],
                partial_pressure_mb: cols[7],
                mixing_ratio_kg_kg: cols[8],
            });
        }
        if rows.len() < 2 {
            return Err(AtmosphereError::Data(
                "ozone table needs two rows".to_owned(),
            ));
        }
        if rows.windows(2).any(|w| w[1].z_m <= w[0].z_m) {
            return Err(AtmosphereError::Data(
                "ozone table heights must increase".to_owned(),
            ));
        }
        Ok(Self { rows, scale: 1.0 })
    }

    /// Returns a copy whose number density is multiplied by `factor` everywhere.
    ///
    /// This is the counterfactual "ozone column scale" (the default is 1). The factor must
    /// be finite and non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`AtmosphereError::Data`] if `factor` is negative or not finite.
    ///
    /// Terms: PH-09-060
    pub fn with_scale(&self, factor: f64) -> Result<Self, AtmosphereError> {
        if !factor.is_finite() || factor < 0.0 {
            return Err(AtmosphereError::Data(format!(
                "ozone scale must be finite and non-negative, got {factor}"
            )));
        }
        Ok(Self {
            rows: self.rows.clone(),
            scale: self.scale * factor,
        })
    }

    /// The printed table rows, in the order of the report.
    ///
    /// Terms: PH-09-060
    #[must_use]
    pub fn rows(&self) -> &[OzoneTableRow] {
        &self.rows
    }

    /// Current scale factor applied to the number density (1 unless changed).
    ///
    /// Terms: PH-09-060
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Ozone number density at a geometric altitude.
    ///
    /// Log-linear between the table heights, constant below 2 km, zero above 74 km.
    ///
    /// Terms: PH-09-060
    #[must_use]
    pub fn number_density(&self, z: GeometricAltitude) -> NumberDensity {
        NumberDensity::new(self.number_density_m3(z.length().value()))
    }

    /// Number density in m^-3 at a height in metres (the same rule as [`Self::number_density`]).
    pub(crate) fn number_density_m3(&self, z_m: f64) -> f64 {
        if z_m > TOP_M {
            return 0.0;
        }
        let first = &self.rows[0];
        if z_m <= first.z_m {
            return self.scale * first.number_density_m3;
        }
        let last = self.rows.len() - 1;
        let i = self.rows.partition_point(|r| r.z_m <= z_m) - 1;
        let i = i.min(last - 1);
        let (a, b) = (&self.rows[i], &self.rows[i + 1]);
        let w = (z_m - a.z_m) / (b.z_m - a.z_m);
        let (na, nb) = (a.number_density_m3, b.number_density_m3);
        self.scale * na.powf(1.0 - w) * nb.powf(w)
    }

    /// Column number per square metre from 0 to 74 km, integrated exactly for the
    /// log-linear interpolation (and the constant value below 2 km).
    ///
    /// Terms: PH-09-060
    #[must_use]
    pub fn column_number_per_m2(&self) -> f64 {
        let mut total = BOTTOM_M * self.rows[0].number_density_m3;
        for w in self.rows.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            let dz = b.z_m - a.z_m;
            total += dz * log_mean(a.number_density_m3, b.number_density_m3);
        }
        self.scale * total
    }

    /// The column in atm-cm (see [`MOLECULES_PER_M2_PER_ATM_CM`]).
    ///
    /// Terms: PH-09-060
    #[must_use]
    pub fn column_atm_cm(&self) -> f64 {
        self.column_number_per_m2() / MOLECULES_PER_M2_PER_ATM_CM
    }

    /// Ozone mass column in kg/m^2 from 0 to 74 km (`n m / N_A`, integrated as above).
    ///
    /// Terms: PH-09-060
    #[must_use]
    pub fn column_mass_kg_per_m2(&self) -> f64 {
        self.column_number_per_m2() * OZONE_MOLAR_MASS_KG_PER_MOL / AVOGADRO_PER_MOL_US1976
    }
}

/// Mean of `exp` over a log-linear segment from `a` to `b`: `(a - b) / ln(a / b)`.
///
/// Multiplying by the segment length gives the exact integral of the log-linear
/// interpolant. Equal endpoints give `a`; the arithmetic mean is used only when an
/// endpoint is zero, which the table does not produce.
fn log_mean(a: f64, b: f64) -> f64 {
    if a == b {
        a
    } else if a > 0.0 && b > 0.0 {
        (a - b) / (a / b).ln()
    } else {
        0.5 * (a + b)
    }
}
