//! Ozone absorption cross section in the visible (380–780 nm), 193–293 K.
//!
//! Terms: PH-08-024 (absorption of the molecular atmosphere; the ozone band), PH-08-013 (context)
//!
//! Data: Serdyuchenko, A., Gorshelev, V., Weber, M., Chehade, W., Burrows, J. P. (2014),
//! *Atmos. Meas. Tech.* 7, 625–636 (Part 2, temperature dependence), and Gorshelev et al. (2014),
//! *AMT* 7, 609–624 (Part 1), data: Zenodo 10.5281/zenodo.5793207, CC BY 4.0.
//! The table in `data/optics/gas/ozone/` is the 1 nm box average of the 0.01 nm raw data (see
//! `fetch_convert_o3.py` and `meta.toml` there). Values are in m² per molecule.
//!
//! Handling:
//! - Temperature: linear interpolation between the 11 tabulated temperatures. Outside
//!   193–293 K the nearest end value is used.
//! - Wavelength: linear interpolation between the 1 nm bins. Outside 380–780 nm the function
//!   returns `None`.
//! - Negative bin averages are measurement noise. They are kept in the file and set to zero here,
//!   at lookup time.

use std::sync::OnceLock;

use echo_core::units::{Area, Length, Temperature};

const CSV: &str = include_str!("../../../../data/optics/gas/ozone/o3_box1nm_380_780.csv");

/// Tabulated temperatures (K), in the column order of the CSV.
pub const TEMPERATURES_K: [f64; 11] = [
    193.0, 203.0, 213.0, 223.0, 233.0, 243.0, 253.0, 263.0, 273.0, 283.0, 293.0,
];

struct Table {
    /// First wavelength bin (nm); bins are consecutive integers.
    lambda0_nm: f64,
    /// `sigma[bin][temperature]`, m² per molecule, as stored (may be negative).
    sigma: Vec<[f64; 11]>,
}

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut lambda0_nm = f64::NAN;
        let mut sigma = Vec::new();
        for line in CSV.lines() {
            if line.starts_with('#') || line.starts_with("lambda_nm") || line.trim().is_empty() {
                continue;
            }
            let mut fields = line.split(',');
            let lam: f64 = fields
                .next()
                .and_then(|f| f.trim().parse().ok())
                .expect("ozone CSV: wavelength");
            if lambda0_nm.is_nan() {
                lambda0_nm = lam;
            }
            let mut row = [0.0; 11];
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = fields
                    .next()
                    .and_then(|f| f.trim().parse().ok())
                    .unwrap_or_else(|| panic!("ozone CSV: column {k} at {lam} nm"));
            }
            sigma.push(row);
        }
        Table { lambda0_nm, sigma }
    })
}

/// Number of table entries (bin × temperature) that are negative in the stored data.
pub fn negative_entry_count() -> usize {
    table()
        .sigma
        .iter()
        .flat_map(|row| row.iter())
        .filter(|&&v| v < 0.0)
        .count()
}

/// Ozone absorption cross section (m² per molecule) at a vacuum wavelength and temperature.
///
/// Returns `None` outside 380–780 nm.
///
/// Terms: PH-08-024
pub fn absorption_cross_section(wavelength: Length, temperature: Temperature) -> Option<Area> {
    let t = table();
    let lam_nm = wavelength.value() * 1e9;
    let n_bins = t.sigma.len() as f64;
    let last = t.lambda0_nm + n_bins - 1.0;
    if !(t.lambda0_nm..=last).contains(&lam_nm) {
        return None;
    }
    let pos = lam_nm - t.lambda0_nm;
    let i0 = (pos.floor() as usize).min(t.sigma.len() - 1);
    let i1 = (i0 + 1).min(t.sigma.len() - 1);
    let w = pos - i0 as f64;

    let temp_at = |row: &[f64; 11]| -> f64 {
        let tk = temperature.value();
        let clamped = tk.clamp(TEMPERATURES_K[0], TEMPERATURES_K[10]);
        let k = (0..10)
            .rev()
            .find(|&k| clamped >= TEMPERATURES_K[k])
            .unwrap_or(0);
        let (ta, tb) = (TEMPERATURES_K[k], TEMPERATURES_K[k + 1]);
        let f = (clamped - ta) / (tb - ta);
        (1.0 - f) * row[k].max(0.0) + f * row[k + 1].max(0.0)
    };

    let s0 = temp_at(&t.sigma[i0]);
    let s1 = temp_at(&t.sigma[i1]);
    Some(Area::new((1.0 - w) * s0 + w * s1))
}
