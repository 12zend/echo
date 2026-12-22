//! Checks of the mid-latitude ozone profile (Table 18 of the U.S. Standard Atmosphere 1976).
//!
//! The reference values are the report's printed numbers (doc p.37-38, PDF p.53-54), the
//! report's total column (doc p.37), and the standard's own Table I and closed-form
//! pressure (`UsStandardAtmosphere`). None of them is computed from the ozone model.
//!
//! Terms: PH-09-060

use echo_atmos::{GeometricAltitude, OzoneProfile, UsStandardAtmosphere};
use echo_core::units::Length;

/// Loschmidt-based conversion used by the report (doc p.37): 0.345 atm-cm = 9.27e22 /m^2.
const REPORT_TOTAL_ATM_CM: f64 = 0.345;
const REPORT_TOTAL_MOLECULES_PER_M2: f64 = 9.27e22;
/// Mass column stated on doc p.37: 0.345 atm-cm = 7.39e-3 kg/m^2.
const REPORT_TOTAL_KG_PER_M2: f64 = 7.39e-3;

fn ozone() -> OzoneProfile {
    OzoneProfile::mid_latitude_table18().expect("embedded Table 18 must load")
}

fn at(z_m: f64) -> GeometricAltitude {
    GeometricAltitude::new(Length::new(z_m))
}

#[test]
fn table_has_37_rows_at_2_km_spacing() {
    let o = ozone();
    let rows = o.rows();
    assert_eq!(rows.len(), 37);
    for (i, r) in rows.iter().enumerate() {
        let expected = 2000.0 + 2000.0 * i as f64;
        assert!(
            (r.z_m - expected).abs() < 1e-9,
            "row {i}: height {} is not {expected}",
            r.z_m
        );
    }
}

#[test]
fn printed_number_density_is_reproduced_at_table_heights() {
    // Printed on doc p.38 (Table 18), 2 km, 20 km, 74 km. The exponents are the report's.
    let o = ozone();
    let cases = [(2000.0, 6.8e17), (20000.0, 4.77e18), (74000.0, 1.7e14)];
    for (z, n) in cases {
        let got = o.number_density(at(z)).value();
        assert!(
            ((got - n) / n).abs() < 1e-12,
            "n(O3) at {z} m: got {got:e}, printed {n:e}"
        );
    }
}

#[test]
fn log_linear_midpoint_is_the_geometric_mean() {
    // Between 20 km (4.77e18) and 22 km (4.86e18) the log-linear value at 21 km is the
    // geometric mean. The expected value is computed here from the printed pair alone.
    let o = ozone();
    let expected = (4.77e18_f64 * 4.86e18_f64).sqrt();
    let got = o.number_density(at(21_000.0)).value();
    assert!(
        ((got - expected) / expected).abs() < 1e-12,
        "midpoint: got {got:e}, expected {expected:e}"
    );
}

#[test]
fn constant_below_2_km_and_zero_above_74_km() {
    let o = ozone();
    let at2 = o.number_density(at(2000.0)).value();
    assert_eq!(o.number_density(at(0.0)).value(), at2);
    assert_eq!(o.number_density(at(1000.0)).value(), at2);
    assert_eq!(o.number_density(at(74_000.0)).value(), 1.7e14);
    assert_eq!(o.number_density(at(74_500.0)).value(), 0.0);
}

#[test]
fn total_column_from_the_printed_eps_matches_report_0_345_atm_cm() {
    // The report's own eps column (atm-cm/km), integrated log-linearly over 2-74 km, plus
    // the constant 2 km value below 2 km (README), gives the printed total to 0.0002.
    let o = ozone();
    let rows = o.rows();
    let mut eps_total = 2.0 * rows[0].column_atm_cm_per_km / 1.0; // 0-2 km at the 2 km value (atm-cm)
    for w in rows.windows(2) {
        let (a, b) = (w[0].column_atm_cm_per_km, w[1].column_atm_cm_per_km);
        let dz_km = (w[1].z_m - w[0].z_m) / 1000.0;
        // Log-linear segment: exact integral dz (a - b) / ln(a / b); equal ends give dz a.
        eps_total += if a == b {
            dz_km * a
        } else {
            dz_km * (a - b) / (a / b).ln()
        };
    }
    println!("printed-eps total: {eps_total:.6} atm-cm (report {REPORT_TOTAL_ATM_CM})");
    assert!(
        (eps_total - REPORT_TOTAL_ATM_CM).abs() < 0.0005,
        "printed-eps total {eps_total:.6} atm-cm, report {REPORT_TOTAL_ATM_CM}"
    );
}

#[test]
fn total_column_from_the_printed_number_density_is_0_27_percent_high() {
    // The model integrates n(O3), not eps. Its column is 0.34596 atm-cm, which is 0.27%
    // above the report's 0.345. The gap is inside the report's printed numbers: n and eps
    // disagree by up to 2.7% (see the consistency test below). It is recorded, not fitted.
    let got = ozone().column_atm_cm();
    let rel = got / REPORT_TOTAL_ATM_CM - 1.0;
    println!("model column from n: {got:.6} atm-cm, relative difference {rel:+.5}");
    assert!(
        rel.abs() < 0.005,
        "model column {got:.6} atm-cm, relative {rel:+.5}"
    );
}

#[test]
fn total_column_in_molecules_and_mass_match_report() {
    let o = ozone();
    let molecules = o.column_number_per_m2();
    let rel_m = molecules / REPORT_TOTAL_MOLECULES_PER_M2 - 1.0;
    assert!(
        rel_m.abs() < 0.005,
        "molecules/m^2 {molecules:e}, report {REPORT_TOTAL_MOLECULES_PER_M2:e}, rel {rel_m:+.5}"
    );
    let mass = o.column_mass_kg_per_m2();
    let rel_kg = mass / REPORT_TOTAL_KG_PER_M2 - 1.0;
    println!("mass column: {mass:.5e} kg/m^2, relative difference {rel_kg:+.5}");
    assert!(
        rel_kg.abs() < 0.005,
        "mass {mass:e} kg/m^2, report {REPORT_TOTAL_KG_PER_M2:e}"
    );
}

#[test]
fn scale_multiplies_the_column_linearly() {
    let o = ozone();
    let base = o.column_number_per_m2();
    let scaled = o
        .with_scale(1.5)
        .expect("valid scale")
        .column_number_per_m2();
    assert!(((scaled / base) - 1.5).abs() < 1e-12);
    assert!(o.with_scale(-1.0).is_err());
    assert!(o.with_scale(f64::NAN).is_err());
}

#[test]
fn printed_columns_are_consistent_with_printed_number_density() {
    // Independent of the model: eps (atm-cm/km) = n * 1 km / (molecules per m^2 per atm-cm),
    // and rho = n M / N_A. The report prints 2 significant figures, so the mismatch of a
    // row is bounded by the rounding. The worst rows are recorded in README.
    let o = ozone();
    let mut worst_eps = (0.0_f64, 0.0_f64);
    let mut worst_rho = (0.0_f64, 0.0_f64);
    for r in o.rows() {
        let eps_calc =
            r.number_density_m3 * 1000.0 / echo_atmos::ozone::MOLECULES_PER_M2_PER_ATM_CM;
        let eps_rel = r.column_atm_cm_per_km / eps_calc - 1.0;
        if eps_rel.abs() > worst_eps.1.abs() {
            worst_eps = (r.z_m, eps_rel);
        }
        let rho_calc = r.number_density_m3 * echo_atmos::ozone::OZONE_MOLAR_MASS_KG_PER_MOL
            / echo_atmos::ozone::AVOGADRO_PER_MOL_US1976;
        let rho_rel = r.mass_density_kg_m3 / rho_calc - 1.0;
        if rho_rel.abs() > worst_rho.1.abs() {
            worst_rho = (r.z_m, rho_rel);
        }
    }
    println!("worst eps vs n at Z={} m: {:+.4}", worst_eps.0, worst_eps.1);
    println!("worst rho vs n at Z={} m: {:+.4}", worst_rho.0, worst_rho.1);
    assert!(worst_eps.1.abs() < 0.03, "eps mismatch {worst_eps:?}");
    assert!(worst_rho.1.abs() < 0.045, "rho mismatch {worst_rho:?}");
}

#[test]
fn printed_partial_pressure_and_mixing_ratio_match_the_standard() {
    // p(O3) = rho R* T / M_O3 with T from the standard's own state (Table I / closed form),
    // and r(O3) = rho(O3) / rho_air. Both use only the standard, not the ozone model.
    let atm = UsStandardAtmosphere::us1976().expect("US1976 data must load");
    let o = ozone();
    let r_gas = atm.gas_constant().value();
    let mut worst_p = (0.0_f64, 0.0_f64);
    let mut worst_r = (0.0_f64, 0.0_f64);
    for row in o.rows() {
        let state = atm.state_at_geometric(at(row.z_m)).expect("in range");
        let p_calc_pa = row.mass_density_kg_m3 * r_gas * state.temperature.value()
            / echo_atmos::ozone::OZONE_MOLAR_MASS_KG_PER_MOL;
        let p_rel = (p_calc_pa / 100.0) / row.partial_pressure_mb - 1.0;
        if p_rel.abs() > worst_p.1.abs() {
            worst_p = (row.z_m, p_rel);
        }
        let r_calc = row.mass_density_kg_m3 / state.density.value();
        let r_rel = row.mixing_ratio_kg_kg / r_calc - 1.0;
        if r_rel.abs() > worst_r.1.abs() {
            worst_r = (row.z_m, r_rel);
        }
    }
    println!(
        "worst p(O3) vs T and rho: Z={} m, {:+.4}",
        worst_p.0, worst_p.1
    );
    println!(
        "worst r(O3) vs rho_air: Z={} m, {:+.4}",
        worst_r.0, worst_r.1
    );
    // The worst rows are the 74 km row (about 3.5%), recorded in the README as a reading or
    // printing inconsistency at the top of the table.
    assert!(worst_p.1.abs() < 0.04, "pressure mismatch {worst_p:?}");
    assert!(worst_r.1.abs() < 0.04, "mixing ratio mismatch {worst_r:?}");
}
