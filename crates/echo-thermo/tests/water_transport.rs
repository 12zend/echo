//! 水の表面張力・粘度・熱伝導率の検査。
//!
//! 比較対象は各文書の検査値（印刷された全桁）と、文書の表に印刷された計算値（R1-76 Table 1）。
//! 臨界増大項を含まない範囲だけを対象にし、範囲外がエラーになることも確かめる。

use echo_core::units::{Density, Pressure, Temperature};
use echo_thermo::water::WaterError;
use echo_thermo::water::transport;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// R1-76(2014) Table 1, the 37 rows (`t_C`, experimental, uncertainty, printed calculated) in mN/m.
const SURFACE_CSV: &str =
    include_str!("../../../data/thermo/water/surface_tension_r1_76_table1.csv");

#[test]
fn surface_tension_matches_printed_calculated_column() {
    let mut worst: f64 = 0.0;
    let mut count = 0;
    for line in SURFACE_CSV
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("t_c"))
    {
        let f: Vec<f64> = line
            .split(',')
            .map(|x| x.parse().expect("number"))
            .collect();
        let (t_c, _exp, _unc, calc_printed) = (f[0], f[1], f[2], f[3]);
        let sigma = transport::surface_tension(Temperature::new(t_c + 273.15))
            .expect("in range")
            .value()
            * 1e3; // mN/m
        let diff = (sigma - calc_printed).abs();
        worst = worst.max(diff);
        count += 1;
        // The document prints the calculated values to 0.01 mN/m; half a unit is the tolerance.
        assert!(
            diff <= 0.005 + 1e-9,
            "t={t_c} C: {sigma:.6} vs printed {calc_printed}"
        );
    }
    assert_eq!(count, 37);
    eprintln!("R1-76 Table 1: {count} rows, worst |difference| = {worst:.6} mN/m");
}

#[test]
fn surface_tension_range_is_enforced() {
    assert!(transport::surface_tension(Temperature::new(273.0)).is_err());
    assert!(transport::surface_tension(Temperature::new(648.0)).is_err());
}

/// R12-08(2008) Table 4 (`T K`, `rho kg/m^3`, `mu uPa s`) with mu_2 = 1.
const VISCOSITY_TABLE4: [(f64, f64, f64); 11] = [
    (298.15, 998.0, 889.735_100),
    (298.15, 1200.0, 1_437.649_467),
    (373.15, 1000.0, 307.883_622),
    (433.15, 1.0, 14.538_324),
    (433.15, 1000.0, 217.685_358),
    (873.15, 1.0, 32.619_287),
    (873.15, 100.0, 35.802_262),
    (873.15, 600.0, 77.430_195),
    (1173.15, 1.0, 44.217_245),
    (1173.15, 100.0, 47.640_433),
    (1173.15, 400.0, 64.154_608),
];

/// The table prints six decimals (uPa s), so the tolerance is half of the last printed unit.
#[test]
fn viscosity_matches_r12_08_table4() {
    let mut worst: f64 = 0.0;
    for &(t, rho, mu_upas) in VISCOSITY_TABLE4.iter() {
        let mu = transport::dynamic_viscosity_at_density(Temperature::new(t), Density::new(rho))
            .expect("in range")
            .value()
            * 1e6; // uPa s
        let d = (mu - mu_upas).abs();
        worst = worst.max(d);
        eprintln!(
            "R12-08 T={t} rho={rho}: mu = {mu:.9} uPa s, printed {mu_upas:.6}, |diff| = {d:e}"
        );
        assert!(
            d <= 5e-7 + 1e-12,
            "T={t} rho={rho}: {mu:.9} vs {mu_upas:.6}"
        );
    }
    eprintln!("R12-08 Table 4: worst |difference| = {worst:e} uPa s");
}

/// R15-11(2011) Table 4 (`T K`, `rho kg/m^3`, `lambda mW/(m K)`), with lambda_2 = 0 as the
/// document states for these points.
const CONDUCTIVITY_TABLE4: [(f64, f64, f64); 3] = [
    (298.15, 0.0, 18.434_188_3),
    (298.15, 998.0, 607.712_868),
    (298.15, 1200.0, 799.038_144),
];

#[test]
fn conductivity_matches_r15_11_table4() {
    let mut worst: f64 = 0.0;
    for &(t, rho, lambda_mw) in CONDUCTIVITY_TABLE4.iter() {
        let lambda =
            transport::thermal_conductivity_at_density(Temperature::new(t), Density::new(rho))
                .expect("in range")
                .value()
                * 1e3; // mW/(m K)
        let e = rel(lambda, lambda_mw);
        worst = worst.max(e);
        assert!(
            e < 1e-8,
            "T={t} rho={rho}: {lambda:.9} vs {lambda_mw:.9}, rel {e:e}"
        );
    }
    eprintln!("R15-11 Table 4 (298.15 K points): worst relative error = {worst:e}");
}

/// The dilute-gas term at 873.15 K (Table 4 of R15-11, lambda = 79.103 465 9 mW/(m K)).
#[test]
fn dilute_gas_conductivity_matches_r15_11_table4() {
    let lambda = transport::dilute_gas_conductivity(Temperature::new(873.15))
        .expect("in range")
        .value()
        * 1e3;
    let e = rel(lambda, 79.103_465_9);
    eprintln!("R15-11 dilute gas at 873.15 K: {lambda:.9} mW/(m K), rel {e:e}");
    assert!(e < 1e-8, "lambda0(873.15 K) = {lambda}");
}

/// The (T, p) wrappers equal the density-based functions evaluated at the IF97 density.
/// At 298.15 K and 0.1 MPa the IF97 density (about 997 kg/m^3) differs from the table's
/// 998 kg/m^3, which is why the values differ from the table points.
#[test]
fn liquid_wrappers_use_if97_density() {
    use echo_thermo::water::liquid;
    let t = Temperature::new(298.15);
    let p = Pressure::new(0.1e6);
    let rho = liquid::properties(t, p).expect("liquid").density;
    let mu = transport::dynamic_viscosity(t, p).expect("liquid").value();
    let mu_rho = transport::dynamic_viscosity_at_density(t, rho)
        .expect("liquid")
        .value();
    let lam = transport::thermal_conductivity(t, p)
        .expect("liquid")
        .value();
    let lam_rho = transport::thermal_conductivity_at_density(t, rho)
        .expect("liquid")
        .value();
    eprintln!(
        "298.15 K, 0.1 MPa: rho = {:.3} kg/m^3, mu = {:.6} uPa s, lambda = {:.6} mW/(m K)",
        rho.value(),
        mu * 1e6,
        lam * 1e3
    );
    assert_eq!(mu, mu_rho);
    assert_eq!(lam, lam_rho);
}

/// The critical-enhancement box and out-of-range states are errors.
#[test]
fn critical_box_and_out_of_range_are_errors() {
    let v = transport::dynamic_viscosity_at_density(Temperature::new(647.35), Density::new(322.0));
    assert!(
        matches!(v, Err(WaterError::OutOfRange { .. })),
        "viscosity in critical box: {v:?}"
    );
    let k =
        transport::thermal_conductivity_at_density(Temperature::new(400.0), Density::new(900.0));
    assert!(
        matches!(k, Err(WaterError::OutOfRange { .. })),
        "conductivity above 373.15 K"
    );
    let r = transport::dynamic_viscosity_at_density(Temperature::new(300.0), Density::new(1300.0));
    assert!(
        matches!(r, Err(WaterError::OutOfRange { .. })),
        "viscosity above 1200 kg/m^3"
    );
}
