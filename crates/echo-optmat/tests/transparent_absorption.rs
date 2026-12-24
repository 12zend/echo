//! Tests for the tabulated absorption of liquid water (Segelstein 1981) and ice
//! (Warren & Brandt 2008), and for the colour of white light after 1 m of each.
//!
//! Reference values are copied from the YAML files of refractiveindex.info
//! (CC0 1.0, commit e6d15e364f70de1cad8a96a20f75689f2fba8b21), not from the CSV
//! files, so the table-point tests do not read back the data they check.
//!
//! Terms: PH-08-010, PH-08-038

use echo_core::spectral::{Spectrum, cie1931_2deg, spectrum_to_xyz};
use echo_core::units::{Density, Length, Temperature, Velocity};
use echo_optmat::emission::planck::{
    Action, BoltzmannConstant, PlanckConstants, spectral_radiance,
};
use echo_optmat::transparent::{IceOptics, SpectralTable, WaterOptics, default_data_dir};

fn um(x: f64) -> Length<f64> {
    Length::new(x * 1.0e-6)
}

/// (wavelength in um, k) from `Segelstein.yml` (298 K) DATA rows.
const SEGELSTEIN_YAML_ROWS: [(f64, f64); 2] =
    [(0.39536662, 1.6626091e-09), (0.59020108, 6.3648789e-09)];

/// (wavelength in um, k) from `Warren-2008.yml` (266.15 K) DATA rows.
const WARREN_YAML_ROWS: [(f64, f64); 4] = [
    (0.201, 3.249e-11),
    (0.400, 2.365e-11),
    (0.540, 1.813e-09),
    (1.000, 1.620e-06),
];

fn load_water_table() -> SpectralTable {
    SpectralTable::load(&default_data_dir().join("water_segelstein.csv")).expect("load water table")
}

fn load_ice_table() -> SpectralTable {
    SpectralTable::load(&default_data_dir().join("ice_warren2008.csv")).expect("load ice table")
}

#[test]
fn water_k_reproduces_yaml_rows_to_1e12() {
    let water = load_water_table();
    for (lambda, k_ref) in SEGELSTEIN_YAML_ROWS {
        let k = water.k_at(um(lambda)).unwrap();
        let rel = ((k - k_ref) / k_ref).abs();
        assert!(
            rel < 1e-12,
            "lambda {lambda} um: k = {k:e}, reference {k_ref:e}, rel {rel:e}"
        );
    }
}

#[test]
fn ice_k_reproduces_yaml_rows_to_1e12() {
    let ice = load_ice_table();
    for (lambda, k_ref) in WARREN_YAML_ROWS {
        let k = ice.k_at(um(lambda)).unwrap();
        let rel = ((k - k_ref) / k_ref).abs();
        assert!(
            rel < 1e-12,
            "lambda {lambda} um: k = {k:e}, reference {k_ref:e}, rel {rel:e}"
        );
    }
}

#[test]
fn k_interpolates_log_linearly_between_rows() {
    // Rows at 1 and 2 um with k = 1e-9 and 1e-6. The log-linear midpoint is the
    // geometric mean sqrt(1e-15); linear interpolation would give 5.005e-7.
    let t = SpectralTable::from_csv_str("1.0,1.3,1e-9\n2.0,1.3,1e-6\n").unwrap();
    let k = t.k_at(um(1.5)).unwrap();
    let geo = 1e-15_f64.sqrt();
    assert!(
        ((k - geo) / geo).abs() < 1e-12,
        "k = {k:e}, geometric mean {geo:e}"
    );
}

#[test]
fn absorption_is_four_pi_k_over_lambda() {
    let t = SpectralTable::from_csv_str("0.5,1.3,2e-8\n0.7,1.3,4e-8\n").unwrap();
    let alpha = t.absorption_at(um(0.5)).unwrap().value();
    let expected = 4.0 * std::f64::consts::PI * 2e-8 / 0.5e-6;
    assert!(
        ((alpha - expected) / expected).abs() < 1e-12,
        "alpha = {alpha}, expected {expected}"
    );
}

#[test]
fn table_range_is_enforced() {
    let water = load_water_table();
    let (lo, hi) = water.range_um();
    assert!(water.k_at(um(lo * 0.99)).is_err());
    assert!(water.k_at(um(hi * 1.01)).is_err());
    assert!(water.k_at(um(lo)).is_ok());
    assert!(water.k_at(um(hi)).is_ok());
    assert!(water.k_at(um(0.19)).is_err());
    assert!(water.k_at(um(3.01)).is_err());
}

#[test]
fn zero_or_negative_k_is_rejected() {
    assert!(SpectralTable::from_csv_str("1.0,1.3,0\n2.0,1.3,1e-6\n").is_err());
    assert!(SpectralTable::from_csv_str("1.0,1.3,-1e-9\n2.0,1.3,1e-6\n").is_err());
}

#[test]
fn optical_constants_combine_formula_and_table() {
    let water = WaterOptics::load().expect("load water");
    let ice = IceOptics::load().expect("load ice");
    // 0 C is 273.15 K; the density is that of liquid water at 0.1 MPa (kg/m^3).
    let w = water
        .optical_constants_at(um(0.589), Temperature::new(273.15), Density::new(999.84))
        .expect("water at 0 C");
    assert!((w.n - 1.334344).abs() < 2e-6, "water n = {}", w.n);
    assert!(w.absorption.value() > 0.0);
    let i = ice.optical_constants_at(um(0.6)).expect("ice at 0.6 um");
    assert!(i.n > 1.3 && i.n < 1.32, "ice n = {}", i.n);
    assert!(i.absorption.value() > 0.0);
}

/// Exact SI values of h, c, k_B (BIPM SI Brochure, 9th ed., 2019).
fn si_planck() -> PlanckConstants {
    PlanckConstants {
        h: Action::new(6.626_070_15e-34),
        c: Velocity::new(299_792_458.0),
        k_b: BoltzmannConstant::new(1.380_649e-23),
        rayleigh_jeans: false,
        spd_exponent: 0.0,
    }
}

/// Black body at `t0` on a 1 nm grid over 360-830 nm, multiplied by `transmittance(nm)`.
fn filtered_blackbody(t0: f64, transmittance: impl Fn(f64) -> f64) -> Spectrum {
    let constants = si_planck();
    let temperature = Temperature::new(t0);
    let points: Vec<(Length<f64>, f64)> = (360..=830)
        .map(|nm| {
            let lambda = Length::new(f64::from(nm) * 1e-9);
            let s = spectral_radiance(&constants, lambda, temperature).value();
            (lambda, s * transmittance(f64::from(nm)))
        })
        .collect();
    Spectrum::new(&points).expect("spectrum")
}

fn chromaticity(xyz: [f64; 3]) -> (f64, f64) {
    let s = xyz[0] + xyz[1] + xyz[2];
    (xyz[0] / s, xyz[1] / s)
}

#[test]
fn one_metre_of_water_or_ice_shifts_white_toward_cyan() {
    let water = WaterOptics::load().expect("load water");
    let ice = IceOptics::load().expect("load ice");

    // White: black body at T0 = 5772 K (solar effective temperature).
    let (x0, y0) = chromaticity(spectrum_to_xyz(&filtered_blackbody(5772.0, |_| 1.0)));

    // Transmittance through L = 1 m: exp(-alpha L).
    let water_t = |nm: f64| {
        let o = water
            .optical_constants_at(um(nm * 1e-3), Temperature::new(298.0), Density::new(997.0))
            .unwrap();
        (-o.absorption.value()).exp()
    };
    let ice_t = |nm: f64| {
        let o = ice.optical_constants_at(um(nm * 1e-3)).unwrap();
        (-o.absorption.value()).exp()
    };

    // Red is absorbed more than blue in both media.
    assert!(water_t(650.0) < water_t(450.0));
    assert!(ice_t(650.0) < ice_t(450.0));

    // Direction from white to the 490 nm locus (blue-green), from the CMF table.
    let v490 = cie1931_2deg().eval(um(0.490));
    let s490 = v490[0] + v490[1] + v490[2];
    let (gx, gy) = (v490[0] / s490 - x0, v490[1] / s490 - y0);

    let cases: [(&str, &dyn Fn(f64) -> f64); 2] = [("water", &water_t), ("ice", &ice_t)];
    for (name, t) in cases {
        let (x1, y1) = chromaticity(spectrum_to_xyz(&filtered_blackbody(5772.0, t)));
        let (dx, dy) = (x1 - x0, y1 - y0);
        let cos = (dx * gx + dy * gy) / ((dx * dx + dy * dy).sqrt() * (gx * gx + gy * gy).sqrt());
        eprintln!(
            "{name} 1 m: white ({x0:.4}, {y0:.4}) -> ({x1:.4}, {y1:.4}), shift ({dx:+.4}, {dy:+.4}), cos to 490 nm direction {cos:.4}"
        );
        assert!(dx < 0.0, "{name}: x should decrease, dx = {dx}");
        assert!(
            cos > 0.9,
            "{name}: shift not toward blue-green, cos = {cos}"
        );
    }
}
