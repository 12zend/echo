//! Upper atmosphere by diffusive equilibrium (PH-18-028, PH-21-015).
//!
//! The base values and temperature nodes are read from `data/atmos/us1976/upper.toml` at
//! compile time and compared with the code. The isothermal case has a closed form, which the
//! quadrature must reproduce.

use echo_em::aurora::atmosphere::{EARTH_RADIUS_M, STANDARD_GRAVITY, UpperAtmosphere};

const DATA: &str = include_str!("../../../data/atmos/us1976/upper.toml");

/// Parses a `key = number` value from the data file section that starts with `[section]`.
fn value(section: &str, key: &str) -> f64 {
    let header = format!("[{section}]");
    let mut inside = false;
    for line in DATA.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == header;
            continue;
        }
        if inside && line.split('=').next().map(|k| k.trim()) == Some(key) {
            return line.split('=').nth(1).unwrap().trim().parse().unwrap();
        }
    }
    panic!("{section}.{key} not found");
}

/// The code constants equal the values in the data file.
///
/// Terms: PH-18-028
#[test]
fn code_constants_equal_the_data_file() {
    let m = UpperAtmosphere::standard_1976();
    assert_eq!(m.base_height, value("base", "height_m"));
    assert_eq!(m.base_density[0], value("base", "n_n2_per_m3"));
    assert_eq!(m.base_density[1], value("base", "n_o2_per_m3"));
    assert_eq!(m.base_density[2], value("base", "n_o_per_m3"));
    assert_eq!(m.molar_mass_g[0], value("molar_mass_g_per_mol", "n2"));
    assert_eq!(m.molar_mass_g[1], value("molar_mass_g_per_mol", "o2"));
    assert_eq!(m.molar_mass_g[2], value("molar_mass_g_per_mol", "o"));
    // Temperature nodes: the first two lines of the arrays.
    let t_line = DATA
        .lines()
        .find(|l| l.trim().starts_with("temperature_k"))
        .unwrap();
    let t: Vec<f64> = t_line
        .split('[')
        .nth(1)
        .unwrap()
        .trim_end_matches(']')
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect();
    for (i, (_, temp)) in m.temperature_nodes.iter().enumerate() {
        assert_eq!(*temp, t[i]);
    }
}

/// At the base height the densities are the base values.
///
/// Terms: PH-18-028
#[test]
fn densities_equal_the_base_values_at_86_km() {
    let m = UpperAtmosphere::standard_1976();
    for i in 0..3 {
        let n = m.density(i, 86_000.0);
        assert!((n - m.base_density[i]).abs() / m.base_density[i] < 1e-12);
    }
}

/// Isothermal case: `n(z)/n(z0) = exp(-(m/kT) g0 r0^2 (1/(r0+z0) - 1/(r0+z)))` exactly.
/// The temperature nodes are set equal so that the model is isothermal.
///
/// Terms: PH-18-028
#[test]
fn isothermal_diffusive_equilibrium_matches_the_closed_form() {
    let mut m = UpperAtmosphere::standard_1976();
    m.temperature_nodes = vec![(86_000.0, 1000.0), (500_000.0, 1000.0)];
    let kb = 1.380_649e-23;
    let na = 6.022_140_76e23;
    let z0 = 86_000.0;
    for i in 0..3 {
        let mass = m.molar_mass_g[i] * 1e-3 / na;
        for z in [120_000.0f64, 200_000.0, 400_000.0] {
            let gint = STANDARD_GRAVITY
                * EARTH_RADIUS_M
                * EARTH_RADIUS_M
                * (1.0 / (EARTH_RADIUS_M + z0) - 1.0 / (EARTH_RADIUS_M + z));
            let expect = m.base_density[i] * (-mass * gint / (kb * 1000.0)).exp();
            let got = m.density(i, z);
            assert!(
                (got - expect).abs() / expect < 1e-9,
                "species {i} at {z}: {got} vs {expect}"
            );
        }
    }
}

/// The oxygen density decreases monotonically from 86 to 500 km.
///
/// Terms: PH-18-028
#[test]
fn oxygen_profile_is_smooth_and_monotone() {
    let m = UpperAtmosphere::standard_1976();
    let mut prev = f64::INFINITY;
    for km in (86..=500).step_by(14) {
        let n = m.density(2, km as f64 * 1e3);
        assert!(n < prev, "not decreasing at {km} km");
        prev = n;
    }
}

/// The O/N2 ratio rises with height (O is lighter, so diffusive separation enriches it aloft).
/// The height where O exceeds N2 is an output of this model, not an input.
///
/// Terms: PH-18-028
#[test]
fn oxygen_to_nitrogen_ratio_rises_with_height() {
    let m = UpperAtmosphere::standard_1976();
    let mut prev = 0.0;
    for km in (100..=400).step_by(20) {
        let z = km as f64 * 1e3;
        let r = m.density(2, z) / m.density(0, z);
        assert!(r > prev, "O/N2 not rising at {km} km");
        prev = r;
    }
}
