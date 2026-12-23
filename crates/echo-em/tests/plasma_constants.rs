//! The constants used by the plasma modules must equal the registry values in
//! `params/core/constants.toml`. The file is read at compile time; no dependency on `echo-params`.
//!
//! Terms: PH-21-001, PH-21-003, PH-21-005

use echo_em::plasma::constants::{
    BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, MU_0, PLANCK, PROTON_MASS,
    SPEED_OF_LIGHT,
};

const REGISTRY: &str = include_str!("../../../params/core/constants.toml");

/// Reads the `default` value of `[const.<name>]` from the registry text.
fn registry_default(name: &str) -> f64 {
    let header = format!("[const.{name}]");
    let mut inside = false;
    for line in REGISTRY.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == header;
            continue;
        }
        if inside && line.starts_with("default") {
            let value = line.split('=').nth(1).expect("default has a value").trim();
            return value.parse::<f64>().expect("default is a float");
        }
    }
    panic!("[const.{name}] not found in the registry");
}

#[test]
fn plasma_constants_equal_the_registry_defaults() {
    let pairs = [
        ("c", SPEED_OF_LIGHT),
        ("e", ELEMENTARY_CHARGE),
        ("k_B", BOLTZMANN),
        ("h", PLANCK),
        ("epsilon_0", EPSILON_0),
        ("mu_0", MU_0),
        ("m_e", ELECTRON_MASS),
        ("m_p", PROTON_MASS),
    ];
    for (name, value) in pairs {
        let reg = registry_default(name);
        assert_eq!(value, reg, "constant {name} differs from the registry");
    }
}
