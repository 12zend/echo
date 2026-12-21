//! Planck's law: 10^6 `spectral_radiance` evaluations per iteration, wavelengths 380-780 nm,
//! T = 5778 K, constants read from `params/` with default overrides.
//!
//! Terms: PH-08-059, PH-06-004

use std::path::PathBuf;

use echo_bench::measure;
use echo_core::units::{Length, Temperature};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_params::{Overrides, Registry};

const EVALUATIONS: u32 = 1_000_000;

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    let params = Registry::load_dir(&root)
        .expect("params/ must load")
        .with_overrides(&Overrides::new())
        .expect("empty overrides are valid");
    let constants = PlanckConstants::from_params(&params).expect("constants are defined");
    let temperature = Temperature::new(5778.0);

    let m = measure("planck_spectral_radiance_1e6", 3, 15, || {
        let mut acc = 0.0;
        for i in 0..EVALUATIONS {
            let lambda = 380e-9 + f64::from(i) * (400e-9 / f64::from(EVALUATIONS));
            acc += spectral_radiance(&constants, Length::new(lambda), temperature).value();
        }
        acc
    });
    println!(
        "{}",
        serde_json::to_string(&m).expect("measurement serialises")
    );
}
