//! Quasi-harmonic thermal expansion, contraction and negative thermal expansion (PH-06-006, 007, 055).

use echo_core::units::{Pressure, Temperature};
use echo_thermo::equilibrium::expansion::{EinsteinMode, QuasiHarmonicSolid, steel, zrw2o8};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn numeric_alpha(solid: &QuasiHarmonicSolid, t_k: f64) -> f64 {
    let h = 0.25;
    let v0 = solid
        .equilibrium_volume(Temperature::new(t_k))
        .expect("volume");
    let vp = solid
        .equilibrium_volume(Temperature::new(t_k + h))
        .expect("volume");
    let vm = solid
        .equilibrium_volume(Temperature::new(t_k - h))
        .expect("volume");
    (vp - vm) / (2.0 * h * v0) / 3.0
}

#[test]
fn steel_expands_and_contracts_linearly_around_room_temperature() {
    let solid = steel();
    let t0 = Temperature::new(300.0);
    let alpha = solid.linear_expansion(t0).expect("alpha").value();
    eprintln!("steel alpha_L(300 K) = {alpha:.4e} K^-1");
    assert!(rel(alpha, 1.2e-5) < 0.05, "alpha = {alpha:e}");
    let volume_alpha = solid.volumetric_expansion(t0).expect("alpha_v").value();
    assert!(rel(volume_alpha, 3.0 * alpha) < 1e-12);
    assert!(rel(alpha, numeric_alpha(&solid, 300.0)) < 1e-3);

    let heat = solid
        .linear_strain(t0, Temperature::new(301.0))
        .expect("strain")
        .value();
    let cool = solid
        .linear_strain(t0, Temperature::new(299.0))
        .expect("strain")
        .value();
    assert!(heat > 0.0 && cool < 0.0);
    assert!(rel(heat, alpha) < 5e-3);
    assert!(rel(cool, -alpha) < 5e-3);

    // Isotropic relation: V/V0 = (L/L0)^3.
    let t1 = Temperature::new(350.0);
    let strain = solid.linear_strain(t0, t1).expect("strain").value();
    let v0 = solid.equilibrium_volume(t0).expect("v");
    let v1 = solid.equilibrium_volume(t1).expect("v");
    assert!(rel((1.0 + strain).powi(3), v1 / v0) < 1e-12);
}

#[test]
fn zrw2o8_shrinks_on_heating_and_matches_the_gruneisen_relation() {
    let solid = zrw2o8();
    let t0 = Temperature::new(300.0);
    let alpha = solid.linear_expansion(t0).expect("alpha").value();
    eprintln!("ZrW2O8 alpha_L(300 K) = {alpha:.4e} K^-1");
    assert!(alpha < 0.0);
    assert!(rel(alpha, -9.0e-6) < 0.1, "alpha = {alpha:e}");
    assert!(rel(alpha, numeric_alpha(&solid, 300.0)) < 1e-3);
    let heating = solid
        .linear_strain(t0, Temperature::new(310.0))
        .expect("strain")
        .value();
    assert!(heating < 0.0);
    // A negative mode gamma is what flips the sign.
    let mut positive_modes = solid.clone();
    for mode in &mut positive_modes.modes {
        mode.gamma = mode.gamma.abs();
    }
    let alpha_pos = positive_modes.linear_expansion(t0).expect("alpha").value();
    assert!(alpha_pos > 0.0);
}

#[test]
fn invalid_inputs_are_rejected() {
    let solid = steel();
    assert!(solid.linear_expansion(Temperature::new(0.0)).is_err());
    assert!(solid.equilibrium_volume(Temperature::new(-5.0)).is_err());
    assert!(
        QuasiHarmonicSolid::new(
            echo_thermo::equilibrium::MolarVolume::new(1.0e-6),
            Pressure::new(1.0e11),
            vec![EinsteinMode {
                theta_k: 300.0,
                gamma: 1.0
            }],
        )
        .is_ok()
    );
    assert!(
        QuasiHarmonicSolid::new(
            echo_thermo::equilibrium::MolarVolume::new(0.0),
            Pressure::new(1.0e11),
            Vec::new(),
        )
        .is_err()
    );
}
