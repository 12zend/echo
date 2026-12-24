//! Model tests for the tapered whip (T-0337, PH-03-059).

use echo_core::units::{Density, Dimensionless, Length, Pressure, Time};
use echo_mech::contact_motion::AngularFrequency;
use echo_mech::contact_motion::whip::{
    BASE_WHIP_DENSITY, BASE_WHIP_YOUNGS_MODULUS, WhipConfig, simulate_whip,
};

fn base_config() -> WhipConfig {
    let omega = 12.0_f64;
    WhipConfig {
        length: Length::new(0.8),
        root_radius: Length::new(0.005),
        taper_fraction: Dimensionless::new(0.6),
        density: Density::new(BASE_WHIP_DENSITY),
        youngs_modulus: Pressure::new(BASE_WHIP_YOUNGS_MODULUS),
        beads: 13,
        drive_amplitude: Dimensionless::new(0.35),
        drive_frequency: AngularFrequency::new(omega),
        drive_time: Time::new(core::f64::consts::TAU / omega),
        free_time: Time::new(0.25),
    }
}

#[test]
fn whip_reports_and_is_deterministic() {
    let cfg = base_config();
    let a = simulate_whip(&cfg, 1).unwrap();
    let b = simulate_whip(&cfg, 1).unwrap();
    assert_eq!(a, b);
    assert!(a.max_tip_speed.value() > a.max_rigid_root_speed.value());
    assert!(a.samples.len() > 100);
    assert!(a.snapshots.len() > 5);
    assert!(a.max_energy_drift_free < 1e-6);
}

#[test]
fn refinement_and_energy() {
    let cfg = base_config();
    let a = simulate_whip(&cfg, 1).unwrap();
    let b = simulate_whip(&cfg, 2).unwrap();
    let rel = (a.max_tip_speed.value() - b.max_tip_speed.value()).abs()
        / b.max_tip_speed.value().max(1e-9);
    assert!(rel < 1e-5, "rel={rel}");
    assert!(
        a.max_energy_drift_free < 1e-6,
        "drift {}",
        a.max_energy_drift_free
    );
    assert!(
        b.max_energy_drift_free < 1e-6,
        "drift {}",
        b.max_energy_drift_free
    );
}

#[test]
fn taper_and_stiffness_change_the_outcome() {
    let cfg = base_config();
    let base = simulate_whip(&cfg, 1).unwrap();
    let mut tapered = cfg.clone();
    tapered.taper_fraction = Dimensionless::new(0.3);
    let t = simulate_whip(&tapered, 1).unwrap();
    assert!((t.max_tip_speed.value() - base.max_tip_speed.value()).abs() > 1e-4);
    let mut stiff = cfg.clone();
    stiff.youngs_modulus = Pressure::new(BASE_WHIP_YOUNGS_MODULUS * 2.0);
    let s = simulate_whip(&stiff, 1).unwrap();
    assert!((s.max_tip_speed.value() - base.max_tip_speed.value()).abs() > 1e-4);
}
