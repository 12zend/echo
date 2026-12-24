//! Model tests for polymorph free energies and nucleation, the kinetic isotope effect and
//! optical rotation.
//!
//! Terms: PH-11-057, PH-11-058, PH-11-060

use std::f64::consts::PI;

use echo_chem::bonding::chirality::{
    Handedness, SODIUM_D_WAVELENGTH, biot_rotation, rotation_of, rotatory_dispersion,
    specific_rotation_from_legacy,
};
use echo_chem::bonding::isotope::{
    kinetic_ratio_partition, kinetic_ratio_simple, zero_point_energy, zpe_difference,
};
use echo_chem::bonding::polymorph::{
    critical_radius, crossed_polariser_transmission, crystal_moles, free_energy_difference,
    grow_crystal, nucleation_barrier, nucleus_free_energy, transition_temperature,
};
use echo_chem::bonding::{
    AVOGADRO, BOLTZMANN, LIGHT_SPEED, MolarConcentration, MolarEnergy, MolarEntropy, PLANCK,
    SurfaceTension,
};
use echo_core::units::{Density, Dimensionless, InverseLength, Length, Temperature, Time, Volume};

fn golden_max(f: impl Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = lo;
    let mut b = hi;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..120 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

#[test]
fn polymorph_free_energy_and_transition_temperature() {
    let dh = MolarEnergy::new(401.0);
    let ds = MolarEntropy::new(1.09);
    let t_star = transition_temperature(dh, ds).expect("t").value();
    assert!((t_star - 401.0 / 1.09).abs() / t_star < 1e-12);
    let g_star = free_energy_difference(dh, ds, Temperature::new(t_star))
        .expect("g")
        .value();
    assert!(g_star.abs() / 1000.0 < 1e-12);
    // Below the transition temperature polymorph A is stable (Delta G > 0 for B).
    let below = free_energy_difference(dh, ds, Temperature::new(300.0))
        .expect("g")
        .value();
    assert!(below > 0.0);
    let above = free_energy_difference(dh, ds, Temperature::new(400.0))
        .expect("g")
        .value();
    assert!(above < 0.0);
    assert!(transition_temperature(dh, MolarEntropy::new(0.0)).is_err());
}

#[test]
fn classical_nucleation_matches_numeric_maximum_and_limits() {
    let gamma = SurfaceTension::new(0.02);
    let v = Volume::new(6.13e-29);
    let t = Temperature::new(298.15);
    let s = Dimensionless::new(1.5);
    let r_star = critical_radius(gamma, v, t, s).expect("r").value();
    let r_num = golden_max(
        |r| {
            nucleus_free_energy(gamma, v, t, s, Length::new(r))
                .expect("g")
                .value()
        },
        0.01 * r_star,
        50.0 * r_star,
    );
    assert!((r_num - r_star).abs() / r_star < 1e-5);
    let barrier = nucleation_barrier(gamma, v, t, s).expect("b").value();
    let barrier_num = nucleus_free_energy(gamma, v, t, s, Length::new(r_num))
        .expect("g")
        .value();
    assert!((barrier_num - barrier).abs() / barrier < 1e-5);
    // Barrier diverges as S -> 1 and vanishes as S -> infinity.
    let near_one = nucleation_barrier(gamma, v, t, Dimensionless::new(1.0001))
        .expect("b")
        .value();
    assert!(near_one > 1e3 * barrier);
    let huge = nucleation_barrier(gamma, v, t, Dimensionless::new(1.0e6))
        .expect("b")
        .value();
    assert!(huge < 1e-3 * barrier, "huge = {huge:e}");
    assert!(critical_radius(gamma, v, t, Dimensionless::new(1.0)).is_err());
}

#[test]
fn crossed_polariser_retardation_and_growth_mass_balance() {
    let lambda = Length::new(550.0e-9);
    let half = crossed_polariser_transmission(
        Dimensionless::new(0.5),
        Length::new(lambda.value()),
        lambda,
    )
    .expect("t");
    assert!((half - (PI / 2.0).sin().powi(2)).abs() < 1e-12);
    let full = crossed_polariser_transmission(
        Dimensionless::new(1.0),
        Length::new(lambda.value()),
        lambda,
    )
    .expect("t");
    assert!(full.abs() < 1e-12);
    let zero = crossed_polariser_transmission(
        Dimensionless::new(0.0),
        Length::new(lambda.value()),
        lambda,
    )
    .expect("t");
    assert!(zero.abs() < 1e-12);

    let v = Volume::new(6.13e-29);
    let c0 = MolarConcentration::new(100.0);
    let cs = MolarConcentration::new(50.0);
    let vs = Volume::new(1.0e-6);
    let states = grow_crystal(
        c0,
        cs,
        vs,
        Length::new(0.0),
        v,
        1.0e-14,
        1000,
        Time::new(100.0),
    )
    .expect("growth");
    assert_eq!(states.len(), 1001);
    let total0 = c0.value() * vs.value();
    for state in &states {
        let total = state.concentration.value() * vs.value()
            + crystal_moles(state.radius, v).expect("moles");
        assert!(((total - total0) / total0).abs() < 1e-12);
    }
    let last = states.last().expect("state");
    assert!(last.radius.value() > 0.0);
    assert!(last.concentration.value() > cs.value());
}

fn harmonic_q(wavenumber_m: f64, temperature_k: f64) -> f64 {
    let u = PLANCK * LIGHT_SPEED * wavenumber_m / (BOLTZMANN * temperature_k);
    (0..400).map(|n| (-u * (n as f64 + 0.5)).exp()).sum()
}

#[test]
fn isotope_effect_matches_worked_example_and_partition_sum() {
    let nu_h = InverseLength::new(290_000.0);
    let nu_d = InverseLength::new(210_000.0);
    let t = Temperature::new(298.15);
    let dzpe = zpe_difference(nu_h, nu_d).expect("dzpe").value();
    let expected_dzpe = 0.5 * PLANCK * LIGHT_SPEED * AVOGADRO * (290_000.0 - 210_000.0);
    assert!((dzpe - expected_dzpe).abs() / expected_dzpe < 1e-12);
    let kj = dzpe / 1000.0;
    assert!((kj - 4.785).abs() < 0.01, "dZPE = {kj} kJ/mol");
    let zpe = zero_point_energy(nu_h).expect("zpe").value();
    assert!((zpe - 0.5 * PLANCK * LIGHT_SPEED * AVOGADRO * 290_000.0).abs() < 1e-20);

    let simple = kinetic_ratio_simple(nu_h, nu_d, t, Dimensionless::new(1.0))
        .expect("ratio")
        .value();
    assert!((simple - 6.891).abs() < 0.01, "simple = {simple}");
    let partition = kinetic_ratio_partition(nu_h, nu_d, t, Dimensionless::new(1.0))
        .expect("ratio")
        .value();
    let expected_partition = harmonic_q(210_000.0, 298.15) / harmonic_q(290_000.0, 298.15);
    assert!((partition - expected_partition).abs() / expected_partition < 1e-9);
    assert!((simple - partition).abs() / partition < 0.10);
    // Equal wavenumbers give exactly 1; zpe_scale = 0 removes the effect.
    let equal_h = InverseLength::new(250_000.0);
    let one = kinetic_ratio_simple(equal_h, equal_h, t, Dimensionless::new(1.0)).expect("1");
    assert_eq!(one.value(), 1.0);
    let off = kinetic_ratio_simple(nu_h, nu_d, t, Dimensionless::new(0.0)).expect("1");
    assert_eq!(off.value(), 1.0);
}

#[test]
fn chirality_biot_example_exact_symmetries_and_dispersion() {
    let sucrose = specific_rotation_from_legacy(66.5).expect("legacy");
    assert!((sucrose.value() - 0.011_606_439_525_762_291).abs() < 1e-18);
    let alpha = biot_rotation(sucrose, Length::new(0.1), Density::new(100.0))
        .expect("alpha")
        .value();
    let deg = alpha * 180.0 / PI;
    assert!((deg - 6.65).abs() < 1e-9, "alpha = {deg} deg");
    let d = rotation_of(
        sucrose,
        Length::new(0.1),
        Density::new(100.0),
        Handedness::Dextrorotatory,
    )
    .expect("d")
    .value();
    let l = rotation_of(
        sucrose,
        Length::new(0.1),
        Density::new(100.0),
        Handedness::Levorotatory,
    )
    .expect("l")
    .value();
    let r = rotation_of(
        sucrose,
        Length::new(0.1),
        Density::new(100.0),
        Handedness::Racemic,
    )
    .expect("r")
    .value();
    assert!((d + l).abs() < 1e-15);
    assert_eq!(r, 0.0);
    let doubled = biot_rotation(sucrose, Length::new(0.2), Density::new(200.0))
        .expect("2x")
        .value();
    assert!((doubled - 4.0 * alpha).abs() / (4.0 * alpha) < 1e-12);
    let same = rotatory_dispersion(
        sucrose,
        Length::new(SODIUM_D_WAVELENGTH),
        Length::new(SODIUM_D_WAVELENGTH),
    )
    .expect("disp");
    assert!((same.value() - sucrose.value()).abs() < 1e-18);
    let blue = rotatory_dispersion(
        sucrose,
        Length::new(0.5 * SODIUM_D_WAVELENGTH),
        Length::new(SODIUM_D_WAVELENGTH),
    )
    .expect("disp");
    assert!((blue.value() - 4.0 * sucrose.value()).abs() / (4.0 * sucrose.value()) < 1e-12);
}
