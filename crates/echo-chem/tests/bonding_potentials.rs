//! Model tests for bonding potentials: Morse, Lennard-Jones, ionic, metallic, hydrogen bond,
//! molecular orbitals and solvation.
//!
//! Expected values are independent of the model code: analytical limits, numerical
//! derivatives, quadrature/field integrals, published constants and measured values
//! (marked unverified where the source text was not opened).
//!
//! Terms: PH-11-001, PH-11-002, PH-11-003, PH-11-004, PH-11-005, PH-11-006, PH-11-017

use std::f64::consts::{PI, TAU};

use echo_chem::bonding::hydrogen_bond::HydrogenBond;
use echo_chem::bonding::ionic::{RockSalt, madelung_nacl_evjen};
use echo_chem::bonding::lennard_jones::LennardJones;
use echo_chem::bonding::metal::{COPPER_COHESIVE_ENERGY, COPPER_LATTICE_CONSTANT, FccMetal};
use echo_chem::bonding::molecular_orbital::{
    BOHR_RADIUS, HARTREE_ENERGY, h2_plus_bonding_density, h2_plus_energies, huckel_ring_levels,
    huckel_total_pi_energy, hydrogen_1s_overlap,
};
use echo_chem::bonding::morse::MorseBond;
use echo_chem::bonding::solvation::{
    BornSolvation, SODIUM_HYDRATION_ENTHALPY, WATER_RELATIVE_PERMITTIVITY,
};
use echo_chem::bonding::{
    ATOMIC_MASS_UNIT, AVOGADRO, BOLTZMANN, ELEMENTARY_CHARGE, LIGHT_SPEED, VACUUM_PERMITTIVITY,
    molar_to_molecular, molecular_to_kj_per_mol,
};
use echo_core::units::{Dimensionless, Energy, InverseLength, Length, Mass};

fn golden_min(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..120 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = f(d);
        }
    }
    0.5 * (lo + hi)
}

fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(a + i as f64 * h);
    }
    s * h / 3.0
}

#[test]
fn morse_force_and_frequency_match_numerical_and_spectroscopic_values() {
    let mu = 0.5 * 1.007_825 * ATOMIC_MASS_UNIT;
    let depth = Energy::new(molar_to_molecular(436_000.0));
    let r_e = Length::new(7.41e-11);
    let nu = InverseLength::new(440_100.0);
    let bond = MorseBond::from_spectroscopy(depth, r_e, nu, Mass::new(mu)).expect("inputs");
    assert!(bond.potential(r_e).expect("r").value().abs() < 1e-30);
    let far = bond.potential(Length::new(50.0 * r_e.value())).expect("r");
    assert!((far.value() - depth.value()).abs() / depth.value() < 1e-12);
    // Force from central difference of the potential.
    let r = 0.9 * r_e.value();
    let h = 1e-15;
    let dudr = (bond.potential(Length::new(r + h)).expect("r").value()
        - bond.potential(Length::new(r - h)).expect("r").value())
        / (2.0 * h);
    let f = bond.force(Length::new(r)).expect("r").value();
    assert!((f + dudr).abs() / (depth.value() / r_e.value()) < 1e-6);
    // Harmonic frequency equals the input wavenumber.
    let omega = bond.angular_frequency(Mass::new(mu)).expect("mu").value();
    let expected = TAU * LIGHT_SPEED * nu.value();
    assert!((omega - expected).abs() / expected < 1e-12);
}

#[test]
fn lennard_jones_minimum_depth_and_force() {
    let epsilon = Energy::new(120.0 * BOLTZMANN);
    let sigma = Length::new(3.4e-10);
    let lj = LennardJones::new(epsilon, sigma).expect("inputs");
    let r_min = golden_min(
        |r| lj.potential(Length::new(r)).expect("r").value(),
        0.95 * sigma.value(),
        1.4 * sigma.value(),
    );
    let expected = sigma.value() * 2.0_f64.powf(1.0 / 6.0);
    assert!((r_min - expected).abs() / expected < 1e-5);
    let u_min = lj.potential(Length::new(r_min)).expect("r").value();
    assert!((u_min + epsilon.value()).abs() / epsilon.value() < 1e-6);
    // Zero crossing at sigma.
    assert!(lj.potential(sigma).expect("r").value().abs() < 1e-30);
    // Force is minus the derivative of the potential.
    let r = 1.1 * sigma.value();
    let h = 1e-16;
    let dudr = (lj.potential(Length::new(r + h)).expect("r").value()
        - lj.potential(Length::new(r - h)).expect("r").value())
        / (2.0 * h);
    let f = lj.force(Length::new(r)).expect("r").value();
    assert!((f + dudr).abs() / (epsilon.value() / sigma.value()) < 1e-6);
}

#[test]
fn ionic_madelung_and_lattice_energy_match_literature_and_measurement() {
    let m = madelung_nacl_evjen(24).expect("index");
    assert!((m - 1.747_564_594_633).abs() / 1.747_564_594_633 < 1e-5);
    let crystal = RockSalt::nacl(Length::new(2.82e-10), 8.0).expect("inputs");
    let u = crystal.lattice_energy().expect("energy").value() / 1000.0;
    // Measured NaCl lattice energy about -770 kJ/mol (card PH-11-001; unverified).
    assert!((u + 770.0).abs() / 770.0 < 0.05, "U = {u} kJ/mol");
    // Card example: one unlike nearest-neighbour pair at 0.282 nm is about -493 kJ/mol.
    let pair = crystal
        .pair_coulomb_energy(Length::new(2.82e-10))
        .expect("pair")
        .value()
        / 1000.0;
    assert!((pair + 492.68).abs() / 492.68 < 1e-3, "pair = {pair}");
    // Numeric minimum of the Born-Lande potential is at r0.
    let r_min = golden_min(
        |r| crystal.potential(Length::new(r)).expect("r").value(),
        2.4e-10,
        3.2e-10,
    );
    assert!((r_min - 2.82e-10).abs() / 2.82e-10 < 1e-4);
}

#[test]
fn metallic_copper_reproduces_measured_lattice_and_cohesion() {
    let metal = FccMetal::copper(Length::new(2.556e-10), Dimensionless::new(1.0)).expect("inputs");
    let a_min = golden_min(
        |a| metal.energy_per_atom(Length::new(a)).expect("a").value(),
        3.3e-10,
        4.2e-10,
    );
    assert!(
        (a_min - COPPER_LATTICE_CONSTANT).abs() / COPPER_LATTICE_CONSTANT < 0.005,
        "a_min = {a_min:e}"
    );
    let e = metal.energy_per_atom(Length::new(a_min)).expect("a");
    let cohesive = molecular_to_kj_per_mol(-e.value());
    let measured = COPPER_COHESIVE_ENERGY / 1000.0;
    assert!(
        (cohesive - measured).abs() / measured < 0.03,
        "cohesive = {cohesive} kJ/mol"
    );
    // The energy scale multiplies the cohesive curve linearly.
    let doubled =
        FccMetal::copper(Length::new(2.556e-10), Dimensionless::new(2.0)).expect("inputs");
    let e2 = doubled.energy_per_atom(Length::new(a_min)).expect("a");
    assert!((e2.value() - 2.0 * e.value()).abs() / (2.0 * e.value().abs()) < 1e-12);
}

#[test]
fn hydrogen_bond_is_directional_with_the_declared_depth() {
    let depth = Energy::new(molar_to_molecular(20_000.0));
    let r_e = Length::new(2.8e-10);
    let bond = HydrogenBond::from_spectroscopy(
        depth,
        r_e,
        InverseLength::new(15_000.0),
        Mass::new(9.0075 * ATOMIC_MASS_UNIT),
    )
    .expect("inputs");
    let u_linear = bond
        .potential(r_e, Dimensionless::new(0.0))
        .expect("r")
        .value();
    assert!((u_linear + depth.value()).abs() / depth.value() < 1e-12);
    let u_90 = bond
        .potential(r_e, Dimensionless::new(PI / 2.0))
        .expect("r")
        .value();
    assert!(u_90.abs() < 1e-25);
    // Angular factor at 60 degrees is cos^2(60) = 0.25.
    let u_60 = bond
        .potential(r_e, Dimensionless::new(PI / 3.0))
        .expect("r")
        .value();
    assert!((u_60 / depth.value() + 0.25).abs() < 1e-12);
    // Force matches minus the radial derivative of the potential.
    let r = 0.9 * r_e.value();
    let h = 1e-15;
    let dudr = (bond
        .potential(Length::new(r + h), Dimensionless::new(0.0))
        .expect("r")
        .value()
        - bond
            .potential(Length::new(r - h), Dimensionless::new(0.0))
            .expect("r")
            .value())
        / (2.0 * h);
    let f = bond
        .radial_force(Length::new(r), Dimensionless::new(0.0))
        .expect("r")
        .value();
    assert!((f + dudr).abs() / (depth.value() / r_e.value()) < 1e-6);
}

fn overlap_quadrature(separation_m: f64) -> f64 {
    let rho = separation_m / BOHR_RADIUS;
    let integrand = |t: f64| {
        let one_minus_t = 1.0 - t;
        if one_minus_t <= 0.0 {
            return 0.0;
        }
        let mu = 1.0 + t / one_minus_t;
        let dmu_dt = 1.0 / (one_minus_t * one_minus_t);
        (rho.powi(3) / 4.0) * (-rho * mu).exp() * (2.0 * mu * mu - 2.0 / 3.0) * dmu_dt
    };
    simpson(integrand, 0.0, 1.0, 4000)
}

#[test]
fn molecular_orbitals_match_quadrature_limits_and_trace_invariants() {
    let r = Length::new(2.0 * BOHR_RADIUS);
    let s = hydrogen_1s_overlap(r).expect("r").value();
    assert!((s - overlap_quadrature(r.value())).abs() < 1e-8);
    // H2+ at large separation approaches one hydrogen atom plus a proton.
    let far = Length::new(2000.0 * BOHR_RADIUS);
    let (eg, eu) = h2_plus_energies(far).expect("r");
    let expected = -0.5 * HARTREE_ENERGY;
    assert!((eg.value() - expected).abs() / HARTREE_ENERGY < 1e-4);
    assert!((eu.value() - expected).abs() / HARTREE_ENERGY < 1e-4);
    // Bonding is always below antibonding.
    let (eg2, eu2) = h2_plus_energies(Length::new(2.5 * BOHR_RADIUS)).expect("r");
    assert!(eg2.value() < eu2.value());
    // The bonding orbital density is positive and finite away from the nuclei.
    let rho = h2_plus_bonding_density(r, Length::new(0.0), Length::new(0.0), Length::new(0.0))
        .expect("density");
    assert!(rho.is_finite() && rho > 0.0);

    // Hückel benzene: trace of H is zero, trace H² = 2n β², total π energy = -8 β.
    let beta = Energy::new(1.0e-18);
    let levels = huckel_ring_levels(6, beta).expect("ring");
    assert_eq!(levels.len(), 6);
    let sum: f64 = levels.iter().map(|e| e.value()).sum();
    assert!(sum.abs() < 1e-6 * beta.value());
    let sum_sq: f64 = levels.iter().map(|e| e.value() * e.value()).sum();
    let expected_sq = 2.0 * 6.0 * beta.value() * beta.value();
    assert!((sum_sq - expected_sq).abs() / expected_sq < 1e-12);
    let total = huckel_total_pi_energy(6, 6, beta).expect("pi");
    assert!((total.value() + 8.0 * beta.value()).abs() / (8.0 * beta.value()) < 1e-12);
    assert!(huckel_ring_levels(0, beta).is_err());
    assert!(huckel_total_pi_energy(6, 7, beta).is_err());
}

fn born_field_energy(radius_m: f64, epsilon_r: f64) -> f64 {
    let prefactor = ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
        / (8.0 * PI * VACUUM_PERMITTIVITY * epsilon_r * radius_m);
    let integral = simpson(|u| (-u).exp(), 0.0, 40.0, 2000);
    prefactor * integral * AVOGADRO
}

#[test]
fn born_solvation_matches_field_energy_and_table_values() {
    let a = Length::new(2.0e-10);
    let eps = Dimensionless::new(WATER_RELATIVE_PERMITTIVITY);
    let model = BornSolvation::new(Dimensionless::new(1.0), a, eps).expect("inputs");
    let g = model.solvation_energy().expect("g");
    let expected = born_field_energy(a.value(), eps.value()) - born_field_energy(a.value(), 1.0);
    assert!((g.value() - expected).abs() / expected.abs() < 1e-6);
    // Card example: about -343 kJ/mol for a = 0.2 nm.
    let kj = g.value() / 1000.0;
    assert!((kj + 342.9).abs() < 0.5, "g = {kj} kJ/mol");
    // epsilon -> infinity limit: -N_A e^2 / (8 pi eps0 a).
    let high =
        BornSolvation::new(Dimensionless::new(1.0), a, Dimensionless::new(1.0e12)).expect("inputs");
    let limit = -AVOGADRO * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
        / (8.0 * PI * VACUUM_PERMITTIVITY * a.value());
    assert!((high.solvation_energy().expect("g").value() - limit).abs() / limit.abs() < 1e-9);
    // Measured Na+ hydration enthalpy -405 kJ/mol (Marcus 1993; unverified): Born is ~85%.
    let measured = SODIUM_HYDRATION_ENTHALPY / 1000.0;
    assert!((kj - measured).abs() / measured.abs() < 0.20);
    // Scaling: charge number squared and inverse radius.
    let z2 = BornSolvation::new(Dimensionless::new(2.0), a, eps).expect("inputs");
    assert!(
        (z2.solvation_energy().expect("g").value() - 4.0 * g.value()).abs()
            / (4.0 * g.value().abs())
            < 1e-12
    );
    let big = BornSolvation::new(Dimensionless::new(1.0), Length::new(2.0 * a.value()), eps)
        .expect("inputs");
    assert!(
        (big.solvation_energy().expect("g").value() - 0.5 * g.value()).abs()
            / (0.5 * g.value().abs())
            < 1e-12
    );
    assert!(BornSolvation::new(Dimensionless::new(1.0), Length::new(0.0), eps).is_err());
}
