//! Bit-level regression of the enthalpy solver with constant materials. The hash of the final
//! temperatures and liquid fractions was recorded before `PhaseMaterial` gained the temperature
//! dependent property functions; any change to the constant-material path changes it.
//!
//! Terms: PH-06-002, PH-06-009, PH-06-018

mod common;

use common::material::material;
use echo_core::units::{Length, Temperature, Time};
use echo_thermo::enthalpy::{Boundary, EnthalpySolver, Mesh};

fn bit_hash(values: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Two-phase melting in 1-D with constant test properties, 100 cells, 600 steps.
fn constant_material_hash() -> (u64, u64) {
    let n = 100;
    let length = 0.2;
    let h = length / n as f64;
    let mut sides = [Boundary::Insulated; 6];
    sides[0] = Boundary::Temperature(Temperature::new(263.15));
    sides[1] = Boundary::Temperature(Temperature::new(293.15));
    let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
    let mat = material(1000.0, 2100.0, 4200.0, 2.2, 0.6, 273.15, 3.34e5);
    let initial = vec![Temperature::new(293.15); n];
    let mut solver = EnthalpySolver::new(mesh, &[mat], &vec![0; n], &initial).expect("valid");
    for _ in 0..600 {
        solver.step(Time::new(0.1)).expect("step converges");
    }
    let temps: Vec<f64> = solver.temperatures().iter().map(|t| t.value()).collect();
    let phi: Vec<f64> = solver.liquid_fraction().iter().map(|x| x.value()).collect();
    (bit_hash(&temps), bit_hash(&phi))
}

#[test]
fn constant_material_results_keep_their_bits() {
    let (ht, hp) = constant_material_hash();
    eprintln!("ENTHALPY HASH temperatures {ht:#018x} liquid_fraction {hp:#018x}");
    // Recorded before the PhaseMaterial extension (commit 3cd2d98 tree, echo-thermo unchanged).
    assert_eq!(ht, RECORDED_T, "temperature bits changed");
    assert_eq!(hp, RECORDED_PHI, "liquid fraction bits changed");
}

// Recorded on the tree at 3cd2d98, before the PhaseMaterial extension.
const RECORDED_T: u64 = 0x1766_a7e4_f8c9_bf44;
const RECORDED_PHI: u64 = 0xd2de_2b21_1ec0_cabc;
