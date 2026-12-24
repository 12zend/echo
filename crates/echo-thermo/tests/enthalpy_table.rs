//! Tabulated temperature-dependent properties of the enthalpy method.
//!
//! Checks:
//! - A material whose table is exactly the constant-property law (linear h(T), constant k) gives
//!   the same melting history as the constant material. This is an independent check of the
//!   table path, since the two code paths are written differently.
//! - The water table at 1 atm: the latent heat from the table difference h_l(T_m) − h_s(T_m)
//!   against the IAPWS latent heat of fusion, and the interpolation error of the table against the
//!   direct formulations (reported).
//! - Energy balance of a melting run with the water table: the change of stored energy equals the
//!   energy supplied through the boundaries.
//!
//! Terms: PH-06-002, PH-06-008, PH-06-009, PH-06-018

mod common;

use common::material::material;
use echo_core::units::{Density, Length, Pressure, Temperature, Time};
use echo_thermo::enthalpy::water::{water_table, water_table_error};
use echo_thermo::enthalpy::{
    Boundary, ConstantMaterial, EnthalpySolver, Mesh, PhaseMaterial, PropertyTable, SpecificEnergy,
    SpecificHeat, ThermalConductivity,
};
use echo_thermo::water::phase;

// Test constants (not physical defaults), as in enthalpy_stefan.rs.
const RHO: f64 = 1000.0;
const CP_S: f64 = 2100.0;
const CP_L: f64 = 4200.0;
const K_S: f64 = 2.2;
const K_L: f64 = 0.6;
const T_M: f64 = 273.15;
const LATENT: f64 = 3.34e5;

/// The same constant properties as [`ConstantMaterial`], also given as a table that is exactly
/// linear: h_s = c_s T, h_l = c_s T_m + L + c_l (T − T_m), constant conductivities.
#[derive(Clone)]
struct Tabulated(ConstantMaterial);

impl PhaseMaterial for Tabulated {
    fn density(&self) -> Density {
        self.0.density()
    }
    fn specific_heat_solid(&self) -> SpecificHeat {
        self.0.specific_heat_solid()
    }
    fn specific_heat_liquid(&self) -> SpecificHeat {
        self.0.specific_heat_liquid()
    }
    fn conductivity_solid(&self) -> ThermalConductivity {
        self.0.conductivity_solid()
    }
    fn conductivity_liquid(&self) -> ThermalConductivity {
        self.0.conductivity_liquid()
    }
    fn melting_temperature(&self) -> Temperature {
        self.0.melting_temperature()
    }
    fn latent_heat(&self) -> SpecificEnergy {
        self.0.latent_heat()
    }
    fn property_table(&self) -> Option<PropertyTable> {
        let temps: Vec<f64> = (0..=400).map(|i| 200.0 + i as f64 * 0.5).collect();
        let cs = CP_S;
        let cl = CP_L;
        let hs: Vec<f64> = temps.iter().map(|&t| cs * t).collect();
        let hl: Vec<f64> = temps
            .iter()
            .map(|&t| cs * T_M + LATENT + cl * (t - T_M))
            .collect();
        let ks = vec![K_S; temps.len()];
        let kl = vec![K_L; temps.len()];
        PropertyTable::new(temps, hs, hl, ks, kl).ok()
    }
}

/// Melting history of a 1-D slab: left wall 263.15 K, right wall 293.15 K, initially liquid at
/// 293.15 K. Returns the temperatures after `steps` steps of `dt`.
fn melt_temperatures<M: PhaseMaterial>(mat: M, n: usize, steps: usize, dt: f64) -> Vec<f64> {
    let length = 0.2;
    let h = length / n as f64;
    let mut sides = [Boundary::Insulated; 6];
    sides[0] = Boundary::Temperature(Temperature::new(263.15));
    sides[1] = Boundary::Temperature(Temperature::new(293.15));
    let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
    let initial = vec![Temperature::new(293.15); n];
    let mut solver = EnthalpySolver::new(mesh, &[mat], &vec![0; n], &initial).expect("valid");
    for _ in 0..steps {
        solver.step(Time::new(dt)).expect("step converges");
    }
    solver.temperatures().iter().map(|t| t.value()).collect()
}

#[test]
fn linear_table_reproduces_the_constant_material() {
    let base = material(RHO, CP_S, CP_L, K_S, K_L, T_M, LATENT);
    let constant = melt_temperatures(base, 100, 600, 0.1);
    let tabled = melt_temperatures(Tabulated(base), 100, 600, 0.1);
    let max_diff = constant
        .iter()
        .zip(&tabled)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("linear table vs constant: max |ΔT| = {max_diff:.3e} K");
    assert!(
        max_diff < 1e-8,
        "table path differs from constant path by {max_diff} K"
    );
}

#[test]
fn water_table_latent_heat_and_interpolation_error() {
    let p = Pressure::new(101_325.0);
    let table = water_table(p, 255.0, 295.0, 400).expect("water table");
    let t_melt = phase::melting_temperature(p)
        .expect("melting point")
        .value();
    let latent_table = table.h_liquid(t_melt) - table.h_solid(t_melt);
    let latent_iapws = phase::latent_heat_of_fusion(p)
        .expect("latent heat")
        .value();
    let err = water_table_error(&table, p, 4).expect("error");
    eprintln!(
        "water table 1 atm: T_m = {t_melt:.4} K; latent (table) {latent_table:.2} J/kg, latent (IAPWS) {latent_iapws:.2} J/kg, rel {:.2e}",
        (latent_table - latent_iapws).abs() / latent_iapws
    );
    eprintln!(
        "water table interpolation error (0.5 K nodes): max |Δh_s| {:.3e} J/kg, max |Δh_l| {:.3e} J/kg, max |Δk_s| {:.3e} W/(m K), max |Δk_l| {:.3e} W/(m K)",
        err[0], err[1], err[2], err[3]
    );
    assert!(
        (latent_table - latent_iapws).abs() / latent_iapws < 1e-3,
        "latent heat from the table differs from IAPWS"
    );
    // The enthalpy interpolation error relative to the latent heat must be small enough for the
    // melting plateau to be placed to 1e-3 of L.
    assert!(
        err[0].max(err[1]) / latent_iapws < 1e-3,
        "enthalpy interpolation {err:?}"
    );
}

#[test]
fn water_table_melting_balances_the_energy() {
    let p = Pressure::new(101_325.0);
    let table = water_table(p, 255.0, 295.0, 400).expect("water table");
    // Ice-water material: the densities and specific heats are placeholders (the table is used).
    let mat = WaterMaterial {
        table: table.clone(),
    };
    let n = 60;
    let length = 0.02;
    let h = length / n as f64;
    let mut sides = [Boundary::Insulated; 6];
    sides[0] = Boundary::Temperature(Temperature::new(278.15));
    let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
    let initial = vec![Temperature::new(263.15); n];
    let mut solver = EnthalpySolver::new(mesh, &[mat], &vec![0; n], &initial).expect("valid");
    let mut max_frac = 0.0_f64;
    for _ in 0..400 {
        solver.step(Time::new(0.05)).expect("step converges");
        let frac = solver
            .liquid_fraction()
            .iter()
            .map(|x| x.value())
            .fold(0.0, f64::max);
        max_frac = max_frac.max(frac);
    }
    let stored = solver.stored_energy_change().value();
    let supplied = solver.supplied_energy().value();
    let rel = (stored - supplied).abs() / supplied.abs().max(1e-300);
    eprintln!(
        "water melting: stored change {stored:.6e} J/m², supplied {supplied:.6e} J/m², rel {rel:.3e}, max liquid fraction {max_frac:.3}"
    );
    assert!(max_frac > 0.0, "the melting front should reach the domain");
    assert!(rel < 1e-10, "energy balance residual {rel}");
}

/// Water as a material with the table, and placeholder constants for the unused fields.
struct WaterMaterial {
    table: PropertyTable,
}

impl PhaseMaterial for WaterMaterial {
    fn density(&self) -> Density {
        Density::new(RHO)
    }
    fn specific_heat_solid(&self) -> SpecificHeat {
        SpecificHeat::new(1.0)
    }
    fn specific_heat_liquid(&self) -> SpecificHeat {
        SpecificHeat::new(1.0)
    }
    fn conductivity_solid(&self) -> ThermalConductivity {
        ThermalConductivity::new(1.0)
    }
    fn conductivity_liquid(&self) -> ThermalConductivity {
        ThermalConductivity::new(1.0)
    }
    fn melting_temperature(&self) -> Temperature {
        Temperature::new(
            phase::melting_temperature(Pressure::new(101_325.0))
                .expect("Tm")
                .value(),
        )
    }
    fn latent_heat(&self) -> SpecificEnergy {
        SpecificEnergy::new(0.0)
    }
    fn property_table(&self) -> Option<PropertyTable> {
        Some(self.table.clone())
    }
}
