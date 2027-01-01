//! Low-Mach variable-density thermal-fluid and reactive diffusion-flame solver on a MAC grid.
//!
//! Solves the coupled Low-Mach number equations at uniform thermodynamic background pressure
//! `p_0`:
//!
//! - Ideal-gas equation of state: `rho(T) = rho_inf * T_inf / T`
//! - Energy transport (non-conservative advective form, exact for constant `T`):
//!   `dT/dt + u . grad(T) = (1 / (rho * c_p)) * (div(k(T) grad(T)) + q_comb - q_rad)`
//! - Low-Mach velocity divergence constraint:
//!   `div(u) = (1 / (rho_inf * c_p * T_inf)) * (div(k(T) grad(T)) + q_comb - q_rad)`
//! - Variable-density momentum with buoyancy and Sutherland/constant viscosity:
//!   `du/dt + (u . grad)u = -(1 / rho) grad(p') + (1 / rho) div(mu(T) grad(u)) + g (rho_inf - rho) / rho * e_y`
//! - Species transport (`Y_F`, `Y_O`) with one-step finite-rate Arrhenius combustion
//!   (conserving Shvab-Zel'dovich mixture fraction `Z` and total enthalpy `c_p T + dH_c Y_F`),
//!   two-equation soot model (`f_v`, `N`), and optically-thin radiative cooling.
//! - Open outflow/entrainment boundaries impose zero gauge pressure (`delta p = 0`) at the
//!   boundary face (half-cell distance), allowing net thermal expansion `integral(S_div dV) > 0`
//!   to leave the domain cleanly while maintaining exact discrete divergence.
//! - Optical bridge: Gladstone-Dale refractive index `n = 1 + K_GD rho`, schlieren gradient
//!   `grad(n)`, soot Rayleigh absorption + Planck thermal emission, CH* (431 nm) / C2* (516 nm)
//!   chemiluminescence bands, and orthographic spectral radiative transfer rendering to linear sRGB.
//!
//! References:
//! - Dry air standard properties: ISO 2533 / White, *Viscous Fluid Flow*, 3rd ed. (2006)
//!   (unverified text).
//! - Prandtl and Schmidt numbers: Bird, Stewart & Lightfoot, *Transport Phenomena* (unverified
//!   text).
//! - Standard gravity: 3rd CGPM (1901), exact definition `9.80665 m s^-2`.
//! - Gladstone-Dale constant for air: Merzkirch, *Flow Visualization*, 2nd ed. (1987)
//!   (unverified text).
//! - Methane stoichiometry and molar mass: reused from `echo_chem::combustion::diffusion::mixture`
//!   (IUPAC standard atomic weights; unverified text).
//! - Methane LHV (`802.3 kJ/mol`, H2O as vapour -> `50.009 MJ/kg`): NIST Chemistry WebBook
//!   standard enthalpy of combustion (unverified text).
//! - One-step methane-air activation energy (`30.0 kcal/mol` -> `T_a = 15_098 K`):
//!   Westbrook & Dryer, *Combust. Sci. Technol.* 27:31-43 (1981) (unverified text).
//! - Soot Planck-mean radiation constant (`1226 m^-1 K^-1`): Hubbard & Tien (1978) / Modest,
//!   *Radiative Heat Transfer* (2013) (unverified text).
//! - Soot optical model, Planck radiation, exact RTE marching, and CIE 1931 -> linear sRGB
//!   conversion are reused directly from `echo_chem::combustion::diffusion`.
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003, PH-12-004, PH-12-008, PH-12-009, PH-12-010

use echo_chem::combustion::diffusion::emission::{
    Band, EQUAL_ENERGY_Y, flame_segment, xyz_to_linear_srgb,
};
use echo_chem::combustion::diffusion::mixture::{METHANE, MOLAR_MASS_CH4};
use echo_chem::combustion::diffusion::radiation::{PathSegment, STEFAN_BOLTZMANN, march};
use echo_core::spectral::cie1931_2deg;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Length, Pressure, SpectralRadiance, Temperature, Time,
    Velocity,
};
use rayon::prelude::*;

use super::energy::Wall;
use crate::incompressible::cg::pcg;
use crate::incompressible::{FluidError, Grid};

/// Methane lower heating value (H2O as vapour): `802.3 kJ mol^-1 / 0.016043 kg mol^-1`
/// = `50.009 MJ kg^-1` (NIST Chemistry WebBook, unverified text).
const METHANE_LHV_J_PER_KG: f64 = 802.3e3 / MOLAR_MASS_CH4;
/// Methane-air single-step global activation temperature `E_a / R` for `E_a = 30.0 kcal/mol`
/// (Westbrook & Dryer 1981, *Combust. Sci. Technol.* 27:31-43, unverified text).
const METHANE_ACTIVATION_TEMP_K: f64 = 15_098.0;
/// Soot Planck-mean radiation constant `C_soot` (m^-1 K^-1) in `kappa_{P,soot} = C_soot f_v T`
/// (Hubbard & Tien 1978 / Modest 2013, unverified text).
const SOOT_PLANCK_MEAN_COEFF: f64 = 1226.0;
/// Minimum cell count before parallelizing element-wise loops.
const PAR_MIN: usize = 1 << 13;

/// Dynamic viscosity model for the gas phase.
///
/// Terms: PH-05-029
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ViscosityModel {
    /// Constant dynamic viscosity `mu` (Pa s).
    Constant(f64),
    /// Sutherland's law `mu(T) = mu_ref (T/T_ref)^(3/2) (T_ref + S) / (T + S)`.
    Sutherland {
        /// Reference dynamic viscosity (Pa s).
        mu_ref: f64,
        /// Reference temperature (K).
        t_ref: f64,
        /// Sutherland temperature `S` (K).
        s_temp: f64,
    },
}

impl ViscosityModel {
    /// Evaluates dynamic viscosity (Pa s) at temperature `t_k` (K).
    #[inline]
    #[must_use]
    pub fn evaluate(&self, t_k: f64) -> f64 {
        let t = t_k.max(1.0);
        match *self {
            Self::Constant(mu) => mu,
            Self::Sutherland {
                mu_ref,
                t_ref,
                s_temp,
            } => mu_ref * (t / t_ref).powf(1.5) * (t_ref + s_temp) / (t + s_temp),
        }
    }
}

/// Thermodynamic and transport properties of the background gas.
///
/// Terms: PH-05-029, PH-06-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GasProperties {
    /// Background thermodynamic pressure `p_0` (Pa).
    pub p0: Pressure,
    /// Ambient temperature `T_inf` (K).
    pub t_inf: Temperature,
    /// Ambient density `rho_inf` (kg m^-3).
    pub rho_inf: Density,
    /// Constant-pressure specific heat `c_p` (J kg^-1 K^-1).
    pub cp: f64,
    /// Prandtl number `Pr = mu c_p / k`.
    pub prandtl: f64,
    /// Schmidt number `Sc = mu / (rho D)`.
    pub schmidt: f64,
    /// Dynamic viscosity law.
    pub viscosity: ViscosityModel,
    /// Downward gravitational acceleration magnitude `g` (m s^-2, acts along `-y`).
    pub gravity: Acceleration,
    /// Gladstone-Dale constant `K_GD` (m^3 kg^-1) for `n = 1 + K_GD rho`.
    pub gladstone_dale: f64,
}

impl GasProperties {
    /// Dry air at 101 325 Pa and 300 K.
    ///
    /// Sources (unverified text unless noted):
    /// - `p0`, `t_inf`, `rho_inf`: ideal gas at sea-level pressure, ISO 2533 / dry air `R_air = 287.05 J/(kg K)`.
    /// - `cp = 1005 J/(kg K)`, `prandtl = 0.71`: White, *Viscous Fluid Flow*, 3rd ed. (2006).
    /// - `schmidt = 0.70`: Bird, Stewart & Lightfoot, *Transport Phenomena* (CH4-air / O2-air order).
    /// - Sutherland constants (`mu_ref = 1.716e-5 Pa s`, `t_ref = 273.15 K`, `S = 110.4 K`): White (2006).
    /// - `gravity = 9.80665 m/s^2`: 3rd CGPM (1901), exact by definition.
    /// - `gladstone_dale = 2.26e-4 m^3/kg`: Merzkirch, *Flow Visualization*, 2nd ed. (1987).
    ///
    /// Terms: PH-05-029
    #[must_use]
    pub fn dry_air() -> Self {
        Self {
            p0: Pressure::new(101_325.0),
            t_inf: Temperature::new(300.0),
            rho_inf: Density::new(1.176_8),
            cp: 1005.0,
            prandtl: 0.71,
            schmidt: 0.70,
            viscosity: ViscosityModel::Sutherland {
                mu_ref: 1.716e-5,
                t_ref: 273.15,
                s_temp: 110.4,
            },
            gravity: Acceleration::new(9.806_65),
            gladstone_dale: 2.26e-4,
        }
    }

    /// Ideal-gas density `rho(T) = rho_inf * T_inf / T` at background pressure `p_0`.
    #[inline]
    #[must_use]
    pub fn density_at(&self, t_k: f64) -> f64 {
        let t = t_k.max(1.0);
        self.rho_inf.value() * self.t_inf.value() / t
    }

    /// Thermal conductivity `k(T) = mu(T) c_p / Pr` (W m^-1 K^-1).
    #[inline]
    #[must_use]
    pub fn thermal_conductivity(&self, t_k: f64) -> f64 {
        self.viscosity.evaluate(t_k) * self.cp / self.prandtl
    }

    /// Mass diffusivity factor `rho D(T) = mu(T) / Sc` (kg m^-1 s^-1).
    #[inline]
    #[must_use]
    pub fn mass_diffusivity_rho(&self, t_k: f64) -> f64 {
        self.viscosity.evaluate(t_k) / self.schmidt
    }
}

/// Parameters of the phenomenological two-equation soot model (`f_v`, `N`).
///
/// Mirrors `echo_chem::combustion::diffusion::soot::SootRates`: no uncalibrated default is
/// provided because kinetic pre-exponentials are fuel- and burner-specific inputs supplied by
/// the caller.
///
/// Terms: PH-12-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SootParams {
    /// Nucleation volume-fraction rate pre-exponential (s^-1).
    pub nuc_volume_rate: f64,
    /// Nucleation number-density rate pre-exponential (m^-3 s^-1).
    pub nuc_number_rate: f64,
    /// Activation temperature for nucleation (K).
    pub t_act_nuc: f64,
    /// Surface growth rate coefficient (s^-1).
    pub growth_rate: f64,
    /// Activation temperature for surface growth (K).
    pub t_act_growth: f64,
    /// Oxidation rate coefficient (s^-1).
    pub oxidation_rate: f64,
    /// Activation temperature for oxidation (K).
    pub t_act_ox: f64,
    /// Coagulation kernel `K` (m^3 s^-1).
    pub coagulation: f64,
}

/// Chemiluminescence emission band scaled by the local fuel consumption rate `omega_F`.
///
/// Maps to `echo_chem::combustion::diffusion::emission::Band` with volumetric integrated
/// strength `S = omega_F * yield_per_burn_rate` (W m^-3 sr^-1). No uncalibrated default yield
/// is provided; callers supply bands explicitly (e.g. CH* at 431 nm, C2* at 516 nm).
///
/// Terms: PH-12-010
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChemilumBand {
    /// Band centre wavelength (m).
    pub centre: Length,
    /// Gaussian standard deviation of the band line shape (m).
    pub sigma: Length,
    /// Volumetric radiance yield per unit fuel consumption rate (W sr^-1 per kg s^-1).
    pub yield_per_burn_rate: f64,
}

/// One-step global combustion, radiation, and soot parameters.
///
/// Terms: PH-12-004, PH-12-008, PH-12-009, PH-12-010
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombustionParams {
    /// Stoichiometric O2-to-fuel mass ratio `s`.
    pub stoich_o2_per_fuel: f64,
    /// Ambient oxidizer (O2) mass fraction `Y_{O,inf}`.
    pub y_ox_ambient: f64,
    /// Lower heating value / heat of combustion `dH_c` (J kg^-1 fuel).
    pub heat_of_combustion: f64,
    /// Arrhenius pre-exponential factor `A` (m^3 kg^-1 s^-1).
    pub arrhenius_a: f64,
    /// Activation temperature `T_a = E_a / R_u` (K).
    pub activation_temp_k: f64,
    /// Planck-mean gas absorption coefficient `kappa_{P,gas}` (m^-1).
    pub gas_absorption: f64,
    /// Soot Planck-mean radiation constant `C_soot` (m^-1 K^-1) in `kappa_{P,soot} = C_soot f_v T`.
    pub soot_rad_coeff: f64,
    /// Optional soot formation/oxidation model (explicitly supplied by caller).
    pub soot: Option<SootParams>,
}

impl CombustionParams {
    /// Methane-air single-step stoichiometry and thermochemistry using real physical values.
    ///
    /// - `stoich_o2_per_fuel` and `y_ox_ambient` are derived from
    ///   `echo_chem::combustion::diffusion::mixture::METHANE` (CH4 + 2 O2 -> CO2 + 2 H2O).
    /// - `heat_of_combustion = 802.3e3 / MOLAR_MASS_CH4` (`50.009 MJ/kg`, standard LHV of CH4(g)
    ///   with H2O as vapour; NIST Chemistry WebBook, unverified text).
    ///   Note: with constant ambient `c_p = 1005 J kg^-1 K^-1` (omitting high-temperature `c_p(T)`
    ///   growth and product dissociation), the constant-`c_p` stoichiometric adiabatic flame
    ///   temperature exceeds the real ~2226 K value. Adjust `GasProperties::cp` if a flame-mean
    ///   specific heat is desired rather than distorting `heat_of_combustion`.
    /// - `activation_temp_k = 15_098.0 K` (`E_a = 30.0 kcal/mol`, Westbrook & Dryer 1981,
    ///   *Combust. Sci. Technol.* 27:31-43, unverified text).
    /// - `soot_rad_coeff = 1226.0 m^-1 K^-1` (Hubbard & Tien 1978 / Modest 2013, unverified text).
    /// - `arrhenius_a` is passed explicitly because the bilinear pre-exponential for a simplified
    ///   mass-fraction rate law (`A * rho * Y_F * Y_O`) is not a universal constant.
    /// - `gas_absorption` defaults to `0.0` and `soot` defaults to `None`; callers enable
    ///   calibrated gas radiation or soot kinetics explicitly.
    ///
    /// Terms: PH-12-004, PH-12-008, PH-12-009
    #[must_use]
    pub fn methane_air(arrhenius_a: f64) -> Self {
        Self {
            stoich_o2_per_fuel: METHANE.oxygen_per_fuel_mass(),
            y_ox_ambient: METHANE.air_oxygen_mass_fraction(),
            heat_of_combustion: METHANE_LHV_J_PER_KG,
            arrhenius_a,
            activation_temp_k: METHANE_ACTIVATION_TEMP_K,
            gas_absorption: 0.0,
            soot_rad_coeff: SOOT_PLANCK_MEAN_COEFF,
            soot: None,
        }
    }

    /// Inert (non-reacting, non-radiating) gas preset for pure variable-density convection.
    #[must_use]
    pub fn inert() -> Self {
        Self {
            stoich_o2_per_fuel: METHANE.oxygen_per_fuel_mass(),
            y_ox_ambient: METHANE.air_oxygen_mass_fraction(),
            heat_of_combustion: 0.0,
            arrhenius_a: 0.0,
            activation_temp_k: 0.0,
            gas_absorption: 0.0,
            soot_rad_coeff: 0.0,
            soot: None,
        }
    }

    /// Stoichiometric mixture fraction `Z_st = Y_{O,inf} / (s + Y_{O,inf})`.
    #[inline]
    #[must_use]
    pub fn z_stoich(&self) -> f64 {
        self.y_ox_ambient / (self.stoich_o2_per_fuel + self.y_ox_ambient)
    }
}

/// Boundary condition on one non-periodic face of the domain.
///
/// Terms: PH-05-027, PH-06-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Boundary {
    /// Impermeable no-slip wall with adiabatic or Dirichlet temperature.
    Wall {
        /// Thermal boundary condition at the wall.
        temperature: Wall,
    },
    /// Open outflow/entrainment boundary with zero gauge perturbation pressure (`delta p = 0`).
    Open,
    /// Prescribed inflow boundary (velocity normal into domain, positive magnitude).
    Inlet {
        /// Inward normal velocity magnitude (m/s, non-negative).
        velocity: f64,
        /// Inlet gas temperature (K).
        temperature: f64,
        /// Inlet fuel mass fraction.
        y_fuel: f64,
        /// Inlet oxidizer mass fraction.
        y_ox: f64,
    },
}

/// Localized burner / nozzle inlet patch overlaid on a non-periodic domain boundary face.
///
/// Tangential bounds `[t0_min, t0_max]` and `[t1_min, t1_max]` follow the ordered remaining axes
/// `(0 -> (1, 2), 1 -> (0, 2), 2 -> (0, 1))`.
///
/// Terms: PH-12-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnerPatch {
    /// Boundary normal axis (`0 = x`, `1 = y`, `2 = z`).
    pub axis: usize,
    /// Boundary side (`0` = low boundary, `1` = high boundary).
    pub side: usize,
    /// Tangential coordinate range along the first remaining axis (m).
    pub t0: [f64; 2],
    /// Tangential coordinate range along the second remaining axis (m).
    pub t1: [f64; 2],
    /// Inward normal jet velocity magnitude (m/s).
    pub velocity: f64,
    /// Jet temperature (K).
    pub temperature: f64,
    /// Jet fuel mass fraction.
    pub y_fuel: f64,
    /// Jet oxidizer mass fraction.
    pub y_ox: f64,
}

impl BurnerPatch {
    fn contains(&self, axis: usize, side: usize, pos: [f64; 3]) -> bool {
        if self.axis != axis || self.side != side {
            return false;
        }
        let (b0, b1) = other_axes(axis);
        pos[b0] >= self.t0[0]
            && pos[b0] <= self.t0[1]
            && pos[b1] >= self.t1[0]
            && pos[b1] <= self.t1[1]
    }
}

/// Diagnostics returned by [`LowMachSolver::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowMachStepReport {
    /// Maximum `|div(u) - S_div|` over all cells after projection (s^-1).
    pub max_divergence_error: f64,
    /// PCG iterations used by the variable-density pressure projection.
    pub pressure_iterations: usize,
    /// Relative residual reached by PCG.
    pub pressure_relative_residual: f64,
    /// Maximum cell temperature after the step (K).
    pub max_temperature: Temperature,
    /// Total combustion heat release rate integrated over the domain (W).
    pub total_heat_release_rate: f64,
    /// Net outward volume flux across all non-periodic domain boundaries (m^3/s).
    pub net_boundary_volume_flux: f64,
    /// Volume integral of the thermal divergence target `integral(S_div dV)` (m^3/s).
    pub integral_divergence_source: f64,
}

/// Variable-density Low-Mach thermal-fluid and reactive diffusion-flame solver.
///
/// Terms: PH-05-029, PH-05-030, PH-06-003, PH-12-004, PH-12-008, PH-12-009, PH-12-010
#[derive(Debug, Clone)]
pub struct LowMachSolver {
    grid: Grid,
    gas: GasProperties,
    combustion: CombustionParams,
    boundaries: [[Boundary; 2]; 3],
    burners: Vec<BurnerPatch>,
    /// Staggered face velocities (m/s).
    u: [Vec<f64>; 3],
    /// Perturbation pressure `p'` (Pa) at cell centres.
    p: Vec<f64>,
    /// Cell temperatures (K).
    t: Vec<f64>,
    /// Fuel mass fraction `Y_F`.
    y_fuel: Vec<f64>,
    /// Oxidizer (O2) mass fraction `Y_O`.
    y_ox: Vec<f64>,
    /// Soot volume fraction `f_v`.
    soot_fv: Vec<f64>,
    /// Soot particle number density `N` (m^-3).
    soot_n: Vec<f64>,
    /// Last-step fuel consumption rate `omega_F` (kg m^-3 s^-1).
    reaction_rate: Vec<f64>,
    /// Last-step thermal divergence source `S_div` (s^-1).
    div_source: Vec<f64>,
    /// Simulated time (s).
    time: f64,
    /// Relative residual tolerance for PCG pressure projection.
    cg_rtol: f64,
    /// Maximum PCG iterations.
    cg_max_iter: usize,
    /// Lower temperature clamp for EOS safety (K).
    t_min: f64,
    /// Optional prescribed extra volumetric heating rate (W m^-3) per cell (for verification).
    external_heat: Vec<f64>,
}

/// Sparse SPD variable-coefficient pressure operator supporting open Dirichlet faces.
struct VarPressureOp {
    nb: Vec<[usize; 6]>,
    coef: Vec<[f64; 6]>,
    diag: Vec<f64>,
    pin: usize,
    colours: Vec<Vec<usize>>,
}

impl VarPressureOp {
    fn build(
        grid: &Grid,
        rho: &[f64],
        boundaries: &[[Boundary; 2]; 3],
        burners: &[BurnerPatch],
    ) -> (Self, [Vec<f64>; 3]) {
        let is_open_face = |c: usize, side: usize, p: [usize; 3]| -> bool {
            if !matches!(boundaries[c][side], Boundary::Open) {
                return false;
            }
            if burners.is_empty() {
                return true;
            }
            let pos = grid.position(c, p);
            !burners.iter().any(|b| b.contains(c, side, pos))
        };
        let ncell = grid.cell_count();
        let mut nb = vec![[usize::MAX; 6]; ncell];
        let mut coef = vec![[0.0; 6]; ncell];
        let mut diag = vec![0.0; ncell];
        let inv_h2 = [
            1.0 / (grid.h[0] * grid.h[0]),
            1.0 / (grid.h[1] * grid.h[1]),
            1.0 / (grid.h[2] * grid.h[2]),
        ];
        let mut inv_rho_f = [0, 1, 2].map(|c| {
            let d = grid.dims(c);
            vec![0.0; d[0] * d[1] * d[2]]
        });
        let mut has_open = false;
        for (c, ir) in inv_rho_f.iter_mut().enumerate() {
            let d = grid.dims(c);
            let n = grid.n;
            let periodic = grid.periodic[c];
            for k in 0..d[2] {
                for j in 0..d[1] {
                    for i in 0..d[0] {
                        let p = [i, j, k];
                        let flat = i + d[0] * (j + d[1] * k);
                        if !periodic && p[c] == 0 {
                            if is_open_face(c, 0, p) {
                                ir[flat] = 1.0 / rho[grid.cell_index(p)];
                                has_open = true;
                            }
                        } else if !periodic && p[c] == n[c] {
                            if is_open_face(c, 1, p) {
                                let mut q = p;
                                q[c] = n[c] - 1;
                                ir[flat] = 1.0 / rho[grid.cell_index(q)];
                                has_open = true;
                            }
                        } else {
                            let hi = grid.cell_index(p);
                            let mut q = [p[0] as isize, p[1] as isize, p[2] as isize];
                            q[c] -= 1;
                            let lo = grid.cell_index(grid.wrap_cell(q).expect("interior/periodic"));
                            let rho_f = 0.5 * (rho[lo] + rho[hi]);
                            ir[flat] = 1.0 / rho_f;
                        }
                    }
                }
            }
        }
        for k in 0..ncell {
            let cell = grid.cell_coords(k);
            let mut dsum = 0.0;
            for a in 0..3 {
                // Lower face of cell along axis `a`.
                if !grid.periodic[a] && cell[a] == 0 {
                    let f = grid.comp_index(a, cell);
                    if inv_rho_f[a][f] > 0.0 {
                        dsum += 2.0 * inv_rho_f[a][f] * inv_h2[a];
                    }
                } else {
                    let f = grid.comp_index(a, cell);
                    let mut q = [cell[0] as isize, cell[1] as isize, cell[2] as isize];
                    q[a] -= 1;
                    if let Some(c_nb) = grid.wrap_cell(q) {
                        let j = grid.cell_index(c_nb);
                        if j != k {
                            let w = inv_rho_f[a][f] * inv_h2[a];
                            nb[k][2 * a] = j;
                            coef[k][2 * a] = w;
                            dsum += w;
                        }
                    }
                }
                // Upper face of cell along axis `a`.
                if !grid.periodic[a] && cell[a] == grid.n[a] - 1 {
                    let mut fc = cell;
                    fc[a] = grid.n[a];
                    let f = grid.comp_index(a, fc);
                    if inv_rho_f[a][f] > 0.0 {
                        dsum += 2.0 * inv_rho_f[a][f] * inv_h2[a];
                    }
                } else {
                    let mut fc = cell;
                    fc[a] += 1;
                    if grid.periodic[a] {
                        fc[a] %= grid.n[a];
                    }
                    let f = grid.comp_index(a, fc);
                    let j = grid.cell_index(fc);
                    if j != k {
                        let w = inv_rho_f[a][f] * inv_h2[a];
                        nb[k][2 * a + 1] = j;
                        coef[k][2 * a + 1] = w;
                        dsum += w;
                    }
                }
            }
            diag[k] = if dsum > 0.0 { dsum } else { 1.0 };
        }
        let pin = if has_open { usize::MAX } else { 0 };
        if pin != usize::MAX {
            nb[pin] = [usize::MAX; 6];
            coef[pin] = [0.0; 6];
            diag[pin] = 1.0;
            for (row, crow) in nb.iter_mut().zip(coef.iter_mut()) {
                for (slot, c) in row.iter_mut().zip(crow.iter_mut()) {
                    if *slot == pin {
                        *slot = usize::MAX;
                        *c = 0.0;
                    }
                }
            }
        }
        let colours = greedy_colours(&nb);
        (
            Self {
                nb,
                coef,
                diag,
                pin,
                colours,
            },
            inv_rho_f,
        )
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let row = |k: usize| {
            let mut s = self.diag[k] * x[k];
            for (slot, &j) in self.nb[k].iter().enumerate() {
                if j != usize::MAX {
                    s -= self.coef[k][slot] * x[j];
                }
            }
            s
        };
        if y.len() >= PAR_MIN {
            y.par_iter_mut()
                .enumerate()
                .for_each(|(k, out)| *out = row(k));
        } else {
            for (k, out) in y.iter_mut().enumerate() {
                *out = row(k);
            }
        }
    }

    /// Symmetric Gauss-Seidel preconditioner (one forward + one backward colour sweep).
    fn ssor_precondition(&self, r: &[f64], z: &mut [f64]) {
        z.fill(0.0);
        for c in 0..self.colours.len() {
            self.colour_sweep(c, r, z);
        }
        for c in (0..self.colours.len()).rev() {
            self.colour_sweep(c, r, z);
        }
    }

    fn colour_sweep(&self, c: usize, b: &[f64], x: &mut [f64]) {
        let cells = &self.colours[c];
        let xs: &[f64] = x;
        let updates: Vec<f64> = if cells.len() >= PAR_MIN {
            cells
                .par_iter()
                .map(|&k| {
                    let mut s = b[k];
                    for (slot, &j) in self.nb[k].iter().enumerate() {
                        if j != usize::MAX {
                            s += self.coef[k][slot] * xs[j];
                        }
                    }
                    s / self.diag[k]
                })
                .collect()
        } else {
            cells
                .iter()
                .map(|&k| {
                    let mut s = b[k];
                    for (slot, &j) in self.nb[k].iter().enumerate() {
                        if j != usize::MAX {
                            s += self.coef[k][slot] * xs[j];
                        }
                    }
                    s / self.diag[k]
                })
                .collect()
        };
        for (&k, v) in cells.iter().zip(updates) {
            x[k] = v;
        }
    }
}

fn greedy_colours(nb: &[[usize; 6]]) -> Vec<Vec<usize>> {
    let mut colour = vec![usize::MAX; nb.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (k, row) in nb.iter().enumerate() {
        let mut used = [false; 16];
        let mut max_used = 0;
        for &j in row {
            if j != usize::MAX && j < k && colour[j] != usize::MAX {
                let c = colour[j];
                if c < used.len() {
                    used[c] = true;
                }
                max_used = max_used.max(c + 1);
            }
        }
        let c = (0..used.len()).find(|&c| !used[c]).unwrap_or(max_used);
        colour[k] = c;
        if groups.len() <= c {
            groups.resize(c + 1, Vec::new());
        }
        groups[c].push(k);
    }
    groups
}

#[inline]
fn other_axes(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

fn burner_at<'a>(
    grid: &Grid,
    burners: &'a [BurnerPatch],
    axis: usize,
    side: usize,
    p: [usize; 3],
) -> Option<&'a BurnerPatch> {
    if burners.is_empty() {
        return None;
    }
    let pos = grid.position(axis, p);
    burners.iter().find(|b| b.contains(axis, side, pos))
}

/// Sets normal velocities on walls and inlet/burner patches (leaves open boundaries untouched).
fn apply_boundary_velocities(
    grid: &Grid,
    boundaries: &[[Boundary; 2]; 3],
    burners: &[BurnerPatch],
    u: &mut [Vec<f64>; 3],
) {
    for (a, ua) in u.iter_mut().enumerate() {
        if grid.periodic[a] {
            continue;
        }
        let (b0, b1) = other_axes(a);
        for (side, bc_side) in boundaries[a].iter().enumerate() {
            let face_a = if side == 0 { 0 } else { grid.n[a] };
            let sign = if side == 0 { 1.0 } else { -1.0 };
            for j in 0..grid.n[b1] {
                for i in 0..grid.n[b0] {
                    let mut p = [0usize; 3];
                    p[a] = face_a;
                    p[b0] = i;
                    p[b1] = j;
                    let flat = grid.comp_index(a, p);
                    if let Some(patch) = burner_at(grid, burners, a, side, p) {
                        ua[flat] = sign * patch.velocity;
                    } else {
                        match bc_side {
                            Boundary::Wall { .. } => ua[flat] = 0.0,
                            Boundary::Inlet { velocity, .. } => ua[flat] = sign * velocity,
                            Boundary::Open => {}
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn decode(dims: [usize; 3], flat: usize) -> [usize; 3] {
    let i = flat % dims[0];
    let rest = flat / dims[0];
    [i, rest % dims[1], rest / dims[1]]
}

#[inline]
fn van_leer_slope(minus: f64, centre: f64, plus: f64) -> f64 {
    let d1 = centre - minus;
    let d2 = plus - centre;
    if d1 * d2 > 0.0 {
        2.0 * d1 * d2 / (d1 + d2)
    } else {
        0.0
    }
}

impl LowMachSolver {
    /// Creates a quiescent solver initialized to ambient temperature `T_inf`, zero fuel,
    /// ambient oxidizer `y_ox_ambient`, and open boundaries on all non-periodic axes.
    ///
    /// Terms: PH-05-029, PH-12-004
    #[must_use]
    pub fn new(grid: Grid, gas: GasProperties, combustion: CombustionParams) -> Self {
        let cells = grid.cell_count();
        let u = [0, 1, 2].map(|c| {
            let d = grid.dims(c);
            vec![0.0; d[0] * d[1] * d[2]]
        });
        Self {
            grid,
            gas,
            combustion,
            boundaries: [[Boundary::Open; 2]; 3],
            burners: Vec::new(),
            u,
            p: vec![0.0; cells],
            t: vec![gas.t_inf.value(); cells],
            y_fuel: vec![0.0; cells],
            y_ox: vec![combustion.y_ox_ambient; cells],
            soot_fv: vec![0.0; cells],
            soot_n: vec![0.0; cells],
            reaction_rate: vec![0.0; cells],
            div_source: vec![0.0; cells],
            time: 0.0,
            cg_rtol: 1e-12,
            cg_max_iter: 20_000,
            t_min: 100.0,
            external_heat: Vec::new(),
        }
    }

    /// Sets the boundary condition on `axis` / `side` (`0` = low, `1` = high).
    pub fn set_boundary(&mut self, axis: usize, side: usize, bc: Boundary) {
        self.boundaries[axis][side] = bc;
    }

    /// Adds a localized burner / nozzle inlet patch on a non-periodic boundary face.
    pub fn add_burner(&mut self, patch: BurnerPatch) {
        self.burners.push(patch);
    }

    /// Sets the relative residual tolerance of the pressure projection PCG solver.
    pub fn set_pressure_tolerance(&mut self, rtol: f64) {
        self.cg_rtol = rtol;
    }

    /// Sets a fixed external volumetric heat source `q_ext` (W m^-3) per cell.
    ///
    /// # Panics
    /// Panics if `values.len() != self.grid().cell_count()`.
    pub fn set_external_heat(&mut self, values: Vec<f64>) {
        assert_eq!(values.len(), self.grid.cell_count(), "one value per cell");
        self.external_heat = values;
    }

    /// Initializes the temperature field from a function of cell centre coordinates.
    pub fn set_temperature_field(&mut self, f: impl Fn([Length; 3]) -> Temperature) {
        for flat in 0..self.t.len() {
            let x = self.grid.cell_centre(self.grid.cell_coords(flat));
            self.t[flat] = f([Length::new(x[0]), Length::new(x[1]), Length::new(x[2])])
                .value()
                .max(self.t_min);
        }
    }

    /// Initializes the fuel and oxidizer mass fractions from a function of cell centre.
    pub fn set_species_field(&mut self, f: impl Fn([Length; 3]) -> (f64, f64)) {
        for flat in 0..self.y_fuel.len() {
            let x = self.grid.cell_centre(self.grid.cell_coords(flat));
            let (yf, yo) = f([Length::new(x[0]), Length::new(x[1]), Length::new(x[2])]);
            self.y_fuel[flat] = yf.max(0.0);
            self.y_ox[flat] = yo.max(0.0);
        }
    }

    /// Returns the computational grid.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Returns the simulated time.
    #[must_use]
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Temperature at `cell`.
    #[must_use]
    pub fn temperature(&self, cell: [usize; 3]) -> Temperature {
        Temperature::new(self.t[self.grid.cell_index(cell)])
    }

    /// Ideal-gas density `rho(T) = rho_inf * T_inf / T` at `cell`.
    #[must_use]
    pub fn density(&self, cell: [usize; 3]) -> Density {
        Density::new(self.gas.density_at(self.t[self.grid.cell_index(cell)]))
    }

    /// Perturbation pressure `p'` at `cell`.
    #[must_use]
    pub fn pressure(&self, cell: [usize; 3]) -> Pressure {
        Pressure::new(self.p[self.grid.cell_index(cell)])
    }

    /// Fuel mass fraction at `cell`.
    #[must_use]
    pub fn fuel_mass_fraction(&self, cell: [usize; 3]) -> Dimensionless {
        Dimensionless::new(self.y_fuel[self.grid.cell_index(cell)])
    }

    /// Oxidizer mass fraction at `cell`.
    #[must_use]
    pub fn oxidizer_mass_fraction(&self, cell: [usize; 3]) -> Dimensionless {
        Dimensionless::new(self.y_ox[self.grid.cell_index(cell)])
    }

    /// Shvab-Zel'dovich conserved mixture fraction `Z` at `cell`.
    ///
    /// Terms: PH-12-004
    #[must_use]
    pub fn mixture_fraction(&self, cell: [usize; 3]) -> Dimensionless {
        let idx = self.grid.cell_index(cell);
        let s = self.combustion.stoich_o2_per_fuel;
        let yo_inf = self.combustion.y_ox_ambient;
        Dimensionless::new((s * self.y_fuel[idx] - self.y_ox[idx] + yo_inf) / (s + yo_inf))
    }

    /// Soot volume fraction `f_v` at `cell`.
    ///
    /// Terms: PH-12-008
    #[must_use]
    pub fn soot_volume_fraction(&self, cell: [usize; 3]) -> Dimensionless {
        Dimensionless::new(self.soot_fv[self.grid.cell_index(cell)])
    }

    /// Soot particle number density `N` (m^-3) at `cell`.
    ///
    /// Terms: PH-12-008
    #[must_use]
    pub fn soot_number_density(&self, cell: [usize; 3]) -> f64 {
        self.soot_n[self.grid.cell_index(cell)]
    }

    /// Last-step fuel consumption rate `omega_F` (kg m^-3 s^-1) at `cell`.
    #[must_use]
    pub fn reaction_rate(&self, cell: [usize; 3]) -> f64 {
        self.reaction_rate[self.grid.cell_index(cell)]
    }

    /// Last-step Low-Mach divergence target `S_div` (s^-1) at `cell`.
    #[must_use]
    pub fn divergence_source(&self, cell: [usize; 3]) -> f64 {
        self.div_source[self.grid.cell_index(cell)]
    }

    /// Face velocity component `c` at face `p`.
    #[must_use]
    pub fn face_velocity(&self, c: usize, p: [usize; 3]) -> Velocity {
        Velocity::new(self.u[c][self.grid.comp_index(c, p)])
    }

    /// Cell-centred velocity vector (average of adjacent faces).
    #[must_use]
    pub fn cell_velocity(&self, cell: [usize; 3]) -> [Velocity; 3] {
        [0, 1, 2].map(|c| {
            let mut hi = cell;
            hi[c] += 1;
            if self.grid.periodic[c] {
                hi[c] %= self.grid.n[c];
            }
            let v0 = self.u[c][self.grid.comp_index(c, cell)];
            let v1 = self.u[c][self.grid.comp_index(c, hi)];
            Velocity::new(0.5 * (v0 + v1))
        })
    }

    /// Raw cell temperatures (K) in flat order.
    #[must_use]
    pub fn temperatures(&self) -> &[f64] {
        &self.t
    }

    /// Raw face velocities (m/s) of component `c`.
    #[must_use]
    pub fn component_values(&self, c: usize) -> &[f64] {
        &self.u[c]
    }

    /// Gladstone-Dale refractive index `n = 1 + K_GD rho(T)` at `cell` (for heat shimmer/schlieren).
    ///
    /// Terms: PH-08-107
    #[must_use]
    pub fn refractive_index(&self, cell: [usize; 3]) -> f64 {
        1.0 + self.gas.gladstone_dale * self.density(cell).value()
    }

    /// Central-difference refractive index gradient `grad(n)` (m^-1) at `cell`.
    ///
    /// Terms: PH-08-107
    #[must_use]
    pub fn schlieren_gradient(&self, cell: [usize; 3]) -> [f64; 3] {
        let mut grad = [0.0; 3];
        for (a, g) in grad.iter_mut().enumerate() {
            if self.grid.n[a] == 1 {
                continue;
            }
            let mut lo = [cell[0] as isize, cell[1] as isize, cell[2] as isize];
            let mut hi = lo;
            lo[a] -= 1;
            hi[a] += 1;
            let (n_lo, x_lo) = match self.grid.wrap_cell(lo) {
                Some(c) => (self.refractive_index(c), -self.grid.h[a]),
                None => (self.refractive_index(cell), 0.0),
            };
            let (n_hi, x_hi) = match self.grid.wrap_cell(hi) {
                Some(c) => (self.refractive_index(c), self.grid.h[a]),
                None => (self.refractive_index(cell), 0.0),
            };
            let span = x_hi - x_lo;
            if span > 0.0 {
                *g = (n_hi - n_lo) / span;
            }
        }
        grad
    }

    /// Builds an `echo_chem::combustion::diffusion::radiation::PathSegment` at `cell` and
    /// `wavelength` reusing `echo_chem::combustion::diffusion::emission::flame_segment`.
    fn optical_segment(
        &self,
        cell: [usize; 3],
        length: Length,
        wavelength: Length,
        bands: &[ChemilumBand],
        band_buf: &mut Vec<Band>,
    ) -> PathSegment {
        let idx = self.grid.cell_index(cell);
        let omega_f = self.reaction_rate[idx];
        band_buf.clear();
        if omega_f > 0.0 {
            for b in bands {
                band_buf.push(Band {
                    centre: b.centre,
                    sigma: b.sigma,
                    strength: SpectralRadiance::new(omega_f * b.yield_per_burn_rate),
                });
            }
        }
        flame_segment(
            length,
            Dimensionless::new(self.soot_fv[idx]),
            Temperature::new(self.t[idx]),
            band_buf,
            wavelength,
        )
        .expect("visible wavelength (380-780 nm) and positive temperature")
    }

    /// Spectral absorption coefficient `kappa_lambda` (m^-1) and emission coefficient `j_lambda`
    /// (W m^-3 sr^-1 m^-1) at `cell` and `wavelength` (380-780 nm).
    ///
    /// Reuses `echo_chem::combustion::diffusion::emission::flame_segment` for Rayleigh soot
    /// absorption + Planck thermal emission and caller-supplied chemiluminescence `bands`.
    ///
    /// Terms: PH-12-009, PH-12-010
    #[must_use]
    pub fn spectral_emission_absorption(
        &self,
        cell: [usize; 3],
        wavelength: Length,
        bands: &[ChemilumBand],
    ) -> (f64, f64) {
        let mut band_buf = Vec::with_capacity(bands.len());
        let seg = self.optical_segment(cell, Length::new(1.0), wavelength, bands, &mut band_buf);
        (seg.absorption.value(), seg.emission.value())
    }

    /// Renders an orthographic emission-absorption view along `axis` into linear sRGB (D65).
    ///
    /// Integrates `dI/ds = j_lambda - kappa_lambda I` across 380-780 nm every 10 nm via
    /// `echo_chem::combustion::diffusion::radiation::march`, converts to CIE 1931 XYZ using
    /// [`cie1931_2deg`] and `echo_chem::combustion::diffusion::emission::EQUAL_ENERGY_Y`, and
    /// maps to linear sRGB via `echo_chem::combustion::diffusion::emission::xyz_to_linear_srgb`.
    ///
    /// Output layout is row-major over the two remaining axes `(b0, b1)` with `b1` outer.
    ///
    /// Terms: PH-12-009, PH-12-010, PH-16-013
    #[must_use]
    pub fn render_orthographic_srgb(
        &self,
        axis: usize,
        exposure: f64,
        bands: &[ChemilumBand],
    ) -> Vec<[f64; 3]> {
        let (b0, b1) = other_axes(axis);
        let n0 = self.grid.n[b0];
        let n1 = self.grid.n[b1];
        let depth = self.grid.n[axis];
        let ds = Length::new(self.grid.h[axis]);
        let cmf = cie1931_2deg();
        let step_nm = 10.0;
        let step_m = step_nm * 1e-9;
        let lambdas: Vec<(Length, [f64; 3])> = (0..=40)
            .map(|i| {
                let l = Length::new((380.0 + step_nm * i as f64) * 1e-9);
                (l, cmf.eval(l))
            })
            .collect();
        let mut image = vec![[0.0; 3]; n0 * n1];
        let mut segments = Vec::with_capacity(depth);
        let mut band_buf = Vec::with_capacity(bands.len());
        let zero = SpectralRadiance::new(0.0);
        for j in 0..n1 {
            for i in 0..n0 {
                let mut xyz = [0.0; 3];
                for &(lambda, c) in &lambdas {
                    segments.clear();
                    for d in 0..depth {
                        let mut cell = [0usize; 3];
                        cell[b0] = i;
                        cell[b1] = j;
                        cell[axis] = d;
                        segments.push(self.optical_segment(cell, ds, lambda, bands, &mut band_buf));
                    }
                    let intensity = march(zero, &segments)
                        .expect("non-negative segment length and absorption")
                        .value();
                    for k in 0..3 {
                        xyz[k] += intensity * c[k] * step_m / EQUAL_ENERGY_Y;
                    }
                }
                let rgb = xyz_to_linear_srgb(xyz);
                image[j * n0 + i] = rgb.map(|v| (v * exposure).max(0.0));
            }
        }
        image
    }

    /// Computes a conservative stable timestep for explicit advection/diffusion/buoyancy.
    #[must_use]
    pub fn stable_dt(&self, cfl: f64) -> Time {
        let mut h_min = f64::INFINITY;
        for a in 0..3 {
            if self.grid.n[a] > 1 {
                h_min = h_min.min(self.grid.h[a]);
            }
        }
        if !h_min.is_finite() {
            h_min = self.grid.h[0];
        }
        let mut u_max = 1e-3_f64;
        for comp in &self.u {
            for &v in comp {
                u_max = u_max.max(v.abs());
            }
        }
        let mut t_max = self.gas.t_inf.value();
        for &tv in &self.t {
            t_max = t_max.max(tv);
        }
        let rho_min = self.gas.density_at(t_max);
        let mu_max = self.gas.viscosity.evaluate(t_max);
        let nu_max = mu_max / rho_min;
        let alpha_max = nu_max / self.gas.prandtl.min(self.gas.schmidt);
        let dt_adv = cfl * h_min / u_max;
        let dt_diff = 0.15 * h_min * h_min / alpha_max.max(1e-12);
        let dt_buoy = if self.gas.gravity.value() > 0.0 {
            let drho = ((t_max - self.gas.t_inf.value()) / self.gas.t_inf.value()).max(1e-6);
            cfl * (h_min / (self.gas.gravity.value() * drho)).sqrt()
        } else {
            f64::INFINITY
        };
        Time::new(dt_adv.min(dt_diff).min(dt_buoy))
    }

    /// Advances the coupled thermal-fluid and combustion system by `dt` using Strang splitting.
    ///
    /// # Errors
    /// Returns [`FluidError::PressureNotConverged`] if the variable-density pressure projection
    /// does not reach `cg_rtol` within `cg_max_iter`.
    ///
    /// Terms: PH-05-029, PH-05-030, PH-06-003, PH-12-004, PH-12-008, PH-12-009
    pub fn step(&mut self, dt: Time) -> Result<LowMachStepReport, FluidError> {
        let dt_s = dt.value();
        let ncell = self.grid.cell_count();
        let has_open = (0..3).any(|a| {
            !self.grid.periodic[a]
                && (matches!(self.boundaries[a][0], Boundary::Open)
                    || matches!(self.boundaries[a][1], Boundary::Open))
        });

        // 1. First half-step chemistry, soot, and optically-thin radiation.
        let mut q_comb1 = vec![0.0; ncell];
        let mut q_rad1 = vec![0.0; ncell];
        let mut omega1 = vec![0.0; ncell];
        self.chemistry_soot_rad_step(0.5 * dt_s, &mut q_comb1, &mut q_rad1, &mut omega1);

        // 2. Compute current velocity divergence and transport scalars (T, Y_F, Y_O, f_v, N).
        let div_old = self.compute_divergence(&self.u);
        let diff_heat = self.transport_scalars(dt_s, &div_old);

        // 3. Low-Mach thermal expansion divergence target (full instantaneous rate).
        let rho_cp_t0 = self.gas.rho_inf.value() * self.gas.cp * self.gas.t_inf.value();
        let mut s_div = vec![0.0; ncell];
        let vol = self.cell_volume();
        for k in 0..ncell {
            let q_ext = self.external_heat.get(k).copied().unwrap_or(0.0);
            let q_tot = diff_heat[k] + q_comb1[k] + q_ext - q_rad1[k];
            s_div[k] = q_tot / rho_cp_t0;
        }
        // Without any open boundary, subtract domain mean so closed projection is compatible.
        if !has_open {
            let mean: f64 = s_div.iter().sum::<f64>() / ncell as f64;
            for v in &mut s_div {
                *v -= mean;
            }
        }

        // 4. Density and viscosity fields at current T.
        let rho: Vec<f64> = self.t.iter().map(|&tk| self.gas.density_at(tk)).collect();
        let mu: Vec<f64> = self
            .t
            .iter()
            .map(|&tk| self.gas.viscosity.evaluate(tk))
            .collect();

        // Enforce inlet/wall velocities before predictor.
        apply_boundary_velocities(&self.grid, &self.boundaries, &self.burners, &mut self.u);

        // 5. Variable-density momentum predictor (Heun) with buoyancy and viscous diffusion.
        let (op, inv_rho_f) =
            VarPressureOp::build(&self.grid, &rho, &self.boundaries, &self.burners);
        let gp = self.pressure_gradient(&self.p, &inv_rho_f);
        let u0 = self.u.clone();
        let k1 = self.momentum_rhs(&u0, &rho, &mu);
        let mut u1 = u0.clone();
        for c in 0..3 {
            for ((x, &a), &g) in u1[c].iter_mut().zip(&k1[c]).zip(&gp[c]) {
                *x += dt_s * (a - g);
            }
        }
        apply_boundary_velocities(&self.grid, &self.boundaries, &self.burners, &mut u1);
        let k2 = self.momentum_rhs(&u1, &rho, &mu);
        let mut us = u0;
        for c in 0..3 {
            for (((x, &a), &b), &g) in us[c].iter_mut().zip(&k1[c]).zip(&k2[c]).zip(&gp[c]) {
                *x += 0.5 * dt_s * (a + b) - dt_s * g;
            }
        }
        apply_boundary_velocities(&self.grid, &self.boundaries, &self.burners, &mut us);

        // 6. Variable-density pressure projection: A * delta_p = (S_div - div(u*)) / dt.
        let div_star = self.compute_divergence(&us);
        let mut rhs = vec![0.0; ncell];
        for k in 0..ncell {
            rhs[k] = (s_div[k] - div_star[k]) / dt_s;
        }
        if op.pin != usize::MAX {
            rhs[op.pin] = 0.0;
        }
        let mut delta_p = vec![0.0; ncell];
        let out = pcg(
            |x, y| op.apply(x, y),
            |r, z| op.ssor_precondition(r, z),
            &rhs,
            &mut delta_p,
            self.cg_rtol,
            self.cg_max_iter,
        )
        .map_err(|o| FluidError::PressureNotConverged {
            iterations: o.iterations,
            relative_residual: o.relative_residual,
        })?;

        let gd = self.pressure_gradient(&delta_p, &inv_rho_f);
        for c in 0..3 {
            for (x, &g) in us[c].iter_mut().zip(&gd[c]) {
                *x -= dt_s * g;
            }
        }
        apply_boundary_velocities(&self.grid, &self.boundaries, &self.burners, &mut us);
        self.u = us;
        for (pk, &dp) in self.p.iter_mut().zip(&delta_p) {
            *pk += dp;
        }
        if !has_open {
            let mean = self.p.iter().sum::<f64>() / ncell as f64;
            for pk in &mut self.p {
                *pk -= mean;
            }
        }

        // 7. Second half-step chemistry, soot, and optically-thin radiation.
        let mut q_comb2 = vec![0.0; ncell];
        let mut q_rad2 = vec![0.0; ncell];
        let mut omega2 = vec![0.0; ncell];
        self.chemistry_soot_rad_step(0.5 * dt_s, &mut q_comb2, &mut q_rad2, &mut omega2);
        let mut total_hrr = 0.0;
        for k in 0..ncell {
            self.reaction_rate[k] = 0.5 * (omega1[k] + omega2[k]);
            self.div_source[k] = s_div[k];
            total_hrr += 0.5 * (q_comb1[k] + q_comb2[k]) * vol;
        }
        self.time += dt_s;

        // Post-step diagnostics.
        let div_new = self.compute_divergence(&self.u);
        let max_div_err = div_new
            .iter()
            .zip(&s_div)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_t = self.t.iter().copied().fold(0.0_f64, f64::max);
        let net_flux = self.net_boundary_volume_flux();
        let int_s_div = s_div.iter().sum::<f64>() * vol;

        Ok(LowMachStepReport {
            max_divergence_error: max_div_err,
            pressure_iterations: out.iterations,
            pressure_relative_residual: out.relative_residual,
            max_temperature: Temperature::new(max_t),
            total_heat_release_rate: total_hrr,
            net_boundary_volume_flux: net_flux,
            integral_divergence_source: int_s_div,
        })
    }

    fn cell_volume(&self) -> f64 {
        self.grid.h[0] * self.grid.h[1] * self.grid.h[2]
    }

    fn face_area(&self, axis: usize) -> f64 {
        let (b0, b1) = other_axes(axis);
        self.grid.h[b0] * self.grid.h[b1]
    }

    /// Net outward volume flux across all non-periodic boundaries (m^3/s).
    fn net_boundary_volume_flux(&self) -> f64 {
        let mut flux = 0.0;
        for a in 0..3 {
            if self.grid.periodic[a] {
                continue;
            }
            let (b0, b1) = other_axes(a);
            let area = self.face_area(a);
            for j in 0..self.grid.n[b1] {
                for i in 0..self.grid.n[b0] {
                    let mut lo = [0usize; 3];
                    lo[b0] = i;
                    lo[b1] = j;
                    lo[a] = 0;
                    let mut hi = lo;
                    hi[a] = self.grid.n[a];
                    flux += (self.u[a][self.grid.comp_index(a, hi)]
                        - self.u[a][self.grid.comp_index(a, lo)])
                        * area;
                }
            }
        }
        flux
    }

    /// Checks whether a boundary face `(axis, side)` at face index `p` belongs to a burner patch.
    fn burner_at(&self, axis: usize, side: usize, p: [usize; 3]) -> Option<&BurnerPatch> {
        burner_at(&self.grid, &self.burners, axis, side, p)
    }

    /// Computes cell-centred `div(u)` (s^-1).
    fn compute_divergence(&self, u: &[Vec<f64>; 3]) -> Vec<f64> {
        let ncell = self.grid.cell_count();
        let mut div = vec![0.0; ncell];
        for (k, d) in div.iter_mut().enumerate() {
            let cell = self.grid.cell_coords(k);
            let mut s = 0.0;
            for (a, ua) in u.iter().enumerate() {
                let lo = self.grid.comp_index(a, cell);
                let mut hi_c = cell;
                hi_c[a] += 1;
                if self.grid.periodic[a] {
                    hi_c[a] %= self.grid.n[a];
                }
                let hi = self.grid.comp_index(a, hi_c);
                s += (ua[hi] - ua[lo]) / self.grid.h[a];
            }
            *d = s;
        }
        div
    }

    /// Computes `(1 / rho_f) * grad(field)` on interior/periodic and open boundary faces.
    fn pressure_gradient(&self, field: &[f64], inv_rho_f: &[Vec<f64>; 3]) -> [Vec<f64>; 3] {
        [0, 1, 2].map(|c| {
            let d = self.grid.dims(c);
            let n = self.grid.n;
            let periodic = self.grid.periodic[c];
            let h = self.grid.h[c];
            let mut out = vec![0.0; d[0] * d[1] * d[2]];
            for k in 0..d[2] {
                for j in 0..d[1] {
                    for i in 0..d[0] {
                        let p = [i, j, k];
                        let flat = i + d[0] * (j + d[1] * k);
                        let ir = inv_rho_f[c][flat];
                        if ir == 0.0 {
                            continue;
                        }
                        if !periodic && p[c] == 0 {
                            // Lower open face: delta_p_face = 0 at distance h / 2.
                            let p_hi = field[self.grid.cell_index(p)];
                            out[flat] = ir * (2.0 * p_hi / h);
                        } else if !periodic && p[c] == n[c] {
                            // Upper open face: delta_p_face = 0 at distance h / 2.
                            let mut q = p;
                            q[c] = n[c] - 1;
                            let p_lo = field[self.grid.cell_index(q)];
                            out[flat] = ir * (-2.0 * p_lo / h);
                        } else {
                            let hi = self.grid.cell_index(p);
                            let mut q = [p[0] as isize, p[1] as isize, p[2] as isize];
                            q[c] -= 1;
                            let lo = self
                                .grid
                                .cell_index(self.grid.wrap_cell(q).expect("interior/periodic"));
                            out[flat] = ir * (field[hi] - field[lo]) / h;
                        }
                    }
                }
            }
            out
        })
    }

    /// Computes momentum RHS `-(u . grad)u + (1 / rho_f) div(mu grad(u)) + g (rho_inf - rho_f) / rho_f e_y`.
    fn momentum_rhs(&self, st: &[Vec<f64>; 3], rho: &[f64], mu: &[f64]) -> [Vec<f64>; 3] {
        let rho_inf = self.gas.rho_inf.value();
        let g = self.gas.gravity.value();
        [0, 1, 2].map(|c| {
            let d = self.grid.dims(c);
            let n = self.grid.n;
            let periodic = self.grid.periodic[c];
            let mut out = vec![0.0; d[0] * d[1] * d[2]];
            for (flat, out_val) in out.iter_mut().enumerate() {
                let p = decode(d, flat);
                if !periodic && (p[c] == 0 || p[c] == n[c]) {
                    continue;
                }
                let hi_idx = self.grid.cell_index(p);
                let mut q = [p[0] as isize, p[1] as isize, p[2] as isize];
                q[c] -= 1;
                let lo_idx = self
                    .grid
                    .cell_index(self.grid.wrap_cell(q).expect("interior/periodic"));
                let rho_f = 0.5 * (rho[lo_idx] + rho[hi_idx]);
                let mu_f = 0.5 * (mu[lo_idx] + mu[hi_idx]);
                let pi = [p[0] as isize, p[1] as isize, p[2] as isize];
                let adv = self.advect_u(st, c, pi);
                let lap = self.laplacian_u(st, c, pi);
                let buoy = if c == 1 {
                    g * (rho_inf - rho_f) / rho_f
                } else {
                    0.0
                };
                *out_val = -adv + (mu_f / rho_f) * lap + buoy;
            }
            out
        })
    }

    fn get_u(&self, st: &[Vec<f64>; 3], c: usize, p: [isize; 3]) -> Option<f64> {
        let d = self.grid.dims(c);
        let mut idx = [0usize; 3];
        for a in 0..3 {
            let n = d[a] as isize;
            idx[a] = if self.grid.periodic[a] {
                p[a].rem_euclid(n) as usize
            } else if (0..n).contains(&p[a]) {
                p[a] as usize
            } else {
                return None;
            };
        }
        Some(st[c][self.grid.comp_index(c, idx)])
    }

    fn advect_u(&self, st: &[Vec<f64>; 3], c: usize, p: [isize; 3]) -> f64 {
        let g = &self.grid;
        let u0 = self.get_u(st, c, p).expect("interior face");
        let mut s = 0.0;
        for a in 0..3 {
            if g.n[a] == 1 {
                continue;
            }
            let mut lo = p;
            lo[a] -= 1;
            let mut hi = p;
            hi[a] += 1;
            let ua = if a == c {
                u0
            } else {
                let mut r0 = p;
                r0[c] -= 1;
                let mut r1 = p;
                r1[a] += 1;
                let mut r2 = r0;
                r2[a] += 1;
                let v0 = self.get_u(st, a, p).unwrap_or(0.0);
                let v1 = self.get_u(st, a, r0).unwrap_or(0.0);
                let v2 = self.get_u(st, a, r1).unwrap_or(0.0);
                let v3 = self.get_u(st, a, r2).unwrap_or(0.0);
                0.25 * (v0 + v1 + v2 + v3)
            };
            let ul = self.get_u(st, c, lo).unwrap_or(u0);
            let ur = self.get_u(st, c, hi).unwrap_or(u0);
            // First-order upwind advection for stability across sharp shear layers.
            let du = if ua >= 0.0 { u0 - ul } else { ur - u0 };
            s += ua * du / g.h[a];
        }
        s
    }

    fn laplacian_u(&self, st: &[Vec<f64>; 3], c: usize, p: [isize; 3]) -> f64 {
        let g = &self.grid;
        let u0 = self.get_u(st, c, p).expect("interior face");
        let mut s = 0.0;
        for a in 0..3 {
            if g.n[a] == 1 {
                continue;
            }
            let h2 = g.h[a] * g.h[a];
            let mut lo = p;
            lo[a] -= 1;
            let mut hi = p;
            hi[a] += 1;
            let l = self.get_u(st, c, lo).unwrap_or_else(|| {
                if a == c {
                    u0
                } else {
                    match self.boundaries[a][0] {
                        Boundary::Wall { .. } | Boundary::Inlet { .. } => -u0,
                        Boundary::Open => u0,
                    }
                }
            });
            let r = self.get_u(st, c, hi).unwrap_or_else(|| {
                if a == c {
                    u0
                } else {
                    match self.boundaries[a][1] {
                        Boundary::Wall { .. } | Boundary::Inlet { .. } => -u0,
                        Boundary::Open => u0,
                    }
                }
            });
            s += (l + r - 2.0 * u0) / h2;
        }
        s
    }

    /// Transports `T`, `Y_F`, `Y_O`, `f_v`, and `N` with MUSCL advection and variable diffusion.
    /// Returns the discrete diffusive heat source `div(k(T) grad(T))` (W m^-3) per cell.
    fn transport_scalars(&mut self, dt: f64, div_u: &[f64]) -> Vec<f64> {
        let ncell = self.grid.cell_count();
        let k_cond: Vec<f64> = self
            .t
            .iter()
            .map(|&tk| self.gas.thermal_conductivity(tk))
            .collect();
        let rho_d: Vec<f64> = self
            .t
            .iter()
            .map(|&tk| self.gas.mass_diffusivity_rho(tk))
            .collect();
        let rho: Vec<f64> = self.t.iter().map(|&tk| self.gas.density_at(tk)).collect();
        let cp = self.gas.cp;

        // Compute diffusive heating rate div(k grad T) once at the start of the step.
        let diff_heat = self.scalar_diffusion_div(&self.t, &k_cond, ScalarKind::Temperature);
        let diff_yf = self.scalar_diffusion_div(&self.y_fuel, &rho_d, ScalarKind::Fuel);
        let diff_yo = self.scalar_diffusion_div(&self.y_ox, &rho_d, ScalarKind::Oxidizer);
        let soot_d: Vec<f64> = rho_d.iter().map(|&v| v * 0.01).collect();
        let diff_fv = self.scalar_diffusion_div(&self.soot_fv, &soot_d, ScalarKind::Soot);
        let diff_n = self.scalar_diffusion_div(&self.soot_n, &soot_d, ScalarKind::Soot);

        let adv_t = self.scalar_advect(&self.t, div_u, ScalarKind::Temperature);
        let adv_yf = self.scalar_advect(&self.y_fuel, div_u, ScalarKind::Fuel);
        let adv_yo = self.scalar_advect(&self.y_ox, div_u, ScalarKind::Oxidizer);
        let adv_fv = self.scalar_advect(&self.soot_fv, div_u, ScalarKind::Soot);
        let adv_n = self.scalar_advect(&self.soot_n, div_u, ScalarKind::Soot);

        for k in 0..ncell {
            let r = rho[k];
            let q_ext = self.external_heat.get(k).copied().unwrap_or(0.0);
            self.t[k] =
                (self.t[k] + dt * (-adv_t[k] + (diff_heat[k] + q_ext) / (r * cp))).max(self.t_min);
            self.y_fuel[k] = (self.y_fuel[k] + dt * (-adv_yf[k] + diff_yf[k] / r)).clamp(0.0, 1.0);
            self.y_ox[k] = (self.y_ox[k] + dt * (-adv_yo[k] + diff_yo[k] / r)).clamp(0.0, 1.0);
            self.soot_fv[k] =
                (self.soot_fv[k] + dt * (-adv_fv[k] + diff_fv[k] / r)).clamp(0.0, 1.0e-3);
            self.soot_n[k] = (self.soot_n[k] + dt * (-adv_n[k] + diff_n[k] / r)).max(0.0);
        }
        diff_heat
    }

    fn boundary_scalar(&self, kind: ScalarKind, axis: usize, side: usize, p: [usize; 3]) -> f64 {
        if let Some(patch) = self.burner_at(axis, side, p) {
            return match kind {
                ScalarKind::Temperature => patch.temperature,
                ScalarKind::Fuel => patch.y_fuel,
                ScalarKind::Oxidizer => patch.y_ox,
                ScalarKind::Soot => 0.0,
            };
        }
        match self.boundaries[axis][side] {
            Boundary::Open => match kind {
                ScalarKind::Temperature => self.gas.t_inf.value(),
                ScalarKind::Fuel => 0.0,
                ScalarKind::Oxidizer => self.combustion.y_ox_ambient,
                ScalarKind::Soot => 0.0,
            },
            Boundary::Inlet {
                temperature,
                y_fuel,
                y_ox,
                ..
            } => match kind {
                ScalarKind::Temperature => temperature,
                ScalarKind::Fuel => y_fuel,
                ScalarKind::Oxidizer => y_ox,
                ScalarKind::Soot => 0.0,
            },
            Boundary::Wall { temperature } => match (kind, temperature) {
                (ScalarKind::Temperature, Wall::Dirichlet(tw)) => tw,
                _ => f64::NAN,
            },
        }
    }

    fn scalar_diffusion_div(&self, field: &[f64], coeff: &[f64], kind: ScalarKind) -> Vec<f64> {
        let ncell = self.grid.cell_count();
        let mut out = vec![0.0; ncell];
        let v = self.cell_volume();
        let n = self.grid.n;
        for axis in 0..3 {
            if n[axis] == 1 && self.grid.periodic[axis] {
                continue;
            }
            let h = self.grid.h[axis];
            let area = self.face_area(axis);
            let periodic = self.grid.periodic[axis];
            let nfaces = if periodic { n[axis] } else { n[axis] + 1 };
            let (b0, b1) = other_axes(axis);
            for f in 0..nfaces {
                for j in 0..n[b1] {
                    for i in 0..n[b0] {
                        let mut p = [0usize; 3];
                        p[axis] = f;
                        p[b0] = i;
                        p[b1] = j;
                        let hi = if f < n[axis] {
                            Some(self.grid.cell_index(p))
                        } else if periodic {
                            let mut q = p;
                            q[axis] = 0;
                            Some(self.grid.cell_index(q))
                        } else {
                            None
                        };
                        let lo = if f > 0 {
                            let mut q = p;
                            q[axis] = f - 1;
                            Some(self.grid.cell_index(q))
                        } else if periodic {
                            let mut q = p;
                            q[axis] = n[axis] - 1;
                            Some(self.grid.cell_index(q))
                        } else {
                            None
                        };
                        let flux = match (lo, hi) {
                            (Some(l), Some(r)) => {
                                let c_f = 0.5 * (coeff[l] + coeff[r]);
                                -c_f * (field[r] - field[l]) / h * area
                            }
                            (None, Some(r)) => {
                                let bv = self.boundary_scalar(kind, axis, 0, p);
                                if bv.is_nan() {
                                    0.0
                                } else {
                                    -coeff[r] * (field[r] - bv) * (2.0 / h) * area
                                }
                            }
                            (Some(l), None) => {
                                let bv = self.boundary_scalar(kind, axis, 1, p);
                                if bv.is_nan() {
                                    0.0
                                } else {
                                    -coeff[l] * (bv - field[l]) * (2.0 / h) * area
                                }
                            }
                            (None, None) => 0.0,
                        };
                        if let Some(l) = lo {
                            out[l] -= flux / v;
                        }
                        if let Some(r) = hi {
                            out[r] += flux / v;
                        }
                    }
                }
            }
        }
        out
    }

    /// Computes non-conservative advective term `u . grad(phi) = div(u phi) - phi div(u)` using
    /// MUSCL van Leer reconstruction on interior faces.
    fn scalar_advect(&self, field: &[f64], div_u: &[f64], kind: ScalarKind) -> Vec<f64> {
        let ncell = self.grid.cell_count();
        let mut div_uphi = vec![0.0; ncell];
        let v = self.cell_volume();
        let n = self.grid.n;
        let cell_at = |p: [usize; 3], axis: usize, offset: isize| -> Option<usize> {
            let mut q = [p[0] as isize, p[1] as isize, p[2] as isize];
            q[axis] += offset;
            self.grid.wrap_cell(q).map(|c| self.grid.cell_index(c))
        };
        for axis in 0..3 {
            if n[axis] == 1 && self.grid.periodic[axis] {
                continue;
            }
            let area = self.face_area(axis);
            let periodic = self.grid.periodic[axis];
            let nfaces = if periodic { n[axis] } else { n[axis] + 1 };
            let (b0, b1) = other_axes(axis);
            for f in 0..nfaces {
                for j in 0..n[b1] {
                    for i in 0..n[b0] {
                        let mut p = [0usize; 3];
                        p[axis] = f;
                        p[b0] = i;
                        p[b1] = j;
                        let u_f = self.u[axis][self.grid.comp_index(axis, p)];
                        let hi = if f < n[axis] {
                            Some(self.grid.cell_index(p))
                        } else if periodic {
                            let mut q = p;
                            q[axis] = 0;
                            Some(self.grid.cell_index(q))
                        } else {
                            None
                        };
                        let lo = if f > 0 {
                            let mut q = p;
                            q[axis] = f - 1;
                            Some(self.grid.cell_index(q))
                        } else if periodic {
                            let mut q = p;
                            q[axis] = n[axis] - 1;
                            Some(self.grid.cell_index(q))
                        } else {
                            None
                        };
                        let phi_f = match (lo, hi) {
                            (Some(l), Some(r)) => {
                                if u_f >= 0.0 {
                                    let pl = self.grid.cell_coords(l);
                                    let minus =
                                        cell_at(pl, axis, -1).map_or(field[l], |idx| field[idx]);
                                    field[l] + 0.5 * van_leer_slope(minus, field[l], field[r])
                                } else {
                                    let pr = self.grid.cell_coords(r);
                                    let plus =
                                        cell_at(pr, axis, 1).map_or(field[r], |idx| field[idx]);
                                    field[r] - 0.5 * van_leer_slope(field[l], field[r], plus)
                                }
                            }
                            (None, Some(r)) => {
                                if u_f >= 0.0 {
                                    let bv = self.boundary_scalar(kind, axis, 0, p);
                                    if bv.is_nan() { field[r] } else { bv }
                                } else {
                                    field[r]
                                }
                            }
                            (Some(l), None) => {
                                if u_f <= 0.0 {
                                    let bv = self.boundary_scalar(kind, axis, 1, p);
                                    if bv.is_nan() { field[l] } else { bv }
                                } else {
                                    field[l]
                                }
                            }
                            (None, None) => 0.0,
                        };
                        let flux = u_f * phi_f * area;
                        if let Some(l) = lo {
                            div_uphi[l] += flux / v;
                        }
                        if let Some(r) = hi {
                            div_uphi[r] -= flux / v;
                        }
                    }
                }
            }
        }
        // `div_uphi` has sign `+div(u phi)`, so subtract `phi * div(u)`.
        let mut adv = vec![0.0; ncell];
        for k in 0..ncell {
            adv[k] = div_uphi[k] - field[k] * div_u[k];
        }
        adv
    }

    /// Advances stiff-safe Arrhenius combustion, two-equation soot, and optically-thin radiation.
    fn chemistry_soot_rad_step(
        &mut self,
        dt: f64,
        q_comb_out: &mut [f64],
        q_rad_out: &mut [f64],
        omega_out: &mut [f64],
    ) {
        if dt <= 0.0 {
            return;
        }
        let cp = self.gas.cp;
        let t_inf = self.gas.t_inf.value();
        let s = self.combustion.stoich_o2_per_fuel;
        let dh = self.combustion.heat_of_combustion;
        let arr_a = self.combustion.arrhenius_a;
        let t_a = self.combustion.activation_temp_k;
        let k_gas = self.combustion.gas_absorption;
        let c_soot = self.combustion.soot_rad_coeff;
        let soot_cfg = self.combustion.soot;
        const SUBSTEPS: usize = 8;
        let dt_sub = dt / SUBSTEPS as f64;
        for k in 0..self.t.len() {
            let mut tk = self.t[k];
            let mut yf = self.y_fuel[k];
            let mut yo = self.y_ox[k];
            let mut fv = self.soot_fv[k];
            let mut ns = self.soot_n[k];
            let mut burned_total = 0.0;
            let mut rad_energy = 0.0;
            for _ in 0..SUBSTEPS {
                let rho = self.gas.density_at(tk);
                // 1. Arrhenius combustion step (exact stoichiometric & positivity bounds).
                if arr_a > 0.0 && yf > 0.0 && yo > 0.0 {
                    let rate = arr_a * rho * yf * yo * (-t_a / tk).exp();
                    let max_burn = yf.min(yo / s);
                    let dyf = (rate * dt_sub).min(max_burn);
                    yf -= dyf;
                    yo -= s * dyf;
                    tk += (dh / cp) * dyf;
                    burned_total += rho * dyf;
                }
                // 2. Soot formation, surface growth, coagulation, oxidation.
                if let Some(sc) = soot_cfg {
                    let f_nuc = (-sc.t_act_nuc / tk).exp();
                    let f_gro = (-sc.t_act_growth / tk).exp();
                    let f_ox = (-sc.t_act_ox / tk).exp();
                    let omega_vn = sc.nuc_volume_rate * yf * f_nuc;
                    let omega_nn = sc.nuc_number_rate * yf * f_nuc;
                    let g_rate = sc.growth_rate * yf * f_gro;
                    let ox_rate = sc.oxidation_rate * yo * f_ox;
                    // Semi-implicit update preserves non-negativity.
                    fv = ((fv + dt_sub * (omega_vn + g_rate * fv)) / (1.0 + dt_sub * ox_rate))
                        .clamp(0.0, 1.0e-3);
                    ns = ((ns + dt_sub * omega_nn) / (1.0 + 0.5 * dt_sub * sc.coagulation * ns))
                        .max(0.0);
                }
                // 3. Optically-thin radiative cooling (semi-implicit Newton-like damping).
                if (k_gas > 0.0 || c_soot > 0.0) && tk > t_inf {
                    let kappa_p = k_gas + c_soot * fv * tk;
                    let t2 = tk * tk;
                    let q_r = 4.0 * STEFAN_BOLTZMANN * kappa_p * (t2 * t2 - t_inf.powi(4));
                    let dq_dt = 16.0 * STEFAN_BOLTZMANN * kappa_p * t2 * tk;
                    let rho_r = self.gas.density_at(tk);
                    let dt_rad = q_r * dt_sub / (rho_r * cp + dt_sub * dq_dt);
                    let tk_new = (tk - dt_rad).max(t_inf);
                    rad_energy += rho_r * cp * (tk - tk_new);
                    tk = tk_new;
                }
            }
            self.t[k] = tk.max(self.t_min);
            self.y_fuel[k] = yf;
            self.y_ox[k] = yo;
            self.soot_fv[k] = fv;
            self.soot_n[k] = ns;
            let omega_avg = burned_total / dt;
            omega_out[k] = omega_avg;
            q_comb_out[k] = omega_avg * dh;
            q_rad_out[k] = rad_energy / dt;
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ScalarKind {
    Temperature,
    Fuel,
    Oxidizer,
    Soot,
}
