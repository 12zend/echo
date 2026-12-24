//! Chemical reaction models: catalysis, redox, polymerization, combustion, pyrolysis,
//! photochemistry, autocatalysis and chemical potential (§11).
//!
//! Models are the T0–T1 tiers of the PH-11 cards, kept small enough for the labs. Public
//! quantities use the typed SI units of `echo_core::units`; dimensionless ratios and coefficients
//! are `f64` with their unit in the doc comment.
//!
//! Terms: PH-11-010, PH-11-011, PH-11-013, PH-11-021, PH-11-022, PH-11-023, PH-11-025,
//! PH-11-026, PH-11-031, PH-11-034, PH-11-036

use echo_core::units::{Dim, Energy, Length, Pressure, Quantity, Temperature, Time};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

/// Molar concentration, mol m^-3.
///
/// Terms: PH-11-011
pub type MolarConcentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Volumetric molar rate, mol m^-3 s^-1.
///
/// Terms: PH-11-021
pub type MolarRateDensity<T = f64> = Quantity<Dim<N3, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-11-010
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Molar volume, m^3 mol^-1.
///
/// Terms: PH-11-034
pub type MolarVolume<T = f64> = Quantity<Dim<P3, Z0, Z0, Z0, Z0, N1, Z0>, T>;

/// Voltage, V = kg m^2 s^-3 A^-1.
///
/// Terms: PH-11-011
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Current density, A m^-2.
///
/// Terms: PH-11-013
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Surface tension, N m^-1 = J m^-2.
///
/// Terms: PH-11-034
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors for invalid reaction inputs or failed iterations.
///
/// Terms: PH-11-010
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReactionsError {
    /// A parameter is non-finite, out of its domain, or structurally invalid.
    InvalidInput(&'static str),
    /// An iteration did not converge.
    NotConverged(&'static str),
}

impl core::fmt::Display for ReactionsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NotConverged(msg) => write!(f, "not converged: {msg}"),
        }
    }
}

impl std::error::Error for ReactionsError {}

/// Result type of this module.
///
/// Terms: PH-11-010
pub type ReactionsResult<T> = core::result::Result<T, ReactionsError>;

fn positive(value: f64, name: &'static str) -> ReactionsResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ReactionsError::InvalidInput(name))
    }
}

fn nonnegative(value: f64, name: &'static str) -> ReactionsResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ReactionsError::InvalidInput(name))
    }
}

// ---------------------------------------------------------------------------
// PH-11-010: catalysis and Arrhenius kinetics
// ---------------------------------------------------------------------------

/// Arrhenius rate constant `k = A exp(-E_a / (R T))` in the unit of `pre_exponential`.
///
/// Terms: PH-11-010
pub fn arrhenius_rate(
    pre_exponential: f64,
    activation_energy: MolarEnergy,
    temperature: Temperature,
    r: f64,
) -> ReactionsResult<f64> {
    positive(pre_exponential, "pre-exponential factor")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    if !activation_energy.value().is_finite() {
        return Err(ReactionsError::InvalidInput("activation energy"));
    }
    Ok(pre_exponential * (-activation_energy.value() / (r * temperature.value())).exp())
}

/// Rate constant with a catalyst that lowers the activation energy by `lowering`.
///
/// The equilibrium constant is unchanged because the catalyst only changes the barrier height.
///
/// Terms: PH-11-010
pub fn catalyzed_rate(
    pre_exponential: f64,
    activation_energy: MolarEnergy,
    lowering: MolarEnergy,
    temperature: Temperature,
    r: f64,
) -> ReactionsResult<f64> {
    if !lowering.value().is_finite() || lowering.value() < 0.0 {
        return Err(ReactionsError::InvalidInput("catalytic lowering"));
    }
    arrhenius_rate(
        pre_exponential,
        MolarEnergy::new(activation_energy.value() - lowering.value()),
        temperature,
        r,
    )
}

/// Equilibrium constant from the standard reaction Gibbs energy: `K = exp(-Delta G / (R T))`.
///
/// Terms: PH-11-010
pub fn equilibrium_constant(
    delta_g: MolarEnergy,
    temperature: Temperature,
    r: f64,
) -> ReactionsResult<f64> {
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    if !delta_g.value().is_finite() {
        return Err(ReactionsError::InvalidInput("reaction Gibbs energy"));
    }
    Ok((-delta_g.value() / (r * temperature.value())).exp())
}

// ---------------------------------------------------------------------------
// PH-11-011 / PH-11-013: Nernst, redox equilibrium and Butler–Volmer
// ---------------------------------------------------------------------------

/// Nernst potential `E = E0 - scale * (R T / (n F)) ln Q` in volts.
///
/// `n` is the number of transferred electrons (positive), `q` the reaction quotient (positive),
/// `nernst_factor_scale` is 1 for the physical equation (counterfactual parameter).
///
/// Terms: PH-11-011, PH-11-013
pub fn nernst_potential(
    e0: Voltage,
    n: f64,
    q: f64,
    temperature: Temperature,
    r: f64,
    f: f64,
    nernst_factor_scale: f64,
) -> ReactionsResult<Voltage> {
    positive(n, "electron number")?;
    positive(q, "reaction quotient")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    positive(f, "Faraday constant")?;
    positive(nernst_factor_scale, "Nernst factor scale")?;
    let e = e0.value() - nernst_factor_scale * (r * temperature.value() / (n * f)) * q.ln();
    Ok(Voltage::new(e))
}

/// Standard cell voltage of a galvanic cell: `E0 = E0_cathode - E0_anode`.
///
/// Terms: PH-11-013
pub fn cell_standard_potential(cathode: Voltage, anode: Voltage) -> Voltage {
    Voltage::new(cathode.value() - anode.value())
}

/// Base-10 logarithm of the equilibrium constant from the standard cell voltage:
/// `log10 K = n F E0 / (R T ln 10)`.
///
/// Terms: PH-11-013
pub fn log10_equilibrium_constant(
    e0: Voltage,
    n: f64,
    temperature: Temperature,
    r: f64,
    f: f64,
) -> ReactionsResult<f64> {
    positive(n, "electron number")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    positive(f, "Faraday constant")?;
    Ok(n * f * e0.value() / (r * temperature.value() * 10.0_f64.ln()))
}

/// Butler–Volmer current density (A m^-2):
/// `i = i0 [exp(alpha_a n F eta/(R T)) - exp(-alpha_c n F eta/(R T))]`.
///
/// Terms: PH-11-013
#[allow(clippy::too_many_arguments)]
pub fn butler_volmer_current_density(
    i0: f64,
    eta: Voltage,
    alpha_a: f64,
    alpha_c: f64,
    n: f64,
    temperature: Temperature,
    r: f64,
    f: f64,
) -> ReactionsResult<CurrentDensity> {
    positive(i0, "exchange current density")?;
    positive(alpha_a, "anodic transfer coefficient")?;
    positive(alpha_c, "cathodic transfer coefficient")?;
    positive(n, "electron number")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    positive(f, "Faraday constant")?;
    let arg = n * f * eta.value() / (r * temperature.value());
    Ok(CurrentDensity::new(
        i0 * ((alpha_a * arg).exp() - (-alpha_c * arg).exp()),
    ))
}

// ---------------------------------------------------------------------------
// PH-11-021 / PH-11-036: polymerization and condensation
// ---------------------------------------------------------------------------

/// Carothers number-average degree of polymerization for equal reactivity:
/// `X_n = 1 / (1 - p)`.
///
/// Terms: PH-11-021, PH-11-036
pub fn carothers_xn(p: f64) -> ReactionsResult<f64> {
    if !(0.0..1.0).contains(&p) {
        return Err(ReactionsError::InvalidInput("extent of reaction in [0,1)"));
    }
    Ok(1.0 / (1.0 - p))
}

/// Weight-average degree of polymerization of step growth: `X_w = (1 + p) / (1 - p)`.
///
/// Terms: PH-11-021, PH-11-036
pub fn weight_average_degree(p: f64) -> ReactionsResult<f64> {
    if !(0.0..1.0).contains(&p) {
        return Err(ReactionsError::InvalidInput("extent of reaction in [0,1)"));
    }
    Ok((1.0 + p) / (1.0 - p))
}

/// Flory–Stockmayer gel point `p_c = 1 / (f - 1)` for mean functionality f > 2.
///
/// Terms: PH-11-021, PH-11-036
pub fn gel_point(functionality: f64) -> ReactionsResult<f64> {
    if !(functionality.is_finite() && functionality > 2.0) {
        return Err(ReactionsError::InvalidInput("functionality above 2"));
    }
    Ok(1.0 / (functionality - 1.0))
}

/// Number fraction of chains of length n in step growth: `(1 - p) p^(n-1)`.
///
/// Terms: PH-11-021, PH-11-036
pub fn flory_number_fraction(p: f64, n: usize) -> ReactionsResult<f64> {
    if !(0.0..1.0).contains(&p) || n == 0 {
        return Err(ReactionsError::InvalidInput("Flory number fraction"));
    }
    Ok((1.0 - p) * p.powi((n - 1) as i32))
}

/// Weight fraction of chains of length n in step growth: `n (1 - p)^2 p^(n-1)`.
///
/// Terms: PH-11-021, PH-11-036
pub fn flory_weight_fraction(p: f64, n: usize) -> ReactionsResult<f64> {
    if !(0.0..1.0).contains(&p) || n == 0 {
        return Err(ReactionsError::InvalidInput("Flory weight fraction"));
    }
    Ok(n as f64 * (1.0 - p) * (1.0 - p) * p.powi((n - 1) as i32))
}

/// Radical polymerization steady-state rate
/// `R_p = k_p [M] sqrt(f k_d [I] / k_t)` in mol m^-3 s^-1.
///
/// `kp` m^3 mol^-1 s^-1, `monomer` and `initiator` mol m^-3, `kd` and `kt` s^-1,
/// `initiator_efficiency` dimensionless.
///
/// Terms: PH-11-021
pub fn radical_polymerization_rate(
    kp: f64,
    monomer: MolarConcentration,
    initiator: MolarConcentration,
    initiator_efficiency: f64,
    kd: f64,
    kt: f64,
) -> ReactionsResult<MolarRateDensity> {
    positive(kp, "propagation constant")?;
    nonnegative(monomer.value(), "monomer concentration")?;
    nonnegative(initiator.value(), "initiator concentration")?;
    positive(initiator_efficiency, "initiator efficiency")?;
    positive(kd, "initiation rate constant")?;
    positive(kt, "termination constant")?;
    let radical = (initiator_efficiency * kd * initiator.value() / kt).sqrt();
    Ok(MolarRateDensity::new(kp * monomer.value() * radical))
}

/// First-order conversion fraction `1 - exp(-k t)`.
///
/// Terms: PH-11-021
pub fn first_order_conversion(k: f64, time: Time) -> ReactionsResult<f64> {
    nonnegative(k, "first-order rate constant")?;
    nonnegative(time.value(), "time")?;
    Ok(1.0 - (-k * time.value()).exp())
}

/// Carothers degree of polymerization at stoichiometric imbalance r:
/// `X_n = (1 + r) / (1 + r - 2 r p)`.
///
/// Terms: PH-11-036
pub fn carothers_xn_ratio(r: f64, p: f64) -> ReactionsResult<f64> {
    if !(r.is_finite() && r > 0.0 && r <= 1.0) {
        return Err(ReactionsError::InvalidInput(
            "stoichiometric ratio in (0,1]",
        ));
    }
    if !(0.0..1.0).contains(&p) {
        return Err(ReactionsError::InvalidInput("extent of reaction in [0,1)"));
    }
    Ok((1.0 + r) / (1.0 + r - 2.0 * r * p))
}

/// Small molecule released by condensation: one molecule per two reacted functional groups.
///
/// Terms: PH-11-036
pub fn condensation_water(initial_functional_groups: f64, p: f64) -> ReactionsResult<f64> {
    nonnegative(initial_functional_groups, "initial functional groups")?;
    if !(0.0..=1.0).contains(&p) {
        return Err(ReactionsError::InvalidInput("extent of reaction in [0,1]"));
    }
    Ok(0.5 * p * initial_functional_groups)
}

// ---------------------------------------------------------------------------
// PH-11-022: depolymerization and ceiling temperature
// ---------------------------------------------------------------------------

/// Ceiling temperature `T_c = Delta H_p / (Delta S_p + R ln([M]_e / c0))`, K.
///
/// `delta_h` J mol^-1, `delta_s` J mol^-1 K^-1, `monomer_eq` mol m^-3 and `c0 = 1 mol L^-1`
/// = 1000 mol m^-3. Delta H_p and Delta S_p are negative for polymerization, so T_c > 0.
///
/// Terms: PH-11-022
pub fn ceiling_temperature(
    delta_h: MolarEnergy,
    delta_s: f64,
    monomer_eq: MolarConcentration,
    r: f64,
) -> ReactionsResult<Temperature> {
    positive(monomer_eq.value(), "equilibrium monomer concentration")?;
    positive(r, "gas constant")?;
    if !(delta_h.value().is_finite() && delta_h.value() < 0.0) {
        return Err(ReactionsError::InvalidInput(
            "polymerization enthalpy must be negative",
        ));
    }
    if !delta_s.is_finite() {
        return Err(ReactionsError::InvalidInput("polymerization entropy"));
    }
    let denominator = delta_s + r * (monomer_eq.value() / 1000.0).ln();
    if !(denominator.is_finite() && denominator < 0.0) {
        return Err(ReactionsError::InvalidInput(
            "ceiling temperature denominator",
        ));
    }
    Ok(Temperature::new(delta_h.value() / denominator))
}

/// Polymerization Gibbs energy `Delta G_p = Delta H - T Delta S - R T ln([M]/c0)`, J mol^-1.
///
/// It vanishes at the ceiling temperature.
///
/// Terms: PH-11-022
pub fn polymerization_gibbs(
    delta_h: MolarEnergy,
    delta_s: f64,
    monomer: MolarConcentration,
    temperature: Temperature,
    r: f64,
) -> ReactionsResult<MolarEnergy> {
    positive(monomer.value(), "monomer concentration")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    if !(delta_h.value().is_finite() && delta_s.is_finite()) {
        return Err(ReactionsError::InvalidInput(
            "polymerization thermodynamic parameters",
        ));
    }
    let g = delta_h.value()
        - temperature.value() * delta_s
        - r * temperature.value() * (monomer.value() / 1000.0).ln();
    Ok(MolarEnergy::new(g))
}

/// First-order depolymerization fraction `alpha(t) = 1 - exp(-k_d t)`.
///
/// Terms: PH-11-022
pub fn depolymerization_fraction(kd: f64, time: Time) -> ReactionsResult<f64> {
    nonnegative(kd, "depolymerization rate constant")?;
    nonnegative(time.value(), "time")?;
    Ok(1.0 - (-kd * time.value()).exp())
}

/// RK4 integration of `d alpha/dt = k_d (1 - alpha)`.
///
/// Terms: PH-11-022
pub fn depolymerization_rk4(kd: f64, dt: Time, steps: usize) -> ReactionsResult<Vec<(Time, f64)>> {
    nonnegative(kd, "depolymerization rate constant")?;
    positive(dt.value(), "time step")?;
    let h = dt.value();
    let mut alpha = 0.0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), 0.0));
    let rhs = |a: f64| kd * (1.0 - a);
    for i in 1..=steps {
        let k1 = rhs(alpha);
        let k2 = rhs(alpha + 0.5 * h * k1);
        let k3 = rhs(alpha + 0.5 * h * k2);
        let k4 = rhs(alpha + h * k3);
        alpha += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), alpha));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-11-023: combustion stoichiometry and radiation
// ---------------------------------------------------------------------------

/// Complete-combustion stoichiometry of a C/H/O fuel in air: coefficients per mole of fuel.
///
/// Terms: PH-11-023
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombustionStoich {
    /// Carbon atoms per fuel molecule.
    pub fuel_c: f64,
    /// Hydrogen atoms per fuel molecule.
    pub fuel_h: f64,
    /// Oxygen atoms per fuel molecule.
    pub fuel_o: f64,
    /// Moles of fuel.
    pub fuel: f64,
    /// Moles of O2.
    pub oxygen: f64,
    /// Moles of CO2.
    pub co2: f64,
    /// Moles of H2O.
    pub water: f64,
}

/// Methane combustion: CH4 + 2 O2 -> CO2 + 2 H2O.
///
/// Terms: PH-11-023
pub fn methane_combustion() -> CombustionStoich {
    CombustionStoich {
        fuel_c: 1.0,
        fuel_h: 4.0,
        fuel_o: 0.0,
        fuel: 1.0,
        oxygen: 2.0,
        co2: 1.0,
        water: 2.0,
    }
}

/// Residual C, H, O atom balance (reactants minus products) of a combustion stoichiometry.
///
/// Zero for a balanced reaction.
///
/// Terms: PH-11-023
pub fn combustion_element_residual(s: &CombustionStoich) -> [f64; 3] {
    let carbon = s.fuel * s.fuel_c - s.co2;
    let hydrogen = s.fuel * s.fuel_h - 2.0 * s.water;
    let oxygen = s.fuel * s.fuel_o + 2.0 * s.oxygen - 2.0 * s.co2 - s.water;
    [carbon, hydrogen, oxygen]
}

/// Heat released per unit mass of fuel, J kg^-1: `(-Delta H_c) / M`.
///
/// Terms: PH-11-023
pub fn combustion_heat_per_mass(
    heat_of_combustion: MolarEnergy,
    molar_mass: f64,
) -> ReactionsResult<f64> {
    positive(molar_mass, "molar mass")?;
    if !heat_of_combustion.value().is_finite() {
        return Err(ReactionsError::InvalidInput("heat of combustion"));
    }
    Ok(-heat_of_combustion.value() / molar_mass)
}

/// Spectral radiance of a black body per unit wavelength: Planck's law (factor omitted only in
/// the sense that the return value is an unnormalised spectral density in W sr^-1 m^-3).
///
/// Terms: PH-11-023
pub fn planck_radiance(
    wavelength: Length,
    temperature: Temperature,
    h: f64,
    c: f64,
    k_b: f64,
) -> ReactionsResult<f64> {
    positive(wavelength.value(), "wavelength")?;
    positive(temperature.value(), "temperature")?;
    positive(h, "Planck constant")?;
    positive(c, "speed of light")?;
    positive(k_b, "Boltzmann constant")?;
    let lambda = wavelength.value();
    let exponent = h * c / (lambda * k_b * temperature.value());
    if exponent > 700.0 {
        return Ok(0.0);
    }
    Ok(2.0 * h * c * c / lambda.powi(5) / (exponent.exp() - 1.0))
}

// ---------------------------------------------------------------------------
// PH-11-025: pyrolysis
// ---------------------------------------------------------------------------

/// First-order pyrolysis rate `d alpha/dt = A (1 - alpha) exp(-E_a / (R T))`, s^-1.
///
/// Terms: PH-11-025
pub fn pyrolysis_rate(
    pre_exponential: f64,
    activation_energy: MolarEnergy,
    temperature: Temperature,
    alpha: f64,
    r: f64,
) -> ReactionsResult<f64> {
    positive(pre_exponential, "pre-exponential factor")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    if !(0.0..=1.0).contains(&alpha) {
        return Err(ReactionsError::InvalidInput(
            "decomposition fraction in [0,1]",
        ));
    }
    let k = arrhenius_rate(pre_exponential, activation_energy, temperature, r)?;
    Ok(k * (1.0 - alpha))
}

/// Isothermal first-order decomposition fraction `alpha(t) = 1 - exp(-k t)`.
///
/// Terms: PH-11-025
pub fn pyrolysis_alpha_analytic(k: f64, time: Time) -> ReactionsResult<f64> {
    nonnegative(k, "pyrolysis rate constant")?;
    nonnegative(time.value(), "time")?;
    Ok(1.0 - (-k * time.value()).exp())
}

/// RK4 integration of `d alpha/dt = k (1 - alpha)`.
///
/// Terms: PH-11-025
pub fn pyrolysis_rk4(k: f64, dt: Time, steps: usize) -> ReactionsResult<Vec<(Time, f64)>> {
    nonnegative(k, "pyrolysis rate constant")?;
    positive(dt.value(), "time step")?;
    let h = dt.value();
    let mut alpha = 0.0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), 0.0));
    let rhs = |a: f64| k * (1.0 - a);
    for i in 1..=steps {
        let k1 = rhs(alpha);
        let k2 = rhs(alpha + 0.5 * h * k1);
        let k3 = rhs(alpha + 0.5 * h * k2);
        let k4 = rhs(alpha + h * k3);
        alpha += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), alpha));
    }
    Ok(out)
}

/// Equilibrium decomposition temperature from constant Delta H and Delta S: `T = Delta H / Delta S`.
///
/// Terms: PH-11-025
pub fn equilibrium_decomposition_temperature(
    delta_h: MolarEnergy,
    delta_s: f64,
) -> ReactionsResult<Temperature> {
    positive(delta_h.value(), "decomposition enthalpy")?;
    positive(delta_s, "decomposition entropy")?;
    Ok(Temperature::new(delta_h.value() / delta_s))
}

// ---------------------------------------------------------------------------
// PH-11-026: photochemistry
// ---------------------------------------------------------------------------

/// Photon energy `E = h c / lambda` in joules per photon.
///
/// Terms: PH-11-026
pub fn photon_energy(wavelength: Length, h: f64, c: f64) -> ReactionsResult<Energy> {
    positive(wavelength.value(), "wavelength")?;
    positive(h, "Planck constant")?;
    positive(c, "speed of light")?;
    Ok(Energy::new(h * c / wavelength.value()))
}

/// Base-10 absorbance `A = epsilon c l` of a uniform absorber.
///
/// `epsilon` m^2 mol^-1, `concentration` mol m^-3, `path` m.
///
/// Terms: PH-11-026
pub fn beer_lambert_absorbance(
    epsilon: f64,
    concentration: MolarConcentration,
    path: Length,
) -> ReactionsResult<f64> {
    positive(epsilon, "molar absorption coefficient")?;
    nonnegative(concentration.value(), "concentration")?;
    positive(path.value(), "path length")?;
    Ok(epsilon * concentration.value() * path.value())
}

/// Fraction of light absorbed in a uniform slab: `1 - 10^(-A)`.
///
/// Terms: PH-11-026
pub fn absorbed_fraction(absorbance: f64) -> ReactionsResult<f64> {
    nonnegative(absorbance, "absorbance")?;
    Ok(1.0 - 10.0_f64.powf(-absorbance))
}

/// First-order photobleaching rate constant `k_p = Phi ln(10) epsilon I_p`, s^-1.
///
/// `quantum_yield` dimensionless, `epsilon` m^2 mol^-1, `photon_flux` mol m^-2 s^-1.
///
/// Terms: PH-11-026
pub fn photobleach_rate_constant(
    quantum_yield: f64,
    epsilon: f64,
    photon_flux: f64,
) -> ReactionsResult<f64> {
    positive(quantum_yield, "quantum yield")?;
    positive(epsilon, "molar absorption coefficient")?;
    nonnegative(photon_flux, "photon flux")?;
    Ok(quantum_yield * 10.0_f64.ln() * epsilon * photon_flux)
}

/// Analytic first-order photobleaching concentration `c(t) = c0 exp(-k_p t)`.
///
/// Terms: PH-11-026
pub fn photobleach_analytic(
    c0: MolarConcentration,
    k_p: f64,
    time: Time,
) -> ReactionsResult<MolarConcentration> {
    nonnegative(c0.value(), "initial concentration")?;
    nonnegative(k_p, "photobleaching rate constant")?;
    nonnegative(time.value(), "time")?;
    Ok(MolarConcentration::new(
        c0.value() * (-k_p * time.value()).exp(),
    ))
}

/// RK4 integration of `dc/dt = -k_p c`.
///
/// Terms: PH-11-026
pub fn photobleach_rk4(
    c0: MolarConcentration,
    k_p: f64,
    dt: Time,
    steps: usize,
) -> ReactionsResult<Vec<(Time, MolarConcentration)>> {
    nonnegative(c0.value(), "initial concentration")?;
    nonnegative(k_p, "photobleaching rate constant")?;
    positive(dt.value(), "time step")?;
    let h = dt.value();
    let mut c = c0.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), MolarConcentration::new(c)));
    let rhs = |x: f64| -k_p * x;
    for i in 1..=steps {
        let k1 = rhs(c);
        let k2 = rhs(c + 0.5 * h * k1);
        let k3 = rhs(c + 0.5 * h * k2);
        let k4 = rhs(c + h * k3);
        c += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), MolarConcentration::new(c)));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-11-031: autocatalysis
// ---------------------------------------------------------------------------

/// Logistic autocatalysis solution `x(t) = c0 x0 e^(k c0 t) / (c0 - x0 + x0 e^(k c0 t))`.
///
/// Terms: PH-11-031
pub fn autocatalysis_analytic(x0: f64, c0: f64, k: f64, time: f64) -> ReactionsResult<f64> {
    nonnegative(x0, "initial product concentration")?;
    positive(c0, "total concentration")?;
    nonnegative(k, "rate constant")?;
    nonnegative(time, "time")?;
    if x0 > c0 {
        return Err(ReactionsError::InvalidInput("x0 above c0"));
    }
    let growth = (k * c0 * time).exp();
    Ok(c0 * x0 * growth / (c0 - x0 + x0 * growth))
}

/// RK4 integration of `dx/dt = k x (c0 - x)`.
///
/// Terms: PH-11-031
pub fn autocatalysis_rk4(
    x0: f64,
    c0: f64,
    k: f64,
    dt: f64,
    steps: usize,
) -> ReactionsResult<Vec<(f64, f64)>> {
    nonnegative(x0, "initial product concentration")?;
    positive(c0, "total concentration")?;
    nonnegative(k, "rate constant")?;
    positive(dt, "time step")?;
    if x0 > c0 {
        return Err(ReactionsError::InvalidInput("x0 above c0"));
    }
    let mut x = x0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, x));
    let rhs = |v: f64| k * v * (c0 - v);
    for i in 1..=steps {
        let k1 = rhs(x);
        let k2 = rhs(x + 0.5 * dt * k1);
        let k3 = rhs(x + 0.5 * dt * k2);
        let k4 = rhs(x + dt * k3);
        x += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * dt, x));
    }
    Ok(out)
}

/// Exact logistic time at which the product fraction reaches `fraction = x/c0`:
/// `t = ln((c0 - x0)/x0 * fraction/(1 - fraction)) / (k c0)`.
///
/// Terms: PH-11-031
pub fn autocatalysis_time_to_fraction(
    x0: f64,
    c0: f64,
    k: f64,
    fraction: f64,
) -> ReactionsResult<f64> {
    nonnegative(x0, "initial product concentration")?;
    positive(c0, "total concentration")?;
    positive(k, "rate constant")?;
    if !(fraction > 0.0 && fraction < 1.0) || x0 <= 0.0 || x0 >= c0 {
        return Err(ReactionsError::InvalidInput("fraction or initial state"));
    }
    let ratio = (c0 - x0) / x0 * fraction / (1.0 - fraction);
    if !(ratio.is_finite() && ratio > 0.0) {
        return Err(ReactionsError::InvalidInput("fraction ratio"));
    }
    Ok(ratio.ln() / (k * c0))
}

// ---------------------------------------------------------------------------
// PH-11-034: chemical potential, osmosis and Gibbs–Thomson
// ---------------------------------------------------------------------------

/// Ideal-solution chemical potential `mu = mu0 + R T ln(c / c_std)`.
///
/// Terms: PH-11-034
pub fn chemical_potential(
    mu0: MolarEnergy,
    concentration: MolarConcentration,
    standard_concentration: MolarConcentration,
    temperature: Temperature,
    r: f64,
) -> ReactionsResult<MolarEnergy> {
    positive(concentration.value(), "concentration")?;
    positive(standard_concentration.value(), "standard concentration")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    if !mu0.value().is_finite() {
        return Err(ReactionsError::InvalidInput("standard chemical potential"));
    }
    Ok(MolarEnergy::new(
        mu0.value()
            + r * temperature.value()
                * (concentration.value() / standard_concentration.value()).ln(),
    ))
}

/// Difference `mu1 - mu2`; matter moves from higher to lower chemical potential.
///
/// Terms: PH-11-034
pub fn chemical_potential_difference(mu1: MolarEnergy, mu2: MolarEnergy) -> MolarEnergy {
    MolarEnergy::new(mu1.value() - mu2.value())
}

/// Van 't Hoff osmotic pressure `Pi = c R T`.
///
/// Terms: PH-11-034
pub fn osmotic_pressure_van_t_hoff(
    concentration: MolarConcentration,
    temperature: Temperature,
    r: f64,
) -> ReactionsResult<Pressure> {
    nonnegative(concentration.value(), "concentration")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    Ok(Pressure::new(
        concentration.value() * r * temperature.value(),
    ))
}

/// Solvent chemical-potential balance across a semipermeable membrane:
/// `Pi = -(R T / V_w) ln x_w`.
///
/// Terms: PH-11-034
pub fn osmotic_pressure_raoult(
    x_water: f64,
    temperature: Temperature,
    r: f64,
    molar_volume_water: f64,
) -> ReactionsResult<Pressure> {
    if !(x_water > 0.0 && x_water <= 1.0) {
        return Err(ReactionsError::InvalidInput("water mole fraction in (0,1]"));
    }
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    positive(molar_volume_water, "molar volume of water")?;
    Ok(Pressure::new(
        -(r * temperature.value() / molar_volume_water) * x_water.ln(),
    ))
}

/// Gibbs–Thomson solubility at a curved surface:
/// `c(r) = c_inf exp(2 gamma V_m / (r R T))`.
///
/// `surface_tension` N m^-1, `molar_volume` m^3 mol^-1, `radius` m.
///
/// Terms: PH-11-034
pub fn gibbs_thomson_concentration(
    c_inf: MolarConcentration,
    surface_tension: SurfaceTension,
    molar_volume: MolarVolume,
    radius: Length,
    temperature: Temperature,
    r: f64,
) -> ReactionsResult<MolarConcentration> {
    positive(c_inf.value(), "bulk solubility")?;
    positive(surface_tension.value(), "surface tension")?;
    positive(molar_volume.value(), "molar volume")?;
    positive(radius.value(), "particle radius")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    let exponent = 2.0 * surface_tension.value() * molar_volume.value()
        / (radius.value() * r * temperature.value());
    Ok(MolarConcentration::new(c_inf.value() * exponent.exp()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, rel: f64) {
        assert!((a - b).abs() <= rel * b.abs().max(1e-30), "{a} vs {b}");
    }

    #[test]
    fn catalysis_lowers_barrier_only() {
        let r = 8.314462618;
        let a = 1.0e12;
        let ea = MolarEnergy::new(50.0e3);
        let lowered = MolarEnergy::new(20.0e3);
        let t = Temperature::new(300.0);
        let ratio = catalyzed_rate(a, ea, lowered, t, r).expect("cat")
            / arrhenius_rate(a, ea, t, r).expect("plain");
        near(ratio, (20000.0 / (r * 300.0)).exp(), 1e-12);
        let g = MolarEnergy::new(-30.0e3);
        let k = equilibrium_constant(g, t, r).expect("k");
        assert!(k > 0.0);
    }

    #[test]
    fn nernst_and_cell_constants() {
        let r = 8.314462618;
        let f = 96485.33212;
        let t = Temperature::new(298.15);
        let e = nernst_potential(Voltage::new(0.340), 2.0, 100.0, t, r, f, 1.0).expect("e");
        near(e.value(), 0.2808, 5e-4);
        let e0 = cell_standard_potential(Voltage::new(0.340), Voltage::new(-0.762));
        let logk = log10_equilibrium_constant(e0, 2.0, t, r, f).expect("K");
        near(logk, 37.2, 2e-3);
    }

    #[test]
    fn flory_and_condensation_identities() {
        let p = 0.9;
        let mut sum_w = 0.0;
        let mut sum_n = 0.0;
        for n in 1..=2000 {
            sum_w += flory_weight_fraction(p, n).expect("w");
            sum_n += flory_number_fraction(p, n).expect("n");
        }
        near(sum_w, 1.0, 1e-9);
        near(sum_n, 1.0, 1e-3);
        near(carothers_xn(0.5).expect("x"), 2.0, 1e-12);
        near(
            carothers_xn_ratio(0.9, 0.99).expect("x"),
            1.9 / (1.9 - 2.0 * 0.9 * 0.99),
            1e-12,
        );
        near(gel_point(3.0).expect("pc"), 0.5, 1e-12);
        let rate = radical_polymerization_rate(
            100.0,
            MolarConcentration::new(1000.0),
            MolarConcentration::new(10.0),
            0.5,
            1.0e-5,
            1.0e7,
        )
        .expect("rate");
        near(
            rate.value(),
            100.0 * 1000.0 * (0.5 * 1e-5 * 10.0 / 1e7_f64).sqrt(),
            1e-12,
        );
    }

    #[test]
    fn depolymerization_ceiling_and_kinetics() {
        let r = 8.314462618;
        let dh = MolarEnergy::new(-50.0e3);
        let ds = -120.0;
        let tc = ceiling_temperature(dh, ds, MolarConcentration::new(1000.0), r).expect("tc");
        near(tc.value(), 416.6667, 1e-5);
        let g = polymerization_gibbs(dh, ds, MolarConcentration::new(1000.0), tc, r).expect("g");
        near(g.value(), 0.0, 1e-9);
        let path = depolymerization_rk4(0.01, Time::new(1.0), 100).expect("rk");
        let last = path[path.len() - 1];
        near(
            last.1,
            depolymerization_fraction(0.01, last.0).expect("f"),
            1e-9,
        );
    }

    #[test]
    fn combustion_pyrolysis_and_photo() {
        let s = methane_combustion();
        assert_eq!(combustion_element_residual(&s), [0.0, 0.0, 0.0]);
        near(
            combustion_heat_per_mass(MolarEnergy::new(-890.4e3), 0.01604).expect("h"),
            55.51e6,
            1e-3,
        );
        let t = equilibrium_decomposition_temperature(MolarEnergy::new(178.0e3), 160.6).expect("t");
        near(t.value(), 1108.34, 1e-4);
        let e = photon_energy(Length::new(400.0e-9), 6.62607015e-34, 299792458.0).expect("e");
        let ev = e.value() / 1.602176634e-19;
        near(ev, 3.0996, 1e-3);
        let a = beer_lambert_absorbance(1000.0, MolarConcentration::new(0.01), Length::new(0.01))
            .expect("a");
        near(a, 0.1, 1e-12);
        near(absorbed_fraction(a).expect("frac"), 0.20567, 1e-3);
    }

    #[test]
    fn autocatalysis_and_potential() {
        let r = 8.314462618;
        let t = 298.15;
        let pi = osmotic_pressure_van_t_hoff(MolarConcentration::new(1.0), Temperature::new(t), r)
            .expect("pi");
        near(pi.value(), 2478.96, 1e-4);
        let vw = 1.8e-5;
        let nw = 1.0 / vw;
        let xw = nw / (nw + 1.0);
        let pir = osmotic_pressure_raoult(xw, Temperature::new(t), r, vw).expect("pir");
        assert!(((pi.value() - pir.value()) / pir.value()).abs() < 1e-4);
        let tt = autocatalysis_time_to_fraction(0.01, 1.0, 1.0, 0.5).expect("tt");
        let at = autocatalysis_analytic(0.01, 1.0, 1.0, tt).expect("x");
        near(at, 0.5, 1e-12);
        let c = gibbs_thomson_concentration(
            MolarConcentration::new(100.0),
            SurfaceTension::new(0.03),
            MolarVolume::new(2.7e-5),
            Length::new(1.0e-8),
            Temperature::new(t),
            r,
        )
        .expect("c");
        assert!(c.value() > 100.0);
    }
}
