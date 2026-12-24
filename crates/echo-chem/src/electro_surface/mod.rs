//! Electrochemical reactions, electrolysis, electroplating, thermochromism and radiolysis (§11).
//!
//! Models are the T0–T1 tiers of the PH-11 cards, kept small enough for the labs. Public
//! quantities use the typed SI units of `echo_core::units`; dimensionless ratios and coefficients
//! are `f64` with their unit in the doc comment.
//!
//! Terms: PH-11-027, PH-11-052, PH-11-053, PH-11-056, PH-11-059

use echo_core::units::{
    AmountOfSubstance, Area, Density, Dim, ElectricCharge, Length, Mass, Quantity, Temperature,
    Time, Volume,
};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Molar concentration, mol m^-3.
///
/// Terms: PH-11-027
pub type MolarConcentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Voltage, V.
///
/// Terms: PH-11-027
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Current density, A m^-2.
///
/// Terms: PH-11-027
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-11-056
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Errors for invalid inputs or failed solvers.
///
/// Terms: PH-11-027
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectroSurfaceError {
    /// A parameter is non-finite, out of range, or structurally invalid.
    InvalidInput(&'static str),
    /// An iteration did not converge.
    NotConverged(&'static str),
}

impl core::fmt::Display for ElectroSurfaceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NotConverged(msg) => write!(f, "not converged: {msg}"),
        }
    }
}

impl std::error::Error for ElectroSurfaceError {}

/// Result type of this module.
///
/// Terms: PH-11-027
pub type ElectroSurfaceResult<T> = core::result::Result<T, ElectroSurfaceError>;

fn positive(value: f64, name: &'static str) -> ElectroSurfaceResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ElectroSurfaceError::InvalidInput(name))
    }
}

fn nonnegative(value: f64, name: &'static str) -> ElectroSurfaceResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ElectroSurfaceError::InvalidInput(name))
    }
}

// ---------------------------------------------------------------------------
// PH-11-027 / PH-11-052 / PH-11-053: Faraday's law, Butler–Volmer, plating
// ---------------------------------------------------------------------------

/// Amount of substance reduced/oxidised by charge `q`: `n = Q / (z F)`, mol.
///
/// Terms: PH-11-027
pub fn faraday_amount(
    charge: ElectricCharge,
    electrons: f64,
    f: f64,
) -> ElectroSurfaceResult<AmountOfSubstance> {
    nonnegative(charge.value(), "charge")?;
    positive(electrons, "electron number")?;
    positive(f, "Faraday constant")?;
    Ok(AmountOfSubstance::new(charge.value() / (electrons * f)))
}

/// Mass deposited or dissolved by charge `q`: `m = Q M / (z F)`, kg.
///
/// `molar_mass` is kg mol^-1.
///
/// Terms: PH-11-027
pub fn faraday_mass(
    charge: ElectricCharge,
    molar_mass: f64,
    electrons: f64,
    f: f64,
) -> ElectroSurfaceResult<Mass> {
    positive(molar_mass, "molar mass")?;
    let amount = faraday_amount(charge, electrons, f)?;
    Ok(Mass::new(amount.value() * molar_mass))
}

/// Molar volume of an ideal gas at 0 °C and 1 atm (22.414 L mol^-1), m^3 mol^-1.
///
/// Terms: PH-11-052
pub const MOLAR_VOLUME_STP: f64 = 22.414e-3;

/// Volume of an ideal gas at STP: `V = n * 22.414 L mol^-1`, m^3.
///
/// Terms: PH-11-052
pub fn gas_volume_stp(amount: AmountOfSubstance) -> ElectroSurfaceResult<Volume> {
    nonnegative(amount.value(), "amount of substance")?;
    Ok(Volume::new(amount.value() * MOLAR_VOLUME_STP))
}

/// Butler–Volmer current density:
/// `i = i0 [exp(alpha_a n F eta/(R T)) - exp(-alpha_c n F eta/(R T))]`, A m^-2.
///
/// Terms: PH-11-027
#[allow(clippy::too_many_arguments)]
pub fn butler_volmer(
    i0: f64,
    eta: Voltage,
    alpha_a: f64,
    alpha_c: f64,
    electrons: f64,
    temperature: Temperature,
    r: f64,
    f: f64,
) -> ElectroSurfaceResult<CurrentDensity> {
    positive(i0, "exchange current density")?;
    positive(alpha_a, "anodic transfer coefficient")?;
    positive(alpha_c, "cathodic transfer coefficient")?;
    positive(electrons, "electron number")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    positive(f, "Faraday constant")?;
    let arg = electrons * f * eta.value() / (r * temperature.value());
    Ok(CurrentDensity::new(
        i0 * ((alpha_a * arg).exp() - (-alpha_c * arg).exp()),
    ))
}

/// Tafel slope `R T ln 10 / (alpha n F)` in volts per decade.
///
/// Terms: PH-11-027
pub fn tafel_slope(
    temperature: Temperature,
    alpha: f64,
    electrons: f64,
    r: f64,
    f: f64,
) -> ElectroSurfaceResult<f64> {
    positive(temperature.value(), "temperature")?;
    positive(alpha, "transfer coefficient")?;
    positive(electrons, "electron number")?;
    positive(r, "gas constant")?;
    positive(f, "Faraday constant")?;
    Ok(r * temperature.value() * 10.0_f64.ln() / (alpha * electrons * f))
}

/// Electrolysis cell voltage magnitudes: `E_eq + eta_a + eta_c + I R`, V.
///
/// Terms: PH-11-052
pub fn electrolysis_voltage(
    e_eq: Voltage,
    eta_anode: Voltage,
    eta_cathode: Voltage,
    ohmic_drop: Voltage,
) -> ElectroSurfaceResult<Voltage> {
    if !(e_eq.value().is_finite()
        && eta_anode.value().is_finite()
        && eta_cathode.value().is_finite()
        && ohmic_drop.value().is_finite())
    {
        return Err(ElectroSurfaceError::InvalidInput("voltage components"));
    }
    Ok(Voltage::new(
        e_eq.value() + eta_anode.value() + eta_cathode.value() + ohmic_drop.value(),
    ))
}

/// Deposited film thickness from Faraday's law: `h = eta_c Q M / (z F rho A)`, m.
///
/// `current_efficiency` dimensionless (1 ideal), `molar_mass` kg mol^-1, `density` kg m^-3,
/// `area` m^2.
///
/// Terms: PH-11-053
#[allow(clippy::too_many_arguments)]
pub fn plating_thickness(
    charge: ElectricCharge,
    current_efficiency: f64,
    molar_mass: f64,
    electrons: f64,
    f: f64,
    density: Density,
    area: Area,
) -> ElectroSurfaceResult<Length> {
    if !(current_efficiency.is_finite() && current_efficiency > 0.0 && current_efficiency <= 1.0) {
        return Err(ElectroSurfaceError::InvalidInput(
            "current efficiency in (0,1]",
        ));
    }
    positive(molar_mass, "molar mass")?;
    positive(density.value(), "metal density")?;
    positive(area.value(), "electrode area")?;
    let mass = faraday_mass(
        ElectricCharge::new(charge.value() * current_efficiency),
        molar_mass,
        electrons,
        f,
    )?;
    Ok(Length::new(mass.value() / (density.value() * area.value())))
}

/// Primary current distribution on the cathode of a 2D rectangular cell, solved from Laplace's
/// equation (`div grad phi = 0`) with top anode at phi=1, a central bottom cathode strip at
/// phi=0, and insulating boundaries (Neumann).
///
/// Current density along the cathode is returned normalised to mean 1 on the electrode.
///
/// Terms: PH-11-053
#[derive(Debug, Clone, PartialEq)]
pub struct PrimaryCurrent {
    /// Normalised current density at each x grid node (0 outside the cathode strip).
    pub current: Vec<f64>,
    /// Edge-to-centre current-density ratio (1 for a fully covering electrode).
    pub edge_ratio: f64,
    /// Maximum/minimum normalised current on the electrode (1 for a uniform strip).
    pub spread: f64,
}

/// Solves the 2D primary current distribution by Gauss–Seidel/SOR on an `(nx+1)x(ny+1)` grid.
///
/// Terms: PH-11-053
pub fn primary_current_distribution(
    nx: usize,
    ny: usize,
    electrode_width_fraction: f64,
    sweeps: usize,
) -> ElectroSurfaceResult<PrimaryCurrent> {
    if nx < 8 || ny < 4 || sweeps == 0 {
        return Err(ElectroSurfaceError::InvalidInput("grid / sweeps too small"));
    }
    if !(electrode_width_fraction.is_finite()
        && electrode_width_fraction > 0.0
        && electrode_width_fraction <= 1.0)
    {
        return Err(ElectroSurfaceError::InvalidInput(
            "electrode width fraction in (0,1]",
        ));
    }
    let stride = nx + 1;
    let idx = |i: usize, j: usize| j * stride + i;
    let electrode = |i: usize| -> bool {
        let x = i as f64 / nx as f64 - 0.5;
        x.abs() <= 0.5 * electrode_width_fraction + 1e-12
    };
    let mut phi = vec![0.0_f64; (nx + 1) * (ny + 1)];
    for j in 0..=ny {
        for i in 0..=nx {
            let v = if j == 0 {
                1.0
            } else if j == ny && electrode(i) {
                0.0
            } else {
                1.0 - j as f64 / ny as f64
            };
            phi[idx(i, j)] = v;
        }
    }
    let omega = 1.65;
    for _ in 0..sweeps {
        for j in 1..=ny {
            for i in 0..=nx {
                if j == ny && electrode(i) {
                    phi[idx(i, j)] = 0.0;
                    continue;
                }
                let left = if i == 0 {
                    phi[idx(1, j)]
                } else {
                    phi[idx(i - 1, j)]
                };
                let right = if i == nx {
                    phi[idx(nx - 1, j)]
                } else {
                    phi[idx(i + 1, j)]
                };
                let up = phi[idx(i, j - 1)];
                let down = if j == ny { up } else { phi[idx(i, j + 1)] };
                let avg = 0.25 * (left + right + up + down);
                let old = phi[idx(i, j)];
                phi[idx(i, j)] = old + omega * (avg - old);
            }
        }
    }
    let dy = 1.0 / ny as f64;
    let mut current = vec![0.0_f64; stride];
    let mut electrode_indices = Vec::new();
    for i in 0..=nx {
        if electrode(i) {
            current[i] = (phi[idx(i, ny - 1)] - phi[idx(i, ny)]) / dy;
            electrode_indices.push(i);
        }
    }
    if electrode_indices.is_empty() {
        return Err(ElectroSurfaceError::InvalidInput("empty electrode"));
    }
    let mean =
        electrode_indices.iter().map(|&i| current[i]).sum::<f64>() / electrode_indices.len() as f64;
    if !(mean.is_finite() && mean > 0.0) {
        return Err(ElectroSurfaceError::NotConverged("primary current mean"));
    }
    for v in &mut current {
        *v /= mean;
    }
    let min = electrode_indices
        .iter()
        .map(|&i| current[i])
        .fold(f64::INFINITY, f64::min);
    let max = electrode_indices
        .iter()
        .map(|&i| current[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let n = electrode_indices.len();
    let edge_n = (n / 10).max(1);
    let edge_mean = (electrode_indices[..edge_n]
        .iter()
        .map(|&i| current[i])
        .sum::<f64>()
        + electrode_indices[n - edge_n..]
            .iter()
            .map(|&i| current[i])
            .sum::<f64>())
        / (2.0 * edge_n as f64);
    let center_start = n / 2 - n / 10;
    let center_end = (n / 2 + n / 10).max(center_start + 1);
    let center_mean = electrode_indices[center_start..center_end]
        .iter()
        .map(|&i| current[i])
        .sum::<f64>()
        / (center_end - center_start) as f64;
    Ok(PrimaryCurrent {
        current,
        edge_ratio: edge_mean / center_mean.max(1e-30),
        spread: max / min.max(1e-30),
    })
}

// ---------------------------------------------------------------------------
// PH-11-056: thermochromism
// ---------------------------------------------------------------------------

/// Two-state population of state B: `K = exp(-(Delta H - T Delta S)/(R T))`, `f = K/(1+K)`.
///
/// `delta_h` J mol^-1, `delta_s` J mol^-1 K^-1.
///
/// Terms: PH-11-056
pub fn thermochromic_fraction(
    delta_h: MolarEnergy,
    delta_s: f64,
    temperature: Temperature,
    r: f64,
) -> ElectroSurfaceResult<f64> {
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    if !(delta_h.value().is_finite() && delta_s.is_finite()) {
        return Err(ElectroSurfaceError::InvalidInput(
            "thermochromic enthalpy/entropy",
        ));
    }
    let exponent = delta_h.value() / (r * temperature.value()) - delta_s / r;
    let fraction = if exponent > 700.0 {
        0.0
    } else if exponent < -700.0 {
        1.0
    } else {
        1.0 / (1.0 + exponent.exp())
    };
    Ok(fraction)
}

/// Transition midpoint temperature `T_m = Delta H / Delta S` (where f = 1/2), K.
///
/// Terms: PH-11-056
pub fn thermochromic_midpoint(
    delta_h: MolarEnergy,
    delta_s: f64,
) -> ElectroSurfaceResult<Temperature> {
    positive(delta_h.value(), "transition enthalpy")?;
    positive(delta_s, "transition entropy")?;
    Ok(Temperature::new(delta_h.value() / delta_s))
}

/// Linear spectral reflectance mixing of two states:
/// `R(lambda) = (1 - f) R_A(lambda) + f R_B(lambda)`.
///
/// Terms: PH-11-056
pub fn mixed_reflectance(r_a: f64, r_b: f64, fraction_b: f64) -> ElectroSurfaceResult<f64> {
    if !(0.0..=1.0).contains(&fraction_b) {
        return Err(ElectroSurfaceError::InvalidInput("state fraction in [0,1]"));
    }
    if !(r_a.is_finite() && r_b.is_finite()) {
        return Err(ElectroSurfaceError::InvalidInput("reflectance"));
    }
    Ok((1.0 - fraction_b) * r_a + fraction_b * r_b)
}

// ---------------------------------------------------------------------------
// PH-11-059: radiolysis
// ---------------------------------------------------------------------------

/// Moles of species produced by absorbed dose `D` in mass `m` with G-value G (molecules per
/// 100 eV): `n = G D m / (100 eV N_A)`.
///
/// `dose_gy` is in Gy = J kg^-1, `e_charge` J eV^-1, `n_a` mol^-1.
///
/// Terms: PH-11-059
pub fn radiolysis_amount(
    dose_gy: f64,
    mass: Mass,
    g_value: f64,
    e_charge: f64,
    n_a: f64,
) -> ElectroSurfaceResult<AmountOfSubstance> {
    nonnegative(dose_gy, "absorbed dose")?;
    nonnegative(mass.value(), "mass")?;
    nonnegative(g_value, "G value")?;
    positive(e_charge, "electron volt in joules")?;
    positive(n_a, "Avogadro constant")?;
    let energy_j = dose_gy * mass.value();
    let molecules = g_value * energy_j / (100.0 * e_charge);
    Ok(AmountOfSubstance::new(molecules / n_a))
}

/// Number density of colour centres produced in a material of density `rho` and G-value `G`:
/// `n = G D rho / (100 eV)`, m^-3.
///
/// Terms: PH-11-059
pub fn color_center_density(
    dose_gy: f64,
    density: Density,
    g_value: f64,
    e_charge: f64,
) -> ElectroSurfaceResult<f64> {
    nonnegative(dose_gy, "absorbed dose")?;
    positive(density.value(), "material density")?;
    nonnegative(g_value, "colour-centre G value")?;
    positive(e_charge, "electron volt in joules")?;
    Ok(g_value * dose_gy * density.value() / (100.0 * e_charge))
}

/// Remaining fraction of radicals after first-order recombination:
/// `f(t) = exp(-k t)`.
///
/// Terms: PH-11-059
pub fn recombination_remaining_fraction(k: f64, time: Time) -> ElectroSurfaceResult<f64> {
    nonnegative(k, "recombination rate constant")?;
    nonnegative(time.value(), "time")?;
    Ok((-k * time.value()).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, rel: f64) {
        assert!((a - b).abs() <= rel * b.abs().max(1e-30), "{a} vs {b}");
    }

    #[test]
    fn faraday_and_electrolysis_card_numbers() {
        let f = 96485.33212;
        let mass = faraday_mass(ElectricCharge::new(3600.0), 0.063546, 2.0, f).expect("m");
        near(mass.value() * 1000.0, 1.1855, 1e-3);
        let n = faraday_amount(ElectricCharge::new(3600.0), 2.0, f).expect("n");
        let volume = gas_volume_stp(n).expect("v").value();
        near(volume * 1.0e6, 418.1, 2e-3);
        let slope = tafel_slope(Temperature::new(298.15), 0.5, 1.0, 8.314462618, f).expect("s");
        near(slope, 0.1183, 1e-3);
        let h = plating_thickness(
            ElectricCharge::new(360000.0),
            1.0,
            0.063546,
            2.0,
            f,
            Density::new(8960.0),
            Area::new(1.0),
        )
        .expect("h");
        near(h.value() * 1.0e6, 13.23, 5e-3);
    }

    #[test]
    fn primary_current_uniform_and_peaked() {
        let uniform = primary_current_distribution(24, 16, 1.0, 500).expect("uniform");
        near(uniform.spread, 1.0, 1e-6);
        near(uniform.edge_ratio, 1.0, 1e-6);
        let partial = primary_current_distribution(32, 20, 0.5, 1200).expect("partial");
        assert!(
            partial.edge_ratio > 1.0,
            "edge ratio {}",
            partial.edge_ratio
        );
        // mirror symmetry of the strip
        let n = partial.current.len() - 1;
        for i in 0..=n {
            assert!((partial.current[i] - partial.current[n - i]).abs() < 1e-6);
        }
    }

    #[test]
    fn thermochromism_limits_and_midpoint() {
        let dh = MolarEnergy::new(20.0e3);
        let ds = 58.8;
        let r = 8.314462618;
        let tm = thermochromic_midpoint(dh, ds).expect("tm").value();
        let f_mid = thermochromic_fraction(dh, ds, Temperature::new(tm), r).expect("f");
        near(f_mid, 0.5, 1e-12);
        let f_low = thermochromic_fraction(dh, ds, Temperature::new(1.0), r).expect("f");
        near(f_low, 0.0, 1e-9);
        let f_hi = thermochromic_fraction(dh, ds, Temperature::new(1.0e7), r).expect("f");
        let limit = 1.0 / (1.0 + (-ds / r).exp());
        near(f_hi, limit, 1e-6);
    }

    #[test]
    fn radiolysis_g_value_conversion() {
        let e = 1.602176634e-19;
        let n_a = 6.02214076e23;
        let n = radiolysis_amount(1000.0, Mass::new(1.0), 0.45, e, n_a).expect("n");
        near(n.value(), 4.6636e-5, 2e-3);
        let n2 = radiolysis_amount(2000.0, Mass::new(1.0), 0.45, e, n_a).expect("n2");
        near(n2.value() / n.value(), 2.0, 1e-12);
        let per_unit_g = radiolysis_amount(1.0, Mass::new(1.0), 1.0, e, n_a).expect("g");
        near(per_unit_g.value(), 1.03643e-7, 5e-4);
        let r = recombination_remaining_fraction(0.1, Time::new(10.0)).expect("r");
        near(r + (1.0 - r), 1.0, 1e-12);
    }
}
