//! Lumped thermal model of a battery cell and thermal-runaway onset (PH-24-007).
//!
//! Heat balance of the cell (lumped, 0-D):
//!
//! ```text
//! m c_p dT/dt = Q_ec + Q_rx - h A (T - T_a),           (10)
//! Q_rx = m_r A_r DeltaH_r exp(-E_r / (R T_eff)),        (11)
//! dm_r/dt = -m_r A_r exp(-E_r / (R T_eff)),
//! Q_ec = I (OCV - V) - I T dOCV/dT,                     (12)
//! ```
//!
//! `T_eff = T - onset_shift` carries the counterfactual onset shift
//! (`chem.thermal.onset.shift`, 0 K in reality): a positive shift raises the temperature
//! at which the side reaction starts, a negative shift lowers it.
//!
//! Sign convention (PH-24-001): discharge current `I > 0`. The ohmic loss `I (OCV - V)`
//! is non-negative in both discharge and charge. The entropic term `-I T dOCV/dT` is
//! positive when `dOCV/dT < 0` during discharge (heat release).
//!
//! Semenov criterion: runaway is possible when the slope of the side-reaction heat with
//! temperature exceeds the cooling slope, `dQ_rx/dT > h A` at some temperature. The
//! integrator uses classical RK4 on the two-state `(T, remaining fraction)` system; it is
//! intended for the lumped T0/T1 scope and the caller chooses `dt`.
//!
//! Terms: PH-24-007

use super::{
    Area, BatteryError, BatteryResult, ElectricCurrent, Frequency, HeatTransfer, Mass, MolarEnergy,
    Power, SpecificEnergy, SpecificHeat, Temperature, Time, Voltage, non_negative, positive,
};
use crate::electrochemistry::constants::GAS_CONSTANT;

/// Lumped cell heat capacities and cooling.
///
/// Terms: PH-24-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedCell {
    /// Cell mass `m` (kg).
    pub mass: Mass,
    /// Specific heat `c_p` (J kg⁻¹ K⁻¹).
    pub specific_heat: SpecificHeat,
    /// Cooling area `A` (m²).
    pub area: Area,
    /// Heat-transfer coefficient `h` (W m⁻² K⁻¹).
    pub heat_transfer: HeatTransfer,
    /// Ambient temperature `T_a` (K).
    pub ambient: Temperature,
}

/// Side reaction with Arrhenius rate and heat release.
///
/// Terms: PH-24-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SideReaction {
    /// Initial reactant mass `m_r0` (kg).
    pub reactant_mass: Mass,
    /// Frequency factor `A_r` (s⁻¹).
    pub frequency: Frequency,
    /// Activation energy `E_r` (J mol⁻¹).
    pub activation_energy: MolarEnergy,
    /// Reaction heat per unit reactant mass `DeltaH_r` (J kg⁻¹), positive for heat release.
    pub reaction_heat: SpecificEnergy,
}

/// Thermal state of the lumped cell.
///
/// Terms: PH-24-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalState {
    /// Cell temperature (K).
    pub temperature: Temperature,
    /// Remaining fraction of the side-reaction reactant, in `[0, 1]`.
    pub remaining: f64,
}

fn check_side(reaction: &SideReaction) -> BatteryResult<()> {
    non_negative(reaction.reactant_mass.value(), "reactant mass must be >= 0")?;
    non_negative(reaction.frequency.value(), "frequency must be >= 0")?;
    if !reaction.activation_energy.value().is_finite() {
        return Err(BatteryError::InvalidInput(
            "activation energy must be finite",
        ));
    }
    non_negative(
        reaction.reaction_heat.value(),
        "reaction heat per mass must be >= 0",
    )?;
    Ok(())
}

/// Electrochemical heat `Q_ec = I (OCV - V) - I T dOCV/dT` (W).
///
/// `docv_dt` is `∂OCV/∂T` in V K⁻¹.
///
/// # Errors
///
/// `InvalidInput` for non-positive temperature or non-finite inputs.
///
/// Terms: PH-24-007
pub fn electrochemical_heat(
    current: ElectricCurrent,
    ocv: Voltage,
    terminal: Voltage,
    docv_dt: f64,
    temperature: Temperature,
) -> BatteryResult<Power> {
    let t = positive(temperature.value(), "temperature must be > 0 K")?;
    if !(current.value().is_finite()
        && ocv.value().is_finite()
        && terminal.value().is_finite()
        && docv_dt.is_finite())
    {
        return Err(BatteryError::InvalidInput("inputs must be finite"));
    }
    let i = current.value();
    Ok(Power::new(
        i * (ocv.value() - terminal.value()) - i * t * docv_dt,
    ))
}

/// Arrhenius rate constant of the side reaction at `temperature`,
/// `A_r exp(-E_r / (R (T - onset_shift)))` (s⁻¹).
///
/// # Errors
///
/// `InvalidInput` for a negative shift, non-positive effective temperature, negative
/// frequency or non-finite inputs.
///
/// Terms: PH-24-007
pub fn side_reaction_rate(
    reaction: &SideReaction,
    temperature: Temperature,
    onset_shift: f64,
) -> BatteryResult<Frequency> {
    check_side(reaction)?;
    if !onset_shift.is_finite() {
        return Err(BatteryError::InvalidInput("onset shift must be finite"));
    }
    let t_eff = temperature.value() - onset_shift;
    if !(t_eff.is_finite() && t_eff > 0.0) {
        return Err(BatteryError::OutsideValidity(
            "effective temperature must be > 0 K",
        ));
    }
    let exponent = -reaction.activation_energy.value() / (GAS_CONSTANT.value() * t_eff);
    Ok(Frequency::new(reaction.frequency.value() * exponent.exp()))
}

/// Side-reaction heat power `Q_rx = remaining * m_r0 * A_r * DeltaH_r * exp(...)` (W).
///
/// # Errors
///
/// Propagates [`side_reaction_rate`]; `InvalidInput` for a remaining fraction outside
/// `[0, 1]`.
///
/// Terms: PH-24-007
pub fn side_reaction_power(
    reaction: &SideReaction,
    remaining: f64,
    temperature: Temperature,
    onset_shift: f64,
) -> BatteryResult<Power> {
    if !(remaining.is_finite() && (0.0..=1.0).contains(&remaining)) {
        return Err(BatteryError::InvalidInput(
            "remaining fraction must lie in [0, 1]",
        ));
    }
    let k = side_reaction_rate(reaction, temperature, onset_shift)?;
    Ok(Power::new(
        remaining * reaction.reactant_mass.value() * k.value() * reaction.reaction_heat.value(),
    ))
}

/// Cooling power `h A (T - T_a)` (W).
///
/// # Errors
///
/// `InvalidInput` for non-finite values.
///
/// Terms: PH-24-007
pub fn cooling_power(cell: &LumpedCell, temperature: Temperature) -> BatteryResult<Power> {
    let h_a = positive(cell.heat_transfer.value(), "heat transfer must be > 0")?
        * positive(cell.area.value(), "area must be > 0")?;
    if !temperature.value().is_finite() {
        return Err(BatteryError::InvalidInput("temperature must be finite"));
    }
    Ok(Power::new(
        h_a * (temperature.value() - cell.ambient.value()),
    ))
}

/// Adiabatic temperature rise from full consumption of the side reaction,
/// `DeltaT_ad = m_r0 DeltaH_r / (m c_p)` (K).
///
/// # Errors
///
/// `InvalidInput` for a non-positive cell mass or specific heat, or invalid reaction.
///
/// Terms: PH-24-007
pub fn adiabatic_temperature_rise(
    cell: &LumpedCell,
    reaction: &SideReaction,
) -> BatteryResult<Temperature> {
    check_side(reaction)?;
    let m = positive(cell.mass.value(), "cell mass must be > 0")?;
    let cp = positive(cell.specific_heat.value(), "specific heat must be > 0")?;
    Ok(Temperature::new(
        reaction.reactant_mass.value() * reaction.reaction_heat.value() / (m * cp),
    ))
}

/// Semenov margin `dQ_rx/dT - h A` (W K⁻¹) at `remaining = 1`.
///
/// Positive means the heat production grows faster with temperature than cooling at this
/// temperature, so thermal runaway is possible.
///
/// # Errors
///
/// Propagates the side-reaction checks; `InvalidInput` for invalid cell values.
///
/// Terms: PH-24-007
pub fn semenov_margin(
    cell: &LumpedCell,
    reaction: &SideReaction,
    temperature: Temperature,
    onset_shift: f64,
) -> BatteryResult<f64> {
    let q_rx = side_reaction_power(reaction, 1.0, temperature, onset_shift)?;
    let t_eff = temperature.value() - onset_shift;
    if !(t_eff.is_finite() && t_eff > 0.0) {
        return Err(BatteryError::OutsideValidity(
            "effective temperature must be > 0 K",
        ));
    }
    let slope =
        q_rx.value() * reaction.activation_energy.value() / (GAS_CONSTANT.value() * t_eff * t_eff);
    let h_a = positive(cell.heat_transfer.value(), "heat transfer must be > 0")?
        * positive(cell.area.value(), "area must be > 0")?;
    Ok(slope - h_a)
}

/// Right-hand side `d(T, remaining)/dt` at state `s` with constant electrochemical heat.
fn rhs(
    cell: &LumpedCell,
    reaction: &SideReaction,
    onset_shift: f64,
    q_ec_w: f64,
    s: [f64; 2],
) -> BatteryResult<[f64; 2]> {
    let temperature = Temperature::new(s[0]);
    let q_rx = side_reaction_power(reaction, s[1].clamp(0.0, 1.0), temperature, onset_shift)?;
    let cooling = cooling_power(cell, temperature)?;
    let capacity = cell.mass.value() * cell.specific_heat.value();
    let d_t = (q_ec_w + q_rx.value() - cooling.value()) / capacity;
    let k = side_reaction_rate(reaction, temperature, onset_shift)?;
    let d_remaining = -s[1] * k.value();
    Ok([d_t, d_remaining])
}

/// Integrates the lumped thermal model over `duration` with `steps` uniform RK4 steps.
///
/// Returns `(time, state)` at every step including `t = 0`. `q_ec` is the constant
/// electrochemical heat input (W) over the interval.
///
/// # Errors
///
/// `InvalidInput` for a non-positive step count, negative duration, invalid cell or
/// reaction, or a non-finite intermediate state.
///
/// Terms: PH-24-007
pub fn integrate_lumped(
    cell: &LumpedCell,
    reaction: &SideReaction,
    onset_shift: f64,
    initial: ThermalState,
    q_ec: Power,
    duration: Time,
    steps: usize,
) -> BatteryResult<Vec<(Time, ThermalState)>> {
    let total = non_negative(duration.value(), "duration must be >= 0")?;
    if steps == 0 {
        return Err(BatteryError::InvalidInput("steps must be >= 1"));
    }
    positive(cell.mass.value(), "cell mass must be > 0")?;
    positive(cell.specific_heat.value(), "specific heat must be > 0")?;
    positive(cell.heat_transfer.value(), "heat transfer must be > 0")?;
    positive(cell.area.value(), "area must be > 0")?;
    check_side(reaction)?;
    if !initial.temperature.value().is_finite()
        || !(0.0..=1.0).contains(&initial.remaining)
        || !q_ec.value().is_finite()
    {
        return Err(BatteryError::InvalidInput("invalid initial state"));
    }
    let dt = total / steps as f64;
    let mut s = [initial.temperature.value(), initial.remaining];
    let mut out = Vec::with_capacity(steps + 1);
    out.push((
        Time::new(0.0),
        ThermalState {
            temperature: Temperature::new(s[0]),
            remaining: s[1],
        },
    ));
    for step in 1..=steps {
        let k1 = rhs(cell, reaction, onset_shift, q_ec.value(), s)?;
        let s2 = [s[0] + 0.5 * dt * k1[0], s[1] + 0.5 * dt * k1[1]];
        let k2 = rhs(cell, reaction, onset_shift, q_ec.value(), s2)?;
        let s3 = [s[0] + 0.5 * dt * k2[0], s[1] + 0.5 * dt * k2[1]];
        let k3 = rhs(cell, reaction, onset_shift, q_ec.value(), s3)?;
        let s4 = [s[0] + dt * k3[0], s[1] + dt * k3[1]];
        let k4 = rhs(cell, reaction, onset_shift, q_ec.value(), s4)?;
        s = [
            s[0] + dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            (s[1] + dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])).clamp(0.0, 1.0),
        ];
        if !s[0].is_finite() || s[0] > 5000.0 {
            return Err(BatteryError::OutsideValidity(
                "temperature diverged in explicit integration",
            ));
        }
        out.push((
            Time::new(step as f64 * dt),
            ThermalState {
                temperature: Temperature::new(s[0]),
                remaining: s[1],
            },
        ));
    }
    Ok(out)
}
