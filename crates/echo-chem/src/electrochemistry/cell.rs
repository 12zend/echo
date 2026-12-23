//! Lumped battery cell (PH-24-001 T0/T1, with the Butler–Volmer electrode option of T2).
//!
//! State: remaining charge `q` (C), RC polarization voltage `V₁` (V), temperature `T` (K).
//!
//! - Coulomb counting: `dq/dt = −I` (discharge `I > 0`).
//! - RC pair: `C₁ dV₁/dt = I − V₁/R₁`, integrated exactly over each step.
//! - Terminal voltage: `V = OCV(SOC) + η₊ − η₋ − I R_int − V₁`. The electrode
//!   overpotentials `η±` come from [`ElectrodeKinetics`] when given, otherwise they are zero.
//! - Heat (irreversible part only): `Q̇ = I (OCV − V) ≥ 0` for both discharge and charge.
//!   The entropic term `I T dOCV/dT` is not included (its `dOCV/dT` is not given here).
//!   The cell is adiabatic: `C_th dT/dt = Q̇`. Thermal runaway is not modelled here.
//!
//! Terms: PH-24-001, PH-24-002

use echo_core::units::{
    Area, Dimensionless, ElectricCharge, ElectricCurrent, Power, Temperature, Time,
};

use super::kinetics::ButlerVolmer;
use super::units::{Capacitance, CurrentDensity, HeatCapacity, Resistance, Voltage};
use super::{ElectrochemError, ElectrochemResult};

/// Electrode kinetics for both electrodes of a cell with a common geometric area.
///
/// `negative` is the negative electrode (oxidation during discharge). `positive` is the
/// positive electrode (reduction during discharge). Their currents are `+I/A` and `−I/A`.
///
/// Terms: PH-24-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectrodeKinetics {
    /// Negative electrode kinetics.
    pub negative: ButlerVolmer,
    /// Positive electrode kinetics.
    pub positive: ButlerVolmer,
    /// Electrode area (m²), the same for both electrodes.
    pub area: Area,
}

impl ElectrodeKinetics {
    /// Polarization `η₊ − η₋` at cell current `I` (positive for discharge is negative).
    ///
    /// Terms: PH-24-002
    pub fn polarization(&self, current: ElectricCurrent) -> ElectrochemResult<Voltage> {
        if !(self.area.value() > 0.0 && self.area.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput("electrode area must be > 0"));
        }
        let j = current.value() / self.area.value();
        let eta_neg = self.negative.overpotential(CurrentDensity::new(j))?;
        let eta_pos = self.positive.overpotential(CurrentDensity::new(-j))?;
        Ok(Voltage::new(eta_pos.value() - eta_neg.value()))
    }
}

/// Lumped cell parameters.
///
/// Terms: PH-24-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellParameters {
    q_max: f64,
    r_int: f64,
    r1: f64,
    c1: f64,
    heat_capacity: f64,
}

/// Dynamic state of the lumped cell.
///
/// Terms: PH-24-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellState {
    /// Remaining charge.
    pub charge: ElectricCharge,
    /// RC polarization voltage.
    pub polarization_voltage: Voltage,
    /// Cell temperature.
    pub temperature: Temperature,
}

impl CellParameters {
    /// Creates parameters. `r1` and `c1` describe one RC polarization pair, which must
    /// be positive. `r_int` is the ohmic internal resistance and may be zero.
    ///
    /// Terms: PH-24-001
    pub fn new(
        q_max: ElectricCharge,
        r_int: Resistance,
        r1: Resistance,
        c1: Capacitance,
        heat_capacity: HeatCapacity,
    ) -> ElectrochemResult<Self> {
        let checks = [
            (q_max.value(), "maximum charge must be > 0"),
            (r1.value(), "RC resistance must be > 0"),
            (c1.value(), "RC capacitance must be > 0"),
            (heat_capacity.value(), "heat capacity must be > 0"),
        ];
        for (value, msg) in checks {
            if !(value > 0.0 && value.is_finite()) {
                return Err(ElectrochemError::InvalidInput(msg));
            }
        }
        if !(r_int.value() >= 0.0 && r_int.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput(
                "internal resistance must be >= 0",
            ));
        }
        Ok(Self {
            q_max: q_max.value(),
            r_int: r_int.value(),
            r1: r1.value(),
            c1: c1.value(),
            heat_capacity: heat_capacity.value(),
        })
    }

    /// State of charge `q / q_max`.
    ///
    /// Terms: PH-24-001
    #[must_use]
    pub fn soc(&self, state: &CellState) -> Dimensionless {
        Dimensionless::new(state.charge.value() / self.q_max)
    }

    /// Terminal voltage at current `I`, with the open-circuit voltage `ocv` already evaluated.
    ///
    /// Terms: PH-24-001
    pub fn terminal_voltage(
        &self,
        state: &CellState,
        current: ElectricCurrent,
        ocv: Voltage,
        kinetics: Option<&ElectrodeKinetics>,
    ) -> ElectrochemResult<Voltage> {
        let eta = match kinetics {
            Some(k) => k.polarization(current)?.value(),
            None => 0.0,
        };
        Ok(Voltage::new(
            ocv.value() + eta - current.value() * self.r_int - state.polarization_voltage.value(),
        ))
    }

    /// Advances the state by `dt` at constant current `I` (discharge positive).
    ///
    /// `ocv_of_soc` gives the open-circuit voltage as a function of the state of charge.
    /// Returns the heat power generated during the step, evaluated at the start of the step.
    ///
    /// Terms: PH-24-001
    pub fn step(
        &self,
        state: &mut CellState,
        current: ElectricCurrent,
        dt: Time,
        ocv_of_soc: &dyn Fn(Dimensionless) -> Voltage,
        kinetics: Option<&ElectrodeKinetics>,
    ) -> ElectrochemResult<Power> {
        if !(dt.value() > 0.0 && dt.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput("time step must be > 0"));
        }
        let ocv = ocv_of_soc(self.soc(state));
        let v = self.terminal_voltage(state, current, ocv, kinetics)?;
        let heat = current.value() * (ocv.value() - v.value());

        // Exact RC update for constant current over the step.
        let tau = self.r1 * self.c1;
        let decay = (-dt.value() / tau).exp();
        let v1_next =
            state.polarization_voltage.value() * decay + current.value() * self.r1 * (1.0 - decay);

        state.charge = ElectricCharge::new(state.charge.value() - current.value() * dt.value());
        state.polarization_voltage = Voltage::new(v1_next);
        let temperature = state.temperature.value() + heat * dt.value() / self.heat_capacity;
        state.temperature = Temperature::new(temperature);
        Ok(Power::new(heat))
    }

    /// Discharges at constant current until the terminal voltage falls below `v_cut`,
    /// or the charge reaches zero. Returns the charge delivered.
    ///
    /// Terms: PH-24-001
    pub fn discharge_capacity(
        &self,
        start: CellState,
        current: ElectricCurrent,
        v_cut: Voltage,
        dt: Time,
        ocv_of_soc: &dyn Fn(Dimensionless) -> Voltage,
        kinetics: Option<&ElectrodeKinetics>,
    ) -> ElectrochemResult<ElectricCharge> {
        if current.value().is_nan() || current.value() <= 0.0 {
            return Err(ElectrochemError::InvalidInput(
                "discharge current must be > 0",
            ));
        }
        let mut state = start;
        let max_steps = 10_000_000usize;
        for _ in 0..max_steps {
            let ocv = ocv_of_soc(self.soc(&state));
            let v = self.terminal_voltage(&state, current, ocv, kinetics)?;
            if v.value() < v_cut.value() || state.charge.value() <= 0.0 {
                break;
            }
            // Do not take the charge below zero: shorten the last step to the empty point.
            let remaining = state.charge.value() / current.value();
            let step_dt = if remaining < dt.value() {
                Time::new(remaining)
            } else {
                dt
            };
            self.step(&mut state, current, step_dt, ocv_of_soc, kinetics)?;
        }
        Ok(ElectricCharge::new(
            start.charge.value() - state.charge.value(),
        ))
    }
}
