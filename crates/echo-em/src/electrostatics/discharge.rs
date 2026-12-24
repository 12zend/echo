//! Breakdown criteria, Paschen's law and RC discharge.
//!
//! Terms: PH-07-005

use echo_core::units::{ElectricCurrent, Length, Pressure, Time};

use super::{
    Capacitance, ElectricField, ElectrostaticsError, Resistance, Voltage, finite, positive,
};

/// One sample of an RC discharge.
///
/// Terms: PH-07-005
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DischargeSample {
    /// Time in second.
    pub time: Time<f64>,
    /// Voltage across the gap in volt.
    pub voltage: Voltage<f64>,
    /// Discharge current in ampere.
    pub current: ElectricCurrent<f64>,
}

/// Breakdown voltage `V_b = E_b d` of a uniform gap.
///
/// Terms: PH-07-005
pub fn breakdown_threshold(
    gap: Length<f64>,
    breakdown_field: ElectricField<f64>,
) -> Result<Voltage<f64>, ElectrostaticsError> {
    let d = positive(gap.value(), "gap must be positive")?;
    let eb = positive(breakdown_field.value(), "breakdown field must be positive")?;
    Ok(Voltage::new(eb * d))
}

/// Whether the gap voltage reaches the uniform-field breakdown condition `|V| >= E_b d`.
///
/// Terms: PH-07-005
pub fn discharges(
    voltage: Voltage<f64>,
    gap: Length<f64>,
    breakdown_field: ElectricField<f64>,
) -> Result<bool, ElectrostaticsError> {
    let v = finite(voltage.value(), "voltage must be finite")?;
    let threshold = breakdown_threshold(gap, breakdown_field)?.value();
    Ok(v.abs() >= threshold)
}

/// Paschen breakdown voltage of a gas gap,
/// `V_b = B p d / (ln(A p d) − ln(ln(1 + 1/γ)))`.
///
/// `a` is in m⁻¹ Pa⁻¹, `b` in V m⁻¹ Pa⁻¹ and `gamma` is the secondary emission coefficient.
/// Values of `p d` where the denominator is not positive are outside the model range.
///
/// Terms: PH-07-005
pub fn paschen_voltage(
    pressure: Pressure<f64>,
    gap: Length<f64>,
    a: f64,
    b: f64,
    gamma: f64,
) -> Result<Voltage<f64>, ElectrostaticsError> {
    let p = positive(pressure.value(), "pressure must be positive")?;
    let d = positive(gap.value(), "gap must be positive")?;
    let a = positive(a, "Paschen constant A must be positive")?;
    let b = positive(b, "Paschen constant B must be positive")?;
    let gamma = positive(gamma, "secondary emission coefficient must be positive")?;
    let x = a * p * d;
    if !(x.is_finite() && x > 0.0) {
        return Err(ElectrostaticsError::InvalidParameter(
            "pd out of floating range",
        ));
    }
    let c = (1.0 + 1.0 / gamma).ln().ln();
    let denominator = x.ln() - c;
    if !(denominator > 0.0 && denominator.is_finite()) {
        return Err(ElectrostaticsError::OutOfRange(
            "Paschen formula requires ln(A p d) > ln(ln(1 + 1/gamma))",
        ));
    }
    Ok(Voltage::new(b * p * d / denominator))
}

/// Integrates the RC discharge `dV/dt = −V / (R C)` with classical RK4.
///
/// The current is `I = V / R`; the analytic decay `V(t) = V₀ exp(−t / RC)` is left to the
/// independent checks.
///
/// Terms: PH-07-005
pub fn rc_discharge(
    v0: Voltage<f64>,
    resistance: Resistance<f64>,
    capacitance: Capacitance<f64>,
    t_end: Time<f64>,
    steps: usize,
) -> Result<Vec<DischargeSample>, ElectrostaticsError> {
    let v0 = finite(v0.value(), "initial voltage must be finite")?;
    let r = positive(resistance.value(), "resistance must be positive")?;
    let c = positive(capacitance.value(), "capacitance must be positive")?;
    let t_end = positive(t_end.value(), "end time must be positive")?;
    if steps == 0 {
        return Err(ElectrostaticsError::InvalidParameter(
            "steps must be positive",
        ));
    }
    let dt = t_end / steps as f64;
    let inv_tau = 1.0 / (r * c);
    let mut v = v0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(DischargeSample {
        time: Time::new(0.0),
        voltage: Voltage::new(v),
        current: ElectricCurrent::new(v / r),
    });
    for i in 1..=steps {
        let k1 = -v * inv_tau;
        let k2 = -(v + 0.5 * dt * k1) * inv_tau;
        let k3 = -(v + 0.5 * dt * k2) * inv_tau;
        let k4 = -(v + dt * k3) * inv_tau;
        v += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        out.push(DischargeSample {
            time: Time::new(i as f64 * dt),
            voltage: Voltage::new(v),
            current: ElectricCurrent::new(v / r),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breakdown_threshold_and_flag() {
        let eb = ElectricField::new(3.0e6);
        let d = Length::new(1.0e-3);
        let threshold = breakdown_threshold(d, eb).unwrap().value();
        assert!((threshold - 3000.0).abs() < 1e-9);
        assert!(!discharges(Voltage::new(2999.0), d, eb).unwrap());
        assert!(discharges(Voltage::new(3000.0), d, eb).unwrap());
    }

    #[test]
    fn paschen_and_rc() {
        let a = 11.25;
        let b = 273.7;
        let gamma = 0.01;
        let v = paschen_voltage(Pressure::new(101325.0), Length::new(1e-3), a, b, gamma)
            .unwrap()
            .value();
        assert!(v.is_finite() && v > 0.0);
        let traj = rc_discharge(
            Voltage::new(1000.0),
            Resistance::new(1e5),
            Capacitance::new(1e-9),
            Time::new(1e-3),
            2000,
        )
        .unwrap();
        let tau: f64 = 1e-4;
        let expected = 1000.0 * (-1e-3 / tau).exp();
        let got = traj.last().unwrap().voltage.value();
        assert!((got / expected - 1.0).abs() < 1e-9);
    }
}
