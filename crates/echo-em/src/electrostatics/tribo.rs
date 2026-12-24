//! Contact charging by friction, charge balance and the separation voltage.
//!
//! Terms: PH-07-047

use echo_core::units::{Area, ElectricCharge, Length, Time};

use super::{ElectricField, ElectrostaticsError, SurfaceChargeDensity, Voltage, finite, positive};
use crate::plasma::constants::EPSILON_0;

/// Charge pair `(Q_A, Q_B) = (+σ A, −σ A)` transferred between two contacting surfaces.
///
/// The total charge is conserved and swapping the materials reverses both signs.
///
/// Terms: PH-07-047
pub fn pair_charge(
    sigma: SurfaceChargeDensity<f64>,
    area: Area<f64>,
) -> Result<(ElectricCharge<f64>, ElectricCharge<f64>), ElectrostaticsError> {
    let s = finite(sigma.value(), "surface charge density must be finite")?;
    let a = positive(area.value(), "area must be positive")?;
    let q = s * a;
    Ok((ElectricCharge::new(q), ElectricCharge::new(-q)))
}

/// Voltage across two charged parallel surfaces separated by `distance` in a medium `ε_r`,
/// `V = σ d / (ε₀ ε_r)`.
///
/// Terms: PH-07-047
pub fn separation_voltage(
    sigma: SurfaceChargeDensity<f64>,
    distance: Length<f64>,
    eps_r: f64,
) -> Result<Voltage<f64>, ElectrostaticsError> {
    let s = finite(sigma.value(), "surface charge density must be finite")?;
    let d = positive(distance.value(), "separation must be positive")?;
    let eps_r = check_eps_r(eps_r)?;
    Ok(Voltage::new(s * d / (EPSILON_0 * eps_r)))
}

/// Uniform electric field between the charged surfaces, `E = σ / (ε₀ ε_r)`.
///
/// Terms: PH-07-047
pub fn plate_field(
    sigma: SurfaceChargeDensity<f64>,
    eps_r: f64,
) -> Result<ElectricField<f64>, ElectrostaticsError> {
    let s = finite(sigma.value(), "surface charge density must be finite")?;
    let eps_r = check_eps_r(eps_r)?;
    Ok(ElectricField::new(s / (EPSILON_0 * eps_r)))
}

/// One sample of a linear separation ramp.
///
/// Terms: PH-07-047
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeparationSample {
    /// Time in second.
    pub time: Time<f64>,
    /// Surface potential difference in volt.
    pub voltage: Voltage<f64>,
}

/// Integrates the separation ramp `d(t) = d₀ + (d₁ − d₀) t / T` with RK4.
///
/// The governing relation is `dV/dt = (σ / (ε₀ ε_r)) dd/dt`; the closed form
/// `V = σ d / (ε₀ ε_r)` is the independent check.
///
/// Terms: PH-07-047
pub fn separate_ramp(
    sigma: SurfaceChargeDensity<f64>,
    start_distance: Length<f64>,
    end_distance: Length<f64>,
    duration: Time<f64>,
    steps: usize,
    eps_r: f64,
) -> Result<Vec<SeparationSample>, ElectrostaticsError> {
    let s = finite(sigma.value(), "surface charge density must be finite")?;
    let d0 = finite(start_distance.value(), "start distance must be finite")?;
    let d1 = finite(end_distance.value(), "end distance must be finite")?;
    if d0 < 0.0 || d1 < 0.0 {
        return Err(ElectrostaticsError::InvalidParameter(
            "distances must be non-negative",
        ));
    }
    let duration = positive(duration.value(), "duration must be positive")?;
    if steps == 0 {
        return Err(ElectrostaticsError::InvalidParameter(
            "steps must be positive",
        ));
    }
    let eps_r = check_eps_r(eps_r)?;
    let field_per_sigma = 1.0 / (EPSILON_0 * eps_r);
    let dd_dt = (d1 - d0) / duration;
    // dV/dt = E_gap * dd/dt, with E_gap = σ / (ε0 εr) fixed during the separation.
    let rate = s * field_per_sigma * dd_dt;
    let dt = duration / steps as f64;
    let mut v = s * field_per_sigma * d0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(SeparationSample {
        time: Time::new(0.0),
        voltage: Voltage::new(v),
    });
    for i in 1..=steps {
        // Constant slope: RK4 reduces to the exact increment, kept as a genuine integration.
        let k1 = rate;
        let k2 = rate;
        let k3 = rate;
        let k4 = rate;
        v += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        out.push(SeparationSample {
            time: Time::new(i as f64 * dt),
            voltage: Voltage::new(v),
        });
    }
    Ok(out)
}

fn check_eps_r(eps_r: f64) -> Result<f64, ElectrostaticsError> {
    if eps_r.is_finite() && eps_r >= 1.0 {
        Ok(eps_r)
    } else {
        Err(ElectrostaticsError::InvalidParameter(
            "relative permittivity must be >= 1",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_example_voltage_and_balance() {
        let sigma = SurfaceChargeDensity::new(1e-5);
        let d = Length::new(1e-3);
        let v = separation_voltage(sigma, d, 1.0).unwrap().value();
        assert!((v / 1129.41 - 1.0).abs() < 1e-3, "V = {v}");
        let area = Area::new(1e-4);
        let (qa, qb) = pair_charge(sigma, area).unwrap();
        assert_eq!(qa.value() + qb.value(), 0.0);
        assert!((qa.value() - 1e-9).abs() < 1e-24);
    }

    #[test]
    fn ramp_matches_closed_form() {
        let sigma = SurfaceChargeDensity::new(2e-5);
        let traj = separate_ramp(
            sigma,
            Length::new(1e-4),
            Length::new(2e-3),
            Time::new(1.0),
            100,
            1.0,
        )
        .unwrap();
        let expected = separation_voltage(sigma, Length::new(2e-3), 1.0)
            .unwrap()
            .value();
        let got = traj.last().unwrap().voltage.value();
        assert!((got / expected - 1.0).abs() < 1e-12);
    }
}
