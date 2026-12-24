//! Linear piezoelectric, pyroelectric and electrostrictive response.
//!
//! Terms: PH-07-043, PH-07-044, PH-07-045

use core::f64::consts::TAU;

use echo_core::units::{Area, ElectricCharge, ElectricCurrent, Frequency, Pressure, Time};

use super::{
    ElasticCompliance, ElectricField, ElectricFluxDensity, ElectrostaticsError,
    ElectrostrictionCoefficient, Permittivity, PiezoelectricCoefficient, PyroelectricCoefficient,
    Strain, TemperatureRate, finite, positive,
};

/// Coupled state of a linear piezoelectric material along the poling axis.
///
/// Terms: PH-07-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiezoState {
    /// Electric flux density `D₃ = d₃₃ T₃ + ε₃₃ᵀ E₃`, C m⁻².
    pub flux_density: ElectricFluxDensity<f64>,
    /// Strain `S₃ = s₃₃ᴱ T₃ + d₃₃ E₃`, dimensionless.
    pub strain: Strain<f64>,
}

/// Coupled linear piezoelectric constitutive law (IEEE Std 176 notation, 1D mode):
///
/// `D₃ = d₃₃ T₃ + ε₃₃ᵀ E₃`, `S₃ = s₃₃ᴱ T₃ + d₃₃ E₃`.
///
/// Terms: PH-07-043
pub fn piezo_state(
    stress: Pressure<f64>,
    field: ElectricField<f64>,
    d33: PiezoelectricCoefficient<f64>,
    s33: ElasticCompliance<f64>,
    eps33: Permittivity<f64>,
) -> Result<PiezoState, ElectrostaticsError> {
    let t = finite(stress.value(), "stress must be finite")?;
    let e = finite(field.value(), "field must be finite")?;
    let d = finite(d33.value(), "piezoelectric coefficient must be finite")?;
    let s = positive(s33.value(), "elastic compliance must be positive")?;
    let eps = positive(eps33.value(), "permittivity must be positive")?;
    Ok(PiezoState {
        flux_density: ElectricFluxDensity::new(d * t + eps * e),
        strain: Strain::new(s * t + d * e),
    })
}

/// Direct piezoelectric charge `Q = d₃₃ T₃ A` with zero applied field.
///
/// Terms: PH-07-043
pub fn piezo_charge_direct(
    d33: PiezoelectricCoefficient<f64>,
    stress: Pressure<f64>,
    area: Area<f64>,
) -> Result<ElectricCharge<f64>, ElectrostaticsError> {
    let d = finite(d33.value(), "piezoelectric coefficient must be finite")?;
    let t = finite(stress.value(), "stress must be finite")?;
    let a = positive(area.value(), "area must be positive")?;
    Ok(ElectricCharge::new(d * t * a))
}

/// Inverse piezoelectric strain `S₃ = d₃₃ E₃` with zero stress.
///
/// Terms: PH-07-043
pub fn piezo_strain_inverse(
    d33: PiezoelectricCoefficient<f64>,
    field: ElectricField<f64>,
) -> Result<Strain<f64>, ElectrostaticsError> {
    let d = finite(d33.value(), "piezoelectric coefficient must be finite")?;
    let e = finite(field.value(), "field must be finite")?;
    Ok(Strain::new(d * e))
}

/// Electromechanical coupling factor squared, `k₃₃² = d₃₃² / (s₃₃ᴱ ε₃₃ᵀ)`.
///
/// Returns [`ElectrostaticsError::OutOfRange`] when `k² >= 1`, where the linear
/// thermodynamic stability of the coupled constitutive matrix is lost.
///
/// Terms: PH-07-043
pub fn coupling_coefficient_sq(
    d33: PiezoelectricCoefficient<f64>,
    s33: ElasticCompliance<f64>,
    eps33: Permittivity<f64>,
) -> Result<f64, ElectrostaticsError> {
    let d = finite(d33.value(), "piezoelectric coefficient must be finite")?;
    let s = positive(s33.value(), "elastic compliance must be positive")?;
    let eps = positive(eps33.value(), "permittivity must be positive")?;
    let k2 = d * d / (s * eps);
    if k2 >= 1.0 {
        return Err(ElectrostaticsError::OutOfRange(
            "piezoelectric coupling k^2 must be < 1",
        ));
    }
    Ok(k2)
}

/// Gibbs free energy density of the 1D linear piezoelectric element,
/// `G(T, E) = −½ sᴱ T² − d T E − ½ εᵀ E²` in J m⁻³.
///
/// Its derivatives give `S = −∂G/∂T` and `D = −∂G/∂E`, which is the thermodynamic route
/// used by the independent checks of the constitutive law.
///
/// Terms: PH-07-043
pub fn gibbs_energy_density(
    stress: Pressure<f64>,
    field: ElectricField<f64>,
    s33: ElasticCompliance<f64>,
    d33: PiezoelectricCoefficient<f64>,
    eps33: Permittivity<f64>,
) -> Result<f64, ElectrostaticsError> {
    let t = finite(stress.value(), "stress must be finite")?;
    let e = finite(field.value(), "field must be finite")?;
    let s = positive(s33.value(), "elastic compliance must be positive")?;
    let d = finite(d33.value(), "piezoelectric coefficient must be finite")?;
    let eps = positive(eps33.value(), "permittivity must be positive")?;
    Ok(-0.5 * s * t * t - d * t * e - 0.5 * eps * e * e)
}

/// One sample of a pyroelectric circuit trajectory.
///
/// Terms: PH-07-044
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyroSample {
    /// Time in second.
    pub time: Time<f64>,
    /// Charge on the electrode in coulomb.
    pub charge: ElectricCharge<f64>,
    /// Current through the external resistor, `Q / τ`, in ampere.
    pub current: ElectricCurrent<f64>,
}

/// Integrates the lumped pyroelectric circuit
/// `dQ/dt = A p r − Q/τ` (`τ = RC`) with classical RK4.
///
/// `rate` is `dT/dt` in K s⁻¹. The analytic solution
/// `Q(t) = A p r τ (1 − e^{−t/τ})` is the independent check.
///
/// Terms: PH-07-044
pub fn pyroelectric_trajectory(
    area: Area<f64>,
    p: PyroelectricCoefficient<f64>,
    rate: TemperatureRate<f64>,
    tau: Time<f64>,
    t_end: Time<f64>,
    steps: usize,
) -> Result<Vec<PyroSample>, ElectrostaticsError> {
    let a = positive(area.value(), "area must be positive")?;
    let p = finite(p.value(), "pyroelectric coefficient must be finite")?;
    let r = finite(rate.value(), "temperature rate must be finite")?;
    let tau = positive(tau.value(), "time constant must be positive")?;
    let t_end = positive(t_end.value(), "end time must be positive")?;
    if steps == 0 {
        return Err(ElectrostaticsError::InvalidParameter(
            "steps must be positive",
        ));
    }
    let source = a * p * r;
    let dt = t_end / steps as f64;
    let mut q = 0.0_f64;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(PyroSample {
        time: Time::new(0.0),
        charge: ElectricCharge::new(0.0),
        current: ElectricCurrent::new(0.0),
    });
    for i in 1..=steps {
        let k1 = source - q / tau;
        let k2 = source - (q + 0.5 * dt * k1) / tau;
        let k3 = source - (q + 0.5 * dt * k2) / tau;
        let k4 = source - (q + dt * k3) / tau;
        q += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        out.push(PyroSample {
            time: Time::new(i as f64 * dt),
            charge: ElectricCharge::new(q),
            current: ElectricCurrent::new(q / tau),
        });
    }
    Ok(out)
}

/// Electrostrictive strain `S = M E²` of an isotropic dielectric.
///
/// The response is quadratic in the field and therefore even in `E`:
/// `S(E) = S(−E)`.
///
/// Terms: PH-07-045
pub fn electrostriction_strain(
    m: ElectrostrictionCoefficient<f64>,
    field: ElectricField<f64>,
) -> Result<Strain<f64>, ElectrostaticsError> {
    let m = finite(m.value(), "electrostriction coefficient must be finite")?;
    let e = finite(field.value(), "field must be finite")?;
    Ok(Strain::new(m * e * e))
}

/// One sample of an AC electrostriction trajectory.
///
/// Terms: PH-07-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrainSample {
    /// Time in second.
    pub time: Time<f64>,
    /// Strain, dimensionless.
    pub strain: Strain<f64>,
}

/// Samples `S(t) = M (E₀ cos ωt)²` over `periods` integer periods at uniform spacing.
///
/// The even harmonic `2ω` and the DC mean `M E₀² / 2` are checked independently by numerical
/// Fourier analysis in the lab.
///
/// Terms: PH-07-045
pub fn electrostriction_ac_trajectory(
    m: ElectrostrictionCoefficient<f64>,
    e0: ElectricField<f64>,
    frequency: Frequency<f64>,
    periods: usize,
    samples: usize,
) -> Result<Vec<StrainSample>, ElectrostaticsError> {
    let m = finite(m.value(), "electrostriction coefficient must be finite")?;
    let e0 = finite(e0.value(), "field amplitude must be finite")?;
    let f = positive(frequency.value(), "frequency must be positive")?;
    if periods == 0 || samples < 2 {
        return Err(ElectrostaticsError::InvalidParameter(
            "need at least one period and two samples",
        ));
    }
    let n = samples * periods;
    let total = periods as f64 / f;
    let out = (0..n)
        .map(|j| {
            let t = total * j as f64 / n as f64;
            let e = e0 * (TAU * f * t).cos();
            StrainSample {
                time: Time::new(t),
                strain: Strain::new(m * e * e),
            }
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plasma::constants::EPSILON_0;

    fn eps33(eps_r: f64) -> Permittivity<f64> {
        Permittivity::new(eps_r * EPSILON_0)
    }

    #[test]
    fn card_piezo_values_and_maxwell_relation() {
        let d = PiezoelectricCoefficient::new(300e-12);
        let s = ElasticCompliance::new(20e-12);
        let eps = eps33(1500.0);
        let k2 = coupling_coefficient_sq(d, s, eps).unwrap();
        assert!((k2 / 0.339 - 1.0).abs() < 0.01, "k2 = {k2}");
        let q = piezo_charge_direct(d, Pressure::new(1e6), Area::new(1e-4))
            .unwrap()
            .value();
        assert!((q - 30e-9).abs() < 1e-20, "Q = {q}");
        let st = piezo_state(Pressure::new(1e6), ElectricField::new(1e6), d, s, eps).unwrap();
        let h = 1e3;
        let e0 = 1e6;
        let gp = gibbs_energy_density(Pressure::new(1e6), ElectricField::new(e0 + h), s, d, eps)
            .unwrap();
        let gm = gibbs_energy_density(Pressure::new(1e6), ElectricField::new(e0 - h), s, d, eps)
            .unwrap();
        let d_num = -(gp - gm) / (2.0 * h);
        assert!((st.flux_density.value() / d_num - 1.0).abs() < 1e-6);
    }

    #[test]
    fn card_pyroelectric_values() {
        let traj = pyroelectric_trajectory(
            Area::new(1e-4),
            PyroelectricCoefficient::new(2e-4),
            TemperatureRate::new(0.1),
            Time::new(2.0),
            Time::new(2.0),
            2000,
        )
        .unwrap();
        let last = traj.last().unwrap();
        let expected = 2e-9 * (1.0 - (-1.0_f64).exp());
        assert!((last.current.value() / expected - 1.0).abs() < 1e-6);
    }

    #[test]
    fn card_electrostriction_values() {
        let m = ElectrostrictionCoefficient::new(1e-16);
        let s1 = electrostriction_strain(m, ElectricField::new(1e6))
            .unwrap()
            .value();
        let s2 = electrostriction_strain(m, ElectricField::new(2e6))
            .unwrap()
            .value();
        assert!((s1 - 1e-4).abs() < 1e-12);
        assert!((s2 / s1 - 4.0).abs() < 1e-15);
        let neg = electrostriction_strain(m, ElectricField::new(-1e6))
            .unwrap()
            .value();
        assert_eq!(s1, neg);
        let traj = electrostriction_ac_trajectory(
            m,
            ElectricField::new(1e6),
            Frequency::new(50.0),
            1,
            256,
        )
        .unwrap();
        let mean = traj.iter().map(|s| s.strain.value()).sum::<f64>() / traj.len() as f64;
        assert!((mean / 0.5e-4 - 1.0).abs() < 1e-9);
    }
}
