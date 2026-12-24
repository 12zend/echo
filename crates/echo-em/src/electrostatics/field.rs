//! Coulomb's law, superposition, charge quantization and leakage relaxation.
//!
//! Terms: PH-07-001, PH-07-002, PH-07-011

use core::f64::consts::PI;

use echo_core::units::{ElectricCharge, Force, Length, Time};

use super::{
    Conductivity, ElectricField, ElectrostaticsError, SurfaceChargeDensity, Voltage, finite,
    positive,
};
use crate::plasma::constants::{ELEMENTARY_CHARGE, EPSILON_0};

/// Position in three dimensions, in metres.
///
/// Terms: PH-07-001, PH-07-011
pub type Position = [Length<f64>; 3];

/// Coulomb constant `1 / (4π ε₀)`, N m² C⁻².
///
/// Terms: PH-07-001
pub const COULOMB_CONSTANT: f64 = 1.0 / (4.0 * PI * EPSILON_0);

/// A point charge and its position.
///
/// Terms: PH-07-001, PH-07-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointCharge {
    /// Charge in coulomb.
    pub charge: ElectricCharge<f64>,
    /// Position in metre.
    pub position: Position,
}

/// Signed radial Coulomb force between two point charges in a uniform medium.
///
/// `F = k q₁ q₂ / (ε_r r^p)` with `p = 2` in reality; positive means repulsion.
/// The exponent `p` is the counterfactual parameter of PH-07-001 (`law.coulomb.distance_exponent`).
///
/// Terms: PH-07-001
pub fn coulomb_force(
    q1: ElectricCharge<f64>,
    q2: ElectricCharge<f64>,
    distance: Length<f64>,
    eps_r: f64,
    exponent: f64,
) -> Result<Force<f64>, ElectrostaticsError> {
    let r = positive(distance.value(), "distance must be positive")?;
    let eps_r = positive(eps_r, "relative permittivity must be positive")?;
    let p = positive(exponent, "distance exponent must be positive")?;
    let q1 = finite(q1.value(), "charge must be finite")?;
    let q2 = finite(q2.value(), "charge must be finite")?;
    Ok(Force::new(COULOMB_CONSTANT * q1 * q2 / (eps_r * r.powf(p))))
}

/// Force vector on `q2` at `target` due to `q1` at `source`.
///
/// `F = k q₁ q₂ (r₂ − r₁) / (ε_r |r₂ − r₁|^{p+1})`, the vector form of
/// [`coulomb_force`] with the same counterfactual exponent `p`.
///
/// Terms: PH-07-001
pub fn coulomb_force_on(
    q1: ElectricCharge<f64>,
    q2: ElectricCharge<f64>,
    source: Position,
    target: Position,
    eps_r: f64,
    exponent: f64,
) -> Result<[Force<f64>; 3], ElectrostaticsError> {
    let eps_r = positive(eps_r, "relative permittivity must be positive")?;
    let p = positive(exponent, "distance exponent must be positive")?;
    let q1 = finite(q1.value(), "charge must be finite")?;
    let q2 = finite(q2.value(), "charge must be finite")?;
    let d = displacement(source, target)?;
    let r = magnitude(d)?;
    let factor = COULOMB_CONSTANT * q1 * q2 / (eps_r * r.powf(p + 1.0));
    Ok(core::array::from_fn(|i| Force::new(factor * d[i])))
}

/// Electric field vector at `at` from a point charge at `source`.
///
/// `E = (1 / (4π ε₀ ε_r)) q (r − r_s) / |r − r_s|^{p+1}` with `p = 2` in reality.
///
/// Terms: PH-07-001, PH-07-011
pub fn point_field(
    charge: ElectricCharge<f64>,
    source: Position,
    at: Position,
    eps_r: f64,
    exponent: f64,
) -> Result<[ElectricField<f64>; 3], ElectrostaticsError> {
    let eps_r = positive(eps_r, "relative permittivity must be positive")?;
    let p = positive(exponent, "distance exponent must be positive")?;
    let q = finite(charge.value(), "charge must be finite")?;
    let d = displacement(source, at)?;
    let r = magnitude(d)?;
    let factor = COULOMB_CONSTANT * q / (eps_r * r.powf(p + 1.0));
    Ok(core::array::from_fn(|i| ElectricField::new(factor * d[i])))
}

/// Superposed electric field of point charges at `at`.
///
/// Terms: PH-07-001, PH-07-011
pub fn superpose_field(
    charges: &[PointCharge],
    at: Position,
    eps_r: f64,
    exponent: f64,
) -> Result<[ElectricField<f64>; 3], ElectrostaticsError> {
    let mut sum = [0.0_f64; 3];
    for c in charges {
        let e = point_field(c.charge, c.position, at, eps_r, exponent)?;
        for (acc, v) in sum.iter_mut().zip(e) {
            *acc += v.value();
        }
    }
    Ok(core::array::from_fn(|i| ElectricField::new(sum[i])))
}

/// Magnitude of an electric field vector.
///
/// Terms: PH-07-011
pub fn field_magnitude(field: [ElectricField<f64>; 3]) -> ElectricField<f64> {
    let [x, y, z] = field.map(|c| c.value());
    ElectricField::new((x * x + y * y + z * z).sqrt())
}

/// Net charge `Q = e (N₊ − N₋)` for `positive` protons and `negative` excess electrons.
///
/// Excess electrons give a negative charge. `N₊` and `N₋` are counts, not moles.
///
/// Terms: PH-07-002
pub fn quantized_charge(
    positive: i64,
    negative: i64,
) -> Result<ElectricCharge<f64>, ElectrostaticsError> {
    if positive < 0 || negative < 0 {
        return Err(ElectrostaticsError::InvalidParameter(
            "charge carrier counts must be non-negative",
        ));
    }
    let net = (positive - negative) as f64;
    Ok(ElectricCharge::new(net * ELEMENTARY_CHARGE))
}

/// Uniform surface charge density `σ = Q / (4π R²)` of a charged conducting sphere.
///
/// Terms: PH-07-002
pub fn sphere_surface_charge(
    charge: ElectricCharge<f64>,
    radius: Length<f64>,
) -> Result<SurfaceChargeDensity<f64>, ElectrostaticsError> {
    let r = positive(radius.value(), "radius must be positive")?;
    let q = finite(charge.value(), "charge must be finite")?;
    Ok(SurfaceChargeDensity::new(q / (4.0 * PI * r * r)))
}

/// Radially outward electric field (signed, V m⁻¹) of a conducting sphere of charge `q` and
/// radius `radius` at distance `distance` from the centre.
///
/// Inside the conductor (`distance < radius`) the static field is zero; outside it equals
/// the field of a point charge at the centre (Gauss's law).
///
/// Terms: PH-07-002, PH-07-011
pub fn charged_sphere_field(
    charge: ElectricCharge<f64>,
    radius: Length<f64>,
    distance: Length<f64>,
    eps_r: f64,
    exponent: f64,
) -> Result<ElectricField<f64>, ElectrostaticsError> {
    let r_sphere = positive(radius.value(), "radius must be positive")?;
    let r = positive(distance.value(), "distance must be positive")?;
    let eps_r = positive(eps_r, "relative permittivity must be positive")?;
    let p = positive(exponent, "distance exponent must be positive")?;
    let q = finite(charge.value(), "charge must be finite")?;
    if r < r_sphere {
        return Ok(ElectricField::new(0.0));
    }
    Ok(ElectricField::new(
        COULOMB_CONSTANT * q / (eps_r * r.powf(p)),
    ))
}

/// Charge relaxation time `τ = ε₀ ε_r / σ_c` of an insulator.
///
/// Terms: PH-07-002
pub fn leakage_time_constant(
    conductivity: Conductivity<f64>,
    eps_r: f64,
) -> Result<Time<f64>, ElectrostaticsError> {
    let sigma = positive(conductivity.value(), "conductivity must be positive")?;
    let eps_r = positive(eps_r, "relative permittivity must be positive")?;
    Ok(Time::new(EPSILON_0 * eps_r / sigma))
}

/// One sample of a charge leakage trajectory.
///
/// Terms: PH-07-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeakageSample {
    /// Time in second.
    pub time: Time<f64>,
    /// Remaining charge in coulomb.
    pub charge: ElectricCharge<f64>,
}

/// Integrates the leakage ODE `dQ/dt = −Q / (ε₀ ε_r / σ_c)` with classical RK4.
///
/// The expected exponential `Q(t) = Q₀ exp(−t/τ)` is not used here; it is the independent check.
///
/// Terms: PH-07-002
pub fn leakage_trajectory(
    q0: ElectricCharge<f64>,
    conductivity: Conductivity<f64>,
    eps_r: f64,
    t_end: Time<f64>,
    steps: usize,
) -> Result<Vec<LeakageSample>, ElectrostaticsError> {
    let q0 = finite(q0.value(), "charge must be finite")?;
    let sigma = positive(conductivity.value(), "conductivity must be positive")?;
    let eps_r = positive(eps_r, "relative permittivity must be positive")?;
    let t_end = positive(t_end.value(), "end time must be positive")?;
    if steps == 0 {
        return Err(ElectrostaticsError::InvalidParameter(
            "steps must be positive",
        ));
    }
    let rate = sigma / (EPSILON_0 * eps_r);
    let dt = t_end / steps as f64;
    let mut q = q0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(LeakageSample {
        time: Time::new(0.0),
        charge: ElectricCharge::new(q),
    });
    for i in 1..=steps {
        let k1 = -rate * q;
        let k2 = -rate * (q + 0.5 * dt * k1);
        let k3 = -rate * (q + 0.5 * dt * k2);
        let k4 = -rate * (q + dt * k3);
        q += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        out.push(LeakageSample {
            time: Time::new(i as f64 * dt),
            charge: ElectricCharge::new(q),
        });
    }
    Ok(out)
}

/// Potential at `at` from a point charge at `source`, `φ = k q / (ε_r r^p)`.
///
/// Only used to check the field against `E = −∇φ`; `φ` is returned in volt.
///
/// Terms: PH-07-011
pub fn point_potential(
    charge: ElectricCharge<f64>,
    source: Position,
    at: Position,
    eps_r: f64,
    exponent: f64,
) -> Result<Voltage<f64>, ElectrostaticsError> {
    let eps_r = positive(eps_r, "relative permittivity must be positive")?;
    let p = positive(exponent, "distance exponent must be positive")?;
    let q = finite(charge.value(), "charge must be finite")?;
    let d = displacement(source, at)?;
    let r = magnitude(d)?;
    Ok(Voltage::new(
        COULOMB_CONSTANT * q / (eps_r * r.powf(p - 1.0)),
    ))
}

fn displacement(source: Position, target: Position) -> Result<[f64; 3], ElectrostaticsError> {
    let mut d = [0.0; 3];
    for i in 0..3 {
        d[i] = finite(
            target[i].value() - source[i].value(),
            "position must be finite",
        )?;
    }
    Ok(d)
}

fn magnitude(d: [f64; 3]) -> Result<f64, ElectrostaticsError> {
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if r > 0.0 && r.is_finite() {
        Ok(r)
    } else {
        Err(ElectrostaticsError::InvalidParameter(
            "points must be distinct",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(x: f64, y: f64, z: f64) -> Position {
        [Length::new(x), Length::new(y), Length::new(z)]
    }

    #[test]
    fn coulomb_force_matches_card_example() {
        let q = ElectricCharge::new(1e-6);
        let f = coulomb_force(q, q, Length::new(1.0), 1.0, 2.0)
            .unwrap()
            .value();
        assert!((f / 8.987_551_792_3e-3 - 1.0).abs() < 1e-9, "F = {f}");
        let water = coulomb_force(q, q, Length::new(1.0), 78.4, 2.0)
            .unwrap()
            .value();
        assert!((water / 1.146_371_4e-4 - 1.0).abs() < 1e-6, "F = {water}");
    }

    #[test]
    fn field_is_minus_gradient_of_potential() {
        let p = PointCharge {
            charge: ElectricCharge::new(2e-9),
            position: pos(0.1, -0.2, 0.3),
        };
        let at = pos(1.2, 0.4, -0.3);
        let e = point_field(p.charge, p.position, at, 1.0, 2.0).unwrap()[0].value();
        let h = 1e-5;
        let mut plus = at;
        let mut minus = at;
        plus[0] = Length::new(at[0].value() + h);
        minus[0] = Length::new(at[0].value() - h);
        let phi_p = point_potential(p.charge, p.position, plus, 1.0, 2.0)
            .unwrap()
            .value();
        let phi_m = point_potential(p.charge, p.position, minus, 1.0, 2.0)
            .unwrap()
            .value();
        let e_num = -(phi_p - phi_m) / (2.0 * h);
        assert!((e_num / e - 1.0).abs() < 1e-6, "E={e}, -dphi/dx={e_num}");
    }

    #[test]
    fn quantization_and_leakage() {
        let q = quantized_charge(0, 10_000_000_000).unwrap().value();
        assert_eq!(q, -10_000_000_000.0 * ELEMENTARY_CHARGE);
        let traj = leakage_trajectory(
            ElectricCharge::new(1e-6),
            Conductivity::new(1e-14),
            1.0,
            Time::new(1000.0),
            1000,
        )
        .unwrap();
        let tau = EPSILON_0 / 1e-14;
        let expected = 1e-6 * (-1000.0 / tau).exp();
        let got = traj.last().unwrap().charge.value();
        assert!((got / expected - 1.0).abs() < 1e-9, "{got} vs {expected}");
    }

    #[test]
    fn conductor_interior_is_field_free() {
        let q = ElectricCharge::new(1e-9);
        let inside = charged_sphere_field(q, Length::new(0.1), Length::new(0.05), 1.0, 2.0)
            .unwrap()
            .value();
        assert_eq!(inside, 0.0);
        let outside = charged_sphere_field(q, Length::new(0.1), Length::new(0.2), 1.0, 2.0)
            .unwrap()
            .value();
        let expected = COULOMB_CONSTANT * 1e-9 / 0.04;
        assert!((outside / expected - 1.0).abs() < 1e-12);
    }
}
