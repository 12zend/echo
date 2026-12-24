//! Corona onset field and unipolar space-charge-limited ion drift.
//!
//! Terms: PH-07-049

use echo_core::units::Length;

use super::{CurrentDensity, DischargeError, ElectricField as FieldUnit, Mobility, Voltage, err};

/// The card writes the onset field in kV cm^-1; SI stores V m^-1.
const KV_PER_CM_TO_V_PER_M: f64 = 1.0e5;

/// Peek's empirical onset field of a line conductor,
/// `E_c = 31 delta (1 + 0.308 / sqrt(delta r)) kV cm^-1` with `r` in cm.
///
/// `radius` is the conductor radius in m, `relative_air_density` is delta
/// (1 at standard conditions). Returns the field in V m^-1.
///
/// Terms: PH-07-049
pub fn peek_onset_field(
    radius: Length,
    relative_air_density: f64,
) -> Result<FieldUnit, DischargeError> {
    let r = radius.value();
    let delta = relative_air_density;
    if !(r.is_finite() && r > 0.0) {
        return Err(err("conductor radius must be positive and finite"));
    }
    if !(delta.is_finite() && delta > 0.0) {
        return Err(err("relative air density must be positive and finite"));
    }
    let r_cm = r * 100.0;
    let kv_per_cm = 31.0 * delta * (1.0 + 0.308 / (delta * r_cm).sqrt());
    Ok(FieldUnit::new(kv_per_cm * KV_PER_CM_TO_V_PER_M))
}

/// Solution of the dimensionless 1D space-charge-limited drift problem.
///
/// Terms: PH-07-049
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceChargeSolution {
    /// Dimensionless current density `j = J d^3 / (eps0 mu V^2)`.
    pub dimensionless_current: f64,
    /// `J` in A m^-2.
    pub current_density: CurrentDensity,
    /// Normalised field `y(s) = E(s) / (V/d)` at `s = x/d` from 0 to 1.
    pub field_profile: Vec<(f64, f64)>,
}

fn integrate_drift(j: f64, y0: f64, n: usize) -> f64 {
    // dy/ds = j / y, y(0) = y0 (small regularisation), I = int_0^1 y ds.
    let mut s = 0.0_f64;
    let mut y = y0;
    let mut integral = 0.0_f64;
    let h = 1.0 / n as f64;
    for _ in 0..n {
        let k1 = j / y;
        let k2 = j / (y + 0.5 * h * k1);
        let k3 = j / (y + 0.5 * h * k2);
        let k4 = j / (y + h * k3);
        let ki1 = y;
        let ki2 = y + 0.5 * h * k1;
        let ki3 = y + 0.5 * h * k2;
        let ki4 = y + h * k3;
        y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        integral += h / 6.0 * (ki1 + 2.0 * ki2 + 2.0 * ki3 + ki4);
        s += h;
        let _ = s;
    }
    integral
}

/// Numerically solves the 1D unipolar drift-Poisson problem
/// `dE/dx = J / (eps0 mu E)`, `E(0) = 0`, `int_0^d E dx = V` by RK4
/// shooting on the dimensionless current `j = J d^3 / (eps0 mu V^2)`.
///
/// A tiny injection field `y0 = 0.01` regularises the singular origin; the
/// regularisation shifts `j` from the Mott-Gurney value `9/8` by about 1e-4.
/// The closed form `9 eps0 mu V^2 / (8 d^3)` is not used here.
///
/// Terms: PH-07-049
pub fn space_charge_limited_current_numeric(
    voltage: Voltage,
    gap: Length,
    mobility: Mobility,
    eps0: f64,
) -> Result<SpaceChargeSolution, DischargeError> {
    let (v, d, mu) = (voltage.value(), gap.value(), mobility.value());
    if !(v.is_finite() && v > 0.0 && d.is_finite() && d > 0.0) {
        return Err(err("voltage and gap must be positive and finite"));
    }
    if !(mu.is_finite() && mu > 0.0 && eps0.is_finite() && eps0 > 0.0) {
        return Err(err("mobility and permittivity must be positive and finite"));
    }
    let y0 = 0.01_f64;
    let n = 4000usize;
    let mut lo = 0.5_f64;
    let mut hi = 2.0_f64;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if integrate_drift(mid, y0, n) < 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let j = 0.5 * (lo + hi);
    let current = j * eps0 * mu * v * v / (d * d * d);
    let mut field_profile = Vec::with_capacity(129);
    // Reproduce the integration once and sample the field.
    let h = 1.0 / n as f64;
    let mut y = y0;
    for step in 0..=n {
        if step % (n / 128) == 0 {
            field_profile.push((step as f64 * h, y));
        }
        if step < n {
            let k1 = j / y;
            let k2 = j / (y + 0.5 * h * k1);
            let k3 = j / (y + 0.5 * h * k2);
            let k4 = j / (y + h * k3);
            y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
    }
    Ok(SpaceChargeSolution {
        dimensionless_current: j,
        current_density: CurrentDensity::new(current),
        field_profile,
    })
}

/// Cylindrical-wire surface field enhancement `E_s = V / (r ln(2 d / r))`
/// used by the corona lab for a slender electrode of radius `r` at distance
/// `d` from a plane (approximate, valid for `r << d`).
///
/// Terms: PH-07-049
pub fn slender_wire_surface_field(
    voltage: Voltage,
    radius: Length,
    gap: Length,
) -> Result<FieldUnit, DischargeError> {
    let (v, r, d) = (voltage.value(), radius.value(), gap.value());
    if !(v.is_finite() && v > 0.0) {
        return Err(err("voltage must be positive and finite"));
    }
    if !(r.is_finite() && r > 0.0 && d.is_finite() && d > r) {
        return Err(err("need 0 < radius < gap"));
    }
    Ok(FieldUnit::new(v / (r * (2.0 * d / r).ln())))
}
