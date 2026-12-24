//! Laser oscillation: threshold gain and the single-mode rate equations.
//!
//! Threshold condition `g_th = alpha_loss + (1 / (2 L)) ln(1 / (R1 R2))` and rate
//! equations `dN/dt = R_p - N/tau - sigma v phi N`,
//! `dphi/dt = (sigma v N - 1/tau_c) phi` (Siegman, *Lasers*, 1986; card PH-08-068).
//!
//! Terms: PH-08-068

use echo_core::units::{InverseLength, Length};

use super::{NonlinearError, invalid, non_negative, out_of_range, positive};

/// Threshold gain coefficient `g_th` (m^-1) of a resonator of length `length`, mirror
/// power reflectivities `r1`, `r2` in `(0, 1]` and internal loss coefficient `alpha_loss`.
///
/// Terms: PH-08-068
pub fn threshold_gain(
    alpha_loss: InverseLength,
    r1: f64,
    r2: f64,
    length: Length,
) -> Result<f64, NonlinearError> {
    let alpha = non_negative(alpha_loss.value(), "loss coefficient")?;
    let l = positive(length.value(), "cavity length")?;
    for (r, name) in [(r1, "R1"), (r2, "R2")] {
        if !(r.is_finite() && r > 0.0 && r <= 1.0) {
            return Err(invalid(format!("{name} must be in (0, 1], got {r}")));
        }
    }
    Ok(alpha + (1.0 / (r1 * r2)).ln() / (2.0 * l))
}

/// Parameters of the single-mode laser rate equations in SI units.
///
/// Terms: PH-08-068
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateParameters {
    /// Pump rate `R_p` (m^-3 s^-1).
    pub pump_rate: f64,
    /// Upper-state lifetime `tau` (s).
    pub upper_lifetime: f64,
    /// Transition cross section `sigma` (m^2).
    pub cross_section: f64,
    /// Speed of light in the medium `v` (m/s).
    pub light_speed: f64,
    /// Cavity photon lifetime `tau_c` (s).
    pub photon_lifetime: f64,
    /// Initial inversion density `N(0)` (m^-3).
    pub initial_inversion: f64,
    /// Initial photon density `phi(0)` (m^-3).
    pub initial_photons: f64,
}

/// Derivatives `(dN/dt, dphi/dt)` of the rate equations.
///
/// Terms: PH-08-068
pub fn derivatives(p: &RateParameters, n: f64, phi: f64) -> (f64, f64) {
    let gain = p.cross_section * p.light_speed * n;
    let dn = p.pump_rate - n / p.upper_lifetime - gain * phi;
    let dphi = (gain - 1.0 / p.photon_lifetime) * phi;
    (dn, dphi)
}

fn check_params(p: &RateParameters) -> Result<(), NonlinearError> {
    positive(p.upper_lifetime, "upper-state lifetime")?;
    non_negative(p.cross_section, "cross section")?;
    positive(p.light_speed, "light speed")?;
    positive(p.photon_lifetime, "photon lifetime")?;
    non_negative(p.pump_rate, "pump rate")?;
    non_negative(p.initial_inversion, "initial inversion")?;
    non_negative(p.initial_photons, "initial photon density")?;
    Ok(())
}

/// Integrates the rate equations with RK4 from `t = 0` for `steps` steps of `dt` (s),
/// returning `(t, N, phi)` at `steps + 1` points.
///
/// Terms: PH-08-068
pub fn integrate_rates(
    p: &RateParameters,
    dt: f64,
    steps: usize,
) -> Result<Vec<(f64, f64, f64)>, NonlinearError> {
    check_params(p)?;
    let h = positive(dt, "time step")?;
    if steps == 0 {
        return Err(invalid("steps must be positive"));
    }
    let (mut n, mut phi) = (p.initial_inversion, p.initial_photons);
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, n, phi));
    for k in 1..=steps {
        let (dn1, dp1) = derivatives(p, n, phi);
        let (dn2, dp2) = derivatives(p, n + 0.5 * h * dn1, phi + 0.5 * h * dp1);
        let (dn3, dp3) = derivatives(p, n + 0.5 * h * dn2, phi + 0.5 * h * dp2);
        let (dn4, dp4) = derivatives(p, n + h * dn3, phi + h * dp3);
        n += h / 6.0 * (dn1 + 2.0 * dn2 + 2.0 * dn3 + dn4);
        phi += h / 6.0 * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4);
        out.push((k as f64 * h, n, phi));
    }
    Ok(out)
}

/// Finds the steady state `(N, phi)` of the rate equations by damped Newton iteration on
/// the two residuals `dN/dt = 0`, `dphi/dt = 0`.
///
/// Below threshold the photon density is zero and `N = R_p tau`. Above threshold the
/// nonzero branch is returned.
///
/// Terms: PH-08-068
pub fn steady_state(p: &RateParameters) -> Result<(f64, f64), NonlinearError> {
    check_params(p)?;
    let v_sigma = p.cross_section * p.light_speed;
    if v_sigma <= 0.0 {
        return Err(invalid("sigma v must be positive"));
    }
    let n_th = 1.0 / (v_sigma * p.photon_lifetime);
    let pump_th = n_th / p.upper_lifetime;
    if p.pump_rate <= pump_th {
        return Ok((p.pump_rate * p.upper_lifetime, 0.0));
    }
    // On the oscillating branch dphi/dt = 0 requires sigma v N = 1/tau_c and dN/dt = 0
    // gives phi(N) = (R_p - N/tau)/(sigma v N). Solve the residual
    // F(N) = (sigma v N - 1/tau_c) * phi(N) = 0 by bisection in the interval where
    // phi(N) > 0. The root separates a negative and a positive residual.
    let phi_of = |n: f64| (p.pump_rate - n / p.upper_lifetime) / (v_sigma * n);
    let residual = |n: f64| (v_sigma * n - 1.0 / p.photon_lifetime) * phi_of(n);
    let lo = 1.0e-12 * n_th;
    let hi = 0.999_999 * p.pump_rate * p.upper_lifetime;
    let flo = residual(lo);
    let fhi = residual(hi);
    if !(flo.is_finite() && fhi.is_finite() && flo.signum() != fhi.signum()) {
        return Err(out_of_range(
            "rate-equation steady state did not bracket a root",
        ));
    }
    let mut a = lo;
    let mut b = hi;
    let mut fa = flo;
    for _ in 0..120 {
        let mid = 0.5 * (a + b);
        let fm = residual(mid);
        if (b - a).abs() <= 1e-14 * mid || fm == 0.0 {
            a = mid;
            b = mid;
            break;
        }
        if fa.signum() == fm.signum() {
            a = mid;
            fa = fm;
        } else {
            b = mid;
        }
    }
    let n = 0.5 * (a + b);
    let phi = phi_of(n);
    if n.is_finite() && phi.is_finite() && n > 0.0 && phi > 0.0 {
        Ok((n, phi))
    } else {
        Err(out_of_range("rate-equation steady state did not converge"))
    }
}
