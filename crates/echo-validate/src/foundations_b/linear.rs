//! One-dimensional periodic diffusion and a cubic nonlinear contrast for the
//! superposition principle.
//!
//! Terms: PH-01-042

/// One explicit finite-difference heat step on a periodic grid.
///
/// `diffusivity` is in m²/s, `dt` in s and `dx` in m. Returns an error when the
/// parameters are non-positive or the explicit stability limit `D dt / dx^2 <= 1/2`
/// is exceeded.
///
/// Terms: PH-01-042
pub fn diffusion_step(
    field: &[f64],
    diffusivity: f64,
    dt: f64,
    dx: f64,
) -> Result<Vec<f64>, &'static str> {
    if field.len() < 2 {
        return Err("need at least two grid points");
    }
    if !(diffusivity.is_finite()
        && diffusivity > 0.0
        && dt.is_finite()
        && dt > 0.0
        && dx.is_finite()
        && dx > 0.0)
    {
        return Err("diffusivity, dt and dx must be positive");
    }
    let r = diffusivity * dt / (dx * dx);
    if r > 0.5 {
        return Err("explicit diffusion is unstable: D dt / dx^2 > 1/2");
    }
    let n = field.len();
    let mut out = vec![0.0; n];
    for i in 0..n {
        let left = field[(i + n - 1) % n];
        let right = field[(i + 1) % n];
        out[i] = field[i] + r * (left - 2.0 * field[i] + right);
    }
    Ok(out)
}

/// One explicit step of `du/dt = D u_xx + cubic * u^3` on a periodic grid.
///
/// The cubic coefficient is a lab toy quantity in s^-1 (for dimensionless `u`).
///
/// Terms: PH-01-042
pub fn nonlinear_step(
    field: &[f64],
    diffusivity: f64,
    dt: f64,
    dx: f64,
    cubic: f64,
) -> Result<Vec<f64>, &'static str> {
    let mut out = diffusion_step(field, diffusivity, dt, dx)?;
    for (value, u) in out.iter_mut().zip(field) {
        *value += dt * cubic * u * u * u;
    }
    Ok(out)
}
