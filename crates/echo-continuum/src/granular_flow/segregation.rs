//! Two-component kinetic-sieving segregation in a vertical column (T1).
//!
//! In a bulk frame the volume fractions obey
//! `d phi_i / dt + d j_i / dz = 0` with
//! `j_1 = U phi_1 phi_2 - D d phi_1 / dz` and `j_2 = -j_1`, where species 1 is
//! the large (rising) species and `U` is the exchange speed. Summing gives
//! `phi_1 + phi_2 = 1`, and zero flux at both walls conserves both species.
//! The stationary profile is the logistic
//! `phi_1(z) = 1 / (1 + exp(-(U/D)(z - z0)))`.
//!
//! The closure for `U` is not fixed by the card (unverified); the laboratory
//! supplies an explicit representative value and warns about it.
//!
//! Terms: PH-04-024

use echo_core::units::{Dimensionless, Length, Velocity};

use super::{Diffusivity, GranularFlowError, non_negative, positive};

/// Advances one explicit finite-volume step of the two-component column.
///
/// `phi` is the volume fraction of the large (species 1) component on a
/// uniform grid of `cell_size`; `phi[0]` is the bottom cell. `dt` must satisfy
/// the explicit stability bound `dt <= 0.45 * min(dz^2 / D, dz / |U|)`.
///
/// Terms: PH-04-024
pub fn segregation_step(
    phi: &mut [f64],
    diffusion: Diffusivity,
    segregation_velocity: Velocity,
    cell_size: Length,
    dt: echo_core::units::Time,
) -> Result<(), GranularFlowError> {
    let d = non_negative("diffusion", diffusion.value())?;
    let u = segregation_velocity.value();
    if !u.is_finite() {
        return Err(GranularFlowError::InvalidParameter("segregation_velocity"));
    }
    let dz = positive("cell_size", cell_size.value())?;
    let h = positive("dt", dt.value())?;
    if phi.len() < 2 || phi.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(GranularFlowError::InvalidParameter("phi"));
    }
    let bound = 0.45 * (dz * dz / d.max(1e-300)).min(dz / u.abs().max(1e-300));
    if h > bound {
        return Err(GranularFlowError::InvalidParameter("dt_stability"));
    }
    let n = phi.len();
    // Face fluxes j_{i+1/2} for i = 0..n-2; wall faces are zero.
    let mut flux = vec![0.0_f64; n - 1];
    for (i, f) in flux.iter_mut().enumerate() {
        let phi_l = phi[i];
        let phi_r = phi[i + 1];
        let mid = 0.5 * (phi_l + phi_r);
        let adv = u * mid * (1.0 - mid);
        let diff = -d * (phi_r - phi_l) / dz;
        *f = adv + diff;
    }
    let mut next = phi.to_vec();
    next[0] = phi[0] - h * flux[0] / dz;
    for i in 1..n - 1 {
        next[i] = phi[i] - h * (flux[i] - flux[i - 1]) / dz;
    }
    next[n - 1] = phi[n - 1] + h * flux[n - 2] / dz;
    if next.iter().any(|p| !p.is_finite()) {
        return Err(GranularFlowError::InvalidParameter("non_finite_step"));
    }
    phi.copy_from_slice(&next);
    Ok(())
}

/// Runs the column from a uniform mixture for `steps` steps.
///
/// Returns `(max_change_from_initial, top_fraction)` where `top_fraction` is
/// the volume fraction of species 1 in the top cell.
///
/// Terms: PH-04-024
pub fn segregation_profile(
    initial_fraction: Dimensionless,
    diffusion: Diffusivity,
    segregation_velocity: Velocity,
    cell_size: Length,
    dt: echo_core::units::Time,
    cells: usize,
    steps: usize,
) -> Result<(Dimensionless, Dimensionless), GranularFlowError> {
    let phi0 = initial_fraction.value();
    if !(0.0..=1.0).contains(&phi0) || cells < 2 || steps == 0 {
        return Err(GranularFlowError::InvalidParameter("initial_fraction"));
    }
    let mut phi = vec![phi0; cells];
    for _ in 0..steps {
        segregation_step(&mut phi, diffusion, segregation_velocity, cell_size, dt)?;
    }
    let change = phi.iter().map(|p| (p - phi0).abs()).fold(0.0_f64, f64::max);
    Ok((
        Dimensionless::new(change),
        Dimensionless::new(phi[cells - 1]),
    ))
}

/// Analytic stationary volume fraction of species 1 in the top cell.
///
/// Uses the cell average of the logistic profile
/// `phi(z) = 1 / (1 + exp(-(U/D)(z - L/2)))` on a column of `cells` cells with
/// initial mean fraction 1/2.
///
/// Terms: PH-04-024
pub fn segregation_stationary_top(
    diffusion: Diffusivity,
    segregation_velocity: Velocity,
    cell_size: Length,
    cells: usize,
) -> Result<Dimensionless, GranularFlowError> {
    let d = positive("diffusion", diffusion.value())?;
    let u = positive("segregation_velocity", segregation_velocity.value())?;
    let dz = positive("cell_size", cell_size.value())?;
    if cells < 2 {
        return Err(GranularFlowError::InvalidParameter("cells"));
    }
    let k = u / d;
    let z0 = 0.5 * dz * cells as f64;
    let z_lo = dz * (cells - 1) as f64;
    let z_hi = dz * cells as f64;
    // Integral of 1/(1 + exp(-k(z-z0))) dz = ln(1 + exp(k(z-z0))) / k.
    let antiderivative = |z: f64| {
        let e = k * (z - z0);
        // Stable softplus: max(e, 0) + ln(1 + exp(-|e|)).
        (e.max(0.0) + (-e.abs()).exp().ln_1p()) / k
    };
    Ok(Dimensionless::new(
        (antiderivative(z_hi) - antiderivative(z_lo)) / dz,
    ))
}
