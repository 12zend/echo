//! Swirling flow and vortex breakdown (PH-05-069).
//!
//! The swirl number of a vortex of radius `R` with axial speed `u_z(r)` and
//! azimuthal speed `u_θ(r)` at constant density is (card PH-05-069 §2, Leibovich
//! 1978, edition to be confirmed)
//!
//! `S = ∫₀ᴿ u_z u_θ r² dr / (R ∫₀ᴿ u_z² r dr)`.
//!
//! For rigid rotation `u_θ = Ω r` and uniform axial flow `U`, `S = Ω R/(2 U)`;
//! for a free vortex `u_θ = Γ/(2π r)`, `S = Γ/(2π U R)`.
//!
//! The quasi-cylindrical model represents a steady, axisymmetric vortex that is
//! convected downstream at the axial speed `U` while its swirl diffuses
//! radially with kinematic viscosity `ν`, `∂u_θ/∂t = ν (u_θ'' + u_θ'/r − u_θ/r²)`,
//! with `t = z/U`. Radial equilibrium gives the centerline pressure
//! `p_axis(z) = p∞ − ρ I(z)`, `I(z) = ∫₀ᴿ u_θ²/r dr`. Conserving the total head
//! along the axis gives
//!
//! `u_z(0, z)² = U² − 2 (I(0) − I(z))`,
//!
//! so when `2 I(0) > U²` the axis flow reaches zero downstream and reverses: the
//! vortex breaks down. For a Gaussian vortex `u_θ = Ω r exp(−r²/R_c²)`,
//! `I(0) = Ω² R_c²/4`, so the asymptotic threshold is `Ω R_c / U > √2`.
//!
//! Terms: PH-05-069

use echo_core::units::{Frequency, Length, Time, Velocity};

use super::{Circulation, InstabilityError, KinematicViscosity, require_finite, require_positive};

/// Swirl number from a numerical midpoint quadrature of the radial profiles.
///
/// `radius` is the vortex radius `R` in m; `axial(r)` gives `u_z` in m s^-1 and
/// `azimuthal(r)` gives `u_θ` in m s^-1. Density cancels for a constant-density
/// vortex. The profile closures are evaluated at `cells` cell midpoints.
///
/// Terms: PH-05-069
pub fn swirl_number(
    radius: Length,
    axial: impl Fn(Length) -> Velocity,
    azimuthal: impl Fn(Length) -> Velocity,
    cells: usize,
) -> Result<f64, InstabilityError> {
    let r = require_positive(radius.value(), "vortex radius")?;
    if cells < 2 {
        return Err(InstabilityError::InvalidInput {
            quantity: "cells",
            reason: "must be at least 2",
        });
    }
    let h = r / cells as f64;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for i in 0..cells {
        let ri = (i as f64 + 0.5) * h;
        let length = Length::new(ri);
        let uz = axial(length).value();
        let ut = azimuthal(length).value();
        if !uz.is_finite() || !ut.is_finite() {
            return Err(InstabilityError::InvalidInput {
                quantity: "vortex velocity profile",
                reason: "must be finite",
            });
        }
        numerator += uz * ut * ri * ri * h;
        denominator += uz * uz * ri * h;
    }
    denominator *= r;
    if !(denominator.is_finite() && denominator > 0.0) {
        return Err(InstabilityError::InvalidInput {
            quantity: "axial velocity profile",
            reason: "denominator of the swirl number must be positive",
        });
    }
    Ok(numerator / denominator)
}

/// Swirl number of rigid rotation `u_θ = Ω r` with uniform axial flow `U`:
/// `S = Ω R / (2 U)`.
///
/// Terms: PH-05-069
pub fn rigid_swirl_number(
    omega: Frequency,
    radius: Length,
    axial_speed: Velocity,
) -> Result<f64, InstabilityError> {
    let omega = require_finite(omega.value(), "angular velocity")?;
    let r = require_positive(radius.value(), "vortex radius")?;
    let u = require_positive(axial_speed.value(), "axial speed")?;
    Ok(omega * r / (2.0 * u))
}

/// Swirl number of a free vortex `u_θ = Γ/(2π r)` with uniform axial flow `U`:
/// `S = Γ / (2π U R)`.
///
/// Terms: PH-05-069
pub fn free_vortex_swirl_number(
    circulation: Circulation,
    radius: Length,
    axial_speed: Velocity,
) -> Result<f64, InstabilityError> {
    let gamma = require_finite(circulation.value(), "circulation")?;
    let r = require_positive(radius.value(), "vortex radius")?;
    let u = require_positive(axial_speed.value(), "axial speed")?;
    Ok(gamma / (std::f64::consts::TAU * u * r))
}

/// Azimuthal speed of a free vortex `u_θ = Γ/(2π r)` in m s^-1.
///
/// Terms: PH-05-069
pub fn free_vortex_tangential_speed(
    circulation: Circulation,
    radius: Length,
) -> Result<f64, InstabilityError> {
    let gamma = require_finite(circulation.value(), "circulation")?;
    let r = require_positive(radius.value(), "radius")?;
    Ok(gamma / (std::f64::consts::TAU * r))
}

/// Advect a ring of fluid in an axisymmetric radial contraction `dr/dt = −a r`
/// with RK4 and return the final radius.
///
/// `contraction_rate` is `a` in s^-1 (non-negative), `time` in s.
///
/// Terms: PH-05-069
pub fn advect_ring_radius(
    initial: Length,
    contraction_rate: Frequency,
    time: Time,
    steps: usize,
) -> Result<Length, InstabilityError> {
    let r0 = require_positive(initial.value(), "initial radius")?;
    let a = require_finite(contraction_rate.value(), "contraction rate")?;
    let t = require_positive(time.value(), "advection time")?;
    if steps == 0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "steps",
            reason: "must be positive",
        });
    }
    let dt = t / steps as f64;
    let rhs = |r: f64| -a * r;
    let mut r = r0;
    for _ in 0..steps {
        let k1 = rhs(r);
        let k2 = rhs(r + 0.5 * dt * k1);
        let k3 = rhs(r + 0.5 * dt * k2);
        let k4 = rhs(r + dt * k3);
        r += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    require_positive(r, "final radius").map(Length::new)
}

/// Numerical swirl-pressure integral `I = ∫₀^∞ u_θ²/r dr` in m² s^-2 for the
/// Gaussian vortex `u_θ(r) = Ω r exp(−r²/R_c²)`.
///
/// Evaluated by the midpoint rule on `0..4 R_c` with `cells` cells; the exact
/// value is `Ω² R_c² / 4`.
///
/// Terms: PH-05-069
pub fn swirl_pressure_integral(
    omega: Frequency,
    core_radius: Length,
    cells: usize,
) -> Result<f64, InstabilityError> {
    let om = require_finite(omega.value(), "angular velocity")?;
    let rc = require_positive(core_radius.value(), "core radius")?;
    if cells < 2 {
        return Err(InstabilityError::InvalidInput {
            quantity: "cells",
            reason: "must be at least 2",
        });
    }
    let outer = 4.0 * rc;
    let h = outer / cells as f64;
    let mut sum = 0.0;
    for i in 0..cells {
        let r = (i as f64 + 0.5) * h;
        let ut = om * r * (-(r * r) / (rc * rc)).exp();
        sum += ut * ut / r * h;
    }
    Ok(sum)
}

/// Asymptotic downstream centerline axial velocity squared, in m² s^-2:
/// `U² − 2 I(0) / threshold_scale`.
///
/// Negative means the axis flow must reverse downstream (vortex breakdown).
/// `threshold_scale` multiplies the breakdown threshold (default 1 = reality).
///
/// Terms: PH-05-069
pub fn centerline_velocity_sq_asymptotic(
    omega: Frequency,
    core_radius: Length,
    axial_speed: Velocity,
    threshold_scale: f64,
    cells: usize,
) -> Result<f64, InstabilityError> {
    let scale = require_positive(threshold_scale, "threshold scale")?;
    let u = require_positive(axial_speed.value(), "axial speed")?;
    let i0 = swirl_pressure_integral(omega, core_radius, cells)?;
    Ok(u * u - 2.0 * i0 / scale)
}

/// Critical angular velocity of the Gaussian vortex for breakdown, found by
/// bisection on [`centerline_velocity_sq_asymptotic`].
///
/// The exact value for this model is `(U/R_c) sqrt(2 · threshold_scale)`.
///
/// Terms: PH-05-069
pub fn critical_angular_velocity(
    core_radius: Length,
    axial_speed: Velocity,
    threshold_scale: f64,
    cells: usize,
) -> Result<Frequency, InstabilityError> {
    let rc = require_positive(core_radius.value(), "core radius")?;
    let u = require_positive(axial_speed.value(), "axial speed")?;
    let scale = require_positive(threshold_scale, "threshold scale")?;
    let lo = 0.0;
    let hi = 20.0 * u / rc;
    let f_hi = centerline_velocity_sq_asymptotic(
        Frequency::new(hi),
        Length::new(rc),
        Velocity::new(u),
        scale,
        cells,
    )?;
    if f_hi.is_nan() || f_hi >= 0.0 {
        return Err(InstabilityError::OutOfRange {
            quantity: "angular velocity bracket",
            range: "must contain the breakdown threshold",
        });
    }
    let mut low = lo;
    let mut high = hi;
    for _ in 0..64 {
        let mid = 0.5 * (low + high);
        let f = centerline_velocity_sq_asymptotic(
            Frequency::new(mid),
            Length::new(rc),
            Velocity::new(u),
            scale,
            cells,
        )?;
        if f < 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    Ok(Frequency::new(0.5 * (low + high)))
}

/// Result of the quasi-cylindrical vortex-breakdown marching model.
///
/// Terms: PH-05-069
#[derive(Debug, Clone, PartialEq)]
pub struct VortexBreakdownRun {
    /// `(z in m, centerline axial velocity in m s^-1)` at uniform axial samples.
    /// Negative values mark the reversed-flow region of the breakdown.
    pub samples: Vec<(f64, f64)>,
    /// Azimuthal velocity in m s^-1 on the `(z, r)` grid, row-major
    /// `[axial_index * field_cols + radial_column]`. Column `m` is the
    /// integration grid node `j = m * field_stride`.
    pub field: Vec<f64>,
    /// Number of intervals along z.
    pub axial_steps: usize,
    /// Number of radial intervals of the integration grid.
    pub radial_cells: usize,
    /// Number of sampled radial columns in `field`.
    pub field_cols: usize,
    /// Stride between sampled radial nodes of `field`.
    pub field_stride: usize,
    /// Outer radius of the numerical cell in m (`3 R_c`).
    pub outer_radius: f64,
    /// Axial extent of the run in m.
    pub axial_length: f64,
    /// True if the centerline velocity becomes negative somewhere in the run.
    pub reversed: bool,
    /// Downstream length of the reversed region in m (0 when not reversed).
    pub reversed_extent: f64,
    /// Smallest centerline axial velocity along the run, in m s^-1.
    pub min_centerline_velocity: f64,
    /// Asymptotic breakdown criterion `U² − 2 I(0)/threshold_scale < 0`.
    pub breakdown: bool,
    /// Numerical swirl number of the initial Gaussian profile over the outer radius.
    pub swirl_number: f64,
}

/// March the quasi-cylindrical viscous diffusion model of vortex breakdown.
///
/// The Gaussian swirl profile `u_θ = Ω r exp(−r²/R_c²)` on `r ∈ [0, 3 R_c]`
/// with no-slip walls at `r = 0` and `r = 3 R_c` diffuses in downstream
/// distance `z` through `t = z/U` with Crank–Nicolson radial steps. The
/// centerline axial velocity follows from radial equilibrium and total-head
/// conservation; negative values flag a reversed core.
///
/// Terms: PH-05-069
#[allow(clippy::too_many_arguments)]
pub fn simulate_vortex_breakdown(
    omega: Frequency,
    core_radius: Length,
    axial_speed: Velocity,
    nu: KinematicViscosity,
    axial_length: Length,
    radial_cells: usize,
    axial_steps: usize,
    threshold_scale: f64,
) -> Result<VortexBreakdownRun, InstabilityError> {
    let om = require_finite(omega.value(), "angular velocity")?;
    let rc = require_positive(core_radius.value(), "core radius")?;
    let u = require_positive(axial_speed.value(), "axial speed")?;
    let nu = require_positive(nu.value(), "kinematic viscosity")?;
    let length = require_positive(axial_length.value(), "axial length")?;
    let scale = require_positive(threshold_scale, "threshold scale")?;
    if radial_cells < 4 {
        return Err(InstabilityError::InvalidInput {
            quantity: "radial cells",
            reason: "must be at least 4",
        });
    }
    if axial_steps == 0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "axial steps",
            reason: "must be positive",
        });
    }
    let nr = radial_cells;
    let outer = 3.0 * rc;
    let h = outer / nr as f64;
    let n_int = nr - 1;
    // Radial diffusion operator L on interior nodes j = 1..nr-1.
    let mut lower = vec![0.0; n_int];
    let mut diag = vec![0.0; n_int];
    let mut upper = vec![0.0; n_int];
    for k in 0..n_int {
        let r = (k + 1) as f64 * h;
        if k > 0 {
            lower[k] = 1.0 / (h * h) - 1.0 / (2.0 * h * r);
        }
        diag[k] = -2.0 / (h * h) - 1.0 / (r * r);
        if k + 1 < n_int {
            upper[k] = 1.0 / (h * h) + 1.0 / (2.0 * h * r);
        }
    }
    let dz = length / axial_steps as f64;
    let dt = dz / u;
    // The operator L is per square metre, so the step is a diffusivity times a time (m²).
    let dtau = nu * dt;
    // Crank-Nicolson matrix A = I - 0.5 dtau L.
    let mut a_diag = vec![0.0; n_int];
    let mut a_lower = vec![0.0; n_int];
    let mut a_upper = vec![0.0; n_int];
    for k in 0..n_int {
        a_diag[k] = 1.0 - 0.5 * dtau * diag[k];
        a_lower[k] = -0.5 * dtau * lower[k];
        a_upper[k] = -0.5 * dtau * upper[k];
    }
    // Initial Gaussian swirl on the grid.
    let mut u_int = vec![0.0; n_int];
    for (k, value) in u_int.iter_mut().enumerate() {
        let r = (k + 1) as f64 * h;
        *value = om * r * (-(r * r) / (rc * rc)).exp();
    }
    let integral = |values: &[f64]| -> f64 {
        // Trapezoid of u_theta²/r on the full grid (zero at both boundaries).
        let mut acc = 0.0;
        for (k, &value) in values.iter().enumerate().take(n_int) {
            let r = (k + 1) as f64 * h;
            acc += value * value / r;
        }
        acc * h
    };
    let i0_grid = integral(&u_int);
    let i0_accurate = swirl_pressure_integral(Frequency::new(om), Length::new(rc), 2048)?;
    let stride = (nr / 32).max(1);
    let mut field_cols = Vec::new();
    let mut push_row = |values: &[f64]| {
        let mut row = vec![0.0; (nr / stride) + 1];
        for (m, slot) in row.iter_mut().enumerate() {
            let j = (m * stride).min(nr);
            *slot = if j == 0 || j == nr {
                0.0
            } else {
                values[j - 1]
            };
        }
        field_cols.push(row);
    };
    let mut samples = Vec::with_capacity(axial_steps + 1);
    let mut field = Vec::new();
    push_row(&u_int);
    let mut reversed = false;
    let mut first_negative_z: Option<f64> = None;
    let mut min_center = f64::INFINITY;
    for step in 0..=axial_steps {
        let i_now = integral(&u_int);
        let discriminant = u * u - 2.0 * (i0_grid - i_now) / scale;
        let center = if discriminant >= 0.0 {
            discriminant.sqrt()
        } else {
            -(-discriminant).sqrt()
        };
        let z = step as f64 * dz;
        samples.push((z, center));
        min_center = min_center.min(center);
        if center < 0.0 {
            reversed = true;
            if first_negative_z.is_none() {
                first_negative_z = Some(z);
            }
        }
        if step < axial_steps {
            // rhs = u + 0.5 dtau L u
            let mut rhs = vec![0.0; n_int];
            for k in 0..n_int {
                let mut lu = diag[k] * u_int[k];
                if k > 0 {
                    lu += lower[k] * u_int[k - 1];
                }
                if k + 1 < n_int {
                    lu += upper[k] * u_int[k + 1];
                }
                rhs[k] = u_int[k] + 0.5 * dtau * lu;
            }
            // Thomas solve A u_new = rhs.
            let mut cp = vec![0.0; n_int];
            let mut dp = vec![0.0; n_int];
            let d0 = a_diag[0];
            cp[0] = a_upper[0] / d0;
            dp[0] = rhs[0] / d0;
            for k in 1..n_int {
                let denom = a_diag[k] - a_lower[k] * cp[k - 1];
                if !denom.is_finite() || denom.abs() < f64::MIN_POSITIVE {
                    return Err(InstabilityError::NotConverged {
                        procedure: "vortex breakdown tridiagonal solve",
                    });
                }
                cp[k] = a_upper[k] / denom;
                dp[k] = (rhs[k] - a_lower[k] * dp[k - 1]) / denom;
            }
            let mut next = vec![0.0; n_int];
            next[n_int - 1] = dp[n_int - 1];
            for k in (0..n_int - 1).rev() {
                next[k] = dp[k] - cp[k] * next[k + 1];
            }
            u_int = next;
            push_row(&u_int);
        }
    }
    // Release the closure before reading the collected rows.
    drop(push_row);
    // The collected rows have axial_steps + 1 entries; flatten in z-major order.
    let cols = (nr / stride) + 1;
    field.resize(field_cols.len() * cols, 0.0);
    for (z_idx, row) in field_cols.iter().enumerate() {
        for (r_idx, value) in row.iter().enumerate() {
            field[z_idx * cols + r_idx] = *value;
        }
    }
    let breakdown = u * u - 2.0 * i0_accurate / scale < 0.0;
    let reversed_extent = first_negative_z
        .map(|z0| length - z0)
        .unwrap_or(0.0)
        .max(0.0);
    let swirl = swirl_number(
        Length::new(outer),
        |_| Velocity::new(u),
        |r| {
            let rv = r.value();
            Velocity::new(om * rv * (-(rv * rv) / (rc * rc)).exp())
        },
        1024,
    )?;
    Ok(VortexBreakdownRun {
        samples,
        field,
        axial_steps,
        radial_cells: nr,
        field_cols: cols,
        field_stride: stride,
        outer_radius: outer,
        axial_length: length,
        reversed,
        reversed_extent,
        min_centerline_velocity: min_center,
        breakdown,
        swirl_number: swirl,
    })
}
