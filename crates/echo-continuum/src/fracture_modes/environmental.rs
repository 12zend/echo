//! Environmentally assisted fracture: hydrogen diffusion/Oriani enrichment and
//! stress-corrosion cracking (`PH-04-045`, `PH-04-046`).
//!
//! Terms: PH-04-045 PH-04-046

use echo_core::units::{Length, Pressure, Temperature, Time, Velocity};

use crate::inelastic::fracture::StressIntensity;

use super::{FractureError, Result};

/// Oriani-type equilibrium hydrogen concentration:
/// `C = C_L exp(V_H σ_h / (R T))`.
///
/// `lattice_concentration` is `C_L` in mol m⁻³, `partial_molar_volume` is `V_H`
/// in m³ mol⁻¹, `hydrostatic_stress` is `σ_h` in Pa (tension positive),
/// `temperature` is T in K and `gas_constant` is R in J mol⁻¹ K⁻¹ (from
/// `const.N_A * const.k_B`). Returns C in mol m⁻³.
///
/// Terms: PH-04-045
pub fn oriani_concentration(
    lattice_concentration: f64,
    partial_molar_volume: f64,
    hydrostatic_stress: Pressure,
    temperature: Temperature,
    gas_constant: f64,
) -> Result<f64> {
    if lattice_concentration < 0.0 || !lattice_concentration.is_finite() {
        return Err(FractureError::InvalidParameter(
            "lattice concentration must be finite and non-negative",
        ));
    }
    if !partial_molar_volume.is_finite() || partial_molar_volume < 0.0 {
        return Err(FractureError::InvalidParameter(
            "partial molar volume must be finite and non-negative",
        ));
    }
    let t = temperature.value();
    if t <= 0.0 || !t.is_finite() {
        return Err(FractureError::InvalidParameter(
            "temperature must be positive",
        ));
    }
    if gas_constant <= 0.0 || !gas_constant.is_finite() {
        return Err(FractureError::InvalidParameter(
            "gas constant must be positive",
        ));
    }
    let exponent = partial_molar_volume * hydrostatic_stress.value() / (gas_constant * t);
    let c = lattice_concentration * exponent.exp();
    if !c.is_finite() {
        return Err(FractureError::OutOfRange(
            "hydrogen concentration overflowed",
        ));
    }
    Ok(c)
}

/// One-dimensional hydrogen diffusion in a slab `0 <= x <= length`.
///
/// Solves `∂C/∂t = D ∂²C/∂x²` with `C(0,t) = surface_concentration`,
/// `∂C/∂x(length,t) = 0` and uniform initial concentration `initial`.
/// Crank–Nicolson in time, `nodes + 1` nodes with spacing `dx = length/nodes`.
/// Returns the concentration profile (mol m⁻³) at `duration`.
///
/// Terms: PH-04-045
pub fn hydrogen_diffusion_1d(
    nodes: usize,
    length: Length,
    diffusivity_m2_per_s: f64,
    duration: Time,
    steps: usize,
    initial: f64,
    surface_concentration: f64,
) -> Result<Vec<f64>> {
    let mut history = hydrogen_diffusion_history(
        nodes,
        length,
        diffusivity_m2_per_s,
        duration,
        steps,
        initial,
        surface_concentration,
        1,
    )?;
    history
        .pop()
        .ok_or(FractureError::NoConvergence("no diffusion snapshot"))
}

/// Same as [`hydrogen_diffusion_1d`], returning `snapshots` evenly spaced
/// profiles including the final state (the first snapshot is at `t = 0`).
///
/// Terms: PH-04-045
#[allow(clippy::too_many_arguments)]
pub fn hydrogen_diffusion_history(
    nodes: usize,
    length: Length,
    diffusivity_m2_per_s: f64,
    duration: Time,
    steps: usize,
    initial: f64,
    surface_concentration: f64,
    snapshots: usize,
) -> Result<Vec<Vec<f64>>> {
    let l = length.value();
    if nodes < 2 || l <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "diffusion grid needs at least two intervals and positive length",
        ));
    }
    if !(diffusivity_m2_per_s > 0.0 && diffusivity_m2_per_s.is_finite()) {
        return Err(FractureError::InvalidParameter(
            "diffusivity must be positive",
        ));
    }
    let t_end = duration.value();
    if t_end <= 0.0 || steps == 0 {
        return Err(FractureError::InvalidParameter(
            "duration and steps must be positive",
        ));
    }
    if initial < 0.0 || surface_concentration < 0.0 {
        return Err(FractureError::InvalidParameter(
            "concentrations must be non-negative",
        ));
    }
    let dx = l / nodes as f64;
    let dt = t_end / steps as f64;
    let r = diffusivity_m2_per_s * dt / (2.0 * dx * dx);
    let n_unknown = nodes;
    if snapshots == 0 {
        return Err(FractureError::InvalidParameter(
            "snapshots must be positive",
        ));
    }
    let mut c = vec![0.0_f64; nodes + 1];
    for (j, val) in c.iter_mut().enumerate() {
        *val = if j == 0 {
            surface_concentration
        } else {
            initial
        };
    }
    let mut out = Vec::with_capacity(snapshots);
    out.push(c.clone());
    let stride = (steps as f64 / snapshots as f64).ceil().max(1.0) as usize;
    // Tridiagonal system for j = 1..=nodes, stored as rows 0..n_unknown.
    let mut lower = vec![0.0_f64; n_unknown];
    let mut diag = vec![0.0_f64; n_unknown];
    let mut upper = vec![0.0_f64; n_unknown];
    let mut rhs = vec![0.0_f64; n_unknown];
    for row in 0..n_unknown {
        let j = row + 1;
        if j == nodes {
            diag[row] = 1.0 + 2.0 * r;
            lower[row] = -2.0 * r;
        } else {
            diag[row] = 1.0 + 2.0 * r;
            lower[row] = if row > 0 { -r } else { 0.0 };
            upper[row] = -r;
        }
    }
    for step in 0..steps {
        for (row, rhs_row) in rhs.iter_mut().enumerate() {
            let j = row + 1;
            let c_j = c[j];
            *rhs_row = if j == nodes {
                (1.0 - 2.0 * r) * c_j + 2.0 * r * c[nodes - 1]
            } else {
                let left = c[j - 1];
                (1.0 - 2.0 * r) * c_j
                    + r * (left + c[j + 1])
                    + if j == 1 {
                        r * surface_concentration
                    } else {
                        0.0
                    }
            };
        }
        solve_tridiagonal(&lower, &diag, &upper, &mut rhs)?;
        c[1..=n_unknown].copy_from_slice(&rhs[..n_unknown]);
        c[0] = surface_concentration;
        if (step + 1) % stride == 0 || step + 1 == steps {
            out.push(c.clone());
        }
    }
    Ok(out)
}

fn solve_tridiagonal(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &mut [f64]) -> Result<()> {
    let n = diag.len();
    if n == 0 || lower.len() != n || upper.len() != n || rhs.len() != n {
        return Err(FractureError::InvalidParameter(
            "tridiagonal system has inconsistent sizes",
        ));
    }
    let mut cp = vec![0.0_f64; n];
    let mut dp = vec![0.0_f64; n];
    let mut denom = diag[0];
    if denom.abs() <= 1.0e-300 {
        return Err(FractureError::NoConvergence(
            "tridiagonal system has a zero pivot",
        ));
    }
    cp[0] = upper[0] / denom;
    dp[0] = rhs[0] / denom;
    for i in 1..n {
        denom = diag[i] - lower[i] * cp[i - 1];
        if denom.abs() <= 1.0e-300 {
            return Err(FractureError::NoConvergence(
                "tridiagonal system has a zero pivot",
            ));
        }
        cp[i] = upper[i] / denom;
        dp[i] = (rhs[i] - lower[i] * dp[i - 1]) / denom;
    }
    rhs[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        rhs[i] = dp[i] - cp[i] * rhs[i + 1];
    }
    Ok(())
}

/// Stress intensity factor of a centre crack of half-length `a` in a remote
/// tension `σ`: `K_I = Y σ √(π a)`.
///
/// Terms: PH-04-046
pub fn center_crack_stress_intensity(
    stress: Pressure,
    half_length: Length,
    geometry_factor: echo_core::units::Dimensionless,
) -> Result<StressIntensity> {
    let sigma = stress.value();
    let a = half_length.value();
    let y = geometry_factor.value();
    if sigma <= 0.0 {
        return Err(FractureError::OutOfRange(
            "stress intensity requires tensile stress (no growth in compression)",
        ));
    }
    if a <= 0.0 || y <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "crack length and geometry factor must be positive",
        ));
    }
    StressIntensity::new(y * sigma * (std::f64::consts::PI * a).sqrt())
        .map_err(|_| FractureError::InvalidParameter("invalid stress intensity"))
}

/// Phenomenological three-stage SCC crack-growth law.
///
/// - stage I (`K_ISCC <= K < K_I,II`): `v = v_II (K / K_I,II)^n`;
/// - stage II (`K_I,II <= K < K_II,III`): `v = v_II` (plateau);
/// - stage III (`K >= K_II,III`): `v = v_II (K / K_II,III)^m`;
/// - below `K_ISCC`: `v = 0`.
///
/// Terms: PH-04-046
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SccLaw {
    /// Threshold stress intensity `K_ISCC` (Pa√m).
    pub threshold: StressIntensity,
    /// Upper end of stage I / start of the plateau (Pa√m).
    pub stage1_end: StressIntensity,
    /// End of the plateau / start of stage III (Pa√m).
    pub stage3_start: StressIntensity,
    /// Plateau velocity `v_II` (m s⁻¹).
    pub plateau_velocity: Velocity,
    /// Stage-I exponent `n`.
    pub stage1_exponent: echo_core::units::Dimensionless,
    /// Stage-III exponent `m`.
    pub stage3_exponent: echo_core::units::Dimensionless,
}

impl SccLaw {
    /// Checks that thresholds are positive and ordered and that velocities and
    /// exponents are positive.
    ///
    /// Terms: PH-04-046
    pub fn new(
        threshold: StressIntensity,
        stage1_end: StressIntensity,
        stage3_start: StressIntensity,
        plateau_velocity: Velocity,
        stage1_exponent: echo_core::units::Dimensionless,
        stage3_exponent: echo_core::units::Dimensionless,
    ) -> Result<Self> {
        if !(threshold.value() < stage1_end.value() && stage1_end.value() < stage3_start.value()) {
            return Err(FractureError::InvalidParameter(
                "SCC thresholds must satisfy K_ISCC < stage1_end < stage3_start",
            ));
        }
        if plateau_velocity.value() <= 0.0 {
            return Err(FractureError::InvalidParameter(
                "plateau velocity must be positive",
            ));
        }
        if stage1_exponent.value() <= 0.0 || stage3_exponent.value() <= 0.0 {
            return Err(FractureError::InvalidParameter(
                "SCC exponents must be positive",
            ));
        }
        Ok(Self {
            threshold,
            stage1_end,
            stage3_start,
            plateau_velocity,
            stage1_exponent,
            stage3_exponent,
        })
    }

    /// Crack velocity (m s⁻¹) at stress intensity `k`.
    ///
    /// Terms: PH-04-046
    pub fn velocity(&self, k: StressIntensity) -> Result<Velocity> {
        let value = k.value();
        if value <= self.threshold.value() {
            return Ok(Velocity::new(0.0));
        }
        let v2 = self.plateau_velocity.value();
        if value < self.stage1_end.value() {
            let ratio = value / self.stage1_end.value();
            return Ok(Velocity::new(v2 * ratio.powf(self.stage1_exponent.value())));
        }
        if value < self.stage3_start.value() {
            return Ok(Velocity::new(v2));
        }
        let ratio = value / self.stage3_start.value();
        let v = v2 * ratio.powf(self.stage3_exponent.value());
        if !v.is_finite() {
            return Err(FractureError::OutOfRange(
                "stage-III crack velocity overflowed",
            ));
        }
        Ok(Velocity::new(v))
    }
}

/// Integrates the SCC crack-growth ODE `da/dt = v(K_I(a))` for a centre crack
/// under constant remote tension with classical RK4.
///
/// Returns samples of `(t, a)` including the initial point.
///
/// Terms: PH-04-046
pub fn grow_scc_crack(
    law: &SccLaw,
    stress: Pressure,
    geometry_factor: echo_core::units::Dimensionless,
    initial_half_length: Length,
    duration: Time,
    steps: usize,
) -> Result<Vec<(Time, Length)>> {
    let a0 = initial_half_length.value();
    let t_end = duration.value();
    if a0 <= 0.0 || t_end <= 0.0 || steps == 0 {
        return Err(FractureError::InvalidParameter(
            "initial crack, duration and steps must be positive",
        ));
    }
    let dt = t_end / steps as f64;
    let rate = |a: f64| -> Result<f64> {
        if a <= 0.0 {
            return Err(FractureError::OutOfRange("crack length became negative"));
        }
        let k = center_crack_stress_intensity(stress, Length::new(a), geometry_factor)?;
        Ok(law.velocity(k)?.value())
    };
    let mut a = a0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), Length::new(a)));
    for step in 0..steps {
        let t = step as f64 * dt;
        let k1 = rate(a)?;
        let k2 = rate(a + 0.5 * dt * k1)?;
        let k3 = rate(a + 0.5 * dt * k2)?;
        let k4 = rate(a + dt * k3)?;
        a += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if !a.is_finite() {
            return Err(FractureError::NoConvergence(
                "crack growth integration diverged",
            ));
        }
        out.push((Time::new(t + dt), Length::new(a)));
    }
    Ok(out)
}
