//! Jets, plumes, entrainment, two-phase flow, rarefied gas and aeroacoustics.
//!
//! Terms: PH-05-007, PH-05-031, PH-05-032, PH-05-052, PH-05-053, PH-05-054,
//! PH-05-055, PH-05-081, PH-05-087, PH-05-088
//!
//! Sources are recorded in the phenomenon cards `cards/s05/PH-05-*.md`; the
//! experimental relations quoted there are used only in their stated ranges.

use std::f64::consts::PI;
use std::fmt;

/// Errors returned by this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JetsPlumesError {
    /// A scalar input is non-physical or non-finite.
    InvalidInput {
        /// Name of the input.
        quantity: &'static str,
        /// Why it is rejected.
        reason: &'static str,
    },
    /// An input lies outside the range where a relation is used.
    OutOfRange {
        /// Name of the relation or quantity.
        quantity: &'static str,
        /// Accepted range.
        range: &'static str,
    },
    /// An iterative procedure did not converge.
    NotConverged {
        /// Name of the procedure.
        procedure: &'static str,
    },
    /// A computed state became non-finite.
    NonFinite,
}

impl fmt::Display for JetsPlumesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { quantity, reason } => {
                write!(f, "invalid {quantity}: {reason}")
            }
            Self::OutOfRange { quantity, range } => {
                write!(f, "{quantity} outside supported range: {range}")
            }
            Self::NotConverged { procedure } => {
                write!(f, "{procedure} did not converge")
            }
            Self::NonFinite => f.write_str("computed state is not finite"),
        }
    }
}

impl std::error::Error for JetsPlumesError {}

fn positive(value: f64, quantity: &'static str) -> Result<f64, JetsPlumesError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(JetsPlumesError::InvalidInput {
            quantity,
            reason: "must be finite and > 0",
        })
    }
}

fn non_negative(value: f64, quantity: &'static str) -> Result<f64, JetsPlumesError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(JetsPlumesError::InvalidInput {
            quantity,
            reason: "must be finite and >= 0",
        })
    }
}

// ---------------------------------------------------------------------------
// PH-05-007 vortex ring
// ---------------------------------------------------------------------------

/// Thin vortex-ring translation speed from the Kelvin--Saffman approximation.
///
/// `circulation` is m^2/s, `radius` and `core` are m; returns m/s.
/// Valid for a thin ring (`core << radius`) with uniform core vorticity and
/// `ln(8 R / a) > 1/4`.
///
/// Terms: PH-05-007
pub fn vortex_ring_speed(circulation: f64, radius: f64, core: f64) -> Result<f64, JetsPlumesError> {
    let gamma = positive(circulation, "circulation")?;
    let r = positive(radius, "ring radius")?;
    let a = positive(core, "ring core radius")?;
    let arg = 8.0 * r / a;
    if arg.ln() <= 0.25 {
        return Err(JetsPlumesError::OutOfRange {
            quantity: "thin-ring logarithm ln(8R/a)",
            range: "> 0.25",
        });
    }
    let speed = gamma / (4.0 * PI * r) * (arg.ln() - 0.25);
    positive(speed, "ring speed")
}

/// Vortex-ring impulse `I = rho Gamma pi R^2` in kg m/s.
///
/// Terms: PH-05-007
pub fn vortex_ring_impulse(
    density: f64,
    circulation: f64,
    radius: f64,
) -> Result<f64, JetsPlumesError> {
    let rho = positive(density, "density")?;
    let gamma = positive(circulation, "circulation")?;
    let r = positive(radius, "ring radius")?;
    Ok(rho * gamma * PI * r * r)
}

/// Viscous growth of a vortex-ring core radius, `sqrt(a0^2 + 4 nu t)` (m).
///
/// Terms: PH-05-007
pub fn vortex_ring_core_radius(
    initial_core: f64,
    kinematic_viscosity: f64,
    time: f64,
) -> Result<f64, JetsPlumesError> {
    let a0 = positive(initial_core, "initial core radius")?;
    let nu = non_negative(kinematic_viscosity, "kinematic viscosity")?;
    let t = non_negative(time, "time")?;
    Ok((a0 * a0 + 4.0 * nu * t).sqrt())
}

/// Position of the ring after a sequence of `steps` equal time steps with
/// slowly changing core radius (m). The velocity is re-evaluated at every step.
///
/// Terms: PH-05-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RingStep {
    /// Time from the start (s).
    pub time: f64,
    /// Axial position (m).
    pub z: f64,
    /// Core radius (m).
    pub core: f64,
    /// Translation speed (m/s).
    pub speed: f64,
}

/// Advances a thin vortex ring along its axis with a viscously growing core.
///
/// Terms: PH-05-007
pub fn advance_vortex_ring(
    circulation: f64,
    radius: f64,
    initial_core: f64,
    kinematic_viscosity: f64,
    duration: f64,
    steps: usize,
) -> Result<Vec<RingStep>, JetsPlumesError> {
    let gamma = positive(circulation, "circulation")?;
    let r = positive(radius, "ring radius")?;
    let a0 = positive(initial_core, "initial core radius")?;
    let nu = non_negative(kinematic_viscosity, "kinematic viscosity")?;
    let total = non_negative(duration, "duration")?;
    if steps == 0 {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "steps",
            reason: "must be >= 1",
        });
    }
    let dt = total / steps as f64;
    let mut z = 0.0;
    let mut out = Vec::with_capacity(steps + 1);
    let a_initial = vortex_ring_core_radius(a0, nu, 0.0)?;
    let u_initial = vortex_ring_speed(gamma, r, a_initial)?;
    out.push(RingStep {
        time: 0.0,
        z,
        core: a_initial,
        speed: u_initial,
    });
    for i in 0..steps {
        let t0 = i as f64 * dt;
        let tm = t0 + 0.5 * dt;
        let a_mid = vortex_ring_core_radius(a0, nu, tm)?;
        let u_mid = vortex_ring_speed(gamma, r, a_mid)?;
        z += dt * u_mid;
        let a = vortex_ring_core_radius(a0, nu, tm + 0.5 * dt)?;
        let u = vortex_ring_speed(gamma, r, a)?;
        out.push(RingStep {
            time: (i + 1) as f64 * dt,
            z,
            core: a,
            speed: u,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-05-053/054/055 jets, plumes and entrainment
// ---------------------------------------------------------------------------

/// Momentum flux of a Gaussian self-similar round jet,
/// `J = rho pi u_c^2 b^2 / (2 ln 2)` (kg m/s^2).
///
/// Terms: PH-05-053
pub fn gaussian_jet_momentum_flux(density: f64, center_speed: f64, half_width: f64) -> f64 {
    density * PI * center_speed * center_speed * half_width * half_width / (2.0 * 2.0_f64.ln())
}

/// Volume flux of a Gaussian self-similar round jet,
/// `Q = pi u_c b^2 / ln 2` (m^3/s).
///
/// Terms: PH-05-053
pub fn gaussian_jet_volume_flux(center_speed: f64, half_width: f64) -> f64 {
    PI * center_speed * half_width * half_width / 2.0_f64.ln()
}

/// One station of a top-hat integral jet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JetPoint {
    /// Axial distance (m).
    pub x: f64,
    /// Jet radius `b` (m).
    pub half_width: f64,
    /// Top-hat axial speed (m/s).
    pub center_speed: f64,
    /// Volume flux (m^3/s).
    pub volume_flux: f64,
    /// Momentum flux (N).
    pub momentum_flux: f64,
}

/// One station of a top-hat pure plume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlumePoint {
    /// Height above the source (m).
    pub z: f64,
    /// Plume radius `b` (m).
    pub half_width: f64,
    /// Vertical speed (m/s).
    pub speed: f64,
    /// Reduced gravity `g' = g delta rho / rho` (m/s^2).
    pub reduced_gravity: f64,
    /// Buoyancy flux `B = pi b^2 w g'` (m^4/s^3).
    pub buoyancy_flux: f64,
    /// Volume flux `Q = pi b^2 w` (m^3/s).
    pub volume_flux: f64,
}

/// Integrates a round top-hat jet with constant entrainment coefficient
/// `d(b^2 w)/dx = 2 alpha b w`, `rho pi b^2 w^2 = const`.
///
/// The returned points are in m, m/s, m^3/s and N.
///
/// Terms: PH-05-053, PH-05-055
pub fn integrate_jet(
    momentum_flux: f64,
    density: f64,
    alpha: f64,
    x0: f64,
    half_width0: f64,
    x_end: f64,
    steps: usize,
) -> Result<Vec<JetPoint>, JetsPlumesError> {
    let j = positive(momentum_flux, "momentum flux")?;
    let rho = positive(density, "density")?;
    let a = positive(alpha, "entrainment coefficient")?;
    let b0 = positive(half_width0, "initial jet radius")?;
    let x0 = non_negative(x0, "initial distance")?;
    let xe = positive(x_end, "end distance")?;
    if xe <= x0 || steps == 0 {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "integration interval",
            reason: "x_end must exceed x0 and steps >= 1",
        });
    }
    let mut out = Vec::with_capacity(steps + 1);
    let dx = (xe - x0) / steps as f64;
    let mut b = b0;
    let mut x = x0;
    for i in 0..=steps {
        let w = if b > 0.0 {
            (j / (rho * PI * b * b)).sqrt()
        } else {
            0.0
        };
        out.push(JetPoint {
            x,
            half_width: b,
            center_speed: w,
            volume_flux: PI * b * b * w,
            momentum_flux: rho * PI * b * b * w * w,
        });
        // RK4 for db/dx = 2 alpha (the entrainment closure with momentum conservation).
        let k1 = 2.0 * a;
        let k2 = 2.0 * a;
        let k3 = 2.0 * a;
        let k4 = 2.0 * a;
        b += dx * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        x = x0 + (i + 1) as f64 * dx;
    }
    if out
        .iter()
        .any(|p| !p.half_width.is_finite() || !p.center_speed.is_finite())
    {
        return Err(JetsPlumesError::NonFinite);
    }
    Ok(out)
}

/// Integrates a pure round plume with the Morton--Taylor--Turner top-hat closure.
///
/// Equations in `z`: `db/dz = 2 alpha - g' b / w^2`,
/// `dw/dz = 2 g' / w`, and `b^2 w g'` constant (with `B = pi b^2 w g'`).
/// The initial state is the exact pure-plume similarity state at `z0`.
///
/// Terms: PH-05-054, PH-05-055
pub fn integrate_plume(
    buoyancy_flux: f64,
    alpha: f64,
    z0: f64,
    z_end: f64,
    steps: usize,
) -> Result<Vec<PlumePoint>, JetsPlumesError> {
    let bflux = positive(buoyancy_flux, "buoyancy flux")?;
    let a = positive(alpha, "entrainment coefficient")?;
    let z_start = positive(z0, "initial height")?;
    let z_stop = positive(z_end, "end height")?;
    if z_stop <= z_start || steps == 0 {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "integration interval",
            reason: "z_end must exceed z0 and steps >= 1",
        });
    }
    let beta = 6.0 / 5.0 * a;
    let c = (3.0 * bflux / (2.0 * PI * beta * beta)).cbrt();
    let mut state = [beta * z_start, c * z_start.powf(-1.0 / 3.0), 0.0];
    state[2] = bflux / (PI * state[0] * state[0] * state[1]);
    let deriv = |s: [f64; 3]| -> [f64; 3] {
        let (b, w, gp) = (s[0], s[1], s[2]);
        let db = 2.0 * a - gp * b / (w * w);
        let dw = 2.0 * gp / w - 2.0 * a * w / b;
        let dgp = -gp * (2.0 * db / b + dw / w);
        [db, dw, dgp]
    };
    let dz = (z_stop - z_start) / steps as f64;
    let mut out = Vec::with_capacity(steps + 1);
    let mut z = z_start;
    for i in 0..=steps {
        let (b, w, gp) = (state[0], state[1], state[2]);
        out.push(PlumePoint {
            z,
            half_width: b,
            speed: w,
            reduced_gravity: gp,
            buoyancy_flux: PI * b * b * w * gp,
            volume_flux: PI * b * b * w,
        });
        let k1 = deriv(state);
        let s2 = [
            state[0] + 0.5 * dz * k1[0],
            state[1] + 0.5 * dz * k1[1],
            state[2] + 0.5 * dz * k1[2],
        ];
        let k2 = deriv(s2);
        let s3 = [
            state[0] + 0.5 * dz * k2[0],
            state[1] + 0.5 * dz * k2[1],
            state[2] + 0.5 * dz * k2[2],
        ];
        let k3 = deriv(s3);
        let s4 = [
            state[0] + dz * k3[0],
            state[1] + dz * k3[1],
            state[2] + dz * k3[2],
        ];
        let k4 = deriv(s4);
        for cidx in 0..3 {
            state[cidx] += dz * (k1[cidx] + 2.0 * k2[cidx] + 2.0 * k3[cidx] + k4[cidx]) / 6.0;
        }
        z = z_start + (i + 1) as f64 * dz;
    }
    if out
        .iter()
        .any(|p| !p.half_width.is_finite() || !p.speed.is_finite() || p.speed <= 0.0)
    {
        return Err(JetsPlumesError::NonFinite);
    }
    Ok(out)
}

/// Entrainment velocity `u_e = alpha w` (m/s) of a jet or plume.
///
/// Terms: PH-05-055
pub fn entrainment_velocity(alpha: f64, speed: f64) -> Result<f64, JetsPlumesError> {
    Ok(positive(alpha, "entrainment coefficient")? * non_negative(speed, "speed")?)
}

// ---------------------------------------------------------------------------
// PH-05-052 Coanda effect
// ---------------------------------------------------------------------------

/// Pressure difference `p(r_out) - p(r_in)` of an ideal free vortex of
/// circulation `gamma`, integrated numerically from `dp/dr = rho u(r)^2 / r`
/// with `u = gamma / (2 pi r)`.
///
/// Terms: PH-05-052
pub fn free_vortex_pressure_integral(
    density: f64,
    circulation: f64,
    r_inner: f64,
    r_outer: f64,
    intervals: usize,
) -> Result<f64, JetsPlumesError> {
    let rho = positive(density, "density")?;
    let gamma = positive(circulation, "circulation")?;
    let r1 = positive(r_inner, "inner radius")?;
    let r2 = positive(r_outer, "outer radius")?;
    if r2 <= r1 || intervals == 0 || intervals % 2 != 0 {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "radial integration",
            reason: "need r_outer > r_inner > 0 and a positive even number of intervals",
        });
    }
    let f = |r: f64| -> f64 {
        let u = gamma / (2.0 * PI * r);
        rho * u * u / r
    };
    let h = (r2 - r1) / intervals as f64;
    let mut sum = f(r1) + f(r2);
    for i in 1..intervals {
        let r = r1 + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(r);
    }
    Ok(sum * h / 3.0)
}

/// Closed-form pressure difference between two radii of an ideal free vortex
/// (`p2 - p1 = rho gamma^2 / (8 pi^2) (1/r1^2 - 1/r2^2)`).
///
/// Terms: PH-05-052
pub fn free_vortex_pressure_difference(
    density: f64,
    circulation: f64,
    r_inner: f64,
    r_outer: f64,
) -> Result<f64, JetsPlumesError> {
    let rho = positive(density, "density")?;
    let gamma = positive(circulation, "circulation")?;
    let r1 = positive(r_inner, "inner radius")?;
    let r2 = positive(r_outer, "outer radius")?;
    if r2 <= r1 {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "radial interval",
            reason: "r_outer must exceed r_inner",
        });
    }
    Ok(rho * gamma * gamma / (8.0 * PI * PI) * (1.0 / (r1 * r1) - 1.0 / (r2 * r2)))
}

/// One point on a Coanda-attracted jet centreline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoandaPoint {
    /// Downstream distance (m).
    pub x: f64,
    /// Height above the wall (m).
    pub y: f64,
    /// Normal velocity toward the wall (m/s).
    pub normal_velocity: f64,
    /// Time since leaving the nozzle (s).
    pub time: f64,
}

/// Integrates a jet centreline above a flat wall under entrainment-driven suction.
///
/// The gap velocity `v_g = alpha U b / y` gives `delta p = rho v_g^2 / 2`;
/// the lateral acceleration is `a = delta p / (rho b) = alpha^2 U^2 b / (2 y^2)`.
/// The trajectory stops when the jet reaches the wall or `x = x_end`.
///
/// Terms: PH-05-052
pub fn coanda_trajectory(
    jet_speed: f64,
    jet_width: f64,
    initial_gap: f64,
    alpha: f64,
    x_end: f64,
    steps: usize,
) -> Result<Vec<CoandaPoint>, JetsPlumesError> {
    let u = positive(jet_speed, "jet speed")?;
    let b = positive(jet_width, "jet width")?;
    let h0 = positive(initial_gap, "initial gap")?;
    let a = positive(alpha, "entrainment coefficient")?;
    let x_end = positive(x_end, "end distance")?;
    if steps == 0 {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "steps",
            reason: "must be >= 1",
        });
    }
    let c = 0.5 * a * a * u * u * b;
    let dt = x_end / (u * steps as f64);
    let mut state = [0.0_f64, h0, 0.0]; // x, y, vy
    let deriv = |s: [f64; 3]| -> [f64; 3] {
        let y = s[1].max(1e-9);
        [u, s[2], -c / (y * y)]
    };
    let mut out = Vec::with_capacity(steps + 1);
    out.push(CoandaPoint {
        x: 0.0,
        y: h0,
        normal_velocity: 0.0,
        time: 0.0,
    });
    for i in 0..steps {
        let k1 = deriv(state);
        let s2 = [
            state[0] + 0.5 * dt * k1[0],
            state[1] + 0.5 * dt * k1[1],
            state[2] + 0.5 * dt * k1[2],
        ];
        let k2 = deriv(s2);
        let s3 = [
            state[0] + 0.5 * dt * k2[0],
            state[1] + 0.5 * dt * k2[1],
            state[2] + 0.5 * dt * k2[2],
        ];
        let k3 = deriv(s3);
        let s4 = [
            state[0] + dt * k3[0],
            state[1] + dt * k3[1],
            state[2] + dt * k3[2],
        ];
        let k4 = deriv(s4);
        for cidx in 0..3 {
            state[cidx] += dt * (k1[cidx] + 2.0 * k2[cidx] + 2.0 * k3[cidx] + k4[cidx]) / 6.0;
        }
        let time = (i + 1) as f64 * dt;
        if state[1] <= 0.0 {
            let y = state[1].max(0.0);
            out.push(CoandaPoint {
                x: u * time,
                y,
                normal_velocity: state[2],
                time,
            });
            break;
        }
        out.push(CoandaPoint {
            x: state[0],
            y: state[1],
            normal_velocity: state[2],
            time,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-05-032 mixing
// ---------------------------------------------------------------------------

/// Advances a periodic 1-D advection--diffusion field by `steps` explicit steps:
/// `c_t + U c_x = D c_xx`. The model works on a uniform grid with spacing `dx`
/// (m), velocity `velocity` (m/s), diffusivity `diffusivity` (m^2/s) and time
/// step `dt` (s).
///
/// Terms: PH-05-032
pub fn advect_diffuse_periodic(
    concentration: &[f64],
    dx: f64,
    dt: f64,
    diffusivity: f64,
    velocity: f64,
    steps: usize,
) -> Result<Vec<f64>, JetsPlumesError> {
    let n = concentration.len();
    if n < 3 {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "grid",
            reason: "need at least three cells",
        });
    }
    if !concentration.iter().all(|c| c.is_finite() && *c >= 0.0) {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "concentration",
            reason: "must be finite and non-negative",
        });
    }
    let dx = positive(dx, "grid spacing")?;
    let dt = positive(dt, "time step")?;
    let d = non_negative(diffusivity, "diffusivity")?;
    let u = velocity;
    if !u.is_finite() {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "velocity",
            reason: "must be finite",
        });
    }
    let fourier = d * dt / (dx * dx);
    let cfl = u.abs() * dt / dx;
    if fourier > 0.2 || cfl > 0.2 {
        return Err(JetsPlumesError::OutOfRange {
            quantity: "explicit scheme stability",
            range: "D dt/dx^2 <= 0.2 and |U| dt/dx <= 0.2",
        });
    }
    let mut c = concentration.to_vec();
    let mut next = vec![0.0; n];
    for _ in 0..steps {
        for i in 0..n {
            let im = (i + n - 1) % n;
            let ip = (i + 1) % n;
            let adv = -u * (c[ip] - c[im]) / (2.0 * dx);
            let diff = d * (c[ip] - 2.0 * c[i] + c[im]) / (dx * dx);
            next[i] = c[i] + dt * (adv + diff);
            if next[i] < 0.0 && next[i] > -1e-14 {
                next[i] = 0.0;
            }
            if next[i] < 0.0 {
                return Err(JetsPlumesError::NonFinite);
            }
        }
        std::mem::swap(&mut c, &mut next);
    }
    Ok(c)
}

// ---------------------------------------------------------------------------
// PH-05-081 two-phase flow
// ---------------------------------------------------------------------------

/// Void fraction from the drift-flux relation `j_g = alpha (C0 j + V_gj)`.
///
/// `j_g` and `j` are superficial velocities (m/s), `C0` and `V_gj` (m/s).
/// Returns dimensionless `alpha`; rejects values outside 0..=1.
///
/// Terms: PH-05-081
pub fn drift_flux_void_fraction(
    j_g: f64,
    j: f64,
    c0: f64,
    drift_velocity: f64,
) -> Result<f64, JetsPlumesError> {
    let jg = non_negative(j_g, "gas superficial velocity")?;
    let jm = positive(j, "mixture superficial velocity")?;
    let c0 = positive(c0, "distribution coefficient")?;
    let vgj = non_negative(drift_velocity, "drift velocity")?;
    let denom = c0 * jm + vgj;
    let alpha = jg / denom;
    if alpha > 1.0 || !alpha.is_finite() {
        return Err(JetsPlumesError::OutOfRange {
            quantity: "void fraction",
            range: "0 <= alpha <= 1",
        });
    }
    Ok(alpha)
}

/// Homogeneous-flow void fraction `alpha = j_g / j`.
///
/// Terms: PH-05-081
pub fn homogeneous_void_fraction(j_g: f64, j: f64) -> Result<f64, JetsPlumesError> {
    drift_flux_void_fraction(j_g, j, 1.0, 0.0)
}

/// Mixture density `rho_m = alpha rho_g + (1 - alpha) rho_l` in kg/m^3.
///
/// Terms: PH-05-081
pub fn mixture_density(alpha: f64, rho_liquid: f64, rho_gas: f64) -> Result<f64, JetsPlumesError> {
    let a = positive_or_zero_unit(alpha, "void fraction")?;
    let rl = positive(rho_liquid, "liquid density")?;
    let rg = positive(rho_gas, "gas density")?;
    Ok(a * rg + (1.0 - a) * rl)
}

fn positive_or_zero_unit(value: f64, name: &'static str) -> Result<f64, JetsPlumesError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(JetsPlumesError::OutOfRange {
            quantity: name,
            range: "0 <= value <= 1",
        })
    }
}

/// Flow-pattern label from void fraction (diagnostic aid only; not a Taitel--Dukler map).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoPhasePattern {
    /// Bubbly flow.
    Bubbly,
    /// Slug or churn flow.
    Slug,
    /// Annular or mist flow.
    Annular,
}

/// Diagnostic flow-pattern classification by void fraction.
///
/// Terms: PH-05-081
pub fn two_phase_pattern(alpha: f64) -> Result<TwoPhasePattern, JetsPlumesError> {
    let a = positive_or_zero_unit(alpha, "void fraction")?;
    if a < 0.25 {
        Ok(TwoPhasePattern::Bubbly)
    } else if a < 0.75 {
        Ok(TwoPhasePattern::Slug)
    } else {
        Ok(TwoPhasePattern::Annular)
    }
}

// ---------------------------------------------------------------------------
// PH-05-087 rarefied gas
// ---------------------------------------------------------------------------

/// Hard-sphere mean free path `lambda = k_B T / (sqrt(2) pi d^2 p)` in m.
///
/// `temperature` in K, `collision_diameter` in m, `pressure` in Pa;
/// `k_b` is Boltzmann's constant in J/K.
///
/// Terms: PH-05-087
pub fn mean_free_path(
    k_b: f64,
    temperature: f64,
    pressure: f64,
    collision_diameter: f64,
) -> Result<f64, JetsPlumesError> {
    let kb = positive(k_b, "Boltzmann constant")?;
    let t = positive(temperature, "temperature")?;
    let p = positive(pressure, "pressure")?;
    let d = positive(collision_diameter, "collision diameter")?;
    Ok(kb * t / (2.0_f64.sqrt() * PI * d * d * p))
}

/// Mean thermal speed `c_bar = sqrt(8 k_B T / (pi m))` in m/s.
///
/// Terms: PH-05-087
pub fn mean_thermal_speed(
    k_b: f64,
    temperature: f64,
    molecular_mass: f64,
) -> Result<f64, JetsPlumesError> {
    let kb = positive(k_b, "Boltzmann constant")?;
    let t = positive(temperature, "temperature")?;
    let m = positive(molecular_mass, "molecular mass")?;
    Ok((8.0 * kb * t / (PI * m)).sqrt())
}

/// Knudsen number `Kn = lambda / L`.
///
/// Terms: PH-05-087
pub fn knudsen_number(mean_free_path: f64, length: f64) -> Result<f64, JetsPlumesError> {
    Ok(
        non_negative(mean_free_path, "mean free path")?
            / positive(length, "characteristic length")?,
    )
}

/// Flow-regime label by Knudsen number (card boundaries 0.01, 0.1, 10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RarefactionRegime {
    /// Continuum (`Kn < 0.01`).
    Continuum,
    /// Slip flow (`0.01 <= Kn < 0.1`).
    Slip,
    /// Transition flow (`0.1 <= Kn < 10`).
    Transition,
    /// Free-molecular flow (`Kn >= 10`).
    FreeMolecular,
}

impl RarefactionRegime {
    /// Numeric code 0..=3 for compact checks.
    pub fn code(self) -> f64 {
        match self {
            Self::Continuum => 0.0,
            Self::Slip => 1.0,
            Self::Transition => 2.0,
            Self::FreeMolecular => 3.0,
        }
    }
}

/// Classifies a Knudsen number into the four textbook regimes.
///
/// Terms: PH-05-087
pub fn rarefaction_regime(kn: f64) -> Result<RarefactionRegime, JetsPlumesError> {
    let k = non_negative(kn, "Knudsen number")?;
    if k < 0.01 {
        Ok(RarefactionRegime::Continuum)
    } else if k < 0.1 {
        Ok(RarefactionRegime::Slip)
    } else if k < 10.0 {
        Ok(RarefactionRegime::Transition)
    } else {
        Ok(RarefactionRegime::FreeMolecular)
    }
}

/// Maxwell slip velocity `u_s = ((2 - sigma_v)/sigma_v) lambda du/dn` in m/s.
///
/// `slip_scale` is the counterfactual multiplier on the slip coefficient.
///
/// Terms: PH-05-087
pub fn maxwell_slip(
    mean_free_path: f64,
    velocity_gradient: f64,
    accommodation: f64,
    slip_scale: f64,
) -> Result<f64, JetsPlumesError> {
    let lambda = non_negative(mean_free_path, "mean free path")?;
    if !velocity_gradient.is_finite() {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "velocity gradient",
            reason: "must be finite",
        });
    }
    if !(accommodation.is_finite() && accommodation > 0.0 && accommodation <= 1.0) {
        return Err(JetsPlumesError::OutOfRange {
            quantity: "momentum accommodation coefficient",
            range: "0 < sigma_v <= 1",
        });
    }
    let scale = non_negative(slip_scale, "slip scale")?;
    Ok(scale * ((2.0 - accommodation) / accommodation) * lambda * velocity_gradient)
}

/// Cunningham correction `C = 1 + Kn_p (1.257 + 0.4 exp(-1.1 / Kn_p))`
/// for particle Knudsen number `Kn_p = 2 lambda / d_p`.
///
/// Terms: PH-05-087
pub fn cunningham_correction(kn_particle: f64) -> Result<f64, JetsPlumesError> {
    let kn = non_negative(kn_particle, "particle Knudsen number")?;
    if kn == 0.0 {
        return Ok(1.0);
    }
    Ok(1.0 + kn * (1.257 + 0.4 * (-1.1 / kn).exp()))
}

/// Particle Knudsen number for a sphere of radius `a`.
///
/// Terms: PH-05-087
pub fn particle_knudsen(mean_free_path: f64, particle_radius: f64) -> Result<f64, JetsPlumesError> {
    Ok(non_negative(mean_free_path, "mean free path")?
        / positive(particle_radius, "particle radius")?)
}

/// Epstein drag force `F = delta (4 pi / 3) a^2 rho c_bar v` in N.
///
/// `drag_scale` is the counterfactual multiplier on the force.
///
/// Terms: PH-05-087
pub fn epstein_drag(
    delta: f64,
    particle_radius: f64,
    gas_density: f64,
    mean_thermal_speed: f64,
    relative_speed: f64,
    drag_scale: f64,
) -> Result<f64, JetsPlumesError> {
    let d = positive(delta, "Epstein coefficient")?;
    let a = positive(particle_radius, "particle radius")?;
    let rho = positive(gas_density, "gas density")?;
    let cbar = non_negative(mean_thermal_speed, "mean thermal speed")?;
    let v = non_negative(relative_speed, "relative speed")?;
    let scale = non_negative(drag_scale, "drag scale")?;
    Ok(scale * d * (4.0 * PI / 3.0) * a * a * rho * cbar * v)
}

// ---------------------------------------------------------------------------
// PH-05-031 forced convection
// ---------------------------------------------------------------------------

/// Dittus--Boelter fully developed turbulent pipe Nusselt number:
/// `Nu = 0.023 Re^0.8 Pr^n`, `n = 0.4` for heating and `0.3` for cooling.
///
/// Valid for `Re >= 1e4`, `0.6 <= Pr <= 160`; other inputs are rejected.
///
/// Terms: PH-05-031
pub fn dittus_boelter_nusselt(
    reynolds: f64,
    prandtl: f64,
    heating: bool,
) -> Result<f64, JetsPlumesError> {
    let re = positive(reynolds, "Reynolds number")?;
    let pr = positive(prandtl, "Prandtl number")?;
    if re < 1.0e4 || !(0.6..=160.0).contains(&pr) {
        return Err(JetsPlumesError::OutOfRange {
            quantity: "Dittus-Boelter correlation",
            range: "Re >= 1e4 and 0.6 <= Pr <= 160",
        });
    }
    let n = if heating { 0.4 } else { 0.3 };
    Ok(0.023 * re.powf(0.8) * pr.powf(n))
}

/// Churchill--Bernstein (1977) cross-flow cylinder Nusselt number.
///
/// `Nu_D = 0.3 + 0.62 Re^(1/2) Pr^(1/3) / (1 + (0.4/Pr)^(2/3))^(1/4)
///          * (1 + (Re/282000)^(5/8))^(4/5)`.
///
/// Terms: PH-05-031
pub fn churchill_bernstein_nusselt(reynolds: f64, prandtl: f64) -> Result<f64, JetsPlumesError> {
    let re = non_negative(reynolds, "Reynolds number")?;
    let pr = positive(prandtl, "Prandtl number")?;
    let denom = (1.0 + (0.4 / pr).powf(2.0 / 3.0)).powf(0.25);
    let base = 0.62 * re.sqrt() * pr.cbrt() / denom;
    let correction = (1.0 + (re / 282_000.0).powf(5.0 / 8.0)).powf(0.8);
    Ok(0.3 + base * correction)
}

/// Convective heat-transfer coefficient `h = Nu k / L` in W m^-2 K^-1.
///
/// Terms: PH-05-031
pub fn heat_transfer_coefficient(
    nusselt: f64,
    conductivity: f64,
    length: f64,
    h_scale: f64,
) -> Result<f64, JetsPlumesError> {
    let nu = positive(nusselt, "Nusselt number")?;
    let k = positive(conductivity, "thermal conductivity")?;
    let l = positive(length, "characteristic length")?;
    let scale = positive(h_scale, "heat-transfer scale")?;
    Ok(scale * nu * k / l)
}

/// Newton cooling heat flux `q = h (T_s - T_inf)` in W/m^2.
///
/// Terms: PH-05-031
pub fn newton_cooling_flux(
    h: f64,
    surface_temperature: f64,
    fluid_temperature: f64,
) -> Result<f64, JetsPlumesError> {
    let hh = non_negative(h, "heat-transfer coefficient")?;
    if !surface_temperature.is_finite() || !fluid_temperature.is_finite() {
        return Err(JetsPlumesError::InvalidInput {
            quantity: "temperature",
            reason: "must be finite",
        });
    }
    Ok(hh * (surface_temperature - fluid_temperature))
}

// ---------------------------------------------------------------------------
// PH-05-088 jet and vortex sound
// ---------------------------------------------------------------------------

/// Vortex-shedding frequency `f = St U / D` in Hz.
///
/// Terms: PH-05-088
pub fn strouhal_frequency(
    strouhal: f64,
    speed: f64,
    diameter: f64,
) -> Result<f64, JetsPlumesError> {
    Ok(
        positive(strouhal, "Strouhal number")? * positive(speed, "speed")?
            / positive(diameter, "diameter")?,
    )
}

/// Quadrupole (Lighthill) acoustic power per unit dimensionless coefficient:
/// `W / K = rho_0 U^8 D^2 / c_0^5` in W.
///
/// Terms: PH-05-088
pub fn lighthill_power_per_k(
    density: f64,
    speed: f64,
    diameter: f64,
    sound_speed: f64,
) -> Result<f64, JetsPlumesError> {
    let rho = positive(density, "ambient density")?;
    let u = positive(speed, "speed")?;
    let d = positive(diameter, "diameter")?;
    let c = positive(sound_speed, "sound speed")?;
    Ok(rho * u.powi(8) * d * d / c.powi(5))
}

/// Dipole (Curle) acoustic power per unit dimensionless coefficient:
/// `W / K = rho_0 U^6 D^2 / c_0^3` in W.
///
/// Terms: PH-05-088
pub fn curle_power_per_k(
    density: f64,
    speed: f64,
    diameter: f64,
    sound_speed: f64,
) -> Result<f64, JetsPlumesError> {
    let rho = positive(density, "ambient density")?;
    let u = positive(speed, "speed")?;
    let d = positive(diameter, "diameter")?;
    let c = positive(sound_speed, "sound speed")?;
    Ok(rho * u.powi(6) * d * d / c.powi(3))
}

/// Ratio of dipole to quadrupole acoustic power `c_0^2 / U^2 = M^-2`.
///
/// Terms: PH-05-088
pub fn dipole_to_quadrupole_ratio(sound_speed: f64, speed: f64) -> Result<f64, JetsPlumesError> {
    let c = positive(sound_speed, "sound speed")?;
    let u = positive(speed, "speed")?;
    Ok(c * c / (u * u))
}

// The NonFinite variant is declared with the error enum above.
