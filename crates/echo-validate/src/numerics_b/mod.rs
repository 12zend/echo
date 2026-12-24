//! Numerical analysis: model error, uncertainty, coupling, stiffness, contacts, AMR and turbulence.
//!
//! Terms: PH-30-017, PH-30-018, PH-30-019, PH-30-020, PH-30-021, PH-30-022,
//! PH-30-023, PH-30-024, PH-30-025, PH-30-026, PH-30-027, PH-30-028

#![allow(clippy::needless_range_loop)] // grid kernels with many physical inputs

use core::f64::consts::{PI, TAU};
use core::fmt;

use echo_core::frames::FrameTree;
use echo_core::math::{Quat, RigidTransform, Vec3};
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Force, Length, Mass, Time, Velocity};

/// Error of a numerics_b model.
#[derive(Debug, Clone, PartialEq)]
pub struct NumericsError(pub String);

impl NumericsError {
    /// Creates an error with a message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for NumericsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NumericsError {}

/// Largest initial angle (rad) at which the small-angle pendulum model is declared valid.
///
/// Terms: PH-30-017
pub const SMALL_ANGLE_LIMIT_RAD: f64 = 0.3;

/// Small-angle pendulum period (s): 2 pi sqrt(l/g).
///
/// Terms: PH-30-017
pub fn small_angle_period(length: Length, gravity: Acceleration) -> Result<Time, NumericsError> {
    let l = length.value();
    let g = gravity.value();
    if !(l.is_finite() && l > 0.0 && g.is_finite() && g > 0.0) {
        return Err(NumericsError::new("length and gravity must be positive"));
    }
    Ok(Time::new(TAU * (l / g).sqrt()))
}

/// Exact pendulum period (s) from the complete elliptic integral, evaluated by the AGM:
/// T = 2 pi sqrt(l/g) / agm(1, cos(theta0 / 2)).
///
/// Terms: PH-30-017
pub fn exact_pendulum_period(
    length: Length,
    gravity: Acceleration,
    amplitude_rad: f64,
) -> Result<Time, NumericsError> {
    let small = small_angle_period(length, gravity)?;
    if !(amplitude_rad.is_finite() && amplitude_rad.abs() < PI) {
        return Err(NumericsError::new("amplitude must be in (-pi, pi)"));
    }
    let (mut a, mut b) = (1.0_f64, (0.5 * amplitude_rad).cos());
    for _ in 0..20 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        if (next_a - next_b).abs() <= 1e-16 * next_a {
            a = next_a;
            break;
        }
        a = next_a;
        b = next_b;
    }
    let agm = 0.5 * (a + b);
    Ok(Time::new(small.value() / agm))
}

/// True when the small-angle model is inside its declared validity range.
///
/// Terms: PH-30-017
pub fn small_angle_applicable(amplitude_rad: f64) -> bool {
    amplitude_rad.abs() <= SMALL_ANGLE_LIMIT_RAD
}

/// Standard normal sample from a counter-based generator (Box-Muller).
///
/// Terms: PH-30-018, PH-30-033
pub fn normal_sample(rng: &Rng, pixel: u32, sample_index: u32, dimension: u32) -> f64 {
    let u1 = (1.0 - rng.uniform_f64(pixel, sample_index, dimension)).max(f64::MIN_POSITIVE);
    let u2 = rng.uniform_f64(pixel, sample_index, dimension + 1);
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

/// Linearized measurement of a rectangle area around `(mean_width, mean_height)`.
///
/// Terms: PH-30-018
pub fn linear_rectangle_area(
    mean_width_m: f64,
    mean_height_m: f64,
    delta_width_m: f64,
    delta_height_m: f64,
) -> f64 {
    mean_width_m * mean_height_m + mean_height_m * delta_width_m + mean_width_m * delta_height_m
}

/// First-order variance of the linearized rectangle area for independent inputs.
///
/// Terms: PH-30-018
pub fn linear_area_variance(
    mean_width_m: f64,
    mean_height_m: f64,
    sigma_width_m: f64,
    sigma_height_m: f64,
) -> f64 {
    (mean_height_m * sigma_width_m).powi(2) + (mean_width_m * sigma_height_m).powi(2)
}

/// Monte Carlo mean and unbiased sample variance of the linearized rectangle area.
///
/// Terms: PH-30-018
pub fn monte_carlo_area(
    mean_width_m: f64,
    mean_height_m: f64,
    sigma_width_m: f64,
    sigma_height_m: f64,
    samples: usize,
    seed: u64,
) -> Result<(f64, f64, Vec<f64>), NumericsError> {
    if samples < 2 {
        return Err(NumericsError::new("need at least 2 samples"));
    }
    let rng = Rng::new(seed, 7);
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut trace = Vec::with_capacity(samples.min(256));
    for i in 0..samples as u32 {
        let dw = sigma_width_m * normal_sample(&rng, 1, i, 0);
        let dh = sigma_height_m * normal_sample(&rng, 1, i, 2);
        let y = linear_rectangle_area(mean_width_m, mean_height_m, dw, dh);
        let n = f64::from(i + 1);
        let delta = y - mean;
        mean += delta / n;
        m2 += delta * (y - mean);
        if trace.len() < 256 {
            trace.push(y);
        }
    }
    let variance = m2 / (samples as f64 - 1.0);
    Ok((mean, variance, trace))
}

/// Matrix-vector product for a 2-vector.
fn mat2_vec(a: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [
        a[0][0] * v[0] + a[0][1] * v[1],
        a[1][0] * v[0] + a[1][1] * v[1],
    ]
}

/// Exact exponential `exp(M t)` of a real 2x2 matrix `M` via the Cayley-Hamilton form.
///
/// Terms: PH-30-019
pub fn expm_2x2(m: [[f64; 2]; 2], t: f64) -> [[f64; 2]; 2] {
    let tr = m[0][0] + m[1][1];
    let mean = 0.5 * tr;
    let half_diff = 0.5 * (m[0][0] - m[1][1]);
    let delta = half_diff * half_diff + m[0][1] * m[1][0];
    let n = [[m[0][0] - mean, m[0][1]], [m[1][0], m[1][1] - mean]];
    let e = (mean * t).exp();
    if delta > 1e-30 {
        let mu = delta.sqrt();
        let c = (mu * t).cosh();
        let s = (mu * t).sinh() / mu;
        [
            [e * (c + s * n[0][0]), e * s * n[0][1]],
            [e * s * n[1][0], e * (c + s * n[1][1])],
        ]
    } else if delta < -1e-30 {
        let mu = (-delta).sqrt();
        let c = (mu * t).cos();
        let s = (mu * t).sin() / mu;
        [
            [e * (c + s * n[0][0]), e * s * n[0][1]],
            [e * s * n[1][0], e * (c + s * n[1][1])],
        ]
    } else {
        [
            [e * (1.0 + t * n[0][0]), e * t * n[0][1]],
            [e * t * n[1][0], e * (1.0 + t * n[1][1])],
        ]
    }
}

/// Exact flow of the diagonal decay process diag(-a, -b) over `h`.
///
/// Terms: PH-30-019
pub fn diagonal_flow(a: f64, b: f64, h: f64) -> [[f64; 2]; 2] {
    [[(-a * h).exp(), 0.0], [0.0, (-b * h).exp()]]
}

/// Exact flow of the mass-conserving exchange process [[-k, k], [k, -k]] over `h`.
///
/// Terms: PH-30-019
pub fn exchange_flow(k: f64, h: f64) -> [[f64; 2]; 2] {
    let e = (-2.0 * k * h).exp();
    [
        [0.5 * (1.0 + e), 0.5 * (1.0 - e)],
        [0.5 * (1.0 - e), 0.5 * (1.0 + e)],
    ]
}

/// One Strang-split step of the coupled two-variable problem: A(h/2) B(h) A(h/2).
///
/// Terms: PH-30-019
pub fn strang_coupled_step(y: [f64; 2], a: f64, b: f64, k: f64, h: f64) -> [f64; 2] {
    let half = diagonal_flow(a, b, 0.5 * h);
    let exchange = exchange_flow(k, h);
    let y1 = mat2_vec(half, y);
    let y2 = mat2_vec(exchange, y1);
    mat2_vec(half, y2)
}

/// Exact coupled solution over `steps` Strang steps of size `h` from `y0`.
///
/// Terms: PH-30-019
pub fn strang_coupled_solution(
    y0: [f64; 2],
    a: f64,
    b: f64,
    k: f64,
    h: f64,
    steps: usize,
) -> [f64; 2] {
    let mut y = y0;
    for _ in 0..steps {
        y = strang_coupled_step(y, a, b, k, h);
    }
    y
}

/// Exact solution of the coupled system dy/dt = (A + B) y at time `t`.
///
/// Terms: PH-30-019
pub fn exact_coupled_solution(y0: [f64; 2], a: f64, b: f64, k: f64, t: f64) -> [f64; 2] {
    let m = [[-a - k, k], [k, -b - k]];
    mat2_vec(expm_2x2(m, t), y0)
}

/// Whether two coupled species conserve their sum when there is no decay.
///
/// Terms: PH-30-019
pub fn coupled_sum_drift(k: f64, h: f64, steps: usize) -> f64 {
    let y = strang_coupled_solution([1.0, 0.0], 0.0, 0.0, k, h, steps);
    ((y[0] + y[1]) - 1.0).abs()
}

/// One particle of a micro-scale description.
///
/// Terms: PH-30-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle {
    /// Particle mass (kg).
    pub mass: Mass,
    /// Position (m).
    pub position_m: Vec3<f64>,
    /// Velocity (m/s).
    pub velocity_m_s: Vec3<f64>,
}

/// Coarse-grained cell of a micro-to-macro mapping.
///
/// Terms: PH-30-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacroCell {
    /// Total mass in the cell (kg).
    pub mass: Mass,
    /// Total momentum in the cell (kg m/s).
    pub momentum: Vec3<f64>,
    /// Cell volume (m^3).
    pub volume_m3: f64,
}

impl MacroCell {
    /// Mean density (kg/m^3).
    ///
    /// Terms: PH-30-020
    pub fn density_kg_m3(&self) -> f64 {
        if self.volume_m3 > 0.0 {
            self.mass.value() / self.volume_m3
        } else {
            f64::NAN
        }
    }
    /// Mean velocity (m/s).
    ///
    /// Terms: PH-30-020
    pub fn mean_velocity_m_s(&self) -> Vec3<f64> {
        let m = self.mass.value();
        if m > 0.0 {
            self.momentum * (1.0 / m)
        } else {
            Vec3::zero()
        }
    }
}

/// Builds a uniform `cells_per_side^3` lattice of particles in a cubic box.
///
/// Terms: PH-30-020
pub fn uniform_lattice(
    cells_per_side: usize,
    length: Length,
    mass: Mass,
) -> Result<Vec<Particle>, NumericsError> {
    let n = length.value();
    if cells_per_side == 0 || !(n.is_finite() && n > 0.0) {
        return Err(NumericsError::new(
            "cells_per_side and length must be positive",
        ));
    }
    let dx = n / cells_per_side as f64;
    let mut out = Vec::with_capacity(cells_per_side.pow(3));
    for k in 0..cells_per_side {
        for j in 0..cells_per_side {
            for i in 0..cells_per_side {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dx;
                let z = (k as f64 + 0.5) * dx;
                out.push(Particle {
                    mass,
                    position_m: Vec3::new(x, y, z),
                    velocity_m_s: Vec3::new(0.1 * x, -0.2 * y, 0.05 * z),
                });
            }
        }
    }
    Ok(out)
}

/// Coarse-grains particles into `cells_per_side^3` uniform cubic cells, conserving mass and
/// momentum by summing into each cell.
///
/// Terms: PH-30-020
pub fn coarse_grain_particles(
    particles: &[Particle],
    cells_per_side: usize,
    length: Length,
) -> Result<Vec<MacroCell>, NumericsError> {
    let l = length.value();
    if cells_per_side == 0 || !(l.is_finite() && l > 0.0) {
        return Err(NumericsError::new("bad coarse-graining domain"));
    }
    let h = l / cells_per_side as f64;
    let cell_volume = h * h * h;
    let mut cells = vec![
        MacroCell {
            mass: Mass::new(0.0),
            momentum: Vec3::zero(),
            volume_m3: cell_volume,
        };
        cells_per_side.pow(3)
    ];
    for p in particles {
        let idx = |v: f64| -> Result<usize, NumericsError> {
            if !(v.is_finite() && v >= 0.0 && v < l) {
                return Err(NumericsError::new("particle outside the domain"));
            }
            let i = (v / h).floor() as usize;
            Ok(i.min(cells_per_side - 1))
        };
        let ix = idx(p.position_m.x)?;
        let iy = idx(p.position_m.y)?;
        let iz = idx(p.position_m.z)?;
        let cell = &mut cells[(iz * cells_per_side + iy) * cells_per_side + ix];
        cell.mass = Mass::new(cell.mass.value() + p.mass.value());
        cell.momentum = cell.momentum + p.velocity_m_s * p.mass.value();
    }
    Ok(cells)
}

/// Round-trip error (m) of a point transformed micro -> macro -> micro through hierarchical
/// frames using f64.
///
/// Terms: PH-30-020
pub fn hierarchical_roundtrip_error(offset: Length) -> Result<f64, NumericsError> {
    let o = offset.value();
    if !(o.is_finite() && o > 0.0) {
        return Err(NumericsError::new("offset must be positive"));
    }
    let mut tree = FrameTree::new("root");
    let macro_frame = tree.add_frame(
        "macro",
        tree.root(),
        RigidTransform::new(Quat::identity(), Vec3::new(0.0, 0.0, 0.0)),
    );
    let micro_frame = tree.add_frame(
        "micro",
        macro_frame,
        RigidTransform::new(Quat::identity(), Vec3::new(o, 0.0, 0.0)),
    );
    let p = Vec3::new(0.001, -0.002, 0.003);
    let to_macro = tree.relative(micro_frame, macro_frame).apply_point(p);
    let back = tree
        .relative(macro_frame, micro_frame)
        .apply_point(to_macro);
    Ok((back - p).norm())
}

/// Backward Euler for the scalar linear test problem y' = lambda y.
///
/// Terms: PH-30-021
pub fn backward_euler_decay(
    lambda_per_s: f64,
    y0: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<f64>, NumericsError> {
    let h = dt.value();
    if !(lambda_per_s.is_finite() && h.is_finite() && h > 0.0) {
        return Err(NumericsError::new("bad decay parameters"));
    }
    let factor = 1.0 / (1.0 - lambda_per_s * h);
    let mut out = Vec::with_capacity(steps + 1);
    let mut y = y0;
    out.push(y);
    for _ in 0..steps {
        y *= factor;
        out.push(y);
    }
    Ok(out)
}

/// Explicit Euler for the scalar linear test problem y' = lambda y.
///
/// Terms: PH-30-021
pub fn explicit_euler_decay(
    lambda_per_s: f64,
    y0: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<f64>, NumericsError> {
    let h = dt.value();
    if !(lambda_per_s.is_finite() && h.is_finite() && h > 0.0) {
        return Err(NumericsError::new("bad decay parameters"));
    }
    let factor = 1.0 + lambda_per_s * h;
    let mut out = Vec::with_capacity(steps + 1);
    let mut y = y0;
    out.push(y);
    for _ in 0..steps {
        y *= factor;
        out.push(y);
    }
    Ok(out)
}

/// Stiffness ratio max |Re lambda| / min |Re lambda| of real eigenvalue parts.
///
/// Terms: PH-30-021
pub fn stiffness_ratio(eigenvalues: &[f64]) -> Result<f64, NumericsError> {
    if eigenvalues.is_empty() {
        return Err(NumericsError::new("need at least one eigenvalue"));
    }
    let mags: Vec<f64> = eigenvalues.iter().map(|v| v.abs()).collect();
    if mags.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return Err(NumericsError::new(
            "eigenvalues must be finite and non-zero",
        ));
    }
    let max = mags.iter().copied().fold(0.0_f64, f64::max);
    let min = mags.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(max / min)
}

/// CFL-limited time step: dt_max = C_max dx / |u|.
///
/// Terms: PH-30-022
pub fn cfl_max_dt(speed: Velocity, dx: Length, c_max: f64) -> Result<Time, NumericsError> {
    let u = speed.value().abs();
    let h = dx.value();
    if !(u.is_finite() && u > 0.0 && h.is_finite() && h > 0.0 && c_max > 0.0) {
        return Err(NumericsError::new("speed, dx and c_max must be positive"));
    }
    Ok(Time::new(c_max * h / u))
}

/// Amplitude of one Fourier mode after each step of first-order upwind advection at Courant
/// number `courant` on a periodic grid.
///
/// Terms: PH-30-022
pub fn advect_sine_amplitude_steps(
    courant: f64,
    mode: usize,
    grid_points: usize,
    steps: usize,
) -> Result<Vec<f64>, NumericsError> {
    if !(courant.is_finite() && courant > 0.0) {
        return Err(NumericsError::new("courant must be positive"));
    }
    if grid_points < 8 || grid_points % 2 != 0 {
        return Err(NumericsError::new("grid_points must be even and >= 8"));
    }
    if mode == 0 || mode >= grid_points / 2 {
        return Err(NumericsError::new("mode must be in 1..grid_points/2"));
    }
    let theta = TAU * mode as f64 / grid_points as f64;
    let mut u: Vec<f64> = (0..grid_points).map(|j| (theta * j as f64).sin()).collect();
    let amplitude = |field: &[f64]| -> f64 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &v) in field.iter().enumerate() {
            let a = theta * j as f64;
            re += v * a.cos();
            im -= v * a.sin();
        }
        2.0 * (re * re + im * im).sqrt() / grid_points as f64
    };
    let mut out = Vec::with_capacity(steps + 1);
    out.push(amplitude(&u));
    for _ in 0..steps {
        let mut next = vec![0.0; grid_points];
        for j in 0..grid_points {
            let jm = (j + grid_points - 1) % grid_points;
            next[j] = u[j] - courant * (u[j] - u[jm]);
        }
        u = next;
        out.push(amplitude(&u));
    }
    Ok(out)
}

/// Finds by bisection the Courant number where 100-step first-order upwind growth crosses one.
///
/// Terms: PH-30-022
pub fn critical_courant(
    mode: usize,
    grid_points: usize,
    steps: usize,
) -> Result<f64, NumericsError> {
    let grows = |c: f64| -> Result<bool, NumericsError> {
        let series = advect_sine_amplitude_steps(c, mode, grid_points, steps)?;
        let first = series[0];
        let last = series[series.len() - 1];
        Ok(last > first * (1.0 + 1e-12))
    };
    let mut lo = 0.5;
    let mut hi = 1.5;
    if grows(lo)? || !grows(hi)? {
        return Err(NumericsError::new("growth bracket not found"));
    }
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if grows(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Störmer-Verlet trajectory of the harmonic oscillator x'' = -omega^2 x.
///
/// Terms: PH-30-023
pub fn verlet_oscillator(
    omega_rad_s: f64,
    x0_m: f64,
    dt: Time,
    steps: usize,
) -> Result<(Vec<f64>, Vec<f64>), NumericsError> {
    if !(omega_rad_s.is_finite() && omega_rad_s > 0.0) {
        return Err(NumericsError::new("omega must be positive"));
    }
    let h = dt.value();
    if !(h.is_finite() && h > 0.0) {
        return Err(NumericsError::new("dt must be positive"));
    }
    let (mut x, mut v) = (x0_m, 0.0);
    let mut xs = Vec::with_capacity(steps + 1);
    let mut vs = Vec::with_capacity(steps + 1);
    xs.push(x);
    vs.push(v);
    for _ in 0..steps {
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
        x += h * v;
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
        xs.push(x);
        vs.push(v);
    }
    Ok((xs, vs))
}

/// Maximum position error (m) after forward steps, momentum reversal, and the same steps
/// backwards.
///
/// Terms: PH-30-023
pub fn verlet_reversal_error(
    omega_rad_s: f64,
    x0_m: f64,
    dt: Time,
    steps: usize,
) -> Result<f64, NumericsError> {
    let (mut x, mut v) = (x0_m, 0.0);
    let h = dt.value();
    for _ in 0..steps {
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
        x += h * v;
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
    }
    v = -v;
    for _ in 0..steps {
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
        x += h * v;
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
    }
    Ok(((x - x0_m).powi(2) + (v / omega_rad_s).powi(2)).sqrt())
}

/// Result of a conservative finite-volume advection on a periodic grid.
///
/// Terms: PH-30-024
#[derive(Debug, Clone, PartialEq)]
pub struct FvRun {
    /// Cell width (m).
    pub dx: Length,
    /// Time step (s).
    pub dt: Time,
    /// Initial cell averages.
    pub initial: Vec<f64>,
    /// Final cell averages.
    pub final_profile: Vec<f64>,
    /// Largest flux-divergence imbalance over the run (dimensionless per cell sum).
    pub flux_imbalance: f64,
}

/// Advects a periodic Gaussian with the first-order upwind finite-volume flux form.
///
/// Terms: PH-30-024
pub fn advect_gaussian_fv(
    speed: Velocity,
    length: Length,
    cells: usize,
    duration: Time,
    courant: f64,
    sigma: Length,
) -> Result<FvRun, NumericsError> {
    let u = speed.value();
    let l = length.value();
    let t_end = duration.value();
    let s = sigma.value();
    if !(u.is_finite() && u > 0.0 && l.is_finite() && l > 0.0 && t_end > 0.0 && s > 0.0) {
        return Err(NumericsError::new("bad advection parameters"));
    }
    if cells < 8 || !(courant > 0.0 && courant <= 1.0) {
        return Err(NumericsError::new("need cells >= 8 and courant in (0, 1]"));
    }
    let dx = l / cells as f64;
    let dt = courant * dx / u;
    let steps = (t_end / dt).ceil() as usize;
    let center = 0.3 * l;
    let gaussian = |x: f64| -> f64 {
        let mut sum = 0.0;
        for m in -2..=2 {
            let d = x - center + f64::from(m) * l;
            sum += (-(d * d) / (2.0 * s * s)).exp();
        }
        sum
    };
    let initial: Vec<f64> = (0..cells)
        .map(|i| gaussian((i as f64 + 0.5) * dx))
        .collect();
    let mut u_cells = initial.clone();
    let mut flux_imbalance = 0.0_f64;
    for _ in 0..steps {
        let mut flux = vec![0.0; cells];
        // Upwind face value for u > 0: the cell on the left of the face.
        for i in 0..cells {
            flux[i] = u * u_cells[i];
        }
        let mut div_sum = 0.0;
        let mut next = vec![0.0; cells];
        for i in 0..cells {
            let im = (i + cells - 1) % cells;
            let diff = flux[i] - flux[im];
            div_sum += diff;
            next[i] = u_cells[i] - dt / dx * diff;
        }
        flux_imbalance = flux_imbalance.max(div_sum.abs());
        u_cells = next;
    }
    Ok(FvRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        initial,
        final_profile: u_cells,
        flux_imbalance,
    })
}

/// Exact periodic translated Gaussian at cell centre `x` after time `t`.
///
/// Terms: PH-30-024
pub fn translated_gaussian(
    x_m: f64,
    length: Length,
    speed: Velocity,
    time_s: f64,
    sigma: Length,
) -> f64 {
    let l = length.value();
    let s = sigma.value();
    let center = 0.3 * l + speed.value() * time_s;
    let mut sum = 0.0;
    for m in -2..=2 {
        let d = x_m - center + f64::from(m) * l;
        sum += (-(d * d) / (2.0 * s * s)).exp();
    }
    sum
}

/// Sphere for collision detection.
///
/// Terms: PH-30-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere {
    /// Centre (m).
    pub center: Vec3<f64>,
    /// Radius (m).
    pub radius: f64,
}

impl Sphere {
    /// Penetration depth (m): positive when overlapping, zero when just touching, negative gap.
    ///
    /// Terms: PH-30-025
    pub fn penetration(&self, other: &Sphere) -> f64 {
        let d = (self.center - other.center).norm();
        self.radius + other.radius - d
    }
}

/// Axis-aligned bounding box.
///
/// Terms: PH-30-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    /// Minimum corner (m).
    pub min: Vec3<f64>,
    /// Maximum corner (m).
    pub max: Vec3<f64>,
}

impl Aabb {
    /// Inclusive overlap: boxes that only touch on a boundary count as overlapping.
    ///
    /// Terms: PH-30-025
    pub fn overlaps_inclusive(&self, other: &Aabb) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Strict overlap: boundary-touching boxes do not count.
    ///
    /// Terms: PH-30-025
    pub fn overlaps_strict(&self, other: &Aabb) -> bool {
        self.min.x < other.max.x
            && self.max.x > other.min.x
            && self.min.y < other.max.y
            && self.max.y > other.min.y
            && self.min.z < other.max.z
            && self.max.z > other.min.z
    }
}

/// All overlapping AABB pairs by brute force, sorted.
///
/// Terms: PH-30-025
pub fn brute_force_pairs(boxes: &[Aabb]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for i in 0..boxes.len() {
        for j in i + 1..boxes.len() {
            if boxes[i].overlaps_inclusive(&boxes[j]) {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// All overlapping AABB pairs by sweep-and-prune along x, sorted.
///
/// Terms: PH-30-025
pub fn sweep_and_prune_pairs(boxes: &[Aabb]) -> Vec<(usize, usize)> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| {
        boxes[a]
            .min
            .x
            .partial_cmp(&boxes[b].min.x)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut active: Vec<usize> = Vec::new();
    let mut pairs = Vec::new();
    for &i in &order {
        active.retain(|&j| boxes[j].max.x >= boxes[i].min.x);
        for &j in &active {
            if boxes[j].overlaps_inclusive(&boxes[i]) {
                pairs.push((j.min(i), j.max(i)));
            }
        }
        active.push(i);
    }
    pairs.sort_unstable();
    pairs
}

/// Result of a single normal contact solve with projected Gauss-Seidel iterations.
///
/// Terms: PH-30-026
#[derive(Debug, Clone, PartialEq)]
pub struct ContactSolve {
    /// Normal contact force (N).
    pub normal_force: Force,
    /// Iteration residuals (dimensionless velocity mismatch), after each iteration.
    pub residuals: Vec<f64>,
}

/// Solves a resting normal contact under gravity with projected Gauss-Seidel iterations.
///
/// Terms: PH-30-026
pub fn solve_resting_contact(
    mass: Mass,
    gravity: Acceleration,
    dt: Time,
    iterations: usize,
) -> Result<ContactSolve, NumericsError> {
    let m = mass.value();
    let g = gravity.value();
    let h = dt.value();
    if !(m > 0.0 && g > 0.0 && h > 0.0 && iterations > 0) {
        return Err(NumericsError::new("bad contact parameters"));
    }
    let v0 = -g * h;
    let omega = 0.5;
    let mut lambda = 0.0_f64;
    let mut residuals = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let residual = v0 + lambda / m;
        lambda = (lambda - omega * m * residual).max(0.0);
        residuals.push((v0 + lambda / m).abs());
    }
    Ok(ContactSolve {
        normal_force: Force::new(lambda / h),
        residuals,
    })
}

/// Tangential speed (m/s) of a block on an incline after `steps` Coulomb-friction steps.
///
/// Terms: PH-30-026
pub fn incline_speed(
    angle_rad: f64,
    friction: f64,
    gravity: Acceleration,
    dt: Time,
    steps: usize,
) -> f64 {
    let g = gravity.value();
    let h = dt.value();
    let sin = angle_rad.sin();
    let cos = angle_rad.cos();
    let mut v = 0.0_f64;
    for _ in 0..steps {
        let driven = v + g * sin * h;
        let capacity = friction * g * cos * h;
        v = if driven.abs() <= capacity {
            0.0
        } else {
            driven - capacity * driven.signum()
        };
    }
    v
}

/// Critical incline angle (rad) where the block starts to slide; satisfies tan(theta_c) = mu.
///
/// Terms: PH-30-026
pub fn critical_incline_angle(
    friction: f64,
    gravity: Acceleration,
    dt: Time,
    steps: usize,
) -> Result<f64, NumericsError> {
    if !(friction >= 0.0 && friction.is_finite()) {
        return Err(NumericsError::new("friction must be non-negative"));
    }
    let slides =
        |theta: f64| -> bool { incline_speed(theta, friction, gravity, dt, steps) > 1e-12 };
    let mut lo = 0.0_f64;
    let mut hi = 0.5 * PI - 1e-6;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if slides(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Perfectly inelastic collision of two point masses; returns the common final velocity.
///
/// Terms: PH-30-026
pub fn inelastic_collision(
    mass_a: Mass,
    velocity_a: Velocity,
    mass_b: Mass,
    velocity_b: Velocity,
) -> Result<Velocity, NumericsError> {
    let (ma, mb) = (mass_a.value(), mass_b.value());
    if !(ma > 0.0 && mb > 0.0) {
        return Err(NumericsError::new("masses must be positive"));
    }
    Ok(Velocity::new(
        (ma * velocity_a.value() + mb * velocity_b.value()) / (ma + mb),
    ))
}

/// One adaptive-mesh-refinement cell with an interval and a cell value.
///
/// Terms: PH-30-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    /// Left edge (m).
    pub x_left: f64,
    /// Right edge (m).
    pub x_right: f64,
    /// Cell value (cell average).
    pub value: f64,
    /// Refinement level (0 = base grid).
    pub level: u32,
}

/// Builds uniform cells with values sampled at cell centres.
///
/// Terms: PH-30-027
pub fn uniform_cells<F: Fn(f64) -> f64>(
    n: usize,
    length_m: f64,
    f: F,
) -> Result<Vec<Cell>, NumericsError> {
    if n == 0 || !(length_m.is_finite() && length_m > 0.0) {
        return Err(NumericsError::new("n and length must be positive"));
    }
    let dx = length_m / n as f64;
    Ok((0..n)
        .map(|i| {
            let a = i as f64 * dx;
            let b = (i + 1) as f64 * dx;
            Cell {
                x_left: a,
                x_right: b,
                value: f(0.5 * (a + b)),
                level: 0,
            }
        })
        .collect())
}

/// Indicator for a cell based on the jump across it `|u[i+1] - u[i-1]|` (dimensionless).
///
/// Terms: PH-30-027
pub fn cell_indicator(cells: &[Cell], i: usize) -> f64 {
    let n = cells.len();
    if n < 2 {
        return 0.0;
    }
    let left = if i > 0 {
        cells[i - 1].value
    } else {
        cells[i].value
    };
    let right = if i + 1 < n {
        cells[i + 1].value
    } else {
        cells[i].value
    };
    (right - left).abs()
}

/// Refines cells whose indicator exceeds `threshold` by splitting them into two equal children.
///
/// Terms: PH-30-027
pub fn refine_cells(cells: &[Cell], threshold: f64) -> Vec<Cell> {
    let mut out = Vec::with_capacity(cells.len() * 2);
    for (i, cell) in cells.iter().enumerate() {
        if cell_indicator(cells, i) > threshold {
            let mid = 0.5 * (cell.x_left + cell.x_right);
            out.push(Cell {
                x_left: cell.x_left,
                x_right: mid,
                value: cell.value,
                level: cell.level + 1,
            });
            out.push(Cell {
                x_left: mid,
                x_right: cell.x_right,
                value: cell.value,
                level: cell.level + 1,
            });
        } else {
            out.push(*cell);
        }
    }
    out
}

/// Coarsens adjacent pairs of cells at the same level into their average value.
///
/// Terms: PH-30-027
pub fn coarsen_pairs(cells: &[Cell]) -> Vec<Cell> {
    let mut out = Vec::with_capacity(cells.len().div_ceil(2));
    let mut i = 0;
    while i < cells.len() {
        if i + 1 < cells.len() && cells[i + 1].level == cells[i].level && cells[i].level > 0 {
            let a = &cells[i];
            let b = &cells[i + 1];
            let width = b.x_right - a.x_left;
            let value =
                (a.value * (a.x_right - a.x_left) + b.value * (b.x_right - b.x_left)) / width;
            out.push(Cell {
                x_left: a.x_left,
                x_right: b.x_right,
                value,
                level: a.level - 1,
            });
            i += 2;
        } else {
            out.push(cells[i]);
            i += 1;
        }
    }
    out
}

/// Integral of the cell values over the grid (mass-like conserved sum).
///
/// Terms: PH-30-027
pub fn total_integral(cells: &[Cell]) -> f64 {
    cells.iter().map(|c| c.value * (c.x_right - c.x_left)).sum()
}

/// Exact cell average of sin(2 pi x) over `[a, b]`.
///
/// Terms: PH-30-027
pub fn sin_cell_average(a: f64, b: f64) -> f64 {
    let w = b - a;
    if w == 0.0 {
        return 0.0;
    }
    ((TAU * a).cos() - (TAU * b).cos()) / (TAU * w)
}

/// L1 error of the piecewise-constant cell reconstruction against sin(2 pi x) on `[0, 1]`.
///
/// Terms: PH-30-027
pub fn sin_l1_error(cells: &[Cell]) -> f64 {
    cells
        .iter()
        .map(|c| {
            let n = 32usize;
            let dx = (c.x_right - c.x_left) / n as f64;
            let mut local = 0.0;
            for k in 0..n {
                let x = c.x_left + (k as f64 + 0.5) * dx;
                local += (c.value - (TAU * x).sin()).abs() * dx;
            }
            local
        })
        .sum()
}

/// Strain-rate magnitude |S| from a 3x3 velocity gradient matrix (1/s).
///
/// Terms: PH-30-028
pub fn strain_rate_magnitude(gradient_per_s: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let s_ij = 0.5 * (gradient_per_s[i][j] + gradient_per_s[j][i]);
            sum += s_ij * s_ij;
        }
    }
    (2.0 * sum).sqrt()
}

/// Smagorinsky eddy viscosity (m^2/s): nu_t = (C_s Delta)^2 |S|.
///
/// Terms: PH-30-028
pub fn smagorinsky_nu_t(
    c_s: f64,
    filter_width_m: f64,
    gradient_per_s: &[[f64; 3]; 3],
) -> Result<f64, NumericsError> {
    if !(c_s >= 0.0 && filter_width_m > 0.0) {
        return Err(NumericsError::new("bad Smagorinsky parameters"));
    }
    let s = strain_rate_magnitude(gradient_per_s);
    Ok((c_s * filter_width_m).powi(2) * s)
}

/// Fits the inertial-range slope of a synthetic Kolmogorov velocity field averaged over
/// `realizations` random-phase ensembles.
///
/// Terms: PH-30-028
pub fn kolmogorov_slope(seed: u64, n: usize, realizations: usize) -> Result<f64, NumericsError> {
    if n < 32 || n % 2 != 0 || realizations == 0 {
        return Err(NumericsError::new(
            "n must be even >= 32 and realizations > 0",
        ));
    }
    let nf = n as f64;
    let modes = n / 2;
    // cos/sin table for 2*pi*k*j/n, k = 1..modes.
    let mut table_cos = vec![0.0_f64; modes * n];
    let mut table_sin = vec![0.0_f64; modes * n];
    for k in 1..=modes {
        for j in 0..n {
            let angle = TAU * k as f64 * j as f64 / nf;
            table_cos[(k - 1) * n + j] = angle.cos();
            table_sin[(k - 1) * n + j] = angle.sin();
        }
    }
    let k_lo = 4usize;
    let k_hi = (n / 4).max(k_lo + 2);
    let mut power = vec![0.0_f64; modes + 1];
    let rng = Rng::new(seed, 11);
    for r in 0..realizations {
        let mut u = vec![0.0_f64; n];
        for k in 1..modes {
            let amp = (k as f64).powf(-5.0 / 6.0);
            let phi = TAU * rng.uniform_f64(k as u32, r as u32, 0);
            let (sp, cp) = phi.sin_cos();
            for j in 0..n {
                let c = table_cos[(k - 1) * n + j];
                let s = table_sin[(k - 1) * n + j];
                u[j] += amp * (c * cp - s * sp);
            }
        }
        for k in k_lo..=k_hi {
            let mut re = 0.0;
            let mut im = 0.0;
            for j in 0..n {
                let c = table_cos[(k - 1) * n + j];
                let s = table_sin[(k - 1) * n + j];
                re += u[j] * c;
                im -= u[j] * s;
            }
            power[k] += (re * re + im * im) / (nf * nf);
        }
    }
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for k in k_lo..=k_hi {
        let p = power[k] / realizations as f64;
        if p > 0.0 {
            xs.push((k as f64).ln());
            ys.push(p.ln());
        }
    }
    let count = xs.len() as f64;
    if count < 2.0 {
        return Err(NumericsError::new("not enough spectral bins"));
    }
    let mean_x = xs.iter().sum::<f64>() / count;
    let mean_y = ys.iter().sum::<f64>() / count;
    let sxx: f64 = xs.iter().map(|x| (x - mean_x).powi(2)).sum();
    let sxy: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum();
    if sxx == 0.0 {
        return Err(NumericsError::new("degenerate spectral fit"));
    }
    Ok(sxy / sxx)
}
