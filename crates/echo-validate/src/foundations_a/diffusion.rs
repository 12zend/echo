//! Diffusion fields: a Gaussian in one dimension and an isotropic field on a periodic
//! square in two dimensions.
//!
//! Terms: PH-01-008, PH-01-022, PH-01-023

use echo_core::units::{Length, Time};

use super::FoundationsError;

/// Result of a one-dimensional Gaussian diffusing under `u_t = D u_xx`.
///
/// Terms: PH-01-008
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionRun {
    /// Grid spacing (m).
    pub dx: Length,
    /// Time step (s).
    pub dt: Time,
    /// Number of steps taken.
    pub steps: usize,
    /// Time at the final profile (s).
    pub final_time: Time,
    /// Initial profile on the grid (dimensionless amplitude with peak 1).
    pub initial: Vec<f64>,
    /// Final profile on the grid.
    pub final_profile: Vec<f64>,
}

/// Diffuses the Gaussian `exp(-(x - L/2)^2 / (2 sigma0^2))` with explicit FTCS and zero
/// Dirichlet ends. The step ratio is fixed at `D dt / dx^2 = 0.1`.
///
/// Terms: PH-01-008
pub fn diffuse_gaussian(
    diffusivity_m2_s: f64,
    length: Length,
    grid_points: usize,
    duration: Time,
    sigma0: Length,
) -> Result<DiffusionRun, FoundationsError> {
    let l = length.value();
    let sigma = sigma0.value();
    let t_end = duration.value();
    if !(diffusivity_m2_s.is_finite() && diffusivity_m2_s > 0.0) {
        return Err(FoundationsError::new("diffusivity must be positive"));
    }
    if !(l.is_finite() && l > 0.0 && sigma.is_finite() && sigma > 0.0) {
        return Err(FoundationsError::new("length and sigma0 must be positive"));
    }
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(FoundationsError::new("duration must be positive"));
    }
    if grid_points < 5 {
        return Err(FoundationsError::new("grid_points must be >= 5"));
    }
    if sigma * 6.0 > l * 0.5 {
        return Err(FoundationsError::new(
            "sigma0 must be small enough that the Gaussian vanishes at the ends",
        ));
    }
    let dx = l / (grid_points - 1) as f64;
    let r = 0.1;
    let dt = r * dx * dx / diffusivity_m2_s;
    let steps = (t_end / dt).ceil() as usize;
    if steps == 0 {
        return Err(FoundationsError::new(
            "duration is shorter than one time step",
        ));
    }
    let x0 = l * 0.5;
    let initial: Vec<f64> = (0..grid_points)
        .map(|i| {
            let x = i as f64 * dx;
            (-(x - x0).powi(2) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let mut prev = initial.clone();
    let mut next = vec![0.0; grid_points];
    for _ in 0..steps {
        next[0] = 0.0;
        next[grid_points - 1] = 0.0;
        for i in 1..grid_points - 1 {
            next[i] = prev[i] + r * (prev[i - 1] - 2.0 * prev[i] + prev[i + 1]);
        }
        core::mem::swap(&mut prev, &mut next);
    }
    Ok(DiffusionRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        steps,
        final_time: Time::new(steps as f64 * dt),
        initial,
        final_profile: prev,
    })
}

/// Result of a two-dimensional isotropic diffusion on a periodic square grid.
///
/// Terms: PH-01-022, PH-01-023
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricFieldRun {
    /// Grid spacing (m) in both directions.
    pub dx: Length,
    /// Time step (s).
    pub dt: Time,
    /// Number of steps taken.
    pub steps: usize,
    /// Final time (s).
    pub final_time: Time,
    /// Grid width and height in cells.
    pub width: usize,
    /// Initial field, row-major `width * width` values.
    pub initial: Vec<f64>,
    /// Final field, row-major `width * width` values.
    pub final_field: Vec<f64>,
}

/// Diffuses a centered Gaussian on a periodic `width x width` square with `width` odd.
/// The same stencil is used in both directions (isotropic) and in flux form (conservative).
///
/// Terms: PH-01-022, PH-01-023
pub fn diffuse_symmetric_2d(
    diffusivity_m2_s: f64,
    length: Length,
    width: usize,
    duration: Time,
) -> Result<SymmetricFieldRun, FoundationsError> {
    let l = length.value();
    let t_end = duration.value();
    if !(diffusivity_m2_s.is_finite() && diffusivity_m2_s > 0.0) {
        return Err(FoundationsError::new("diffusivity must be positive"));
    }
    if !(l.is_finite() && l > 0.0) {
        return Err(FoundationsError::new("length must be positive"));
    }
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(FoundationsError::new("duration must be positive"));
    }
    if width < 5 || width % 2 == 0 {
        return Err(FoundationsError::new("width must be an odd number >= 5"));
    }
    let dx = l / width as f64;
    let r = 0.2;
    let dt = r * dx * dx / diffusivity_m2_s;
    let steps = (t_end / dt).ceil() as usize;
    if steps == 0 {
        return Err(FoundationsError::new(
            "duration is shorter than one time step",
        ));
    }
    let center = (width / 2) as isize;
    let sigma = 0.08 * l;
    let displacement = |i: usize| -> f64 {
        let diff = (i as isize - center).rem_euclid(width as isize);
        let signed = if diff > (width / 2) as isize {
            diff - width as isize
        } else {
            diff
        };
        signed as f64 * dx
    };
    let mut initial = vec![0.0; width * width];
    for j in 0..width {
        let dy = displacement(j);
        for i in 0..width {
            let dxp = displacement(i);
            initial[j * width + i] = (-(dxp * dxp + dy * dy) / (2.0 * sigma * sigma)).exp();
        }
    }
    let mut prev = initial.clone();
    let mut next = vec![0.0; width * width];
    for _ in 0..steps {
        for j in 0..width {
            let jm = (j + width - 1) % width;
            let jp = (j + 1) % width;
            for i in 0..width {
                let im = (i + width - 1) % width;
                let ip = (i + 1) % width;
                let u = prev[j * width + i];
                next[j * width + i] = u + r
                    * (prev[j * width + ip]
                        + prev[j * width + im]
                        + prev[jp * width + i]
                        + prev[jm * width + i]
                        - 4.0 * u);
            }
        }
        core::mem::swap(&mut prev, &mut next);
    }
    Ok(SymmetricFieldRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        steps,
        final_time: Time::new(steps as f64 * dt),
        width,
        initial,
        final_field: prev,
    })
}
