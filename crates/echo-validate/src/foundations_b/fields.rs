//! Electromagnetic gauge invariance and the one-dimensional light cone.
//!
//! Terms: PH-01-035, PH-01-038

use echo_core::units::{Length, Velocity};

/// Electric and magnetic fields at a point (SI: V/m and T).
///
/// Terms: PH-01-035
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmField {
    /// Electric field components (V/m).
    pub e: [f64; 3],
    /// Magnetic flux density components (T).
    pub b: [f64; 3],
}

/// Uniform electric and magnetic fields along x and z, represented through
/// scalar and vector potentials.
///
/// Terms: PH-01-035
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformEm {
    /// Uniform electric field `E_x` in V/m.
    pub e0: f64,
    /// Uniform magnetic flux density `B_z` in T.
    pub b0: f64,
}

impl UniformEm {
    /// Scalar potential `φ = -E0 x` (V).
    ///
    /// Terms: PH-01-035
    pub fn phi(&self, x: f64, _y: f64, _t: f64) -> f64 {
        -self.e0 * x
    }

    /// Symmetric-gauge vector potential `A = (-B0 y/2, B0 x/2, 0)` (V s/m).
    ///
    /// Terms: PH-01-035
    pub fn vector_potential(&self, x: f64, y: f64, _t: f64) -> [f64; 3] {
        [-0.5 * self.b0 * y, 0.5 * self.b0 * x, 0.0]
    }
}

/// A smooth arbitrary gauge function `χ` (V s) used for the invariance check.
///
/// Terms: PH-01-035
pub fn gauge_chi(x: f64, y: f64, t: f64) -> f64 {
    let scale = 1.0e-6;
    scale * (0.5 * x * x * y * t + 0.1 * x * t * t)
}

/// `∂χ/∂t` of [`gauge_chi`] (V).
pub fn gauge_chi_dt(x: f64, y: f64, t: f64) -> f64 {
    let scale = 1.0e-6;
    scale * (0.5 * x * x * y + 0.2 * x * t)
}

/// `∂χ/∂x` of [`gauge_chi`] (V s/m).
pub fn gauge_chi_dx(x: f64, y: f64, t: f64) -> f64 {
    let scale = 1.0e-6;
    scale * (x * y * t + 0.1 * t * t)
}

/// `∂χ/∂y` of [`gauge_chi`] (V s/m).
pub fn gauge_chi_dy(x: f64, _y: f64, t: f64) -> f64 {
    let scale = 1.0e-6;
    scale * (0.5 * x * x * t)
}

/// Evaluates `E = -∇φ - ∂A/∂t` and `B = ∇×A` on a z-independent potential by
/// central finite differences with step `eps` in metres/seconds.
///
/// Terms: PH-01-035
pub fn fields_from_potentials<P, A>(phi: &P, a: &A, x: f64, y: f64, t: f64, eps: f64) -> EmField
where
    P: Fn(f64, f64, f64) -> f64,
    A: Fn(f64, f64, f64) -> [f64; 3],
{
    let dphidx = (phi(x + eps, y, t) - phi(x - eps, y, t)) / (2.0 * eps);
    let dphidy = (phi(x, y + eps, t) - phi(x, y - eps, t)) / (2.0 * eps);
    let mut a_dt = [0.0; 3];
    let mut a_dx = [0.0; 3];
    let mut a_dy = [0.0; 3];
    for c in 0..3 {
        a_dt[c] = (a(x, y, t + eps)[c] - a(x, y, t - eps)[c]) / (2.0 * eps);
        a_dx[c] = (a(x + eps, y, t)[c] - a(x - eps, y, t)[c]) / (2.0 * eps);
        a_dy[c] = (a(x, y + eps, t)[c] - a(x, y - eps, t)[c]) / (2.0 * eps);
    }
    EmField {
        // E = -grad(phi) - dA/dt; potentials are z-independent, so E_z = -dAz/dt.
        e: [-dphidx - a_dt[0], -dphidy - a_dt[1], -a_dt[2]],
        // z-independent potentials: curl A = (dAz/dy, -dAz/dx, dAy/dx - dAx/dy)
        b: [a_dy[2], -a_dx[2], a_dx[1] - a_dy[0]],
    }
}

/// Fields of a uniform `E_x, B_z` field found through finite differences of its
/// potentials.
///
/// Terms: PH-01-035
pub fn uniform_fields(base: &UniformEm, x: f64, y: f64, t: f64, eps: f64) -> EmField {
    let phi = |x: f64, y: f64, t: f64| base.phi(x, y, t);
    let a = |x: f64, y: f64, t: f64| base.vector_potential(x, y, t);
    fields_from_potentials(&phi, &a, x, y, t, eps)
}

/// Fields evaluated after the gauge transformation `A' = A + ∇χ`,
/// `φ' = φ - ∂χ/∂t` using the same finite-difference stencil.
///
/// Terms: PH-01-035
pub fn gauge_transformed_fields(base: &UniformEm, x: f64, y: f64, t: f64, eps: f64) -> EmField {
    let phi_g = |x: f64, y: f64, t: f64| base.phi(x, y, t) - gauge_chi_dt(x, y, t);
    let a_g = |x: f64, y: f64, t: f64| {
        let a = base.vector_potential(x, y, t);
        [
            a[0] + gauge_chi_dx(x, y, t),
            a[1] + gauge_chi_dy(x, y, t),
            a[2],
        ]
    };
    fields_from_potentials(&phi_g, &a_g, x, y, t, eps)
}

/// Sampled field of a one-dimensional wave equation with a compact initial pulse
/// on a homogeneous grid at Courant number one.
///
/// Terms: PH-01-038
#[derive(Debug, Clone, PartialEq)]
pub struct WaveCone {
    /// Grid spacing (m).
    pub dx: f64,
    /// Time step (s), equal to `dx / c`.
    pub dt: f64,
    /// Sample times at which the field is stored.
    pub times: Vec<f64>,
    /// Grid positions (m), from left to right.
    pub xs: Vec<f64>,
    /// Field values at each time (each row has `xs.len()` entries).
    pub fields: Vec<Vec<f64>>,
    /// Field at the sensor cell at each stored time.
    pub sensor_values: Vec<f64>,
}

/// Runs the one-dimensional wave equation `u_tt = c^2 u_xx` with leapfrog at
/// `c dt / dx = 1` and a unit delta pulse at `x = 0` with zero initial velocity.
///
/// `dx` is the grid spacing in metres, `c` the wave speed, `steps` the number of
/// time steps after `t = 0`, and `sensor_cells` the sensor offset in cells.
///
/// Terms: PH-01-038
pub fn wave_cone(
    c: Velocity,
    dx: Length,
    steps: usize,
    sensor_cells: usize,
) -> Result<WaveCone, &'static str> {
    let c_val = c.value();
    let dx_val = dx.value();
    if !(c_val.is_finite() && c_val > 0.0 && dx_val.is_finite() && dx_val > 0.0) {
        return Err("wave speed and grid spacing must be positive");
    }
    if steps == 0 {
        return Err("need at least one time step");
    }
    let dt = dx_val / c_val;
    let half = steps.max(sensor_cells) + 2;
    let len = 2 * half + 1;
    let center = half;
    let mut prev = vec![0.0; len];
    prev[center] = 1.0;
    // u^1 = u^0 + dt v^0 + (dt^2/2) c^2 u_xx; at CFL=1 with delta and v=0:
    // u^1_j = (u^0_{j-1} + u^0_{j+1}) / 2.
    let mut curr = vec![0.0; len];
    for j in 1..len - 1 {
        curr[j] = 0.5 * (prev[j - 1] + prev[j + 1]);
    }
    let xs: Vec<f64> = (0..len)
        .map(|j| (j as f64 - center as f64) * dx_val)
        .collect();
    let mut times = vec![0.0, dt];
    let mut fields = vec![prev.clone(), curr.clone()];
    let sensor = center + sensor_cells;
    let mut sensor_values = vec![prev[sensor], curr[sensor]];
    for n in 1..steps {
        let mut next = vec![0.0; len];
        for j in 1..len - 1 {
            next[j] = curr[j + 1] + curr[j - 1] - prev[j];
        }
        times.push((n + 1) as f64 * dt);
        fields.push(next.clone());
        sensor_values.push(next[sensor]);
        prev = curr;
        curr = next;
    }
    Ok(WaveCone {
        dx: dx_val,
        dt,
        times,
        xs,
        fields,
        sensor_values,
    })
}
