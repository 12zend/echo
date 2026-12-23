//! Subsurface stresses below Hertz contacts and the maximum shear stress (card PH-25-002).
//!
//! Circular (sphere) contact, on the axis, with `p(r) = p₀ sqrt(1 − r²/a²)`:
//! - `σ_z = −p₀ / (1 + z²/a²)` (closed form),
//! - `σ_r = σ_θ = −p₀ [ (1+ν)(1 − (z/a) arctan(a/z)) − 1/(2(1 + z²/a²)) ]` (closed form,
//!   Johnson, *Contact Mechanics* (1985), §3.8; the section number is unverified).
//!   On the axis `σ_r = σ_θ`, so the maximum shear is `τ = |σ_z − σ_r|/2`.
//!   The tests check `σ_z` against the Boussinesq point-load integral, which is independent.
//!
//! Line contact (cylinder), plane strain, with `p(s) = p₀ sqrt(1 − s²/b²)`: the stresses at
//! `(x, z)` are the superposition of Flamant's line-load solution over the strip
//! (`σ_z = 2Pz³/(πρ⁴)`, `σ_x = 2P(x−s)²z/(πρ⁴)`, `τ_xz = 2P(x−s)z²/(πρ⁴)`, with
//! `ρ² = (x−s)² + z²`), and `σ_y = ν(σ_x + σ_z)`. The strip integral is quadrature.
//!
//! Limits: elastic half-space, frictionless. Off-axis circular stresses (the full Johnson
//! field) are not implemented.
//!
//! Terms: PH-25-002

use echo_core::units::{Dimensionless, Length, Pressure};

/// Stress state at a point on the axis of a sphere contact (compressive stresses negative).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisStress {
    /// Axial stress `σ_z`.
    pub sigma_z: Pressure,
    /// Radial (and hoop) stress `σ_r = σ_θ` on the axis.
    pub sigma_r: Pressure,
}

/// Maximum shear stress and its depth. Terms: PH-25-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaxShear {
    /// Depth below the surface of the maximum.
    pub depth: Length,
    /// Maximum shear stress magnitude `τ_max = (σ₁ − σ₃)/2`.
    pub tau: Pressure,
}

/// Closed-form axial stresses of a sphere (Hertz) contact on the axis at depth `z`.
/// Terms: PH-25-002
pub fn sphere_axis_stress(
    p0: Pressure,
    a: Length,
    z: Length,
    poisson: Dimensionless,
) -> AxisStress {
    let p = p0.value();
    let a = a.value();
    let z = z.value();
    let nu = poisson.value();
    let s = 1.0 + z * z / (a * a);
    let sigma_z = -p / s;
    let sigma_r = -p * ((1.0 + nu) * (1.0 - (z / a) * (a / z).atan()) - 1.0 / (2.0 * s));
    AxisStress {
        sigma_z: Pressure::new(sigma_z),
        sigma_r: Pressure::new(sigma_r),
    }
}

/// Maximum shear on the axis of a sphere contact, found by a scan over depth in `(0, 3a]`
/// followed by golden-section refinement. Terms: PH-25-002
pub fn sphere_max_shear(p0: Pressure, a: Length, poisson: Dimensionless) -> MaxShear {
    let tau_at = |z: f64| {
        let s = sphere_axis_stress(p0, a, Length::new(z), poisson);
        0.5 * (s.sigma_r.value() - s.sigma_z.value()).abs()
    };
    let al = a.value();
    let n = 30_000;
    let mut best_z = al * 0.5;
    let mut best = f64::MIN;
    for i in 1..=n {
        let z = 3.0 * al * i as f64 / n as f64;
        let t = tau_at(z);
        if t > best {
            best = t;
            best_z = z;
        }
    }
    // Golden-section search in the bracket of the best grid point.
    let step = 3.0 * al / n as f64;
    let (mut lo, mut hi) = ((best_z - step).max(1e-12), best_z + step);
    let g = (5.0_f64.sqrt() - 1.0) / 2.0;
    for _ in 0..200 {
        let x1 = hi - g * (hi - lo);
        let x2 = lo + g * (hi - lo);
        if tau_at(x1) > tau_at(x2) {
            hi = x2;
        } else {
            lo = x1;
        }
    }
    let z = 0.5 * (lo + hi);
    MaxShear {
        depth: Length::new(z),
        tau: Pressure::new(tau_at(z)),
    }
}

/// Stress components of a line contact at `(x, z)`, with `x` measured from the centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneStress {
    /// `σ_x`.
    pub sigma_x: Pressure,
    /// `σ_z`.
    pub sigma_z: Pressure,
    /// `τ_xz`.
    pub tau_xz: Pressure,
    /// `σ_y = ν(σ_x + σ_z)` (plane strain).
    pub sigma_y: Pressure,
}

/// Stresses of a line (cylinder) contact at `(x, z)` by superposing Flamant's line loads over
/// the strip `|s| ≤ b` with `p(s) = p₀ sqrt(1 − s²/b²)`. Midpoint quadrature in `s = b sin θ`.
/// Terms: PH-25-002
pub fn line_stress(
    p0: Pressure,
    b: Length,
    x: Length,
    z: Length,
    poisson: Dimensionless,
    panels: usize,
) -> PlaneStress {
    let p0 = p0.value();
    let b = b.value();
    let x = x.value();
    let z = z.value();
    // Full strip −b ≤ s ≤ b, with s = b sin θ and θ ∈ [−π/2, π/2].
    let h = std::f64::consts::PI / panels as f64;
    let (mut sx, mut sz, mut txz) = (0.0, 0.0, 0.0);
    for i in 0..panels {
        let theta = -std::f64::consts::PI / 2.0 + (i as f64 + 0.5) * h;
        let s = b * theta.sin();
        let ps = p0 * (1.0 - (s / b) * (s / b)).sqrt();
        // Strip element: load per length P = p(s) ds, with ds = b cos θ dθ.
        let dp = ps * b * theta.cos() * h;
        let d = x - s;
        let rho2 = d * d + z * z;
        let rho4 = rho2 * rho2;
        let f = 2.0 / std::f64::consts::PI * dp;
        sz += f * z * z * z / rho4;
        sx += f * d * d * z / rho4;
        txz += f * d * z * z / rho4;
    }
    // Flamant's solution is for compressive line loads: stresses are negative.
    PlaneStress {
        sigma_x: Pressure::new(-sx),
        sigma_z: Pressure::new(-sz),
        tau_xz: Pressure::new(-txz),
        sigma_y: Pressure::new(-poisson.value() * (sx + sz)),
    }
}

/// Maximum shear `(σ₁ − σ₃)/2` of a plane-strain stress state on the axis of a line contact.
/// Principal values are the eigenvalues of the in-plane block and `σ_y`.
fn principal_max_shear(s: PlaneStress) -> f64 {
    let (sx, sz, txz) = (s.sigma_x.value(), s.sigma_z.value(), s.tau_xz.value());
    let mean = 0.5 * (sx + sz);
    let r = (0.25 * (sx - sz).powi(2) + txz * txz).sqrt();
    let l1 = mean + r;
    let l2 = mean - r;
    let vals = [l1, l2, s.sigma_y.value()];
    let max = vals.iter().fold(f64::MIN, |a, b| a.max(*b));
    let min = vals.iter().fold(f64::MAX, |a, b| a.min(*b));
    0.5 * (max - min)
}

/// Maximum shear below the centre of a line contact, found by a scan in depth
/// `(0, 2b]` followed by golden-section refinement. Terms: PH-25-002
pub fn line_max_shear(p0: Pressure, b: Length, poisson: Dimensionless, panels: usize) -> MaxShear {
    let bl = b.value();
    let tau_at = |z: f64| {
        principal_max_shear(line_stress(
            p0,
            b,
            Length::new(0.0),
            Length::new(z),
            poisson,
            panels,
        ))
    };
    let n = 80;
    let mut best_z = bl;
    let mut best = f64::MIN;
    for i in 1..=n {
        let z = 2.0 * bl * i as f64 / n as f64;
        let t = tau_at(z);
        if t > best {
            best = t;
            best_z = z;
        }
    }
    let step = 2.0 * bl / n as f64;
    let (mut lo, mut hi) = ((best_z - step).max(1e-9 * bl), best_z + step);
    let g = (5.0_f64.sqrt() - 1.0) / 2.0;
    for _ in 0..60 {
        let x1 = hi - g * (hi - lo);
        let x2 = lo + g * (hi - lo);
        if tau_at(x1) > tau_at(x2) {
            hi = x2;
        } else {
            lo = x1;
        }
    }
    let z = 0.5 * (lo + hi);
    MaxShear {
        depth: Length::new(z),
        tau: Pressure::new(tau_at(z)),
    }
}
