//! Fluvial erosion, hillslope diffusion, transport and deposition (T-0281).
//!
//! Stream-power erosion (PH-13-013): `∂z/∂t = U − K A^m S^n`, with `A` the drainage area (m²),
//! `S` the slope to the receiver (m/m). It is solved fully implicitly, node by node from the
//! lowest node upwards (receivers first, Braun & Willett 2013, Geomorphology 180–181, 170–179;
//! unverified: text not opened). For `n = 1` the update is linear and closed-form, so one sweep
//! costs `O(N)` and is unconditionally stable. For `n ≠ 1` the scalar equation at each node is
//! monotone and is solved by bisection (also `O(N)` per sweep, with a fixed iteration count).
//!
//! Hillslope diffusion (PH-13-013): `∂z/∂t = κ ∇²z`, explicit with sub-steps `Δt ≤ Δx²/(4κ)`
//! (stability bound from the card PH-13-013 §6). Outlets are Dirichlet nodes, the other grid
//! edges are zero-flux.
//!
//! Transport and deposition (PH-13-014, PH-13-015): the sediment flux `Q` entering a node
//! from its donors plus the eroded volume is carried to the receiver over the distance `l`.
//! A fraction `1 − exp(−l / L_s)` is deposited, where `L_s` is the transport length (m).
//! `L_s → ∞` transports everything; `L_s → 0` deposits everything locally. This is an
//! operator-split, mass-conserving form of the transport-limited model (Davy & Lague 2009,
//! J. Geophys. Res. 114; unverified).
//!
//! Terms: PH-13-013, PH-13-014, PH-13-015

use crate::landscape::flow::Network;

/// Exponent difference below which the `n = 1` closed form is used.
const LINEAR_TOL: f64 = 1e-12;
/// Bisection steps for the nonlinear (`n ≠ 1`) node equation.
const BISECTION_STEPS: usize = 120;

/// Solves `x − a + f ((x − zr)/l)^n = 0` for `x`, the new elevation of a node.
///
/// `a` is the elevation after uplift, `zr` the new elevation of the receiver, `f = K A^m dt`
/// (m), `l` the distance to the receiver (m). Returns `a` (no erosion) when the receiver is not
/// lower than `a`. The root is in `[zr, a]`.
fn implicit_elevation(a: f64, zr: f64, f: f64, l: f64, n: f64) -> f64 {
    if f <= 0.0 || a <= zr {
        return a;
    }
    if (n - 1.0).abs() < LINEAR_TOL {
        let c = f / l;
        return (a + c * zr) / (1.0 + c);
    }
    let g = |x: f64| x - a + f * ((x - zr) / l).powf(n);
    let (mut lo, mut hi) = (zr, a);
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (lo + hi);
        if g(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Applies uplift `uplift_dt` (m) and stream-power erosion over `dt`, in place on `z`. The
/// uplift is inside the implicit solve, so the slope of a node next to an outlet is evaluated
/// between consistent elevations (`x` and `zr` both include the step's uplift); the caller
/// chooses which operator carries the uplift (see `Landscape::step`).
///
/// `k`, `m`, `n` are the erodibility (unit m^(1−2m) s⁻¹), the area exponent and the slope
/// exponent. Returns the erosion depth of each node (m, `≥ 0`); outlets are untouched and have
/// depth 0.
///
/// Terms: PH-13-013
pub(crate) fn fluvial_erosion(
    z: &mut [f64],
    net: &Network,
    outlet: &[bool],
    uplift_dt: f64,
    dt: f64,
    law: StreamPower,
) -> Vec<f64> {
    let n_nodes = z.len();
    let mut depth = vec![0.0; n_nodes];
    // Receivers have lower filled elevation, so ascending order updates them first.
    for &k in net.descending.iter().rev() {
        if outlet[k] {
            continue;
        }
        let a = z[k] + uplift_dt;
        let r = net.receiver[k];
        if r == k {
            z[k] = a;
            continue;
        }
        let zr = z[r];
        let f = law.k * net.area[k].powf(law.m) * dt;
        let x = implicit_elevation(a, zr, f, net.dist[k], law.n);
        z[k] = x;
        depth[k] = a - x;
    }
    depth
}

/// Stream-power law parameters (see [`fluvial_erosion`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StreamPower {
    /// Erodibility `K` (unit m^(1−2m) s⁻¹; with `m = 1/2` this is s⁻¹).
    pub k: f64,
    /// Area exponent `m`.
    pub m: f64,
    /// Slope exponent `n`.
    pub n: f64,
}

/// Explicit hillslope diffusion of `z` for time `dt` (s), in place, with uniform uplift `uplift`
/// (m s⁻¹) of the non-outlet nodes added in every sub-step.
///
/// The uplift is inside the sub-steps on purpose: then the discrete steady state of the step is
/// exactly the steady state of the discrete Laplacian with the source `U` (no splitting error
/// from adding `U Δt` once per step, which would be of order `U Δt κ / Δx²`).
///
/// Outlets keep their elevation. The stencil is the 4-neighbour Laplacian; edges of the grid are
/// zero-flux, so the total volume is conserved when no outlet is present and `uplift = 0`.
///
/// Terms: PH-13-013
pub(crate) fn hillslope_diffusion(
    z: &mut [f64],
    (nx, ny): (usize, usize),
    cell: f64,
    outlet: &[bool],
    kappa: f64,
    uplift: f64,
    dt: f64,
) {
    if dt <= 0.0 {
        return;
    }
    if kappa <= 0.0 {
        for (zk, &o) in z.iter_mut().zip(outlet) {
            if !o {
                *zk += uplift * dt;
            }
        }
        return;
    }
    let h_max = 0.25 * cell * cell / kappa;
    let substeps = (dt / h_max).ceil().max(1.0) as usize;
    let h = dt / substeps as f64;
    let coef = kappa * h / (cell * cell);
    let mut next = z.to_vec();
    for _ in 0..substeps {
        next.copy_from_slice(z);
        for j in 0..ny {
            for i in 0..nx {
                let k = j * nx + i;
                if outlet[k] {
                    continue;
                }
                let zc = z[k];
                let mut lap = 0.0;
                if i > 0 {
                    lap += z[k - 1] - zc;
                }
                if i + 1 < nx {
                    lap += z[k + 1] - zc;
                }
                if j > 0 {
                    lap += z[k - nx] - zc;
                }
                if j + 1 < ny {
                    lap += z[k + nx] - zc;
                }
                next[k] = zc + coef * lap + h * uplift;
            }
        }
        z.copy_from_slice(&next);
    }
}

/// Routes the eroded sediment downstream and returns the deposition depth per node (m) and the
/// total volume leaving the outlets (m³).
///
/// `erosion` is the eroded depth per node (m); `cell_area` is the cell area (m²).
///
/// Terms: PH-13-014, PH-13-015
pub(crate) fn transport_and_deposit(
    erosion: &[f64],
    net: &Network,
    outlet: &[bool],
    cell_area: f64,
    transport_length: f64,
) -> (Vec<f64>, f64) {
    let n_nodes = erosion.len();
    let mut qin = vec![0.0; n_nodes];
    let mut deposit = vec![0.0; n_nodes];
    for &k in &net.descending {
        if outlet[k] {
            continue;
        }
        let q = qin[k] + erosion[k] * cell_area;
        let r = net.receiver[k];
        let frac = if r == k {
            1.0
        } else {
            1.0 - (-net.dist[k] / transport_length).exp()
        };
        let d = q * frac;
        deposit[k] = d / cell_area;
        qin[r] += q - d;
    }
    let outflow: f64 = (0..n_nodes).filter(|&k| outlet[k]).map(|k| qin[k]).sum();
    (deposit, outflow)
}
