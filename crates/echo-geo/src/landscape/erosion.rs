//! Fluvial erosion, hillslope diffusion, transport and deposition (T-0281).
//!
//! Stream-power erosion (PH-13-013): `∂z/∂t = U − K A^m S^n`, with `A` the drainage area (m²),
//! `S` the slope to the D8 receiver (m/m). It is solved fully implicitly, node by node from the
//! lowest node upwards (receivers first, Braun & Willett 2013, Geomorphology 180–181, 170–179;
//! unverified: text not opened). For `n = 1` the update is linear and closed-form, so one sweep
//! costs `O(N)` and is unconditionally stable. For `n ≠ 1` the scalar equation at each node is
//! monotone and is solved by bisection (also `O(N)` per sweep, with a fixed iteration count).
//!
//! Hillslope diffusion (PH-13-013): `∂z/∂t = κ ∇²z`, explicit with sub-steps `Δt ≤ Δx²/(4κ)`
//! (stability bound from the card PH-13-013 §6). Outlets are Dirichlet nodes, the other grid
//! edges are zero-flux. Uplift is added inside the sub-steps (see `hillslope_diffusion`).
//!
//! Transport and deposition (PH-13-014, PH-13-015): the sediment entering a node (from its
//! donors plus the eroded volume `Q`) is sent to each multiple-flow receiver `j` with weight
//! `w_j`, after a transport over the distance `l_j`: the fraction `w_j exp(−l_j / L_s)` arrives
//! at `j`, and the rest is deposited at the node. `L_s` is the transport length (m). `L_s → ∞`
//! transports everything; `L_s → 0` deposits everything locally. Each unit of flux is either
//! carried or deposited, so the routing conserves mass exactly. This is an operator-split form
//! of the transport-limited model (Davy & Lague 2009, J. Geophys. Res. 114; unverified: text
//! not opened), extended to multiple receivers.
//!
//! Terms: PH-13-013, PH-13-014, PH-13-015, PH-13-034

use crate::landscape::flow::{Network, Receivers};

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

/// Applies uplift `uplift_dt[k]` (m, per node) and stream-power erosion over `dt`, in place on
/// `z`. The uplift is inside the implicit solve, so the slope of a node next to an outlet is
/// evaluated between consistent elevations (`x` and `zr` both include the step's uplift); the
/// caller chooses which operator carries the uplift (see `Landscape::step`).
///
/// `law.k`, `law.m`, `law.n` are the erodibility (unit m^(1−2m) s⁻¹), the area exponent and the
/// slope exponent. Returns the erosion depth of each node (m, `≥ 0`); outlets are untouched and
/// have depth 0.
///
/// Terms: PH-13-013
pub(crate) fn fluvial_erosion(
    z: &mut [f64],
    net: &Network,
    outlet: &[bool],
    uplift_dt: &[f64],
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
        let a = z[k] + uplift_dt[k];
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

/// Explicit hillslope diffusion of `z` for time `dt` (s), in place, with the uplift rate
/// `uplift[k]` (m s⁻¹) of each non-outlet node added in every sub-step. Returns the volume (m³)
/// that the diffusion carried into the outlets, so that the mass balance can count it.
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
    uplift: &[f64],
    dt: f64,
) -> f64 {
    if dt <= 0.0 {
        return 0.0;
    }
    if kappa <= 0.0 {
        for k in 0..z.len() {
            if !outlet[k] {
                z[k] += uplift[k] * dt;
            }
        }
        return 0.0;
    }
    let h_max = 0.25 * cell * cell / kappa;
    let substeps = (dt / h_max).ceil().max(1.0) as usize;
    let h = dt / substeps as f64;
    let coef = kappa * h / (cell * cell);
    let mut next = z.to_vec();
    // Volume (m³) that the diffusion moves into the outlets (base level), for the balance.
    let mut outflow = 0.0;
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
                let neighbour = |nb: usize, lap: &mut f64, outflow: &mut f64| {
                    let diff = z[nb] - zc;
                    *lap += diff;
                    if outlet[nb] {
                        // Flux from k into the fixed outlet node nb, in m³ over this sub-step.
                        *outflow -= kappa * h * diff;
                    }
                };
                if i > 0 {
                    neighbour(k - 1, &mut lap, &mut outflow);
                }
                if i + 1 < nx {
                    neighbour(k + 1, &mut lap, &mut outflow);
                }
                if j > 0 {
                    neighbour(k - nx, &mut lap, &mut outflow);
                }
                if j + 1 < ny {
                    neighbour(k + nx, &mut lap, &mut outflow);
                }
                next[k] = zc + coef * lap + h * uplift[k];
            }
        }
        z.copy_from_slice(&next);
    }
    outflow
}

/// Routes the eroded sediment downstream over the multiple-flow receivers and returns the
/// deposition depth per node (m) and the total volume leaving the outlets (m³).
///
/// `erosion` is the eroded depth per node (m); `cell_area` is the cell area (m²);
/// `transport_length[k]` is the transport length of node `k` (m, may be infinite). A node with no
/// receiver (a sink) deposits all of its load.
///
/// Terms: PH-13-014, PH-13-015
pub(crate) fn transport_and_deposit(
    erosion: &[f64],
    net: &Network,
    outlet: &[bool],
    cell_area: f64,
    transport_length: &[f64],
) -> (Vec<f64>, f64) {
    let n_nodes = erosion.len();
    let mut qin = vec![0.0; n_nodes];
    let mut deposit = vec![0.0; n_nodes];
    for &k in &net.descending {
        if outlet[k] {
            continue;
        }
        let q = qin[k] + erosion[k] * cell_area;
        let rv: &Receivers = &net.receivers[k];
        let ls = transport_length[k];
        let mut carried = 0.0;
        for idx in 0..usize::from(rv.count) {
            let pass = rv.weight[idx] * (-rv.dist[idx] / ls).exp();
            qin[rv.node[idx]] += q * pass;
            carried += q * pass;
        }
        let d = q - carried;
        deposit[k] = d / cell_area;
    }
    let outflow: f64 = (0..n_nodes).filter(|&k| outlet[k]).map(|k| qin[k]).sum();
    (deposit, outflow)
}
