//! Exact Riemann solution for the one-dimensional shallow-water equations on a flat
//! bed, and the HLL numerical flux used by the finite-volume solver.
//!
//! The exact solution follows the standard two-wave structure (rarefaction or shock
//! on each side of a constant star state). For a dry side or a vacuum gap the wave is
//! a rarefaction into zero depth. The formulas are derived from the Rankine–Hugoniot
//! conditions and Riemann invariants; see Toro, *Riemann Solvers and Numerical Methods
//! for Fluid Dynamics* (the edition/text has not been checked here, so this is
//! unverified against the book).
//!
//! Terms: PH-05-039, PH-05-067

use echo_core::units::{Acceleration, Length, Velocity};

/// Left or right state of a one-dimensional Riemann problem (flat bed).
///
/// Terms: PH-05-039, PH-05-067
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiemannState {
    /// Water depth `h` (m).
    pub depth: Length<f64>,
    /// Depth-averaged horizontal velocity `u` (m s^-1).
    pub velocity: Velocity<f64>,
}

impl RiemannState {
    /// Creates a state from depth and velocity.
    ///
    /// Terms: PH-05-039, PH-05-067
    pub const fn new(depth: Length<f64>, velocity: Velocity<f64>) -> Self {
        Self { depth, velocity }
    }
}

fn shock_velocity_jump(h_star: f64, h_k: f64, g: f64) -> f64 {
    // Magnitude of the velocity change across a shock, positive for h_star > h_k.
    (h_star - h_k) * (0.5 * g * (h_star + h_k) / (h_star * h_k)).sqrt()
}

fn left_jump(h_star: f64, h_l: f64, c_l: f64, g: f64) -> f64 {
    // Returns u_star - u_l.
    if h_star <= h_l {
        2.0 * (c_l - (g * h_star).sqrt())
    } else {
        -shock_velocity_jump(h_star, h_l, g)
    }
}

fn solve_star_depth(h_l: f64, u_l: f64, h_r: f64, u_r: f64, g: f64) -> f64 {
    let c_l = (g * h_l).sqrt();
    let c_r = (g * h_r).sqrt();
    // condition: u_l + g_L(h) = u_r + g_R(h)
    let residual = |h: f64| -> f64 {
        let gl = if h <= h_l {
            2.0 * (c_l - (g * h).sqrt())
        } else {
            -shock_velocity_jump(h, h_l, g)
        };
        let gr = if h <= h_r {
            -2.0 * (c_r - (g * h).sqrt())
        } else {
            shock_velocity_jump(h, h_r, g)
        };
        (u_l + gl) - (u_r + gr)
    };

    let lo = 0.0;
    let at_zero = residual(0.0);
    if at_zero <= 0.0 {
        // Diverging streams create a vacuum gap between the two rarefactions.
        return 0.0;
    }
    let mut hi = h_l.max(h_r).max(1.0e-12);
    let mut scale = 1.0;
    while residual(hi) > 0.0 {
        hi = h_l.max(h_r).max(1.0e-12) * (1.0 + 2.0 * scale);
        scale *= 2.0;
        if !hi.is_finite() || scale > 1.0e12 {
            break;
        }
    }
    let mut a = lo;
    let mut b = hi;
    for _ in 0..120 {
        let mid = 0.5 * (a + b);
        if residual(mid) > 0.0 {
            a = mid;
        } else {
            b = mid;
        }
    }
    0.5 * (a + b)
}

fn sample_one_sided_dry(
    wet: RiemannState,
    dry_on_right: bool,
    g: f64,
    xi: f64,
) -> (Length<f64>, Velocity<f64>) {
    let h = wet.depth.value();
    let u = wet.velocity.value();
    let c_l = (g * h).sqrt();
    if h <= 0.0 {
        return (Length::new(0.0), Velocity::new(0.0));
    }
    if dry_on_right {
        let head = u - c_l;
        let front = u + 2.0 * c_l;
        if xi <= head {
            (Length::new(h), Velocity::new(u))
        } else if xi >= front {
            (Length::new(0.0), Velocity::new(0.0))
        } else {
            let c = (u + 2.0 * c_l - xi) / 3.0;
            let hh = c * c / g;
            let uu = xi + c;
            (Length::new(hh), Velocity::new(uu))
        }
    } else {
        // Mirror x -> -x and u -> -u so the wet side is on the left.
        let (hh, uu) = sample_one_sided_dry(
            RiemannState::new(Length::new(h), Velocity::new(-u)),
            true,
            g,
            -xi,
        );
        (hh, Velocity::new(-uu.value()))
    }
}

/// Samples the exact solution of a one-dimensional shallow-water Riemann problem at
/// the similarity variable `xi = x / t` (units: the `u` is a velocity divided by a
/// dimensionless ratio; pass `xi = x / t` in m s^-1).
///
/// A dry side is allowed; with two wet sides a vacuum gap is produced when the states
/// diverge fast enough.
///
/// Terms: PH-05-039, PH-05-067
pub fn exact_riemann_sample(
    left: RiemannState,
    right: RiemannState,
    gravity: Acceleration<f64>,
    xi: f64,
) -> (Length<f64>, Velocity<f64>) {
    let g = gravity.value();
    let h_l = left.depth.value().max(0.0);
    let h_r = right.depth.value().max(0.0);
    let u_l = left.velocity.value();
    let u_r = right.velocity.value();
    if h_l <= 0.0 && h_r <= 0.0 {
        return (Length::new(0.0), Velocity::new(0.0));
    }
    if h_r <= 0.0 {
        return sample_one_sided_dry(left, true, g, xi);
    }
    if h_l <= 0.0 {
        return sample_one_sided_dry(right, false, g, xi);
    }

    let h_star = solve_star_depth(h_l, u_l, h_r, u_r, g);
    let c_l = (g * h_l).sqrt();
    let c_r = (g * h_r).sqrt();

    if h_star <= 0.0 {
        let head_l = u_l - c_l;
        let front_l = u_l + 2.0 * c_l;
        let front_r = u_r - 2.0 * c_r;
        let head_r = u_r + c_r;
        if xi <= head_l {
            return (Length::new(h_l), Velocity::new(u_l));
        }
        if xi < front_l {
            let k1 = u_l + 2.0 * c_l;
            let c = (k1 - xi) / 3.0;
            return (Length::new(c * c / g), Velocity::new(xi + c));
        }
        if xi <= front_r {
            return (Length::new(0.0), Velocity::new(0.0));
        }
        if xi < head_r {
            let k2 = u_r - 2.0 * c_r;
            let c = (xi - k2) / 3.0;
            return (Length::new(c * c / g), Velocity::new(xi - c));
        }
        return (Length::new(h_r), Velocity::new(u_r));
    }

    let u_star = u_l + left_jump(h_star, h_l, c_l, g);
    let c_star = (g * h_star).sqrt();

    // Left wave.
    if h_star > h_l {
        let s_l = u_l - (0.5 * g * h_star * (h_star + h_l) / h_l).sqrt();
        if xi <= s_l {
            return (Length::new(h_l), Velocity::new(u_l));
        }
    } else {
        let head = u_l - c_l;
        let tail = u_star - c_star;
        if xi <= head {
            return (Length::new(h_l), Velocity::new(u_l));
        }
        if xi < tail {
            let k1 = u_l + 2.0 * c_l;
            let c = (k1 - xi) / 3.0;
            return (Length::new(c * c / g), Velocity::new(xi + c));
        }
    }

    // Star state and right wave.
    if h_star > h_r {
        let s_r = u_r + (0.5 * g * h_star * (h_star + h_r) / h_r).sqrt();
        if xi >= s_r {
            return (Length::new(h_r), Velocity::new(u_r));
        }
        (Length::new(h_star), Velocity::new(u_star))
    } else {
        let head = u_r + c_r;
        let tail = u_star + c_star;
        if xi >= head {
            return (Length::new(h_r), Velocity::new(u_r));
        }
        if xi > tail {
            let k2 = u_r - 2.0 * c_r;
            let c = (xi - k2) / 3.0;
            return (Length::new(c * c / g), Velocity::new(xi - c));
        }
        (Length::new(h_star), Velocity::new(u_star))
    }
}

/// HLL flux for an x-normal face between two reconstructed wet states.
///
/// Returns `(F_for_left_cell, F_for_right_cell)` in the flux convention
/// `[mass, x-momentum, y-momentum]` positive in +x. Hydrostatic pressure corrections
/// are applied for the left and right cells separately:
/// `F_used = F_HLL + [0, g/2 (h_pre^2 - h_star^2), 0]`.
///
/// `h_pre_l` / `h_pre_r` are the depths relative to each cell's own bed; `eta` and
/// velocity are the reconstructed face values; `b_face` is the star bed at the face.
///
/// Terms: PH-05-039
#[allow(clippy::too_many_arguments)]
pub(crate) fn hll_flux_x(
    eta_l: f64,
    u_l: f64,
    v_l: f64,
    b_l: f64,
    eta_r: f64,
    u_r: f64,
    v_r: f64,
    b_r: f64,
    g: f64,
    dry_threshold: f64,
) -> ([f64; 3], [f64; 3]) {
    let b_face = b_l.max(b_r);
    let h_pre_l = (eta_l - b_l).max(0.0);
    let h_pre_r = (eta_r - b_r).max(0.0);
    let mut h_l = (eta_l - b_face).max(0.0);
    let mut h_r = (eta_r - b_face).max(0.0);
    if h_l <= dry_threshold {
        h_l = 0.0;
    }
    if h_r <= dry_threshold {
        h_r = 0.0;
    }
    let (u_l, v_l) = if h_l > 0.0 { (u_l, v_l) } else { (0.0, 0.0) };
    let (u_r, v_r) = if h_r > 0.0 { (u_r, v_r) } else { (0.0, 0.0) };

    let flux_l = [
        h_l * u_l,
        h_l * u_l * u_l + 0.5 * g * h_l * h_l,
        h_l * u_l * v_l,
    ];
    let flux_r = [
        h_r * u_r,
        h_r * u_r * u_r + 0.5 * g * h_r * h_r,
        h_r * u_r * v_r,
    ];
    let u_con_l = [h_l, h_l * u_l, h_l * v_l];
    let u_con_r = [h_r, h_r * u_r, h_r * v_r];

    let c_l = (g * h_l).sqrt();
    let c_r = (g * h_r).sqrt();
    let s_l = (u_l - c_l).min(u_r - c_r);
    let s_r = (u_l + c_l).max(u_r + c_r);

    let mut f = [0.0; 3];
    if h_l == 0.0 && h_r == 0.0 {
        // both dry: zero flux
    } else if s_l >= 0.0 {
        f = flux_l;
    } else if s_r <= 0.0 {
        f = flux_r;
    } else {
        let inv = 1.0 / (s_r - s_l);
        for k in 0..3 {
            f[k] =
                (s_r * flux_l[k] - s_l * flux_r[k] + s_l * s_r * (u_con_r[k] - u_con_l[k])) * inv;
        }
    }

    let mut f_l = f;
    let mut f_r = f;
    f_l[1] += 0.5 * g * (h_pre_l * h_pre_l - h_l * h_l);
    f_r[1] += 0.5 * g * (h_pre_r * h_pre_r - h_r * h_r);
    (f_l, f_r)
}

/// HLL flux for a y-normal face. Same conventions as [`hll_flux_x`], with the normal
/// momentum component in slot 2 and the transverse component in slot 1.
///
/// Terms: PH-05-039
#[allow(clippy::too_many_arguments)]
pub(crate) fn hll_flux_y(
    eta_l: f64,
    u_l: f64,
    v_l: f64,
    b_l: f64,
    eta_r: f64,
    u_r: f64,
    v_r: f64,
    b_r: f64,
    g: f64,
    dry_threshold: f64,
) -> ([f64; 3], [f64; 3]) {
    let b_face = b_l.max(b_r);
    let h_pre_l = (eta_l - b_l).max(0.0);
    let h_pre_r = (eta_r - b_r).max(0.0);
    let mut h_l = (eta_l - b_face).max(0.0);
    let mut h_r = (eta_r - b_face).max(0.0);
    if h_l <= dry_threshold {
        h_l = 0.0;
    }
    if h_r <= dry_threshold {
        h_r = 0.0;
    }
    let (u_l, v_l) = if h_l > 0.0 { (u_l, v_l) } else { (0.0, 0.0) };
    let (u_r, v_r) = if h_r > 0.0 { (u_r, v_r) } else { (0.0, 0.0) };

    // Order: [mass, x-momentum, y-momentum].
    let flux_l = [
        h_l * v_l,
        h_l * u_l * v_l,
        h_l * v_l * v_l + 0.5 * g * h_l * h_l,
    ];
    let flux_r = [
        h_r * v_r,
        h_r * u_r * v_r,
        h_r * v_r * v_r + 0.5 * g * h_r * h_r,
    ];
    let u_con_l = [h_l, h_l * u_l, h_l * v_l];
    let u_con_r = [h_r, h_r * u_r, h_r * v_r];

    let c_l = (g * h_l).sqrt();
    let c_r = (g * h_r).sqrt();
    let s_l = (v_l - c_l).min(v_r - c_r);
    let s_r = (v_l + c_l).max(v_r + c_r);

    let mut f = [0.0; 3];
    if h_l == 0.0 && h_r == 0.0 {
    } else if s_l >= 0.0 {
        f = flux_l;
    } else if s_r <= 0.0 {
        f = flux_r;
    } else {
        let inv = 1.0 / (s_r - s_l);
        for k in 0..3 {
            f[k] =
                (s_r * flux_l[k] - s_l * flux_r[k] + s_l * s_r * (u_con_r[k] - u_con_l[k])) * inv;
        }
    }

    let mut f_l = f;
    let mut f_r = f;
    f_l[2] += 0.5 * g * (h_pre_l * h_pre_l - h_l * h_l);
    f_r[2] += 0.5 * g * (h_pre_r * h_pre_r - h_r * h_r);
    (f_l, f_r)
}
