//! Exact Riemann solver for the one-dimensional ideal-gas Euler equations.
//!
//! Terms: PH-05-012, PH-05-015, PH-05-016
//!
//! Based on the standard pressure-function iteration described in Toro,
//! *Riemann Solvers and Numerical Methods for Fluid Dynamics* (1999), chapter 4.
//! The equations are the Rankine-Hugoniot relations and isentropic rarefaction
//! relations for a calorically perfect gas. Both initial states use the same
//! `gamma` and `R_s` (as required by T-0236 for the shock-tube tests).

use echo_core::units::{Density, Pressure, Velocity};

use super::{CompressibleError, IdealGas, State1D, require_positive};

/// Type of a nonlinear wave in the exact Riemann solution.
///
/// Terms: PH-05-015, PH-05-016
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveKind {
    /// Compressive shock.
    Shock,
    /// Isentropic rarefaction fan.
    Rarefaction,
}

/// Exact self-similar solution of a one-dimensional Riemann problem.
///
/// Terms: PH-05-012, PH-05-015, PH-05-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactRiemannSolution {
    gas: IdealGas,
    left: State1D,
    right: State1D,
    pressure_star: Pressure,
    velocity_star: Velocity,
    density_star_left: Density,
    density_star_right: Density,
    left_wave: WaveKind,
    right_wave: WaveKind,
    vacuum: bool,
    // Speeds needed for sampling.
    left_head_or_shock: f64,
    left_tail_or_star: f64,
    right_head_or_shock: f64,
    right_tail_or_star: f64,
    a_left: f64,
    a_right: f64,
    u_star: f64,
    p_star: f64,
}

/// Pressure function `f_K(p)` and its derivative for one side.
fn pressure_function(gamma: f64, rho_k: f64, p_k: f64, a_k: f64, p: f64) -> (f64, f64) {
    if p > p_k {
        let a = 2.0 / ((gamma + 1.0) * rho_k);
        let b = (gamma - 1.0) / (gamma + 1.0) * p_k;
        let q = (a / (p + b)).sqrt();
        let f = (p - p_k) * q;
        let df = q * (1.0 - (p - p_k) / (2.0 * (p + b)));
        (f, df)
    } else {
        if p <= 0.0 {
            return (-2.0 * a_k / (gamma - 1.0), f64::INFINITY);
        }
        let exponent = (gamma - 1.0) / (2.0 * gamma);
        let f = 2.0 * a_k / (gamma - 1.0) * ((p / p_k).powf(exponent) - 1.0);
        let df = (p / p_k).powf(-(gamma + 1.0) / (2.0 * gamma)) / (rho_k * a_k);
        (f, df)
    }
}

/// Computes the exact Riemann solution for `left` and `right` states.
///
/// Both states must have positive density and pressure. Vacuum formation is
/// detected and represented with `vacuum = true`, zero star pressure and zero
/// star density.
///
/// Terms: PH-05-012, PH-05-015
pub fn exact_riemann(
    gas: &IdealGas,
    left: State1D,
    right: State1D,
) -> Result<ExactRiemannSolution, CompressibleError> {
    let [rho_l, u_l, p_l] = left.raw();
    let [rho_r, u_r, p_r] = right.raw();
    let rho_l = require_positive(rho_l, "left density")?;
    let rho_r = require_positive(rho_r, "right density")?;
    let p_l = require_positive(p_l, "left pressure")?;
    let p_r = require_positive(p_r, "right pressure")?;
    if !u_l.is_finite() || !u_r.is_finite() {
        return Err(CompressibleError::InvalidInput {
            quantity: "velocity",
            reason: "must be finite",
        });
    }
    let g = gas.gamma;
    let a_l = (g * p_l / rho_l).sqrt();
    let a_r = (g * p_r / rho_r).sqrt();
    let (f_zero_l, _) = pressure_function(g, rho_l, p_l, a_l, 0.0);
    let (f_zero_r, _) = pressure_function(g, rho_r, p_r, a_r, 0.0);
    let sound_sum = f_zero_l + f_zero_r + (u_r - u_l);

    if sound_sum >= 0.0 {
        // Vacuum is created between the two rarefactions.
        let u_star_l = u_l + 2.0 * a_l / (g - 1.0);
        let u_star_r = u_r - 2.0 * a_r / (g - 1.0);
        return Ok(ExactRiemannSolution {
            gas: *gas,
            left,
            right,
            pressure_star: Pressure::new(0.0),
            velocity_star: Velocity::new(0.0),
            density_star_left: Density::new(0.0),
            density_star_right: Density::new(0.0),
            left_wave: WaveKind::Rarefaction,
            right_wave: WaveKind::Rarefaction,
            vacuum: true,
            left_head_or_shock: u_l - a_l,
            left_tail_or_star: u_star_l,
            right_head_or_shock: u_r + a_r,
            right_tail_or_star: u_star_r,
            a_left: a_l,
            a_right: a_r,
            u_star: 0.5 * (u_star_l + u_star_r),
            p_star: 0.0,
        });
    }

    let f = |p: f64| -> f64 {
        let (fl, _) = pressure_function(g, rho_l, p_l, a_l, p);
        let (fr, _) = pressure_function(g, rho_r, p_r, a_r, p);
        fl + fr + (u_r - u_l)
    };
    let df = |p: f64| -> f64 {
        let (_, dfl) = pressure_function(g, rho_l, p_l, a_l, p);
        let (_, dfr) = pressure_function(g, rho_r, p_r, a_r, p);
        dfl + dfr
    };

    let mut lo = 0.0;
    let mut hi = p_l.max(p_r);
    while f(hi) <= 0.0 {
        lo = hi;
        hi *= 2.0;
        if !hi.is_finite() || hi > 1.0e300 {
            return Err(CompressibleError::NotConverged {
                procedure: "exact Riemann star pressure",
            });
        }
    }
    let acoustic = 0.5 * (rho_l * a_l + rho_r * a_r);
    let guess = 0.5 * (p_l + p_r) - 0.5 * (u_r - u_l) * acoustic;
    let mut p = if guess > lo && guess < hi {
        guess
    } else {
        0.5 * (lo + hi)
    };
    for _ in 0..200 {
        let fp = f(p);
        if fp > 0.0 {
            hi = p;
        } else {
            lo = p;
        }
        if hi - lo <= 1.0e-15 * hi.max(1.0e-300) {
            break;
        }
        let slope = df(p);
        let mut candidate = if slope > 0.0 && slope.is_finite() {
            p - fp / slope
        } else {
            f64::NAN
        };
        if !(candidate > lo && candidate < hi) {
            candidate = 0.5 * (lo + hi);
        }
        p = candidate;
    }
    let p_star = 0.5 * (lo + hi);
    let p_star = if p_star > 0.0 {
        p_star
    } else {
        return Err(CompressibleError::NonPhysicalState {
            operation: "exact Riemann star pressure",
        });
    };

    let left_wave = if p_star > p_l {
        WaveKind::Shock
    } else {
        WaveKind::Rarefaction
    };
    let right_wave = if p_star > p_r {
        WaveKind::Shock
    } else {
        WaveKind::Rarefaction
    };

    let (f_left_star, _) = pressure_function(g, rho_l, p_l, a_l, p_star);
    let u_star = 0.5 * ((u_l - f_left_star) + f_right_side(g, rho_r, p_r, a_r, p_star, u_r));

    let (rho_star_l, _, left_head, left_tail) =
        star_and_wave_speeds(g, rho_l, u_l, p_l, a_l, p_star, u_star, left_wave, true);
    let (rho_star_r, _, right_head, right_tail) =
        star_and_wave_speeds(g, rho_r, u_r, p_r, a_r, p_star, u_star, right_wave, false);

    Ok(ExactRiemannSolution {
        gas: *gas,
        left,
        right,
        pressure_star: Pressure::new(p_star),
        velocity_star: Velocity::new(u_star),
        density_star_left: Density::new(rho_star_l),
        density_star_right: Density::new(rho_star_r),
        left_wave,
        right_wave,
        vacuum: false,
        left_head_or_shock: left_head,
        left_tail_or_star: left_tail,
        right_head_or_shock: right_head,
        right_tail_or_star: right_tail,
        a_left: a_l,
        a_right: a_r,
        u_star,
        p_star,
    })
}

fn f_right_side(gamma: f64, rho: f64, p: f64, a: f64, p_star: f64, u: f64) -> f64 {
    let (f, _) = pressure_function(gamma, rho, p, a, p_star);
    u + f
}

#[allow(clippy::too_many_arguments)]
fn star_and_wave_speeds(
    gamma: f64,
    rho: f64,
    u: f64,
    p: f64,
    a: f64,
    p_star: f64,
    u_star: f64,
    wave: WaveKind,
    left_side: bool,
) -> (f64, f64, f64, f64) {
    let ratio = p_star / p;
    match wave {
        WaveKind::Shock => {
            let rho_star = rho * (ratio + (gamma - 1.0) / (gamma + 1.0))
                / (((gamma - 1.0) / (gamma + 1.0)) * ratio + 1.0);
            let shock_mach_factor =
                (((gamma + 1.0) / (2.0 * gamma)) * ratio + (gamma - 1.0) / (2.0 * gamma)).sqrt();
            if left_side {
                let s = u - a * shock_mach_factor;
                (rho_star, 0.0, s, 0.0)
            } else {
                let s = u + a * shock_mach_factor;
                (rho_star, 0.0, s, 0.0)
            }
        }
        WaveKind::Rarefaction => {
            let rho_star = rho * ratio.powf(1.0 / gamma);
            let a_star = a * ratio.powf((gamma - 1.0) / (2.0 * gamma));
            if left_side {
                let head = u - a;
                let tail = u_star - a_star;
                (rho_star, a_star, head, tail)
            } else {
                let head = u + a;
                let tail = u_star + a_star;
                (rho_star, a_star, head, tail)
            }
        }
    }
}

impl ExactRiemannSolution {
    /// Star-region pressure `p*`.
    ///
    /// Terms: PH-05-012, PH-05-015
    #[must_use]
    pub fn pressure_star(&self) -> Pressure {
        self.pressure_star
    }

    /// Contact velocity `u*`.
    ///
    /// Terms: PH-05-012, PH-05-015
    #[must_use]
    pub fn velocity_star(&self) -> Velocity {
        self.velocity_star
    }

    /// Star-region density on the left of the contact.
    ///
    /// Terms: PH-05-012, PH-05-015
    #[must_use]
    pub fn density_star_left(&self) -> Density {
        self.density_star_left
    }

    /// Star-region density on the right of the contact.
    ///
    /// Terms: PH-05-012, PH-05-015
    #[must_use]
    pub fn density_star_right(&self) -> Density {
        self.density_star_right
    }

    /// Left nonlinear wave kind.
    ///
    /// Terms: PH-05-015, PH-05-016
    #[must_use]
    pub fn left_wave(&self) -> WaveKind {
        self.left_wave
    }

    /// Right nonlinear wave kind.
    ///
    /// Terms: PH-05-015, PH-05-016
    #[must_use]
    pub fn right_wave(&self) -> WaveKind {
        self.right_wave
    }

    /// Whether the solution contains a vacuum region.
    ///
    /// Terms: PH-05-016
    #[must_use]
    pub fn has_vacuum(&self) -> bool {
        self.vacuum
    }

    /// Samples the solution at similarity coordinate `xi = x / t` (m/s).
    ///
    /// In a vacuum region the returned density and pressure are zero.
    ///
    /// Terms: PH-05-012, PH-05-015
    #[must_use]
    pub fn sample(&self, xi: Velocity) -> State1D {
        let x = xi.value();
        let g = self.gas.gamma;
        let [rho_l, u_l, p_l] = self.left.raw();
        let [rho_r, u_r, p_r] = self.right.raw();

        if self.vacuum {
            if x <= self.left_head_or_shock {
                return self.left;
            }
            if x <= self.left_tail_or_star {
                let a = 2.0 / (g + 1.0) * (self.a_left + 0.5 * (g - 1.0) * (u_l - x));
                let u = 2.0 / (g + 1.0) * (self.a_left + 0.5 * (g - 1.0) * u_l + x);
                let rho = rho_l * (a / self.a_left).powf(2.0 / (g - 1.0));
                let p = p_l * (a / self.a_left).powf(2.0 * g / (g - 1.0));
                return State1D::new(Density::new(rho), Velocity::new(u), Pressure::new(p));
            }
            if x >= self.right_head_or_shock {
                return self.right;
            }
            if x >= self.right_tail_or_star {
                let a = 2.0 / (g + 1.0) * (self.a_right - 0.5 * (g - 1.0) * (u_r - x));
                let u = 2.0 / (g + 1.0) * (-self.a_right + 0.5 * (g - 1.0) * u_r + x);
                let rho = rho_r * (a / self.a_right).powf(2.0 / (g - 1.0));
                let p = p_r * (a / self.a_right).powf(2.0 * g / (g - 1.0));
                return State1D::new(Density::new(rho), Velocity::new(u), Pressure::new(p));
            }
            return State1D::new(Density::new(0.0), Velocity::new(0.0), Pressure::new(0.0));
        }

        if x <= self.u_star {
            match self.left_wave {
                WaveKind::Shock => {
                    if x <= self.left_head_or_shock {
                        self.left
                    } else {
                        State1D::new(
                            self.density_star_left,
                            self.velocity_star,
                            self.pressure_star,
                        )
                    }
                }
                WaveKind::Rarefaction => {
                    if x <= self.left_head_or_shock {
                        self.left
                    } else if x >= self.left_tail_or_star {
                        State1D::new(
                            self.density_star_left,
                            self.velocity_star,
                            self.pressure_star,
                        )
                    } else {
                        let a = 2.0 / (g + 1.0) * (self.a_left + 0.5 * (g - 1.0) * (u_l - x));
                        let u = 2.0 / (g + 1.0) * (self.a_left + 0.5 * (g - 1.0) * u_l + x);
                        let rho = rho_l * (a / self.a_left).powf(2.0 / (g - 1.0));
                        let p = p_l * (a / self.a_left).powf(2.0 * g / (g - 1.0));
                        State1D::new(Density::new(rho), Velocity::new(u), Pressure::new(p))
                    }
                }
            }
        } else {
            match self.right_wave {
                WaveKind::Shock => {
                    if x >= self.right_head_or_shock {
                        self.right
                    } else {
                        State1D::new(
                            self.density_star_right,
                            self.velocity_star,
                            self.pressure_star,
                        )
                    }
                }
                WaveKind::Rarefaction => {
                    if x >= self.right_head_or_shock {
                        self.right
                    } else if x <= self.right_tail_or_star {
                        State1D::new(
                            self.density_star_right,
                            self.velocity_star,
                            self.pressure_star,
                        )
                    } else {
                        let a = 2.0 / (g + 1.0) * (self.a_right - 0.5 * (g - 1.0) * (u_r - x));
                        let u = 2.0 / (g + 1.0) * (-self.a_right + 0.5 * (g - 1.0) * u_r + x);
                        let rho = rho_r * (a / self.a_right).powf(2.0 / (g - 1.0));
                        let p = p_r * (a / self.a_right).powf(2.0 * g / (g - 1.0));
                        State1D::new(Density::new(rho), Velocity::new(u), Pressure::new(p))
                    }
                }
            }
        }
    }
}
