//! One-dimensional steady Reynolds equation for a rigid, isothermal Newtonian film.
//!
//! Equation (card PH-25-003, eq. 1), with `U_m = (U₁ + U₂)/2` the mean wall speed in
//! the direction of flow (`x`):
//!
//! `d/dx ( h³/(12η) · dp/dx ) = U_m · dh/dx`
//!
//! Integrating once gives a constant volume flux `G`: `h³/(12η) p′ − U_m h = G`. With
//! `p(0) = p(L) = 0`, the flux is fixed by `∫₀ᴸ p′ dx = 0`:
//! `G = −U_m ∫h⁻² dx / ∫h⁻³ dx`. The tests use this semi-analytic form as the reference.
//!
//! Numerical method: second-order finite volume on a uniform grid, with the film
//! thickness evaluated at the cell faces. The resulting tridiagonal system is solved
//! by the Thomas algorithm.
//!
//! Limits: no cavitation model. Negative (sub-ambient) pressures are allowed, so the
//! result is the full-film (Sommerfeld-type) solution. Cavitation boundaries (Swift–Stieber
//! or Elrod) are not implemented. Squeeze motion (`∂h/∂t`) is not included.
//!
//! Terms: PH-25-003

use echo_core::units::{Dim, Length, Pressure, Quantity, Velocity};
use typenum::consts::{N1, P1, Z0};

use crate::tribology::hertz::LinearLoad;

/// Dynamic viscosity `η` (Pa s = kg m⁻¹ s⁻¹).
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Errors of the Reynolds solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReynoldsError {
    /// Length, viscosity or film thickness was not strictly positive, or the grid is too small.
    InvalidInput(&'static str),
}

/// Pressure along the film. Terms: PH-25-003
#[derive(Debug, Clone, PartialEq)]
pub struct FilmPressure {
    /// Node positions `x_i` from `0` to `L`.
    pub positions: Vec<Length>,
    /// Gauge pressure at the nodes (zero at both ends).
    pub pressure: Vec<Pressure>,
    /// Load per unit width `W′ = ∫ p dx` (trapezoid rule on the nodes).
    pub load_per_width: LinearLoad,
}

/// Cavitation treatment of the film. Terms: PH-25-003
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cavitation {
    /// Negative pressures are allowed (full-film solution of the linear system).
    Full,
    /// Swift–Stieber condition as the complementarity problem `p ≥ 0` with the discrete
    /// Reynolds operator, solved by projected Gauss–Seidel (PSOR with ω = 1). In one
    /// dimension this is the variational form of the free-boundary problem; the cavitation
    /// boundary is where `p = 0` and the flux is continuous.
    SwiftStieber,
}

/// Solve the 1D Reynolds equation on `[0, L]` for film thickness `film(x)`, with negative
/// pressures allowed (`Cavitation::Full`). Terms: PH-25-003
///
/// `wall_speeds` is `(U₁, U₂)`, the tangential speeds of the two surfaces in the `x`
/// direction. `nodes` is the number of grid nodes (≥ 3), including the two ends.
pub fn solve_reynolds_1d(
    film: impl Fn(Length) -> Length,
    length: Length,
    viscosity: DynamicViscosity,
    wall_speeds: (Velocity, Velocity),
    nodes: usize,
) -> Result<FilmPressure, ReynoldsError> {
    solve_reynolds_1d_model(
        film,
        length,
        viscosity,
        wall_speeds,
        nodes,
        Cavitation::Full,
    )
}

/// Solve the 1D Reynolds equation with the chosen cavitation model. Terms: PH-25-003
pub fn solve_reynolds_1d_model(
    film: impl Fn(Length) -> Length,
    length: Length,
    viscosity: DynamicViscosity,
    wall_speeds: (Velocity, Velocity),
    nodes: usize,
    cavitation: Cavitation,
) -> Result<FilmPressure, ReynoldsError> {
    if !(length.value() > 0.0 && length.value().is_finite()) {
        return Err(ReynoldsError::InvalidInput("length"));
    }
    if !(viscosity.value() > 0.0 && viscosity.value().is_finite()) {
        return Err(ReynoldsError::InvalidInput("viscosity"));
    }
    if nodes < 3 {
        return Err(ReynoldsError::InvalidInput("nodes"));
    }
    let l = length.value();
    let eta = viscosity.value();
    let u_mean = 0.5 * (wall_speeds.0.value() + wall_speeds.1.value());
    let dx = l / (nodes - 1) as f64;

    let x_nodes: Vec<f64> = (0..nodes).map(|i| i as f64 * dx).collect();
    let h_face: Vec<f64> = (0..nodes - 1)
        .map(|i| {
            let xm = (i as f64 + 0.5) * dx;
            film(Length::new(xm)).value()
        })
        .collect();
    if h_face.iter().any(|h| !(h.is_finite() && *h > 0.0)) {
        return Err(ReynoldsError::InvalidInput("film thickness"));
    }
    let cube: Vec<f64> = h_face.iter().map(|h| h * h * h).collect();

    // Interior unknowns p_1 .. p_{N-2}. Equation at node i (flux form, multiplied by 12ηdx²):
    //   H_e (p_{i+1} − p_i) − H_w (p_i − p_{i−1}) = 12 η dx U_m (h_e − h_w)
    // with H = h³ at the faces. Boundary values p_0 = p_{N−1} = 0.
    let n_int = nodes - 2;
    let mut sub = vec![0.0; n_int];
    let mut diag = vec![0.0; n_int];
    let mut sup = vec![0.0; n_int];
    let mut rhs = vec![0.0; n_int];
    for k in 0..n_int {
        let i = k + 1; // node index
        let h_w_face = i - 1;
        let h_e_face = i;
        let hw3 = cube[h_w_face];
        let he3 = cube[h_e_face];
        sub[k] = hw3;
        diag[k] = -(hw3 + he3);
        sup[k] = he3;
        rhs[k] = 12.0 * eta * dx * u_mean * (h_face[h_e_face] - h_face[h_w_face]);
    }
    let p_int = match cavitation {
        Cavitation::Full => {
            // Thomas algorithm.
            for k in 1..n_int {
                let m = sub[k] / diag[k - 1];
                diag[k] -= m * sup[k - 1];
                rhs[k] -= m * rhs[k - 1];
            }
            let mut p = vec![0.0; n_int];
            p[n_int - 1] = rhs[n_int - 1] / diag[n_int - 1];
            for k in (0..n_int - 1).rev() {
                p[k] = (rhs[k] - sup[k] * p[k + 1]) / diag[k];
            }
            p
        }
        Cavitation::SwiftStieber => {
            // Projected Gauss–Seidel for: p_k ≥ 0, residual_k ≥ 0 with complementarity.
            // Row k: −(H_w+H_e) p_k + H_w p_{k−1} + H_e p_{k+1} = rhs_k (the stored `diag` is
            // the negative of the coefficient, so the update is p_k = max(0, (H_w p_{k−1} +
            // H_e p_{k+1} − rhs_k)/(H_w + H_e))).
            let mut p = vec![0.0; n_int];
            let mut converged = false;
            for _ in 0..2_000_000 {
                let mut max_change = 0.0_f64;
                let mut max_p = 0.0_f64;
                for k in 0..n_int {
                    let left = if k > 0 { p[k - 1] } else { 0.0 };
                    let right = if k + 1 < n_int { p[k + 1] } else { 0.0 };
                    let denom = -diag[k];
                    let candidate = ((sub[k] * left + sup[k] * right) - rhs[k]) / denom;
                    let new = candidate.max(0.0);
                    max_change = max_change.max((new - p[k]).abs());
                    max_p = max_p.max(new.abs());
                    p[k] = new;
                }
                if max_change <= 1e-12 * max_p.max(1.0) {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(ReynoldsError::InvalidInput(
                    "cavitation iteration did not converge",
                ));
            }
            p
        }
    };

    let mut pressure = vec![0.0; nodes];
    pressure[1..nodes - 1].copy_from_slice(&p_int);

    let mut load = 0.0;
    for i in 0..nodes - 1 {
        load += 0.5 * (pressure[i] + pressure[i + 1]) * dx;
    }

    Ok(FilmPressure {
        positions: x_nodes.into_iter().map(Length::new).collect(),
        pressure: pressure.into_iter().map(Pressure::new).collect(),
        load_per_width: LinearLoad::new(load),
    })
}
