//! Mueller matrices (real 4×4, acting on Stokes vectors) and basic optical elements.
//!
//! Element matrices are written in the element's own frame, with its fast or transmission axis
//! on the S1 axis. Use [`Mueller::rotated`] to place an element at an arbitrary angle.
//!
//! Sign conventions (see also [`super::stokes`]):
//! - A retarder with retardance `δ > 0` and fast axis at `0` maps `(S2, S3)` by a rotation of
//!   `δ`. With the fast axis at `+45°` and `δ = +π/2`, horizontal light becomes right-handed
//!   circular (`S3 = +S0`).
//! - The reflection matrix is written in the (p, s) basis of the plane of incidence, with p on S1.
//!   The caller must rotate the Stokes vector into that basis first.
//!
//! Terms: PH-08-033, PH-08-036, PH-08-037

use super::stokes::Stokes;

/// Real 4×4 Mueller matrix acting on `[S0, S1, S2, S3]`.
///
/// Terms: PH-08-033
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mueller {
    /// Row-major matrix entries: `m[row][col]`.
    pub m: [[f64; 4]; 4],
}

/// Frame rotation Mueller matrix: `(S1, S2)` rotated by `2·angle_rad`, `S0` and `S3` unchanged.
///
/// Converts components from the global frame to a frame rotated by `angle_rad` about the
/// propagation axis. This is the same matrix used by [`Stokes::rotate_frame`].
///
/// Terms: PH-08-033
pub fn frame_rotation(angle_rad: f64) -> Mueller {
    let (s, c) = (2.0 * angle_rad).sin_cos();
    Mueller::from_rows([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c, s, 0.0],
        [0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

impl Mueller {
    /// Builds a matrix from rows.
    pub fn from_rows(m: [[f64; 4]; 4]) -> Self {
        Self { m }
    }

    /// Identity matrix (no change to the light).
    pub fn identity() -> Self {
        Self::from_rows([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// Matrix product `self · rhs`.
    pub fn matmul(&self, rhs: &Self) -> Self {
        let mut out = [[0.0; 4]; 4];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = (0..4).map(|k| self.m[i][k] * rhs.m[k][j]).sum();
            }
        }
        Self::from_rows(out)
    }

    /// Composition in light-path order: light passes `self` first, then `next`.
    pub fn then(&self, next: &Self) -> Self {
        next.matmul(self)
    }

    /// Transpose of the matrix.
    pub fn transpose(&self) -> Self {
        let mut out = [[0.0; 4]; 4];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = self.m[j][i];
            }
        }
        Self::from_rows(out)
    }

    /// Applies the matrix to raw components `[S0, S1, S2, S3]`.
    pub fn apply_components(&self, v: &[f64; 4]) -> [f64; 4] {
        let mut out = [0.0; 4];
        for (i, entry) in out.iter_mut().enumerate() {
            *entry = (0..4).map(|k| self.m[i][k] * v[k]).sum();
        }
        out
    }

    /// Applies the matrix to a Stokes vector. The output keeps the input's frame.
    pub fn apply(&self, s: &Stokes) -> Stokes {
        Stokes::new(self.apply_components(&s.s), s.frame)
    }

    /// The element with its axis rotated by `angle_rad` about the propagation direction.
    ///
    /// Computes `R(θ)ᵀ · M · R(θ)` where `R(θ)` is [`frame_rotation`].
    pub fn rotated(&self, angle_rad: f64) -> Self {
        let r = frame_rotation(angle_rad);
        r.transpose().matmul(self).matmul(&r)
    }

    /// Ideal linear polarizer with transmission axis at `angle_rad` from the reference axis.
    ///
    /// Gives the Malus law `I = ½·cos²θ` for unpolarized input (Malus 1809, Goldstein §6).
    ///
    /// Terms: PH-08-033
    pub fn ideal_linear_polarizer(angle_rad: f64) -> Self {
        let (s2, c2) = (2.0 * angle_rad).sin_cos();
        Self::from_rows([
            [0.5, 0.5 * c2, 0.5 * s2, 0.0],
            [0.5 * c2, 0.5 * c2 * c2, 0.5 * c2 * s2, 0.0],
            [0.5 * s2, 0.5 * c2 * s2, 0.5 * s2 * s2, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
    }

    /// Linear retarder (phase plate) with retardance `retardance_rad` and fast axis at `fast_axis_rad`.
    ///
    /// A quarter-wave plate is `retardance_rad = π/2`.
    ///
    /// Terms: PH-08-036, PH-08-037
    pub fn linear_retarder(retardance_rad: f64, fast_axis_rad: f64) -> Self {
        let (s, c) = retardance_rad.sin_cos();
        Self::from_rows([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, c, s],
            [0.0, 0.0, -s, c],
        ])
        .rotated(fast_axis_rad)
    }

    /// Optical rotator: rotates the polarization azimuth by `angle_rad` (optical activity).
    ///
    /// The azimuth changes by `+angle_rad`, so this equals `frame_rotation(-angle_rad)`.
    pub fn optical_rotator(angle_rad: f64) -> Self {
        frame_rotation(-angle_rad)
    }

    /// Ideal (complete) depolarizer: output is unpolarized with the input intensity.
    ///
    /// Terms: PH-08-033
    pub fn ideal_depolarizer() -> Self {
        Self::from_rows([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
    }

    /// Mueller matrix of a reflection with complex amplitude coefficients `r_p`, `r_s`.
    ///
    /// The amplitudes are the coefficients of the time factor `exp(−iωt)` (the convention of
    /// [`crate::polarization`] and `echo_optmat::fresnel`), written in the (e₁, e₂) basis
    /// of the vertex (ADR-0005 §1). Same as [`Mueller::jones_diagonal`].
    ///
    /// Terms: PH-08-033, PH-08-036, PH-08-037
    pub fn reflection(r_p: (f64, f64), r_s: (f64, f64)) -> Self {
        Self::jones_diagonal(r_p, r_s)
    }

    /// Mueller matrix of the Jones matrix `diag(a, b)` in the (e₁, e₂) basis of the vertex.
    ///
    /// `a` and `b` are `(re, im)` pairs of complex amplitudes, with the time factor
    /// `exp(−iωt)` (ADR-0005 §1). With `c = a·b*` the Stokes transformation is
    /// `S2' = Re(c) S2 − Im(c) S3`, `S3' = Im(c) S2 + Re(c) S3` (ADR-0005 §1, Jones → Mueller).
    /// The same matrix serves reflection (`a = r_p`, `b = r_s`) and transmission (`a = t_p`,
    /// `b = t_s`), up to the scalar flux factor, which the caller applies.
    ///
    /// Terms: PH-08-033, PH-08-036, PH-08-037
    pub fn jones_diagonal(a: (f64, f64), b: (f64, f64)) -> Self {
        let a2 = a.0 * a.0 + a.1 * a.1;
        let b2 = b.0 * b.0 + b.1 * b.1;
        // c = a·b* = Re(c) + i Im(c)
        let re = a.0 * b.0 + a.1 * b.1;
        let im = a.1 * b.0 - a.0 * b.1;
        Self::from_rows([
            [0.5 * (a2 + b2), 0.5 * (a2 - b2), 0.0, 0.0],
            [0.5 * (a2 - b2), 0.5 * (a2 + b2), 0.0, 0.0],
            [0.0, 0.0, re, -im],
            [0.0, 0.0, im, re],
        ])
    }
}
