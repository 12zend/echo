//! Free square thin plate (Kirchhoff theory): Rayleigh–Ritz modes for the Chladni figures.
//!
//! The plate has side `a`, flexural rigidity D = E h³ / (12 (1 − ν²)) and areal density ρh.
//! The non-dimensional eigenvalue is λ² = ω a² sqrt(ρh / D) (the usual convention for free
//! square plates). The basis is the tensor product of Legendre polynomials P_i(2x−1) P_j(2y−1),
//! so the rigid-body modes (constant, x, y) lie exactly in the span.
//!
//! Energy form (Kirchhoff plate, free edges, no constraints):
//! U = D/2 ∫ [(Δw)² − 2(1 − ν)(w_xx w_yy − w_xy²)] dA, T = ρh/2 ∫ w² dA.
//!
//! Terms: PH-17-037

use echo_core::units::{Dim, Frequency, Length, Quantity};
use typenum::consts::{N2, P1, P2, Z0};

use super::AreaDensity;
use super::linalg::jacobi_symmetric;

/// Flexural rigidity D (N m = kg m² s⁻²). Terms: PH-17-037
pub type FlexuralRigidity<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Eigen-solution of the free square plate on the unit square (a = 1).
///
/// `lambda_sq[k]` is the non-dimensional λ² of mode `k` (ascending). `coeffs[k]` are the
/// Legendre coefficients of that mode, in the basis index `i * (order + 1) + j`.
///
/// Terms: PH-17-037
#[derive(Debug, Clone)]
pub struct FreeSquarePlate {
    order: usize,
    /// Non-dimensional eigenvalues λ² = ω a² sqrt(ρh/D), ascending.
    pub lambda_sq: Vec<f64>,
    coeffs: Vec<Vec<f64>>,
}

impl FreeSquarePlate {
    /// Solves the Ritz problem with Legendre polynomials up to `order` in each direction.
    ///
    /// `poisson` is ν (dimensionless, 0 ≤ ν < 0.5). Returns all eigenpairs of the basis.
    ///
    /// # Panics
    /// Panics if `order < 2` or `poisson` is outside [0, 0.5).
    pub fn solve(order: usize, poisson: f64) -> Self {
        assert!(order >= 2, "order must be >= 2");
        assert!((0.0..0.5).contains(&poisson), "poisson must be in [0, 0.5)");
        let p = order;
        let np = p + 1;
        let nb = np * np;
        let q = p + 2;
        let (nodes, weights) = gauss_legendre(q);
        // 1-D basis values on the Gauss points, mapped from [-1, 1] to [0, 1]:
        // f_n(x) = P_n(2x − 1), f' = 2 P', f'' = 4 P''.
        let mut f = vec![vec![0.0; q]; np];
        let mut f1 = vec![vec![0.0; q]; np];
        let mut f2 = vec![vec![0.0; q]; np];
        for (k, &t) in nodes.iter().enumerate() {
            let (pn, dpn, d2pn) = legendre_all(p, t);
            for n in 0..np {
                f[n][k] = pn[n];
                f1[n][k] = 2.0 * dpn[n];
                f2[n][k] = 4.0 * d2pn[n];
            }
        }
        let mut b = vec![vec![0.0; nb]; nb];
        let mut m = vec![vec![0.0; nb]; nb];
        let mut phi = vec![0.0; nb];
        let mut phi_xx = vec![0.0; nb];
        let mut phi_yy = vec![0.0; nb];
        let mut phi_xy = vec![0.0; nb];
        let nu = poisson;
        for kx in 0..q {
            for ky in 0..q {
                // Gauss weights on [0, 1]².
                let w = 0.25 * weights[kx] * weights[ky];
                for ix in 0..np {
                    for iy in 0..np {
                        let a = ix * np + iy;
                        phi[a] = f[ix][kx] * f[iy][ky];
                        phi_xx[a] = f2[ix][kx] * f[iy][ky];
                        phi_yy[a] = f[ix][kx] * f2[iy][ky];
                        phi_xy[a] = f1[ix][kx] * f1[iy][ky];
                    }
                }
                for a in 0..nb {
                    let lap_a = phi_xx[a] + phi_yy[a];
                    for c in 0..nb {
                        let lap_c = phi_xx[c] + phi_yy[c];
                        // Symmetric bilinear form of the Kirchhoff energy (see module docs).
                        b[a][c] += w
                            * (lap_a * lap_c
                                - (1.0 - nu) * (phi_xx[a] * phi_yy[c] + phi_yy[a] * phi_xx[c])
                                + 2.0 * (1.0 - nu) * phi_xy[a] * phi_xy[c]);
                        m[a][c] += w * phi[a] * phi[c];
                    }
                }
            }
        }
        // Cholesky factor of M = L Lᵀ.
        let mut l = vec![vec![0.0; nb]; nb];
        for i in 0..nb {
            for j in 0..=i {
                let dot: f64 = l[i][..j].iter().zip(&l[j][..j]).map(|(x, y)| x * y).sum();
                let s = m[i][j] - dot;
                if i == j {
                    l[i][i] = s.sqrt();
                } else {
                    l[i][j] = s / l[j][j];
                }
            }
        }
        // C = L⁻¹ B L⁻ᵀ, computed as L⁻¹ (L⁻¹ B)ᵀ because B is symmetric.
        let y = forward_solve_columns(&l, &b);
        let yt = transpose(&y);
        let c = forward_solve_columns(&l, &yt);
        let (vals, vecs) = jacobi_symmetric(c);
        // Mode shapes: a = L⁻ᵀ v.
        let coeffs: Vec<Vec<f64>> = (0..nb)
            .map(|k| {
                let v: Vec<f64> = vecs.iter().map(|row| row[k]).collect();
                backward_solve_transpose(&l, &v)
            })
            .collect();
        // The eigenvalues μ of B a = μ M a satisfy ω² = D μ / (ρh) with a = 1, so λ² = √μ.
        let lambda_sq = vals.iter().map(|&mu| mu.max(0.0).sqrt()).collect();
        Self {
            order: p,
            lambda_sq,
            coeffs,
        }
    }

    /// Transverse deflection of mode `k` at (x, y) on the unit square (arbitrary amplitude).
    ///
    /// Terms: PH-17-037
    pub fn deflection(&self, k: usize, x: f64, y: f64) -> f64 {
        let np = self.order + 1;
        let tx = 2.0 * x - 1.0;
        let ty = 2.0 * y - 1.0;
        let (px, _, _) = legendre_all(self.order, tx);
        let (py, _, _) = legendre_all(self.order, ty);
        self.coeffs[k]
            .iter()
            .enumerate()
            .map(|(idx, c)| c * px[idx / np] * py[idx % np])
            .sum()
    }

    /// Frequency of mode `k` for a plate of side `side`, flexural rigidity `d`, and areal density `rho_h`.
    ///
    /// ω = λ²/a² · sqrt(D / (ρh)). Terms: PH-17-037
    pub fn frequency(
        &self,
        k: usize,
        side: Length,
        d: FlexuralRigidity,
        rho_h: AreaDensity,
    ) -> Frequency {
        let a = side.value();
        let omega = self.lambda_sq[k] / (a * a) * (d.value() / rho_h.value()).sqrt();
        Frequency::new(omega / (2.0 * std::f64::consts::PI))
    }
}

/// Gauss–Legendre nodes and weights on [−1, 1] for `n` points (Newton iteration).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (p, d, _) = legendre_all(n, x);
            let dx = p[n] / d[n];
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let (_, d, _) = legendre_all(n, x);
        nodes.push(x);
        // Standard Gauss–Legendre weight: w = 2 / ((1 − x²) P_n'(x)²).
        weights.push(2.0 / ((1.0 - x * x) * d[n] * d[n]));
    }
    (nodes, weights)
}

/// P_n(t), P_n'(t), P_n''(t) for n = 0..=n_max, valid for |t| < 1 (the derivatives use the
/// Legendre equation, which is singular at the ends).
fn legendre_all(n_max: usize, t: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut p = vec![0.0; n_max + 1];
    p[0] = 1.0;
    if n_max >= 1 {
        p[1] = t;
    }
    for n in 1..n_max {
        let nf = n as f64;
        p[n + 1] = ((2.0 * nf + 1.0) * t * p[n] - nf * p[n - 1]) / (nf + 1.0);
    }
    let denom = 1.0 - t * t;
    let mut dp = vec![0.0; n_max + 1];
    let mut d2p = vec![0.0; n_max + 1];
    for n in 1..=n_max {
        let nf = n as f64;
        dp[n] = nf * (p[n - 1] - t * p[n]) / denom;
        d2p[n] = (2.0 * t * dp[n] - nf * (nf + 1.0) * p[n]) / denom;
    }
    (p, dp, d2p)
}

/// Solves L Y = B column by column (L lower triangular).
fn forward_solve_columns(l: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = l.len();
    let mut out = vec![vec![0.0; n]; n];
    for col in 0..n {
        for i in 0..n {
            let mut s = b[i][col];
            for k in 0..i {
                s -= l[i][k] * out[k][col];
            }
            out[i][col] = s / l[i][i];
        }
    }
    out
}

/// Solves Lᵀ a = v for a (L lower triangular).
fn backward_solve_transpose(l: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let n = l.len();
    let mut a = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = v[i];
        for k in (i + 1)..n {
            s -= l[k][i] * a[k];
        }
        a[i] = s / l[i][i];
    }
    a
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    (0..n).map(|i| (0..n).map(|j| a[j][i]).collect()).collect()
}
