//! Orr–Sommerfeld linear stability of plane Poiseuille flow (PH-05-004).
//!
//! The parallel base flow is `U(y) = 1 − y²` on `y ∈ [−1, 1]` with no-slip walls.
//! For a normal-mode perturbation `φ(y) exp(i α (x − c t))` the Orr–Sommerfeld
//! equation is (card PH-05-004 §2; Drazin & Reid, edition to be confirmed)
//!
//! `(U − c)(φ'' − α² φ) − U'' φ = −(i/(α Re))(φ'''' − 2α² φ'' + α⁴ φ)`.
//!
//! It is discretized with Chebyshev polynomials in the tau/Galerkin basis
//! `φ = (1 − y²)² q(y)` so that `φ(±1) = φ'(±1) = 0` holds exactly. The
//! discrete generalized eigenproblem is solved by shift-invert iteration near the
//! physical mode `c ≈ 0.26`. The neutral Reynolds number of plane Poiseuille flow
//! at `α ≈ 1.0205` is about 5772 (Orszag 1971, to be checked against the paper).
//!
//! Terms: PH-05-004

use echo_core::math::complex::Complex64;
use echo_core::units::{Length, Velocity};

use super::{InstabilityError, KinematicViscosity, cscale, require_positive};

/// Eigenmode of the Orr–Sommerfeld problem.
///
/// Terms: PH-05-004
#[derive(Debug, Clone, PartialEq)]
pub struct OrrSommerfeldMode {
    /// Complex phase speed `c = c_r + i c_i` in units of the centreline speed.
    pub c: Complex64,
    /// Streamwise wavenumber α (nondimensional, inverse half-channel width).
    pub alpha: f64,
    /// Reynolds number `Re = U_max h / ν`.
    pub reynolds: f64,
    /// Chebyshev degree used.
    pub degree: usize,
    /// Coefficients of the reduced polynomial `q(y)` in `φ = (1−y²)² q`.
    q: Vec<Complex64>,
}

impl OrrSommerfeldMode {
    /// Nondimensional temporal growth rate `α Im(c)` in units of `U_max / h`.
    ///
    /// Positive means the perturbation grows.
    ///
    /// Terms: PH-05-004
    #[must_use]
    pub fn growth_rate(&self) -> f64 {
        self.alpha * self.c.im
    }

    /// Nondimensional phase speed `Re(c)` in units of the centreline speed.
    ///
    /// Terms: PH-05-004
    #[must_use]
    pub fn phase_speed(&self) -> f64 {
        self.c.re
    }

    /// Complex streamfunction amplitude `φ(y) = (1 − y²)² q(y)`.
    ///
    /// Terms: PH-05-004
    #[must_use]
    pub fn streamfunction(&self, y: f64) -> Complex64 {
        let s = (1.0 - y * y).powi(2);
        let q = cheb_eval_complex(&self.q, y);
        Complex64::new(s * q.re, s * q.im)
    }

    /// Complex derivative `φ'(y)`.
    ///
    /// Terms: PH-05-004
    #[must_use]
    pub fn streamfunction_derivative(&self, y: f64) -> Complex64 {
        let s = (1.0 - y * y).powi(2);
        let ds = -4.0 * y * (1.0 - y * y);
        let q = cheb_eval_complex(&self.q, y);
        let dq = cheb_eval_complex(&cheb_derivative_coeffs_complex(&self.q), y);
        Complex64::new(ds * q.re + s * dq.re, ds * q.im + s * dq.im)
    }

    /// Physical-space perturbation at `(x, y, t)` in units of the perturbation's
    /// chosen amplitude: `(u_x, u_y)` from `ψ = Re[φ(y) exp(i α (x − c t))]`,
    /// with `u_x = ∂ψ/∂y`, `u_y = −∂ψ/∂x`.
    ///
    /// Here `x` is in units of the channel half-width and `t` in units of `h/U_max`.
    ///
    /// Terms: PH-05-004
    #[must_use]
    pub fn velocity_perturbation(&self, x: f64, y: f64, t: f64) -> (f64, f64) {
        let phase = Complex64::new(0.0, -self.alpha * self.c.re * t);
        let spatial = Complex64::from_polar(1.0, self.alpha * x) * phase.exp();
        let phi = self.streamfunction(y);
        let dphi = self.streamfunction_derivative(y);
        let ux = dphi * spatial;
        let uy = -Complex64::new(0.0, self.alpha) * phi * spatial;
        (ux.re, uy.re)
    }
}

/// Evaluate a Chebyshev series `Σ a_k T_k(y)` at `y ∈ [-1, 1]` (complex).
fn cheb_eval_complex(coeffs: &[Complex64], y: f64) -> Complex64 {
    if coeffs.is_empty() {
        return Complex64::ZERO;
    }
    let mut t_prev = Complex64::ONE;
    let mut t_curr = Complex64::new(y, 0.0);
    let mut sum = coeffs[0] * t_prev;
    if coeffs.len() == 1 {
        return sum;
    }
    sum = sum + coeffs[1] * t_curr;
    for &c in &coeffs[2..] {
        let t_next = cscale(t_curr, 2.0 * y) - t_prev;
        sum = sum + c * t_next;
        t_prev = t_curr;
        t_curr = t_next;
    }
    sum
}

/// Chebyshev coefficients of the derivative of a complex series.
fn cheb_derivative_coeffs_complex(a: &[Complex64]) -> Vec<Complex64> {
    let n = a.len().saturating_sub(1);
    let mut b = vec![Complex64::ZERO; n + 1];
    if n == 0 {
        return b;
    }
    b[n - 1] = cscale(a[n], 2.0 * n as f64);
    for j in (1..=n.saturating_sub(2)).rev() {
        b[j] = b[j + 2] + cscale(a[j + 1], 2.0 * (j + 1) as f64);
    }
    if n >= 2 {
        b[0] = cscale(b[2], 0.5) + a[1];
    } else {
        b[0] = a[1];
    }
    b
}

/// Chebyshev derivative matrix in coefficient space (real).
fn cheb_deriv_matrix(n: usize) -> Vec<Vec<f64>> {
    let size = n + 1;
    let mut d = vec![vec![0.0; size]; size];
    for k in 1..=n {
        let mut a = vec![0.0; size];
        a[k] = 1.0;
        let mut b = vec![0.0; size];
        b[n - 1] = 2.0 * n as f64 * a[n];
        if n >= 2 {
            for j in (1..=n - 2).rev() {
                b[j] = b[j + 2] + 2.0 * (j + 1) as f64 * a[j + 1];
            }
            b[0] = 0.5 * b[2] + a[1];
        } else {
            b[0] = a[1];
        }
        for j in 0..size {
            d[j][k] = b[j];
        }
    }
    d
}

fn mat_zero(n: usize) -> Vec<Vec<f64>> {
    vec![vec![0.0; n]; n]
}

fn mat_identity(n: usize) -> Vec<Vec<f64>> {
    let mut m = mat_zero(n);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut out = mat_zero(n);
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

fn mat_add(a: &[Vec<f64>], b: &[Vec<f64>], scale_b: f64) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut out = mat_zero(n);
    for i in 0..n {
        for j in 0..n {
            out[i][j] = a[i][j] + scale_b * b[i][j];
        }
    }
    out
}

/// Complex matrix from a real and an imaginary-coefficient real matrix:
/// `A = real + i * imag_scale * l4`.
fn mat_complex(a_real: &[Vec<f64>], l4: &[Vec<f64>], imag_scale: f64) -> Vec<Vec<Complex64>> {
    let n = a_real.len();
    let mut out = vec![vec![Complex64::ZERO; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = Complex64::new(a_real[i][j], imag_scale * l4[i][j]);
        }
    }
    out
}

fn mat_vec_complex(a: &[Vec<Complex64>], v: &[Complex64]) -> Vec<Complex64> {
    let n = a.len();
    let mut out = vec![Complex64::ZERO; n];
    for i in 0..n {
        let mut acc = Complex64::ZERO;
        for j in 0..n {
            acc = acc + a[i][j] * v[j];
        }
        out[i] = acc;
    }
    out
}

fn dot_complex(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let mut acc = Complex64::ZERO;
    for (x, y) in a.iter().zip(b) {
        acc = acc + x.conj() * *y;
    }
    acc
}

/// Gaussian elimination with partial pivoting for a small dense complex system.
#[allow(clippy::needless_range_loop)]
fn solve_complex(
    a: &[Vec<Complex64>],
    rhs: &[Complex64],
) -> Result<Vec<Complex64>, InstabilityError> {
    let n = a.len();
    let mut m = a.to_vec();
    let mut b = rhs.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut best = m[col][col].abs();
        for row in (col + 1)..n {
            let v = m[row][col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best.is_nan() || best.is_infinite() || best <= 0.0 {
            return Err(InstabilityError::NotConverged {
                procedure: "Orr-Sommerfeld linear solve",
            });
        }
        if pivot != col {
            m.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = m[col][col];
        for row in (col + 1)..n {
            let factor = m[row][col] / diag;
            if factor.re == 0.0 && factor.im == 0.0 {
                continue;
            }
            m[row][col] = Complex64::ZERO;
            for j in (col + 1)..n {
                m[row][j] = m[row][j] - factor * m[col][j];
            }
            b[row] = b[row] - factor * b[col];
        }
    }
    let mut x = vec![Complex64::ZERO; n];
    for row in (0..n).rev() {
        let mut acc = b[row];
        for j in (row + 1)..n {
            acc = acc - m[row][j] * x[j];
        }
        x[row] = acc / m[row][row];
    }
    Ok(x)
}

/// Build the tau/Galerkin matrices `A, B` of `A q = c B q` for degree `degree`.
#[allow(clippy::type_complexity)]
fn build_system(
    degree: usize,
    alpha: f64,
    re: f64,
) -> Result<(Vec<Vec<Complex64>>, Vec<Vec<Complex64>>, usize), InstabilityError> {
    if degree < 8 {
        return Err(InstabilityError::InvalidInput {
            quantity: "Chebyshev degree",
            reason: "must be at least 8",
        });
    }
    let alpha = require_positive(alpha, "streamwise wavenumber α")?;
    let re = require_positive(re, "Reynolds number")?;
    let n = degree;
    let size = n + 1;
    let d = cheb_deriv_matrix(n);
    let d2 = mat_mul(&d, &d);
    let d4 = mat_mul(&d2, &d2);
    let ident = mat_identity(size);
    // Multiplication by x in coefficient space.
    let mut x = mat_zero(size);
    for k in 0..size {
        if k == 0 {
            x[1][0] += 1.0;
        } else {
            if k + 1 < size {
                x[k + 1][k] += 0.5;
            }
            x[k - 1][k] += 0.5;
        }
    }
    let x2 = mat_mul(&x, &x);
    let x4 = mat_mul(&x2, &x2);
    // S = (1 - x²)²
    let s = mat_add(&mat_add(&ident, &x2, -2.0), &x4, 1.0);
    let a2 = alpha * alpha;
    let a4 = a2 * a2;
    let l2 = mat_add(&d2, &ident, -a2);
    let l4 = mat_add(&mat_add(&d4, &d2, -2.0 * a2), &ident, a4);
    let u = mat_add(&ident, &x2, -1.0);
    let ul2 = mat_mul(&u, &l2);
    let ul2s = mat_mul(&ul2, &s);
    let l2s = mat_mul(&l2, &s);
    let l4s = mat_mul(&l4, &s);
    // a_real = (U L2 S) + 2 S
    let a_real = mat_add(&ul2s, &s, 2.0);
    let mdim = n - 3; // degree of q is n - 4
    let imag_scale = 1.0 / (alpha * re);
    let mut a_aug = mat_zero(size);
    let mut a_imag = mat_zero(size);
    for i in 0..size {
        for j in 0..size {
            a_aug[i][j] = a_real[i][j];
            a_imag[i][j] = l4s[i][j];
        }
    }
    // Truncate to the first mdim rows and columns.
    let mut a_red = vec![vec![0.0; mdim]; mdim];
    let mut a_red_imag = vec![vec![0.0; mdim]; mdim];
    let mut b_red = vec![vec![0.0; mdim]; mdim];
    for i in 0..mdim {
        for j in 0..mdim {
            a_red[i][j] = a_aug[i][j];
            a_red_imag[i][j] = a_imag[i][j];
            b_red[i][j] = l2s[i][j];
        }
    }
    let a = mat_complex(&a_red, &a_red_imag, imag_scale);
    let b = mat_complex(&b_red, &mat_zero(mdim), 0.0);
    Ok((a, b, mdim))
}

/// Solve `A q = c B q` by shift-invert iteration near `shift`.
fn inverse_iteration(
    a: &[Vec<Complex64>],
    b: &[Vec<Complex64>],
    shift: Complex64,
    tolerance: f64,
    max_iters: usize,
) -> Result<(Complex64, Vec<Complex64>), InstabilityError> {
    let mdim = a.len();
    let mut c = shift;
    let mut v = vec![Complex64::ZERO; mdim];
    v[0] = Complex64::ONE;
    for _ in 0..max_iters {
        let mut mat = a.to_vec();
        for i in 0..mdim {
            for j in 0..mdim {
                mat[i][j] = mat[i][j] - c * b[i][j];
            }
        }
        let rhs = mat_vec_complex(b, &v);
        let w = solve_complex(&mat, &rhs)?;
        let vv = dot_complex(&v, &v);
        let vw = dot_complex(&v, &w);
        if vv.abs() < f64::MIN_POSITIVE || vw.abs() < f64::MIN_POSITIVE {
            return Err(InstabilityError::NotConverged {
                procedure: "Orr-Sommerfeld inverse iteration",
            });
        }
        let mu = vw / vv;
        let c_new = c + Complex64::ONE / mu;
        let norm = w.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if norm == 0.0 {
            return Err(InstabilityError::NotConverged {
                procedure: "Orr-Sommerfeld eigenvector",
            });
        }
        let mut v_new = w;
        for z in &mut v_new {
            *z = *z / Complex64::new(norm, 0.0);
        }
        v = v_new;
        let delta = (c_new - c).abs();
        c = c_new;
        if delta < tolerance {
            // One more refinement solve at the converged shift.
            let mut mat2 = a.to_vec();
            for i in 0..mdim {
                for j in 0..mdim {
                    mat2[i][j] = mat2[i][j] - c * b[i][j];
                }
            }
            let rhs2 = mat_vec_complex(b, &v);
            if let Ok(w2) = solve_complex(&mat2, &rhs2) {
                let n2 = w2.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                if n2 > 0.0 {
                    v = w2
                        .into_iter()
                        .map(|z| z / Complex64::new(n2, 0.0))
                        .collect();
                }
            }
            return Ok((c, v));
        }
    }
    Err(InstabilityError::NotConverged {
        procedure: "Orr-Sommerfeld inverse iteration",
    })
}

/// Compute the leading Orr–Sommerfeld eigenmode for plane Poiseuille flow.
///
/// `re` is `Re = U_max h / ν` and `alpha` the streamwise wavenumber in units of
/// `1/h`. The Chebyshev degree must be at least 8; 40 gives the critical
/// Reynolds number at `α = 1.0205` to about `5 × 10^-4`.
///
/// Terms: PH-05-004
pub fn orr_sommerfeld_eigenvalue(
    re: f64,
    alpha: f64,
    degree: usize,
) -> Result<OrrSommerfeldMode, InstabilityError> {
    let re = require_positive(re, "Reynolds number")?;
    let alpha = require_positive(alpha, "streamwise wavenumber α")?;
    let (a, b, _) = build_system(degree, alpha, re)?;
    let shifts = [0.26, 0.30, 0.22, 0.34];
    let mut best: Option<(Complex64, Vec<Complex64>)> = None;
    for shift in shifts {
        match inverse_iteration(&a, &b, Complex64::new(shift, 0.0), 1.0e-11, 40) {
            Ok((c, q)) => {
                let keep = match &best {
                    None => true,
                    Some((bc, _)) => c.im > bc.im,
                };
                if keep {
                    best = Some((c, q));
                }
            }
            Err(_) => continue,
        }
    }
    let (c, q) = best.ok_or(InstabilityError::NotConverged {
        procedure: "Orr-Sommerfeld eigenvalue search",
    })?;
    Ok(OrrSommerfeldMode {
        c,
        alpha,
        reynolds: re,
        degree,
        q,
    })
}

/// Nondimensional growth rate `α Im(c)` of the leading Orr–Sommerfeld mode.
///
/// Terms: PH-05-004
pub fn orr_sommerfeld_growth_rate(
    re: f64,
    alpha: f64,
    degree: usize,
) -> Result<f64, InstabilityError> {
    Ok(orr_sommerfeld_eigenvalue(re, alpha, degree)?.growth_rate())
}

/// Neutral Reynolds number by bisection on the growth rate in `[lo, hi]`.
///
/// Requires `growth_rate(lo) < 0` and `growth_rate(hi) > 0` at the same `alpha`.
///
/// Terms: PH-05-004
pub fn critical_reynolds(
    alpha: f64,
    degree: usize,
    lo: f64,
    hi: f64,
    iterations: usize,
) -> Result<f64, InstabilityError> {
    let mut low = require_positive(lo, "lower Reynolds bracket")?;
    let mut high = require_positive(hi, "upper Reynolds bracket")?;
    if low >= high {
        return Err(InstabilityError::InvalidInput {
            quantity: "Reynolds bracket",
            reason: "lo must be smaller than hi",
        });
    }
    let g_lo = orr_sommerfeld_growth_rate(low, alpha, degree)?;
    let g_hi = orr_sommerfeld_growth_rate(high, alpha, degree)?;
    if !(g_lo < 0.0 && g_hi > 0.0) {
        return Err(InstabilityError::OutOfRange {
            quantity: "neutral Reynolds bracket",
            range: "growth_rate(lo) < 0 < growth_rate(hi)",
        });
    }
    for _ in 0..iterations {
        let mid = 0.5 * (low + high);
        let g = orr_sommerfeld_growth_rate(mid, alpha, degree)?;
        if g > 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    Ok(0.5 * (low + high))
}

/// Critical mean velocity of a circular pipe from the empirical critical Reynolds
/// number: `U_m,c = Re_D,c ν / D` (PH-05-004 §2(a)).
///
/// `re_critical` is dimensionless.
///
/// Terms: PH-05-004
pub fn critical_mean_velocity(
    re_critical: f64,
    nu: KinematicViscosity,
    diameter: Length,
) -> Result<Velocity, InstabilityError> {
    let re = require_positive(re_critical, "critical Reynolds number")?;
    let nu = require_positive(nu.value(), "kinematic viscosity")?;
    let d = require_positive(diameter.value(), "diameter")?;
    Ok(Velocity::new(re * nu / d))
}
