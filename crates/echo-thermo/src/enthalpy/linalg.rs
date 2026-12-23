//! Krylov solver for the nonsymmetric Newton systems of the enthalpy method.
//!
//! Terms: PH-06-005

/// Solves `A x = b` by BiCGSTAB with a diagonal (Jacobi) preconditioner.
///
/// `apply(x, y)` writes `A x` into `y`. `diag_inv` holds the inverse diagonal of `A`.
/// Stops when `‖r‖₂ ≤ rel_tol · ‖b‖₂`. Returns the iteration count, or `None` on breakdown
/// or when `max_iter` is reached.
///
/// Terms: PH-06-005
pub fn bicgstab_jacobi(
    apply: &mut dyn FnMut(&[f64], &mut [f64]),
    diag_inv: &[f64],
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    max_iter: usize,
) -> Option<usize> {
    let n = b.len();
    x.iter_mut().for_each(|v| *v = 0.0);
    let bnorm = dot(b, b).sqrt();
    if bnorm == 0.0 {
        return Some(0);
    }
    let target = rel_tol * bnorm;
    let mut r = b.to_vec();
    let r0 = r.clone();
    let mut p = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut phat = vec![0.0; n];
    let mut shat = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut t = vec![0.0; n];
    let (mut rho, mut alpha, mut omega) = (1.0_f64, 1.0_f64, 1.0_f64);

    for iter in 1..=max_iter {
        let rho_new = dot(&r0, &r);
        if rho_new == 0.0 || !rho_new.is_finite() {
            return None;
        }
        let beta = (rho_new / rho) * (alpha / omega);
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        for i in 0..n {
            phat[i] = diag_inv[i] * p[i];
        }
        apply(&phat, &mut v);
        let denom = dot(&r0, &v);
        if denom == 0.0 || !denom.is_finite() {
            return None;
        }
        alpha = rho_new / denom;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        if dot(&s, &s).sqrt() <= target {
            for i in 0..n {
                x[i] += alpha * phat[i];
            }
            return Some(iter);
        }
        for i in 0..n {
            shat[i] = diag_inv[i] * s[i];
        }
        apply(&shat, &mut t);
        let tt = dot(&t, &t);
        if tt == 0.0 || !tt.is_finite() {
            return None;
        }
        omega = dot(&t, &s) / tt;
        for i in 0..n {
            x[i] += alpha * phat[i] + omega * shat[i];
            r[i] = s[i] - omega * t[i];
        }
        if dot(&r, &r).sqrt() <= target {
            return Some(iter);
        }
        if omega == 0.0 {
            return None;
        }
        rho = rho_new;
    }
    None
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
