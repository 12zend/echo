//! Cyclic (periodic) tridiagonal solver with constant sub/super diagonals.
//!
//! Solves `M x = d` where `M` is tridiagonal with sub-diagonal `a`, diagonal `b`,
//! super-diagonal `c`, plus the periodic corners `M[0][n-1] = c` and `M[n-1][0] = a`.
//! The periodic corners are removed with a Sherman–Morrison rank-one update over the
//! Thomas algorithm (Press et al., Numerical Recipes, 3rd ed., section 2.7).
//!
//! Terms: PH-19-006

/// Thomas algorithm for a tridiagonal system with diagonal `bb`, sub `a`, super `c`.
/// Terms: PH-19-006
fn thomas(a: f64, bb: &[f64], c: f64, d: &[f64]) -> Vec<f64> {
    let n = bb.len();
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    cp[0] = c / bb[0];
    dp[0] = d[0] / bb[0];
    for i in 1..n {
        let m = bb[i] - a * cp[i - 1];
        cp[i] = c / m;
        dp[i] = (d[i] - a * dp[i - 1]) / m;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

/// Solves the periodic constant-coefficient tridiagonal system in place.
///
/// `a`, `b`, `c` are the sub-diagonal, diagonal and super-diagonal. `rhs` has length
/// `n >= 3`. Terms: PH-19-006
pub(crate) fn solve_periodic(a: f64, b: f64, c: f64, rhs: &mut [f64]) {
    let n = rhs.len();
    let alpha = c; // M[0][n-1]
    let beta = a; // M[n-1][0]
    let gamma = -b;
    let mut bb = vec![b; n];
    bb[0] = b - gamma;
    bb[n - 1] = b - alpha * beta / gamma;
    let mut u = vec![0.0; n];
    u[0] = gamma;
    u[n - 1] = alpha;
    let mut v = vec![0.0; n];
    v[0] = 1.0;
    v[n - 1] = beta / gamma;

    let y = thomas(a, &bb, c, rhs);
    let z = thomas(a, &bb, c, &u);
    let vy: f64 = v.iter().zip(&y).map(|(p, q)| p * q).sum();
    let vz: f64 = v.iter().zip(&z).map(|(p, q)| p * q).sum();
    let factor = vy / (1.0 + vz);
    for k in 0..n {
        rhs[k] = y[k] - factor * z[k];
    }
}
