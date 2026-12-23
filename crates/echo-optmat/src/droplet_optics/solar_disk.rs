//! Averaging of a rainbow profile over the solar disk.
//!
//! Each point of the solar disk, at offset `s` from the sun's centre, produces its
//! own rainbow centred on the antisolar point. The observed value at a sky point
//! `p` (measured from the antisolar point) is therefore the disk average of the
//! radial profile `f(|p - s|)`, where `f(rho)` is the rainbow as a function of the
//! antisolar distance `rho`. The average is weighted by the solar limb darkening
//! `w(r) = 1 - u (1 - sqrt(1 - (r/R)^2))` (linear law, `u` given by the caller).
//!
//! Quadrature: `r = R sin(s)` with Gauss-Legendre rule in `s` (removes the
//! square-root endpoint behaviour of the limb, and gives spectral convergence for a
//! smooth profile), and the trapezoid rule in the azimuth (exact for trigonometric
//! polynomials). The weights are normalized by their own integral,
//! so a constant profile is preserved exactly.
//!
//! Terms: PH-08-053

/// Errors from the solar-disk average.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SunDiskError {
    /// The disk radius must be finite and positive.
    InvalidRadius,
    /// The limb darkening coefficient must be finite and in `[0, 1]`.
    InvalidLimb,
    /// Quadrature needs at least 2 radial and 4 azimuthal points.
    TooFewPoints,
}

/// Gauss-Legendre nodes and weights on `[-1, 1]` (Newton iteration on `P_n`).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let kf = k as f64;
                let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = p2;
            }
            // P_n = p1, P_{n-1} = p0; P_n' = n (x P_n - P_{n-1}) / (x^2 - 1)
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        out.push((x, 2.0 / ((1.0 - x * x) * dp * dp)));
    }
    out
}

/// Disk average of `f(|p - s|)` over the solar disk, with the antisolar point at the
/// origin, the sky point `p = (antisolar_distance, 0)`, and the disk of angular radius
/// `sun_radius` (radians), limb darkening `limb_u`.
///
/// Terms: PH-08-053
pub fn disk_average(
    f: impl Fn(f64) -> f64,
    antisolar_distance: f64,
    sun_radius: f64,
    limb_u: f64,
    n_s: usize,
    n_phi: usize,
) -> Result<f64, SunDiskError> {
    if !(sun_radius.is_finite() && sun_radius > 0.0) {
        return Err(SunDiskError::InvalidRadius);
    }
    if !(limb_u.is_finite() && (0.0..=1.0).contains(&limb_u)) {
        return Err(SunDiskError::InvalidLimb);
    }
    if n_s < 2 || n_phi < 4 {
        return Err(SunDiskError::TooFewPoints);
    }
    let quarter_pi = std::f64::consts::FRAC_PI_4;
    let dphi = 2.0 * std::f64::consts::PI / n_phi as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for (xi, wi) in gauss_legendre(n_s) {
        // s in [0, pi/2] from xi in [-1, 1].
        let s = quarter_pi * (xi + 1.0);
        let ds = quarter_pi * wi;
        let r = sun_radius * s.sin();
        // r dr with dr = R cos(s) ds, and sqrt(1 - (r/R)^2) = cos(s).
        let jac = sun_radius * sun_radius * s.sin() * s.cos() * ds;
        let w = 1.0 - limb_u * (1.0 - s.cos());
        for j in 0..n_phi {
            let phi = j as f64 * dphi;
            let dx = antisolar_distance - r * phi.cos();
            let dy = -r * phi.sin();
            let dist = (dx * dx + dy * dy).sqrt();
            num += w * jac * dphi * f(dist);
            den += w * jac * dphi;
        }
    }
    Ok(num / den)
}
