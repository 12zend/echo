//! Airy function `Ai(z)` for real `z`, by the Maclaurin series near the origin and
//! by the large-`|z|` asymptotic expansions elsewhere.
//!
//! Series (DLMF 9.4.1–9.4.3): `Ai(z) = c1 f(z) - c2 g(z)`, with
//! `c1 = Ai(0) = 3^(-2/3)/Gamma(2/3)` and `c2 = -Ai'(0) = 3^(-1/3)/Gamma(1/3)`.
//! Asymptotics (DLMF 9.7.5 and 9.7.9), with `zeta = (2/3)|z|^(3/2)` and
//! `u_k = Gamma(3k+1/2) / (54^k k! Gamma(k+1/2))`:
//! - `z > 0`: `Ai(z) ~ exp(-zeta) / (2 sqrt(pi) z^(1/4)) sum (-1)^k u_k zeta^(-k)`.
//! - `z < 0`: `Ai(z) ~ [sin(zeta + pi/4) sum (-1)^k u_2k zeta^(-2k)
//!   - cos(zeta + pi/4) sum (-1)^k u_(2k+1) zeta^(-2k-1)] / (sqrt(pi) |z|^(1/4))`.
//!
//! Accuracy. The series cancels: its terms reach about `exp(zeta)`, so its absolute
//! error is about `1e-16 exp(zeta)` (about 1e-11 at `|z| = 6`). The asymptotic form
//! has a relative error of about `exp(-2 zeta)` (about 3e-9 at `|z| = 6`). The switch
//! is at `|z| = 6`, so the absolute error is at most about 1e-11 everywhere and the
//! relative error is about 3e-9 on the asymptotic side.
//!
//! The Airy function is the phase integral `Ai(t) = (1/2pi) integral exp(i(v^3/3 + t v)) dv`.
//! It is used for the caustic of a rainbow (see [`crate::droplet_optics::airy_rainbow`]).
//!
//! Terms: PH-08-053

/// `Ai(0) = 3^(-2/3) / Gamma(2/3)` (DLMF 9.2.3), 0.355028053887817239…
const AI0: f64 = 0.355_028_053_887_817_2;
/// `-Ai'(0) = 3^(-1/3) / Gamma(1/3)` (DLMF 9.2.4), 0.258819403792806798…
const AIP0_NEG: f64 = 0.258_819_403_792_806_8;

/// Threshold `|z|` above which the asymptotic expansion is used.
const ASYMPTOTIC_ABOVE: f64 = 6.0;

/// Maclaurin series `Ai(z) = c1 f(z) - c2 g(z)` (DLMF 9.4.1), for moderate `|z|`.
fn ai_series(z: f64) -> f64 {
    // f = sum_k 3^k (1/3)_k z^(3k) / (3k)!, g = sum_k 3^k (2/3)_k z^(3k+1) / (3k+1)!
    // with the term ratios below (no factorials are formed explicitly).
    let z3 = z * z * z;
    let mut f = 1.0;
    let mut term_f = 1.0;
    let mut g = z;
    let mut term_g = z;
    for k in 1..200 {
        let kf = k as f64;
        // f term ratio: z^3 / ((3k-1)(3k))
        term_f *= z3 / ((3.0 * kf - 1.0) * (3.0 * kf));
        f += term_f;
        // g term ratio: z^3 / ((3k)(3k+1))
        term_g *= z3 / ((3.0 * kf) * (3.0 * kf + 1.0));
        g += term_g;
        if term_f.abs() < 1e-18 * f.abs().max(1e-300) && term_g.abs() < 1e-18 * g.abs().max(1e-300)
        {
            break;
        }
    }
    AI0 * f - AIP0_NEG * g
}

/// Coefficients `u_k` of the asymptotic expansion, `k = 0..n`.
fn u_coefficients(n: usize) -> Vec<f64> {
    let mut u = vec![1.0];
    for k in 1..n {
        let kf = k as f64;
        let prev = u[k - 1];
        u.push(
            prev * (6.0 * kf - 5.0) * (6.0 * kf - 3.0) * (6.0 * kf - 1.0)
                / ((2.0 * kf - 1.0) * 216.0 * kf),
        );
    }
    u
}

/// Asymptotic expansion of `Ai(z)` for `|z| > ASYMPTOTIC_ABOVE`.
fn ai_asymptotic(z: f64) -> f64 {
    let u = u_coefficients(16);
    if z > 0.0 {
        let zeta = 2.0 / 3.0 * z.powf(1.5);
        let mut sum = 0.0;
        let mut zk = 1.0;
        for (k, &uk) in u.iter().enumerate().take(12) {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign * uk * zk;
            zk /= zeta;
        }
        (-zeta).exp() / (2.0 * std::f64::consts::PI.sqrt() * z.powf(0.25)) * sum
    } else {
        let y = -z;
        let zeta = 2.0 / 3.0 * y.powf(1.5);
        // Even and odd parts in zeta^(-1).
        let mut even = 0.0;
        let mut odd = 0.0;
        for (k, &uk) in u.iter().enumerate().take(14) {
            let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
            let power = zeta.powi(-(k as i32));
            if k % 2 == 0 {
                even += sign * uk * power;
            } else {
                odd += sign * uk * power;
            }
        }
        let phase = zeta + std::f64::consts::FRAC_PI_4;
        (phase.sin() * even - phase.cos() * odd) / (std::f64::consts::PI.sqrt() * y.powf(0.25))
    }
}

/// Airy function `Ai(z)` for real `z`.
///
/// Terms: PH-08-053
pub fn ai(z: f64) -> f64 {
    if z.abs() >= ASYMPTOTIC_ABOVE {
        ai_asymptotic(z)
    } else {
        ai_series(z)
    }
}
