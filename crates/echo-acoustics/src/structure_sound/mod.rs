//! Sound of and in solids: bar modes, surface and plate waves, stick-slip squeaks, flow tones.
//!
//! Terms: PH-17-023, PH-17-034, PH-17-040, PH-17-041, PH-17-042, PH-17-049, PH-17-050

use core::f64::consts::PI;

/// Rayleigh wave speed over the shear wave speed for the Poisson ratio `nu`, root of
/// `(2 - x^2)^2 = 4 sqrt(1 - x^2) sqrt(1 - x^2 q)`, `q = (1 - 2 nu) / (2 - 2 nu)`.
///
/// Terms: PH-17-049
pub fn rayleigh_ratio(nu: f64) -> f64 {
    let q = (1.0 - 2.0 * nu) / (2.0 - 2.0 * nu);
    let f = |x: f64| {
        let x2 = x * x;
        (2.0 - x2).powi(2) - 4.0 * ((1.0 - x2) * (1.0 - q * x2)).sqrt()
    };
    // Zero at x = 0 as well: start above it, where f is negative.
    let (mut lo, mut hi) = (0.6, 0.999_999);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Residual of the Rayleigh–Lamb equation for a plate of half-thickness `h`, angular frequency
/// `w` and wave number `k`, with bulk speeds `cl` and `ct`. Real in every speed range.
///
/// Terms: PH-17-050
pub fn lamb_residual(symmetric: bool, w: f64, k: f64, h: f64, cl: f64, ct: f64) -> f64 {
    let (p2, q2) = ((w / cl).powi(2) - k * k, (w / ct).powi(2) - k * k);
    // cos and sin(x h) / x continued to imaginary x.
    let c = |s: f64| {
        if s >= 0.0 {
            (s.sqrt() * h).cos()
        } else {
            ((-s).sqrt() * h).cosh()
        }
    };
    let sc = |s: f64| {
        let r = s.abs().sqrt();
        if r * h < 1e-8 {
            h
        } else if s > 0.0 {
            (r * h).sin() / r
        } else {
            (r * h).sinh() / r
        }
    };
    let a = (q2 - k * k).powi(2);
    if symmetric {
        a * c(p2) * sc(q2) + 4.0 * k * k * p2 * sc(p2) * c(q2)
    } else {
        a * sc(p2) * c(q2) + 4.0 * k * k * q2 * sc(q2) * c(p2)
    }
}

/// Flexural mode constants `beta L` of a free-free bar: roots of `cos x cosh x = 1`.
///
/// Terms: PH-17-023, PH-17-043
pub fn free_bar_root(mode: u32) -> f64 {
    let guess = (f64::from(mode) + 0.5) * PI;
    let f = |x: f64| x.cos() - 1.0 / x.cosh();
    let (mut lo, mut hi) = (guess - 0.4, guess + 0.4);
    let rising = f(hi) > f(lo);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0) == rising {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Shedding frequency (Hz) of a cylinder of diameter `d` in a wind `u`, with the
/// Strouhal number `0.198 (1 - 19.7 / Re)` (Roshko 1954; unverified), zero below `Re = 47`.
///
/// Terms: PH-17-040
pub fn shedding_frequency(u: f64, d: f64, kinematic_viscosity: f64) -> f64 {
    let re = u * d / kinematic_viscosity;
    if re < 47.0 {
        0.0
    } else {
        0.198 * (1.0 - 19.7 / re) * u / d
    }
}

/// Edge tone frequency (Hz) in stage factor `j` (1, 2.3, 3.8, 5.4) for a jet of speed `u` and an
/// edge at distance `h`: `0.466 j (u - 0.4)(1/h - 7)` in SI units (Brown 1937; unverified).
///
/// Terms: PH-17-034
pub fn edge_tone(u: f64, h: f64, j: f64) -> f64 {
    0.466 * j * (u - 0.4) * (1.0 / h - 7.0)
}

/// Acoustic power (W) of a cold subsonic jet, `K rho u^8 d^2 / c^5` with `K = 3e-5`
/// (Lighthill; the factor is an order of magnitude).
///
/// Terms: PH-17-041
pub fn jet_noise_power(u: f64, d: f64, rho: f64, c: f64) -> f64 {
    3.0e-5 * rho * u.powi(8) * d * d / c.powi(5)
}

/// Period (s) of the stick-slip cycle of a mass on a spring dragged at speed `v`; `w` is the
/// natural angular frequency and `a` the static minus kinetic friction force over the stiffness.
///
/// Terms: PH-17-042
pub fn stick_slip_period(v: f64, w: f64, a: f64) -> f64 {
    2.0 * a / v + (2.0 * PI - 2.0 * (a * w / v).atan()) / w
}
