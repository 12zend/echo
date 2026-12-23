//! Planar multilayers by the characteristic-matrix method, written for the
//! wave-optics module: s and p polarization, absorbing layers, oblique
//! incidence, the per-layer absorptance from the flux difference, and the
//! evanescent field of total internal reflection.
//!
//! Conventions follow `echo_optmat::thinfilm` (Macleod, *Thin-Film Optical
//! Filters*): complex index `N = n − i k` with `k ≥ 0`, layer phase
//! `δ = 2π N d cos θ / λ`, admittances `Y_s = N cos θ` and `Y_p = N / cos θ`.
//! The branch of `cos θ_j` is the one with `Im(N_j cos θ_j) ≤ 0`.
//!
//! Time convention (fixes the sign of every phase and of the loss):
//! the time dependence is `exp(+i ω t)`, so a wave travelling in `+z` is
//! `exp(−i k₀ N z)`. With `N = n − i k`, `Im(k₀ N) < 0` makes the amplitude
//! decay in `+z`, so the loss `k ≥ 0` and the time convention are consistent.
//! Equivalently, `exp(−i ω t)` would require `N = n + i k`. The round trip of a
//! wave through a film of thickness `d` gives the phase factor `exp(−2 i δ)`,
//! and the absorbed power per unit area is `½ ω ε₀ ε'' |E|²` with
//! `ε'' = −Im(N²) = 2 n k > 0` (the same convention).
//!
//! Reference side: the Rouard recursion in the tests uses the same convention,
//! so its round-trip factor is `exp(−2 i δ)`. The factor `exp(+2 i δ)` belongs
//! to `exp(−i ω t)` with `N = n + i k`, and mixing it with `N = n − i k` makes
//! the wave grow in the direction of travel. That mismatch, not the matrix,
//! was the cause of the first disagreement.
//!
//! `p` polarization: `B = E_x` and `C = H_y` at a plane, with `B = E⁺ + E⁻`
//! and `C = Y_p (E⁺ − E⁻)`. The transversality `k·E = 0` gives
//! `E_z = −(k_x / k_z)(E⁺ − E⁻)`. With `k_x = k₀ N₀ sin θ₀` (conserved) and
//! `k_z = k₀ N_j cos θ_j`, this is `E_z = −N₀ sin θ₀ · C / N_j²`, so
//! `|E|² = |B|² + |N₀ sin θ₀|² |C|² / |N_j|⁴` (see `local_intensity_p`).
//!
//! Flux: with the tangential pair `(B, C)` at a plane (incident amplitude 1),
//! the normalized power flux is `F = Re(B C*) / Re(Y_0)`. The reflectance is
//! `R = F(top) = |r|²`, the transmittance `T = F(bottom)`, and the absorptance
//! of layer `j` is the flux difference across it.
//!
//! Terms: PH-08-052, PH-08-031, PH-08-077, PH-08-080, PH-08-091, PH-08-092

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;

use super::WaveError;
use crate::thinfilm::Polarization;

/// One homogeneous film: complex index and physical thickness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Film {
    /// Complex refractive index `N = n − i k` (dimensionless).
    pub index: Complex64,
    /// Physical thickness.
    pub thickness: Length,
}

/// Planar stack: incident medium, films ordered from the incident side, and a
/// semi-infinite substrate.
#[derive(Debug, Clone, PartialEq)]
pub struct Stack {
    /// Complex index of the incident medium.
    pub incident: Complex64,
    /// Films, the first one nearest the incident medium.
    pub films: Vec<Film>,
    /// Complex index of the substrate.
    pub substrate: Complex64,
}

/// Result of one evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    /// Reflection amplitude `r` (incident amplitude 1).
    pub reflected: Complex64,
    /// Transmission amplitude `t` into the substrate.
    pub transmitted: Complex64,
    /// Reflectance `R = |r|²`.
    pub reflectance: f64,
    /// Transmittance `T`.
    pub transmittance: f64,
    /// Absorptance of each film (flux difference across it), `≥ 0` for passive films.
    pub film_absorptance: Vec<f64>,
    /// Total absorptance `A = 1 − R − T`.
    pub absorptance: f64,
}

type Matrix = [[Complex64; 2]; 2];

const IDENTITY: Matrix = [
    [Complex64::ONE, Complex64::ZERO],
    [Complex64::ZERO, Complex64::ONE],
];

fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = [[Complex64::ZERO; 2]; 2];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    out
}

/// `i · z` for a complex `z`.
fn times_i(z: Complex64) -> Complex64 {
    Complex64::new(-z.im, z.re)
}

/// `cos θ_j` in a medium of index `index`, from the Snell invariant
/// `N_0 sin θ_0`, on the branch with `Im(N_j cos θ_j) ≤ 0`.
fn branch_cos(index: Complex64, invariant: Complex64) -> Complex64 {
    let ratio = invariant / index;
    let candidate = (Complex64::ONE - ratio * ratio).sqrt();
    if (index * candidate).im <= 0.0 {
        candidate
    } else {
        -candidate
    }
}

/// Admittance of a medium for the given polarization.
fn admittance(index: Complex64, cos_theta: Complex64, pol: Polarization) -> Complex64 {
    match pol {
        Polarization::S => index * cos_theta,
        Polarization::P => index / cos_theta,
    }
}

fn check_inputs(stack: &Stack, theta: f64, lambda: Length) -> Result<f64, WaveError> {
    let l = lambda.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(WaveError::InvalidWavelength);
    }
    if !theta.is_finite() {
        return Err(WaveError::InvalidAngle);
    }
    for film in &stack.films {
        let d = film.thickness.value();
        if !(d.is_finite() && d >= 0.0) {
            return Err(WaveError::InvalidSize);
        }
    }
    Ok(l)
}

/// Characteristic matrix of one film for the thickness `x` (metres) measured
/// from the film's reference face. Relates the tangential pair at one face to
/// the other.
fn char_matrix(index_cos: Complex64, admit: Complex64, k0: f64, x: f64) -> Matrix {
    let delta = index_cos * Complex64::new(k0 * x, 0.0);
    let cos_d = delta.cos();
    let sin_d = delta.sin();
    [
        [cos_d, times_i(sin_d / admit)],
        [times_i(admit * sin_d), cos_d],
    ]
}

/// Per-film data prepared once per evaluation.
struct Prepared {
    k0: f64,
    /// `cos θ_j` for each film.
    cos: Vec<Complex64>,
    /// Admittance of each film.
    admit: Vec<Complex64>,
    /// Suffix products `S_j = M_j … M_{n−1}`; `S_n = I`.
    suffix: Vec<Matrix>,
    y0: Complex64,
    ys: Complex64,
}

fn prepare(stack: &Stack, theta: f64, lambda: f64, pol: Polarization) -> Prepared {
    let k0 = 2.0 * PI / lambda;
    let invariant = stack.incident * Complex64::real(theta.sin());
    let cos0 = branch_cos(stack.incident, invariant);
    let y0 = admittance(stack.incident, cos0, pol);
    let coss = branch_cos(stack.substrate, invariant);
    let ys = admittance(stack.substrate, coss, pol);

    let mut cos = Vec::with_capacity(stack.films.len());
    let mut admit = Vec::with_capacity(stack.films.len());
    let mut full = Vec::with_capacity(stack.films.len());
    for film in &stack.films {
        let c = branch_cos(film.index, invariant);
        let y = admittance(film.index, c, pol);
        full.push(char_matrix(film.index * c, y, k0, film.thickness.value()));
        cos.push(c);
        admit.push(y);
    }
    let n = stack.films.len();
    let mut suffix = vec![IDENTITY; n + 1];
    for j in (0..n).rev() {
        suffix[j] = matmul(&full[j], &suffix[j + 1]);
    }
    Prepared {
        k0,
        cos,
        admit,
        suffix,
        y0,
        ys,
    }
}

/// Tangential pair `(b, c)` at a plane whose matrix from the substrate is `m`,
/// before scaling by `t`: `(b, c) = m (1, Y_s)`.
fn pair(m: &Matrix, ys: Complex64) -> (Complex64, Complex64) {
    (m[0][0] + m[0][1] * ys, m[1][0] + m[1][1] * ys)
}

/// Normalized power flux `Re(B C*) / Re(Y_0)` for the pair scaled by `|t|²`.
fn flux(b: Complex64, c: Complex64, t_norm: f64, y0: Complex64) -> f64 {
    t_norm * (b * c.conj()).re / y0.re
}

/// Reflectance, transmittance, per-film absorptance and total absorptance of
/// the stack at incident angle `theta` (radians) and vacuum wavelength
/// `lambda`, for polarization `pol`.
///
/// Terms: PH-08-052, PH-08-091
pub fn respond(
    stack: &Stack,
    theta: f64,
    lambda: Length,
    pol: Polarization,
) -> Result<Response, WaveError> {
    let l = check_inputs(stack, theta, lambda)?;
    let p = prepare(stack, theta, l, pol);

    let (b0, c0) = pair(&p.suffix[0], p.ys);
    let t = Complex64::real(2.0) * p.y0 / (p.y0 * b0 + c0);
    let t_norm = t.norm_sqr();
    let r = t * b0 - Complex64::ONE;

    let reflectance = r.norm_sqr();
    let transmittance = p.ys.re / p.y0.re * t_norm;

    let n = stack.films.len();
    let mut film_absorptance = Vec::with_capacity(n);
    for j in 0..n {
        let (bt, ct) = pair(&p.suffix[j], p.ys);
        let (bb, cb) = pair(&p.suffix[j + 1], p.ys);
        let top = flux(bt, ct, t_norm, p.y0);
        let bottom = flux(bb, cb, t_norm, p.y0);
        film_absorptance.push(top - bottom);
    }
    let absorptance = 1.0 - reflectance - transmittance;

    Ok(Response {
        reflected: r,
        transmitted: t,
        reflectance,
        transmittance,
        film_absorptance,
        absorptance,
    })
}

/// Tangential electric field amplitude `B(x)` inside film `film` at a depth `x`
/// (metres) below its upper face, for the incident amplitude 1. For `s`
/// polarization this is the electric field of the wave (E parallel to the
/// interface), so `|B|²` is the local intensity used in the volume absorption.
///
/// Terms: PH-08-091
pub fn tangential_field(
    stack: &Stack,
    theta: f64,
    lambda: Length,
    pol: Polarization,
    film: usize,
    depth: Length,
) -> Result<Complex64, WaveError> {
    tangential_pair(stack, theta, lambda, pol, film, depth).map(|(b, _)| b)
}

/// Tangential pair `(B, C)` inside film `film` at depth `x` below its upper face,
/// for incident amplitude `E⁺ = 1`. `B` is the tangential electric field (`E_y` for
/// s, `E_x` for p) and `C` the tangential magnetic field, normalized so that the flux
/// is `Re(B C*)` with the same admittance as the matrix. Used for `|E|²` in the
/// volume absorption.
///
/// Terms: PH-08-091
pub fn tangential_pair(
    stack: &Stack,
    theta: f64,
    lambda: Length,
    pol: Polarization,
    film: usize,
    depth: Length,
) -> Result<(Complex64, Complex64), WaveError> {
    let l = check_inputs(stack, theta, lambda)?;
    let n = stack.films.len();
    if film >= n {
        return Err(WaveError::InvalidSize);
    }
    let thickness = stack.films[film].thickness.value();
    let x = depth.value();
    if !(x.is_finite() && (0.0..=thickness).contains(&x)) {
        return Err(WaveError::InvalidSize);
    }
    let p = prepare(stack, theta, l, pol);
    let (b0, c0) = pair(&p.suffix[0], p.ys);
    let t = Complex64::real(2.0) * p.y0 / (p.y0 * b0 + c0);
    // Pair at the lower face of `film`, scaled by t.
    let (bb, cb) = pair(&p.suffix[film + 1], p.ys);
    let (bb, cb) = (t * bb, t * cb);
    // Propagate upward by `thickness − x` from the lower face to depth x.
    let m = char_matrix(
        stack.films[film].index * p.cos[film],
        p.admit[film],
        p.k0,
        thickness - x,
    );
    Ok((m[0][0] * bb + m[0][1] * cb, m[1][0] * bb + m[1][1] * cb))
}

/// Local `|E|²` for a `p`-polarized wave from the tangential pair `(B, C)` in a
/// film of index `film_index`, with the incident medium index `incident` at angle
/// `theta`: `|E|² = |B|² + |N₀ sin θ₀|² |C|² / |N_j|⁴` (derivation in the module
/// docs). For `s` polarization, `|E|² = |B|²`.
///
/// Terms: PH-08-091
pub fn local_intensity_p(
    incident: Complex64,
    theta: f64,
    film_index: Complex64,
    b: Complex64,
    c: Complex64,
) -> f64 {
    let inv = (incident * Complex64::real(theta.sin())).norm_sqr();
    let n2 = film_index.norm_sqr();
    b.norm_sqr() + inv * c.norm_sqr() / (n2 * n2)
}

/// Periodic stack of `pairs` repeats of `high` then `low`, with the same
/// incident and substrate media. The layer thicknesses are arguments, so the
/// caller can give the quarter-wave or a measured (varied) set.
///
/// Terms: PH-08-077, PH-08-091
pub fn periodic_stack(
    incident: Complex64,
    substrate: Complex64,
    high: Film,
    low: Film,
    pairs: usize,
) -> Stack {
    let mut films = Vec::with_capacity(2 * pairs);
    for _ in 0..pairs {
        films.push(high);
        films.push(low);
    }
    Stack {
        incident,
        films,
        substrate,
    }
}

/// Quarter-wave thickness of a film of real index `n` at the vacuum wavelength `lambda0`,
/// `d = λ0 / (4 n)` (normal incidence).
///
/// Terms: PH-08-091
pub fn quarter_wave_thickness(n: f64, lambda0: Length) -> Result<Length, WaveError> {
    let l = lambda0.value();
    if !(n.is_finite() && n > 0.0 && l.is_finite() && l > 0.0) {
        return Err(WaveError::InvalidSize);
    }
    Ok(Length::new(l / (4.0 * n)))
}

/// Multiplies film `i` thickness by `1 + relative[i]`, for thickness variations
/// (the random or measured spread of a biological multilayer). Extra entries
/// are ignored, missing entries leave the film unchanged.
///
/// Terms: PH-08-092
pub fn with_thickness_variation(stack: &Stack, relative: &[f64]) -> Result<Stack, WaveError> {
    let mut out = stack.clone();
    for (film, rel) in out.films.iter_mut().zip(relative) {
        let factor = 1.0 + rel;
        if !(factor.is_finite() && factor >= 0.0) {
            return Err(WaveError::InvalidSize);
        }
        film.thickness = Length::new(film.thickness.value() * factor);
    }
    Ok(out)
}

/// Penetration depth of the evanescent field in the lower medium of an
/// interface, `d_p = λ / (2π √(n1² sin²θ − n2²))`, for total internal
/// reflection (`n1 sin θ > n2`). This is the decay length of the field amplitude.
///
/// Terms: PH-08-080
pub fn penetration_depth(
    n1: f64,
    n2: f64,
    theta: f64,
    lambda: Length,
) -> Result<Length, WaveError> {
    let l = lambda.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(WaveError::InvalidWavelength);
    }
    if !theta.is_finite() {
        return Err(WaveError::InvalidAngle);
    }
    let arg = (n1 * theta.sin()).powi(2) - n2 * n2;
    if arg <= 0.0 {
        return Err(WaveError::OutsideValidity);
    }
    Ok(Length::new(l / (2.0 * PI * arg.sqrt())))
}
