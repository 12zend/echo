//! Quantum mechanics models: bound states, wave packets, tunneling, qubits, spin, entanglement,
//! decoherence, quantum statistics and exchange interactions.
//!
//! These are the textbook single-particle and small-finite-dimensional models of the cards
//! PH-02-012..PH-02-036, kept in SI units. Values are in `f64` only where no dimensioned alias
//! exists; the unit is stated in the doc comment.
//!
//! Terms: PH-02-012, PH-02-013, PH-02-014, PH-02-015, PH-02-016, PH-02-017, PH-02-018,
//! PH-02-019, PH-02-020, PH-02-021, PH-02-035, PH-02-036

use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

use echo_core::units::{
    AngularMomentum, ElectricCharge, Energy, Frequency, Length, Mass, Momentum, Pressure,
    Temperature, Time,
};

/// Electron g-factor (dimensionless), CODATA 2018 value used by card PH-02-019.
///
/// The source table was not re-opened for this implementation (未照合).
///
/// Terms: PH-02-019
pub const ELECTRON_G_FACTOR: f64 = 2.002_319_304_36;

/// Error of a quantum model calculation.
///
/// Terms: PH-02-012
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantumError(pub String);

impl fmt::Display for QuantumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for QuantumError {}

fn err(message: impl Into<String>) -> QuantumError {
    QuantumError(message.into())
}

/// A complex number in rectangular form.
///
/// Terms: PH-02-013, PH-02-014
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Complex zero.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Builds `re + i im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Squared modulus `|z|²`.
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Complex conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Scales by a real number.
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

impl Add for Complex {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Neg for Complex {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Mul for Complex {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Complex {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let d = rhs.norm2();
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / d,
            (self.im * rhs.re - self.re * rhs.im) / d,
        )
    }
}

// ---------------------------------------------------------------------------
// Bound states in an infinite square well and wave-function time evolution
// ---------------------------------------------------------------------------

/// Analytic energy level of an infinite square well of width `width`: `E_n = n² π² ħ² / (2 m L²)`.
///
/// Terms: PH-02-012
pub fn box_energy_level(n: u32, mass: Mass, width: Length, hbar: AngularMomentum) -> Energy {
    let n = f64::from(n);
    let h = hbar.value();
    let l = width.value();
    Energy::new(n * n * std::f64::consts::PI.powi(2) * h * h / (2.0 * mass.value() * l * l))
}

/// Analytic eigenfunction of an infinite square well on `0..=width`.
///
/// The amplitude is in m^(-1/2).
///
/// Terms: PH-02-013
pub fn box_wavefunction(n: u32, x: Length, width: Length) -> f64 {
    let l = width.value();
    let xv = x.value();
    if xv < 0.0 || xv > l || l <= 0.0 {
        return 0.0;
    }
    (2.0 / l).sqrt() * (f64::from(n) * std::f64::consts::PI * xv / l).sin()
}

/// Reduced mass `m₁ m₂ / (m₁ + m₂)`.
///
/// Terms: PH-02-012
pub fn reduced_mass(m1: Mass, m2: Mass) -> Mass {
    let a = m1.value();
    let b = m2.value();
    Mass::new(a * b / (a + b))
}

/// Hydrogen-like energy level `E_n = -(μ c² α² Z²)/(2 n²)` (Bohr / Schrödinger T1).
///
/// Terms: PH-02-012
pub fn hydrogen_energy_level(
    n: u32,
    z: u32,
    reduced_mass: Mass,
    alpha: f64,
    c: f64,
) -> Result<Energy, QuantumError> {
    if n == 0 || z == 0 {
        return Err(err("principal quantum number and Z must be positive"));
    }
    let nf = f64::from(n);
    let zf = f64::from(z);
    let energy = -0.5 * reduced_mass.value() * c * c * alpha * alpha * zf * zf / (nf * nf);
    Ok(Energy::new(energy))
}

/// Vacuum wavelength `λ = h c / ΔE` of the transition `n_upper -> n_lower`.
///
/// Terms: PH-02-012
#[allow(clippy::too_many_arguments)]
pub fn hydrogen_transition_wavelength(
    n_upper: u32,
    n_lower: u32,
    z: u32,
    reduced_mass: Mass,
    alpha: f64,
    c: f64,
    h_planck: f64,
) -> Result<Length, QuantumError> {
    if n_upper <= n_lower || n_lower == 0 {
        return Err(err("transition requires n_upper > n_lower >= 1"));
    }
    let upper = hydrogen_energy_level(n_upper, z, reduced_mass, alpha, c)?.value();
    let lower = hydrogen_energy_level(n_lower, z, reduced_mass, alpha, c)?.value();
    let delta = upper - lower;
    if delta <= 0.0 {
        return Err(err("emission transition must have positive energy"));
    }
    Ok(Length::new(h_planck * c / delta))
}

/// Numerical eigenvalue of the finite-difference infinite-well Hamiltonian.
///
/// The interior grid has `grid` points with Dirichlet `ψ = 0` at both walls; the symmetric
/// tridiagonal matrix is solved by Sturm-sequence bisection (an independent algorithm from the
/// closed-form level formula). `n_index` is 1-based.
///
/// Terms: PH-02-012
pub fn box_eigenvalue_numeric(
    n_index: usize,
    grid: usize,
    mass: Mass,
    width: Length,
    hbar: AngularMomentum,
) -> Result<Energy, QuantumError> {
    if grid < 2 || n_index == 0 || n_index > grid {
        return Err(err(format!(
            "bad box diagonalization request: grid={grid}, n={n_index}"
        )));
    }
    let dx = width.value() / (grid as f64 + 1.0);
    let h = hbar.value();
    let t = h * h / (2.0 * mass.value() * dx * dx);
    let diag = 2.0 * t;
    let off2 = t * t;
    let count_below = |x: f64| -> usize {
        let mut pivot = diag - x;
        let mut count = usize::from(pivot < 0.0);
        for _ in 1..grid {
            if pivot.abs() < 1e-300 {
                pivot = 1e-300;
            }
            pivot = (diag - x) - off2 / pivot;
            if pivot < 0.0 {
                count += 1;
            }
        }
        count
    };
    let k = n_index - 1;
    let mut lo = 0.0_f64;
    let mut hi = 4.0 * t;
    while count_below(hi) <= k {
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if count_below(mid) <= k {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Energy::new(0.5 * (lo + hi)))
}

/// One Crank–Nicolson step of the 1-D Schrödinger equation with Dirichlet endpoints.
///
/// The state has `N` interior grid points spaced by `dx`; the potential is sampled on the same
/// points in joule. The result is normalized by the unitary update, not by renormalizing.
///
/// Terms: PH-02-013
pub fn crank_nicolson_evolve(
    initial: &[Complex],
    potential: &[f64],
    mass: Mass,
    dx: Length,
    dt: Time,
    hbar: AngularMomentum,
    steps: usize,
) -> Result<Vec<Complex>, QuantumError> {
    let n = initial.len();
    if n < 2 || potential.len() != n {
        return Err(err(format!(
            "crank-nicolson needs a state and potential of the same length >= 2 (got {n}, {})",
            potential.len()
        )));
    }
    let h = hbar.value();
    let m = mass.value();
    let dxv = dx.value();
    let dtv = dt.value();
    let beta = Complex::new(0.0, -h * dtv / (4.0 * m * dxv * dxv));
    let mut lower = vec![Complex::ZERO; n];
    let mut upper = vec![Complex::ZERO; n];
    let mut diag = vec![Complex::ZERO; n];
    let mut pot_term = vec![Complex::ZERO; n];
    for i in 0..n {
        pot_term[i] = Complex::new(0.0, dtv * potential[i] / (2.0 * h));
        diag[i] = Complex::new(1.0, 0.0) - beta.scale(2.0) + pot_term[i];
        if i > 0 {
            lower[i] = beta;
        }
        if i + 1 < n {
            upper[i] = beta;
        }
    }
    let mut state = initial.to_vec();
    let mut rhs = vec![Complex::ZERO; n];
    let mut cprime = vec![Complex::ZERO; n];
    let mut dprime = vec![Complex::ZERO; n];
    for _ in 0..steps {
        for i in 0..n {
            let mut d2 = state[i].scale(-2.0);
            if i > 0 {
                d2 = d2 + state[i - 1];
            }
            if i + 1 < n {
                d2 = d2 + state[i + 1];
            }
            rhs[i] = state[i] - beta * d2 - pot_term[i] * state[i];
        }
        cprime[0] = upper[0] / diag[0];
        dprime[0] = rhs[0] / diag[0];
        for i in 1..n {
            let denom = diag[i] - lower[i] * cprime[i - 1];
            cprime[i] = if i + 1 < n {
                upper[i] / denom
            } else {
                Complex::ZERO
            };
            dprime[i] = (rhs[i] - lower[i] * dprime[i - 1]) / denom;
        }
        state[n - 1] = dprime[n - 1];
        for i in (0..n - 1).rev() {
            state[i] = dprime[i] - cprime[i] * state[i + 1];
        }
    }
    Ok(state)
}

/// Integral of `|ψ|²` over the grid (`dx` times the sum of squares).
///
/// Terms: PH-02-013
pub fn norm_squared(state: &[Complex], dx: Length) -> f64 {
    state.iter().map(|c| c.norm2()).sum::<f64>() * dx.value()
}

/// Inner product `∫ ψ₁* ψ₂ dx` (without conjugating the second argument).
///
/// Terms: PH-02-013
pub fn inner_product(a: &[Complex], b: &[Complex], dx: Length) -> Complex {
    let mut sum = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        sum = sum + x.conj() * *y;
    }
    sum.scale(dx.value())
}

// ---------------------------------------------------------------------------
// Fourier transform, wave packets and the uncertainty relation
// ---------------------------------------------------------------------------

/// In-place radix-2 complex FFT of a power-of-two length (prefactor 1, sign -i).
///
/// Terms: PH-02-017
pub fn fft(input: &[Complex]) -> Result<Vec<Complex>, QuantumError> {
    let n = input.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(err(format!("FFT length {n} is not a power of two")));
    }
    let mut a = input.to_vec();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let angle = -std::f64::consts::TAU / len as f64;
        let wlen = Complex::new(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex::new(1.0, 0.0);
            for offset in 0..len / 2 {
                let u = a[start + offset];
                let v = a[start + offset + len / 2] * w;
                a[start + offset] = u + v;
                a[start + offset + len / 2] = u - v;
                w = w * wlen;
            }
        }
        len <<= 1;
    }
    Ok(a)
}

/// Momentum spectrum `(p, |ψ̃(p)|²)` of a periodic 1-D wave function.
///
/// `state` is sampled uniformly with spacing `dx`; `p` is in kg m s^-1 and `|ψ̃|²` in
/// (kg m s^-1)^-1. The result is sorted by momentum.
///
/// Terms: PH-02-017
pub fn momentum_spectrum(
    state: &[Complex],
    dx: Length,
    hbar: AngularMomentum,
) -> Result<Vec<(f64, f64)>, QuantumError> {
    let n = state.len();
    let transformed = fft(state)?;
    let dxv = dx.value();
    let h = hbar.value();
    let dp = std::f64::consts::TAU * h / (n as f64 * dxv);
    let pref = dxv * dxv / (std::f64::consts::TAU * h);
    let mut out: Vec<(f64, f64)> = transformed
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let kk = if k < n / 2 {
                k as f64
            } else {
                k as f64 - n as f64
            };
            (kk * dp, c.norm2() * pref)
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

/// Standard deviations `(Δx, Δp)` of a wave function on a uniform periodic grid.
///
/// The grid is taken centered at zero. Fails when the norm is zero or the length is not a
/// power of two.
///
/// Terms: PH-02-017
pub fn wavefunction_moments(
    state: &[Complex],
    dx: Length,
    hbar: AngularMomentum,
) -> Result<(Length, Momentum), QuantumError> {
    let n = state.len();
    if n < 2 || !n.is_power_of_two() {
        return Err(err(format!(
            "wave-function length {n} is not a power of two"
        )));
    }
    let dxv = dx.value();
    let norm = norm_squared(state, dx);
    if norm <= 0.0 {
        return Err(err("wave function has zero norm"));
    }
    let mut mean_x = 0.0;
    for (i, c) in state.iter().enumerate() {
        let x = (i as f64 - n as f64 / 2.0) * dxv;
        mean_x += x * c.norm2();
    }
    mean_x *= dxv / norm;
    let mut var_x = 0.0;
    for (i, c) in state.iter().enumerate() {
        let x = (i as f64 - n as f64 / 2.0) * dxv;
        var_x += (x - mean_x).powi(2) * c.norm2();
    }
    var_x *= dxv / norm;

    let spectrum = momentum_spectrum(state, dx, hbar)?;
    let dp_step = std::f64::consts::TAU * hbar.value() / (n as f64 * dxv);
    let total: f64 = spectrum.iter().map(|(_, w)| *w).sum::<f64>() * dp_step;
    if total <= 0.0 || !total.is_finite() {
        return Err(err("momentum spectrum has no weight"));
    }
    let mut mean_p = 0.0;
    for (p, w) in &spectrum {
        mean_p += p * w * dp_step;
    }
    mean_p /= total;
    let mut var_p = 0.0;
    for (p, w) in &spectrum {
        var_p += (p - mean_p).powi(2) * w * dp_step;
    }
    var_p /= total;
    Ok((Length::new(var_x.sqrt()), Momentum::new(var_p.sqrt())))
}

/// Normalized Gaussian wave packet `(2π σ²)^(-1/4) exp(-(x-x₀)²/(4σ²)) exp(i k₀ x)`.
///
/// The result is in m^(-1/2); `x`, `x0` and `sigma` are in m and `k0` in rad m^-1.
///
/// Terms: PH-02-017
pub fn gaussian_wavepacket(x: f64, x0: f64, sigma: f64, k0: f64) -> Complex {
    let norm = (2.0 * std::f64::consts::PI * sigma * sigma).powf(-0.25);
    let envelope = norm * (-(x - x0).powi(2) / (4.0 * sigma * sigma)).exp();
    Complex::new(envelope * (k0 * x).cos(), envelope * (k0 * x).sin())
}

// ---------------------------------------------------------------------------
// Tunneling through a rectangular barrier
// ---------------------------------------------------------------------------

/// Closed-form transmission probability of a rectangular barrier (Griffiths, Quantum Mechanics).
///
/// Terms: PH-02-016
pub fn barrier_transmission_exact(
    energy: Energy,
    barrier: Energy,
    width: Length,
    mass: Mass,
    hbar: AngularMomentum,
) -> Result<f64, QuantumError> {
    let e = energy.value();
    let v = barrier.value();
    let a = width.value();
    let m = mass.value();
    let h = hbar.value();
    if e <= 0.0 || v < 0.0 || a < 0.0 || m <= 0.0 || h <= 0.0 {
        return Err(err("barrier parameters out of range"));
    }
    if v == 0.0 || a == 0.0 {
        return Ok(1.0);
    }
    if (e - v).abs() <= 1e-12 * e.max(v) {
        let t = 1.0 / (1.0 + m * v * a * a / (2.0 * h * h));
        return Ok(t);
    }
    if e < v {
        let kappa = (2.0 * m * (v - e)).sqrt() / h;
        let sinh = (kappa * a).sinh();
        let t = 1.0 / (1.0 + v * v * sinh * sinh / (4.0 * e * (v - e)));
        Ok(t)
    } else {
        let k2 = (2.0 * m * (e - v)).sqrt() / h;
        let sin = (k2 * a).sin();
        let t = 1.0 / (1.0 + v * v * sin * sin / (4.0 * e * (e - v)));
        Ok(t)
    }
}

/// Result of solving the 1-D scattering problem numerically.
///
/// Terms: PH-02-016
#[derive(Debug, Clone, PartialEq)]
pub struct ScatteringResult {
    /// Transmission probability.
    pub transmission: echo_core::units::Dimensionless,
    /// Reflection probability.
    pub reflection: echo_core::units::Dimensionless,
    /// Positions measured from the left barrier face, in m.
    pub positions: Vec<Length>,
    /// `|ψ(x)|²` for unit incident amplitude, in m^-1.
    pub probability_density: Vec<f64>,
}

type Mat2 = [[f64; 2]; 2];

fn mat2_mul(a: Mat2, b: Mat2) -> Mat2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

fn mat2_add_scaled(a: Mat2, b: Mat2, s: f64) -> Mat2 {
    [
        [a[0][0] + s * b[0][0], a[0][1] + s * b[0][1]],
        [a[1][0] + s * b[1][0], a[1][1] + s * b[1][1]],
    ]
}

/// Numerical scattering solution by RK4 integration of the stationary Schrödinger equation.
///
/// The fundamental matrix is integrated across the barrier in `steps` RK4 steps and the
/// transmitted and reflected amplitudes are matched to plane waves on both sides. This is an
/// independent numerical solution from the closed-form transmission formula.
///
/// Terms: PH-02-016
pub fn barrier_scattering_rk4(
    energy: Energy,
    barrier: Energy,
    width: Length,
    mass: Mass,
    hbar: AngularMomentum,
    steps: usize,
) -> Result<ScatteringResult, QuantumError> {
    let e = energy.value();
    let v = barrier.value();
    let a = width.value();
    let m = mass.value();
    let h = hbar.value();
    if e <= 0.0 || m <= 0.0 || h <= 0.0 || a < 0.0 || steps == 0 {
        return Err(err("bad scattering parameters"));
    }
    let k0_sq = 2.0 * m * e / (h * h);
    let k0 = k0_sq.sqrt();
    let k_in_sq = 2.0 * m * (e - v) / (h * h);
    let a_mat = [[0.0, 1.0], [-k_in_sq, 0.0]];
    let hstep = a / steps as f64;

    // Fundamental matrix P maps [ψ; ψ'] at the left face to the right face.
    let mut p: Mat2 = [[1.0, 0.0], [0.0, 1.0]];
    for _ in 0..steps {
        let k1 = mat2_mul(a_mat, p);
        let k2 = mat2_mul(a_mat, mat2_add_scaled(p, k1, 0.5 * hstep));
        let k3 = mat2_mul(a_mat, mat2_add_scaled(p, k2, 0.5 * hstep));
        let k4 = mat2_mul(a_mat, mat2_add_scaled(p, k3, hstep));
        let mut sum = p;
        sum = mat2_add_scaled(sum, k1, hstep / 6.0);
        sum = mat2_add_scaled(sum, k2, hstep / 3.0);
        sum = mat2_add_scaled(sum, k3, hstep / 3.0);
        sum = mat2_add_scaled(sum, k4, hstep / 6.0);
        p = sum;
    }

    let ik0 = Complex::new(0.0, k0);
    let p00 = Complex::new(p[0][0], 0.0);
    let p01 = Complex::new(p[0][1], 0.0);
    let p10 = Complex::new(p[1][0], 0.0);
    let p11 = Complex::new(p[1][1], 0.0);
    let a11 = p00 - p01 * ik0;
    let a21 = p10 - p11 * ik0;
    let b1 = -(p00 + p01 * ik0);
    let b2 = -(p10 + p11 * ik0);
    let a12 = Complex::new(-1.0, 0.0);
    let a22 = -ik0;
    let det = a11 * a22 - a12 * a21;
    if det.norm2() == 0.0 {
        return Err(err("scattering determinant vanished"));
    }
    let r = (b1 * a22 - a12 * b2) / det;
    let t = (a11 * b2 - b1 * a21) / det;
    let transmission = t.norm2();
    let reflection = r.norm2();

    // Profile by integrating [ψ, ψ'] from the left with the incident plus reflected amplitude.
    let mut state = [
        Complex::new(1.0 + r.re, r.im),
        ik0 * (Complex::new(1.0, 0.0) - r),
    ];
    let deriv = |s: [Complex; 2]| -> [Complex; 2] { [s[1], s[0].scale(-k_in_sq)] };
    let mut positions = Vec::with_capacity(steps + 1);
    let mut density = Vec::with_capacity(steps + 1);
    positions.push(Length::new(0.0));
    density.push(state[0].norm2());
    for i in 1..=steps {
        let k1 = deriv(state);
        let mut s2 = state;
        for c in 0..2 {
            s2[c] = state[c] + k1[c].scale(0.5 * hstep);
        }
        let k2 = deriv(s2);
        let mut s3 = state;
        for c in 0..2 {
            s3[c] = state[c] + k2[c].scale(0.5 * hstep);
        }
        let k3 = deriv(s3);
        let mut s4 = state;
        for c in 0..2 {
            s4[c] = state[c] + k3[c].scale(hstep);
        }
        let k4 = deriv(s4);
        for c in 0..2 {
            state[c] =
                state[c] + (k1[c] + k2[c].scale(2.0) + k3[c].scale(2.0) + k4[c]).scale(hstep / 6.0);
        }
        positions.push(Length::new(i as f64 * hstep));
        density.push(state[0].norm2());
    }

    Ok(ScatteringResult {
        transmission: echo_core::units::Dimensionless::new(transmission),
        reflection: echo_core::units::Dimensionless::new(reflection),
        positions,
        probability_density: density,
    })
}

// ---------------------------------------------------------------------------
// Qubit superposition and spin
// ---------------------------------------------------------------------------

/// Amplitude of the equal superposition `(|0> + e^{iφ}|1>)/√2`.
///
/// Terms: PH-02-014
pub fn qubit_plus_phase(phase: f64) -> [Complex; 2] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [
        Complex::new(s, 0.0),
        Complex::new(s * phase.cos(), s * phase.sin()),
    ]
}

/// Basis state `|+> = (|0> + |1>)/√2`.
///
/// Terms: PH-02-014
pub fn qubit_plus_basis() -> [Complex; 2] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [Complex::new(s, 0.0), Complex::new(s, 0.0)]
}

/// Born probability `|<basis|state>|²` for normalized `state` and `basis`.
///
/// Terms: PH-02-014
pub fn born_probability(state: &[Complex], basis: &[Complex]) -> f64 {
    let mut inner = Complex::ZERO;
    for (b, s) in basis.iter().zip(state) {
        inner = inner + b.conj() * *s;
    }
    inner.norm2()
}

/// Larmor precession angular frequency `ω = g μ_B B / ħ = g e B / (2 m)` of an electron spin.
///
/// The reduced Planck constant cancels in the ratio `μ_B/ħ`.
///
/// Terms: PH-02-019
pub fn spin_precession_frequency(
    g: f64,
    field_tesla: f64,
    charge: ElectricCharge,
    mass: Mass,
) -> Frequency {
    Frequency::new(g * charge.value() * field_tesla / (2.0 * mass.value()))
}

/// Zeeman splitting `ΔE = g μ_B B = ħ ω`.
///
/// Terms: PH-02-019
pub fn spin_zeeman_splitting(
    g: f64,
    field_tesla: f64,
    charge: ElectricCharge,
    mass: Mass,
    hbar: AngularMomentum,
) -> Energy {
    let omega = spin_precession_frequency(g, field_tesla, charge, mass).value();
    Energy::new(hbar.value() * omega)
}

/// Numerically integrates a spin-1/2 state in a field along x with RK4.
///
/// Returns the state at `t = n dt` for `n = 0..=steps`. The Hamiltonian is
/// `H = (g e ħ B / (2 m)) σ_x / 2 = ħ ω σ_x / 2`.
///
/// Terms: PH-02-019
pub fn spin_evolve_rk4(
    initial: [Complex; 2],
    g: f64,
    field_tesla: f64,
    charge: ElectricCharge,
    mass: Mass,
    dt: Time,
    steps: usize,
) -> Result<Vec<[Complex; 2]>, QuantumError> {
    if steps == 0 || dt.value() <= 0.0 {
        return Err(err("spin evolution needs positive dt and steps"));
    }
    let omega = spin_precession_frequency(g, field_tesla, charge, mass).value();
    let factor = Complex::new(0.0, -omega / 2.0);
    let deriv = |psi: [Complex; 2]| -> [Complex; 2] { [factor * psi[1], factor * psi[0]] };
    let h = dt.value();
    let mut state = initial;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(state);
    for _ in 0..steps {
        let k1 = deriv(state);
        let s2 = [
            state[0] + k1[0].scale(0.5 * h),
            state[1] + k1[1].scale(0.5 * h),
        ];
        let k2 = deriv(s2);
        let s3 = [
            state[0] + k2[0].scale(0.5 * h),
            state[1] + k2[1].scale(0.5 * h),
        ];
        let k3 = deriv(s3);
        let s4 = [state[0] + k3[0].scale(h), state[1] + k3[1].scale(h)];
        let k4 = deriv(s4);
        for c in 0..2 {
            state[c] =
                state[c] + (k1[c] + k2[c].scale(2.0) + k3[c].scale(2.0) + k4[c]).scale(h / 6.0);
        }
        out.push(state);
    }
    Ok(out)
}

/// Expectation value `<σ_z> = |↑|² - |↓|²` of a two-component spin state.
///
/// Terms: PH-02-019
pub fn spin_z_expectation(state: [Complex; 2]) -> f64 {
    state[0].norm2() - state[1].norm2()
}

// ---------------------------------------------------------------------------
// Two-qubit entanglement
// ---------------------------------------------------------------------------

/// Pure state of two qubits in the basis `|00>, |01>, |10>, |11>`.
///
/// Terms: PH-02-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoQubitState {
    /// Four complex amplitudes.
    pub amplitude: [Complex; 4],
}

/// Singlet state `(|01> - |10>)/√2`.
///
/// Terms: PH-02-015
pub fn singlet_state() -> TwoQubitState {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    TwoQubitState {
        amplitude: [
            Complex::ZERO,
            Complex::new(s, 0.0),
            Complex::new(-s, 0.0),
            Complex::ZERO,
        ],
    }
}

/// Spin eigenstate along a direction in the x-y plane at angle `angle` with outcome `+1`/`-1`.
///
/// Terms: PH-02-015, PH-02-019
pub fn spin_axis_eigenstate(angle: f64, outcome: i8) -> Result<[Complex; 2], QuantumError> {
    let sign = match outcome {
        1 => 1.0,
        -1 => -1.0,
        _ => return Err(err(format!("spin outcome must be +1 or -1, got {outcome}"))),
    };
    let s = std::f64::consts::FRAC_1_SQRT_2 * sign;
    Ok([
        Complex::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
        Complex::new(s * angle.cos(), s * angle.sin()),
    ])
}

/// Joint probabilities `P(a, b)` of outcomes `+1, -1` along angles `angle_a`, `angle_b`.
///
/// Entry `[i][j]` corresponds to `a = +1` for `i = 0`, `-1` for `i = 1` (and likewise for `b`).
///
/// Terms: PH-02-015
pub fn joint_probabilities(
    state: &TwoQubitState,
    angle_a: f64,
    angle_b: f64,
) -> Result<[[f64; 2]; 2], QuantumError> {
    let mut out = [[0.0; 2]; 2];
    for (ia, outcome_a) in [1i8, -1].into_iter().enumerate() {
        let ua = spin_axis_eigenstate(angle_a, outcome_a)?;
        for (ib, outcome_b) in [1i8, -1].into_iter().enumerate() {
            let ub = spin_axis_eigenstate(angle_b, outcome_b)?;
            let mut amp = Complex::ZERO;
            for (i, ua_i) in ua.iter().enumerate() {
                for (j, ub_j) in ub.iter().enumerate() {
                    amp = amp + ua_i.conj() * ub_j.conj() * state.amplitude[2 * i + j];
                }
            }
            out[ia][ib] = amp.norm2();
        }
    }
    Ok(out)
}

/// Reduced density matrix of qubit A after tracing out qubit B.
///
/// Terms: PH-02-015
pub fn reduced_density_a(state: &TwoQubitState) -> [[Complex; 2]; 2] {
    let mut rho = [[Complex::ZERO; 2]; 2];
    for (i, row) in rho.iter_mut().enumerate() {
        for (k, cell) in row.iter_mut().enumerate() {
            let mut sum = Complex::ZERO;
            for j in 0..2 {
                sum = sum + state.amplitude[2 * i + j] * state.amplitude[2 * k + j].conj();
            }
            *cell = sum;
        }
    }
    rho
}

/// Purity `Tr(ρ²)` of a 2×2 Hermitian density matrix.
///
/// Terms: PH-02-015
pub fn purity_2x2(rho: &[[Complex; 2]; 2]) -> f64 {
    rho.iter().flatten().map(|c| c.norm2()).sum()
}

/// Von Neumann entropy `-Σ λ ln λ` of a 2×2 density matrix.
///
/// Terms: PH-02-015
pub fn von_neumann_entropy_2x2(rho: &[[Complex; 2]; 2]) -> Result<f64, QuantumError> {
    let trace = (rho[0][0] + rho[1][1]).re;
    let det = (rho[0][0] * rho[1][1] - rho[0][1] * rho[1][0]).re;
    let disc = (0.25 * trace * trace - det).max(0.0).sqrt();
    let lambda1 = 0.5 * trace + disc;
    let lambda2 = 0.5 * trace - disc;
    if lambda1 < -1e-12 || lambda2 < -1e-12 {
        return Err(err(format!(
            "density matrix is not positive definite: eigenvalues {lambda1}, {lambda2}"
        )));
    }
    let mut entropy = 0.0;
    for lambda in [lambda1, lambda2] {
        if lambda > 0.0 {
            entropy -= lambda * lambda.ln();
        }
    }
    Ok(entropy)
}

// ---------------------------------------------------------------------------
// Decoherence (phase damping master equation)
// ---------------------------------------------------------------------------

/// Two-level density matrix.
///
/// Terms: PH-02-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DensityMatrix2 {
    /// Matrix entries `ρ[i][j]`.
    pub rho: [[Complex; 2]; 2],
}

fn mul_mat(rho: &[[Complex; 2]; 2], other: &[[Complex; 2]; 2]) -> [[Complex; 2]; 2] {
    let mut out = [[Complex::ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let mut sum = Complex::ZERO;
            for k in 0..2 {
                sum = sum + rho[i][k] * other[k][j];
            }
            out[i][j] = sum;
        }
    }
    out
}

/// Initial pure equal superposition density matrix `ρ = |+><+|` in the z basis.
///
/// Terms: PH-02-018
pub fn pure_plus_density() -> DensityMatrix2 {
    let half = Complex::new(0.5, 0.0);
    DensityMatrix2 {
        rho: [[half, half], [half, half]],
    }
}

/// Lindblad right-hand side for pure phase damping with `L = √(Γ/2) σ_z`.
///
/// This gives `dρ₀₁/dt = -Γ ρ₀₁` and leaves populations unchanged.
///
/// Terms: PH-02-018
pub fn phase_damping_rhs(rho: &DensityMatrix2, gamma_per_s: f64) -> DensityMatrix2 {
    let l = (0.5 * gamma_per_s).sqrt();
    let lmat = [
        [Complex::new(l, 0.0), Complex::ZERO],
        [Complex::ZERO, Complex::new(-l, 0.0)],
    ];
    let ldag = lmat;
    let l_rho = mul_mat(&lmat, &rho.rho);
    let l_rho_ldag = mul_mat(&l_rho, &ldag);
    let ldl = mul_mat(&ldag, &lmat);
    let ldl_rho = mul_mat(&ldl, &rho.rho);
    let rho_ldl = mul_mat(&rho.rho, &ldl);
    let mut out = [[Complex::ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            out[i][j] = l_rho_ldag[i][j] - (ldl_rho[i][j] + rho_ldl[i][j]).scale(0.5);
        }
    }
    DensityMatrix2 { rho: out }
}

/// Integrates the phase-damping Lindblad equation with RK4.
///
/// Returns the density matrix at `t = n dt` for `n = 0..=steps`.
///
/// Terms: PH-02-018
pub fn evolve_phase_damping_rk4(
    initial: &DensityMatrix2,
    gamma_per_s: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<DensityMatrix2>, QuantumError> {
    if gamma_per_s < 0.0 || !gamma_per_s.is_finite() || dt.value() <= 0.0 || steps == 0 {
        return Err(err("invalid decoherence parameters"));
    }
    let mut state = *initial;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(state);
    let h = dt.value();
    for _ in 0..steps {
        let k1 = phase_damping_rhs(&state, gamma_per_s);
        let s2 = add_scaled(&state, &k1, 0.5 * h);
        let k2 = phase_damping_rhs(&s2, gamma_per_s);
        let s3 = add_scaled(&state, &k2, 0.5 * h);
        let k3 = phase_damping_rhs(&s3, gamma_per_s);
        let s4 = add_scaled(&state, &k3, h);
        let k4 = phase_damping_rhs(&s4, gamma_per_s);
        let mut next = [[Complex::ZERO; 2]; 2];
        for (i, row) in next.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = state.rho[i][j]
                    + (k1.rho[i][j]
                        + k2.rho[i][j].scale(2.0)
                        + k3.rho[i][j].scale(2.0)
                        + k4.rho[i][j])
                        .scale(h / 6.0);
            }
        }
        state = DensityMatrix2 { rho: next };
        out.push(state);
    }
    Ok(out)
}

fn add_scaled(state: &DensityMatrix2, deriv: &DensityMatrix2, scale: f64) -> DensityMatrix2 {
    let mut rho = [[Complex::ZERO; 2]; 2];
    for (i, row) in rho.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = state.rho[i][j] + deriv.rho[i][j].scale(scale);
        }
    }
    DensityMatrix2 { rho }
}

/// Trace of a two-level density matrix.
///
/// Terms: PH-02-018
pub fn trace_density(rho: &DensityMatrix2) -> f64 {
    (rho.rho[0][0] + rho.rho[1][1]).re
}

// ---------------------------------------------------------------------------
// Quantum statistics: fermions, bosons and the Pauli principle
// ---------------------------------------------------------------------------

/// Fermi–Dirac occupation `f(E) = 1 / (exp((E-μ)/(k_B T)) + 1)`.
///
/// `k_b` is the Boltzmann constant in J K^-1.
///
/// Terms: PH-02-020, PH-02-035
pub fn fermi_dirac(energy: Energy, mu: Energy, temperature: Temperature, k_b: f64) -> f64 {
    let kt = k_b * temperature.value();
    if kt <= 0.0 {
        return if energy.value() < mu.value() {
            1.0
        } else if energy.value() > mu.value() {
            0.0
        } else {
            0.5
        };
    }
    let x = (energy.value() - mu.value()) / kt;
    if x > 700.0 {
        0.0
    } else if x < -700.0 {
        1.0
    } else {
        1.0 / (x.exp() + 1.0)
    }
}

/// Bose–Einstein occupation `n(E) = 1 / (exp((E-μ)/(k_B T)) - 1)`.
///
/// Fails when `T <= 0` or `E <= μ` (where the occupation diverges or is undefined).
///
/// Terms: PH-02-021
pub fn bose_einstein(
    energy: Energy,
    mu: Energy,
    temperature: Temperature,
    k_b: f64,
) -> Result<f64, QuantumError> {
    let kt = k_b * temperature.value();
    if kt <= 0.0 {
        return Err(err("boson temperature must be positive"));
    }
    let diff = energy.value() - mu.value();
    if diff <= 0.0 {
        return Err(err("boson energy must exceed the chemical potential"));
    }
    let x = diff / kt;
    if x > 700.0 {
        return Ok(0.0);
    }
    Ok(1.0 / x.exp_m1())
}

fn dos_coefficient(mass: Mass, hbar: AngularMomentum) -> f64 {
    (1.0 / (2.0 * std::f64::consts::PI * std::f64::consts::PI))
        * (2.0 * mass.value() / (hbar.value() * hbar.value())).powf(1.5)
}

fn simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

/// Numerical Fermi momentum energy from `n = ∫₀^E_F g(E) dE` by bisection and quadrature.
///
/// The density of states includes the spin degeneracy 2:
/// `g(E) = (1/(2π²))(2m/ħ²)^(3/2) √E`.
///
/// Terms: PH-02-020, PH-02-035
pub fn fermi_energy_numeric(
    number_density_m3: f64,
    mass: Mass,
    hbar: AngularMomentum,
) -> Result<Energy, QuantumError> {
    let n = number_density_m3;
    if n <= 0.0 || mass.value() <= 0.0 || hbar.value() <= 0.0 {
        return Err(err("bad Fermi gas parameters"));
    }
    let c = dos_coefficient(mass, hbar);
    let integrated = |ef: f64| -> f64 {
        // E = ef t² removes the √E endpoint singularity.
        simpson(
            |t| {
                let e = ef * t * t;
                2.0 * ef * t * c * e.sqrt()
            },
            0.0,
            1.0,
            400,
        )
    };
    let mut hi = hbar.value().powi(2) * n.powf(2.0 / 3.0) / (2.0 * mass.value());
    if !(hi.is_finite() && hi > 0.0) {
        hi = 1e-30;
    }
    while integrated(hi) < n {
        hi *= 2.0;
        if !hi.is_finite() {
            return Err(err("could not bracket the Fermi energy"));
        }
    }
    let mut lo = 0.0;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if integrated(mid) < n {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Energy::new(0.5 * (lo + hi)))
}

/// Numerical chemical potential at finite temperature from `n = ∫ g(E) f(E) dE`.
///
/// Terms: PH-02-020
pub fn fermi_mu_numeric(
    number_density_m3: f64,
    mass: Mass,
    hbar: AngularMomentum,
    temperature: Temperature,
    k_b: f64,
) -> Result<Energy, QuantumError> {
    let n = number_density_m3;
    let temp = temperature.value();
    if n <= 0.0 || temp <= 0.0 || k_b <= 0.0 {
        return Err(err("bad Fermi gas parameters"));
    }
    let ef = fermi_energy_numeric(number_density_m3, mass, hbar)?.value();
    let c = dos_coefficient(mass, hbar);
    let kt = k_b * temp;
    let emax = ef + 40.0 * kt;
    let integral = |mu: f64| -> f64 {
        simpson(
            |t| {
                let e = emax * t * t;
                let g = c * e.sqrt();
                let f = fermi_dirac(Energy::new(e), Energy::new(mu), temperature, k_b);
                g * f * 2.0 * emax * t
            },
            0.0,
            1.0,
            2000,
        )
    };
    let mut lo = (ef - 20.0 * kt).max(0.0);
    let mut hi = ef + 20.0 * kt;
    while integral(lo) > n && lo > 0.0 {
        lo *= 0.5;
    }
    while integral(hi) < n {
        hi += 20.0 * kt;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if integral(mid) < n {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Energy::new(0.5 * (lo + hi)))
}

/// Numerical pressure `p = (2/3) ∫₀^E_F E g(E) dE` of a zero-temperature free electron gas.
///
/// Terms: PH-02-020, PH-02-035
pub fn fermi_pressure_numeric(
    number_density_m3: f64,
    mass: Mass,
    hbar: AngularMomentum,
) -> Result<Pressure, QuantumError> {
    let ef = fermi_energy_numeric(number_density_m3, mass, hbar)?.value();
    let c = dos_coefficient(mass, hbar);
    // E = ef t²; E g(E) dE = 2 c ef^(5/2) t^4 dt.
    let integral = simpson(|t| 2.0 * c * ef.powf(2.5) * t.powi(4), 0.0, 1.0, 1000);
    Ok(Pressure::new((2.0 / 3.0) * integral))
}

/// Numerical Planck energy density `u(T) = ∫ (8π h ν³/c³)/(exp(hν/k_BT)-1) dν`.
///
/// The integral is in W m^-3. `k_b` is in J K^-1, `h` in J s and `c` in m s^-1.
///
/// Terms: PH-02-021
pub fn planck_energy_density_numeric(
    temperature: Temperature,
    k_b: f64,
    h_planck: f64,
    c: f64,
) -> Result<f64, QuantumError> {
    let temp = temperature.value();
    if temp <= 0.0 || k_b <= 0.0 || h_planck <= 0.0 || c <= 0.0 {
        return Err(err("bad black-body parameters"));
    }
    let kt = k_b * temp;
    let x_max = 60.0_f64;
    let t_max = x_max.sqrt();
    let integral = simpson(
        |t| {
            let x = t * t;
            let value = if x < 1e-12 {
                // x³/(e^x - 1) → x².
                x * x
            } else {
                x * x * x / x.exp_m1()
            };
            value * 2.0 * t
        },
        0.0,
        t_max,
        2000,
    );
    let prefactor = 8.0 * std::f64::consts::PI * kt.powi(4) / (h_planck.powi(3) * c.powi(3));
    Ok(prefactor * integral)
}

// ---------------------------------------------------------------------------
// Symmetric eigensolver and exchange interaction
// ---------------------------------------------------------------------------

/// Eigenvalues of a small real symmetric matrix by cyclic Jacobi rotations, sorted ascending.
///
/// Terms: PH-02-036
#[allow(clippy::needless_range_loop)]
pub fn symmetric_eigenvalues(matrix: &[Vec<f64>]) -> Result<Vec<f64>, QuantumError> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return Err(err("matrix must be non-empty and square"));
    }
    for i in 0..n {
        for j in 0..n {
            if !matrix[i][j].is_finite() {
                return Err(err("matrix has a non-finite entry"));
            }
            if (matrix[i][j] - matrix[j][i]).abs() > 1e-12 * matrix[i][j].abs().max(1.0) {
                return Err(err("matrix is not symmetric"));
            }
        }
    }
    let mut a = matrix.to_vec();
    let scale = a
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-300);
    for _ in 0..100 {
        let mut off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off = off.max(a[i][j].abs());
            }
        }
        if off <= 1e-14 * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() <= 1e-16 * scale {
                    continue;
                }
                let theta = 0.5 * (2.0 * apq).atan2(a[p][p] - a[q][q]);
                let c = theta.cos();
                let s = theta.sin();
                let app = a[p][p];
                let aqq = a[q][q];
                a[p][p] = c * c * app + 2.0 * c * s * apq + s * s * aqq;
                a[q][q] = s * s * app - 2.0 * c * s * apq + c * c * aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    let new_p = c * arp + s * arq;
                    let new_q = -s * arp + c * arq;
                    a[r][p] = new_p;
                    a[p][r] = new_p;
                    a[r][q] = new_q;
                    a[q][r] = new_q;
                }
            }
        }
    }
    let mut values: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    values.sort_by(|x, y| x.total_cmp(y));
    Ok(values)
}

/// Two-spin Heisenberg Hamiltonian `H = -2 J S₁·S₂` in the `|↑↑>, |↑↓>, |↓↑>, |↓↓>` basis.
///
/// Spins are dimensionless (`S = σ/2`); the entries are in joules.
///
/// Terms: PH-02-036
pub fn heisenberg_two_spin_hamiltonian(j: Energy) -> [[f64; 4]; 4] {
    let jv = j.value();
    let mut m = [[0.0_f64; 4]; 4];
    m[0][0] = -0.5 * jv;
    m[3][3] = -0.5 * jv;
    m[1][1] = 0.5 * jv;
    m[2][2] = 0.5 * jv;
    m[1][2] = -jv;
    m[2][1] = -jv;
    m
}

/// Eigenvalues of the two-spin Heisenberg Hamiltonian by numerical diagonalization.
///
/// Terms: PH-02-036
pub fn heisenberg_eigenvalues(j: Energy) -> Result<Vec<f64>, QuantumError> {
    let m = heisenberg_two_spin_hamiltonian(j);
    let matrix: Vec<Vec<f64>> = m.iter().map(|row| row.to_vec()).collect();
    symmetric_eigenvalues(&matrix)
}

/// Singlet population fraction of two spins in thermal equilibrium, from the numerical spectrum.
///
/// The singlet is the unique (non-degenerate) level; the triplet is three-fold degenerate.
///
/// Terms: PH-02-036
pub fn heisenberg_singlet_fraction(
    j: Energy,
    temperature: Temperature,
    k_b: f64,
) -> Result<f64, QuantumError> {
    let eigenvalues = heisenberg_eigenvalues(j)?;
    let kt = k_b * temperature.value();
    if kt <= 0.0 {
        return Err(err("temperature must be positive"));
    }
    let scale = eigenvalues
        .iter()
        .map(|e| e.abs())
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let mut singlet = None;
    for e in &eigenvalues {
        let count = eigenvalues
            .iter()
            .filter(|x| (*x - *e).abs() <= 1e-9 * scale)
            .count();
        if count == 1 {
            singlet = Some(*e);
            break;
        }
    }
    let singlet = singlet.ok_or_else(|| err("no unique singlet level found"))?;
    let min = eigenvalues[0];
    let weights: Vec<f64> = eigenvalues
        .iter()
        .map(|e| (-(e - min) / kt).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let index = eigenvalues
        .iter()
        .position(|e| (e - singlet).abs() <= 1e-9 * scale)
        .ok_or_else(|| err("singlet level missing"))?;
    Ok(weights[index] / total)
}

/// Leading principal minor sign of a single-particle basis mask for fermionic algebra.
fn fermion_sign_below(mask: u32, orbital: usize) -> f64 {
    let below = mask & ((1u32 << orbital) - 1);
    if below.count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Eigenvalues of the two-site Hubbard model with two electrons (`N_up = 1, N_down = 1` plus
/// the polarized sectors), built in the six-dimensional two-electron Fock space.
///
/// Orbitals are ordered `1↑, 1↓, 2↑, 2↓`; `hopping` is `t` and `interaction` is `U`, both in
/// joules. The ground state is the singlet; the three triplet states lie at zero energy.
///
/// Terms: PH-02-036
pub fn hubbard_two_site_eigenvalues(
    hopping: Energy,
    interaction: Energy,
) -> Result<Vec<f64>, QuantumError> {
    let t = hopping.value();
    let u = interaction.value();
    if t <= 0.0 || u <= 0.0 {
        return Err(err("Hubbard parameters t and U must be positive"));
    }
    let basis: Vec<u32> = (0..16u32).filter(|m| m.count_ones() == 2).collect();
    let mut matrix = vec![vec![0.0_f64; basis.len()]; basis.len()];
    for (col, &mask) in basis.iter().enumerate() {
        let double_occupancy = f64::from(((mask & 0b0011) == 0b0011) as u8)
            + f64::from(((mask & 0b1100) == 0b1100) as u8);
        let diag = u * double_occupancy;
        if let Some(row) = basis.iter().position(|&m| m == mask) {
            matrix[row][col] += diag;
        }
        // Spin-preserving hops: 0↔2 (up), 1↔3 (down).
        for (from, to) in [(0usize, 2usize), (2, 0), (1, 3), (3, 1)] {
            if mask & (1u32 << from) == 0 {
                continue;
            }
            let sign_ann = fermion_sign_below(mask, from);
            let after_ann = mask & !(1u32 << from);
            if after_ann & (1u32 << to) != 0 {
                continue;
            }
            let sign_cre = fermion_sign_below(after_ann, to);
            let after_cre = after_ann | (1u32 << to);
            if let Some(row) = basis.iter().position(|&m| m == after_cre) {
                matrix[row][col] += -t * sign_ann * sign_cre;
            }
        }
    }
    symmetric_eigenvalues(&matrix)
}

/// Convenience wrapper: singlet-triplet splitting from the numerical Hubbard spectrum.
///
/// Returns `E_triplet - E_ground` in joules. Positive for `J > 0`.
///
/// Terms: PH-02-036
pub fn hubbard_superexchange_numeric(
    hopping: Energy,
    interaction: Energy,
) -> Result<Energy, QuantumError> {
    let eigenvalues = hubbard_two_site_eigenvalues(hopping, interaction)?;
    let scale = eigenvalues
        .iter()
        .map(|e| e.abs())
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let ground = eigenvalues[0];
    let triplet = eigenvalues
        .iter()
        .copied()
        .filter(|e| *e > ground + 1e-9 * scale)
        .fold(None, |acc: Option<f64>, e| {
            Some(match acc {
                Some(a) => a.min(e),
                None => e,
            })
        })
        .ok_or_else(|| err("Hubbard spectrum has no excited level"))?;
    Ok(Energy::new(triplet - ground))
}
