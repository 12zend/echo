//! Plane-wave reflection and transmission through fluid layers, and the
//! transmission loss of a limp panel (mass law).
//!
//! Normal incidence uses the 2×2 transfer matrix of a fluid layer acting on
//! `(p, u)`:
//! `p₁ = cos(kd)·p₂ + j Z sin(kd)·u₂`, `u₁ = (j/Z) sin(kd)·p₂ + cos(kd)·u₂`,
//! with `Z = ρc` and `k = ω/c` (the standard result; the reference is Kinsler et
//! al., *Fundamentals of Acoustics*, 4th ed., Wiley, 2000 — unverified: the
//! chapter and equation numbers were not checked against the book).
//!
//! Oblique incidence on a fluid-fluid interface uses the pressure reflection
//! coefficient `R = (m cos θᵢ − cos θₜ)/(m cos θᵢ + cos θₜ)` with `m = Z₂/Z₁`
//! and Snell's law `sin θₜ = (c₂/c₁) sin θᵢ` (Brekhovskikh & Godin, *Acoustics of
//! Layered Media I*, Springer, 1990 — unverified: the text was not checked).
//!
//! Terms: PH-17-006, PH-17-007, PH-17-008, PH-17-011, PH-17-016

use echo_core::units::{Dimensionless, Frequency, Length};

use super::{Medium, SurfaceDensity};

/// A minimal complex number for the dimensionless coefficients of this module.
///
/// Terms: PH-17-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Creates `re + j·im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Modulus `|z|`.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Squared modulus `|z|²`.
    pub fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Principal square root.
    pub fn sqrt(self) -> Self {
        let r = self.abs();
        let re = ((r + self.re) * 0.5).max(0.0).sqrt();
        let im_mag = ((r - self.re) * 0.5).max(0.0).sqrt();
        let im = if self.im < 0.0 { -im_mag } else { im_mag };
        Self::new(re, im)
    }
}

impl core::ops::Add for Complex {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl core::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

impl core::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl core::ops::Div for Complex {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let d = o.abs2();
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

/// One fluid layer of a stack.
///
/// Terms: PH-17-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    /// Fluid filling the layer.
    pub medium: Medium,
    /// Thickness along the propagation direction.
    pub thickness: Length<f64>,
}

/// Reflection and transmission of a plane wave at normal incidence.
///
/// `reflection` is `p_r / p_i` on the incident side. `transmission` is `p_t / p_i`
/// into the terminal medium. Both are dimensionless.
///
/// Terms: PH-17-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Response {
    /// Pressure reflection coefficient.
    pub reflection: Complex,
    /// Pressure transmission coefficient.
    pub transmission: Complex,
}

/// Normal-incidence response of a stack of fluid layers between an incident
/// medium and a terminal (semi-infinite) medium.
///
/// The stack is propagated from the terminal side toward the incident side.
/// The terminal starts from the outgoing wave `(p, u) = (1, 1/Z_T)`. The incident
/// pressure is then `p_i = (p₁ + Z₁ u₁)/2`, and the reflection and transmission
/// follow directly. For a lossless stack with the same medium on both sides,
/// `|R|² + |T|² = 1` must hold, which the tests check.
///
/// Terms: PH-17-006, PH-17-007
pub fn normal_incidence(
    incident: Medium,
    layers: &[Layer],
    terminal: Medium,
    frequency: Frequency<f64>,
) -> Response {
    let omega = 2.0 * core::f64::consts::PI * frequency.value();
    let z_t = terminal.impedance().value();
    let z_1 = incident.impedance().value();
    // State (p, u) at the right end of the stack.
    let mut p = Complex::new(1.0, 0.0);
    let mut u = Complex::new(1.0 / z_t, 0.0);
    for layer in layers.iter().rev() {
        let z = layer.medium.impedance().value();
        let kd = omega * layer.thickness.value() / layer.medium.c.value();
        let (s, c) = kd.sin_cos();
        let cos_k = Complex::new(c, 0.0);
        let sin_z = Complex::new(0.0, z * s); // j Z sin(kd)
        let sin_over_z = Complex::new(0.0, s / z); // j sin(kd) / Z
        let p_new = cos_k * p + sin_z * u;
        let u_new = sin_over_z * p + cos_k * u;
        p = p_new;
        u = u_new;
    }
    // At the incident side: p = p_i + p_r, u = (p_i - p_r)/Z_1, so p_i = (p + Z_1 u)/2.
    // The terminal pressure is p_t = 1 in this normalisation.
    let p_i = (p + u * Complex::new(z_1, 0.0)) * Complex::new(0.5, 0.0);
    let p_r = p - p_i;
    Response {
        reflection: p_r / p_i,
        transmission: Complex::new(1.0, 0.0) / p_i,
    }
}

/// Pressure reflection coefficient at a fluid-fluid interface for an oblique
/// incident plane wave.
///
/// `sin_theta_i` is the sine of the incidence angle from the normal, a
/// dimensionless value in `[0, 1]`. Beyond the critical angle the transmitted
/// cosine is imaginary, and the result has unit modulus (total reflection).
///
/// Terms: PH-17-006, PH-17-007
pub fn oblique_interface_reflection(
    incident: Medium,
    transmitted: Medium,
    sin_theta_i: Dimensionless<f64>,
) -> Complex {
    let s = sin_theta_i.value();
    let c1 = incident.c.value();
    let c2 = transmitted.c.value();
    let z1 = incident.impedance().value();
    let z2 = transmitted.impedance().value();
    let cos_i = Complex::new((1.0 - s * s).max(0.0).sqrt(), 0.0);
    let ratio = c2 / c1;
    let cos_t = (Complex::new(1.0 - ratio * ratio * s * s, 0.0)).sqrt();
    let num = cos_i * Complex::new(z2, 0.0) - cos_t * Complex::new(z1, 0.0);
    let den = cos_i * Complex::new(z2, 0.0) + cos_t * Complex::new(z1, 0.0);
    num / den
}

/// Transmission loss (dB) of a limp panel of surface density `m` at normal
/// incidence: `TL = 10 log₁₀(1 + (ωm/(2ρ₀c))²)`, from the series impedance
/// `Z_s = jωm`.
///
/// Terms: PH-17-016
pub fn limp_panel_transmission_loss_db(
    mass: SurfaceDensity<f64>,
    medium: Medium,
    frequency: Frequency<f64>,
) -> f64 {
    let omega = 2.0 * core::f64::consts::PI * frequency.value();
    let x = omega * mass.value() / (2.0 * medium.impedance().value());
    10.0 * (1.0 + x * x).log10()
}

/// High-mass asymptote of the mass law: `TL ≈ 20 log₁₀(π f m / (ρ₀c))` (dB).
///
/// Valid when `π f m ≫ ρ₀c`. The random-incidence law is about 5 dB lower.
///
/// Terms: PH-17-016
pub fn mass_law_asymptote_db(
    mass: SurfaceDensity<f64>,
    medium: Medium,
    frequency: Frequency<f64>,
) -> f64 {
    let x = core::f64::consts::PI * frequency.value() * mass.value() / medium.impedance().value();
    20.0 * x.log10()
}
