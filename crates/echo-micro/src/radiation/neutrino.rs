//! Vacuum neutrino oscillations (PH-02-030).
//!
//! T0 is the two-flavour formula
//! `P = sin²(2θ) sin²(Δm² L / 4 E)`; T1 is the three-flavour PMNS amplitude
//! `P(α→β) = |Σ_i U_βi U_αi* exp(-i m_i² L / 2E)|²`.
//! The default mixing angles and mass-squared differences are the card's
//! PDG 2024 approximate values (not checked against the published tables).
//!
//! Terms: PH-02-030

use echo_core::units::{Energy, Length};

use crate::radiation::{ELEMENTARY_CHARGE, HBAR, SPEED_OF_LIGHT};

/// Neutrino flavour.
///
/// Terms: PH-02-030
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Flavor {
    /// Electron neutrino.
    Electron,
    /// Muon neutrino.
    Muon,
    /// Tau neutrino.
    Tau,
}

impl Flavor {
    /// Row index in the PMNS matrix.
    ///
    /// Terms: PH-02-030
    pub fn index(self) -> usize {
        match self {
            Flavor::Electron => 0,
            Flavor::Muon => 1,
            Flavor::Tau => 2,
        }
    }
}

/// A complex number for probability amplitudes.
///
/// Terms: PH-02-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Complex number from real and imaginary parts.
    ///
    /// Terms: PH-02-030
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Complex conjugate.
    ///
    /// Terms: PH-02-030
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Product of two complex numbers.
    ///
    /// Terms: PH-02-030
    pub fn times(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    /// Product with a real scalar.
    ///
    /// Terms: PH-02-030
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// Squared modulus `|z|²`.
    ///
    /// Terms: PH-02-030
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Vacuum mixing parameters.
///
/// Terms: PH-02-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mixing {
    /// `sin² θ12`.
    pub sin2_theta12: f64,
    /// `sin² θ23`.
    pub sin2_theta23: f64,
    /// `sin² θ13`.
    pub sin2_theta13: f64,
    /// Dirac CP phase `δ_CP` (rad).
    pub delta_cp: f64,
    /// `Δm²_21` in eV².
    pub dm2_21_ev2: f64,
    /// `Δm²_31` in eV² (normal ordering positive).
    pub dm2_31_ev2: f64,
}

/// Card default mixing (PDG 2024 approximate values, not checked in this task).
///
/// Terms: PH-02-030
pub fn default_mixing() -> Mixing {
    Mixing {
        sin2_theta12: 0.31,
        sin2_theta23: 0.55,
        sin2_theta13: 0.022,
        delta_cp: 197.0_f64.to_radians(),
        dm2_21_ev2: 7.5e-5,
        dm2_31_ev2: 2.5e-3,
    }
}

/// PMNS matrix `U[flavour][mass eigenstate]` from the mixing parameters.
///
/// Terms: PH-02-030
pub fn pmns(m: &Mixing) -> [[Complex; 3]; 3] {
    let s12 = m.sin2_theta12.sqrt();
    let c12 = (1.0 - m.sin2_theta12).sqrt();
    let s23 = m.sin2_theta23.sqrt();
    let c23 = (1.0 - m.sin2_theta23).sqrt();
    let s13 = m.sin2_theta13.sqrt();
    let c13 = (1.0 - m.sin2_theta13).sqrt();
    let (sd, cd) = m.delta_cp.sin_cos();
    let e_pos = Complex::new(cd, sd);

    // Elements with e^{+iδ} use Complex arithmetic.
    let mut u = [[Complex::new(0.0, 0.0); 3]; 3];
    u[0][0] = Complex::new(c12 * c13, 0.0);
    u[0][1] = Complex::new(s12 * c13, 0.0);
    u[0][2] = Complex::new(s13 * cd, -s13 * sd);

    u[1][0] = Complex::new(-s12 * c23, 0.0).minus(Complex::new(c12 * s23 * s13, 0.0).times(e_pos));
    u[1][1] = Complex::new(c12 * c23, 0.0).minus(Complex::new(s12 * s23 * s13, 0.0).times(e_pos));
    u[1][2] = Complex::new(s23 * c13, 0.0);

    u[2][0] = Complex::new(s12 * s23, 0.0).minus(Complex::new(c12 * c23 * s13, 0.0).times(e_pos));
    u[2][1] = Complex::new(-c12 * s23, 0.0).minus(Complex::new(s12 * c23 * s13, 0.0).times(e_pos));
    u[2][2] = Complex::new(c23 * c13, 0.0);
    u
}

impl Complex {
    /// Sum of two complex numbers.
    ///
    /// Terms: PH-02-030
    pub fn plus(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    /// Difference of two complex numbers.
    ///
    /// Terms: PH-02-030
    pub fn minus(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }
}

/// Phase factor `exp(-i φ)` as a complex number.
///
/// Terms: PH-02-030
pub fn exp_minus_i(phase: f64) -> Complex {
    let (s, c) = phase.sin_cos();
    Complex::new(c, -s)
}

/// Three-flavour vacuum oscillation probability (T1).
///
/// `antineutrino` conjugates the mixing matrix. `energy` must be positive.
///
/// Terms: PH-02-030
pub fn probability(
    m: &Mixing,
    initial: Flavor,
    final_: Flavor,
    energy: Energy,
    baseline: Length,
    antineutrino: bool,
) -> f64 {
    let e = energy.value();
    if e <= 0.0 {
        return if initial == final_ { 1.0 } else { 0.0 };
    }
    let u = pmns(m);
    let dm = [0.0, m.dm2_21_ev2, m.dm2_31_ev2];
    let scale = ELEMENTARY_CHARGE * ELEMENTARY_CHARGE * baseline.value()
        / (2.0 * HBAR * SPEED_OF_LIGHT.value() * e);
    let mut amp = Complex::new(0.0, 0.0);
    for (i, dmi) in dm.iter().enumerate() {
        let mut coeff = if antineutrino {
            u[final_.index()][i].conj().times(u[initial.index()][i])
        } else {
            u[final_.index()][i].times(u[initial.index()][i].conj())
        };
        coeff = coeff.times(exp_minus_i(dmi * scale));
        amp = amp.plus(coeff);
    }
    amp.norm_sq().clamp(0.0, 1.0)
}

/// Two-flavour vacuum oscillation probability (T0).
///
/// Terms: PH-02-030
pub fn probability_two_flavour(
    dm2_ev2: f64,
    sin2_2theta: f64,
    energy: Energy,
    baseline: Length,
) -> f64 {
    let e = energy.value();
    if e <= 0.0 {
        return 0.0;
    }
    let scale = ELEMENTARY_CHARGE * ELEMENTARY_CHARGE * baseline.value()
        / (4.0 * HBAR * SPEED_OF_LIGHT.value() * e);
    let delta = dm2_ev2 * scale;
    sin2_2theta * delta.sin().powi(2)
}
