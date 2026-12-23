//! Paramagnetism, Weiss mean-field ferromagnetism and two-sublattice antiferromagnetism.
//!
//! * Langevin function `L(x) = coth x - 1/x` (classical moments).
//! * Brillouin function for spin `J` (`x = g mu_B J B / (k_B T)`).
//! * Curie constant `C_molar = mu0 N_A g^2 mu_B^2 J(J+1) / (3 k_B)`.
//! * Weiss mean field: `H_eff = H + alpha M`, `T_c = mu0 n g^2 mu_B^2 J(J+1) alpha / (3 k_B)`,
//!   reduced magnetization `m = B_J((3J/(J+1)) (T_c/T) m)` for zero field.
//! * Two-sublattice antiferromagnet: `T_N = T_c / 2` for identical sublattices with the
//!   same total density and coupling `alpha`; `chi = C / (T + T_N)` above `T_N`.
//!
//! Sources: card PH-07-017 (approximate forms; standard Weiss/Néel mean field).
//! Terms: PH-07-017, PH-07-018, PH-07-019, PH-07-020

use echo_core::units::Temperature;

use crate::plasma::NumberDensity;
use crate::plasma::constants::{BOLTZMANN, MU_0};

use super::constants::{AVOGADRO, BOHR_MAGNETON};
use super::positive;
use super::{MagneticFluxDensity, MagnetismError, Magnetization, ensure_finite};

/// Langevin function `L(x) = coth(x) - 1/x` (odd in `x`).
///
/// Uses the series `x/3 - x^3/45 + 2 x^5/945 - ...` below `1e-3` to avoid cancellation.
///
/// Terms: PH-07-017, PH-07-020
pub fn langevin(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let a = x.abs();
    if a < 1.0e-3 {
        sign * (a / 3.0 - a.powi(3) / 45.0 + 2.0 * a.powi(5) / 945.0)
    } else if a > 40.0 {
        sign * (1.0 - 1.0 / a)
    } else {
        x.tanh().recip() - 1.0 / x
    }
}

/// Derivative `L'(x) = 1/x^2 - 1/sinh^2 x` (even).
///
/// Terms: PH-07-022
pub fn langevin_derivative(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0e-3 {
        1.0 / 3.0 - a * a / 15.0 + 2.0 * a.powi(4) / 189.0
    } else if a > 40.0 {
        1.0 / (a * a)
    } else {
        let s = a.sinh();
        1.0 / (a * a) - 1.0 / (s * s)
    }
}

/// Brillouin function `B_J(x)` for `J > 0`.
///
/// `B_J(x) = ((2J+1)/(2J)) coth((2J+1)x/(2J)) - (1/(2J)) coth(x/(2J))`.
/// For `|x| < 1e-2` the expansion
/// `(J+1)/(3J) x - (J+1)(2J^2+2J+1)/(90 J^3) x^3` is used.
///
/// Terms: PH-07-017, PH-07-020
pub fn brillouin(j: f64, x: f64) -> Result<f64, MagnetismError> {
    if !positive(j) || !j.is_finite() || !x.is_finite() {
        return Err(MagnetismError::InvalidParameter("j or x"));
    }
    if x.abs() < 1.0e-2 {
        let c1 = (j + 1.0) / (3.0 * j);
        let c3 = -(j + 1.0) * (2.0 * j * j + 2.0 * j + 1.0) / (90.0 * j * j * j);
        return Ok(c1 * x + c3 * x * x * x);
    }
    let a = (2.0 * j + 1.0) / (2.0 * j);
    let b = 1.0 / (2.0 * j);
    let coth = |y: f64| y.tanh().recip();
    Ok(a * coth(a * x) - b * coth(b * x))
}

/// Derivative `dB_J/dx`.
///
/// Terms: PH-07-017, PH-07-019
pub fn brillouin_derivative(j: f64, x: f64) -> Result<f64, MagnetismError> {
    if !positive(j) || !j.is_finite() || !x.is_finite() {
        return Err(MagnetismError::InvalidParameter("j or x"));
    }
    if x.abs() < 1.0e-2 {
        let c1 = (j + 1.0) / (3.0 * j);
        let c3 = -(j + 1.0) * (2.0 * j * j + 2.0 * j + 1.0) / (90.0 * j * j * j);
        return Ok(c1 + 3.0 * c3 * x * x);
    }
    let a = (2.0 * j + 1.0) / (2.0 * j);
    let b = 1.0 / (2.0 * j);
    let sa = (a * x).sinh();
    let sb = (b * x).sinh();
    Ok(-a * a / (sa * sa) + b * b / (sb * sb))
}

/// Molar Curie constant `mu0 N_A g^2 mu_B^2 J(J+1) / (3 k_B)`, m^3 K mol^-1.
///
/// For Gd3+ (g = 2, J = 7/2) this is 9.900e-5 m^3 K mol^-1 = 7.878 emu K mol^-1.
/// The card's experimental comparison is marked unverified.
///
/// Terms: PH-07-020
pub fn curie_constant_molar(g: f64, j: f64) -> Result<f64, MagnetismError> {
    if !positive(g) || !positive(j) || !g.is_finite() || !j.is_finite() {
        return Err(MagnetismError::InvalidParameter("g or j"));
    }
    let mub = BOHR_MAGNETON;
    Ok(MU_0 * AVOGADRO * g * g * mub * mub * j * (j + 1.0) / (3.0 * BOLTZMANN))
}

/// Volume Curie constant `mu0 n g^2 mu_B^2 J(J+1) / (3 k_B)`, K.
///
/// Terms: PH-07-020
pub fn curie_constant_volume(n: NumberDensity, g: f64, j: f64) -> Result<f64, MagnetismError> {
    if !positive(n.value()) || !positive(g) || !positive(j) {
        return Err(MagnetismError::InvalidParameter("n, g or j"));
    }
    let mub = BOHR_MAGNETON;
    Ok(MU_0 * n.value() * g * g * mub * mub * j * (j + 1.0) / (3.0 * BOLTZMANN))
}

/// Magnetization of a paramagnet in a field `B` from the Brillouin function, A m^-1.
///
/// `M = n g mu_B J B_J(g mu_B J B / (k_B T))`.
///
/// Terms: PH-07-020
pub fn brillouin_magnetization(
    n: NumberDensity,
    g: f64,
    j: f64,
    field: MagneticFluxDensity,
    temperature: Temperature,
) -> Result<Magnetization, MagnetismError> {
    if !positive(n.value()) || !positive(g) || !positive(j) || !positive(temperature.value()) {
        return Err(MagnetismError::InvalidParameter("n, g, j or temperature"));
    }
    ensure_finite(field.value(), "field")?;
    let mub = BOHR_MAGNETON;
    let x = g * mub * j * field.value() / (BOLTZMANN * temperature.value());
    let m_sat = n.value() * g * mub * j;
    Ok(Magnetization::new(m_sat * brillouin(j, x)?))
}

/// Paramagnetic susceptibility `chi = mu0 M / B` in the Curie limit, dimensionless.
///
/// `chi = mu0 n g^2 mu_B^2 J(J+1) / (3 k_B T) = C / T`.
///
/// Terms: PH-07-020
pub fn curie_susceptibility(
    n: NumberDensity,
    g: f64,
    j: f64,
    temperature: Temperature,
) -> Result<f64, MagnetismError> {
    if !positive(temperature.value()) {
        return Err(MagnetismError::InvalidParameter("temperature"));
    }
    Ok(curie_constant_volume(n, g, j)? / temperature.value())
}

/// Weiss mean-field ferromagnet with a single (uniform) magnetization.
///
/// Terms: PH-07-017, PH-07-018
#[derive(Debug, Clone, Copy)]
pub struct MeanFieldFerromagnet {
    n: NumberDensity,
    g: f64,
    j: f64,
    alpha: f64,
}

impl MeanFieldFerromagnet {
    /// Creates a model with site density `n`, Landé factor `g`, spin `j` and Weiss
    /// coupling `alpha` (dimensionless in `H_eff = H + alpha M`).
    ///
    /// Terms: PH-07-017
    pub fn new(n: NumberDensity, g: f64, j: f64, alpha: f64) -> Result<Self, MagnetismError> {
        if !positive(n.value()) || !positive(g) || !positive(j) || !positive(alpha) {
            return Err(MagnetismError::InvalidParameter("n, g, j or alpha"));
        }
        if !alpha.is_finite() {
            return Err(MagnetismError::InvalidParameter("alpha"));
        }
        Ok(Self { n, g, j, alpha })
    }

    /// Curie temperature `T_c = mu0 n g^2 mu_B^2 J(J+1) alpha / (3 k_B)`, K.
    ///
    /// Terms: PH-07-018
    pub fn curie_temperature(&self) -> Temperature {
        let mub = BOHR_MAGNETON;
        let tc = MU_0
            * self.n.value()
            * self.g
            * self.g
            * mub
            * mub
            * self.j
            * (self.j + 1.0)
            * self.alpha
            / (3.0 * BOLTZMANN);
        Temperature::new(tc)
    }

    /// Volume Curie constant `C`, K (so `chi = C/(T - T_c)` above `T_c`).
    ///
    /// Terms: PH-07-018
    pub fn curie_constant(&self) -> f64 {
        let mub = BOHR_MAGNETON;
        MU_0 * self.n.value() * self.g * self.g * mub * mub * self.j * (self.j + 1.0)
            / (3.0 * BOLTZMANN)
    }

    /// Saturation magnetization `n g mu_B J`, A m^-1.
    ///
    /// Terms: PH-07-017
    pub fn saturation_magnetization(&self) -> Magnetization {
        Magnetization::new(self.n.value() * self.g * BOHR_MAGNETON * self.j)
    }

    /// Susceptibility `chi = C/(T - T_c)` for `T > T_c`, dimensionless.
    ///
    /// Returns `InvalidParameter` at or below `T_c`.
    ///
    /// Terms: PH-07-018
    pub fn susceptibility_above(&self, temperature: Temperature) -> Result<f64, MagnetismError> {
        let tc = self.curie_temperature().value();
        let t = temperature.value();
        if t <= tc || !t.is_finite() {
            return Err(MagnetismError::InvalidParameter(
                "temperature must exceed T_c",
            ));
        }
        Ok(self.curie_constant() / (t - tc))
    }

    fn solve_reduced(&self, a: f64, b: f64) -> Result<f64, MagnetismError> {
        // Solve m = B_J(a m + b) for m in [0, 1] when b >= 0.
        let f = |m: f64| -> Result<f64, MagnetismError> { Ok(brillouin(self.j, a * m + b)? - m) };
        if b == 0.0 {
            let c1 = (self.j + 1.0) / (3.0 * self.j);
            if a * c1 <= 1.0 {
                return Ok(0.0);
            }
        } else if f(0.0)? <= 0.0 {
            return Ok(0.0);
        }
        if f(1.0)? > 0.0 {
            return Ok(1.0);
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let v = f(mid)?;
            if v > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    }

    /// Reduced spontaneous magnetization `m = M / M_sat` at zero field.
    ///
    /// Solves `m = B_J((3J/(J+1)) (T_c/T) m)`; returns 0 for `T >= T_c`.
    ///
    /// Terms: PH-07-018
    pub fn reduced_magnetization(&self, temperature: Temperature) -> Result<f64, MagnetismError> {
        let t = temperature.value();
        if !positive(t) {
            return Err(MagnetismError::InvalidParameter("temperature"));
        }
        let tc = self.curie_temperature().value();
        if t >= tc {
            return Ok(0.0);
        }
        let a = 3.0 * self.j / (self.j + 1.0) * tc / t;
        self.solve_reduced(a, 0.0)
    }

    /// Spontaneous magnetization at zero field, A m^-1.
    ///
    /// Terms: PH-07-018
    pub fn magnetization(&self, temperature: Temperature) -> Result<Magnetization, MagnetismError> {
        let m = self.reduced_magnetization(temperature)?;
        Ok(Magnetization::new(
            self.saturation_magnetization().value() * m,
        ))
    }

    /// Magnetization in an applied flux density `field`, A m^-1.
    ///
    /// `m = B_J(A m + g mu_B J B / (k_B T))`, `A = (3J/(J+1)) T_c / T`.
    /// For positive `field` the positive branch is returned.
    ///
    /// Terms: PH-07-018
    pub fn magnetization_in_field(
        &self,
        temperature: Temperature,
        field: MagneticFluxDensity,
    ) -> Result<Magnetization, MagnetismError> {
        let t = temperature.value();
        if !positive(t) {
            return Err(MagnetismError::InvalidParameter("temperature"));
        }
        ensure_finite(field.value(), "field")?;
        let tc = self.curie_temperature().value();
        let a = 3.0 * self.j / (self.j + 1.0) * tc / t;
        let b = self.g * BOHR_MAGNETON * self.j * field.value() / (BOLTZMANN * t);
        let m = if b >= 0.0 {
            self.solve_reduced(a, b)?
        } else {
            -self.solve_reduced(a, -b)?
        };
        Ok(Magnetization::new(
            self.saturation_magnetization().value() * m,
        ))
    }
}

/// Two-sublattice mean-field antiferromagnet with identical sublattices.
///
/// `n` is the total density of magnetic sites (half per sublattice).
///
/// Terms: PH-07-017, PH-07-019
#[derive(Debug, Clone, Copy)]
pub struct Antiferromagnet {
    n: NumberDensity,
    g: f64,
    j: f64,
    alpha: f64,
}

impl Antiferromagnet {
    /// Creates an antiferromagnet with total site density `n`, `g`, `j` and
    /// inter-sublattice coupling `alpha` (positive antiferromagnetic coupling).
    ///
    /// Terms: PH-07-019
    pub fn new(n: NumberDensity, g: f64, j: f64, alpha: f64) -> Result<Self, MagnetismError> {
        if !positive(n.value()) || !positive(g) || !positive(j) || !positive(alpha) {
            return Err(MagnetismError::InvalidParameter("n, g, j or alpha"));
        }
        if !alpha.is_finite() {
            return Err(MagnetismError::InvalidParameter("alpha"));
        }
        Ok(Self { n, g, j, alpha })
    }

    /// Néel temperature `T_N = mu0 n g^2 mu_B^2 J(J+1) alpha / (6 k_B)`, K.
    ///
    /// Terms: PH-07-019
    pub fn neel_temperature(&self) -> Temperature {
        let mub = BOHR_MAGNETON;
        let tn = MU_0
            * self.n.value()
            * self.g
            * self.g
            * mub
            * mub
            * self.j
            * (self.j + 1.0)
            * self.alpha
            / (6.0 * BOLTZMANN);
        Temperature::new(tn)
    }

    /// Curie-Weiss temperature `theta_CW = -T_N`, K.
    ///
    /// Terms: PH-07-019
    pub fn curie_weiss_temperature(&self) -> Temperature {
        Temperature::new(-self.neel_temperature().value())
    }

    /// Curie constant of the total site density, K.
    ///
    /// Terms: PH-07-019
    pub fn curie_constant(&self) -> f64 {
        let mub = BOHR_MAGNETON;
        MU_0 * self.n.value() * self.g * self.g * mub * mub * self.j * (self.j + 1.0)
            / (3.0 * BOLTZMANN)
    }

    /// Susceptibility for `T > T_N`: `chi = C/(T + T_N)`, dimensionless.
    ///
    /// Terms: PH-07-019
    pub fn susceptibility_above(&self, temperature: Temperature) -> Result<f64, MagnetismError> {
        let tn = self.neel_temperature().value();
        let t = temperature.value();
        if t <= tn || !t.is_finite() {
            return Err(MagnetismError::InvalidParameter(
                "temperature must exceed T_N",
            ));
        }
        Ok(self.curie_constant() / (t + tn))
    }

    fn solve_order(&self, temperature: Temperature) -> Result<f64, MagnetismError> {
        let t = temperature.value();
        if !positive(t) {
            return Err(MagnetismError::InvalidParameter("temperature"));
        }
        let tn = self.neel_temperature().value();
        if t >= tn {
            return Ok(0.0);
        }
        let a = 3.0 * self.j / (self.j + 1.0) * tn / t;
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let v = brillouin(self.j, a * mid)? - mid;
            if v > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    }

    /// Reduced order parameter `|M_A - M_B| / (2 M_sat)` below `T_N`.
    ///
    /// Terms: PH-07-019
    pub fn order_parameter(&self, temperature: Temperature) -> Result<f64, MagnetismError> {
        self.solve_order(temperature)
    }

    /// Sublattice magnetizations `(M_A, M_B)` at zero field, A m^-1.
    ///
    /// `M_A + M_B = 0` by symmetry; `InvalidParameter` for `T <= 0`.
    ///
    /// Terms: PH-07-019
    pub fn sublattice_magnetizations(
        &self,
        temperature: Temperature,
    ) -> Result<(Magnetization, Magnetization), MagnetismError> {
        let m = self.solve_order(temperature)?;
        let half_sat = 0.5 * self.n.value() * self.g * BOHR_MAGNETON * self.j;
        Ok((
            Magnetization::new(half_sat * m),
            Magnetization::new(-half_sat * m),
        ))
    }

    /// Susceptibility at any temperature `T > 0`, dimensionless.
    ///
    /// Above `T_N` this is `C/(T + T_N)`. Below `T_N` the response on the order
    /// parameter gives `chi = (C/T) (B_J'(x0)/c1) / (1 + A B_J'(x0))` with
    /// `x0 = A m_0`, `A = (3J/(J+1)) T_N/T`, which has its maximum at `T_N`
    /// (`C/(2 T_N)`).
    ///
    /// Terms: PH-07-019
    pub fn susceptibility(&self, temperature: Temperature) -> Result<f64, MagnetismError> {
        let t = temperature.value();
        if !positive(t) {
            return Err(MagnetismError::InvalidParameter("temperature"));
        }
        let tn = self.neel_temperature().value();
        if t >= tn {
            return Ok(self.curie_constant() / (t + tn));
        }
        let m0 = self.solve_order(temperature)?;
        let a = 3.0 * self.j / (self.j + 1.0) * tn / t;
        let c1 = (self.j + 1.0) / (3.0 * self.j);
        let c1p = brillouin_derivative(self.j, a * m0)?;
        Ok(self.curie_constant() / t * (c1p / c1) / (1.0 + a * c1p))
    }
}
