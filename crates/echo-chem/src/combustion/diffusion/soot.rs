//! Two-equation soot model (PH-12-008) and the Rayleigh-regime absorption of soot (PH-12-009).
//!
//! Unknowns: the soot volume fraction `f_v` and the number density `N`. With constant
//! rates given as arguments,
//!
//! `df_v/dt = ω_v,nuc + (g − k_ox) f_v`,
//! `dN/dt = ω_N,nuc − (K/2) N²`,
//!
//! where `g` is the surface growth rate, `k_ox` the oxidation rate and `K` a constant
//! coagulation kernel (Smoluchowski, monodisperse). Coagulation conserves `f_v`. This is
//! the simplest form of the two-equation family (Leung, Lindstedt & Jones 1991, Combust.
//! Flame 87:289; version and page unverified). The rates are not calibrated here: any
//! values used are test or demonstration inputs.
//!
//! Absorption in the Rayleigh regime: `κ_λ = 6π f_v E(m) / λ` with
//! `E(m) = Im[(m² − 1)/(m² + 2)]` (Dalzell & Sarofim 1969; unverified text). The
//! refractive index `m(λ) = n + ik` is the Chang & Charalampopoulos (1990, Int. J. Heat
//! Mass Transfer 33; unverified text) fit in `ln λ` (λ in µm), valid for the visible
//! range used here: `n = 1.811 + 0.1263 lnλ + 0.027 ln²λ + 0.0417 ln³λ`,
//! `k = 0.5821 + 0.1213 lnλ + 0.2309 ln²λ − 0.01 ln³λ`.
//!
//! Terms: PH-12-008, PH-12-009

use echo_core::units::{Dim, Dimensionless, InverseLength, Length, Quantity, Time};
use typenum::consts::{N1, N3, P3, Z0};

use super::{DiffusionError, positive};

/// Number density, m⁻³.
///
/// Terms: PH-12-008
pub type NumberDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Number-density source rate, m⁻³ s⁻¹.
///
/// Terms: PH-12-008
pub type NumberRate<T = f64> = Quantity<Dim<N3, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Coagulation kernel (constant), m³ s⁻¹.
///
/// Terms: PH-12-008
pub type CoagulationKernel<T = f64> = Quantity<Dim<P3, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Frequency-like rate constant, s⁻¹.
///
/// Terms: PH-12-008
pub type Rate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Constant rates of the two-equation soot model.
///
/// Terms: PH-12-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SootRates {
    /// Nucleation source of number density.
    pub nucleation_number: NumberRate,
    /// Nucleation source of volume fraction (volume fraction per second).
    pub nucleation_volume: Rate,
    /// Surface growth rate per unit volume fraction.
    pub growth: Rate,
    /// Oxidation rate per unit volume fraction.
    pub oxidation: Rate,
    /// Constant coagulation kernel `K`.
    pub coagulation: CoagulationKernel,
}

/// State of the soot field at one point.
///
/// Terms: PH-12-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SootState {
    /// Soot volume fraction `f_v` (volume of soot per volume of mixture).
    pub volume_fraction: Dimensionless,
    /// Number density `N` of soot particles.
    pub number_density: NumberDensity,
}

/// Time derivatives `(df_v/dt, dN/dt)` of the two-equation model at a state.
fn derivatives(rates: &SootRates, f: f64, n: f64) -> (f64, f64) {
    let df = rates.nucleation_volume.value() + (rates.growth.value() - rates.oxidation.value()) * f;
    let dn = rates.nucleation_number.value() - 0.5 * rates.coagulation.value() * n * n;
    (df, dn)
}

/// Advances the soot state over `duration` with `steps` classical Runge–Kutta (RK4) steps.
///
/// The model is non-stiff for the rates used in the tests (the rates multiply the state
/// linearly, and the coagulation term is quadratic in `N` with a bounded solution).
/// RK4 has global order four; see the tests for the measured order.
///
/// Terms: PH-12-008
pub fn integrate(
    rates: &SootRates,
    initial: SootState,
    duration: Time,
    steps: usize,
) -> Result<SootState, DiffusionError> {
    let t_end = duration.value();
    if !(t_end.is_finite() && t_end >= 0.0) {
        return Err(DiffusionError::OutOfRange {
            quantity: "duration",
            value: t_end,
        });
    }
    if steps == 0 {
        return Err(DiffusionError::OutOfRange {
            quantity: "steps",
            value: 0.0,
        });
    }
    let h = t_end / steps as f64;
    let mut f = initial.volume_fraction.value();
    let mut n = initial.number_density.value();
    for _ in 0..steps {
        let (k1f, k1n) = derivatives(rates, f, n);
        let (k2f, k2n) = derivatives(rates, f + 0.5 * h * k1f, n + 0.5 * h * k1n);
        let (k3f, k3n) = derivatives(rates, f + 0.5 * h * k2f, n + 0.5 * h * k2n);
        let (k4f, k4n) = derivatives(rates, f + h * k3f, n + h * k3n);
        f += h / 6.0 * (k1f + 2.0 * k2f + 2.0 * k3f + k4f);
        n += h / 6.0 * (k1n + 2.0 * k2n + 2.0 * k3n + k4n);
    }
    Ok(SootState {
        volume_fraction: Dimensionless::new(f),
        number_density: NumberDensity::new(n),
    })
}

/// Complex number used only for the refractive-index function.
#[derive(Debug, Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

/// Complex refractive index `m(λ) = n + ik` of soot, Chang & Charalampopoulos fit.
///
/// Valid for 0.38 µm ≤ λ ≤ 0.78 µm (the visible range used here; the range is an
/// assumption, unverified against the source).
///
/// Terms: PH-12-008
pub fn refractive_index(wavelength: Length) -> Result<(f64, f64), DiffusionError> {
    let lambda_um = positive("wavelength", wavelength.value())? * 1.0e6;
    if !(0.38..=0.78).contains(&lambda_um) {
        return Err(DiffusionError::OutOfRange {
            quantity: "wavelength",
            value: lambda_um,
        });
    }
    let l = lambda_um.ln();
    let n = 1.811 + 0.1263 * l + 0.027 * l * l + 0.0417 * l * l * l;
    let k = 0.5821 + 0.1213 * l + 0.2309 * l * l - 0.01 * l * l * l;
    Ok((n, k))
}

/// Rayleigh absorption function `E(m) = Im[(m² − 1)/(m² + 2)]` at `wavelength`.
///
/// Terms: PH-12-009
pub fn absorption_function(wavelength: Length) -> Result<f64, DiffusionError> {
    let (n, k) = refractive_index(wavelength)?;
    let m = Complex::new(n, k);
    let m2 = m.mul(m);
    let q = Complex::new(m2.re - 1.0, m2.im).div(Complex::new(m2.re + 2.0, m2.im));
    Ok(q.im)
}

/// Rayleigh absorption coefficient `κ_λ = 6π f_v E(m) / λ` of soot.
///
/// This is the small-particle limit (`π d/λ ≪ 1`) of the Mie absorption; the tests check the
/// limit against the Mie coefficients numerically.
///
/// Terms: PH-12-009
pub fn rayleigh_absorption_coefficient(
    volume_fraction: Dimensionless,
    wavelength: Length,
) -> Result<InverseLength, DiffusionError> {
    let f = volume_fraction.value();
    if !(f.is_finite() && f >= 0.0) {
        return Err(DiffusionError::OutOfRange {
            quantity: "volume_fraction",
            value: f,
        });
    }
    let e = absorption_function(wavelength)?;
    let lambda = wavelength.value();
    Ok(InverseLength::new(
        6.0 * std::f64::consts::PI * f * e / lambda,
    ))
}
