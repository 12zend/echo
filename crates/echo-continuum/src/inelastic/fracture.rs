//! 破壊：応力拡大係数、グリフィスのエネルギー解放率、K_Ic による脆性破壊の判定、
//! 亀裂進展（パリス則）と S-N 曲線・線形累積損傷（Miner 則）。
//!
//! 応力拡大係数の幾何補正（適用範囲つき）：
//!
//! - 中央の亀裂（全長 2a、板幅 W）：K = σ √(π a) √(sec(π a / W))、a/W ≤ 0.5 で適用。
//!   無限板の極限で K = σ √(π a)。出典：Feddersen（Tada, Paris, Irwin, *The Stress Analysis
//!   of Cracks Handbook*）。本文は確認していない（unverified）。
//! - 縁の亀裂（片縁、一様引張）：K = σ √(π a) F(a/W)、
//!   F = 1.12 − 0.231 x + 10.55 x² − 21.72 x³ + 30.39 x⁴（x = a/W、x ≤ 0.6 で適用）。
//!   x → 0 で 1.12。出典：Tada ら（上記の handbook）。本文は確認していない（unverified）。
//!
//! グリフィス（Irwin）の関係：G = K² / E′、平面応力 E′ = E、平面ひずみ E′ = E / (1 − ν²)。
//! パリス則 da/dN = C (ΔK)^m、ΔK = Δσ Y √(π a)。S-N（Basquin）：σ_a = σ_f′ (2N)^b。
//!
//! 単位：応力拡大係数 Pa√m、パリス係数 m/cycle per (Pa√m)^m は、`echo-core::units` が
//! 半整数の次元を表せないため、専用の新しい型（[`StressIntensity`]、[`ParisCoefficient`]）で包む。
//!
//! Terms: PH-04-008 PH-04-010 PH-04-011

use echo_core::units::{Dimensionless, Length, Pressure};

use super::{InelasticError, Result};

/// Stress intensity factor K in Pa√m. The SI dimension has half-integer powers of length,
/// which `echo-core::units` cannot represent, so the value is wrapped in this type.
///
/// Terms: PH-04-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StressIntensity(f64);

impl StressIntensity {
    /// Creates a stress intensity from a positive value in Pa√m (for example K_Ic).
    ///
    /// Terms: PH-04-008
    pub fn new(value_pa_sqrt_m: f64) -> Result<Self> {
        if value_pa_sqrt_m > 0.0 && value_pa_sqrt_m.is_finite() {
            Ok(Self(value_pa_sqrt_m))
        } else {
            Err(InelasticError::InvalidParameter(
                "stress intensity must be positive",
            ))
        }
    }

    /// Value in Pa√m.
    ///
    /// Terms: PH-04-008
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Energy release rate G in J/m² (= N/m).
///
/// Terms: PH-04-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyRelease(f64);

impl EnergyRelease {
    /// Value in J/m².
    ///
    /// Terms: PH-04-008
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Paris-law coefficient `C` in m per cycle per (Pa√m)^m.
///
/// Terms: PH-04-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParisCoefficient(f64);

impl ParisCoefficient {
    /// Creates the coefficient, which must be positive.
    ///
    /// Terms: PH-04-011
    pub fn new(value: f64) -> Result<Self> {
        if value > 0.0 && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(InelasticError::InvalidParameter(
                "Paris coefficient must be positive",
            ))
        }
    }

    /// Value of `C`.
    ///
    /// Terms: PH-04-011
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Center crack of total length `2a` in a plate of width `W` under remote tension `σ`.
/// Valid for `a / W ≤ 0.5`. Reduces to `σ √(π a)` for an infinite plate.
///
/// Terms: PH-04-008
pub fn center_crack_k(
    stress: Pressure,
    half_length: Length,
    width: Length,
) -> Result<StressIntensity> {
    let a = half_length.value();
    let w = width.value();
    if a <= 0.0 || w <= 0.0 {
        return Err(InelasticError::InvalidParameter(
            "crack and width must be positive",
        ));
    }
    if a / w > 0.5 {
        return Err(InelasticError::OutOfRange(
            "center crack formula requires a/W ≤ 0.5",
        ));
    }
    let f = (std::f64::consts::PI * a / w).cos().recip().sqrt();
    Ok(StressIntensity(
        stress.value() * (std::f64::consts::PI * a).sqrt() * f,
    ))
}

/// Single-edge crack of length `a` in a plate of width `W` under uniform tension `σ`.
/// Valid for `a / W ≤ 0.6`. Reduces to `1.12 σ √(π a)` for a small crack.
///
/// Terms: PH-04-008
pub fn edge_crack_k(
    stress: Pressure,
    crack_length: Length,
    width: Length,
) -> Result<StressIntensity> {
    let a = crack_length.value();
    let w = width.value();
    if a <= 0.0 || w <= 0.0 {
        return Err(InelasticError::InvalidParameter(
            "crack and width must be positive",
        ));
    }
    let x = a / w;
    if x > 0.6 {
        return Err(InelasticError::OutOfRange(
            "edge crack formula requires a/W ≤ 0.6",
        ));
    }
    let f = 1.12 - 0.231 * x + 10.55 * x * x - 21.72 * x.powi(3) + 30.39 * x.powi(4);
    Ok(StressIntensity(
        stress.value() * (std::f64::consts::PI * a).sqrt() * f,
    ))
}

/// Griffith–Irwin energy release rate `G = K² / E′`.
///
/// `plane_strain` selects `E′ = E / (1 − ν²)`; otherwise `E′ = E` (plane stress).
///
/// Terms: PH-04-008
pub fn energy_release_rate(
    k: StressIntensity,
    youngs_modulus: Pressure,
    poisson_ratio: Dimensionless,
    plane_strain: bool,
) -> Result<EnergyRelease> {
    let e = youngs_modulus.value();
    let nu = poisson_ratio.value();
    if e <= 0.0 {
        return Err(InelasticError::InvalidParameter(
            "Young's modulus must be positive",
        ));
    }
    if !(-1.0 < nu && nu < 0.5) {
        return Err(InelasticError::OutOfRange(
            "Poisson's ratio must lie in (-1, 0.5)",
        ));
    }
    let e_eff = if plane_strain { e / (1.0 - nu * nu) } else { e };
    Ok(EnergyRelease(k.0 * k.0 / e_eff))
}

/// Brittle fracture criterion `K ≥ K_Ic`.
///
/// Terms: PH-04-008
pub fn is_brittle_fracture(k: StressIntensity, k_ic: StressIntensity) -> bool {
    k.0 >= k_ic.0
}

/// Critical stress for a center crack of half-length `a` in an infinite plate: `σ_c = K_Ic / √(π a)`.
///
/// Terms: PH-04-008
pub fn critical_stress(k_ic: StressIntensity, half_length: Length) -> Pressure {
    Pressure::new(k_ic.0 / (std::f64::consts::PI * half_length.value()).sqrt())
}

/// Paris-law life integral `N = ∫ da / (C (Δσ Y(a) √(π a))^m)` from `a0` to `ac`, by Simpson's
/// rule in `ln a` with `steps` panels (must be even). `geometry(a)` returns `Y(a)`.
///
/// Terms: PH-04-011 PH-04-010
pub fn paris_cycles(
    initial_crack: Length,
    critical_crack: Length,
    coefficient: ParisCoefficient,
    m: f64,
    stress_range: Pressure,
    geometry: impl Fn(f64) -> f64,
    steps: usize,
) -> Result<Dimensionless> {
    let (a0, ac) = (initial_crack.value(), critical_crack.value());
    if !(a0 > 0.0 && ac > a0) {
        return Err(InelasticError::InvalidParameter("need 0 < a0 < ac"));
    }
    if m <= 0.0 {
        return Err(InelasticError::InvalidParameter(
            "Paris exponent must be positive",
        ));
    }
    if steps < 2 || steps % 2 != 0 {
        return Err(InelasticError::InvalidParameter(
            "Simpson needs an even number of steps ≥ 2",
        ));
    }
    let dsig = stress_range.value();
    // Integrate in s = ln a: da = a ds, so the integrand a / (C ΔK^m) is smooth on a uniform
    // grid even when a0 is small compared with the crack growth (uniform-in-a grids are not).
    let integrand = |s: f64| {
        let a = s.exp();
        let dk = dsig * geometry(a) * (std::f64::consts::PI * a).sqrt();
        a / (coefficient.0 * dk.powf(m))
    };
    let (s0, s1) = (a0.ln(), ac.ln());
    let h = (s1 - s0) / steps as f64;
    let mut sum = integrand(s0) + integrand(s1);
    for i in 1..steps {
        let s = s0 + i as f64 * h;
        sum += if i % 2 == 1 {
            4.0 * integrand(s)
        } else {
            2.0 * integrand(s)
        };
    }
    Ok(Dimensionless::new(sum * h / 3.0))
}

/// Closed-form Paris life for a constant geometry factor `Y` (m ≠ 2 and m = 2).
///
/// Terms: PH-04-011
pub fn paris_cycles_closed_form(
    initial_crack: Length,
    critical_crack: Length,
    coefficient: ParisCoefficient,
    m: f64,
    stress_range: Pressure,
    y: f64,
) -> Result<Dimensionless> {
    let (a0, ac) = (initial_crack.value(), critical_crack.value());
    if !(a0 > 0.0 && ac > a0) {
        return Err(InelasticError::InvalidParameter("need 0 < a0 < ac"));
    }
    let base = stress_range.value() * y * std::f64::consts::PI.sqrt();
    let cycles = if (m - 2.0).abs() < 1e-12 {
        (ac / a0).ln() / (coefficient.0 * base * base)
    } else {
        let p = 1.0 - 0.5 * m;
        2.0 * (a0.powf(p) - ac.powf(p)) / ((m - 2.0) * coefficient.0 * base.powf(m))
    };
    Ok(Dimensionless::new(cycles))
}

/// Basquin's S-N relation `σ_a = σ_f′ (2N)^b` with `b < 0`.
///
/// Terms: PH-04-010
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnCurve {
    /// Fatigue strength coefficient `σ_f′` (Pa).
    pub fatigue_strength: Pressure,
    /// Fatigue strength exponent `b` (negative).
    pub exponent: Dimensionless,
}

impl SnCurve {
    /// Creates the curve after checking `σ_f′ > 0` and `b < 0`.
    ///
    /// Terms: PH-04-010
    pub fn new(fatigue_strength: Pressure, exponent: Dimensionless) -> Result<Self> {
        if fatigue_strength.value() <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "fatigue strength must be positive",
            ));
        }
        if exponent.value() >= 0.0 {
            return Err(InelasticError::OutOfRange("S-N exponent must be negative"));
        }
        Ok(Self {
            fatigue_strength,
            exponent,
        })
    }

    /// Number of cycles to failure at stress amplitude `σ_a`: `N = ½ (σ_a / σ_f′)^{1/b}`.
    ///
    /// Terms: PH-04-010
    pub fn cycles_to_failure(&self, amplitude: Pressure) -> Result<Dimensionless> {
        if amplitude.value() <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "stress amplitude must be positive",
            ));
        }
        let b = self.exponent.value();
        let ratio = amplitude.value() / self.fatigue_strength.value();
        Ok(Dimensionless::new(0.5 * ratio.powf(1.0 / b)))
    }
}

/// Linear cumulative damage (Miner's rule) `D = Σ n_i / N_i`; failure at `D ≥ 1`.
///
/// Terms: PH-04-010
pub fn miner_damage(blocks: &[(Dimensionless, Dimensionless)]) -> Result<Dimensionless> {
    let mut d = 0.0;
    for (n_applied, n_fail) in blocks {
        if n_fail.value() <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "cycles to failure must be positive",
            ));
        }
        d += n_applied.value() / n_fail.value();
    }
    Ok(Dimensionless::new(d))
}
