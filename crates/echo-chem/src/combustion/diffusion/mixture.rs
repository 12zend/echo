//! Burke–Schumann diffusion flame of a circular fuel jet (PH-12-004).
//!
//! A top-hat fuel jet of radius `a` and uniform velocity `U` issues into an infinite
//! still oxidiser. With constant density, constant diffusivity `D`, axial diffusion
//! neglected against advection, and an infinitely fast one-step reaction, the mixture
//! fraction obeys `U ∂Z/∂z = D (∂²Z/∂r² + (1/r) ∂Z/∂r)`. With `ξ = r/a` and
//! `τ = D z / (U a²)` and the initial condition `Z(ξ, 0) = H(1 − ξ)`, the Hankel
//! transform of the top hat, `∫₀¹ ξ J₀(qξ) dξ = J₁(q)/q`, gives
//!
//! `Z(ξ, τ) = ∫₀^∞ J₁(q) J₀(qξ) exp(−τ q²) dq`.
//!
//! On the axis the integral is elementary, `∫₀^∞ J₁(q) exp(−τ q²) dq = 1 − exp(−1/(4τ))`,
//! so `Z(0, z) = 1 − exp(−a² U /(4 D z))`. The flame tip, where `Z = Z_st`, is at
//!
//! `L_f = a² U / (4 D ln(1/(1 − Z_st)))`,
//!
//! which is linear in the fuel flow `Q = π a² U` (Burke & Schumann 1928; the form
//! of the closed result here is derived for this model, not copied from the paper).
//!
//! The mass fractions and the temperature follow from `Z` by the infinitely fast
//! reaction. The mixing fraction is defined through the element combination
//! `β = Y_F − Y_O/s` (Shvab–Zel'dovich), which is linear in the mixture.
//!
//! Sources for the reaction data: IUPAC standard atomic weights (C 12.011, H 1.008,
//! O 15.999, N 14.007; unverified text). The 3.76 mol N₂ per mol O₂ in air is the
//! conventional value (21 % O₂, 79 % N₂).
//!
//! Terms: PH-12-004

use echo_core::units::{Dimensionless, Length, Temperature, Velocity};

use super::{DiffusionError, Diffusivity, positive};

/// Molar mass of CH₄, kg mol⁻¹ (IUPAC standard atomic weights; unverified text).
pub const MOLAR_MASS_CH4: f64 = 0.016_043;
/// Molar mass of O₂, kg mol⁻¹ (IUPAC standard atomic weights; unverified text).
pub const MOLAR_MASS_O2: f64 = 0.031_998;
/// Molar mass of N₂, kg mol⁻¹ (IUPAC standard atomic weights; unverified text).
pub const MOLAR_MASS_N2: f64 = 0.028_013_4;
/// Moles of N₂ per mole of O₂ in air (conventional 3.76).
pub const AIR_N2_PER_O2: f64 = 3.76;
/// Default step in `q` for the Hankel integral. Simpson's rule, error O(step⁴) (see tests).
pub const DEFAULT_Q_STEP: f64 = 0.05;

/// One-step oxidation reaction used for the mixing-fraction algebra.
///
/// Terms: PH-12-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reaction {
    /// Molar mass of the fuel, kg mol⁻¹.
    pub fuel_molar_mass: f64,
    /// Moles of O₂ consumed per mole of fuel.
    pub o2_per_fuel: f64,
}

/// Methane burning in air, CH₄ + 2 O₂ → CO₂ + 2 H₂O (with N₂ from air).
///
/// Terms: PH-12-004
pub const METHANE: Reaction = Reaction {
    fuel_molar_mass: MOLAR_MASS_CH4,
    o2_per_fuel: 2.0,
};

impl Reaction {
    /// Mass of O₂ per unit mass of fuel, `s = ν_O2 M_O2 / M_F`.
    ///
    /// Terms: PH-12-004
    pub fn oxygen_per_fuel_mass(&self) -> f64 {
        self.o2_per_fuel * MOLAR_MASS_O2 / self.fuel_molar_mass
    }

    /// Mass fraction of O₂ in air, `Y_O,ox = M_O2 / (M_O2 + 3.76 M_N2)`.
    ///
    /// Terms: PH-12-004
    pub fn air_oxygen_mass_fraction(&self) -> f64 {
        MOLAR_MASS_O2 / (MOLAR_MASS_O2 + AIR_N2_PER_O2 * MOLAR_MASS_N2)
    }

    /// Stoichiometric air–fuel mass ratio, `(A/F)_st = s / Y_O,ox`.
    ///
    /// Terms: PH-12-004
    pub fn stoichiometric_air_fuel_ratio(&self) -> f64 {
        self.oxygen_per_fuel_mass() / self.air_oxygen_mass_fraction()
    }

    /// Stoichiometric mixture fraction, `Z_st = 1 / (1 + (A/F)_st)` (mass basis).
    ///
    /// Terms: PH-12-004
    pub fn stoichiometric_mixture_fraction(&self) -> Dimensionless {
        Dimensionless::new(1.0 / (1.0 + self.stoichiometric_air_fuel_ratio()))
    }
}

/// Geometry and transport of a circular, uniform fuel jet into still air.
///
/// Terms: PH-12-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FuelJet {
    radius: Length,
    velocity: Velocity,
    diffusivity: Diffusivity,
}

impl FuelJet {
    /// Creates a jet. All three inputs must be finite and strictly positive.
    ///
    /// Terms: PH-12-004
    pub fn new(
        radius: Length,
        velocity: Velocity,
        diffusivity: Diffusivity,
    ) -> Result<Self, DiffusionError> {
        positive("radius", radius.value())?;
        positive("velocity", velocity.value())?;
        positive("diffusivity", diffusivity.value())?;
        Ok(Self {
            radius,
            velocity,
            diffusivity,
        })
    }

    /// Dimensionless axial time `τ = D z / (U a²)` at height `z` above the nozzle.
    fn tau(&self, z: Length) -> Result<f64, DiffusionError> {
        let z = positive("z", z.value())?;
        let a = self.radius.value();
        Ok(self.diffusivity.value() * z / (self.velocity.value() * a * a))
    }
}

/// Bessel function of the first kind `J_n(x)` for `n = 0` or `1` and real `x`.
///
/// Uses the Bessel integral `J_n(x) = (1/2π) ∫₀^{2π} cos(nθ − x sin θ) dθ`, evaluated by
/// the trapezoidal rule. For a periodic integrand the rule's error is the aliased term
/// `J_{M−n}(x)`, so `M = ⌈|x|⌉ + 64` points give an error far below 1e-12.
pub(crate) fn bessel_j(n: u32, x: f64) -> f64 {
    let m = x.abs().ceil() as usize + 64;
    let mut sum = 0.0;
    for k in 0..m {
        let theta = std::f64::consts::TAU * k as f64 / m as f64;
        sum += (f64::from(n) * theta - x * theta.sin()).cos();
    }
    sum / m as f64
}

/// Similarity mixture fraction `Z(ξ, τ)` of the top-hat jet, by the Hankel integral.
///
/// `xi = r/a` (≥ 0) and `tau = D z /(U a²)` (> 0). The integral is cut at
/// `q_max = √(40/τ)` (the integrand is below 1e-17 there) and evaluated by Simpson's rule
/// with step `dq`; `dq` is rounded to give an even number of intervals.
///
/// Terms: PH-12-004
pub fn similarity_mixture_fraction(xi: f64, tau: f64, dq: f64) -> Result<f64, DiffusionError> {
    if !(xi.is_finite() && xi >= 0.0) {
        return Err(DiffusionError::OutOfRange {
            quantity: "xi",
            value: xi,
        });
    }
    let tau = positive("tau", tau)?;
    let dq = positive("dq", dq)?;
    let q_max = (40.0 / tau).sqrt();
    let mut n = (q_max / dq).ceil() as usize;
    n = n.max(2);
    if n % 2 == 1 {
        n += 1;
    }
    let h = q_max / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let q = i as f64 * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * bessel_j(1, q) * bessel_j(0, q * xi) * (-tau * q * q).exp();
    }
    Ok(sum * h / 3.0)
}

/// Mixture fraction at radius `r` and height `z` of the jet, with the default step.
///
/// Terms: PH-12-004
pub fn mixture_fraction(
    jet: &FuelJet,
    r: Length,
    z: Length,
) -> Result<Dimensionless, DiffusionError> {
    mixture_fraction_with_step(jet, r, z, DEFAULT_Q_STEP)
}

/// Mixture fraction at radius `r` and height `z`, with an explicit `q` step `dq`.
///
/// Terms: PH-12-004
pub fn mixture_fraction_with_step(
    jet: &FuelJet,
    r: Length,
    z: Length,
    dq: f64,
) -> Result<Dimensionless, DiffusionError> {
    let tau = jet.tau(z)?;
    let xi = r.value().abs() / jet.radius.value();
    Ok(Dimensionless::new(similarity_mixture_fraction(
        xi, tau, dq,
    )?))
}

/// Mixture fraction on the axis, closed form `Z(0, z) = 1 − exp(−a² U / (4 D z))`.
///
/// Terms: PH-12-004
pub fn centreline_mixture_fraction(
    jet: &FuelJet,
    z: Length,
) -> Result<Dimensionless, DiffusionError> {
    let tau = jet.tau(z)?;
    Ok(Dimensionless::new(1.0 - (-1.0 / (4.0 * tau)).exp()))
}

/// Height of the flame tip (where the axis mixture fraction equals `Z_st`).
///
/// `L_f = a² U / (4 D ln(1/(1 − Z_st)))`, derived from the closed axis solution above.
///
/// Terms: PH-12-004
pub fn flame_height(jet: &FuelJet, z_st: Dimensionless) -> Result<Length, DiffusionError> {
    let zs = z_st.value();
    if !(zs > 0.0 && zs < 1.0) {
        return Err(DiffusionError::OutOfRange {
            quantity: "z_st",
            value: zs,
        });
    }
    let a = jet.radius.value();
    let height =
        a * a * jet.velocity.value() / (4.0 * jet.diffusivity.value() * (1.0 / (1.0 - zs)).ln());
    Ok(Length::new(height))
}

/// Temperatures of the two streams and of the stoichiometric (adiabatic) flame.
///
/// Terms: PH-12-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Streams {
    /// Fuel-stream temperature.
    pub fuel_temperature: Temperature,
    /// Oxidiser-stream temperature.
    pub oxidiser_temperature: Temperature,
    /// Adiabatic flame temperature at `Z = Z_st` (an input here; see the report).
    pub adiabatic_flame_temperature: Temperature,
}

/// Local state of the infinitely fast flame at one mixture fraction.
///
/// Terms: PH-12-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Composition {
    /// Fuel mass fraction.
    pub y_fuel: Dimensionless,
    /// Oxidiser (O₂) mass fraction.
    pub y_oxidiser: Dimensionless,
    /// Combustion-product mass fraction (CO₂ and H₂O).
    pub y_products: Dimensionless,
    /// Inert (N₂) mass fraction.
    pub y_inert: Dimensionless,
    /// Local temperature.
    pub temperature: Temperature,
}

/// Composition and temperature at mixture fraction `z` (Burke–Schumann, infinitely fast).
///
/// Rich side (`Z > Z_st`): `Y_F = (Z − Z_st)/(1 − Z_st)`, `Y_O = 0`.
/// Lean side (`Z ≤ Z_st`): `Y_F = 0`, `Y_O = Y_O,ox (Z_st − Z)/Z_st`.
/// Temperature is piecewise linear in `Z`, peaking at `T_ad` at `Z_st`.
///
/// Terms: PH-12-004
pub fn composition(
    reaction: &Reaction,
    streams: &Streams,
    z: Dimensionless,
) -> Result<Composition, DiffusionError> {
    let z = z.value();
    if !(0.0..=1.0).contains(&z) {
        return Err(DiffusionError::OutOfRange {
            quantity: "Z",
            value: z,
        });
    }
    let zs = reaction.stoichiometric_mixture_fraction().value();
    let y_ox_air = reaction.air_oxygen_mass_fraction();
    let t_fuel = streams.fuel_temperature.value();
    let t_ox = streams.oxidiser_temperature.value();
    let t_ad = streams.adiabatic_flame_temperature.value();

    let (y_fuel, y_oxidiser, temperature) = if z <= zs {
        (0.0, y_ox_air * (zs - z) / zs, t_ox + (t_ad - t_ox) * z / zs)
    } else {
        (
            (z - zs) / (1.0 - zs),
            0.0,
            t_ad + (t_fuel - t_ad) * (z - zs) / (1.0 - zs),
        )
    };
    let y_inert = (1.0 - y_ox_air) * (1.0 - z);
    let y_products = 1.0 - y_fuel - y_oxidiser - y_inert;
    Ok(Composition {
        y_fuel: Dimensionless::new(y_fuel),
        y_oxidiser: Dimensionless::new(y_oxidiser),
        y_products: Dimensionless::new(y_products),
        y_inert: Dimensionless::new(y_inert),
        temperature: Temperature::new(temperature),
    })
}
