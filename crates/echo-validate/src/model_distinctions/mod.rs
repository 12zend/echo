//! Models of the layers, approximations, scope and reproducibility distinctions of §31
//! (T-0417).
//!
//! The same physical phenomenon (a pendulum, thermal radiation, a diffusive random walk)
//! is represented as a law, a mathematical model, a numerical model, a rendering model and
//! a perceptual model. Each layer is returned with its approximation record and its
//! validity scope, and every model is compared against a value derived without it (the
//! exact elliptic-integral period, the analytic Planck integral, exact finite-size
//! enumeration, or the counter-based RNG statistics).
//!
//! Terms: PH-31-001, PH-31-002, PH-31-003, PH-31-004, PH-31-005, PH-31-006,
//! PH-31-007, PH-31-008, PH-31-009, PH-31-010, PH-31-011, PH-31-012, PH-31-013,
//! PH-31-014, PH-31-015, PH-31-016, PH-31-017, PH-31-018

use core::f64::consts::PI;
use core::fmt;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Length, Temperature, Time};

/// Error of a model-distinction model when an input is outside its supported range.
///
/// Terms: PH-31-011, PH-31-016, PH-31-018
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDistinctionError(pub String);

impl ModelDistinctionError {
    /// Builds an error with a short explanation.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for ModelDistinctionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelDistinctionError {}

/// The six model layers that must not be confused.
///
/// Terms: PH-31-001, PH-31-002, PH-31-003, PH-31-004, PH-31-005, PH-31-006
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelLayer {
    /// The phenomenon itself (PH-31-001).
    Phenomenon,
    /// A generalised rule (PH-31-002).
    Law,
    /// The rule written as equations with explicit assumptions (PH-31-003).
    MathModel,
    /// The discrete approximation solved on a computer (PH-31-004).
    NumericalModel,
    /// The process that turns values into an image or sound (PH-31-005).
    RenderModel,
    /// The observer's sensory or perceptual model (PH-31-006).
    PerceptionModel,
}

impl ModelLayer {
    /// All six layers in ascending order.
    ///
    /// Terms: PH-31-001, PH-31-002, PH-31-003, PH-31-004, PH-31-005, PH-31-006
    pub const ALL: [Self; 6] = [
        Self::Phenomenon,
        Self::Law,
        Self::MathModel,
        Self::NumericalModel,
        Self::RenderModel,
        Self::PerceptionModel,
    ];

    /// Stable snake-case name.
    ///
    /// Terms: PH-31-001, PH-31-002, PH-31-003, PH-31-004, PH-31-005, PH-31-006
    pub fn name(self) -> &'static str {
        match self {
            Self::Phenomenon => "phenomenon",
            Self::Law => "law",
            Self::MathModel => "math_model",
            Self::NumericalModel => "numerical_model",
            Self::RenderModel => "render_model",
            Self::PerceptionModel => "perception_model",
        }
    }
}

/// Where a model comes from: basic laws, fitted observations, or an averaged field.
///
/// Terms: PH-31-013, PH-31-014, PH-31-015
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Derived from basic laws with as few fitted constants as possible (PH-31-013).
    FirstPrinciples,
    /// Fitted to observed behaviour, valid over a stated data range (PH-31-014).
    Phenomenological,
    /// Many interactions replaced by an average field, fluctuations dropped (PH-31-015).
    MeanField,
}

/// An approximation record: what was omitted and how large the error estimate is.
///
/// Terms: PH-31-007
#[derive(Debug, Clone, PartialEq)]
pub struct Approximation {
    /// Name of the approximation.
    pub name: &'static str,
    /// Description of the omitted terms or assumptions.
    pub omitted: &'static str,
    /// Estimated relative error (non-negative, finite).
    pub error_estimate: f64,
    /// Origin of the model.
    pub origin: Origin,
}

impl Approximation {
    /// Builds an approximation record, rejecting an empty description or a bad estimate.
    ///
    /// Terms: PH-31-007
    pub fn new(
        name: &'static str,
        omitted: &'static str,
        error_estimate: f64,
        origin: Origin,
    ) -> Result<Self, ModelDistinctionError> {
        if omitted.trim().is_empty() {
            return Err(ModelDistinctionError::new(
                "an approximation must name what it omits",
            ));
        }
        if !(error_estimate.is_finite() && error_estimate >= 0.0) {
            return Err(ModelDistinctionError::new(
                "error estimate must be finite and non-negative",
            ));
        }
        Ok(Self {
            name,
            omitted,
            error_estimate,
            origin,
        })
    }
}

/// The stated goal of a reproduction.
///
/// Terms: PH-31-008, PH-31-009, PH-31-010
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FidelityGoal {
    /// Complete reproduction (an ideal concept; a scope is always required) (PH-31-008).
    Complete,
    /// Perceptual agreement of what an observer senses (PH-31-009).
    Perceptual,
    /// Physical agreement of the target quantities and their evolution (PH-31-010).
    Physical,
}

/// A reproduction declaration: its goal and the non-empty list of items it covers.
///
/// Terms: PH-31-008, PH-31-009, PH-31-010
#[derive(Debug, Clone, PartialEq)]
pub struct Declaration {
    /// Stated goal.
    pub goal: FidelityGoal,
    /// Non-empty object-scope items (degrees of freedom, scales, interactions).
    pub scope: Vec<&'static str>,
}

impl Declaration {
    /// Builds a declaration; an empty scope is rejected for every goal.
    ///
    /// Terms: PH-31-008
    pub fn new(
        goal: FidelityGoal,
        scope: Vec<&'static str>,
    ) -> Result<Self, ModelDistinctionError> {
        if scope.is_empty() || scope.iter().any(|s| s.trim().is_empty()) {
            return Err(ModelDistinctionError::new(
                "a reproduction declaration must state a non-empty object scope",
            ));
        }
        Ok(Self { goal, scope })
    }

    /// Number of declared scope items; the physical and perceptual checks are recorded
    /// separately with their own evidence.
    ///
    /// Terms: PH-31-008
    pub fn scope_len(&self) -> usize {
        self.scope.len()
    }
}

/// Classification of a value against a model's validity scope.
///
/// Terms: PH-31-016, PH-31-018
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Classification {
    /// Inside the known range (endpoints included): interpolation is allowed.
    Interior,
    /// Outside the known range: the model is being extrapolated.
    Extrapolated,
}

/// Declared validity range of one input parameter.
///
/// Terms: PH-31-016, PH-31-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scope {
    /// Input name.
    pub parameter: &'static str,
    /// Inclusive lower bound.
    pub min: f64,
    /// Inclusive upper bound.
    pub max: f64,
}

impl Scope {
    /// Builds a scope with finite bounds `min < max`.
    ///
    /// Terms: PH-31-016, PH-31-018
    pub fn new(parameter: &'static str, min: f64, max: f64) -> Result<Self, ModelDistinctionError> {
        if !(min.is_finite() && max.is_finite() && min < max) {
            return Err(ModelDistinctionError::new(
                "scope bounds must be finite with min < max",
            ));
        }
        Ok(Self {
            parameter,
            min,
            max,
        })
    }

    /// Classifies `value`: inclusive endpoints are interior.
    ///
    /// Terms: PH-31-016, PH-31-018
    pub fn classify(&self, value: f64) -> Result<Classification, ModelDistinctionError> {
        if !value.is_finite() {
            return Err(ModelDistinctionError::new(
                "value to classify is not finite",
            ));
        }
        if value < self.min || value > self.max {
            Ok(Classification::Extrapolated)
        } else {
            Ok(Classification::Interior)
        }
    }
}

// ---------------------------------------------------------------------------
// Pendulum: phenomenon, law, mathematical model, numerical model.
// ---------------------------------------------------------------------------

/// Exact large-amplitude pendulum period `T = 2 pi sqrt(l/g) / AGM(1, cos(theta0/2))`.
///
/// `amplitude` is the release angle in radians (`0 <= amplitude < pi`). The complete
/// elliptic integral of the first kind is evaluated with the arithmetic-geometric mean,
/// which is an independent closed-form route from the equation of motion
/// `theta'' = -(g/l) sin theta`.
///
/// Terms: PH-31-001, PH-31-002
pub fn pendulum_period_exact(
    length: Length,
    gravity: Acceleration,
    amplitude: f64,
) -> Result<Time, ModelDistinctionError> {
    let l = length.value();
    let g = gravity.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(ModelDistinctionError::new("length must be positive"));
    }
    if !(g.is_finite() && g > 0.0) {
        return Err(ModelDistinctionError::new("gravity must be positive"));
    }
    if !(amplitude.is_finite() && amplitude.abs() < PI) {
        return Err(ModelDistinctionError::new(
            "amplitude must be finite with |amplitude| < pi",
        ));
    }
    let mut a = 1.0f64;
    let mut b = (0.5 * amplitude.abs()).cos();
    for _ in 0..16 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        a = next_a;
        b = next_b;
        if (a - b).abs() <= 1e-16 * a {
            break;
        }
    }
    let k = PI / (2.0 * a);
    Ok(Time::new(4.0 * (l / g).sqrt() * k))
}

/// Small-angle mathematical model period `T = 2 pi sqrt(l/g)`.
///
/// Terms: PH-31-002, PH-31-003
pub fn pendulum_period_small_angle(
    length: Length,
    gravity: Acceleration,
) -> Result<Time, ModelDistinctionError> {
    let l = length.value();
    let g = gravity.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(ModelDistinctionError::new("length must be positive"));
    }
    if !(g.is_finite() && g > 0.0) {
        return Err(ModelDistinctionError::new("gravity must be positive"));
    }
    Ok(Time::new(core::f64::consts::TAU * (l / g).sqrt()))
}

/// Numerical path of a pendulum integrated by velocity Verlet.
///
/// Terms: PH-31-001, PH-31-004
#[derive(Debug, Clone, PartialEq)]
pub struct PendulumPath {
    /// Sample times (s).
    pub times: Vec<Time>,
    /// Angle from the downward vertical (rad).
    pub angles: Vec<f64>,
    /// Angular velocity (rad s^-1).
    pub omegas: Vec<f64>,
    /// Time step used (s).
    pub dt: Time,
}

/// Integrates `theta'' = -(g/l) sin theta` from rest at `amplitude` with velocity Verlet.
///
/// Terms: PH-31-001, PH-31-004
pub fn integrate_pendulum(
    length: Length,
    gravity: Acceleration,
    amplitude: f64,
    dt: Time,
    steps: usize,
) -> Result<PendulumPath, ModelDistinctionError> {
    let l = length.value();
    let g = gravity.value();
    let h = dt.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(ModelDistinctionError::new("length must be positive"));
    }
    if !(g.is_finite() && g > 0.0) {
        return Err(ModelDistinctionError::new("gravity must be positive"));
    }
    if !amplitude.is_finite() {
        return Err(ModelDistinctionError::new("amplitude must be finite"));
    }
    if !(h.is_finite() && h > 0.0) {
        return Err(ModelDistinctionError::new("time step must be positive"));
    }
    if steps == 0 {
        return Err(ModelDistinctionError::new("steps must be at least one"));
    }
    let k = g / l;
    let mut theta = amplitude;
    let mut omega = 0.0f64;
    let mut times = Vec::with_capacity(steps + 1);
    let mut angles = Vec::with_capacity(steps + 1);
    let mut omegas = Vec::with_capacity(steps + 1);
    times.push(Time::new(0.0));
    angles.push(theta);
    omegas.push(omega);
    for i in 1..=steps {
        let half = omega - 0.5 * h * k * theta.sin();
        theta += h * half;
        omega = half - 0.5 * h * k * theta.sin();
        times.push(Time::new(i as f64 * h));
        angles.push(theta);
        omegas.push(omega);
    }
    Ok(PendulumPath {
        times,
        angles,
        omegas,
        dt,
    })
}

/// Period of an integrated pendulum from the first downward zero crossing (quarter period),
/// interpolated linearly between the bracketing samples.
///
/// Terms: PH-31-001, PH-31-004
pub fn period_from_zero_crossing(path: &PendulumPath) -> Option<f64> {
    let i = path
        .angles
        .windows(2)
        .position(|w| w[0] > 0.0 && w[1] <= 0.0)?;
    let (t0, a0) = (path.times[i].value(), path.angles[i]);
    let (t1, a1) = (path.times[i + 1].value(), path.angles[i + 1]);
    let fraction = if a1 == a0 { 0.0 } else { a0 / (a0 - a1) };
    Some(4.0 * (t0 + fraction * (t1 - t0)))
}

/// Linear (small-angle) oscillator path with the same velocity Verlet map as
/// [`integrate_pendulum`], starting from rest at `amplitude`.
///
/// Terms: PH-31-010
pub fn integrate_linear_verlet(
    length: Length,
    gravity: Acceleration,
    amplitude: f64,
    dt: Time,
    steps: usize,
) -> Result<PendulumPath, ModelDistinctionError> {
    let l = length.value();
    let g = gravity.value();
    let h = dt.value();
    if !(l.is_finite() && l > 0.0 && g.is_finite() && g > 0.0) {
        return Err(ModelDistinctionError::new(
            "length and gravity must be positive",
        ));
    }
    if !(h.is_finite() && h > 0.0) {
        return Err(ModelDistinctionError::new("time step must be positive"));
    }
    if !amplitude.is_finite() {
        return Err(ModelDistinctionError::new("amplitude must be finite"));
    }
    if steps == 0 {
        return Err(ModelDistinctionError::new("steps must be at least one"));
    }
    let k = g / l;
    let mut x = amplitude;
    let mut v = 0.0f64;
    let mut times = Vec::with_capacity(steps + 1);
    let mut angles = Vec::with_capacity(steps + 1);
    let mut omegas = Vec::with_capacity(steps + 1);
    times.push(Time::new(0.0));
    angles.push(x);
    omegas.push(v);
    for i in 1..=steps {
        let half = v - 0.5 * h * k * x;
        x += h * half;
        v = half - 0.5 * h * k * x;
        times.push(Time::new(i as f64 * h));
        angles.push(x);
        omegas.push(v);
    }
    Ok(PendulumPath {
        times,
        angles,
        omegas,
        dt,
    })
}

/// Exact discrete solution of the linear Verlet map for `x_n` (see `echo-mech::oscillator`):
/// `x_n = A cos(n Theta)` with `Theta = arccos(1 - (omega h)^2 / 2)`.
///
/// Terms: PH-31-010
pub fn linear_verlet_exact_displacement(amplitude: f64, omega: f64, dt: f64, step: usize) -> f64 {
    let theta = omega * dt;
    let big_theta = (1.0 - 0.5 * theta * theta).acos();
    amplitude * (step as f64 * big_theta).cos()
}

/// Relative oscillation amplitude of the discrete energy of the linear Verlet map:
/// `1 - (sin(Theta) / Theta)^2`, where `Theta = arccos(1 - (omega h)^2 / 2)`.
///
/// Terms: PH-31-010
pub fn linear_verlet_energy_relative_amplitude(omega: f64, dt: f64) -> f64 {
    let theta = omega * dt;
    if theta == 0.0 {
        return 0.0;
    }
    let big_theta = (1.0 - 0.5 * theta * theta).acos();
    let ratio = big_theta.sin() / theta;
    1.0 - ratio * ratio
}

// ---------------------------------------------------------------------------
// Rendering and perception layers.
// ---------------------------------------------------------------------------

/// Linear quantization of a value in `[0, 1]` to `levels` equally spaced display levels.
///
/// Terms: PH-31-005
pub fn quantize_render(value: f64, levels: usize) -> Result<f64, ModelDistinctionError> {
    if levels < 2 {
        return Err(ModelDistinctionError::new(
            "quantization needs at least two levels",
        ));
    }
    if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
        return Err(ModelDistinctionError::new(
            "render input must be finite and in [0, 1]",
        ));
    }
    let max_index = (levels - 1) as f64;
    let index = (value * max_index).round();
    Ok(index / max_index)
}

/// Weber-Fechner perceptual response `R = ln(I / I_ref)` (arbitrary units).
///
/// Terms: PH-31-006, PH-31-009
pub fn weber_fechner_response(
    intensity: f64,
    reference: f64,
) -> Result<f64, ModelDistinctionError> {
    if !(intensity.is_finite() && intensity > 0.0) {
        return Err(ModelDistinctionError::new(
            "perceived intensity must be positive",
        ));
    }
    if !(reference.is_finite() && reference > 0.0) {
        return Err(ModelDistinctionError::new(
            "reference intensity must be positive",
        ));
    }
    Ok((intensity / reference).ln())
}

// ---------------------------------------------------------------------------
// Thermal radiation: first-principles law, approximations and phenomenological fit.
// ---------------------------------------------------------------------------

/// Physical constants needed by the radiation models, loaded from `params/core`.
///
/// Terms: PH-31-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiationConstants {
    /// Planck constant (J s).
    pub plank_h: f64,
    /// Speed of light in vacuum (m s^-1).
    pub speed_of_light: f64,
    /// Boltzmann constant (J K^-1).
    pub boltzmann: f64,
}

impl RadiationConstants {
    /// Validates the constants.
    ///
    /// Terms: PH-31-013
    pub fn new(
        plank_h: f64,
        speed_of_light: f64,
        boltzmann: f64,
    ) -> Result<Self, ModelDistinctionError> {
        for (v, name) in [
            (plank_h, "Planck constant"),
            (speed_of_light, "speed of light"),
            (boltzmann, "Boltzmann constant"),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(ModelDistinctionError::new(format!(
                    "{name} must be positive"
                )));
            }
        }
        Ok(Self {
            plank_h,
            speed_of_light,
            boltzmann,
        })
    }
}

fn validate_radiation(
    wavelength: Length,
    temperature: Temperature,
) -> Result<(f64, f64), ModelDistinctionError> {
    let lambda = wavelength.value();
    let t = temperature.value();
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(ModelDistinctionError::new("wavelength must be positive"));
    }
    if !(t.is_finite() && t > 0.0) {
        return Err(ModelDistinctionError::new("temperature must be positive"));
    }
    Ok((lambda, t))
}

/// Planck spectral radiance `B_lambda` per metre of wavelength
/// `2 h c^2 / lambda^5 / (exp(h c / (lambda k T)) - 1)` in W sr^-1 m^-3.
///
/// Terms: PH-31-013
pub fn planck_spectral_radiance(
    wavelength: Length,
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<f64, ModelDistinctionError> {
    let (lambda, t) = validate_radiation(wavelength, temperature)?;
    let h = constants.plank_h;
    let c = constants.speed_of_light;
    let k = constants.boltzmann;
    let x = h * c / (lambda * k * t);
    Ok(2.0 * h * c * c / lambda.powi(5) / x.exp_m1())
}

/// Wien approximation `2 h c^2 / lambda^5 * exp(-h c / (lambda k T))`, W sr^-1 m^-3.
///
/// Terms: PH-31-007
pub fn wien_spectral_radiance(
    wavelength: Length,
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<f64, ModelDistinctionError> {
    let (lambda, t) = validate_radiation(wavelength, temperature)?;
    let h = constants.plank_h;
    let c = constants.speed_of_light;
    let k = constants.boltzmann;
    let x = h * c / (lambda * k * t);
    Ok(2.0 * h * c * c / lambda.powi(5) * (-x).exp())
}

/// Rayleigh-Jeans approximation `2 c k T / lambda^4`, W sr^-1 m^-3.
///
/// Terms: PH-31-007
pub fn rayleigh_jeans_spectral_radiance(
    wavelength: Length,
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<f64, ModelDistinctionError> {
    let (lambda, t) = validate_radiation(wavelength, temperature)?;
    Ok(2.0 * constants.speed_of_light * constants.boltzmann * t / lambda.powi(4))
}

/// Stefan-Boltzmann constant derived from the basic constants,
/// `sigma = 2 pi^5 k^4 / (15 h^3 c^2)` (W m^-2 K^-4).
///
/// Terms: PH-31-013
pub fn stefan_boltzmann_constant(constants: &RadiationConstants) -> f64 {
    let h = constants.plank_h;
    let c = constants.speed_of_light;
    let k = constants.boltzmann;
    2.0 * PI.powi(5) * k.powi(4) / (15.0 * h.powi(3) * c * c)
}

/// Hemispheric black-body exitance `sigma T^4` (W m^-2).
///
/// Terms: PH-31-013
pub fn stefan_boltzmann_exitance(
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<f64, ModelDistinctionError> {
    let t = temperature.value();
    if !(t.is_finite() && t > 0.0) {
        return Err(ModelDistinctionError::new("temperature must be positive"));
    }
    Ok(stefan_boltzmann_constant(constants) * t.powi(4))
}

/// Hemispheric black-body exitance obtained numerically from Planck's law:
/// `F = pi * integral B_lambda d lambda = (2 pi k^4 T^4 / (h^3 c^2)) * integral x^3/(e^x-1) dx`
/// with `x = h c / (lambda k T)`, integrated by Simpson's rule on `(0, 80)`.
///
/// Terms: PH-31-013
pub fn planck_exitance_numeric(
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<f64, ModelDistinctionError> {
    let t = temperature.value();
    if !(t.is_finite() && t > 0.0) {
        return Err(ModelDistinctionError::new("temperature must be positive"));
    }
    let integrand = |x: f64| -> f64 {
        if x < 1e-8 {
            // x^3 / (e^x - 1) -> x^2 as x -> 0.
            x * x
        } else {
            x.powi(3) / x.exp_m1()
        }
    };
    const N: usize = 8000;
    let a = 0.0;
    let b = 80.0;
    let h = (b - a) / N as f64;
    let mut sum = integrand(a) + integrand(b);
    for i in 1..N {
        let x = a + i as f64 * h;
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * integrand(x);
    }
    let integral = sum * h / 3.0;
    let k = constants.boltzmann;
    let hh = constants.plank_h;
    let c = constants.speed_of_light;
    let prefactor = 2.0 * PI * k.powi(4) * t.powi(4) / (hh.powi(3) * c * c);
    Ok(prefactor * integral)
}

/// Least-squares fit of `ln y = ln A + p ln x`; returns `(p, A)`.
///
/// Terms: PH-31-014
pub fn fit_power_law(xs: &[f64], ys: &[f64]) -> Result<(f64, f64), ModelDistinctionError> {
    if xs.len() != ys.len() || xs.len() < 3 {
        return Err(ModelDistinctionError::new(
            "power-law fit needs at least three matching points",
        ));
    }
    if xs
        .iter()
        .chain(ys.iter())
        .any(|v| !(v.is_finite() && *v > 0.0))
    {
        return Err(ModelDistinctionError::new(
            "power-law fit needs positive finite values",
        ));
    }
    let lx: Vec<f64> = xs.iter().map(|v| v.ln()).collect();
    let ly: Vec<f64> = ys.iter().map(|v| v.ln()).collect();
    let n = lx.len() as f64;
    let mx = lx.iter().sum::<f64>() / n;
    let my = ly.iter().sum::<f64>() / n;
    let sxx = lx.iter().map(|x| (x - mx).powi(2)).sum::<f64>();
    if sxx == 0.0 {
        return Err(ModelDistinctionError::new(
            "power-law fit needs spread in x",
        ));
    }
    let sxy = lx
        .iter()
        .zip(&ly)
        .map(|(x, y)| (x - mx) * (y - my))
        .sum::<f64>();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    Ok((slope, intercept.exp()))
}

/// Phenomenological power-law model `F(T) = F_ref * (T / T_ref)^p`.
///
/// Terms: PH-31-014
pub fn phenomenological_flux(
    temperature: f64,
    reference_temperature: f64,
    reference_flux: f64,
    exponent: f64,
) -> Result<f64, ModelDistinctionError> {
    if !(temperature.is_finite()
        && temperature > 0.0
        && reference_temperature.is_finite()
        && reference_temperature > 0.0
        && reference_flux.is_finite()
        && reference_flux > 0.0
        && exponent.is_finite())
    {
        return Err(ModelDistinctionError::new(
            "phenomenological flux needs positive temperatures and flux",
        ));
    }
    Ok(reference_flux * (temperature / reference_temperature).powf(exponent))
}

// ---------------------------------------------------------------------------
// Mean field: exact finite-N Curie-Weiss vs the mean-field self-consistency.
// ---------------------------------------------------------------------------

/// Binomial coefficient `C(n, k)`.
fn binom(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut result = 1.0;
    for i in 0..k {
        result *= (n - i) as f64 / (i + 1) as f64;
    }
    result
}

/// Exact magnetisation per spin of the complete-graph (Curie-Weiss) Ising model with
/// `N` spins, dimensionless coupling `beta J` and field `beta h`.
///
/// `H = -(J / (2N)) (sum sigma_i)^2 - h sum sigma_i`, so a configuration with `k` up
/// spins (`m = (2k - N)/N`) has Boltzmann weight `C(N,k) exp(beta J N m^2 / 2 + beta h N m)`.
///
/// Terms: PH-31-015
pub fn curie_weiss_exact(n: usize, beta_j: f64, beta_h: f64) -> Result<f64, ModelDistinctionError> {
    if n == 0 || n > 400 {
        return Err(ModelDistinctionError::new("spin count must be in 1..=400"));
    }
    if !(beta_j.is_finite() && beta_h.is_finite()) {
        return Err(ModelDistinctionError::new(
            "coupling and field must be finite",
        ));
    }
    let nf = n as f64;
    let mut weights = Vec::with_capacity(n + 1);
    let mut max_log = f64::NEG_INFINITY;
    for k in 0..=n {
        let m = (2.0 * k as f64 - nf) / nf;
        let log_w = binom(n, k).ln() + 0.5 * beta_j * nf * m * m + beta_h * nf * m;
        max_log = max_log.max(log_w);
        weights.push((m, log_w));
    }
    let mut z = 0.0;
    let mut sum_m = 0.0;
    for (m, log_w) in weights {
        let w = (log_w - max_log).exp();
        z += w;
        sum_m += m * w;
    }
    if !(z.is_finite() && z > 0.0) {
        return Err(ModelDistinctionError::new("partition sum is not finite"));
    }
    Ok(sum_m / z)
}

/// Mean-field magnetisation obtained from `m = tanh(beta J m + beta h)` by bisection on
/// the monotone function `f(m) = tanh(beta J m + beta h) - m`.
///
/// Terms: PH-31-015
pub fn curie_weiss_mean_field(beta_j: f64, beta_h: f64) -> Result<f64, ModelDistinctionError> {
    if !(beta_j.is_finite() && beta_h.is_finite() && beta_j >= 0.0) {
        return Err(ModelDistinctionError::new(
            "coupling must be non-negative and finite",
        ));
    }
    let f = |m: f64| (beta_j * m + beta_h).tanh() - m;
    // Pick the stable branch selected by the sign of the field: the largest root on
    // [0, 1] for h >= 0, the most negative root on [-1, 0] for h < 0. On that bracket
    // f starts non-negative at the axis and ends negative at the pole.
    let (mut lo, mut hi) = if beta_h >= 0.0 {
        (0.0f64, 1.0f64)
    } else {
        (-1.0f64, 0.0f64)
    };
    if f(lo) < 0.0 || f(hi) > 0.0 {
        return Err(ModelDistinctionError::new(
            "mean-field root is not bracketed",
        ));
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

// ---------------------------------------------------------------------------
// Deterministic chaos, stochastic random walk and counter-based reproducibility.
// ---------------------------------------------------------------------------

/// Iterates the logistic map `x_{n+1} = r x_n (1 - x_n)`.
///
/// `r` must be in `[0, 4]` and `x0` in `[0, 1]`. At `r = 4` the map is conjugate to the
/// tent map and its Lyapunov exponent is `ln 2`.
///
/// Terms: PH-31-011
pub fn logistic_map(x0: f64, r: f64, steps: usize) -> Result<Vec<f64>, ModelDistinctionError> {
    if !(x0.is_finite() && (0.0..=1.0).contains(&x0)) {
        return Err(ModelDistinctionError::new(
            "initial state must be in [0, 1]",
        ));
    }
    if !(r.is_finite() && (0.0..=4.0).contains(&r)) {
        return Err(ModelDistinctionError::new("growth rate must be in [0, 4]"));
    }
    if steps == 0 {
        return Err(ModelDistinctionError::new("steps must be at least one"));
    }
    let mut out = Vec::with_capacity(steps + 1);
    let mut x = x0;
    out.push(x);
    for _ in 0..steps {
        x = r * x * (1.0 - x);
        out.push(x);
    }
    Ok(out)
}

/// One-dimensional random walk of `steps` steps of length `step_length` (metres),
/// taking each sign from the counter-based RNG dimension 0 at sample `i`.
///
/// Terms: PH-31-012, PH-31-017
pub fn random_walk_path(
    rng: Rng,
    steps: usize,
    step_length: f64,
) -> Result<Vec<f64>, ModelDistinctionError> {
    if steps == 0 {
        return Err(ModelDistinctionError::new("steps must be at least one"));
    }
    if !(step_length.is_finite() && step_length >= 0.0) {
        return Err(ModelDistinctionError::new(
            "step length must be non-negative",
        ));
    }
    let mut x = 0.0f64;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(x);
    for i in 0..steps {
        let u = rng.uniform_f64(0, i as u32, 0);
        let sign = if u < 0.5 { -1.0 } else { 1.0 };
        x += sign * step_length;
        out.push(x);
    }
    Ok(out)
}

/// Final displacement of a random walk of `steps` steps of unit length from one seed.
///
/// Terms: PH-31-012, PH-31-017
pub fn random_walk_final(rng: Rng, steps: usize) -> Result<f64, ModelDistinctionError> {
    let path = random_walk_path(rng, steps, 1.0)?;
    path.last()
        .copied()
        .ok_or_else(|| ModelDistinctionError::new("empty random walk"))
}

// ---------------------------------------------------------------------------
// Interpolation table and extrapolation.
// ---------------------------------------------------------------------------

/// Linear interpolation of a strictly increasing table, reporting whether `x` is
/// extrapolated (outside `[xs[0], xs[last]]`).
///
/// Terms: PH-31-016
pub fn linear_interpolate(
    xs: &[f64],
    ys: &[f64],
    x: f64,
) -> Result<(f64, Classification), ModelDistinctionError> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return Err(ModelDistinctionError::new(
            "interpolation table needs at least two matching points",
        ));
    }
    if xs.iter().chain(ys.iter()).any(|v| !v.is_finite()) || !x.is_finite() {
        return Err(ModelDistinctionError::new(
            "interpolation values must be finite",
        ));
    }
    if xs.windows(2).any(|w| w[1] <= w[0]) {
        return Err(ModelDistinctionError::new(
            "interpolation grid must be strictly increasing",
        ));
    }
    let first = xs[0];
    let last = xs[xs.len() - 1];
    let value = if x <= first {
        let t = (x - first) / (xs[1] - first);
        ys[0] + t * (ys[1] - ys[0])
    } else if x >= last {
        let n = xs.len();
        let t = (x - last) / (last - xs[n - 2]);
        ys[n - 1] + t * (ys[n - 1] - ys[n - 2])
    } else {
        let i = xs
            .windows(2)
            .position(|w| x <= w[1])
            .ok_or_else(|| ModelDistinctionError::new("x not bracketed"))?;
        let t = (x - xs[i]) / (xs[i + 1] - xs[i]);
        ys[i] + t * (ys[i + 1] - ys[i])
    };
    let class = if x < first || x > last {
        Classification::Extrapolated
    } else {
        Classification::Interior
    };
    Ok((value, class))
}

/// Piecewise linear interpolation error on a grid with spacing `h` scales as `O(h^2)`;
/// this helper returns the maximum error on the midpoints of a uniform grid.
///
/// Terms: PH-31-016
pub fn max_midpoint_interpolation_error(
    function: impl Fn(f64) -> Result<f64, ModelDistinctionError>,
    min: f64,
    max: f64,
    intervals: usize,
) -> Result<f64, ModelDistinctionError> {
    if intervals == 0 {
        return Err(ModelDistinctionError::new(
            "interpolation grid needs at least one interval",
        ));
    }
    let h = (max - min) / intervals as f64;
    let xs: Vec<f64> = (0..=intervals).map(|i| min + i as f64 * h).collect();
    let mut ys = Vec::with_capacity(xs.len());
    for &x in &xs {
        ys.push(function(x)?);
    }
    let mut max_err = 0.0f64;
    for i in 0..intervals {
        let mid = 0.5 * (xs[i] + xs[i + 1]);
        let exact = function(mid)?;
        let (approx, _) = linear_interpolate(&xs, &ys, mid)?;
        max_err = max_err.max((approx - exact).abs());
    }
    Ok(max_err)
}
