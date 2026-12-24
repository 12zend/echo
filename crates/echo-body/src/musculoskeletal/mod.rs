//! Musculoskeletal models for T-0382 (PH-15-001..009, 029..032).
//!
//! Overview of the models:
//!
//! - bone: Euler–Bernoulli bending of a hollow section, yield strain,
//!   Frost/Huiskes mechanostat remodelling and fracture-healing stiffness;
//! - muscle: Hill force–velocity, activation ODE, passive exponential
//!   elasticity, fatigue factor and the synthesis/breakdown area balance;
//! - tendon/ligament: two-phase toe/linear stress–strain law and strain energy;
//! - joint: planar two-link forward kinematics and range-of-motion limits;
//! - gait: inverted-pendulum stance and Froude number;
//! - running: vertical spring–mass model;
//! - posture: delayed PD balance of an inverted pendulum;
//! - reflex: pupil light reflex with pure latency and the steady-state curve.
//!
//! Terms: PH-15-001, PH-15-002, PH-15-003, PH-15-004, PH-15-005, PH-15-006,
//! PH-15-007, PH-15-008, PH-15-009, PH-15-029, PH-15-030, PH-15-031, PH-15-032

use core::f64::consts::PI;
use core::fmt;

use echo_core::units::{Force, Length, Pressure, Time, Velocity};

/// Domain error of the musculoskeletal models.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

fn finite(value: f64, name: &str) -> Result<f64, ModelError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ModelError(format!("{name} must be finite, got {value}")))
    }
}

fn positive(value: f64, name: &str) -> Result<f64, ModelError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ModelError(format!("{name} must be positive, got {value}")))
    }
}

// ---------------------------------------------------------------------------
// Bone: elasticity, plasticity, remodelling, fracture healing
// ---------------------------------------------------------------------------

/// Second moment of area of a hollow circular section, `π (r_o^4 - r_i^4) / 4` in m^4.
///
/// Terms: PH-15-001
pub fn second_moment_annulus(outer: Length, inner: Length) -> Result<f64, ModelError> {
    let ro = positive(outer.value(), "outer radius")?;
    let ri = finite(inner.value(), "inner radius")?;
    if ri < 0.0 || ri >= ro {
        return Err(ModelError(format!(
            "inner radius {ri} must be in [0, {ro})"
        )));
    }
    Ok(PI * (ro.powi(4) - ri.powi(4)) / 4.0)
}

/// Numerical quadrature of `∫∫ y² r dr dθ` (m^4) over the same annulus, for
/// checking [`second_moment_annulus`].
///
/// Terms: PH-15-001
pub fn second_moment_annulus_numeric(outer: Length, inner: Length, nr: usize, nt: usize) -> f64 {
    let ro = outer.value();
    let ri = inner.value();
    if !(ro > ri && ri >= 0.0) || nr == 0 || nt == 0 {
        return f64::NAN;
    }
    let dr = (ro - ri) / nr as f64;
    let dtheta = 2.0 * PI / nt as f64;
    let mut sum = 0.0;
    for ir in 0..nr {
        let r = ri + (ir as f64 + 0.5) * dr;
        for it in 0..nt {
            let theta = (it as f64 + 0.5) * dtheta;
            let y = r * theta.sin();
            sum += y * y * r * dr * dtheta;
        }
    }
    sum
}

/// Bending stress `σ = M y / I` (Pa), with y measured from the neutral axis.
///
/// Terms: PH-15-001
pub fn bending_stress(moment: f64, y: Length, second_moment: f64) -> Result<Pressure, ModelError> {
    let m = finite(moment, "bending moment")?;
    let yy = finite(y.value(), "y")?;
    let i = positive(second_moment, "second moment")?;
    Ok(Pressure::new(m * yy / i))
}

/// Linear elastic strain `ε = σ / E` (dimensionless).
///
/// Terms: PH-15-001
pub fn elastic_strain(stress: Pressure, modulus: Pressure) -> Result<f64, ModelError> {
    let s = finite(stress.value(), "stress")?;
    let e = positive(modulus.value(), "modulus")?;
    Ok(s / e)
}

/// Yield bending moment `M_y = E ε_y I / r_o` (N m): the moment at which the
/// outermost fibre reaches the yield strain.
///
/// Terms: PH-15-001
pub fn yield_moment(
    modulus: Pressure,
    yield_strain: f64,
    second_moment: f64,
    outer: Length,
) -> Result<f64, ModelError> {
    let e = positive(modulus.value(), "modulus")?;
    let ey = positive(yield_strain, "yield strain")?;
    let i = positive(second_moment, "second moment")?;
    let ro = positive(outer.value(), "outer radius")?;
    Ok(e * ey * i / ro)
}

/// Elastic strain energy per unit volume `σ² / (2 E)` (J m^-3).
///
/// Terms: PH-15-001
pub fn elastic_energy_density(stress: Pressure, modulus: Pressure) -> Result<f64, ModelError> {
    let s = finite(stress.value(), "stress")?;
    let e = positive(modulus.value(), "modulus")?;
    Ok(s * s / (2.0 * e))
}

/// Plastic strain left after unloading from total strain `strain` (ε_p = max(0, |ε| - ε_y)).
///
/// Terms: PH-15-001
pub fn plastic_strain(strain: f64, yield_strain: f64) -> Result<f64, ModelError> {
    let e = finite(strain, "strain")?;
    let ey = positive(yield_strain, "yield strain")?;
    Ok((e.abs() - ey).max(0.0))
}

/// Mechanostat rate `dρ/dt` (kg m^-3 s^-1): formation above `eps_max`,
/// resorption below `eps_min`, none inside the dead band.
///
/// The card's T0 mechanostat threshold (Frost); `rate` has units
/// (kg m^-3 s^-1) per unit strain.
///
/// Terms: PH-15-002
pub fn mechanostat_rate(strain: f64, eps_min: f64, eps_max: f64, rate: f64) -> f64 {
    if strain > eps_max {
        rate * (strain - eps_max)
    } else if strain < eps_min {
        rate * (strain - eps_min)
    } else {
        0.0
    }
}

/// Analytic bone density under a constant strain (T0/T1 mechanostat).
///
/// Terms: PH-15-002
pub fn remodel_analytic(
    density0: f64,
    strain: f64,
    eps_min: f64,
    eps_max: f64,
    rate: f64,
    time: Time,
) -> Result<f64, ModelError> {
    let t = finite(time.value(), "time")?;
    if t < 0.0 {
        return Err(ModelError("time must be non-negative".into()));
    }
    let slope = mechanostat_rate(strain, eps_min, eps_max, rate);
    Ok((density0 + slope * t).max(0.0))
}

/// RK4 integration of the constant-strain mechanostat.
///
/// Terms: PH-15-002
pub fn remodel_rk4(
    density0: f64,
    strain: f64,
    eps_min: f64,
    eps_max: f64,
    rate: f64,
    dt: Time,
    steps: usize,
) -> Result<f64, ModelError> {
    let h = positive(dt.value(), "time step")?;
    let mut rho = density0;
    let f = |_r: f64| mechanostat_rate(strain, eps_min, eps_max, rate);
    for _ in 0..steps {
        let k1 = f(rho);
        let k2 = f(rho + 0.5 * h * k1);
        let k3 = f(rho + 0.5 * h * k2);
        let k4 = f(rho + h * k3);
        rho = (rho + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0).max(0.0);
    }
    Ok(rho)
}

/// Healing stiffness fraction `s(t) = 1 - exp(-t / tau)` (dimensionless).
///
/// Terms: PH-15-032
pub fn healing_fraction(time: Time, tau: Time) -> Result<f64, ModelError> {
    let t = finite(time.value(), "time")?;
    let tau = positive(tau.value(), "healing time constant")?;
    if t < 0.0 {
        return Err(ModelError("time must be non-negative".into()));
    }
    Ok(1.0 - (-t / tau).exp())
}

/// Flexural stiffness of a healing hollow bone `EI(t) = s(t) E I` (N m^2).
///
/// Terms: PH-15-032
pub fn healed_flexural_rigidity(intact: f64, time: Time, tau: Time) -> Result<f64, ModelError> {
    let ei = positive(intact, "flexural rigidity")?;
    Ok(ei * healing_fraction(time, tau)?)
}

/// Tip deflection of a cantilever under a tip load, `δ = P L³ / (3 E I)` (m).
///
/// Terms: PH-15-032
pub fn cantilever_deflection(
    load: Force,
    length: Length,
    rigidity: f64,
) -> Result<Length, ModelError> {
    let p = finite(load.value(), "load")?;
    let l = positive(length.value(), "length")?;
    let ei = positive(rigidity, "flexural rigidity")?;
    Ok(Length::new(p * l.powi(3) / (3.0 * ei)))
}

/// Independent quadrature of the cantilever deflection by virtual work
/// `δ = ∫₀^L P (L - x)² / (EI) dx` (m); Simpson rule with `n` even panels.
///
/// Terms: PH-15-032
pub fn cantilever_deflection_numeric(
    load: Force,
    length: Length,
    rigidity: f64,
    n: usize,
) -> Result<f64, ModelError> {
    let p = finite(load.value(), "load")?;
    let l = positive(length.value(), "length")?;
    let ei = positive(rigidity, "flexural rigidity")?;
    if n == 0 || n % 2 != 0 {
        return Err(ModelError(
            "Simpson panels must be positive and even".into(),
        ));
    }
    let h = l / n as f64;
    let f = |x: f64| p * (l - x).powi(2) / ei;
    let mut sum = f(0.0) + f(l);
    for i in 1..n {
        let x = i as f64 * h;
        sum += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    Ok(sum * h / 3.0)
}

// ---------------------------------------------------------------------------
// Muscle: contraction, passive elasticity, fatigue, hypertrophy/atrophy
// ---------------------------------------------------------------------------

/// Hill force–velocity relation for concentric contraction, with
/// `A = a_ratio F_0` and `B = a_ratio v_max`:
/// `F = (F_0 + A) B / (v + B) - A` (N).
///
/// `v` is shortening speed (positive for shortening) and must lie in
/// `[0, v_max]`.
///
/// Terms: PH-15-003, PH-15-030
pub fn hill_force(
    f0: Force,
    v: Velocity,
    vmax: Velocity,
    a_ratio: f64,
) -> Result<Force, ModelError> {
    let f0 = positive(f0.value(), "F_0")?;
    let vv = finite(v.value(), "shortening speed")?;
    let vmax = positive(vmax.value(), "v_max")?;
    let ar = positive(a_ratio, "Hill a/F_0")?;
    if vv < 0.0 || vv > vmax {
        return Err(ModelError(format!(
            "shortening speed {vv} outside [0, {vmax}] m s^-1"
        )));
    }
    let a = ar * f0;
    let b = ar * vmax;
    Ok(Force::new((f0 + a) * b / (vv + b) - a))
}

/// Analytic activation response to a unit step on `da/dt = (u - a) / tau`.
///
/// Terms: PH-15-003
pub fn activation_step(time: Time, tau: Time, command: f64) -> Result<f64, ModelError> {
    let t = finite(time.value(), "time")?;
    let tau = positive(tau.value(), "activation time constant")?;
    let u = finite(command, "command")?;
    if t < 0.0 || !(0.0..=1.0).contains(&u) {
        return Err(ModelError("time must be >= 0 and command in [0, 1]".into()));
    }
    Ok(u * (1.0 - (-t / tau).exp()))
}

/// RK4 integration of the first-order activation ODE for a constant command,
/// splitting rise (`u > a`) and decay time constants.
///
/// Terms: PH-15-003
pub fn activation_rk4(
    a0: f64,
    command: f64,
    tau_act: Time,
    tau_deact: Time,
    dt: Time,
    steps: usize,
) -> Result<f64, ModelError> {
    let ta = positive(tau_act.value(), "tau_act")?;
    let td = positive(tau_deact.value(), "tau_deact")?;
    let h = positive(dt.value(), "time step")?;
    let mut a = finite(a0, "initial activation")?;
    let rhs = |x: f64| (command - x) / if command >= x { ta } else { td };
    for _ in 0..steps {
        let k1 = rhs(a);
        let k2 = rhs(a + 0.5 * h * k1);
        let k3 = rhs(a + 0.5 * h * k2);
        let k4 = rhs(a + h * k3);
        a += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    Ok(a)
}

/// Passive muscle stress `A (exp(B (λ - 1)) - 1)` for `λ >= 1`, zero below
/// (Pa). `a_pa` is A in Pa, `b` is dimensionless.
///
/// Terms: PH-15-004
pub fn passive_stress(a_pa: Pressure, b: f64, stretch: f64) -> Result<Pressure, ModelError> {
    let a = finite(a_pa.value(), "A")?;
    let bb = finite(b, "B")?;
    let lambda = finite(stretch, "stretch ratio")?;
    if a < 0.0 || bb < 0.0 || lambda < 0.0 {
        return Err(ModelError("negative parameter in passive stress".into()));
    }
    if lambda <= 1.0 {
        return Ok(Pressure::new(0.0));
    }
    Ok(Pressure::new(a * ((bb * (lambda - 1.0)).exp() - 1.0)))
}

/// Fatigue factor `f(t) = max(0, 1 - k t)` (dimensionless).
///
/// Terms: PH-15-030
pub fn fatigue_factor(time: Time, rate: f64) -> Result<f64, ModelError> {
    let t = finite(time.value(), "time")?;
    let k = finite(rate, "fatigue rate")?;
    if t < 0.0 || k < 0.0 {
        return Err(ModelError(
            "time and fatigue rate must be non-negative".into(),
        ));
    }
    Ok((1.0 - k * t).max(0.0))
}

/// Effective force after applying the fatigue factor.
///
/// Terms: PH-15-030
pub fn fatigued_force(force: Force, factor: f64) -> Result<Force, ModelError> {
    let f = finite(force.value(), "force")?;
    let ff = finite(factor, "fatigue factor")?;
    if !(0.0..=1.0).contains(&ff) {
        return Err(ModelError("fatigue factor must be in [0, 1]".into()));
    }
    Ok(Force::new(f * ff))
}

/// Analytic muscle cross-section `A(t) = A* + (A_0 - A*) exp(-k t)` under
/// constant synthesis `k_syn = k A*` (m^2).
///
/// Terms: PH-15-031
pub fn muscle_area_analytic(
    area0: f64,
    steady: f64,
    k_deg: f64,
    time: Time,
) -> Result<f64, ModelError> {
    let a0 = finite(area0, "initial area")?;
    let a_star = finite(steady, "steady area")?;
    let k = positive(k_deg, "breakdown rate")?;
    let t = finite(time.value(), "time")?;
    if a0 < 0.0 || a_star < 0.0 || t < 0.0 {
        return Err(ModelError("negative area or time".into()));
    }
    Ok(a_star + (a0 - a_star) * (-k * t).exp())
}

/// RK4 integration of `dA/dt = k_syn - k_deg A` (m^2).
///
/// Terms: PH-15-031
pub fn muscle_area_rk4(
    area0: f64,
    k_syn: f64,
    k_deg: f64,
    dt: Time,
    steps: usize,
) -> Result<f64, ModelError> {
    let k = positive(k_deg, "breakdown rate")?;
    let h = positive(dt.value(), "time step")?;
    let syn = finite(k_syn, "synthesis rate")?;
    let mut a = finite(area0, "initial area")?;
    let rhs = |x: f64| syn - k * x.max(0.0);
    for _ in 0..steps {
        let k1 = rhs(a);
        let k2 = rhs(a + 0.5 * h * k1);
        let k3 = rhs(a + 0.5 * h * k2);
        let k4 = rhs(a + h * k3);
        a = (a + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0).max(0.0);
    }
    Ok(a)
}

/// Half-life `ln 2 / k` (s) of exponential muscle atrophy.
///
/// Terms: PH-15-031
pub fn atrophy_half_life(k_deg: f64) -> Result<Time, ModelError> {
    let k = positive(k_deg, "breakdown rate")?;
    Ok(Time::new(core::f64::consts::LN_2 / k))
}

// ---------------------------------------------------------------------------
// Tendon and ligament: toe and linear stress-strain law
// ---------------------------------------------------------------------------

/// Two-phase tendon/ligament stress (Pa): `E ε² / (2 ε_c)` in the toe region
/// `0 <= ε <= ε_c` and `E (ε - ε_c / 2)` in the linear region, C1 at `ε_c`.
///
/// `modulus` is E in Pa and `eps_c` the toe-limit strain.
///
/// Terms: PH-15-005
pub fn tendon_stress(modulus: Pressure, eps_c: f64, strain: f64) -> Result<Pressure, ModelError> {
    let e = positive(modulus.value(), "modulus")?;
    let ec = positive(eps_c, "toe strain limit")?;
    let s = finite(strain, "strain")?;
    if s < 0.0 {
        return Err(ModelError("tendon strain must be non-negative".into()));
    }
    let sigma = if s <= ec {
        e * s * s / (2.0 * ec)
    } else {
        e * (s - ec / 2.0)
    };
    Ok(Pressure::new(sigma))
}

/// Tangential stiffness `dσ/dε` (Pa) of the tendon law.
///
/// Terms: PH-15-005
pub fn tendon_tangent(modulus: Pressure, eps_c: f64, strain: f64) -> Result<Pressure, ModelError> {
    let e = positive(modulus.value(), "modulus")?;
    let ec = positive(eps_c, "toe strain limit")?;
    let s = finite(strain, "strain")?;
    if s < 0.0 {
        return Err(ModelError("tendon strain must be non-negative".into()));
    }
    let tangent = if s <= ec { e * s / ec } else { e };
    Ok(Pressure::new(tangent))
}

/// Analytic strain energy density `∫₀^ε σ dε'` (J m^-3).
///
/// Terms: PH-15-005
pub fn tendon_energy_density(
    modulus: Pressure,
    eps_c: f64,
    strain: f64,
) -> Result<f64, ModelError> {
    let e = positive(modulus.value(), "modulus")?;
    let ec = positive(eps_c, "toe strain limit")?;
    let s = finite(strain, "strain")?;
    if s < 0.0 {
        return Err(ModelError("tendon strain must be non-negative".into()));
    }
    if s <= ec {
        Ok(e * s.powi(3) / (6.0 * ec))
    } else {
        Ok(e * (s * s / 2.0 - ec * s / 2.0 + ec * ec / 6.0))
    }
}

/// Numerical Simpson integration of `∫₀^ε σ(ε') dε'` (J m^-3), independent of
/// the closed-form energy.
///
/// Terms: PH-15-005
pub fn tendon_energy_numeric(
    modulus: Pressure,
    eps_c: f64,
    strain: f64,
    n: usize,
) -> Result<f64, ModelError> {
    if strain <= 0.0 || n == 0 || n % 2 != 0 {
        return Err(ModelError(
            "positive strain and even panels required".into(),
        ));
    }
    let h = strain / n as f64;
    let f = |x: f64| tendon_stress(modulus, eps_c, x).map(|p| p.value());
    let mut sum = f(0.0)? + f(strain)?;
    for i in 1..n {
        let x = i as f64 * h;
        let v = f(x)?;
        sum += if i % 2 == 1 { 4.0 * v } else { 2.0 * v };
    }
    Ok(sum * h / 3.0)
}

// ---------------------------------------------------------------------------
// Joint kinematics
// ---------------------------------------------------------------------------

/// Planar two-link forward kinematics returning the endpoint `(x, y)` in m.
///
/// Terms: PH-15-006
/// Angles are in radians (dimensionless, SI).
pub fn two_link_fk(
    l1: Length,
    l2: Length,
    theta1: f64,
    theta2: f64,
) -> Result<(Length, Length), ModelError> {
    let l1v = positive(l1.value(), "L_1")?;
    let l2v = positive(l2.value(), "L_2")?;
    let t1 = finite(theta1, "theta_1")?;
    let t2 = finite(theta2, "theta_2")?;
    let x = l1v * t1.cos() + l2v * (t1 + t2).cos();
    let y = l1v * t1.sin() + l2v * (t1 + t2).sin();
    Ok((Length::new(x), Length::new(y)))
}

/// Planar rotation matrix for a rotation by `theta`.
///
/// Terms: PH-15-006
pub fn rotation_2d(theta: f64) -> [[f64; 2]; 2] {
    let t = theta;
    [[t.cos(), -t.sin()], [t.sin(), t.cos()]]
}

/// Clamp a joint angle to the range of motion scaled about zero
/// (`range_scale` multiplies the limits in rad).
///
/// Terms: PH-15-006
pub fn clamp_to_range(theta: f64, min: f64, max: f64, range_scale: f64) -> Result<f64, ModelError> {
    let lo = min * range_scale;
    let hi = max * range_scale;
    if range_scale <= 0.0 || lo > hi {
        return Err(ModelError("invalid range of motion".into()));
    }
    Ok(theta.clamp(lo, hi))
}

// ---------------------------------------------------------------------------
// Gait: inverted pendulum and Froude number
// ---------------------------------------------------------------------------

/// Froude number `Fr = v² / (g L)`.
///
/// Terms: PH-15-007
pub fn froude_number(speed: Velocity, gravity: f64, leg_length: Length) -> Result<f64, ModelError> {
    let v = finite(speed.value(), "speed")?;
    let g = positive(gravity, "gravity")?;
    let l = positive(leg_length.value(), "leg length")?;
    Ok(v * v / (g * l))
}

/// Angular acceleration of a rigid inverted pendulum, `θ̈ = (g / L) sin θ`.
///
/// Terms: PH-15-007
pub fn inverted_pendulum_accel(
    theta: f64,
    gravity: f64,
    leg_length: Length,
) -> Result<f64, ModelError> {
    let th = finite(theta, "angle")?;
    let g = positive(gravity, "gravity")?;
    let l = positive(leg_length.value(), "leg length")?;
    Ok(g / l * th.sin())
}

/// RK4 trajectory of the inverted pendulum in θ (rad) from `theta0`, zero
/// initial angular velocity; returns `(t, θ, ω)` samples.
///
/// Terms: PH-15-007
pub fn inverted_pendulum_rk4(
    theta0: f64,
    gravity: f64,
    leg_length: Length,
    dt: Time,
    steps: usize,
) -> Result<Vec<(f64, f64, f64)>, ModelError> {
    let h = positive(dt.value(), "time step")?;
    let mut th = finite(theta0, "initial angle")?;
    let mut w = 0.0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, th, w));
    let acc = |x: f64| inverted_pendulum_accel(x, gravity, leg_length);
    for i in 1..=steps {
        let k1t = w;
        let k1w = acc(th)?;
        let k2t = w + 0.5 * h * k1w;
        let k2w = acc(th + 0.5 * h * k1t)?;
        let k3t = w + 0.5 * h * k2w;
        let k3w = acc(th + 0.5 * h * k2t)?;
        let k4t = w + h * k3w;
        let k4w = acc(th + h * k3t)?;
        th += h * (k1t + 2.0 * k2t + 2.0 * k3t + k4t) / 6.0;
        w += h * (k1w + 2.0 * k2w + 2.0 * k3w + k4w) / 6.0;
        out.push((i as f64 * h, th, w));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Running: vertical spring-mass model
// ---------------------------------------------------------------------------

/// Acceleration of the vertical spring-mass runner `ẍ = -k x / m + g`.
///
/// Terms: PH-15-008
pub fn spring_mass_accel(
    x: f64,
    stiffness: f64,
    mass: f64,
    gravity: f64,
) -> Result<f64, ModelError> {
    let xv = finite(x, "compression")?;
    let k = positive(stiffness, "leg stiffness")?;
    let m = positive(mass, "mass")?;
    let g = finite(gravity, "gravity")?;
    if g < 0.0 {
        return Err(ModelError("gravity must be non-negative".into()));
    }
    Ok(-k * xv / m + g)
}

/// RK4 trajectory of the spring-mass runner from `x0` (m) at rest; returns
/// samples `(t, x, v)`.
///
/// Terms: PH-15-008
pub fn spring_mass_rk4(
    x0: f64,
    stiffness: f64,
    mass: f64,
    gravity: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<(f64, f64, f64)>, ModelError> {
    spring_mass_rk4_initial(x0, 0.0, stiffness, mass, gravity, dt, steps)
}

/// RK4 trajectory of the spring-mass runner from `x0` (m) and vertical
/// velocity `v0` (m s^-1, compression increasing).
///
/// Terms: PH-15-008
pub fn spring_mass_rk4_initial(
    x0: f64,
    v0: f64,
    stiffness: f64,
    mass: f64,
    gravity: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<(f64, f64, f64)>, ModelError> {
    let h = positive(dt.value(), "time step")?;
    let mut x = finite(x0, "initial compression")?;
    let mut v = finite(v0, "initial velocity")?;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, x, v));
    let acc = |xx: f64| spring_mass_accel(xx, stiffness, mass, gravity);
    for i in 1..=steps {
        let k1x = v;
        let k1v = acc(x)?;
        let k2x = v + 0.5 * h * k1v;
        let k2v = acc(x + 0.5 * h * k1x)?;
        let k3x = v + 0.5 * h * k2v;
        let k3v = acc(x + 0.5 * h * k2x)?;
        let k4x = v + h * k3v;
        let k4v = acc(x + h * k3x)?;
        x += h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
        v += h * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0;
        out.push((i as f64 * h, x, v));
    }
    Ok(out)
}

/// Energy of the vertical spring-mass runner per unit mass:
/// `0.5 v² + 0.5 (k/m) x² - g x` (J kg^-1); conserved by the undamped dynamics.
///
/// Terms: PH-15-008
pub fn spring_mass_energy(
    x: f64,
    v: f64,
    stiffness: f64,
    mass: f64,
    gravity: f64,
) -> Result<f64, ModelError> {
    let xv = finite(x, "x")?;
    let vv = finite(v, "v")?;
    let k = positive(stiffness, "leg stiffness")?;
    let m = positive(mass, "mass")?;
    let g = finite(gravity, "gravity")?;
    if g < 0.0 {
        return Err(ModelError("gravity must be non-negative".into()));
    }
    Ok(0.5 * vv * vv + 0.5 * (k / m) * xv * xv - g * xv)
}

// ---------------------------------------------------------------------------
// Posture: delayed PD feedback of an inverted pendulum
// ---------------------------------------------------------------------------

/// Posture parameters, SI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostureParams {
    /// Gravity `g` (m s^-2).
    pub gravity: f64,
    /// Centre-of-mass height `h` (m).
    pub height: f64,
    /// Body mass `m` (kg).
    pub mass: f64,
    /// Proportional feedback gain `K_p` (N m rad^-1).
    pub kp: f64,
    /// Derivative feedback gain `K_d` (N m s rad^-1).
    pub kd: f64,
    /// Neural delay `tau` (s).
    pub delay: f64,
}

/// Posture angular acceleration including delayed PD control:
/// `θ̈ = (g/h) θ + u / (m h²)`, `u = -K_p θ(t-τ) - K_d θdot(t-τ)`.
///
/// Terms: PH-15-009
pub fn posture_accel(
    theta: f64,
    theta_delayed: f64,
    omega_delayed: f64,
    p: &PostureParams,
) -> Result<f64, ModelError> {
    let h = positive(p.height, "height")?;
    let m = positive(p.mass, "mass")?;
    let g = positive(p.gravity, "gravity")?;
    let u = -p.kp * theta_delayed - p.kd * omega_delayed;
    Ok(g / h * theta + u / (m * h * h))
}

/// RK4 integration of the delayed PD posture model. `delay_steps` is the
/// history length in steps; returns `(t, θ, ω)` samples.
///
/// Terms: PH-15-009
pub fn posture_rk4(
    theta0: f64,
    p: &PostureParams,
    dt: Time,
    steps: usize,
) -> Result<Vec<(f64, f64, f64)>, ModelError> {
    let h = positive(dt.value(), "time step")?;
    let delay = finite(p.delay, "delay")?;
    if delay < 0.0 {
        return Err(ModelError("delay must be non-negative".into()));
    }
    let mut hist_theta = vec![theta0];
    let mut hist_omega = vec![0.0];
    let mut th = theta0;
    let mut w = 0.0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, th, w));
    let delayed_at = |hist_t: &[f64], hist_w: &[f64], t: f64, now: (f64, f64)| -> (f64, f64) {
        if delay <= 0.0 {
            return now;
        }
        let td = t - delay;
        if td <= 0.0 {
            return (hist_t[0], hist_w[0]);
        }
        let x = td / h;
        let j = (x.floor() as usize).min(hist_t.len().saturating_sub(2));
        let frac = (x - j as f64).clamp(0.0, 1.0);
        let j1 = (j + 1).min(hist_t.len() - 1);
        (
            hist_t[j] + frac * (hist_t[j1] - hist_t[j]),
            hist_w[j] + frac * (hist_w[j1] - hist_w[j]),
        )
    };
    for i in 0..steps {
        let t = i as f64 * h;
        let th0 = th;
        let w0 = w;
        let k1t = w0;
        let (d0t, d0w) = delayed_at(&hist_theta, &hist_omega, t, (th0, w0));
        let k1w = posture_accel(th0, d0t, d0w, p)?;
        let th2 = th0 + 0.5 * h * k1t;
        let w2 = w0 + 0.5 * h * k1w;
        let k2t = w2;
        let (d1t, d1w) = delayed_at(&hist_theta, &hist_omega, t + 0.5 * h, (th2, w2));
        let k2w = posture_accel(th2, d1t, d1w, p)?;
        let th3 = th0 + 0.5 * h * k2t;
        let w3 = w0 + 0.5 * h * k2w;
        let k3t = w3;
        let (d2t, d2w) = delayed_at(&hist_theta, &hist_omega, t + 0.5 * h, (th3, w3));
        let k3w = posture_accel(th3, d2t, d2w, p)?;
        let th4 = th0 + h * k3t;
        let w4 = w0 + h * k3w;
        let k4t = w4;
        let (d3t, d3w) = delayed_at(&hist_theta, &hist_omega, t + h, (th4, w4));
        let k4w = posture_accel(th4, d3t, d3w, p)?;
        th = th0 + h * (k1t + 2.0 * k2t + 2.0 * k3t + k4t) / 6.0;
        w = w0 + h * (k1w + 2.0 * k2w + 2.0 * k3w + k4w) / 6.0;
        hist_theta.push(th);
        hist_omega.push(w);
        out.push(((i + 1) as f64 * h, th, w));
    }
    Ok(out)
}

/// Largest real part of the characteristic roots of the linearised delayed
/// posture model `s² - g/h + (K_p/(m h²) + K_d s/(m h²)) exp(-s τ) = 0`,
/// found by Newton iteration in the complex plane from several seeds.
///
/// Returns `None` when no root converged within tolerance.
///
/// Terms: PH-15-009
pub fn posture_dominant_root(p: &PostureParams) -> Option<f64> {
    let a = p.gravity / p.height;
    let cp = p.kp / (p.mass * p.height * p.height);
    let cd = p.kd / (p.mass * p.height * p.height);
    let tau = p.delay;
    let f = |s: (f64, f64)| {
        // s^2 - a + (cp + cd s) e^{-s tau}
        let (sr, si) = s;
        let s2 = (sr * sr - si * si, 2.0 * sr * si);
        let exp_re = (-sr * tau).exp();
        let (er, ei) = (exp_re * (si * tau).cos(), exp_re * (-si * tau).sin());
        // (cp + cd s) * e
        let pr = cp + cd * sr;
        let pi = cd * si;
        (s2.0 - a + pr * er - pi * ei, s2.1 + pr * ei + pi * er)
    };
    let df = |s: (f64, f64)| {
        let (sr, si) = s;
        let exp_re = (-sr * tau).exp();
        let (er, ei) = (exp_re * (si * tau).cos(), exp_re * (-si * tau).sin());
        let pr = cp + cd * sr;
        let pi = cd * si;
        // derivative: 2s + (cd - tau (cp + cd s)) e
        let qr = cd - tau * pr;
        let qi = -tau * pi;
        (2.0 * sr + qr * er - qi * ei, 2.0 * si + qr * ei + qi * er)
    };
    let mut best: Option<(f64, f64)> = None; // (real part, magnitude of residual)
    for re in [-10.0, -5.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0] {
        for im in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0] {
            for sign in [1.0_f64, -1.0] {
                let mut s = (re, sign * im);
                let mut ok = true;
                for _ in 0..60 {
                    let (fr, fi) = f(s);
                    let (dr, di) = df(s);
                    let den = dr * dr + di * di;
                    if den < 1e-24 {
                        ok = false;
                        break;
                    }
                    let step = ((fr * dr + fi * di) / den, (fi * dr - fr * di) / den);
                    s.0 -= step.0;
                    s.1 -= step.1;
                    if step.0 * step.0 + step.1 * step.1 < 1e-24 {
                        break;
                    }
                }
                if ok {
                    let (fr, fi) = f(s);
                    if fr * fr + fi * fi < 1e-12 {
                        match best {
                            Some((br, _)) if br >= s.0 => {}
                            _ => best = Some((s.0, (fr * fr + fi * fi).sqrt())),
                        }
                    }
                }
            }
        }
    }
    best.map(|(r, _)| r)
}

// ---------------------------------------------------------------------------
// Reflex: pupil light reflex
// ---------------------------------------------------------------------------

/// Steady pupil diameter `D_ss(L) = 4.9 - 3 tanh[0.4 (log10 L + 1)]` in mm
/// (Watson & Yellott 2012); valid for photopic luminance `L >= 0.01 cd m^-2`.
/// `gain_scale` multiplies the response amplitude term `3 tanh(...)` about 4.9.
///
/// Terms: PH-15-029
pub fn pupil_steady_diameter_mm(luminance_cd_m2: f64, gain_scale: f64) -> Result<f64, ModelError> {
    let l = positive(luminance_cd_m2, "luminance")?;
    let g = positive(gain_scale, "gain scale")?;
    if l < 0.01 {
        return Err(ModelError(format!(
            "luminance {l} cd m^-2 is outside the photopic range (>= 0.01)"
        )));
    }
    Ok(4.9 - 3.0 * g * (0.4 * (l.log10() + 1.0)).tanh())
}

/// Pupil diameter at `t` for a luminance history `luminance(t)` and pure
/// latency `latency`: `D(t) = D_ss(L(t - latency))` in mm.
///
/// Terms: PH-15-029
pub fn pupil_delayed_mm(
    luminance: impl Fn(f64) -> f64,
    t: f64,
    latency: Time,
    gain_scale: f64,
) -> Result<f64, ModelError> {
    if t < 0.0 || latency.value() < 0.0 {
        return Err(ModelError("negative time or latency".into()));
    }
    let delayed_t = t - latency.value();
    let l = if delayed_t < 0.0 {
        luminance(0.0)
    } else {
        luminance(delayed_t)
    };
    pupil_steady_diameter_mm(l, gain_scale)
}
