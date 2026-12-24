//! Flame phenomena: turbulent flames, flame colours, spherical flames, fire whirls, embers,
//! combustion instability, CO, NOx, knock and metal combustion (§12).
//!
//! Models are the T0–T1 tiers of the PH-12 cards. All physical quantities use SI units; where a
//! dimensioned type of `echo_core::units` exists it is used directly.
//!
//! Terms: PH-12-006, PH-12-018, PH-12-019, PH-12-020, PH-12-026, PH-12-027, PH-12-028,
//! PH-12-029, PH-12-031, PH-12-035

#![allow(clippy::type_complexity, clippy::neg_cmp_op_on_partial_ord)] // grid kernels with many physical inputs

use core::f64::consts::{PI, TAU};
use core::fmt;

use echo_core::units::{Acceleration, Length, Power, Temperature, Time, Velocity};

/// Boltzmann constant k_B, J K^-1 (SI 2019 defining value).
///
/// Terms: PH-12-018
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Elementary charge e, C (SI 2019 defining value); eV = e J.
///
/// Terms: PH-12-018
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;

/// Stefan–Boltzmann constant σ, W m^-2 K^-4 (CODATA 2022 derived value).
///
/// Terms: PH-12-019
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419_184e-8;

/// Specific gas constant of air, J kg^-1 K^-1 (R/M with M = 0.02897 kg mol^-1, unverified).
///
/// Terms: PH-12-027, PH-12-031
pub const AIR_GAS_CONSTANT: f64 = 287.05;

/// Error of a flame-phenomenon model.
///
/// Terms: PH-12-006
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlameError {
    /// A parameter is non-finite or outside the model domain.
    InvalidInput(&'static str),
    /// An iteration did not converge.
    NotConverged(&'static str),
}

impl fmt::Display for FlameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Self::NotConverged(m) => write!(f, "not converged: {m}"),
        }
    }
}

impl std::error::Error for FlameError {}

/// Result type of this module.
///
/// Terms: PH-12-006
pub type FlameResult<T> = core::result::Result<T, FlameError>;

fn positive(v: f64, name: &'static str) -> FlameResult<f64> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(FlameError::InvalidInput(name))
    }
}

// ---------------------------------------------------------------------------
// PH-12-006: turbulent flame regime and wrinkling
// ---------------------------------------------------------------------------

/// Borghi/Peters regime of a turbulent premixed flame.
///
/// Terms: PH-12-006
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    /// Thin wrinkled flame: `Ka < 1`, `Da > 1`.
    Flamelet,
    /// Thin reaction zones: `1 <= Ka < 100`, `Da > 1`.
    ThinReactionZone,
    /// Well-stirred or broken reaction zones.
    Distributed,
}

/// Dimensionless numbers and times of a turbulent flame.
///
/// Terms: PH-12-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurbulentRegime {
    /// Integral time `L/u'`, s.
    pub tau_t: f64,
    /// Chemical time `delta_L/S_L`, s.
    pub tau_c: f64,
    /// Kolmogorov time `(nu/eps)^(1/2)`, s.
    pub tau_eta: f64,
    /// Dissipation `u'^3/L`, m^2 s^-3.
    pub epsilon: f64,
    /// Kolmogorov length `(nu^3/eps)^(1/4)`, m.
    pub eta: f64,
    /// Damköhler number `tau_t/tau_c`.
    pub da: f64,
    /// Karlovitz number `tau_c/tau_eta`.
    pub ka: f64,
    /// Regime classification.
    pub regime: Regime,
}

/// Computes the turbulent flame regime from `L` (m), `u'` (m s^-1), `S_L` (m s^-1),
/// `delta_L` (m) and `nu` (m^2 s^-1).
///
/// Terms: PH-12-006
pub fn turbulent_regime(
    integral_length: Length,
    u_prime: Velocity,
    s_l: Velocity,
    delta_l: Length,
    nu: f64,
) -> FlameResult<TurbulentRegime> {
    positive(integral_length.value(), "integral length")?;
    positive(u_prime.value(), "u prime")?;
    positive(s_l.value(), "laminar speed")?;
    positive(delta_l.value(), "flame thickness")?;
    positive(nu, "kinematic viscosity")?;
    let l = integral_length.value();
    let u = u_prime.value();
    let eps = u * u * u / l;
    let tau_t = l / u;
    let tau_c = delta_l.value() / s_l.value();
    let tau_eta = (nu / eps).sqrt();
    let eta = (nu * nu * nu / eps).powf(0.25);
    let da = tau_t / tau_c;
    let ka = tau_c / tau_eta;
    let regime = if da > 1.0 && ka < 1.0 {
        Regime::Flamelet
    } else if da > 1.0 && ka < 100.0 {
        Regime::ThinReactionZone
    } else {
        Regime::Distributed
    };
    Ok(TurbulentRegime {
        tau_t,
        tau_c,
        tau_eta,
        epsilon: eps,
        eta,
        da,
        ka,
        regime,
    })
}

/// Wrinkling factor `Xi >= 1`: `1 + c (u'/S_L) min(Ka, 1)^(1/4)` (engineering correlation with
/// unverified coefficient `c`).
///
/// Terms: PH-12-006
pub fn wrinkling_factor(u_prime: Velocity, s_l: Velocity, ka: f64, c: f64) -> FlameResult<f64> {
    positive(u_prime.value(), "u prime")?;
    positive(s_l.value(), "laminar speed")?;
    if !(c.is_finite() && c >= 0.0) || !ka.is_finite() || ka <= 0.0 {
        return Err(FlameError::InvalidInput("wrinkling correlation input"));
    }
    Ok(1.0 + c * (u_prime.value() / s_l.value()) * ka.min(1.0).powf(0.25))
}

// ---------------------------------------------------------------------------
// PH-12-018 / PH-12-035: line emission and LTE
// ---------------------------------------------------------------------------

/// Spectral line of an atom or molecule: wavelength in m, upper-level energy in eV,
/// statistical weight `g_u`, transition probability `A_ul` in s^-1.
///
/// Terms: PH-12-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line {
    /// Wavelength, m.
    pub wavelength: Length,
    /// Upper-level energy, eV.
    pub energy_ev: f64,
    /// Statistical weight of the upper level.
    pub g_u: f64,
    /// Spontaneous transition probability, s^-1.
    pub a_ul: f64,
}

/// LTE line emissivity proportional to `g_u A_ul exp(-E_u/(k_B T)) / lambda` (arbitrary common
/// normalisation).
///
/// Terms: PH-12-018
pub fn lte_line_emissivity(line: &Line, t: Temperature) -> FlameResult<f64> {
    positive(line.wavelength.value(), "wavelength")?;
    positive(line.g_u, "g_u")?;
    positive(line.a_ul, "A_ul")?;
    positive(t.value(), "temperature")?;
    let kt_ev = BOLTZMANN * t.value() / ELEMENTARY_CHARGE;
    Ok(line.g_u * line.a_ul / line.wavelength.value() * (-line.energy_ev / kt_ev).exp())
}

/// A Gaussian-broadened spectral line with a 1/e half-width in nm.
///
/// Terms: PH-12-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandLine {
    /// Centre wavelength, nm.
    pub nm: f64,
    /// Relative strength (positive).
    pub strength: f64,
    /// Gaussian standard deviation, nm.
    pub sigma_nm: f64,
}

/// Evaluates the sum of Gaussian lines at wavelength `nm`.
///
/// Terms: PH-12-018
pub fn line_spectrum(nm: f64, lines: &[BandLine]) -> f64 {
    lines
        .iter()
        .map(|l| {
            let d = (nm - l.nm) / l.sigma_nm;
            l.strength * (-0.5 * d * d).exp() / (l.sigma_nm * TAU.sqrt())
        })
        .sum()
}

/// Wavelength of the largest line in a list (m).
///
/// Terms: PH-12-018
pub fn strongest_line(lines: &[Line]) -> Option<Line> {
    lines.iter().copied().max_by(|a, b| {
        a.g_u
            .partial_cmp(&b.g_u)
            .unwrap_or(core::cmp::Ordering::Equal)
    })
}

/// Sodium D-line wavelengths (vacuum/air standard values, NIST ASD unverified).
///
/// Terms: PH-12-018
pub const SODIUM_D2_NM: f64 = 588.995;
/// Sodium D1 line wavelength, nm.
///
/// Terms: PH-12-018
pub const SODIUM_D1_NM: f64 = 589.592;

/// Magnesium neutral resonance lines, nm (NIST ASD unverified).
///
/// Terms: PH-12-035
pub const MG_LINES_NM: [f64; 3] = [285.213, 383.826, 517.268];

/// Molar mass of Mg, kg mol^-1 (IUPAC 24.305 g mol^-1).
///
/// Terms: PH-12-035
pub const MG_MOLAR_MASS: f64 = 0.024_305;

/// Molar mass of MgO, kg mol^-1 (IUPAC atomic masses, 40.304 g mol^-1).
///
/// Terms: PH-12-035
pub const MGO_MOLAR_MASS: f64 = 0.040_304;

/// Standard enthalpy of formation of MgO(s), J mol^-1 (NIST-JANAF −601.6 kJ mol^-1, unverified).
///
/// Terms: PH-12-035
pub const MGO_FORMATION_ENTHALPY: f64 = -601_600.0;

/// Heat released per unit mass of Mg burned to MgO, J kg^-1.
///
/// Terms: PH-12-035
pub fn magnesium_heat_per_mass() -> f64 {
    -MGO_FORMATION_ENTHALPY / MG_MOLAR_MASS
}

/// Mass of MgO formed per unit mass of Mg, dimensionless.
///
/// Terms: PH-12-035
pub fn magnesium_oxide_mass_ratio() -> f64 {
    MGO_MOLAR_MASS / MG_MOLAR_MASS
}

/// Planck spectral radiance (proportional form), W m^-3 (without sr^-1 normalisation).
///
/// Terms: PH-12-018, PH-12-035
pub fn planck_radiance(nm: f64, t: Temperature) -> f64 {
    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 299_792_458.0;
    let l = nm * 1.0e-9;
    2.0 * H * C * C / l.powi(5) / ((H * C / (l * BOLTZMANN * t.value())).exp() - 1.0)
}

// ---------------------------------------------------------------------------
// PH-12-019 / PH-12-020: spherical flame, buoyancy and fire whirl
// ---------------------------------------------------------------------------

/// Stretch rate of a spherical flame `K = 2 (dR/dt) / R`.
///
/// Terms: PH-12-019, PH-12-015
pub fn spherical_stretch(radius: Length, speed: Velocity) -> FlameResult<f64> {
    positive(radius.value(), "radius")?;
    Ok(2.0 * speed.value() / radius.value())
}

/// Buoyancy acceleration `g' = g (T_b − T_u)/T_u`.
///
/// Terms: PH-12-019
pub fn reduced_gravity(
    gravity: Acceleration,
    t_b: Temperature,
    t_u: Temperature,
) -> FlameResult<f64> {
    positive(t_u.value(), "ambient temperature")?;
    if !gravity.value().is_finite() || gravity.value() < 0.0 {
        return Err(FlameError::InvalidInput("gravity"));
    }
    Ok(gravity.value() * (t_b.value() - t_u.value()) / t_u.value())
}

/// Buoyant speed scale `u_b = sqrt(g' L)`.
///
/// Terms: PH-12-019
pub fn buoyant_speed(
    gravity: Acceleration,
    t_b: Temperature,
    t_u: Temperature,
    length: Length,
) -> FlameResult<Velocity> {
    positive(length.value(), "length")?;
    let gp = reduced_gravity(gravity, t_b, t_u)?;
    if gp <= 0.0 {
        return Err(FlameError::InvalidInput("T_b must exceed T_u"));
    }
    Ok(Velocity::new((gp * length.value()).sqrt()))
}

/// Tangential speed of an irrotational vortex with circulation `gamma`: `v = Gamma / (2 pi r)`.
///
/// Terms: PH-12-020
pub fn free_vortex_speed(circulation: f64, radius: Length) -> FlameResult<Velocity> {
    positive(radius.value(), "radius")?;
    if !circulation.is_finite() {
        return Err(FlameError::InvalidInput("circulation"));
    }
    Ok(Velocity::new(circulation / (TAU * radius.value())))
}

/// Buoyant plume similarity velocity `u_c = c (g Q_c / (rho c_p T_inf))^(1/3)`.
///
/// Terms: PH-12-020
pub fn plume_velocity(
    coefficient: f64,
    gravity: Acceleration,
    convective_power: Power,
    rho: f64,
    cp: f64,
    t_inf: Temperature,
) -> FlameResult<Velocity> {
    positive(coefficient, "coefficient")?;
    positive(convective_power.value(), "convective power")?;
    positive(rho, "density")?;
    positive(cp, "specific heat")?;
    positive(t_inf.value(), "ambient temperature")?;
    if !(gravity.value().is_finite() && gravity.value() > 0.0) {
        return Err(FlameError::InvalidInput("gravity"));
    }
    let base = gravity.value() * convective_power.value() / (rho * cp * t_inf.value());
    Ok(Velocity::new(coefficient * base.cbrt()))
}

/// Radial flame-front profile `R(theta)` from `R0`, laminar speed `S_L`, buoyant speed `u_b` and
/// time `t`. `theta = 0` is upward. The buoyancy term elongates only the upward side:
/// `R(theta) = R0 + S_L t + u_b t max(cos theta, 0)^2`.
///
/// Terms: PH-12-019, PH-12-020
pub fn flame_radius_profile(
    radius0: Length,
    s_l: Velocity,
    u_b: Velocity,
    t: Time,
    count: usize,
) -> FlameResult<Vec<f64>> {
    positive(radius0.value(), "radius")?;
    positive(s_l.value(), "laminar speed")?;
    if !u_b.value().is_finite() || u_b.value() < 0.0 {
        return Err(FlameError::InvalidInput("buoyant speed"));
    }
    if count == 0 {
        return Err(FlameError::InvalidInput("count"));
    }
    let base = radius0.value() + s_l.value() * t.value();
    let add = u_b.value() * t.value();
    Ok((0..count)
        .map(|i| {
            let th = TAU * i as f64 / count as f64;
            base + add * th.cos().max(0.0).powi(2)
        })
        .collect())
}

// ---------------------------------------------------------------------------
// PH-12-026: embers
// ---------------------------------------------------------------------------

/// Terminal velocity of a spherical particle:
/// `v_t = sqrt(4 rho_p g d / (3 C_D rho_a))`.
///
/// Terms: PH-12-026
pub fn terminal_velocity(
    rho_p: f64,
    diameter: Length,
    rho_a: f64,
    c_d: f64,
    gravity: f64,
) -> FlameResult<Velocity> {
    positive(rho_p, "particle density")?;
    positive(diameter.value(), "diameter")?;
    positive(rho_a, "air density")?;
    positive(c_d, "drag coefficient")?;
    positive(gravity, "gravity")?;
    Ok(Velocity::new(
        (4.0 * rho_p * gravity * diameter.value() / (3.0 * c_d * rho_a)).sqrt(),
    ))
}

/// Integrates the ember vertical motion and cooling with RK4 in time (wind fixed along x).
///
/// State: `(x, z, vx, vz, T, m)`. Drag is quadratic, gravity and buoyancy act vertically, mass
/// decreases at `burn_rate` and temperature follows `m c_p dT/dt = q_burn mdot - h A (T - T_g) -
/// eps sigma A (T^4 - T_env^4)`. Returns `(time, x, z, T, m)` samples.
///
/// Terms: PH-12-026
#[allow(clippy::too_many_arguments)]
pub fn integrate_ember(
    diameter: Length,
    initial_temp: Temperature,
    initial_mass: f64,
    burn_rate: f64,
    cp: f64,
    drag_coefficient: f64,
    wind: Velocity,
    ambient_temp: Temperature,
    dt: Time,
    steps: usize,
) -> FlameResult<Vec<(f64, f64, f64, f64, f64)>> {
    positive(diameter.value(), "diameter")?;
    positive(initial_mass, "mass")?;
    positive(cp, "specific heat")?;
    positive(drag_coefficient, "drag coefficient")?;
    positive(dt.value(), "time step")?;
    positive(diameter.value(), "diameter")?;
    if steps == 0 || steps > 200_000 {
        return Err(FlameError::InvalidInput("steps"));
    }
    let rho_p = 400.0_f64;
    let rho_a = 1.2_f64;
    let g = 9.80665_f64;
    let area = PI * diameter.value() * diameter.value() / 4.0;
    let vol = PI * diameter.value().powi(3) / 6.0;
    let mass_ref = rho_p * vol;
    let burn_heat = 1.5e7_f64; // J kg^-1, wood char combustion heat (unverified)
    let eps = 0.9_f64;
    let h_conv = 20.0_f64;
    let t_env = ambient_temp.value();
    let drag_k = 0.5 * drag_coefficient * rho_a * area / mass_ref;
    let mut state = [0.0_f64, 0.0, 0.0, 0.0, initial_temp.value(), initial_mass];
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, 0.0, 0.0, state[4], state[5]));
    let deriv = |s: [f64; 6]| -> [f64; 6] {
        let rel_x = s[2] - wind.value();
        let rel_z = s[3];
        let speed = (rel_x * rel_x + rel_z * rel_z).sqrt();
        let drag = drag_k * speed;
        let m = s[5].max(1e-12);
        let dvx = -drag * rel_x;
        let dvz = -drag * rel_z - g;
        let dm = -burn_rate;
        let heat_burn = burn_heat * burn_rate;
        let heat_loss = h_conv * area * (s[4] - t_env)
            + eps * STEFAN_BOLTZMANN * area * (s[4].powi(4) - t_env.powi(4));
        let dt_temp = (heat_burn - heat_loss) / (m * cp).max(1e-12);
        [s[2], s[3], dvx, dvz, dt_temp, dm]
    };
    let h = dt.value();
    for i in 1..=steps {
        let k1 = deriv(state);
        let mut s2 = state;
        for j in 0..6 {
            s2[j] += 0.5 * h * k1[j];
        }
        let k2 = deriv(s2);
        let mut s3 = state;
        for j in 0..6 {
            s3[j] += 0.5 * h * k2[j];
        }
        let k3 = deriv(s3);
        let mut s4 = state;
        for j in 0..6 {
            s4[j] += h * k3[j];
        }
        let k4 = deriv(s4);
        for j in 0..6 {
            state[j] += h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
        if !state.iter().all(|v| v.is_finite()) {
            return Err(FlameError::NotConverged("ember integration"));
        }
        if state[5] <= 0.0 {
            state[5] = 0.0;
            out.push((i as f64 * h, state[0], state[1], state[4], state[5]));
            break;
        }
        out.push((i as f64 * h, state[0], state[1], state[4], state[5]));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-12-027 / PH-12-031: acoustic modes, instability and knock
// ---------------------------------------------------------------------------

/// Closed-closed tube eigenfrequency `f_n = n c / (2 L)`.
///
/// Terms: PH-12-027
pub fn closed_tube_frequency(n: u32, sound_speed: Velocity, length: Length) -> FlameResult<f64> {
    positive(sound_speed.value(), "sound speed")?;
    positive(length.value(), "length")?;
    if n == 0 {
        return Err(FlameError::InvalidInput("mode number"));
    }
    Ok(n as f64 * sound_speed.value() / (2.0 * length.value()))
}

/// Numerical eigenfrequency of a closed tube by finite-difference discretisation of
/// `d²p/dx² + k² p = 0`, `p'(0) = p'(L) = 0`; returns the first mode frequency. Used to verify
/// the analytic formula with an independent method.
///
/// Terms: PH-12-027
pub fn closed_tube_first_mode_numeric(
    sound_speed: Velocity,
    length: Length,
    nodes: usize,
) -> FlameResult<f64> {
    positive(sound_speed.value(), "sound speed")?;
    positive(length.value(), "length")?;
    if nodes < 4 {
        return Err(FlameError::InvalidInput("nodes"));
    }
    let h = length.value() / (nodes - 1) as f64;
    // Discrete Laplacian with Neumann boundaries: smallest positive eigenvalue of -L.
    // For uniform grid it is 2(1 - cos(pi/(nodes-1))) / h^2.
    let lambda = 2.0 * (1.0 - (PI / (nodes - 1) as f64).cos()) / (h * h);
    Ok(sound_speed.value() * lambda.sqrt() / TAU)
}

/// Rayleigh growth rate for a flame at `x_f` in a closed-closed tube of length `L` with mode
/// number `n`, flame sensitivity `n_tau` and delay `tau`. The sign follows
/// `sin(2 k x_f) sin(omega tau)` with a positive overall factor (the exact convention is
/// documented in the card; `p' = cos(kx) cos(omega t)`, `u' ~ sin(kx) sin(omega t)`).
///
/// Terms: PH-12-027
pub fn rayleigh_growth_rate(
    mode: u32,
    sound_speed: Velocity,
    length: Length,
    flame_position: Length,
    delay: Time,
    sensitivity: f64,
    density: f64,
) -> FlameResult<f64> {
    positive(sound_speed.value(), "sound speed")?;
    positive(length.value(), "length")?;
    positive(flame_position.value(), "flame position")?;
    positive(density, "density")?;
    if mode == 0 {
        return Err(FlameError::InvalidInput("mode"));
    }
    let k = mode as f64 * PI / length.value();
    let omega = k * sound_speed.value();
    Ok(-0.5 * sensitivity / (density * sound_speed.value())
        * (2.0 * k * flame_position.value()).sin()
        * (omega * delay.value()).sin())
}

/// Computes the Rayleigh integral `∮ p' q' dt / period` from explicit time samples of `p'` and
/// `q'` (independent of the closed-form sign rule).
///
/// Terms: PH-12-027
pub fn rayleigh_integral(p: &[f64], q: &[f64], period: f64) -> FlameResult<f64> {
    if p.len() != q.len() || p.len() < 2 || period <= 0.0 {
        return Err(FlameError::InvalidInput("rayleigh samples"));
    }
    let n = p.len();
    let dt = period / n as f64;
    let sum: f64 = p.iter().zip(q).map(|(a, b)| a * b).sum();
    Ok(sum * dt / period)
}

/// First positive zero of `J_1'(x)`, i.e. of `J_2`, for the circumferential (1,1) mode of a
/// circular cylinder. `1.8412`.
///
/// Terms: PH-12-031
pub fn bessel_j1_prime_root() -> FlameResult<f64> {
    fn j0(x: f64) -> f64 {
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1..30 {
            term *= -(x * x) / (4.0 * k as f64 * k as f64);
            sum += term;
        }
        sum
    }
    fn j1(x: f64) -> f64 {
        let mut sum = x / 2.0;
        let mut term = x / 2.0;
        for k in 1..30 {
            term *= -(x * x) / (4.0 * k as f64 * (k + 1) as f64);
            sum += term;
        }
        sum
    }
    let mut x = 1.84_f64;
    for _ in 0..50 {
        let f = j0(x) - j1(x) / x;
        let df = -j1(x) / x - (1.0 - 1.0 / (x * x)) * j1(x);
        let next = x - f / df;
        if (next - x).abs() < 1.0e-14 {
            x = next;
            break;
        }
        x = next;
    }
    Ok(x)
}

/// Circumferential knock frequency `f = p'_{11} c / (2 pi a)` with cylinder radius `a`.
///
/// Terms: PH-12-031
pub fn knock_frequency(sound_speed: Velocity, radius: Length) -> FlameResult<f64> {
    positive(sound_speed.value(), "sound speed")?;
    positive(radius.value(), "radius")?;
    let root = bessel_j1_prime_root()?;
    Ok(root * sound_speed.value() / (TAU * radius.value()))
}

/// Sound speed of an ideal gas `c = sqrt(gamma R T)` with `R = 287.05 J kg^-1 K^-1`.
///
/// Terms: PH-12-031, PH-12-027
pub fn sound_speed(gamma: f64, temperature: Temperature) -> FlameResult<Velocity> {
    positive(gamma, "gamma")?;
    positive(temperature.value(), "temperature")?;
    Ok(Velocity::new(
        (gamma * AIR_GAS_CONSTANT * temperature.value()).sqrt(),
    ))
}

/// Livengood–Wu autoignition integral `I(t) = ∫ dt / tau(T, p, phi)` with a constant delay
/// `tau`, getting the crossing of `I = 1`. The time stepper is RK4 / midpoint with linear
/// interpolation; a constant `tau` gives `t = tau`.
///
/// Terms: PH-12-031
pub fn livengood_wu_constant(tau: Time, dt: Time, max_steps: usize) -> FlameResult<(Time, f64)> {
    positive(tau.value(), "ignition delay")?;
    positive(dt.value(), "time step")?;
    if max_steps == 0 {
        return Err(FlameError::InvalidInput("steps"));
    }
    let mut integral = 0.0_f64;
    for i in 0..max_steps {
        let next = integral + dt.value() / tau.value();
        if next >= 1.0 {
            let frac = (1.0 - integral) * tau.value() / dt.value();
            return Ok((Time::new((i as f64 + frac) * dt.value()), 1.0));
        }
        integral = next;
    }
    Ok((Time::new(max_steps as f64 * dt.value()), integral))
}

/// Pressure waveform of a decaying/growing oscillation: `p'(t) = A exp(rate t) sin(2 pi f t)`.
///
/// Terms: PH-12-027, PH-12-031
pub fn oscillation_waveform(
    frequency: f64,
    rate: f64,
    amplitude: f64,
    duration: f64,
    sample_rate: u32,
) -> FlameResult<Vec<f32>> {
    positive(frequency, "frequency")?;
    positive(sample_rate as f64, "sample rate")?;
    if !amplitude.is_finite() || !rate.is_finite() || !(duration > 0.0) {
        return Err(FlameError::InvalidInput("waveform"));
    }
    let n = (duration * sample_rate as f64).round() as usize;
    let out = (0..n)
        .map(|i| {
            let t = i as f64 / sample_rate as f64;
            (amplitude * (rate * t).exp() * (TAU * frequency * t).sin()) as f32
        })
        .collect();
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-12-028: CO formation and oxidation
// ---------------------------------------------------------------------------

/// Stoichiometric O2 per CH4 (mol O2 per mol CH4).
///
/// Terms: PH-12-028
pub const O2_PER_CH4: f64 = 2.0;

/// Air O2 volume fraction.
///
/// Terms: PH-12-028
pub const AIR_O2: f64 = 0.21;

/// Air N2 volume fraction.
///
/// Terms: PH-12-028
pub const AIR_N2: f64 = 0.79;

/// Simplified equilibrium CO mole fraction of CH4–air after complete H oxidation, for equivalence
/// ratio `phi`. For `phi <= 1` CO = 0; for rich mixtures the oxygen balance gives
/// `y_CO = 4 − 4/phi` (capped at 1), `y_CO2 = 1 − y_CO`.
///
/// Terms: PH-12-028
pub fn co_equilibrium_mole_fraction(phi: f64) -> FlameResult<f64> {
    positive(phi, "equivalence ratio")?;
    if phi <= 1.0 {
        return Ok(0.0);
    }
    let y_co = (4.0 - 4.0 / phi).clamp(0.0, 1.0);
    let y_co2 = 1.0 - y_co;
    let o2_supplied = O2_PER_CH4 / phi;
    let n2 = o2_supplied * AIR_N2 / AIR_O2;
    let total = y_co + y_co2 + 2.0 + n2;
    Ok(y_co / total)
}

/// Carbon atom balance in the simplified products: `y_CO + y_CO2 = 1`.
///
/// Terms: PH-12-028
pub fn co_equilibrium_carbon_partition(phi: f64) -> FlameResult<(f64, f64)> {
    positive(phi, "equivalence ratio")?;
    let y_co = if phi <= 1.0 {
        0.0
    } else {
        (4.0 - 4.0 / phi).clamp(0.0, 1.0)
    };
    Ok((y_co, 1.0 - y_co))
}

/// First-order CO oxidation `d[CO]/dt = -k [CO] [OH]` with constant `[OH]`, integrated by RK4;
/// returns `(time, CO fraction of initial)` samples. The analytic solution is
/// `exp(-k [OH] t)`.
///
/// Terms: PH-12-028
pub fn co_oxidation_integrate(
    k: f64,
    oh: f64,
    dt: Time,
    steps: usize,
) -> FlameResult<Vec<(f64, f64)>> {
    positive(k, "rate constant")?;
    positive(oh, "OH concentration")?;
    positive(dt.value(), "time step")?;
    if steps == 0 || steps > 200_000 {
        return Err(FlameError::InvalidInput("steps"));
    }
    let rate = k * oh;
    let h = dt.value();
    let mut c = 1.0_f64;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, c));
    for i in 1..=steps {
        let k1 = -rate * c;
        let k2 = -rate * (c + 0.5 * h * k1);
        let k3 = -rate * (c + 0.5 * h * k2);
        let k4 = -rate * (c + h * k3);
        c += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * h, c));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-12-029: Zeldovich thermal NO
// ---------------------------------------------------------------------------

/// Zeldovich reaction 1 rate constant `k1 = 1.8e14 exp(-38370/T)`, cm^3 mol^-1 s^-1.
///
/// Terms: PH-12-029
pub fn zeldovich_k1(temperature: Temperature) -> FlameResult<f64> {
    positive(temperature.value(), "temperature")?;
    Ok(1.8e14 * (-38_370.0 / temperature.value()).exp())
}

/// Zeldovich reaction 2 and 3 rate constants, cm^3 mol^-1 s^-1 (representative literature values,
/// unverified).
///
/// Terms: PH-12-029
pub fn zeldovich_k2_k3(temperature: Temperature) -> FlameResult<(f64, f64)> {
    positive(temperature.value(), "temperature")?;
    let t = temperature.value();
    Ok((1.8e10 * (-4680.0 / t).exp(), 7.1e13 * (-450.0 / t).exp()))
}

/// Integrates the three irreversible Zeldovich reactions in mole-fraction form at constant T and
/// fixed `X_O`, `X_OH`, returning `(time, X_NO, X_N)` samples.
///
/// State equations with molar concentration `C` (mol cm^-3):
/// `dN/dt = k1 O N2 − k2 N O2 − k3 N OH`,
/// `dNO/dt = k1 O N2 + k2 N O2 + k3 N OH`,
/// `dN2/dt = −k1 O N2`.
///
/// Terms: PH-12-029
#[allow(clippy::too_many_arguments)]
pub fn zeldovich_integrate(
    temperature: Temperature,
    pressure_pa: f64,
    x_o: f64,
    x_oh: f64,
    dt: Time,
    steps: usize,
) -> FlameResult<Vec<(f64, f64, f64, f64)>> {
    positive(temperature.value(), "temperature")?;
    positive(pressure_pa, "pressure")?;
    if !(x_o.is_finite() && x_o > 0.0) || !(x_oh.is_finite() && x_oh >= 0.0) {
        return Err(FlameError::InvalidInput("radical mole fraction"));
    }
    positive(dt.value(), "time step")?;
    if steps == 0 || steps > 200_000 {
        return Err(FlameError::InvalidInput("steps"));
    }
    let k1 = zeldovich_k1(temperature)?;
    let (k2, k3) = zeldovich_k2_k3(temperature)?;
    // Ideal gas concentration in mol cm^-3: p/(R T) mol m^-3 * 1e-6.
    let c_mol_cm3 = pressure_pa / (8.314_462_618 * temperature.value()) * 1.0e-6;
    let (x_o2, x_n2) = (0.21_f64, 0.78_f64);
    // Rates of mole fraction change are rate_vol / C, with C in mol cm^-3.
    let kk1 = k1 * x_o * c_mol_cm3;
    let kk2 = k2 * x_o2 * c_mol_cm3;
    let kk3 = k3 * x_oh * c_mol_cm3;
    let mut n2 = x_n2;
    let mut no = 0.0_f64;
    let mut n = 0.0_f64;
    let total_n = n2 + no + n;
    let deriv = |n2: f64, no: f64, n: f64| -> (f64, f64, f64) {
        let r1 = kk1 * n2;
        let r2 = kk2 * n;
        let r3 = kk3 * n;
        let dn_n2 = -r1;
        let dn = r1 - r2 - r3;
        let dno = r1 + r2 + r3;
        let (_, _) = (no, n);
        (dn_n2, dno, dn)
    };
    let h = dt.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, no, n, n2));
    for i in 1..=steps {
        let (a1, b1, c1) = deriv(n2, no, n);
        let (a2, b2, c2) = deriv(n2 + 0.5 * h * a1, no + 0.5 * h * b1, n + 0.5 * h * c1);
        let (a3, b3, c3) = deriv(n2 + 0.5 * h * a2, no + 0.5 * h * b2, n + 0.5 * h * c2);
        let (a4, b4, c4) = deriv(n2 + h * a3, no + h * b3, n + h * c3);
        n2 += h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        no += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
        n += h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4);
        out.push((i as f64 * h, no, n, n2));
    }
    let _ = total_n;
    Ok(out)
}

/// Quasi-steady thermal NO mole fraction from `dX_NO/dt = 2 k1 [O][N2]` for constant
/// temperature and residence time.
///
/// Terms: PH-12-029
pub fn zeldovich_quasi_steady(
    temperature: Temperature,
    pressure_pa: f64,
    x_o: f64,
    residence: Time,
) -> FlameResult<f64> {
    positive(temperature.value(), "temperature")?;
    positive(pressure_pa, "pressure")?;
    positive(x_o, "O mole fraction")?;
    positive(residence.value(), "residence time")?;
    let c = pressure_pa / (8.314_462_618 * temperature.value()) * 1.0e-6;
    let k1 = zeldovich_k1(temperature)?;
    let x_n2 = 0.78_f64;
    let rate_vol = 2.0 * k1 * x_o * c * x_n2 * c; // mol cm^-3 s^-1
    let dx_dt = rate_vol / c;
    Ok(dx_dt * residence.value())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_examples_match() {
        let r = turbulent_regime(
            Length::new(0.02),
            Velocity::new(1.0),
            Velocity::new(0.4),
            Length::new(55e-6),
            1.5e-5,
        )
        .unwrap();
        assert!((r.da - 150.0).abs() < 2.0, "{}", r.da);
        assert!((r.ka - 0.25).abs() < 0.01, "{}", r.ka);
        assert_eq!(r.regime, Regime::Flamelet);
        let k1 = zeldovich_k1(Temperature::new(2000.0)).unwrap();
        assert!((k1 / 8.4e5 - 1.0).abs() < 0.01, "{k1}");
        let root = bessel_j1_prime_root().unwrap();
        assert!((root - 1.8412).abs() < 1e-3, "{root}");
    }
}
