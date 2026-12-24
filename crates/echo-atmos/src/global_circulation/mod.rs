//! Global atmospheric circulation and climate feedbacks: jet streams, atmospheric waves,
//! ENSO, aerosol radiative forcing, Hadley circulation, monsoons, Rossby meanders,
//! atmospheric tides and the ice-albedo feedback.
//!
//! Terms: PH-09-008, PH-09-032, PH-09-033, PH-09-037, PH-09-040, PH-09-041,
//! PH-09-042, PH-09-061, PH-09-065

use core::f64::consts::PI;
use std::fmt;

use echo_core::units::{
    Acceleration, Dimensionless, Frequency, Length, Temperature, Time, Velocity,
};

/// Errors of the global-circulation relations.
#[derive(Debug, Clone, PartialEq)]
pub enum CirculError {
    /// A quantity must be positive.
    NonPositive {
        /// Name of the quantity.
        quantity: &'static str,
    },
    /// A value is outside the relation's domain.
    OutOfRange {
        /// Name of the quantity.
        quantity: &'static str,
        /// Explanation.
        detail: &'static str,
    },
}

impl fmt::Display for CirculError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositive { quantity } => write!(f, "{quantity} must be positive"),
            Self::OutOfRange { quantity, detail } => {
                write!(f, "{quantity} is out of range: {detail}")
            }
        }
    }
}

impl std::error::Error for CirculError {}

fn positive(x: f64, quantity: &'static str) -> Result<f64, CirculError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(CirculError::NonPositive { quantity })
    }
}

fn finite(x: f64, quantity: &'static str) -> Result<f64, CirculError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(CirculError::OutOfRange {
            quantity,
            detail: "must be finite",
        })
    }
}

/// Coriolis parameter `f = 2 Omega sin(latitude)`.
///
/// Terms: PH-09-008, PH-09-041, PH-09-042, PH-09-061
pub fn coriolis(angular_velocity: Frequency, latitude: Dimensionless) -> Frequency {
    Frequency::new(2.0 * angular_velocity.value() * latitude.value().sin())
}

/// Thermal-wind vertical shear `du_g/dz = -(g / (f T)) dT/dy`.
///
/// Terms: PH-09-008, PH-09-041
pub fn thermal_wind_shear(
    gravity: Acceleration,
    coriolis: Frequency,
    temperature: Temperature,
    dtemp_dy: f64,
) -> Result<Frequency, CirculError> {
    let g = positive(gravity.value(), "gravity")?;
    let f = coriolis.value();
    if f == 0.0 || !f.is_finite() {
        return Err(CirculError::OutOfRange {
            quantity: "coriolis",
            detail: "thermal wind is undefined at f = 0",
        });
    }
    let t = positive(temperature.value(), "temperature")?;
    let grad = finite(dtemp_dy, "dtemp_dy")?;
    Ok(Frequency::new(-g * grad / (f * t)))
}

/// Planetary-wave parameter `beta = 2 Omega cos(latitude) / radius` (m^-1 s^-1).
///
/// Terms: PH-09-032, PH-09-042
pub fn beta_parameter(
    angular_velocity: Frequency,
    radius: Length,
    latitude: Dimensionless,
) -> Result<f64, CirculError> {
    let a = positive(radius.value(), "radius")?;
    let omega = angular_velocity.value();
    if !omega.is_finite() {
        return Err(CirculError::OutOfRange {
            quantity: "angular_velocity",
            detail: "must be finite",
        });
    }
    Ok(2.0 * omega * latitude.value().cos() / a)
}

/// Rossby-wave angular frequency `omega = -beta k / (k^2 + l^2 + L_R^-2)`.
///
/// `k` and `l` are zonal and meridional wavenumbers in m^-1; `deformation_radius` is
/// the external Rossby radius in metres (or infinity).
///
/// Terms: PH-09-032, PH-09-042
pub fn rossby_omega(
    beta: f64,
    k: f64,
    l: f64,
    deformation_radius: f64,
) -> Result<f64, CirculError> {
    let b = finite(beta, "beta")?;
    let k = finite(k, "k")?;
    let l = finite(l, "l")?;
    let mut denom = k * k + l * l;
    if deformation_radius.is_finite() {
        let lr = positive(deformation_radius, "deformation_radius")?;
        denom += 1.0 / (lr * lr);
    }
    if denom <= 0.0 {
        return Err(CirculError::OutOfRange {
            quantity: "wavenumber",
            detail: "k^2 + l^2 + L_R^-2 must be positive",
        });
    }
    Ok(-b * k / denom)
}

/// Rossby-wave zonal phase speed `c = omega / k = -beta / (k^2 + l^2 + L_R^-2)`.
///
/// Terms: PH-09-032, PH-09-042
pub fn rossby_phase_speed(
    beta: f64,
    k: f64,
    l: f64,
    deformation_radius: f64,
) -> Result<f64, CirculError> {
    if k == 0.0 || !k.is_finite() {
        return Err(CirculError::OutOfRange {
            quantity: "k",
            detail: "phase speed needs k != 0",
        });
    }
    let omega = rossby_omega(beta, k, l, deformation_radius)?;
    Ok(omega / k)
}

/// Rossby-wave zonal group velocity `d omega / d k = beta (k^2 - l^2 - L_R^-2) / D^2`.
///
/// Terms: PH-09-032
pub fn rossby_group_velocity(
    beta: f64,
    k: f64,
    l: f64,
    deformation_radius: f64,
) -> Result<f64, CirculError> {
    let b = finite(beta, "beta")?;
    let mut denom = k * k + l * l;
    if deformation_radius.is_finite() {
        let lr = positive(deformation_radius, "deformation_radius")?;
        denom += 1.0 / (lr * lr);
    }
    if denom <= 0.0 {
        return Err(CirculError::OutOfRange {
            quantity: "wavenumber",
            detail: "denominator must be positive",
        });
    }
    Ok(b * (k * k
        - l * l
        - if deformation_radius.is_finite() {
            1.0 / (deformation_radius * deformation_radius)
        } else {
            0.0
        })
        / (denom * denom))
}

/// Stationary Rossby wavenumber `K = k^2 + l^2 = beta / U` for a westerly mean flow
/// `U > 0`. Returns `(k, l)` with `l = 0`.
///
/// Terms: PH-09-032, PH-09-042
pub fn stationary_wavenumber(beta: f64, mean_flow: f64) -> Result<(f64, f64), CirculError> {
    let b = finite(beta, "beta")?;
    let u = finite(mean_flow, "mean_flow")?;
    if u <= 0.0 || b <= 0.0 {
        return Err(CirculError::OutOfRange {
            quantity: "mean_flow or beta",
            detail: "stationary Rossby waves need westerly U > 0 and beta > 0",
        });
    }
    Ok(((b / u).sqrt(), 0.0))
}

/// Internal gravity-wave frequency `omega = N k_h / sqrt(k_h^2 + m^2)`, always `<= N`.
///
/// Terms: PH-09-032
pub fn gravity_wave_omega(
    buoyancy_frequency: Frequency,
    kh: f64,
    m: f64,
) -> Result<f64, CirculError> {
    let n = positive(buoyancy_frequency.value(), "buoyancy_frequency")?;
    if kh < 0.0 || m < 0.0 || !kh.is_finite() || !m.is_finite() {
        return Err(CirculError::OutOfRange {
            quantity: "wavenumber",
            detail: "must be finite and non-negative",
        });
    }
    let denom = (kh * kh + m * m).sqrt();
    if denom == 0.0 {
        return Ok(0.0);
    }
    Ok(n * kh / denom)
}

/// State of the recharge-oscillator ENSO model: eastern Pacific SST anomaly `T` (K) and
/// thermocline depth anomaly `h` (m).
///
/// Terms: PH-09-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnsoState {
    /// SST anomaly `T`.
    pub temperature: f64,
    /// Thermocline depth anomaly `h`.
    pub depth: f64,
}

/// Coefficients of the recharge oscillator `dT/dt = alpha T + beta h - gamma T^3`,
/// `dh/dt = -rho T - r h`. Units: alpha, r in s^-1; beta in K m^-1 s^-1; gamma in
/// K^-2 s^-1; rho in m s^-1 K^-1.
///
/// Terms: PH-09-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnsoRates {
    /// Linear growth coefficient `alpha` (s^-1).
    pub alpha: Frequency,
    /// Thermocline coupling `beta` (K m^-1 s^-1).
    pub beta: f64,
    /// Cubic damping `gamma` (K^-2 s^-1).
    pub gamma: f64,
    /// Sverdrup coupling `rho` (m s^-1 K^-1).
    pub rho: f64,
    /// Thermocline damping `r` (s^-1).
    pub r: Frequency,
}

impl EnsoRates {
    /// Seasonal coupling scale applied multiplicatively to `beta` and `rho`. At scale 0
    /// the ocean-atmosphere coupling vanishes and the linear mode decays.
    ///
    /// Terms: PH-09-033
    #[must_use]
    pub fn with_coupling_scale(self, scale: f64) -> Self {
        Self {
            beta: self.beta * scale,
            rho: self.rho * scale,
            ..self
        }
    }
}

/// Time derivative of the recharge oscillator.
///
/// Terms: PH-09-033
#[must_use]
pub fn enso_derivative(state: EnsoState, rates: &EnsoRates) -> (f64, f64) {
    let t = state.temperature;
    let h = state.depth;
    let dt = rates.alpha.value() * t + rates.beta * h - rates.gamma * t * t * t;
    let dh = -rates.rho * t - rates.r.value() * h;
    (dt, dh)
}

/// One RK4 step of the recharge oscillator.
///
/// Terms: PH-09-033
pub fn enso_step(state: EnsoState, rates: &EnsoRates, dt: f64) -> Result<EnsoState, CirculError> {
    let h = positive(dt, "dt")?;
    let (k1t, k1h) = enso_derivative(state, rates);
    let s2 = EnsoState {
        temperature: state.temperature + 0.5 * h * k1t,
        depth: state.depth + 0.5 * h * k1h,
    };
    let (k2t, k2h) = enso_derivative(s2, rates);
    let s3 = EnsoState {
        temperature: state.temperature + 0.5 * h * k2t,
        depth: state.depth + 0.5 * h * k2h,
    };
    let (k3t, k3h) = enso_derivative(s3, rates);
    let s4 = EnsoState {
        temperature: state.temperature + h * k3t,
        depth: state.depth + h * k3h,
    };
    let (k4t, k4h) = enso_derivative(s4, rates);
    let temperature = state.temperature + h / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
    let depth = state.depth + h / 6.0 * (k1h + 2.0 * k2h + 2.0 * k3h + k4h);
    if !temperature.is_finite() || !depth.is_finite() {
        return Err(CirculError::OutOfRange {
            quantity: "ENSO state",
            detail: "integration became non-finite",
        });
    }
    Ok(EnsoState { temperature, depth })
}

// ---------------------------------------------------------------------------
// Aerosol direct effect (two-stream)
// ---------------------------------------------------------------------------

/// Diffuse two-stream optical properties of a homogeneous aerosol or cloud layer.
///
/// Terms: PH-09-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoStreamLayer {
    /// Hemispheric reflectance of the layer over a black surface.
    pub reflectance: f64,
    /// Hemispheric transmittance of the layer.
    pub transmittance: f64,
}

/// Two-stream layer for optical depth `tau`, asymmetry `g` and single-scattering albedo
/// `omega0`. The backscatter fraction is `b = (1 - g) / 2`, as in the card formula
/// `A(tau) = (1 - g) tau / (2 + (1 - g) tau)` for `omega0 = 1` over a black surface.
///
/// Terms: PH-09-037
pub fn two_stream_layer(
    tau: f64,
    asymmetry: f64,
    single_scattering_albedo: f64,
) -> Result<TwoStreamLayer, CirculError> {
    let tau = positive(tau, "tau")?;
    let g = finite(asymmetry, "asymmetry")?;
    if g.abs() > 1.0 {
        return Err(CirculError::OutOfRange {
            quantity: "asymmetry",
            detail: "g must be in [-1, 1]",
        });
    }
    let w = finite(single_scattering_albedo, "single_scattering_albedo")?;
    if w < 0.0 || w > 1.0 {
        return Err(CirculError::OutOfRange {
            quantity: "single_scattering_albedo",
            detail: "must be in [0, 1]",
        });
    }
    let beta = 0.5 * (1.0 - g);
    let g1 = 1.0 - w * (1.0 - beta);
    let g2 = w * beta;
    let k2 = (g1 * g1 - g2 * g2).max(0.0);
    let k = k2.sqrt();
    let (c, s) = if k < 1.0e-12 {
        (1.0, tau)
    } else {
        let kt = k * tau;
        (kt.cosh(), kt.sinh() / k)
    };
    let phi22 = c + s * g1;
    let reflectance = (s * g2) / phi22;
    let transmittance = 1.0 / phi22;
    Ok(TwoStreamLayer {
        reflectance,
        transmittance,
    })
}

/// Planetary albedo of a two-stream layer over a surface of albedo `surface_albedo`,
/// including multiple reflections `R = R_a + T_a^2 A_s / (1 - R_a A_s)`.
///
/// Terms: PH-09-037
pub fn planetary_albedo(layer: &TwoStreamLayer, surface_albedo: f64) -> Result<f64, CirculError> {
    if !(0.0..=1.0).contains(&surface_albedo) {
        return Err(CirculError::OutOfRange {
            quantity: "surface_albedo",
            detail: "must be in [0, 1]",
        });
    }
    let denom = 1.0 - layer.reflectance * surface_albedo;
    if denom <= 0.0 {
        return Err(CirculError::OutOfRange {
            quantity: "surface_albedo",
            detail: "denominator must be positive",
        });
    }
    Ok(layer.reflectance + layer.transmittance * layer.transmittance * surface_albedo / denom)
}

/// Top-of-atmosphere direct radiative forcing `Delta F = -F0 (R_plan - A_s)` in W m^-2;
/// positive means heating.
///
/// Terms: PH-09-037
pub fn aerosol_direct_forcing(
    insolation: f64,
    layer: &TwoStreamLayer,
    surface_albedo: f64,
) -> Result<f64, CirculError> {
    let f0 = positive(insolation, "insolation")?;
    let r_plan = planetary_albedo(layer, surface_albedo)?;
    Ok(-f0 * (r_plan - surface_albedo))
}

/// Twomey cloud optical depth at fixed liquid water path, `tau_c = tau_ref *
/// (N_d / N_ref)^(1/3)`; pass the ratio `nd_ratio = N_d / N_ref`.
///
/// Terms: PH-09-037
pub fn twomey_optical_depth(tau_reference: f64, nd_ratio: f64) -> Result<f64, CirculError> {
    let tau = positive(tau_reference, "tau_reference")?;
    let r = positive(nd_ratio, "nd_ratio")?;
    Ok(tau * r.cbrt())
}

// ---------------------------------------------------------------------------
// Hadley circulation
// ---------------------------------------------------------------------------

/// Angular-momentum-conserving zonal wind `u = Omega a sin^2(phi) / cos(phi)`.
///
/// Terms: PH-09-040
pub fn hadley_angular_momentum_wind(
    angular_velocity: Frequency,
    radius: Length,
    latitude: Dimensionless,
) -> Result<Velocity, CirculError> {
    let omega = positive(angular_velocity.value().abs(), "angular_velocity")?;
    let a = positive(radius.value(), "radius")?;
    let c = latitude.value().cos();
    if c.abs() < 1.0e-6 {
        return Err(CirculError::OutOfRange {
            quantity: "latitude",
            detail: "angular-momentum wind diverges at the pole",
        });
    }
    let s = latitude.value().sin();
    Ok(Velocity::new(omega * a * s * s / c))
}

/// Mass streamfunction of a single Hadley cell (diagnostic):
/// `psi = psi0 sin(pi phi / phi_cell) sin(pi z / H)` for `0 <= phi <= phi_cell`.
///
/// Terms: PH-09-040
#[must_use]
pub fn hadley_streamfunction(
    latitude: f64,
    height: f64,
    psi0: f64,
    cell_width: f64,
    height_scale: f64,
) -> f64 {
    if latitude < 0.0 || latitude > cell_width || height < 0.0 || height > height_scale {
        return 0.0;
    }
    psi0 * (PI * latitude / cell_width).sin() * (PI * height / height_scale).sin()
}

// ---------------------------------------------------------------------------
// Monsoon
// ---------------------------------------------------------------------------

/// Seasonal land-sea heating contrast (arbitrary units, positive in northern summer).
/// `day` is the day of year; `axial_tilt` in radians (zero tilt gives no seasons);
/// `hemisphere` is `+1` north, `-1` south.
///
/// Terms: PH-09-041
pub fn monsoon_seasonal_contrast(
    heating_scale: f64,
    axial_tilt: Dimensionless,
    day: f64,
    hemisphere_sign: f64,
) -> f64 {
    heating_scale
        * axial_tilt.value().sin()
        * (2.0 * PI * (day - 80.0) / 365.25).sin()
        * hemisphere_sign
}

/// Low-level monsoon wind from the thermal-wind relation with the seasonal contrast
/// multiplying the horizontal temperature gradient.
///
/// Terms: PH-09-041
#[allow(clippy::too_many_arguments)]
pub fn monsoon_wind(
    gravity: Acceleration,
    coriolis: Frequency,
    mean_temperature: Temperature,
    base_gradient: f64,
    contrast: f64,
    depth: Length,
) -> Result<Velocity, CirculError> {
    let shear = thermal_wind_shear(
        gravity,
        Frequency::new(coriolis.value().abs()),
        mean_temperature,
        base_gradient * contrast,
    )?;
    Ok(Velocity::new(shear.value() * depth.value()))
}

// ---------------------------------------------------------------------------
// Atmospheric tides
// ---------------------------------------------------------------------------

/// Tidal frequency `sigma = 2 pi / period`.
///
/// Terms: PH-09-061
pub fn tidal_frequency(period: Time) -> Result<Frequency, CirculError> {
    let t = positive(period.value(), "period")?;
    Ok(Frequency::new(2.0 * PI / t))
}

/// Critical latitude from `sin(phi_c) = sigma / (2 Omega)`. Returns `None` when
/// `sigma / (2 Omega) > 1` (no critical latitude).
///
/// Terms: PH-09-061
pub fn tidal_critical_latitude(
    period: Time,
    angular_velocity: Frequency,
) -> Result<Option<Dimensionless>, CirculError> {
    let sigma = tidal_frequency(period)?.value();
    let omega = positive(angular_velocity.value().abs(), "angular_velocity")?;
    let s = sigma / (2.0 * omega);
    if s.abs() > 1.0 {
        return Ok(None);
    }
    Ok(Some(Dimensionless::new(s.asin())))
}

/// Forced tidal pressure amplitude at latitude `phi` for frequency `sigma` (rad s^-1),
/// with resonant response `1 / sqrt((f^2 - sigma^2)^2 + (damping sigma)^2)`. `forcing`
/// carries the heating amplitude; the result has the same units as `forcing` times
/// seconds squared.
///
/// Terms: PH-09-061
pub fn tidal_response(
    latitude: Dimensionless,
    sigma: Frequency,
    angular_velocity: Frequency,
    forcing: f64,
    damping: Frequency,
) -> Result<f64, CirculError> {
    let s = positive(sigma.value(), "sigma")?;
    let r = positive(damping.value(), "damping")?;
    let f = coriolis(angular_velocity, latitude).value();
    let denom = ((f * f - s * s).powi(2) + (r * s).powi(2)).sqrt();
    if denom == 0.0 {
        return Err(CirculError::OutOfRange {
            quantity: "tidal_response",
            detail: "zero denominator",
        });
    }
    Ok(forcing / denom)
}

// ---------------------------------------------------------------------------
// Ice-albedo feedback
// ---------------------------------------------------------------------------

/// Surface albedo `alpha(T)` as a smooth sigmoid between the ocean and snow albedos.
///
/// The transition width is `(alpha_snow - alpha_ocean) / (2 slope feedback_scale)`, so
/// the maximum `|d alpha / dT|` is `slope * feedback_scale` and the albedo stays in
/// `[alpha_ocean, alpha_snow]`. At `feedback_scale = 0` the albedo is the constant
/// midpoint (no feedback).
///
/// Terms: PH-09-065
#[allow(clippy::too_many_arguments)]
pub fn ice_albedo(
    temperature: Temperature,
    alpha_ocean: f64,
    alpha_snow: f64,
    slope: f64,
    transition_temperature: Temperature,
    feedback_scale: f64,
) -> f64 {
    let delta = alpha_snow - alpha_ocean;
    if feedback_scale <= 0.0 || delta == 0.0 {
        return alpha_ocean + 0.5 * delta;
    }
    let width = delta.abs() / (2.0 * slope * feedback_scale);
    let x = (temperature.value() - transition_temperature.value()) / width;
    alpha_ocean + delta * 0.5 * (1.0 - x.tanh())
}

/// Derivative `d alpha / dT` (K^-1) of [`ice_albedo`].
///
/// Terms: PH-09-065
#[allow(clippy::too_many_arguments)]
pub fn ice_albedo_derivative(
    temperature: Temperature,
    alpha_ocean: f64,
    alpha_snow: f64,
    slope: f64,
    transition_temperature: Temperature,
    feedback_scale: f64,
) -> f64 {
    let delta = alpha_snow - alpha_ocean;
    if feedback_scale <= 0.0 || delta == 0.0 {
        return 0.0;
    }
    let width = delta.abs() / (2.0 * slope * feedback_scale);
    let x = (temperature.value() - transition_temperature.value()) / width;
    let ch = x.cosh();
    -(delta / width) * 0.5 / (ch * ch)
}

/// Equilibrium radiative balance `F(T) = Q (1 - alpha(T)) - A - B (T - 273.15)` in
/// W m^-2. `T` is in kelvin; `A` in W m^-2 and `B` in W m^-2 K^-1.
///
/// Terms: PH-09-065
#[allow(clippy::too_many_arguments)]
pub fn ice_energy_imbalance(
    temperature_k: f64,
    insolation_q: f64,
    olr_a: f64,
    olr_b: f64,
    alpha_ocean: f64,
    alpha_snow: f64,
    slope: f64,
    transition_temperature: f64,
    feedback_scale: f64,
) -> f64 {
    let albedo = ice_albedo(
        Temperature::new(temperature_k),
        alpha_ocean,
        alpha_snow,
        slope,
        Temperature::new(transition_temperature),
        feedback_scale,
    );
    insolation_q * (1.0 - albedo) - olr_a - olr_b * (temperature_k - 273.15)
}

/// Sensitivity `dT/dQ` at an equilibrium temperature (K (W m^-2)^-1):
/// `(1 - alpha) / (B + Q d alpha / dT)`.
///
/// Terms: PH-09-065
#[allow(clippy::too_many_arguments)]
pub fn ice_albedo_sensitivity(
    temperature_k: f64,
    insolation_q: f64,
    olr_b: f64,
    alpha_ocean: f64,
    alpha_snow: f64,
    slope: f64,
    transition_temperature: f64,
    feedback_scale: f64,
) -> Result<f64, CirculError> {
    let t = Temperature::new(temperature_k);
    let alpha = ice_albedo(
        t,
        alpha_ocean,
        alpha_snow,
        slope,
        Temperature::new(transition_temperature),
        feedback_scale,
    );
    let dalpha = ice_albedo_derivative(
        t,
        alpha_ocean,
        alpha_snow,
        slope,
        Temperature::new(transition_temperature),
        feedback_scale,
    );
    let denom = olr_b + insolation_q * dalpha;
    if denom <= 0.0 {
        return Err(CirculError::OutOfRange {
            quantity: "sensitivity denominator",
            detail: "feedback exceeds the radiative damping (unstable)",
        });
    }
    Ok((1.0 - alpha) / denom)
}

/// All equilibrium temperatures (K) in `[low, high]` found by scanning and bisection.
///
/// Terms: PH-09-065
#[allow(clippy::too_many_arguments)]
pub fn ice_equilibria(
    low: f64,
    high: f64,
    insolation_q: f64,
    olr_a: f64,
    olr_b: f64,
    alpha_ocean: f64,
    alpha_snow: f64,
    slope: f64,
    transition_temperature: f64,
    feedback_scale: f64,
) -> Vec<f64> {
    let f = |t: f64| {
        ice_energy_imbalance(
            t,
            insolation_q,
            olr_a,
            olr_b,
            alpha_ocean,
            alpha_snow,
            slope,
            transition_temperature,
            feedback_scale,
        )
    };
    let n = 1600;
    let step = (high - low) / n as f64;
    let mut roots = Vec::new();
    let mut prev_t = low;
    let mut prev_f = f(prev_t);
    for i in 1..=n {
        let t = low + step * i as f64;
        let ft = f(t);
        if prev_f == 0.0 {
            roots.push(prev_t);
        } else if prev_f * ft < 0.0 {
            let (mut a, mut b) = (prev_t, t);
            let (mut fa, _) = (prev_f, ft);
            for _ in 0..80 {
                let m = 0.5 * (a + b);
                let fm = f(m);
                if fa * fm <= 0.0 {
                    b = m;
                } else {
                    a = m;
                    fa = fm;
                }
            }
            roots.push(0.5 * (a + b));
        }
        prev_t = t;
        prev_f = ft;
    }
    roots
}
