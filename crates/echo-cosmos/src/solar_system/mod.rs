//! Solar-system environment models (T-0399): magnetosphere and storms, radiation
//! belts, meteor entry and heating, crater scaling, Yarkovsky drift, zodiacal
//! light, Jeans escape, planetesimal accretion and microgravity mechanics.
//!
//! Terms: PH-18-027, PH-18-029, PH-18-030, PH-18-031, PH-18-032, PH-18-033,
//! PH-18-038, PH-18-041, PH-18-042, PH-18-043, PH-18-055

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)] // grid kernels with many physical inputs

use core::f64::consts::PI;
use std::fmt;

use echo_core::units::{
    Acceleration, Density, Frequency, Length, Mass, Power, Temperature, Time, Velocity,
};

/// Errors of the solar-system models.
#[derive(Debug, Clone, PartialEq)]
pub enum SolarError {
    /// Out of domain.
    OutOfRange(&'static str, f64),
}

impl fmt::Display for SolarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange(what, value) => write!(f, "{what} out of range: {value}"),
        }
    }
}

impl std::error::Error for SolarError {}

fn positive(what: &'static str, value: f64) -> Result<f64, SolarError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(SolarError::OutOfRange(what, value))
    }
}

/// Earth mean radius in m (IUGG mean radius, card value, unverified).
pub const EARTH_RADIUS_M: f64 = 6.371e6;
/// Earth surface equatorial dipole field in T (IGRF, card value, unverified).
pub const EARTH_DIPOLE_T: f64 = 3.1e-5;
/// Earth GM in m³ s⁻² (EGM2008 / IERS 2010, card value, unverified).
pub const EARTH_GM: f64 = 3.986_004_418e14;
/// Solar GM in m³ s⁻² (IAU 2015 nominal).
pub const SUN_GM: f64 = 1.327_124_4e20;
/// Astronomical unit in m (IAU 2012 B2).
pub const AU_M: f64 = 149_597_870_700.0;
/// Solar constant at 1 AU in W m⁻² (IAU nominal derivation, card 1361.2).
pub const SOLAR_CONSTANT: f64 = 1361.2;
/// Standard gravity in m s⁻² (CGPM 1901).
pub const G0: f64 = 9.80665;
/// Hydrogen atom mass in kg (CODATA 2022, card value).
pub const H_ATOM_KG: f64 = 1.673_557_5e-27;

// ---------------------------------------------------------------------------
// PH-18-027 magnetopause, PH-18-029 storm Dst
// ---------------------------------------------------------------------------

/// Equatorial dipole field `B(r) = B_E (R_E / r)^3`.
///
/// Terms: PH-18-027
pub fn dipole_equator_field(b0: f64, r_e: f64, r: f64) -> Result<f64, SolarError> {
    positive("r", r)?;
    positive("R_E", r_e)?;
    Ok(b0 * (r_e / r).powi(3))
}

/// Magnetopause standoff distance from Chapman-Ferraro pressure balance
/// `r_mp = R_E [2 B_E^2 / (mu_0 rho v^2)]^(1/6)`.
///
/// Terms: PH-18-027
pub fn magnetopause_standoff(
    r_e: f64,
    b_equator: f64,
    rho_sw: f64,
    v_sw: f64,
    mu_0: f64,
) -> Result<Length, SolarError> {
    positive("r_e", r_e)?;
    positive("B_E", b_equator)?;
    positive("rho_sw", rho_sw)?;
    positive("v_sw", v_sw)?;
    let ratio = 2.0 * b_equator * b_equator / (mu_0 * rho_sw * v_sw * v_sw);
    Ok(Length::new(r_e * ratio.powf(1.0 / 6.0)))
}

/// Dst source term `Q = -4.4 (VBs - 0.49)` nT/h for `VBs > 0.49 mV/m`, else 0.
///
/// Terms: PH-18-029
pub fn dst_source_nt_per_h(vbs_mv_m: f64, coupling_scale: f64) -> f64 {
    if vbs_mv_m <= 0.49 {
        0.0
    } else {
        coupling_scale * -4.4 * (vbs_mv_m - 0.49)
    }
}

/// Analytic solution of `dDst*/dt = Q - Dst*/tau` for constant Q (nT).
///
/// Terms: PH-18-029
pub fn dst_analytic(
    t_h: f64,
    dst0_nt: f64,
    q_nt_per_h: f64,
    tau_h: f64,
) -> Result<f64, SolarError> {
    if t_h < 0.0 || !t_h.is_finite() {
        return Err(SolarError::OutOfRange("time", t_h));
    }
    positive("tau", tau_h)?;
    let steady = q_nt_per_h * tau_h;
    Ok(steady + (dst0_nt - steady) * (-t_h / tau_h).exp())
}

/// ODE right-hand side of the Dst model (nT/h).
///
/// Terms: PH-18-029
pub fn dst_rhs(dst_nt: f64, q_nt_per_h: f64, tau_h: f64) -> Result<f64, SolarError> {
    positive("tau", tau_h)?;
    Ok(q_nt_per_h - dst_nt / tau_h)
}

// ---------------------------------------------------------------------------
// PH-18-030 radiation belts
// ---------------------------------------------------------------------------

/// Dipole field magnitude `B = (B0/L^3) sqrt(1 + 3 sin^2 lambda) / cos^6 lambda`.
///
/// Terms: PH-18-030
pub fn dipole_field_magnitude(b0: f64, l_shell: f64, lambda_rad: f64) -> Result<f64, SolarError> {
    positive("B0", b0)?;
    positive("L", l_shell)?;
    let cl = lambda_rad.cos();
    if cl.abs() < 1e-6 {
        return Err(SolarError::OutOfRange("magnetic latitude", lambda_rad));
    }
    Ok(b0 / l_shell.powi(3) * (1.0 + 3.0 * lambda_rad.sin().powi(2)).sqrt() / cl.powi(6))
}

/// Relativistic gyroradius `r = p / (q B)` with momentum `p` (kg m s^-1).
///
/// Terms: PH-18-030
pub fn gyroradius(momentum: f64, charge: f64, b: f64) -> Result<Length, SolarError> {
    positive("momentum", momentum)?;
    positive("charge", charge)?;
    positive("B", b)?;
    Ok(Length::new(momentum / (charge * b)))
}

/// Mirror condition `sin^2(alpha_eq) = B_eq / B_m` for a trapped particle.
///
/// Terms: PH-18-030
pub fn mirror_pitch_sin2(b_eq: f64, b_mirror: f64) -> Result<f64, SolarError> {
    positive("B_eq", b_eq)?;
    positive("B_mirror", b_mirror)?;
    if b_mirror < b_eq {
        return Err(SolarError::OutOfRange("B_mirror / B_eq", b_mirror / b_eq));
    }
    Ok(b_eq / b_mirror)
}

// ---------------------------------------------------------------------------
// PH-18-031 meteor ablation, PH-18-032 entry heating
// ---------------------------------------------------------------------------

/// Exponential atmosphere density `rho0 exp(-h/H)` (kg m^-3).
///
/// Terms: PH-18-031, PH-18-032
pub fn atmosphere_density(rho0: f64, h: f64, scale_height: f64) -> Result<f64, SolarError> {
    positive("rho0", rho0)?;
    positive("scale height", scale_height)?;
    Ok(rho0 * (-h / scale_height).exp())
}

/// Meteor deceleration `dv/dt = -C_D A rho v^2 / (2 m)` (m s^-2).
///
/// Terms: PH-18-031
pub fn meteor_deceleration(
    mass: f64,
    speed: f64,
    rho: f64,
    area: f64,
    c_d: f64,
) -> Result<f64, SolarError> {
    positive("mass", mass)?;
    positive("speed", speed)?;
    Ok(-0.5 * c_d * area * rho * speed * speed / mass)
}

/// Meteor mass-loss rate `dm/dt = -(Lambda/(2 xi)) A rho v^3` (kg s^-1).
///
/// Terms: PH-18-031
pub fn meteor_ablation_rate(
    speed: f64,
    rho: f64,
    area: f64,
    lambda: f64,
    xi: f64,
) -> Result<f64, SolarError> {
    positive("xi", xi)?;
    Ok(-(lambda / (2.0 * xi)) * area * rho * speed.powi(3))
}

/// Meteor luminous power `I = -tau d(1/2 m v^2)/dt` (W).
///
/// Terms: PH-18-031
pub fn meteor_luminosity(
    mass: f64,
    speed: f64,
    rho: f64,
    area: f64,
    c_d: f64,
    lambda: f64,
    xi: f64,
    tau: f64,
) -> Result<Power, SolarError> {
    positive("mass", mass)?;
    positive("speed", speed)?;
    positive("xi", xi)?;
    let drag_power = 0.5 * c_d * area * rho * speed.powi(3);
    let ablation_mass_rate = -(lambda / (2.0 * xi)) * area * rho * speed.powi(3);
    // dK/dt = m v dv/dt + 0.5 v^2 dm/dt (negative); light = -tau dK/dt.
    let dk_dt = -drag_power + 0.5 * speed * speed * ablation_mass_rate;
    Ok(Power::new(-tau * dk_dt))
}

/// Sutton-Graves stagnation-point convective heat flux
/// `q = k sqrt(rho / R_N) V^3` (W m^-2).
///
/// Terms: PH-18-032
pub fn sutton_graves(rho: f64, nose_radius: f64, speed: f64, k_sg: f64) -> Result<f64, SolarError> {
    positive("rho", rho)?;
    positive("nose radius", nose_radius)?;
    positive("speed", speed)?;
    Ok(k_sg * (rho / nose_radius).sqrt() * speed.powi(3))
}

/// Ideal-gas stagnation temperature `T0 = T_inf + V^2 / (2 c_p)` (K).
///
/// Terms: PH-18-032
pub fn stagnation_temperature(t_inf: f64, speed: f64, cp: f64) -> Result<Temperature, SolarError> {
    positive("cp", cp)?;
    Ok(Temperature::new(t_inf + speed * speed / (2.0 * cp)))
}

// ---------------------------------------------------------------------------
// PH-18-033 impact crater
// ---------------------------------------------------------------------------

/// Impact kinetic energy `E = 1/2 (rho pi D^3 / 6) U^2` (J).
///
/// Terms: PH-18-033
pub fn impact_energy(diameter: f64, density: f64, speed: f64) -> Result<f64, SolarError> {
    positive("diameter", diameter)?;
    positive("density", density)?;
    positive("speed", speed)?;
    let mass = density * PI / 6.0 * diameter.powi(3);
    Ok(0.5 * mass * speed * speed)
}

/// Gravity-regime pi-scaling transient crater diameter (m):
/// `D_tc = K D_p (rho_p/rho_t)^(1/3) (g D_p / U^2)^(-0.22)`.
///
/// The exponent and K are empirical card values still marked "要確認".
/// Terms: PH-18-033
pub fn transient_crater_diameter(
    projectile_diameter: f64,
    projectile_density: f64,
    target_density: f64,
    speed: f64,
    gravity: f64,
    k_g: f64,
) -> Result<f64, SolarError> {
    positive("projectile diameter", projectile_diameter)?;
    positive("projectile density", projectile_density)?;
    positive("target density", target_density)?;
    positive("speed", speed)?;
    positive("gravity", gravity)?;
    let pi2 = gravity * projectile_diameter / (speed * speed);
    Ok(k_g * projectile_diameter * (projectile_density / target_density).cbrt() * pi2.powf(-0.22))
}

/// Simple crater depth-to-diameter ratio 1/5 (card PH-18-033 T0).
pub const SIMPLE_CRATER_DEPTH_RATIO: f64 = 0.2;

// ---------------------------------------------------------------------------
// PH-18-038 Yarkovsky
// ---------------------------------------------------------------------------

/// Solar flux at heliocentric distance r (W m^-2).
///
/// Terms: PH-18-038
pub fn solar_flux(luminosity: f64, r: f64) -> Result<f64, SolarError> {
    positive("luminosity", luminosity)?;
    positive("distance", r)?;
    Ok(luminosity / (4.0 * PI * r * r))
}

/// Radiation recoil parameter `Phi = 3 F / (4 c rho R)` (m s^-2).
///
/// Terms: PH-18-038
pub fn yarkovsky_phi(flux: f64, c: f64, density: f64, radius: f64) -> Result<f64, SolarError> {
    positive("density", density)?;
    positive("radius", radius)?;
    positive("c", c)?;
    Ok(3.0 * flux / (4.0 * c * density * radius))
}

/// Thermal parameter `Theta = Gamma sqrt(omega) / (eps sigma T*^3)`.
///
/// Terms: PH-18-038
pub fn yarkovsky_theta(
    thermal_inertia: f64,
    angular_speed: f64,
    emissivity: f64,
    sigma_sb: f64,
    t_star: f64,
) -> Result<f64, SolarError> {
    positive("angular speed", angular_speed)?;
    positive("emissivity", emissivity)?;
    positive("T*", t_star)?;
    Ok(thermal_inertia * angular_speed.sqrt() / (emissivity * sigma_sb * t_star.powi(3)))
}

/// Thermal factor `W(Theta) = (Theta/2)/(1 + Theta + Theta^2/2)`.
///
/// Terms: PH-18-038
pub fn yarkovsky_w(theta: f64) -> Result<f64, SolarError> {
    if theta < 0.0 || !theta.is_finite() {
        return Err(SolarError::OutOfRange("Theta", theta));
    }
    Ok(0.5 * theta / (1.0 + theta + 0.5 * theta * theta))
}

/// Diurnal Yarkovsky drift `da/dt = (8/9)(alpha Phi / n) W(Theta) cos gamma` (m s^-1).
///
/// Terms: PH-18-038
#[allow(clippy::too_many_arguments)]
pub fn yarkovsky_dadt(
    alpha: f64,
    phi: f64,
    mean_motion: f64,
    w: f64,
    cos_gamma: f64,
) -> Result<f64, SolarError> {
    positive("mean motion", mean_motion)?;
    Ok(8.0 / 9.0 * alpha * phi / mean_motion * w * cos_gamma)
}

/// Mean motion `n = sqrt(GM / a^3)` (s^-1).
///
/// Terms: PH-18-038, PH-18-043, PH-18-055
pub fn mean_motion(gm: f64, a: f64) -> Result<f64, SolarError> {
    positive("GM", gm)?;
    positive("a", a)?;
    Ok((gm / a.powi(3)).sqrt())
}

// ---------------------------------------------------------------------------
// PH-18-041 zodiacal light
// ---------------------------------------------------------------------------

/// Dust number density power law `n(r) = n0 (r / r0)^(-index)` (m^-3).
///
/// Terms: PH-18-041
pub fn zodiacal_density(n0: f64, r: f64, r0: f64, index: f64) -> Result<f64, SolarError> {
    positive("n0", n0)?;
    positive("r", r)?;
    positive("r0", r0)?;
    Ok(n0 * (r / r0).powf(-index))
}

/// Line-of-sight scattered brightness (W m^-2 sr^-1) for an observer at r_obs:
/// `I = int_0^inf n(r) sigma F(r) p(Theta_scat) / (4 pi) ds`.
///
/// The phase function is Henyey-Greenstein with asymmetry g and the scattering
/// angle is evaluated from the geometry of the ray at elongation `elong` from
/// the Sun. The integral is evaluated with Simpson's rule to `s_max`.
///
/// Terms: PH-18-041
#[allow(clippy::too_many_arguments)]
pub fn zodiacal_brightness(
    elongation_rad: f64,
    n0: f64,
    index: f64,
    sigma_sca: f64,
    solar_luminosity: f64,
    phase_g: f64,
    r_obs: f64,
    s_max: f64,
) -> Result<f64, SolarError> {
    positive("r_obs", r_obs)?;
    positive("s_max", s_max)?;
    positive("sigma", sigma_sca)?;
    let n = 2000_usize;
    // Substitute s = s_max u^2 to resolve the near-Sun part of the ray.
    let f = |u: f64| -> f64 {
        let s = s_max * u * u;
        let jac = 2.0 * s_max * u;
        let r2 = r_obs * r_obs + s * s - 2.0 * r_obs * s * elongation_rad.cos();
        let r = r2.max(1.0e3).sqrt();
        // The scattering angle is the supplement of the phase angle at the grain.
        let cos_t = ((r_obs * r_obs - r * r - s * s) / (2.0 * r * s.max(1.0e3))).clamp(-1.0, 1.0);
        let p_hg = (1.0 - phase_g * phase_g)
            / (4.0 * PI * (1.0 + phase_g * phase_g - 2.0 * phase_g * cos_t).powf(1.5));
        let nd = zodiacal_density(n0, r, r_obs, index).unwrap_or(0.0);
        let flux = solar_luminosity / (4.0 * PI * r * r);
        nd * sigma_sca * flux * p_hg * jac
    };
    Ok(simpson_local(0.0, 1.0, n, &f))
}

fn simpson_local(a: f64, b: f64, n: usize, f: &impl Fn(f64) -> f64) -> f64 {
    let m = if n % 2 == 0 { n } else { n + 1 };
    let h = (b - a) / m as f64;
    let mut sum = f(a) + f(b);
    for i in 1..m {
        let x = a + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    sum * h / 3.0
}

// ---------------------------------------------------------------------------
// PH-18-042 Jeans escape
// ---------------------------------------------------------------------------

/// Jeans parameter `lambda = GM m / (k_B T r_c)`.
///
/// Terms: PH-18-042
pub fn jeans_parameter(
    gm: f64,
    mass_particle: f64,
    k_b: f64,
    temp: f64,
    r_c: f64,
) -> Result<f64, SolarError> {
    positive("mass", mass_particle)?;
    positive("temp", temp)?;
    positive("r_c", r_c)?;
    Ok(gm * mass_particle / (k_b * temp * r_c))
}

/// Jeans escape flux `Phi_J = n_c v_m (1 + lambda) exp(-lambda)/(2 sqrt(pi))`.
///
/// Terms: PH-18-042
pub fn jeans_flux(
    n_c: f64,
    temp: f64,
    mass_particle: f64,
    k_b: f64,
    lambda: f64,
) -> Result<f64, SolarError> {
    positive("n_c", n_c)?;
    positive("temp", temp)?;
    positive("mass", mass_particle)?;
    if lambda < 0.0 || !lambda.is_finite() {
        return Err(SolarError::OutOfRange("lambda", lambda));
    }
    let v_m = (2.0 * k_b * temp / mass_particle).sqrt();
    Ok(n_c * v_m * (1.0 + lambda) * (-lambda).exp() / (2.0 * PI.sqrt()))
}

// ---------------------------------------------------------------------------
// PH-18-043 planet formation
// ---------------------------------------------------------------------------

/// Escape speed squared `v_esc^2 = 2 G M / R`.
///
/// Terms: PH-18-043
pub fn escape_speed_squared(mass: f64, radius: f64, g: f64) -> Result<f64, SolarError> {
    positive("mass", mass)?;
    positive("radius", radius)?;
    Ok(2.0 * g * mass / radius)
}

/// Gravitational focusing cross section `sigma = pi R^2 (1 + v_esc^2/v_inf^2)`.
///
/// Terms: PH-18-043
pub fn accretion_cross_section(radius: f64, v_inf: f64, v_esc_sq: f64) -> Result<f64, SolarError> {
    positive("radius", radius)?;
    positive("v_inf", v_inf)?;
    Ok(PI * radius * radius * (1.0 + v_esc_sq / (v_inf * v_inf)))
}

/// Mass growth rate `dM/dt = rho_s sigma v_inf` (kg s^-1).
///
/// Terms: PH-18-043
pub fn accretion_rate(
    disk_density: f64,
    radius: f64,
    mass: f64,
    v_inf: f64,
    g: f64,
) -> Result<f64, SolarError> {
    let v_esc_sq = escape_speed_squared(mass, radius, g)?;
    let sigma = accretion_cross_section(radius, v_inf, v_esc_sq)?;
    Ok(disk_density * sigma * v_inf)
}

/// Radius of a spherical body from mass and material density.
///
/// Terms: PH-18-043
pub fn body_radius(mass: f64, material_density: f64) -> Result<f64, SolarError> {
    positive("mass", mass)?;
    positive("material density", material_density)?;
    Ok((3.0 * mass / (4.0 * PI * material_density)).cbrt())
}

// ---------------------------------------------------------------------------
// PH-18-055 microgravity / Clohessy-Wiltshire
// ---------------------------------------------------------------------------

/// Capillary length `l_c = sqrt(sigma / (rho g))` (m).
///
/// Terms: PH-18-055
pub fn capillary_length(surface_tension: f64, density: f64, g: f64) -> Result<f64, SolarError> {
    positive("surface tension", surface_tension)?;
    positive("density", density)?;
    positive("g", g)?;
    Ok((surface_tension / (density * g)).sqrt())
}

/// Bond number `Bo = rho g L^2 / sigma`.
///
/// Terms: PH-18-055
pub fn bond_number(
    density: f64,
    g: f64,
    length: f64,
    surface_tension: f64,
) -> Result<f64, SolarError> {
    positive("surface tension", surface_tension)?;
    Ok(density * g * length * length / surface_tension)
}

/// Clohessy-Wiltshire closed-form relative position at time `t` with zero forcing.
///
/// State order: `[x, y, z, vx, vy, vz]`, with x radial, y along-track, z normal.
/// Terms: PH-18-055
pub fn cw_solution(state0: [f64; 6], n: f64, t: f64) -> [f64; 6] {
    let (x0, y0, z0, vx0, vy0, vz0) = (
        state0[0], state0[1], state0[2], state0[3], state0[4], state0[5],
    );
    let s = (n * t).sin();
    let c = (n * t).cos();
    let x = (4.0 - 3.0 * c) * x0 + (s / n) * vx0 + (2.0 * (1.0 - c) / n) * vy0;
    let y = 6.0 * (s - n * t) * x0 + y0 - (2.0 * (1.0 - c) / n) * vx0
        + ((4.0 * s - 3.0 * n * t) / n) * vy0;
    let z = c * z0 + (s / n) * vz0;
    let vx = 3.0 * n * s * x0 + c * vx0 + 2.0 * s * vy0;
    let vy = 6.0 * n * (c - 1.0) * x0 - 2.0 * s * vx0 + (4.0 * c - 3.0) * vy0;
    let vz = -n * s * z0 + c * vz0;
    [x, y, z, vx, vy, vz]
}

/// Time derivative of the Clohessy-Wiltshire state under residual acceleration.
///
/// Terms: PH-18-055
pub fn cw_rhs(state: [f64; 6], n: f64, accel: [f64; 3]) -> [f64; 6] {
    let [x, _y, z, vx, vy, vz] = state;
    let ax = 3.0 * n * n * x + 2.0 * n * vy + accel[0];
    let ay = -2.0 * n * vx + accel[1];
    let az = -n * n * z + accel[2];
    [vx, vy, vz, ax, ay, az]
}

/// Point-mass gravitational acceleration `GM / r^2` (m s^-2).
///
/// Terms: PH-18-055
pub fn gravitational_acceleration(gm: f64, r: f64) -> Result<Acceleration, SolarError> {
    positive("GM", gm)?;
    positive("r", r)?;
    Ok(Acceleration::new(gm / (r * r)))
}

/// Tidal acceleration along the radial direction `a_t = 2 GM dr / r^3`.
///
/// Terms: PH-18-055
pub fn radial_tidal_acceleration(gm: f64, r: f64, delta_r: f64) -> Result<f64, SolarError> {
    positive("GM", gm)?;
    positive("r", r)?;
    Ok(2.0 * gm * delta_r / r.powi(3))
}

/// Units helper so callers can construct a dimensionless acceleration ratio.
pub fn gravity_ratio(a: Acceleration, g: f64) -> f64 {
    a.value() / (g * 1.0)
}

/// Typed version of [`escape_speed_squared`] for model API completeness.
pub fn escape_speed(mass: Mass, radius: Length, g: f64) -> Result<Velocity, SolarError> {
    Ok(Velocity::new(
        escape_speed_squared(mass.value(), radius.value(), g)?.sqrt(),
    ))
}

/// Typed density from number density and particle mass.
pub fn number_density_to_mass(n: f64, mass_particle: f64) -> Result<Density, SolarError> {
    positive("n", n)?;
    positive("mass", mass_particle)?;
    Ok(Density::new(n * mass_particle))
}

/// Typed helper for frequencies in the model tests.
pub fn orbit_frequency(gm: f64, a: f64) -> Result<Frequency, SolarError> {
    Ok(Frequency::new(mean_motion(gm, a)?))
}

/// Typed temperature helper used by the SI model.
pub fn temperature_k(t: f64) -> Result<Temperature, SolarError> {
    positive("temperature", t)?;
    Ok(Temperature::new(t))
}

/// Typed time helper.
pub fn time_s(t: f64) -> Result<Time, SolarError> {
    if t < 0.0 || !t.is_finite() {
        return Err(SolarError::OutOfRange("time", t));
    }
    Ok(Time::new(t))
}
