//! Stellar physics models (T-0396): formation, fusion, wind, flare, supernova,
//! neutron star, pulsar, white dwarf, nova and collapse.
//!
//! All formulas are the card equations (`cards/s18/PH-18-0xx.md`); the values of
//! physical constants are passed by the caller so that the same code runs under
//! counterfactual parameter overrides.
//!
//! Terms: PH-18-014, PH-18-015, PH-18-016, PH-18-017, PH-18-018, PH-18-019,
//! PH-18-020, PH-18-044, PH-18-045, PH-18-046

use core::f64::consts::PI;
use std::fmt;

use echo_core::units::{
    Acceleration, Density, Energy, Length, Mass, Power, Pressure, Temperature, Time, Velocity,
    Volume,
};

/// Errors of the stellar models.
#[derive(Debug, Clone, PartialEq)]
pub enum StellarError {
    /// A physical input is non-positive or outside its definition domain.
    OutOfRange(&'static str, f64),
    /// A numerical iteration did not converge.
    NoConvergence(&'static str),
}

impl fmt::Display for StellarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange(what, value) => write!(f, "{what} out of range: {value}"),
            Self::NoConvergence(what) => write!(f, "{what} did not converge"),
        }
    }
}

impl std::error::Error for StellarError {}

fn positive(what: &'static str, value: f64) -> Result<f64, StellarError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(StellarError::OutOfRange(what, value))
    }
}

/// Hydrogen atom mass in kg (CODATA 2022; card PH-18-014 notes 1.6735e-27).
pub const HYDROGEN_ATOM_MASS_KG: f64 = 1.673_557_5e-27;
/// Unified atomic mass unit in kg (CODATA 2022).
pub const ATOMIC_MASS_UNIT_KG: f64 = 1.660_539_068_92e-27;
/// Electron volt in joule (SI 2019 exact).
pub const ELECTRON_VOLT_J: f64 = 1.602_176_634e-19;
/// Megaelectron volt in joule.
pub const MEV_J: f64 = 1.0e6 * ELECTRON_VOLT_J;
/// Solar mass in kg (IAU 2015 B3 GM_sun / G; derived, unverified card value).
pub const SOLAR_MASS_KG: f64 = 1.988_41e30;
/// Solar luminosity in W (IAU 2015 B3 nominal).
pub const SOLAR_LUMINOSITY_W: f64 = 3.828e26;
/// Solar radius in m (IAU 2015 B3 nominal).
pub const SOLAR_RADIUS_M: f64 = 6.957e8;
/// Parsec in m (IAU 2012 B2 definition: 648000/π au).
pub const PARSEC_M: f64 = 3.085_677_581_491_367e16;
/// Mean molecular weight of a cold molecular cloud (card value, unverified).
pub const MEAN_MOLECULAR_WEIGHT: f64 = 2.33;

// ---------------------------------------------------------------------------
// PH-18-014 star formation, PH-18-046 gravitational collapse
// ---------------------------------------------------------------------------

/// Isothermal sound speed of a gas, `c_s = sqrt(k_B T / (mu m_H))`.
///
/// Terms: PH-18-014
pub fn isothermal_sound_speed(
    temperature: Temperature,
    mean_molecular_weight: f64,
    k_b: f64,
) -> Result<Velocity, StellarError> {
    positive("mean molecular weight", mean_molecular_weight)?;
    positive("temperature", temperature.value())?;
    let cs = (k_b * temperature.value() / (mean_molecular_weight * HYDROGEN_ATOM_MASS_KG)).sqrt();
    Ok(Velocity::new(cs))
}

/// Jeans length `lambda_J = c_s sqrt(pi / (G rho))`.
///
/// Terms: PH-18-014
pub fn jeans_length(
    temperature: Temperature,
    density: Density,
    mean_molecular_weight: f64,
    k_b: f64,
    g: f64,
) -> Result<Length, StellarError> {
    positive("density", density.value())?;
    positive("gravitational constant", g)?;
    let cs = isothermal_sound_speed(temperature, mean_molecular_weight, k_b)?.value();
    let lambda = cs * (PI / (g * density.value())).sqrt();
    Ok(Length::new(lambda))
}

/// Jeans mass using the card definition `M_J = (pi/6) rho lambda_J^3`.
///
/// Terms: PH-18-014
pub fn jeans_mass(
    temperature: Temperature,
    density: Density,
    mean_molecular_weight: f64,
    k_b: f64,
    g: f64,
) -> Result<Mass, StellarError> {
    let lambda = jeans_length(temperature, density, mean_molecular_weight, k_b, g)?.value();
    Ok(Mass::new(
        PI / 6.0 * density.value() * lambda * lambda * lambda,
    ))
}

/// Free-fall time of a uniform sphere, `t_ff = sqrt(3 pi / (32 G rho))`.
///
/// Terms: PH-18-046
pub fn free_fall_time(density: Density, g: f64) -> Result<Time, StellarError> {
    positive("density", density.value())?;
    positive("gravitational constant", g)?;
    Ok(Time::new((3.0 * PI / (32.0 * g * density.value())).sqrt()))
}

/// Equivalent free-fall time from mass and radius, `(pi/2) sqrt(R^3 / (2 G M))`.
///
/// Terms: PH-18-046
pub fn free_fall_time_from_mass_radius(
    mass: Mass,
    radius: Length,
    g: f64,
) -> Result<Time, StellarError> {
    positive("mass", mass.value())?;
    positive("radius", radius.value())?;
    let t = PI / 2.0 * (radius.value().powi(3) / (2.0 * g * mass.value())).sqrt();
    Ok(Time::new(t))
}

// ---------------------------------------------------------------------------
// PH-18-015 stellar fusion
// ---------------------------------------------------------------------------

/// Mass defect fraction of `4 H -> He-4` from atomic masses in u.
///
/// Terms: PH-18-015
pub fn fusion_mass_defect_fraction(m_h_u: f64, m_he4_u: f64) -> Result<f64, StellarError> {
    positive("hydrogen mass", m_h_u)?;
    positive("helium mass", m_he4_u)?;
    let f = (4.0 * m_h_u - m_he4_u) / (4.0 * m_h_u);
    if !(0.0..1.0).contains(&f) {
        return Err(StellarError::OutOfRange("mass defect fraction", f));
    }
    Ok(f)
}

/// Energy released per helium nucleus in MeV from the mass defect.
///
/// Terms: PH-18-015
pub fn fusion_q_mev(m_h_u: f64, m_he4_u: f64, c: f64) -> Result<f64, StellarError> {
    let f = fusion_mass_defect_fraction(m_h_u, m_he4_u)?;
    let mass = 4.0 * m_h_u * ATOMIC_MASS_UNIT_KG;
    Ok(f * mass * c * c / MEV_J)
}

/// Mass-to-energy conversion rate for a luminosity, `dM/dt = L / (f c^2)` in kg s^-1.
///
/// Terms: PH-18-015
pub fn mass_loss_rate_kg_s(
    luminosity: Power,
    mass_defect_fraction: f64,
    c: f64,
) -> Result<f64, StellarError> {
    positive("luminosity", luminosity.value())?;
    positive("mass defect fraction", mass_defect_fraction)?;
    positive("speed of light", c)?;
    Ok(luminosity.value() / (mass_defect_fraction * c * c))
}

/// Main-sequence luminosity from the empirical power law `L = L_sun (M/M_sun)^alpha`.
///
/// Terms: PH-18-015
pub fn main_sequence_luminosity(
    mass: Mass,
    sun_mass: Mass,
    sun_luminosity: Power,
    alpha: f64,
) -> Result<Power, StellarError> {
    positive("mass", mass.value())?;
    positive("solar mass", sun_mass.value())?;
    positive("solar luminosity", sun_luminosity.value())?;
    Ok(Power::new(
        sun_luminosity.value() * (mass.value() / sun_mass.value()).powf(alpha),
    ))
}

/// Main-sequence lifetime from the available fusion energy `t = f_core f M c^2 / L`.
///
/// Terms: PH-18-015
pub fn main_sequence_lifetime(
    mass: Mass,
    luminosity: Power,
    core_fraction: f64,
    mass_defect_fraction: f64,
    c: f64,
) -> Result<Time, StellarError> {
    positive("mass", mass.value())?;
    positive("luminosity", luminosity.value())?;
    positive("core fraction", core_fraction)?;
    positive("mass defect fraction", mass_defect_fraction)?;
    let energy = core_fraction * mass_defect_fraction * mass.value() * c * c;
    Ok(Time::new(energy / luminosity.value()))
}

/// Effective temperature from luminosity and radius, `T = (L / (4 pi R^2 sigma))^{1/4}`.
///
/// Terms: PH-18-015
pub fn effective_temperature(
    luminosity: Power,
    radius: Length,
    sigma_sb: f64,
) -> Result<Temperature, StellarError> {
    positive("luminosity", luminosity.value())?;
    positive("radius", radius.value())?;
    positive("sigma_SB", sigma_sb)?;
    let t = (luminosity.value() / (4.0 * PI * radius.value().powi(2) * sigma_sb)).powf(0.25);
    Ok(Temperature::new(t))
}

// ---------------------------------------------------------------------------
// PH-18-016 stellar wind (Parker isothermal)
// ---------------------------------------------------------------------------

/// Sound speed of a fully ionized hydrogen plasma, `c_s^2 = 2 k_B T / m_p`.
///
/// Terms: PH-18-016
pub fn parker_sound_speed(
    temperature: Temperature,
    k_b: f64,
    m_p: f64,
) -> Result<Velocity, StellarError> {
    positive("temperature", temperature.value())?;
    positive("proton mass", m_p)?;
    Ok(Velocity::new(
        (2.0 * k_b * temperature.value() / m_p).sqrt(),
    ))
}

/// Critical (sonic) radius of the Parker wind, `r_c = G M / (2 c_s^2)`.
///
/// Terms: PH-18-016
pub fn parker_critical_radius(
    mass: Mass,
    temperature: Temperature,
    k_b: f64,
    m_p: f64,
    g: f64,
) -> Result<Length, StellarError> {
    positive("mass", mass.value())?;
    positive("gravitational constant", g)?;
    let cs = parker_sound_speed(temperature, k_b, m_p)?.value();
    Ok(Length::new(g * mass.value() / (2.0 * cs * cs)))
}

/// Dimensionless Parker equation `y - ln y = 4 ln(x) + 4/x - 3`, where
/// `y = (v/c_s)^2` and `x = r/r_c`. Returns not a value but the right side.
fn parker_rhs(x: f64) -> f64 {
    4.0 * x.ln() + 4.0 / x - 3.0
}

/// Velocity of the isothermal Parker wind at radius `r` on the chosen branch.
///
/// `supersonic = false` selects the subsonic (breeze) branch inside `r_c` and
/// the transonic branch beyond it; `true` selects the supersonic branch.
///
/// Terms: PH-18-016
pub fn parker_velocity(
    radius: Length,
    critical_radius: Length,
    sound_speed: Velocity,
    supersonic: bool,
) -> Result<Velocity, StellarError> {
    positive("radius", radius.value())?;
    positive("critical radius", critical_radius.value())?;
    positive("sound speed", sound_speed.value())?;
    let x = radius.value() / critical_radius.value();
    let rhs = parker_rhs(x);
    let cs = sound_speed.value();
    // Solve y - ln y = rhs with y > 0. y - ln y has a minimum 1 at y = 1.
    if rhs < 1.0 - 1e-12 {
        return Err(StellarError::OutOfRange("Parker rhs", rhs));
    }
    let f = |y: f64| y - y.ln() - rhs;
    // The two roots straddle y = 1. Bisection on [0, 1] and [1, y_hi].
    let root = |lo: f64, hi: f64| -> Result<f64, StellarError> {
        let (mut a, mut b) = (lo, hi);
        let fa = f(a);
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            let fm = f(m);
            if fm.abs() < 1e-14 || (b - a) < 1e-14 * b.max(1.0) {
                return Ok(m);
            }
            if fa * fm <= 0.0 {
                b = m;
            } else {
                a = m;
            }
        }
        Err(StellarError::NoConvergence("Parker velocity"))
    };
    let y_small = if x == 1.0 {
        1.0
    } else {
        // Lower root lies in (0, 1), upper in (1, rhs + something).
        let small = root(1e-20, 1.0)?;
        let mut hi = rhs.max(2.0) + 10.0;
        while f(hi) < 0.0 {
            hi *= 2.0;
            if hi > 1e12 {
                return Err(StellarError::NoConvergence("Parker velocity"));
            }
        }
        let large = root(1.0, hi)?;
        if supersonic {
            if x < 1.0 {
                // The supersonic branch does not extend below r_c.
                return Err(StellarError::OutOfRange("Parker supersonic radius", x));
            }
            large
        } else if x <= 1.0 {
            small
        } else {
            // Transonic wind: supersonic beyond r_c is the physical wind branch.
            large
        }
    };
    Ok(Velocity::new(cs * y_small.sqrt()))
}

/// Spherical mass loss rate `Mdot = 4 pi r^2 rho v` in kg s^-1.
///
/// Terms: PH-18-016
pub fn spherical_mass_loss_rate_kg_s(radius: Length, density: Density, speed: Velocity) -> f64 {
    4.0 * PI * radius.value().powi(2) * density.value() * speed.value()
}

// ---------------------------------------------------------------------------
// PH-18-017 stellar flare
// ---------------------------------------------------------------------------

/// Magnetic energy density `u_B = B^2 / (2 mu_0)` (J m^-3 = Pa).
///
/// Terms: PH-18-017
pub fn magnetic_energy_density(b_t: f64, mu_0: f64) -> Result<Pressure, StellarError> {
    positive("magnetic field", b_t)?;
    positive("mu_0", mu_0)?;
    Ok(Pressure::new(b_t * b_t / (2.0 * mu_0)))
}

/// Available flare energy `E = f_free u_B V`.
///
/// Terms: PH-18-017
pub fn flare_energy(
    b_t: f64,
    volume: Volume,
    free_fraction: f64,
    mu_0: f64,
) -> Result<Energy, StellarError> {
    positive("volume", volume.value())?;
    positive("free fraction", free_fraction)?;
    let u = magnetic_energy_density(b_t, mu_0)?.value();
    Ok(Energy::new(free_fraction * u * volume.value()))
}

/// Phenomenological flare light curve with a Gaussian rise before the peak
/// (`t < 0`) and an exponential decay after it (`t >= 0`).
///
/// `L(t) = L_peak exp(-t^2 / (2 tau_r^2))` for `t < 0`, and
/// `L_peak exp(-t / tau_d)` for `t >= 0`. Its integral over all time is
/// `L_peak (sqrt(pi/2) tau_r + tau_d)`.
///
/// Terms: PH-18-017
pub fn flare_luminosity(
    t: Time,
    peak_luminosity: Power,
    rise_time: Time,
    decay_time: Time,
) -> Result<Power, StellarError> {
    positive("peak luminosity", peak_luminosity.value())?;
    positive("rise time", rise_time.value())?;
    positive("decay time", decay_time.value())?;
    let x = t.value();
    let shape = if x < 0.0 {
        (-x * x / (2.0 * rise_time.value().powi(2))).exp()
    } else {
        (-x / decay_time.value()).exp()
    };
    Ok(Power::new(peak_luminosity.value() * shape))
}

/// Peak luminosity that makes the light curve carry `energy`.
///
/// Terms: PH-18-017
pub fn flare_peak_luminosity(
    energy: Energy,
    rise_time: Time,
    decay_time: Time,
) -> Result<Power, StellarError> {
    positive("energy", energy.value())?;
    positive("rise time", rise_time.value())?;
    positive("decay time", decay_time.value())?;
    let area = (PI / 2.0).sqrt() * rise_time.value() + decay_time.value();
    Ok(Power::new(energy.value() / area))
}

// ---------------------------------------------------------------------------
// PH-18-018 supernova
// ---------------------------------------------------------------------------

/// Radioactive decay mean life from a half-life: `tau = T_half / ln 2`.
///
/// Terms: PH-18-018
pub fn mean_life_from_half_life(half_life: Time) -> Result<Time, StellarError> {
    positive("half-life", half_life.value())?;
    Ok(Time::new(half_life.value() / 2.0_f64.ln()))
}

/// Bateman energy input of the Ni-56 -> Co-56 -> stable chain in one kilogram of
/// initial nickel:
///
/// `L/M = eps_Ni exp(-t/tau_Ni) + eps_Co (exp(-t/tau_Co) - exp(-t/tau_Ni))`,
/// with `eps_Ni = E_Ni / (m_Ni tau_Ni)` and
/// `eps_Co = E_Co / (m_Ni (tau_Co - tau_Ni))`.
///
/// Returns W kg^-1.
///
/// Terms: PH-18-018
pub fn supernova_decay_power_per_kg(
    t: Time,
    e_ni_j: f64,
    e_co_j: f64,
    m_ni_kg: f64,
    tau_ni: Time,
    tau_co: Time,
) -> Result<f64, StellarError> {
    positive("Ni decay energy", e_ni_j)?;
    positive("Co decay energy", e_co_j)?;
    positive("Ni atomic mass", m_ni_kg)?;
    positive("tau_Ni", tau_ni.value())?;
    positive("tau_Co", tau_co.value())?;
    if (tau_co.value() - tau_ni.value()).abs() < 1e-12 * tau_co.value() {
        return Err(StellarError::OutOfRange(
            "decay constants equal",
            tau_co.value(),
        ));
    }
    let eps_ni = e_ni_j / (m_ni_kg * tau_ni.value());
    let eps_co = e_co_j / (m_ni_kg * (tau_co.value() - tau_ni.value()));
    let tn = t.value() / tau_ni.value();
    let tc = t.value() / tau_co.value();
    Ok(eps_ni * (-tn).exp() + eps_co * ((-tc).exp() - (-tn).exp()))
}

/// Supernova luminosity from a nickel mass in kg.
///
/// Terms: PH-18-018
pub fn supernova_luminosity(
    t: Time,
    ni_mass_kg: f64,
    e_ni_j: f64,
    e_co_j: f64,
    m_ni_kg: f64,
    tau_ni: Time,
    tau_co: Time,
) -> Result<Power, StellarError> {
    positive("Ni mass", ni_mass_kg)?;
    Ok(Power::new(
        ni_mass_kg * supernova_decay_power_per_kg(t, e_ni_j, e_co_j, m_ni_kg, tau_ni, tau_co)?,
    ))
}

/// Photospheric radius of a homologously expanding ejecta, `R = v t`.
///
/// Terms: PH-18-018
pub fn expands_radius(velocity: Velocity, t: Time) -> Result<Length, StellarError> {
    positive("ejecta velocity", velocity.value())?;
    if t.value() < 0.0 || !t.value().is_finite() {
        return Err(StellarError::OutOfRange("time", t.value()));
    }
    Ok(Length::new(velocity.value() * t.value()))
}

// ---------------------------------------------------------------------------
// PH-18-019 neutron star (TOV, uniform-density exact test case)
// ---------------------------------------------------------------------------

/// Surface gravity `g = G M / R^2`.
///
/// Terms: PH-18-019
pub fn neutron_star_surface_gravity(
    mass: Mass,
    radius: Length,
    g: f64,
) -> Result<Acceleration, StellarError> {
    positive("mass", mass.value())?;
    positive("radius", radius.value())?;
    positive("gravitational constant", g)?;
    Ok(Acceleration::new(
        g * mass.value() / (radius.value() * radius.value()),
    ))
}

/// Escape velocity `sqrt(2 G M / R)`.
///
/// Terms: PH-18-019
pub fn escape_velocity(mass: Mass, radius: Length, g: f64) -> Result<Velocity, StellarError> {
    positive("mass", mass.value())?;
    positive("radius", radius.value())?;
    Ok(Velocity::new(
        (2.0 * g * mass.value() / radius.value()).sqrt(),
    ))
}

/// Gravitational redshift `z = 1/sqrt(1 - 2GM/(R c^2)) - 1`.
///
/// Terms: PH-18-019
pub fn gravitational_redshift(
    mass: Mass,
    radius: Length,
    g: f64,
    c: f64,
) -> Result<f64, StellarError> {
    positive("mass", mass.value())?;
    positive("radius", radius.value())?;
    let compact = 2.0 * g * mass.value() / (radius.value() * c * c);
    if compact >= 1.0 {
        return Err(StellarError::OutOfRange("compactness", compact));
    }
    Ok(1.0 / (1.0 - compact).sqrt() - 1.0)
}

/// Central pressure of the constant-density Schwarzschild interior solution for
/// mass `M`, radius `R`: `P_c = rho c^2 (1 - s)/(3s - 1)` with
/// `s = sqrt(1 - 2GM/(R c^2))`.
///
/// Terms: PH-18-019
pub fn uniform_star_central_pressure(
    mass: Mass,
    radius: Length,
    g: f64,
    c: f64,
) -> Result<Pressure, StellarError> {
    positive("mass", mass.value())?;
    positive("radius", radius.value())?;
    let compact = 2.0 * g * mass.value() / (radius.value() * c * c);
    if compact >= 8.0 / 9.0 {
        return Err(StellarError::OutOfRange("compactness (Buchdahl)", compact));
    }
    let rho = 3.0 * mass.value() / (4.0 * PI * radius.value().powi(3));
    let s = (1.0 - compact).sqrt();
    Ok(Pressure::new(rho * c * c * (1.0 - s) / (3.0 * s - 1.0)))
}

/// Result of integrating the TOV equation outward from the centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TovStar {
    /// Radius where the pressure reaches zero, m.
    pub radius_m: f64,
    /// Gravitational mass enclosed, kg.
    pub mass_kg: f64,
    /// Central pressure, Pa.
    pub central_pressure_pa: f64,
}

/// Integrates the TOV equations for a constant energy density `rho c^2` with
/// central pressure `p_c` outward to `P = 0` using RK4.
///
/// Equations (SI):
/// `dm/dr = 4 pi r^2 rho`,
/// `dP/dr = -(G/c^2) (eps + P)(m + 4 pi r^3 P / c^2) / [r^2 (1 - 2 G m/(r c^2))]`.
///
/// Terms: PH-18-019
pub fn tov_uniform_density(
    density_kg_m3: f64,
    central_pressure_pa: f64,
    g: f64,
    c: f64,
    dr: f64,
    max_steps: usize,
) -> Result<TovStar, StellarError> {
    positive("density", density_kg_m3)?;
    positive("central pressure", central_pressure_pa)?;
    positive("dr", dr)?;
    let eps = density_kg_m3 * c * c;
    let deriv = |r: f64, m: f64, p: f64| -> (f64, f64) {
        let dm = 4.0 * PI * r * r * density_kg_m3;
        let denom = 1.0 - 2.0 * g * m / (r * c * c);
        let dp = if denom <= 1e-12 {
            -f64::INFINITY
        } else {
            -(g / (c * c)) * (eps + p) * (m + 4.0 * PI * r.powi(3) * p / (c * c)) / (r * r * denom)
        };
        (dm, dp)
    };
    // Start at a small radius with the Schwarzschild expansion m = 4/3 pi rho r^3
    // and P = Pc - (G/2)(eps+Pc)(... ) r^2 to avoid 0/0 at r = 0.
    let r0 = dr * 1e-3;
    let mut r = r0;
    let mut m = 4.0 / 3.0 * PI * density_kg_m3 * r0.powi(3);
    let mut p = central_pressure_pa;
    for _ in 0..max_steps {
        let (k1m, k1p) = deriv(r, m, p);
        let (k2m, k2p) = deriv(
            r + 0.5 * dr,
            m + 0.5 * dr * k1m,
            (p + 0.5 * dr * k1p).max(0.0),
        );
        let (k3m, k3p) = deriv(
            r + 0.5 * dr,
            m + 0.5 * dr * k2m,
            (p + 0.5 * dr * k2p).max(0.0),
        );
        let (k4m, k4p) = deriv(r + dr, m + dr * k3m, (p + dr * k3p).max(0.0));
        let dm = dr / 6.0 * (k1m + 2.0 * k2m + 2.0 * k3m + k4m);
        let dp = dr / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        if p + dp <= 0.0 {
            // Linear interpolation to P = 0 inside this step.
            let frac = (p / -dp).clamp(0.0, 1.0);
            r += frac * dr;
            m += frac * dm;
            return Ok(TovStar {
                radius_m: r,
                mass_kg: m,
                central_pressure_pa,
            });
        }
        r += dr;
        m += dm;
        p += dp;
        if !(p.is_finite() && m.is_finite()) {
            return Err(StellarError::NoConvergence("TOV integration"));
        }
    }
    Err(StellarError::NoConvergence("TOV integration"))
}

// ---------------------------------------------------------------------------
// PH-18-020 pulsar
// ---------------------------------------------------------------------------

/// Dipole braking coefficient `K = 2 pi B_p^2 R^6 sin^2(alpha) / (3 mu_0 c^3 I)` in s.
///
/// Terms: PH-18-020
pub fn pulsar_braking_coefficient(
    b_p: f64,
    radius: Length,
    inclination_rad: f64,
    moment_of_inertia: f64,
    mu_0: f64,
    c: f64,
) -> Result<f64, StellarError> {
    positive("B_p", b_p)?;
    positive("radius", radius.value())?;
    positive("moment of inertia", moment_of_inertia)?;
    positive("mu_0", mu_0)?;
    positive("c", c)?;
    let s = inclination_rad.sin();
    Ok(2.0 * PI * b_p * b_p * radius.value().powi(6) * s * s
        / (3.0 * mu_0 * c.powi(3) * moment_of_inertia))
}

/// Instantaneous spindown `dOmega/dt = -K Omega^3`.
///
/// Terms: PH-18-020
pub fn pulsar_spindown(omega: f64, k: f64) -> f64 {
    -k * omega.powi(3)
}

/// Analytic solution of the dipole spindown, `Omega(t) = Omega0 / sqrt(1 + 2 K Omega0^2 t)`.
///
/// Terms: PH-18-020
pub fn pulsar_omega_at(t: Time, omega0: f64, k: f64) -> Result<f64, StellarError> {
    if t.value() < 0.0 || !t.value().is_finite() {
        return Err(StellarError::OutOfRange("time", t.value()));
    }
    positive("initial omega", omega0)?;
    let denom = (1.0 + 2.0 * k * omega0 * omega0 * t.value()).sqrt();
    Ok(omega0 / denom)
}

/// Spin-down luminosity `L = -I Omega dOmega/dt = 4 pi^2 I Pdot / P^3`.
///
/// Terms: PH-18-020
pub fn pulsar_spindown_luminosity(
    moment_of_inertia: f64,
    omega: f64,
    omega_dot: f64,
) -> Result<Power, StellarError> {
    positive("moment of inertia", moment_of_inertia)?;
    Ok(Power::new(-moment_of_inertia * omega * omega_dot))
}

/// Spin-down luminosity from period and period derivative, `4 pi^2 I Pdot / P^3`.
///
/// Terms: PH-18-020
pub fn pulsar_luminosity_p_pdot(
    moment_of_inertia: f64,
    period: Time,
    period_dot: f64,
) -> Result<Power, StellarError> {
    positive("moment of inertia", moment_of_inertia)?;
    positive("period", period.value())?;
    Ok(Power::new(
        4.0 * PI * PI * moment_of_inertia * period_dot / period.value().powi(3),
    ))
}

/// Characteristic age `tau_c = P / (2 Pdot)`.
///
/// Terms: PH-18-020
pub fn pulsar_characteristic_age(period: Time, period_dot: f64) -> Result<Time, StellarError> {
    positive("period", period.value())?;
    if period_dot <= 0.0 {
        return Err(StellarError::OutOfRange("period derivative", period_dot));
    }
    Ok(Time::new(period.value() / (2.0 * period_dot)))
}

/// Polar surface field inferred from period and period derivative:
/// `B_p = sqrt(3 mu_0 c^3 I P Pdot / (8 pi^3 R^6 sin^2 alpha))`.
///
/// Terms: PH-18-020
pub fn pulsar_dipole_field(
    period: Time,
    period_dot: f64,
    radius: Length,
    inclination_rad: f64,
    moment_of_inertia: f64,
    mu_0: f64,
    c: f64,
) -> Result<f64, StellarError> {
    positive("period", period.value())?;
    positive("radius", radius.value())?;
    positive("moment of inertia", moment_of_inertia)?;
    if period_dot <= 0.0 {
        return Err(StellarError::OutOfRange("period derivative", period_dot));
    }
    let s = inclination_rad.sin();
    if s.abs() < 1e-12 {
        return Err(StellarError::OutOfRange("sin(alpha)", s));
    }
    let b2 = 3.0 * mu_0 * c.powi(3) * moment_of_inertia * period.value() * period_dot
        / (8.0 * PI.powi(3) * radius.value().powi(6) * s * s);
    Ok(b2.sqrt())
}

/// Rotational angle `phi(t) = phi0 + Omega t` for constant `Omega`.
///
/// Terms: PH-18-020
pub fn pulse_phase(t_s: f64, period_s: f64, phi0: f64) -> Result<f64, StellarError> {
    positive("period", period_s)?;
    Ok(phi0 + core::f64::consts::TAU * t_s / period_s)
}

// ---------------------------------------------------------------------------
// PH-18-044 white dwarf
// ---------------------------------------------------------------------------

/// Chandrasekhar mass `M_Ch = 5.83 M_sun / mu_e^2`.
///
/// Terms: PH-18-044
pub fn chandrasekhar_mass(mu_e: f64, sun_mass_kg: f64) -> Result<Mass, StellarError> {
    positive("mean molecular weight per electron", mu_e)?;
    positive("solar mass", sun_mass_kg)?;
    Ok(Mass::new(5.83 * sun_mass_kg / (mu_e * mu_e)))
}

/// Nauenberg mass-radius approximation:
/// `R = R0 sqrt((M/M_Ch)^(-2/3) - (M/M_Ch)^(2/3))`,
/// with `R0 = 0.0112 R_sun` and `M_Ch = 5.83 M_sun / mu_e^2`.
///
/// Terms: PH-18-044
pub fn white_dwarf_radius(
    mass: Mass,
    mu_e: f64,
    sun_mass_kg: f64,
    sun_radius_m: f64,
) -> Result<Length, StellarError> {
    positive("mass", mass.value())?;
    let m_ch = chandrasekhar_mass(mu_e, sun_mass_kg)?.value();
    let q = mass.value() / m_ch;
    if q >= 1.0 {
        return Err(StellarError::OutOfRange("mass / M_Ch", q));
    }
    let r0 = 0.0112 * sun_radius_m;
    let term = q.powf(-2.0 / 3.0) - q.powf(2.0 / 3.0);
    if term <= 0.0 {
        return Err(StellarError::OutOfRange("mass / M_Ch", q));
    }
    Ok(Length::new(r0 * term.sqrt()))
}

/// Blackbody luminosity `L = 4 pi R^2 sigma T^4`.
///
/// Terms: PH-18-044
pub fn blackbody_luminosity(
    radius: Length,
    temperature: Temperature,
    sigma_sb: f64,
) -> Result<Power, StellarError> {
    positive("radius", radius.value())?;
    positive("temperature", temperature.value())?;
    Ok(Power::new(
        4.0 * PI * radius.value().powi(2) * sigma_sb * temperature.value().powi(4),
    ))
}

// ---------------------------------------------------------------------------
// PH-18-045 nova
// ---------------------------------------------------------------------------

/// Distance modulus `m - M = 5 log10(d / 10 pc)`.
///
/// Terms: PH-18-045
pub fn distance_modulus(distance: Length) -> Result<f64, StellarError> {
    positive("distance", distance.value())?;
    Ok(5.0 * (distance.value() / (10.0 * PARSEC_M)).log10())
}

/// Apparent magnitude from absolute magnitude and distance.
///
/// Terms: PH-18-045
pub fn apparent_magnitude(abs_mag: f64, distance: Length) -> Result<f64, StellarError> {
    Ok(abs_mag + distance_modulus(distance)?)
}

/// Maximum-magnitude decline rate relation `M_V = a + b log10(t2/days)`.
///
/// Terms: PH-18-045
pub fn mmrd_absolute_magnitude(t2_days: f64, a: f64, b: f64) -> Result<f64, StellarError> {
    positive("t2 (days)", t2_days)?;
    Ok(a + b * t2_days.log10())
}

/// Nova magnitude linear decline `m(t) = m_peak + 2 t / t2` in time `t` (days).
///
/// Terms: PH-18-045
pub fn nova_magnitude(t_days: f64, peak_mag: f64, t2_days: f64) -> Result<f64, StellarError> {
    positive("t2 (days)", t2_days)?;
    if !t_days.is_finite() {
        return Err(StellarError::OutOfRange("time (days)", t_days));
    }
    Ok(peak_mag + 2.0 * t_days / t2_days)
}

/// Expanding spherical shell radius `r = v t`.
///
/// Terms: PH-18-045
pub fn nova_shell_radius(velocity: Velocity, t: Time) -> Result<Length, StellarError> {
    positive("ejecta velocity", velocity.value())?;
    if t.value() < 0.0 || !t.value().is_finite() {
        return Err(StellarError::OutOfRange("time", t.value()));
    }
    Ok(Length::new(velocity.value() * t.value()))
}
