//! Droplets, sprays, imbibition, Stokes flow, coffee-ring deposition, impact
//! and suspensions.
//!
//! Terms: PH-05-041, PH-05-042, PH-05-043, PH-05-048, PH-05-049, PH-05-062,
//! PH-05-065, PH-05-084

use std::f64::consts::PI;
use std::fmt;

/// Errors returned by this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DropsError {
    /// A scalar input is non-physical or non-finite.
    InvalidInput {
        /// Name of the input.
        quantity: &'static str,
        /// Why it is rejected.
        reason: &'static str,
    },
    /// An input lies outside the range where a relation is used.
    OutOfRange {
        /// Name of the relation or quantity.
        quantity: &'static str,
        /// Accepted range.
        range: &'static str,
    },
    /// An iterative procedure did not converge.
    NotConverged {
        /// Name of the procedure.
        procedure: &'static str,
    },
}

impl fmt::Display for DropsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { quantity, reason } => {
                write!(f, "invalid {quantity}: {reason}")
            }
            Self::OutOfRange { quantity, range } => {
                write!(f, "{quantity} outside supported range: {range}")
            }
            Self::NotConverged { procedure } => {
                write!(f, "{procedure} did not converge")
            }
        }
    }
}

impl std::error::Error for DropsError {}

fn pos(value: f64, name: &'static str) -> Result<f64, DropsError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(DropsError::InvalidInput {
            quantity: name,
            reason: "must be finite and > 0",
        })
    }
}

fn nonneg(value: f64, name: &'static str) -> Result<f64, DropsError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(DropsError::InvalidInput {
            quantity: name,
            reason: "must be finite and >= 0",
        })
    }
}

fn unit_interval(value: f64, name: &'static str) -> Result<f64, DropsError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(DropsError::OutOfRange {
            quantity: name,
            range: "0 <= value <= 1",
        })
    }
}

// ---------------------------------------------------------------------------
// PH-05-041 droplet breakup
// ---------------------------------------------------------------------------

/// Droplet Weber number `We = rho_g U_rel^2 D / sigma` (diameter D, gas density).
///
/// Terms: PH-05-041
pub fn weber_number(
    gas_density: f64,
    relative_speed: f64,
    diameter: f64,
    surface_tension: f64,
) -> Result<f64, DropsError> {
    let rho = pos(gas_density, "gas density")?;
    let u = nonneg(relative_speed, "relative speed")?;
    let d = pos(diameter, "droplet diameter")?;
    let sigma = pos(surface_tension, "surface tension")?;
    Ok(rho * u * u * d / sigma)
}

/// Droplet Ohnesorge number `Oh = mu_l / sqrt(rho_l sigma D)`.
///
/// Terms: PH-05-041
pub fn ohnesorge_number(
    liquid_viscosity: f64,
    liquid_density: f64,
    surface_tension: f64,
    diameter: f64,
) -> Result<f64, DropsError> {
    let mu = pos(liquid_viscosity, "liquid viscosity")?;
    let rho = pos(liquid_density, "liquid density")?;
    let sigma = pos(surface_tension, "surface tension")?;
    let d = pos(diameter, "droplet diameter")?;
    Ok(mu / (rho * sigma * d).sqrt())
}

/// Rayleigh charge limit `Q_R = 8 pi sqrt(epsilon_0 sigma R^3)` in C.
///
/// Terms: PH-05-041
pub fn rayleigh_charge_limit(
    surface_tension: f64,
    radius: f64,
    epsilon0: f64,
) -> Result<f64, DropsError> {
    let sigma = pos(surface_tension, "surface tension")?;
    let r = pos(radius, "droplet radius")?;
    let eps = pos(epsilon0, "vacuum permittivity")?;
    Ok(8.0 * PI * (eps * sigma * r * r * r).sqrt())
}

/// Breakup criterion against a supplied critical Weber number.
///
/// Terms: PH-05-041
pub fn droplet_breaks_up(weber: f64, weber_critical: f64) -> Result<bool, DropsError> {
    let w = nonneg(weber, "Weber number")?;
    let wc = pos(weber_critical, "critical Weber number")?;
    Ok(w >= wc)
}

// ---------------------------------------------------------------------------
// PH-05-042 droplet coalescence
// ---------------------------------------------------------------------------

/// Radius of the single drop formed by coalescing two spheres:
/// `R_new = (R1^3 + R2^3)^(1/3)` (m).
///
/// Terms: PH-05-042
pub fn coalesced_radius(r1: f64, r2: f64) -> Result<f64, DropsError> {
    let a = pos(r1, "droplet radius 1")?;
    let b = pos(r2, "droplet radius 2")?;
    Ok((a * a * a + b * b * b).cbrt())
}

/// Thin-film drainage gap under constant force:
/// `h(t) = h0 exp(-F t / (6 pi mu R_eff^2))` (m).
///
/// Terms: PH-05-042
pub fn film_drainage_height(
    h0: f64,
    force: f64,
    viscosity: f64,
    effective_radius: f64,
    time: f64,
) -> Result<f64, DropsError> {
    let h = pos(h0, "initial film thickness")?;
    let f = nonneg(force, "force")?;
    let mu = pos(viscosity, "liquid viscosity")?;
    let r = pos(effective_radius, "effective radius")?;
    let t = nonneg(time, "time")?;
    Ok(h * (-f * t / (6.0 * PI * mu * r * r)).exp())
}

/// Inertial-regime neck radius up to the unknown similarity coefficient:
/// `r = coeff * (sigma R / rho)^(1/4) t^(1/2)` (m).
///
/// The similarity coefficient is not fixed by the card; pass `coefficient = 1`
/// to obtain the characteristic scale.
///
/// Terms: PH-05-042
pub fn inertial_neck_radius(
    surface_tension: f64,
    density: f64,
    drop_radius: f64,
    time: f64,
    coefficient: f64,
) -> Result<f64, DropsError> {
    let sigma = pos(surface_tension, "surface tension")?;
    let rho = pos(density, "liquid density")?;
    let r = pos(drop_radius, "drop radius")?;
    let t = nonneg(time, "time")?;
    let c = pos(coefficient, "similarity coefficient")?;
    Ok(c * (sigma * r / rho).powf(0.25) * t.sqrt())
}

/// Viscous-regime neck radius up to the unknown similarity coefficient:
/// `r = coeff * (sigma / mu) t` (m). The logarithmic correction is omitted.
///
/// Terms: PH-05-042
pub fn viscous_neck_radius(
    surface_tension: f64,
    viscosity: f64,
    time: f64,
    coefficient: f64,
) -> Result<f64, DropsError> {
    let sigma = pos(surface_tension, "surface tension")?;
    let mu = pos(viscosity, "liquid viscosity")?;
    let t = nonneg(time, "time")?;
    let c = pos(coefficient, "similarity coefficient")?;
    Ok(c * (sigma / mu) * t)
}

// ---------------------------------------------------------------------------
// PH-05-043 spray
// ---------------------------------------------------------------------------

/// Euler gamma function by the Lanczos approximation (g = 7, n = 9).
///
/// Terms: PH-05-043
pub fn gamma_fn(x: f64) -> Result<f64, DropsError> {
    if !x.is_finite() || x <= 0.0 {
        return Err(DropsError::InvalidInput {
            quantity: "gamma argument",
            reason: "must be finite and > 0",
        });
    }
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let t = z + 7.5;
    let mut a = P[0];
    for (i, &p) in P.iter().enumerate().skip(1) {
        a += p / (z + i as f64);
    }
    let sqrt_2pi = (2.0 * PI).sqrt();
    Ok(sqrt_2pi * t.powf(z + 0.5) * (-t).exp() * a)
}

/// Rosin--Rammler cumulative number distribution `Q(D) = 1 - exp(-(D/X)^q)`.
///
/// Terms: PH-05-043
pub fn rosin_rammler_cdf(diameter: f64, x: f64, q: f64) -> Result<f64, DropsError> {
    let d = nonneg(diameter, "droplet diameter")?;
    let scale = pos(x, "X")?;
    let qq = pos(q, "q")?;
    if d == 0.0 {
        return Ok(0.0);
    }
    Ok(1.0 - (-(d / scale).powf(qq)).exp())
}

/// Rosin--Rammler number density `dQ/dD` in 1/m.
///
/// Terms: PH-05-043
pub fn rosin_rammler_pdf(diameter: f64, x: f64, q: f64) -> Result<f64, DropsError> {
    let d = nonneg(diameter, "droplet diameter")?;
    let scale = pos(x, "X")?;
    let qq = pos(q, "q")?;
    if d == 0.0 {
        return Ok(0.0);
    }
    let z = d / scale;
    Ok(qq / scale * z.powf(qq - 1.0) * (-z.powf(qq)).exp())
}

/// Sauter mean diameter of the number-based Rosin--Rammler distribution:
/// `d32 / X = Gamma(1 + 3/q) / Gamma(1 + 2/q)`.
///
/// Terms: PH-05-043
pub fn sauter_mean_diameter(x: f64, q: f64) -> Result<f64, DropsError> {
    let scale = pos(x, "X")?;
    let qq = pos(q, "q")?;
    Ok(scale * gamma_fn(1.0 + 3.0 / qq)? / gamma_fn(1.0 + 2.0 / qq)?)
}

/// Number median diameter `D50 = X (ln 2)^(1/q)`.
///
/// Terms: PH-05-043
pub fn rosin_rammler_median(x: f64, q: f64) -> Result<f64, DropsError> {
    let scale = pos(x, "X")?;
    let qq = pos(q, "q")?;
    Ok(scale * 2.0_f64.ln().powf(1.0 / qq))
}

/// Schiller--Naumann drag coefficient `C_D = (24/Re)(1 + 0.15 Re^0.687)`,
/// valid for `Re <= 800`.
///
/// Terms: PH-05-043
pub fn schiller_naumann_cd(reynolds: f64) -> Result<f64, DropsError> {
    let re = pos(reynolds, "Reynolds number")?;
    if re > 800.0 {
        return Err(DropsError::OutOfRange {
            quantity: "Schiller-Naumann drag",
            range: "Re <= 800",
        });
    }
    Ok(24.0 / re * (1.0 + 0.15 * re.powf(0.687)))
}

/// Stokes relaxation time `tau = rho_l D^2 / (18 mu_g)` in s.
///
/// Terms: PH-05-043
pub fn droplet_relaxation_time(
    liquid_density: f64,
    diameter: f64,
    gas_viscosity: f64,
) -> Result<f64, DropsError> {
    let rho = pos(liquid_density, "liquid density")?;
    let d = pos(diameter, "droplet diameter")?;
    let mu = pos(gas_viscosity, "gas viscosity")?;
    Ok(rho * d * d / (18.0 * mu))
}

// ---------------------------------------------------------------------------
// PH-05-048 imbibition
// ---------------------------------------------------------------------------

/// Washburn imbibition length `L = sqrt(rate_scale gamma r t cos(theta) / (2 mu))`.
///
/// Non-wetting surfaces (`cos theta <= 0`) give `L = 0`.
///
/// Terms: PH-05-048
pub fn washburn_distance(
    surface_tension: f64,
    viscosity: f64,
    pore_radius: f64,
    contact_angle_rad: f64,
    time: f64,
    rate_scale: f64,
) -> Result<f64, DropsError> {
    let gamma = pos(surface_tension, "surface tension")?;
    let mu = pos(viscosity, "viscosity")?;
    let r = pos(pore_radius, "pore radius")?;
    let t = nonneg(time, "time")?;
    let scale = pos(rate_scale, "rate scale")?;
    if !contact_angle_rad.is_finite() {
        return Err(DropsError::InvalidInput {
            quantity: "contact angle",
            reason: "must be finite",
        });
    }
    let c = contact_angle_rad.cos();
    if c <= 1e-12 {
        return Ok(0.0);
    }
    Ok((scale * gamma * r * t * c / (2.0 * mu)).sqrt())
}

/// Green--Ampt infiltration rate `f = K (1 + psi dtheta / F)` in m/s.
///
/// Terms: PH-05-048
pub fn green_ampt_rate(
    conductivity: f64,
    suction_head: f64,
    moisture_deficit: f64,
    cumulative_infiltration: f64,
) -> Result<f64, DropsError> {
    let k = pos(conductivity, "saturated conductivity")?;
    let psi = nonneg(suction_head, "suction head")?;
    let dtheta = unit_interval(moisture_deficit, "moisture deficit")?;
    let f = pos(cumulative_infiltration, "cumulative infiltration")?;
    Ok(k * (1.0 + psi * dtheta / f))
}

// ---------------------------------------------------------------------------
// PH-05-049 Stokes flow
// ---------------------------------------------------------------------------

/// Stokes drag `F = drag_scale * 6 pi mu a U` in N.
///
/// Terms: PH-05-049
pub fn stokes_drag(
    viscosity: f64,
    radius: f64,
    speed: f64,
    drag_scale: f64,
) -> Result<f64, DropsError> {
    let mu = pos(viscosity, "viscosity")?;
    let a = pos(radius, "particle radius")?;
    let u = nonneg(speed, "speed")?;
    let scale = pos(drag_scale, "drag scale")?;
    Ok(scale * 6.0 * PI * mu * a * u)
}

/// Stokes terminal velocity `v = 2 delta_rho g a^2 / (9 mu drag_scale)` in m/s.
///
/// Terms: PH-05-049
pub fn stokes_terminal_velocity(
    delta_density: f64,
    gravity: f64,
    radius: f64,
    viscosity: f64,
    drag_scale: f64,
) -> Result<f64, DropsError> {
    let drho = nonneg(delta_density, "density difference")?;
    let g = pos(gravity, "gravity")?;
    let a = pos(radius, "particle radius")?;
    let mu = pos(viscosity, "viscosity")?;
    let scale = pos(drag_scale, "drag scale")?;
    Ok(2.0 * drho * g * a * a / (9.0 * mu * scale))
}

/// Oseen inertia correction to Stokes drag: `F/F_S = 1 + (3/8) Re_a`,
/// where `Re_a = rho U a / mu` uses the particle radius.
///
/// Terms: PH-05-049
pub fn oseen_drag_factor(re_radius: f64) -> Result<f64, DropsError> {
    Ok(1.0 + 0.375 * nonneg(re_radius, "Reynolds number")?)
}

// ---------------------------------------------------------------------------
// PH-05-062 coffee-ring effect
// ---------------------------------------------------------------------------

/// Pinned-drop evaporation flux profile `J(r) = J0 (1 - (r/R)^2)^(-lambda)`.
///
/// Returns the volume flux in m/s; `r` must be strictly inside `R`.
///
/// Terms: PH-05-062
pub fn evaporation_flux(j0: f64, radius: f64, r: f64, lambda: f64) -> Result<f64, DropsError> {
    let j = nonneg(j0, "base evaporation flux")?;
    let big_r = pos(radius, "droplet radius")?;
    let rr = nonneg(r, "radius r")?;
    if !lambda.is_finite() || lambda >= 1.0 {
        return Err(DropsError::OutOfRange {
            quantity: "evaporation exponent",
            range: "lambda < 1",
        });
    }
    if rr >= big_r {
        return Err(DropsError::OutOfRange {
            quantity: "radial position",
            range: "0 <= r < R",
        });
    }
    Ok(j * (1.0 - (rr / big_r).powi(2)).powf(-lambda))
}

/// Total evaporation rate `pi R^2 J0 / (1 - lambda)` in m^3/s.
///
/// Terms: PH-05-062
pub fn total_evaporation(j0: f64, radius: f64, lambda: f64) -> Result<f64, DropsError> {
    let j = nonneg(j0, "base evaporation flux")?;
    let big_r = pos(radius, "droplet radius")?;
    if !lambda.is_finite() || lambda >= 1.0 {
        return Err(DropsError::OutOfRange {
            quantity: "evaporation exponent",
            range: "lambda < 1",
        });
    }
    Ok(PI * big_r * big_r * j / (1.0 - lambda))
}

/// Radial surface velocity of a self-similar pinned cap with height
/// `h(r,t) = h_c (1 - (r/R)^2)` and evaporation profile `J(r)`:
/// `r h u = int_0^r [K (1 - (s/R)^2) - J(s)] s ds`,
/// with `K = 4/R^2 int_0^R J(s) s ds`.
///
/// `lambda = -1` corresponds to `J proportional to h`, giving `u = 0`.
///
/// Terms: PH-05-062
pub fn surface_radial_velocity(
    j0: f64,
    radius: f64,
    r: f64,
    height: f64,
    lambda: f64,
) -> Result<f64, DropsError> {
    let j = nonneg(j0, "base evaporation flux")?;
    let big_r = pos(radius, "droplet radius")?;
    let rr = pos(r, "radius r")?;
    let h = pos(height, "film height")?;
    let lam = lambda;
    if !lam.is_finite() || lam >= 1.0 {
        return Err(DropsError::OutOfRange {
            quantity: "evaporation exponent",
            range: "lambda < 1",
        });
    }
    if rr >= big_r {
        return Err(DropsError::OutOfRange {
            quantity: "radial position",
            range: "0 < r < R",
        });
    }
    let total = total_evaporation(j, big_r, lam)?;
    let k = 2.0 * total / (PI * big_r * big_r);
    let shape = rr * rr / 2.0 - rr.powi(4) / (4.0 * big_r * big_r);
    let flux_shape = if (lam + 1.0).abs() < 1e-12 {
        j * shape
    } else {
        let y = 1.0 - (rr / big_r).powi(2);
        j * 0.5 * big_r * big_r * (1.0 - y.powf(1.0 - lam)) / (1.0 - lam)
    };
    Ok((k * shape - flux_shape) / (rr * h))
}

// ---------------------------------------------------------------------------
// PH-05-065 droplet impact and splash
// ---------------------------------------------------------------------------

/// Impact Weber number `We = rho v^2 D / sigma` (liquid density, diameter D).
///
/// Terms: PH-05-065
pub fn impact_weber(
    liquid_density: f64,
    speed: f64,
    diameter: f64,
    surface_tension: f64,
) -> Result<f64, DropsError> {
    let rho = pos(liquid_density, "liquid density")?;
    let v = nonneg(speed, "impact speed")?;
    let d = pos(diameter, "droplet diameter")?;
    let sigma = pos(surface_tension, "surface tension")?;
    Ok(rho * v * v * d / sigma)
}

/// Impact Reynolds number `Re = rho v D / mu`.
///
/// Terms: PH-05-065
pub fn impact_reynolds(
    liquid_density: f64,
    speed: f64,
    diameter: f64,
    viscosity: f64,
) -> Result<f64, DropsError> {
    let rho = pos(liquid_density, "liquid density")?;
    let v = nonneg(speed, "impact speed")?;
    let d = pos(diameter, "droplet diameter")?;
    let mu = pos(viscosity, "liquid viscosity")?;
    Ok(rho * v * d / mu)
}

/// Impact Ohnesorge number `Oh = mu / sqrt(rho sigma D)`.
///
/// Terms: PH-05-065
pub fn impact_oh(
    viscosity: f64,
    liquid_density: f64,
    surface_tension: f64,
    diameter: f64,
) -> Result<f64, DropsError> {
    let mu = pos(viscosity, "liquid viscosity")?;
    let rho = pos(liquid_density, "liquid density")?;
    let sigma = pos(surface_tension, "surface tension")?;
    let d = pos(diameter, "droplet diameter")?;
    Ok(mu / (rho * sigma * d).sqrt())
}

/// Splash parameter `K = Oh Re^(5/4)`.
///
/// Terms: PH-05-065
pub fn splash_parameter(oh: f64, reynolds: f64) -> Result<f64, DropsError> {
    let o = pos(oh, "Ohnesorge number")?;
    let re = pos(reynolds, "Reynolds number")?;
    Ok(o * re.powf(1.25))
}

/// Maximum spreading ratio `beta_max` (1986 Pasandideh-Fard type correlation):
/// `sqrt((We + 12) / (3(1 - cos theta) + 4 We / sqrt(Re)))`.
///
/// The correlation is used for `We >= 1`.
///
/// Terms: PH-05-065
pub fn max_spread_ratio(we: f64, reynolds: f64, contact_angle_rad: f64) -> Result<f64, DropsError> {
    let w = pos(we, "Weber number")?;
    let re = pos(reynolds, "Reynolds number")?;
    if w < 1.0 {
        return Err(DropsError::OutOfRange {
            quantity: "impact Weber number for spreading correlation",
            range: "We >= 1",
        });
    }
    if !contact_angle_rad.is_finite() || contact_angle_rad <= 0.0 || contact_angle_rad >= PI {
        return Err(DropsError::InvalidInput {
            quantity: "contact angle",
            reason: "must lie strictly between 0 and pi",
        });
    }
    let denom = 3.0 * (1.0 - contact_angle_rad.cos()) + 4.0 * w / re.sqrt();
    Ok(((w + 12.0) / denom).sqrt())
}

// ---------------------------------------------------------------------------
// PH-05-084 suspensions
// ---------------------------------------------------------------------------

/// Einstein dilute-suspension viscosity `mu_eff = mu (1 + coeff * phi)`.
///
/// `einstein_coeff` defaults to 2.5 in the physics; pass `2.5 * scale`.
///
/// Terms: PH-05-084
pub fn suspension_viscosity_einstein(
    viscosity: f64,
    volume_fraction: f64,
    einstein_coeff: f64,
) -> Result<f64, DropsError> {
    let mu = pos(viscosity, "viscosity")?;
    let phi = unit_interval(volume_fraction, "volume fraction")?;
    let c = nonneg(einstein_coeff, "Einstein coefficient")?;
    Ok(mu * (1.0 + c * phi))
}

/// Batchelor higher-concentration viscosity
/// `mu_eff = mu (1 + c1 phi + c2 phi^2)` (defaults c1 = 2.5, c2 = 6.2).
///
/// Terms: PH-05-084
pub fn suspension_viscosity_batchelor(
    viscosity: f64,
    volume_fraction: f64,
    einstein_coeff: f64,
    batchelor_coeff: f64,
) -> Result<f64, DropsError> {
    let mu = pos(viscosity, "viscosity")?;
    let phi = unit_interval(volume_fraction, "volume fraction")?;
    let c1 = nonneg(einstein_coeff, "Einstein coefficient")?;
    let c2 = nonneg(batchelor_coeff, "Batchelor coefficient")?;
    Ok(mu * (1.0 + c1 * phi + c2 * phi * phi))
}

/// Stokes--Einstein diffusivity `D = k_B T / (6 pi mu a)` in m^2/s.
///
/// Terms: PH-05-084
pub fn suspension_diffusivity(
    k_b: f64,
    temperature: f64,
    viscosity: f64,
    radius: f64,
    brownian_scale: f64,
) -> Result<f64, DropsError> {
    let kb = pos(k_b, "Boltzmann constant")?;
    let t = pos(temperature, "temperature")?;
    let mu = pos(viscosity, "viscosity")?;
    let a = pos(radius, "particle radius")?;
    let scale = nonneg(brownian_scale, "Brownian scale")?;
    Ok(scale * kb * t / (6.0 * PI * mu * a))
}

/// Perrin sedimentation equilibrium height
/// `H = k_B T / (delta_m g)` in m; `brownian_scale` multiplies the effective
/// diffusion against settling.
///
/// Terms: PH-05-084
pub fn perrin_height(
    k_b: f64,
    temperature: f64,
    delta_mass: f64,
    gravity: f64,
    brownian_scale: f64,
) -> Result<f64, DropsError> {
    let kb = pos(k_b, "Boltzmann constant")?;
    let t = pos(temperature, "temperature")?;
    let dm = nonneg(delta_mass, "buoyant mass")?;
    let g = pos(gravity, "gravity")?;
    let scale = nonneg(brownian_scale, "Brownian scale")?;
    if dm == 0.0 {
        return Ok(f64::INFINITY);
    }
    Ok(scale * kb * t / (dm * g))
}

/// Settling Péclet number `Pe = a / H = delta_m g a / (k_B T)`.
///
/// Terms: PH-05-084
pub fn suspension_peclet(
    k_b: f64,
    temperature: f64,
    delta_mass: f64,
    gravity: f64,
    radius: f64,
) -> Result<f64, DropsError> {
    let kb = pos(k_b, "Boltzmann constant")?;
    let t = pos(temperature, "temperature")?;
    let dm = nonneg(delta_mass, "buoyant mass")?;
    let g = pos(gravity, "gravity")?;
    let a = pos(radius, "particle radius")?;
    Ok(dm * g * a / (kb * t))
}
