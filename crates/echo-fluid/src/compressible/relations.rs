//! Shock, expansion, isentropic nozzle and small-disturbance relations.
//!
//! Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016

use std::f64::consts::PI;

use echo_core::units::{Density, Dimensionless, Pressure, Temperature, Velocity};

use super::{CompressibleError, IdealGas, MassFlux, State1D, require_positive};

fn require_mach_at_least_one(mach: f64, quantity: &'static str) -> Result<f64, CompressibleError> {
    if !mach.is_finite() || mach < 0.0 {
        return Err(CompressibleError::InvalidInput {
            quantity,
            reason: "Mach number must be finite and >= 0",
        });
    }
    Ok(mach)
}

/// Ratios across a normal shock (upstream state 1 is supersonic).
///
/// Equations from the phenomenon card PH-05-015 (Anderson, *Modern Compressible
/// Flow*; edition unverified):
/// `M2^2 = [1 + (gamma-1)/2 M1^2] / [gamma M1^2 - (gamma-1)/2]`,
/// `p2/p1 = 1 + 2 gamma/(gamma+1) (M1^2 - 1)`,
/// `rho2/rho1 = (gamma+1) M1^2 / [(gamma-1) M1^2 + 2]`,
/// `T2/T1 = (p2/p1)/(rho2/rho1)`.
///
/// Terms: PH-05-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalShockRatios {
    /// Upstream Mach number `M1`.
    pub mach1: Dimensionless,
    /// Downstream Mach number `M2`.
    pub mach2: Dimensionless,
    /// Static density ratio `rho2/rho1`.
    pub density_ratio: Dimensionless,
    /// Static pressure ratio `p2/p1`.
    pub pressure_ratio: Dimensionless,
    /// Static temperature ratio `T2/T1`.
    pub temperature_ratio: Dimensionless,
    /// Stagnation pressure ratio `p02/p01` (less than 1 for a shock).
    pub stagnation_pressure_ratio: Dimensionless,
}

fn normal_shock_raw(
    gamma: f64,
    mach1: f64,
) -> Result<(f64, f64, f64, f64, f64), CompressibleError> {
    if !mach1.is_finite() || mach1 < 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "upstream Mach number for a normal shock",
            range: "M1 >= 1",
        });
    }
    let m2sq =
        (1.0 + 0.5 * (gamma - 1.0) * mach1 * mach1) / (gamma * mach1 * mach1 - 0.5 * (gamma - 1.0));
    let mach2 = m2sq.sqrt();
    let pressure_ratio = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mach1 * mach1 - 1.0);
    let density_ratio = (gamma + 1.0) * mach1 * mach1 / ((gamma - 1.0) * mach1 * mach1 + 2.0);
    let temperature_ratio = pressure_ratio / density_ratio;
    let p02_over_p01 = {
        let term1 = ((gamma + 1.0) * mach1 * mach1 / (2.0 + (gamma - 1.0) * mach1 * mach1))
            .powf(gamma / (gamma - 1.0));
        let term2 = ((gamma + 1.0) / (2.0 * gamma * mach1 * mach1 - (gamma - 1.0)))
            .powf(1.0 / (gamma - 1.0));
        term1 * term2
    };
    Ok((
        mach2,
        density_ratio,
        pressure_ratio,
        temperature_ratio,
        p02_over_p01,
    ))
}

/// Normal-shock ratios as a function of upstream Mach number.
///
/// Requires `M1 >= 1`; for `M1 < 1` a shock cannot exist and an
/// [`CompressibleError::OutOfRange`] error is returned. `M1 = 1` gives unity
/// ratios (acoustic limit).
///
/// Terms: PH-05-015
pub fn normal_shock_ratios(
    gas: &IdealGas,
    mach1: Dimensionless,
) -> Result<NormalShockRatios, CompressibleError> {
    let m1 = require_mach_at_least_one(mach1.value(), "upstream Mach number")?;
    let (m2, rho_r, p_r, t_r, p0_r) = normal_shock_raw(gas.gamma, m1)?;
    Ok(NormalShockRatios {
        mach1: Dimensionless::new(m1),
        mach2: Dimensionless::new(m2),
        density_ratio: Dimensionless::new(rho_r),
        pressure_ratio: Dimensionless::new(p_r),
        temperature_ratio: Dimensionless::new(t_r),
        stagnation_pressure_ratio: Dimensionless::new(p0_r),
    })
}

/// Downstream state across a normal shock aligned with the upstream velocity.
///
/// The upstream velocity magnitude must be supersonic (`|u1|/a1 >= 1`). The
/// downstream velocity keeps the upstream sign and is reduced by `rho1/rho2`.
///
/// Terms: PH-05-015
pub fn normal_shock_state(gas: &IdealGas, upstream: State1D) -> Result<State1D, CompressibleError> {
    let rho1 = require_positive(upstream.density.value(), "upstream density")?;
    let p1 = require_positive(upstream.pressure.value(), "upstream pressure")?;
    let u1 = upstream.velocity.value();
    let a1 = gas.sound_speed_raw(rho1, p1);
    let mach1 = u1.abs() / a1;
    let ratios = normal_shock_ratios(gas, Dimensionless::new(mach1))?;
    let rho_ratio = ratios.density_ratio.value();
    let p_ratio = ratios.pressure_ratio.value();
    Ok(State1D::new(
        Density::new(rho1 * rho_ratio),
        Velocity::new(u1 / rho_ratio),
        Pressure::new(p1 * p_ratio),
    ))
}

/// Oblique shock solution for a wedge deflection.
///
/// Terms: PH-05-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObliqueShock {
    /// Upstream Mach number `M1`.
    pub mach1: Dimensionless,
    /// Shock angle `beta` relative to the upstream flow direction, rad.
    pub beta: Dimensionless,
    /// Deflection angle `theta`, rad.
    pub theta: Dimensionless,
    /// Upstream normal Mach number `M1 sin(beta)`.
    pub normal_mach1: Dimensionless,
    /// Downstream normal Mach number.
    pub normal_mach2: Dimensionless,
    /// Downstream Mach number `M2`.
    pub mach2: Dimensionless,
    /// Static density ratio `rho2/rho1`.
    pub density_ratio: Dimensionless,
    /// Static pressure ratio `p2/p1`.
    pub pressure_ratio: Dimensionless,
    /// Static temperature ratio `T2/T1`.
    pub temperature_ratio: Dimensionless,
    /// Downstream speed ratio `|V2|/|V1|`.
    pub speed_ratio: Dimensionless,
}

/// Which branch of the theta-beta-Mach relation to return.
///
/// Terms: PH-05-015
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObliqueBranch {
    /// Weak shock: smaller shock angle, usually supersonic downstream.
    Weak,
    /// Strong shock: larger shock angle, subsonic downstream.
    Strong,
}

fn oblique_deflection(gamma: f64, mach1: f64, beta: f64) -> f64 {
    let mn1 = mach1 * beta.sin();
    if mn1 <= 1.0 {
        return 0.0;
    }
    let density_ratio = (gamma + 1.0) * mn1 * mn1 / ((gamma - 1.0) * mn1 * mn1 + 2.0);
    // Downstream direction relative to shock line: tan(beta - theta) =
    // (sin beta / density_ratio) / cos beta.
    let beta_minus_theta = (beta.sin() / density_ratio).atan2(beta.cos());
    (beta - beta_minus_theta).max(0.0)
}

fn oblique_from_beta_raw(
    gamma: f64,
    mach1: f64,
    beta: f64,
) -> Result<ObliqueShock, CompressibleError> {
    let mu = (1.0 / mach1).asin();
    if beta < mu - 1e-14 || beta > 0.5 * PI + 1e-14 {
        return Err(CompressibleError::OutOfRange {
            quantity: "shock angle beta",
            range: "arcsin(1/M1) <= beta <= pi/2",
        });
    }
    let beta = beta.clamp(mu.min(0.5 * PI), 0.5 * PI);
    let mn1 = mach1 * beta.sin();
    if mn1 < 1.0 - 1e-12 {
        return Err(CompressibleError::OutOfRange {
            quantity: "normal Mach number M1 sin(beta)",
            range: ">= 1",
        });
    }
    let mn1_safe = mn1.max(1.0);
    let (mn2, density_ratio, pressure_ratio, temperature_ratio, _) =
        normal_shock_raw(gamma, mn1_safe)?;
    let theta = oblique_deflection(gamma, mach1, beta);
    let speed_ratio = (beta.cos().powi(2) + (beta.sin() / density_ratio).powi(2)).sqrt();
    let mach2 = mach1 * speed_ratio / temperature_ratio.sqrt();
    Ok(ObliqueShock {
        mach1: Dimensionless::new(mach1),
        beta: Dimensionless::new(beta),
        theta: Dimensionless::new(theta),
        normal_mach1: Dimensionless::new(mn1),
        normal_mach2: Dimensionless::new(mn2),
        mach2: Dimensionless::new(mach2),
        density_ratio: Dimensionless::new(density_ratio),
        pressure_ratio: Dimensionless::new(pressure_ratio),
        temperature_ratio: Dimensionless::new(temperature_ratio),
        speed_ratio: Dimensionless::new(speed_ratio),
    })
}

/// Oblique shock from the upstream Mach number and shock angle `beta`.
///
/// `beta` must lie between the Mach angle `arcsin(1/M1)` and `pi/2`.
///
/// Terms: PH-05-015
pub fn oblique_shock_from_beta(
    gas: &IdealGas,
    mach1: Dimensionless,
    beta: Dimensionless,
) -> Result<ObliqueShock, CompressibleError> {
    let m1 = mach1.value();
    if !m1.is_finite() || m1 <= 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "upstream Mach number for an oblique shock",
            range: "M1 > 1",
        });
    }
    let b = beta.value();
    if !b.is_finite() {
        return Err(CompressibleError::InvalidInput {
            quantity: "shock angle beta",
            reason: "must be finite",
        });
    }
    oblique_from_beta_raw(gas.gamma, m1, b)
}

/// Oblique shock from upstream Mach number and wedge deflection angle `theta`.
///
/// Solves the theta-beta-Mach relation on the requested weak or strong branch.
/// Returns [`CompressibleError::OutOfRange`] when `theta` exceeds the maximum
/// deflection (detached shock) or `M1 <= 1`.
///
/// Terms: PH-05-015
pub fn oblique_shock_from_deflection(
    gas: &IdealGas,
    mach1: Dimensionless,
    theta: Dimensionless,
    branch: ObliqueBranch,
) -> Result<ObliqueShock, CompressibleError> {
    let m1 = mach1.value();
    if !m1.is_finite() || m1 <= 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "upstream Mach number for an oblique shock",
            range: "M1 > 1",
        });
    }
    let target = theta.value();
    if !target.is_finite() || target < 0.0 {
        return Err(CompressibleError::InvalidInput {
            quantity: "deflection angle theta",
            reason: "must be finite and >= 0",
        });
    }
    let mu = (1.0 / m1).asin();
    let beta_max = {
        // Golden-section search for the angle of maximum deflection.
        let mut a = mu;
        let mut b = 0.5 * PI;
        let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut c = b - phi * (b - a);
        let mut d = a + phi * (b - a);
        let mut fc = oblique_deflection(gas.gamma, m1, c);
        let mut fd = oblique_deflection(gas.gamma, m1, d);
        for _ in 0..90 {
            if fc < fd {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = oblique_deflection(gas.gamma, m1, d);
            } else {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = oblique_deflection(gas.gamma, m1, c);
            }
        }
        0.5 * (a + b)
    };
    let theta_max = oblique_deflection(gas.gamma, m1, beta_max);
    if target > theta_max + 1e-12 {
        return Err(CompressibleError::OutOfRange {
            quantity: "deflection angle theta",
            range: "<= theta_max(M1) (attached shock)",
        });
    }
    if target == 0.0 {
        let beta = match branch {
            ObliqueBranch::Weak => mu,
            ObliqueBranch::Strong => 0.5 * PI,
        };
        return oblique_from_beta_raw(gas.gamma, m1, beta);
    }
    let beta = match branch {
        ObliqueBranch::Weak => {
            let mut lo = mu;
            let mut hi = beta_max;
            for _ in 0..120 {
                let mid = 0.5 * (lo + hi);
                if oblique_deflection(gas.gamma, m1, mid) < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        }
        ObliqueBranch::Strong => {
            let mut lo = beta_max;
            let mut hi = 0.5 * PI;
            for _ in 0..120 {
                let mid = 0.5 * (lo + hi);
                if oblique_deflection(gas.gamma, m1, mid) > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        }
    };
    oblique_from_beta_raw(gas.gamma, m1, beta)
}

/// Mach angle `mu = arcsin(1/M)` for supersonic flow (`M >= 1`), rad.
///
/// Terms: PH-05-016
pub fn mach_angle(mach: Dimensionless) -> Result<Dimensionless, CompressibleError> {
    let m = require_mach_at_least_one(mach.value(), "Mach number")?;
    if m < 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "Mach number for a Mach angle",
            range: "M >= 1",
        });
    }
    Ok(Dimensionless::new((1.0 / m).asin()))
}

/// Prandtl-Meyer function `nu(M)` in radians (gamma-dependent, `M >= 1`).
///
/// `nu(M) = sqrt((gamma+1)/(gamma-1)) atan sqrt((gamma-1)/(gamma+1)(M^2-1))
///  - atan sqrt(M^2-1)`.
///
/// Terms: PH-05-016
pub fn prandtl_meyer(
    gas: &IdealGas,
    mach: Dimensionless,
) -> Result<Dimensionless, CompressibleError> {
    let m = mach.value();
    if !m.is_finite() || m < 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "Mach number for the Prandtl-Meyer function",
            range: "M >= 1",
        });
    }
    let g = gas.gamma;
    let root = ((m * m - 1.0).max(0.0)).sqrt();
    let first = (((g - 1.0) / (g + 1.0)).sqrt() * root).atan();
    let second = root.atan();
    Ok(Dimensionless::new(
        ((g + 1.0) / (g - 1.0)).sqrt() * first - second,
    ))
}

/// Inverse of the Prandtl-Meyer function: Mach number for angle `nu` (rad).
///
/// Terms: PH-05-016
pub fn mach_from_prandtl_meyer(
    gas: &IdealGas,
    nu: Dimensionless,
) -> Result<Dimensionless, CompressibleError> {
    let target = nu.value();
    if !target.is_finite() || target < 0.0 {
        return Err(CompressibleError::InvalidInput {
            quantity: "Prandtl-Meyer angle",
            reason: "must be finite and >= 0",
        });
    }
    let g = gas.gamma;
    let limit = 0.5 * PI * (((g + 1.0) / (g - 1.0)).sqrt() - 1.0);
    if target >= limit {
        return Err(CompressibleError::OutOfRange {
            quantity: "Prandtl-Meyer angle",
            range: "nu < (pi/2)(sqrt((gamma+1)/(gamma-1)) - 1)",
        });
    }
    if target == 0.0 {
        return Ok(Dimensionless::new(1.0));
    }
    let f = |m: f64| -> f64 {
        let root = (m * m - 1.0).max(0.0).sqrt();
        (((g - 1.0) / (g + 1.0)).sqrt() * root).atan() * ((g + 1.0) / (g - 1.0)).sqrt()
            - root.atan()
    };
    let mut lo = 1.0;
    let mut hi = 2.0;
    while f(hi) < target {
        lo = hi;
        hi *= 2.0;
        if hi > 1.0e12 {
            return Err(CompressibleError::OutOfRange {
                quantity: "Prandtl-Meyer angle",
                range: "below the vacuum limit",
            });
        }
    }
    for _ in 0..160 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1.0e-15 * hi {
            break;
        }
    }
    Ok(Dimensionless::new(0.5 * (lo + hi)))
}

/// State after an isentropic Prandtl-Meyer expansion through angle `deflection`.
///
/// Terms: PH-05-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrandtlMeyerState {
    /// Upstream Mach number.
    pub mach1: Dimensionless,
    /// Downstream Mach number.
    pub mach2: Dimensionless,
    /// Flow turning angle, rad.
    pub deflection: Dimensionless,
    /// Density ratio `rho2/rho1`.
    pub density_ratio: Dimensionless,
    /// Pressure ratio `p2/p1`.
    pub pressure_ratio: Dimensionless,
    /// Temperature ratio `T2/T1`.
    pub temperature_ratio: Dimensionless,
    /// Speed ratio `u2/u1`.
    pub speed_ratio: Dimensionless,
}

/// Isentropic Prandtl-Meyer expansion from `mach1` through `deflection`.
///
/// Requires `M1 >= 1` and `deflection >= 0`; returns an error if the expansion
/// would exceed the vacuum limit.
///
/// Terms: PH-05-016
pub fn prandtl_meyer_expansion(
    gas: &IdealGas,
    mach1: Dimensionless,
    deflection: Dimensionless,
) -> Result<PrandtlMeyerState, CompressibleError> {
    let m1 = mach1.value();
    if !m1.is_finite() || m1 < 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "upstream Mach number for Prandtl-Meyer expansion",
            range: "M >= 1",
        });
    }
    let theta = deflection.value();
    if !theta.is_finite() || theta < 0.0 {
        return Err(CompressibleError::InvalidInput {
            quantity: "deflection angle",
            reason: "must be finite and >= 0",
        });
    }
    let nu1 = prandtl_meyer(gas, Dimensionless::new(m1))?.value();
    let nu2 = nu1 + theta;
    let m2 = mach_from_prandtl_meyer(gas, Dimensionless::new(nu2))?.value();
    let m1d = Dimensionless::new(m1);
    let m2d = Dimensionless::new(m2);
    let density_ratio = gas.isentropic_density_ratio(m1d, m2d)?.value();
    let pressure_ratio = gas.isentropic_pressure_ratio(m1d, m2d)?.value();
    let temperature_ratio = gas.isentropic_temperature_ratio(m1d, m2d)?.value();
    let speed_ratio = (m2 / m1) * temperature_ratio.sqrt();
    Ok(PrandtlMeyerState {
        mach1: m1d,
        mach2: m2d,
        deflection: Dimensionless::new(theta),
        density_ratio: Dimensionless::new(density_ratio),
        pressure_ratio: Dimensionless::new(pressure_ratio),
        temperature_ratio: Dimensionless::new(temperature_ratio),
        speed_ratio: Dimensionless::new(speed_ratio),
    })
}

/// Prandtl-Glauert subsonic pressure-coefficient correction
/// `C_p = C_p0 / sqrt(1 - M_inf^2)`.
///
/// Valid for `0 <= M_inf < 1`. The card notes that the linearised theory is
/// usually restricted to `M_inf` below about 0.7; the function itself enforces
/// only subsonic `M_inf < 1`.
///
/// Terms: PH-05-014
pub fn prandtl_glauert_cp(
    cp0: Dimensionless,
    mach_inf: Dimensionless,
) -> Result<Dimensionless, CompressibleError> {
    let m = mach_inf.value();
    if !m.is_finite() || m < 0.0 {
        return Err(CompressibleError::InvalidInput {
            quantity: "free-stream Mach number",
            reason: "must be finite and >= 0",
        });
    }
    if m >= 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "Mach number for Prandtl-Glauert",
            range: "0 <= M_inf < 1",
        });
    }
    Ok(Dimensionless::new(cp0.value() / (1.0 - m * m).sqrt()))
}

/// Isentropic area ratio `A/A*` at Mach number `M > 0`.
///
/// `A/A* = (1/M) [ (2/(gamma+1)) (1 + (gamma-1)/2 M^2) ]^((gamma+1)/(2(gamma-1)))`.
///
/// Terms: PH-05-012, PH-05-016
pub fn area_mach_ratio(
    gas: &IdealGas,
    mach: Dimensionless,
) -> Result<Dimensionless, CompressibleError> {
    let m = require_positive(mach.value(), "Mach number")?;
    let g = gas.gamma;
    let exponent = (g + 1.0) / (2.0 * (g - 1.0));
    let base = (2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * m * m);
    Ok(Dimensionless::new(base.powf(exponent) / m))
}

/// Branch of the isentropic nozzle area-Mach relation.
///
/// Terms: PH-05-012, PH-05-016
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NozzleBranch {
    /// Subsonic branch (`M <= 1`), upstream of the throat.
    Subsonic,
    /// Supersonic branch (`M >= 1`), downstream of the throat.
    Supersonic,
}

/// Mach number from area ratio `A/A* >= 1` on the chosen branch.
///
/// Terms: PH-05-016
pub fn mach_from_area_ratio(
    gas: &IdealGas,
    area_ratio: Dimensionless,
    branch: NozzleBranch,
) -> Result<Dimensionless, CompressibleError> {
    let ratio = area_ratio.value();
    if !ratio.is_finite() || ratio < 1.0 {
        return Err(CompressibleError::OutOfRange {
            quantity: "nozzle area ratio A/A*",
            range: ">= 1",
        });
    }
    if (ratio - 1.0).abs() <= 1e-15 {
        return Ok(Dimensionless::new(1.0));
    }
    let g = gas.gamma;
    let exponent = (g + 1.0) / (2.0 * (g - 1.0));
    let f = |m: f64| -> f64 {
        let base = (2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * m * m);
        base.powf(exponent) / m - ratio
    };
    match branch {
        NozzleBranch::Subsonic => {
            let mut lo = 1.0e-12;
            let mut hi = 1.0;
            if f(lo) < 0.0 {
                return Err(CompressibleError::OutOfRange {
                    quantity: "nozzle area ratio A/A*",
                    range: "within the subsonic branch range",
                });
            }
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if f(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
                if hi - lo <= 1.0e-15 * hi {
                    break;
                }
            }
            Ok(Dimensionless::new(0.5 * (lo + hi)))
        }
        NozzleBranch::Supersonic => {
            let mut lo = 1.0;
            let mut hi = 2.0;
            while f(hi) < 0.0 {
                lo = hi;
                hi *= 2.0;
                if hi > 1.0e12 {
                    return Err(CompressibleError::OutOfRange {
                        quantity: "nozzle area ratio A/A*",
                        range: "within the supersonic branch range",
                    });
                }
            }
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if f(mid) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
                if hi - lo <= 1.0e-15 * hi {
                    break;
                }
            }
            Ok(Dimensionless::new(0.5 * (lo + hi)))
        }
    }
}

/// Isentropic nozzle state from stagnation conditions and area ratio.
///
/// Terms: PH-05-012, PH-05-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NozzleState {
    /// Local Mach number.
    pub mach: Dimensionless,
    /// Static pressure.
    pub pressure: Pressure,
    /// Static temperature.
    pub temperature: Temperature,
    /// Static density.
    pub density: Density,
    /// Flow speed.
    pub velocity: Velocity,
    /// Local mass flux `rho u` (kg m^-2 s^-1).
    pub mass_flux: MassFlux,
}

/// Isentropic nozzle state from stagnation pressure/temperature and area ratio.
///
/// Terms: PH-05-012, PH-05-016
pub fn isentropic_nozzle_state(
    gas: &IdealGas,
    stagnation_pressure: Pressure,
    stagnation_temperature: Temperature,
    area_ratio: Dimensionless,
    branch: NozzleBranch,
) -> Result<NozzleState, CompressibleError> {
    let p0 = require_positive(stagnation_pressure.value(), "stagnation pressure")?;
    let t0 = require_positive(stagnation_temperature.value(), "stagnation temperature")?;
    let mach = mach_from_area_ratio(gas, area_ratio, branch)?;
    let t = gas.static_temperature(Temperature::new(t0), mach)?;
    let p = gas.static_pressure(Pressure::new(p0), mach)?;
    let rho = p.value() / (gas.rs * t.value());
    let a = gas.sound_speed_raw(rho, p.value());
    let u = mach.value() * a;
    Ok(NozzleState {
        mach,
        pressure: p,
        temperature: t,
        density: Density::new(rho),
        velocity: Velocity::new(u),
        mass_flux: MassFlux::new(rho * u),
    })
}

/// Choked isentropic mass flux per unit throat area, `m_dot / A*`.
///
/// `m_dot/A* = p0 sqrt(gamma/(R_s T0)) (2/(gamma+1))^((gamma+1)/(2(gamma-1)))`.
///
/// Terms: PH-05-012, PH-05-016
pub fn choked_mass_flux(
    gas: &IdealGas,
    stagnation_pressure: Pressure,
    stagnation_temperature: Temperature,
) -> Result<MassFlux, CompressibleError> {
    let p0 = require_positive(stagnation_pressure.value(), "stagnation pressure")?;
    let t0 = require_positive(stagnation_temperature.value(), "stagnation temperature")?;
    let g = gas.gamma;
    let value =
        p0 * (g / (gas.rs * t0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    Ok(MassFlux::new(value))
}
